"""Comprehensive bug-guard, stress, fault-isolation & dashboard test suite for Strategy 8 Ultra."""

from __future__ import annotations

import json
import random
import re
import subprocess
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent

from etf_quant import config as cfg
from etf_quant import data_fetcher as dfet
from etf_quant import data_health as dh
from etf_quant import paper_trader as pt
from etf_quant import strategy8_ultra as s8
from etf_quant.dashboard import generate_dashboard
from scripts import evening_backfill as eb
from scripts import run_daily_paper as rdp

BJT = timezone(timedelta(hours=8))


def _make_quote(
    code: str,
    price: float,
    *,
    spread: float = 0.002,
    up_limit: float | None = None,
    down_limit: float | None = None,
) -> dict:
    bid1 = round(max(0.01, price - spread / 2.0), 3)
    ask1 = round(price + spread / 2.0, 3)
    return {
        "code": code,
        "name": pt._etf_name(code),
        "price": round(price, 3),
        "prev_close": round(price, 3),
        "open": round(price, 3),
        "high": round(price * 1.01, 3),
        "low": round(price * 0.99, 3),
        "bid1": bid1,
        "ask1": ask1,
        "up_limit": up_limit if up_limit is not None else round(price * 1.10, 3),
        "down_limit": down_limit if down_limit is not None else round(price * 0.90, 3),
        "quote_date": "2027-01-06",
        "quote_time": "14:44:00",
        "quote_ts": "2027-01-06 14:44:00",
        "turnover_wan": 50000.0,
        "premium_pct": 0.0,
        "source": "mock",
    }


def _make_gov_df(n: int = 120, trend: str = "up", end_date: str = "2026-12-31") -> pd.DataFrame:
    dates = pd.bdate_range(end=end_date, periods=n).strftime("%Y-%m-%d")
    if trend == "up":
        closes = np.linspace(130.0, 148.0, n)
    else:
        closes = np.linspace(148.0, 130.0, n)
    return pd.DataFrame({"date": dates, "raw_close": closes * 0.95, "close": closes})


class TestStrategy8Ultra(unittest.TestCase):
    def test_01_fetch_failover_tencent_and_sina_non_universe_etf(self) -> None:
        """Tencent kline must fail over proxy -> web; Sina+EM fallback must not KeyError on sh511010."""
        seen_urls: list[str] = []

        class _FakeResp:
            def __init__(self, data: object) -> None:
                self._data = data

            def json(self) -> object:
                return self._data

        def _fake_req(url: str, **kwargs: object) -> _FakeResp:
            seen_urls.append(url)
            if "proxy.finance.qq.com" in url:
                raise ConnectionError("proxy blocked")
            if "web.ifzq.gtimg.cn" in url:
                return _FakeResp(
                    {
                        "data": {
                            cfg.GOV5Y_ETF_CODE: {
                                "hfqday": [
                                    ["2026-12-30", "147.0", "147.2", "147.3", "146.9", "10000"],
                                    ["2026-12-31", "147.2", "147.35", "147.4", "147.1", "12000"],
                                ]
                            }
                        }
                    }
                )
            if "money.finance.sina.com.cn" in url:
                return _FakeResp(
                    [
                        {"day": "2026-12-30", "open": "140.5", "close": "140.7", "high": "140.8", "low": "140.4", "volume": "500000"},
                        {"day": "2026-12-31", "open": "140.7", "close": "140.85", "high": "140.9", "low": "140.6", "volume": "600000"},
                    ]
                )
            raise AssertionError(f"Unexpected URL: {url}")

        fake_nav = pd.DataFrame(
            {
                "date": ["2026-12-30", "2026-12-31"],
                "dwjz": [140.7, 140.85],
                "eq_ret": [0.001, 0.001],
            }
        )
        with mock.patch.object(dfet, "_request_with_retry", side_effect=_fake_req), mock.patch.object(
            dfet, "fetch_fund_nav_history", return_value=fake_nav
        ):
            tx_df = dfet._fetch_tencent_kline_chunk(cfg.GOV5Y_ETF_CODE, "2026-12-01", "2026-12-31", adj="hfq")
            self.assertEqual(len(tx_df), 2)
            self.assertTrue(any("proxy.finance.qq.com" in u for u in seen_urls))
            self.assertTrue(any("web.ifzq.gtimg.cn" in u for u in seen_urls))

            # sh511010 is intentionally NOT in ETF_MAP; fallback must use str(code)[2:]
            self.assertNotIn(cfg.GOV5Y_ETF_CODE, cfg.ETF_MAP)
            sina_df = dfet._fetch_sina_plus_eastmoney_history(cfg.GOV5Y_ETF_CODE)
            self.assertEqual(len(sina_df), 2)
            self.assertIn("close", sina_df.columns)

    def test_02_gov5y_gate_missing_corrupt_stale_graceful(self) -> None:
        """Missing, short, corrupt, or non-finite sh511010 bars must fail safe to gov_ok=False."""
        dates = pd.Index(pd.bdate_range(end="2026-12-31", periods=100).strftime("%Y-%m-%d"))
        mask = np.ones(len(dates), dtype=bool)

        for bad_df in (
            None,
            pd.DataFrame(),
            pd.DataFrame({"date": dates[:10], "close": [140.0] * 10}),
            pd.DataFrame({"date": dates, "close": [np.nan] * len(dates)}),
            pd.DataFrame({"date": dates, "close": ["bad"] * len(dates)}),
            pd.DataFrame({"wrong": dates}),
        ):
            arr, meta = s8.compute_gov5y_trend_gate(bad_df, dates, mask)
            self.assertFalse(bool(arr.any()))
            self.assertFalse(meta["ok"])
            self.assertFalse(meta["gov_ok"])

        up_arr, up_meta = s8.compute_gov5y_trend_gate(_make_gov_df(120, "up"), dates, mask)
        dn_arr, dn_meta = s8.compute_gov5y_trend_gate(_make_gov_df(120, "down"), dates, mask)
        self.assertTrue(bool(up_arr[-1]) and up_meta["gov_ok"] and up_meta["ok"])
        self.assertFalse(bool(dn_arr[-1]) or dn_meta["gov_ok"])

    def test_03_evening_backfill_monitors_strategy8_and_511010(self) -> None:
        """evening_backfill must prioritize Strategy 8 holdings and detect stale sh511010.csv."""
        fake_state = {
            "last_run_date": "2026-12-31",
            "accounts": {
                "m4_ultra_wf": {"positions": {"sh513100": {"shares": 100}, cfg.GOV5Y_ETF_CODE: {"shares": 200}}},
                "hs300_ultra": {"positions": {"sh601398": {"shares": 1000}, cfg.GOV5Y_ETF_CODE: {"shares": 300}}},
            },
        }
        prio = eb._collect_priority_codes(fake_state)
        self.assertIn("sh513100", prio["etf"])
        self.assertIn(cfg.GOV5Y_ETF_CODE, prio["etf"])
        self.assertIn("sh601398", prio["hs"])
        self.assertNotIn(cfg.GOV5Y_ETF_CODE, prio["hs"])

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            st_path = td_path / "multi_state.json"
            st_path.write_text(json.dumps(fake_state), encoding="utf-8")

            def _fake_last_date(p: Path) -> str:
                if p.name == f"{cfg.GOV5Y_ETF_CODE}.csv":
                    return "2026-12-20"
                return "2026-12-31"

            with mock.patch.object(eb, "MULTI_STATE_PATH", st_path), mock.patch.object(
                eb, "_csv_last_date", side_effect=_fake_last_date
            ):
                trig = eb.inspect_evening_triggers(now_bjt=datetime(2026, 12, 31, 21, 30, tzinfo=BJT))
            self.assertIn(cfg.GOV5Y_ETF_CODE, trig["stale_etfs"])

    def test_04_m4_ultra_wedfri_lock_and_2pct_damper(self) -> None:
        """ETF leg enforces 2.0% / 2000 RMB micro-rebal damper and respects Mon/Tue/Thu lock."""
        quotes = {
            "sh513100": _make_quote("sh513100", 1.80),
            "sh518880": _make_quote("sh518880", 6.00),
            cfg.GOV5Y_ETF_CODE: _make_quote(cfg.GOV5Y_ETF_CODE, 140.80),
        }
        acct = pt._init_account(100000.0)
        acct["cash"] = 2000.0
        acct["positions"] = {
            "sh513100": {"shares": 20000, "avg_cost": 1.80, "last_price": 1.80},       # 36,000 (36%)
            "sh518880": {"shares": 6000, "avg_cost": 6.00, "last_price": 6.00},        # 36,000 (36%)
            cfg.GOV5Y_ETF_CODE: {"shares": 100, "avg_cost": 140.80, "last_price": 140.80},  # 14,080 -> total ~88k + cash
        }
        # Re-normalize cash so equity == 100,000
        acct["cash"] = 100000.0 - (20000 * 1.80 + 6000 * 6.00 + 100 * 140.80)

        # Tiny drift (< 2.0% / 2000 RMB) must produce 0 trades even on decision day
        tw_tiny = {"sh513100": 0.37, "sh518880": 0.35, cfg.GOV5Y_ETF_CODE: 0.14}
        tr_tiny, _, _, _, _ = pt._rebalance_account(
            acct,
            tw_tiny,
            quotes,
            sid="m4_ultra_wf",
            sname="⑧-ETF腿 M4-Ultra错峰",
            trade_date="2027-01-06",
            time_bjt="14:44:00",
            reason="damper test",
            is_stock=False,
            allow_trade=True,
            greedy_fill=False,
            micro_rebal_min_rmb=pt.M4_MICRO_REBAL_MIN_RMB,
            micro_rebal_ratio=pt.M4_MICRO_REBAL_MIN_RATIO,
        )
        self.assertEqual(tr_tiny, [])

        # Large shift on non-decision day (allow_trade=False) must still execute 0 trades
        tw_big = {"sh513100": 0.10, "sh518880": 0.10, cfg.GOV5Y_ETF_CODE: 0.70}
        tr_locked, _, _, _, _ = pt._rebalance_account(
            acct,
            tw_big,
            quotes,
            sid="m4_ultra_wf",
            sname="⑧-ETF腿 M4-Ultra错峰",
            trade_date="2027-01-07",
            time_bjt="14:44:00",
            reason="weekday lock test",
            is_stock=False,
            allow_trade=False,
            greedy_fill=False,
            micro_rebal_min_rmb=pt.M4_MICRO_REBAL_MIN_RMB,
            micro_rebal_ratio=pt.M4_MICRO_REBAL_MIN_RATIO,
        )
        self.assertEqual(tr_locked, [])

    def test_05_hs300_ultra_mixed_tax_and_offcycle_gov5y_freeze(self) -> None:
        """sh511010 inside hs300_ultra pays 0 stamp/FIFO tax & >40% cap; gov_only_switch freezes all stocks."""
        self.assertTrue(pt._is_etf_code(cfg.GOV5Y_ETF_CODE))
        self.assertFalse(pt._is_etf_code("sh601398"))

        # 1) Verify Score/vol60 weighting & gov_only_switch flag
        hs_res = {
            "status": "EXECUTED",
            "live": {
                "pool_reset_tag": "2026-05",
                "target_equity_exposure": 0.50,
                "dd_brake_active": True,
                "dvol_breaker_active": False,
                "dd_250_pct": -13.0,
                "pool_dvol20_pct": 14.0,
                "days_to_next_rebal": 8,
                "raw_weights": {"sh601398": 0.50, "sh600036": 0.50},
                "trimmed_codes": [],
                "signals": [
                    {"rank": 1, "code": "sh601398", "symbol": "601398", "name": "工商银行", "sector": "银行", "price": 7.0, "dy_pct": 5.0, "pool_score": 0.80, "vol60_pct": 20.0, "target_weight": 0.25},
                    {"rank": 2, "code": "sh600036", "symbol": "600036", "name": "招商银行", "sector": "银行", "price": 40.0, "dy_pct": 4.8, "pool_score": 0.40, "vol60_pct": 20.0, "target_weight": 0.25},
                ],
            },
        }
        sig_on = s8.derive_hs300_ultra_signal(
            hs_res,
            gov_ok_fri=True,
            prev_target_weights={"sh601398": 0.325, "sh600036": 0.175},  # no 511010 previously
            hs_allow_trade=False,
            hs_shield_or_event=False,
        )
        self.assertTrue(sig_on["ok"])
        self.assertTrue(sig_on["allow_trade"])
        self.assertTrue(sig_on["gov_switched"])
        self.assertTrue(sig_on["gov_only_switch"])
        self.assertFalse(sig_on["shield_or_event"])
        self.assertAlmostEqual(sig_on["gov_parked_w"], 0.50, places=4)
        # Higher pool_score must earn strictly larger weight than equal-vol peer
        self.assertGreater(sig_on["weights"]["sh601398"], sig_on["weights"]["sh600036"])

        # 2) Execute off-cycle gov_only_switch: stocks frozen -> 0 stock trades, 511010 bought cleanly
        quotes = {
            "sh601398": _make_quote("sh601398", 7.00),
            "sh600036": _make_quote("sh600036", 40.00),
            cfg.GOV5Y_ETF_CODE: _make_quote(cfg.GOV5Y_ETF_CODE, 140.80, spread=0.001),
        }
        acct = pt._init_account(100000.0)
        acct["positions"] = {
            "sh601398": {"shares": 4000, "avg_cost": 7.00, "last_price": 7.00, "lots": [{"buy_date": "2027-01-01", "shares": 4000, "unpaid_dps": 0.3}]},
            "sh600036": {"shares": 500, "avg_cost": 40.00, "last_price": 40.00, "lots": [{"buy_date": "2027-01-01", "shares": 500, "unpaid_dps": 1.0}]},
        }
        acct["cash"] = 100000.0 - (4000 * 7.00 + 500 * 40.00)  # 52,000 idle cash
        frozen = {c for c in (set(sig_on["weights"]) | set(acct["positions"])) if c != cfg.GOV5Y_ETF_CODE}
        tr_off, _, _, _, _ = pt._rebalance_account(
            acct,
            sig_on["weights"],
            quotes,
            sid="hs300_ultra",
            sname="⑧-股票腿 HS300-Ultra",
            trade_date="2027-01-08",
            time_bjt="14:44:00",
            reason="gov5 switch",
            is_stock=True,
            allow_trade=True,
            greedy_fill=True,
            default_buy_date="2027-01-08",
            micro_rebal_min_rmb=pt.HS300_MICRO_REBAL_MIN_RMB,
            micro_rebal_ratio=pt.HS300_MICRO_REBAL_MIN_RATIO,
            frozen_codes=frozen,
        )
        self.assertEqual([t["code"] for t in tr_off], [cfg.GOV5Y_ETF_CODE])
        self.assertEqual(tr_off[0]["action"], "BUY")
        self.assertGreaterEqual(tr_off[0]["shares"], 300)  # >= 3 lots from 52k idle cash

        # 3) Sell both sh511010 and sh601398: verify 0 stamp/FIFO tax on sh511010, >0 stamp/FIFO tax on stock
        tr_sell, _, _, _, _ = pt._rebalance_account(
            acct,
            {"sh600036": 0.20},
            quotes,
            sid="hs300_ultra",
            sname="⑧-股票腿 HS300-Ultra",
            trade_date="2027-01-15",
            time_bjt="14:44:00",
            reason="sell tax check",
            is_stock=True,
            allow_trade=True,
            greedy_fill=False,
            default_buy_date="2027-01-08",
            micro_rebal_min_rmb=pt.HS300_MICRO_REBAL_MIN_RMB,
            micro_rebal_ratio=0.0,
        )
        by_c = {t["code"]: t for t in tr_sell if t["action"] == "SELL"}
        self.assertIn(cfg.GOV5Y_ETF_CODE, by_c)
        self.assertIn("sh601398", by_c)
        gov_tr = by_c[cfg.GOV5Y_ETF_CODE]
        stk_tr = by_c["sh601398"]
        self.assertEqual(gov_tr["commission"], pt._calc_commission(gov_tr["amount"]))
        self.assertNotIn("补扣红利税", gov_tr["reason"])
        self.assertGreater(stk_tr["commission"], pt._calc_commission(stk_tr["amount"]) + 10.0)
        self.assertIn("补扣红利税", stk_tr["reason"])

        # 4) Cap test: sh511010 can take 100% defensive weight (NOT clamped to stock 40% cap)
        acct_cap = pt._init_account(100000.0)
        tr_cap, eq_cap, _, _, _ = pt._rebalance_account(
            acct_cap,
            {cfg.GOV5Y_ETF_CODE: 1.0},
            quotes,
            sid="hs300_ultra",
            sname="⑧-股票腿 HS300-Ultra",
            trade_date="2027-01-22",
            time_bjt="14:44:00",
            reason="full gov5 cap test",
            is_stock=True,
            allow_trade=True,
            greedy_fill=True,
            default_buy_date="2027-01-22",
        )
        self.assertEqual(tr_cap[0]["code"], cfg.GOV5Y_ETF_CODE)
        self.assertEqual(acct_cap["positions"][cfg.GOV5Y_ETF_CODE]["shares"], 700)
        self.assertGreater(eq_cap, 99900.0)

    def test_06_randomized_500_trial_wash_trade_cash_fifo_stress(self) -> None:
        """500 randomized trials on BOTH m4_ultra_wf & mixed hs300_ultra: 0 wash, 0 neg cash, 0 FIFO/eq mismatch."""
        rng = random.Random(20270104)
        etf_codes = ["sh513100", "sh513500", "sh518880", "sh510300", "sh511360", cfg.GOV5Y_ETF_CODE]
        stk_codes = ["sh601398", "sh600036", "sh601088", "sz000651", "sh600900", cfg.GOV5Y_ETF_CODE]
        base_px = {
            "sh513100": 1.80, "sh513500": 2.20, "sh518880": 6.00, "sh510300": 4.20, "sh511360": 100.50,
            "sh601398": 7.00, "sh600036": 40.00, "sh601088": 42.00, "sz000651": 45.00, "sh600900": 28.00,
            cfg.GOV5Y_ETF_CODE: 140.80,
        }

        for mode in ("m4_ultra_wf", "hs300_ultra"):
            is_stk = mode == "hs300_ultra"
            universe = stk_codes if is_stk else etf_codes
            acct = pt._init_account(100000.0)
            t_dt = datetime(2027, 1, 4)

            for trial in range(250):  # 250 * 2 = 500 trials
                t_dt += timedelta(days=1)
                td_s = t_dt.strftime("%Y-%m-%d")
                quotes = {}
                for c in universe:
                    px = base_px[c] * rng.uniform(0.88, 1.12)
                    up_l = px * 0.9995 if rng.random() < 0.08 else px * 1.10
                    dn_l = px * 1.0005 if rng.random() < 0.08 else px * 0.90
                    quotes[c] = _make_quote(c, px, spread=max(0.001, px * 0.001), up_limit=round(up_l, 3), down_limit=round(dn_l, 3))

                k_pick = rng.randint(0, min(4, len(universe)))
                chosen = rng.sample(universe, k_pick)
                raw_ws = [rng.uniform(0.1, 1.0) for _ in chosen]
                tot = sum(raw_ws) or 1.0
                scale = rng.choice([0.5, 0.75, 1.0])
                tw = {c: round((w / tot) * scale, 4) for c, w in zip(chosen, raw_ws)}

                gov_only = is_stk and (rng.random() < 0.15)
                frozen = {c for c in (set(tw) | set(acct["positions"])) if c != cfg.GOV5Y_ETF_CODE} if gov_only else None

                trades, eq_now, mv_now, _, _ = pt._rebalance_account(
                    acct,
                    tw,
                    quotes,
                    sid=mode,
                    sname=mode,
                    trade_date=td_s,
                    time_bjt="14:44:00",
                    reason=f"stress-{trial}",
                    is_stock=is_stk,
                    allow_trade=(rng.random() < 0.85),
                    greedy_fill=is_stk,
                    default_buy_date=td_s,
                    micro_rebal_min_rmb=pt.HS300_MICRO_REBAL_MIN_RMB if is_stk else pt.M4_MICRO_REBAL_MIN_RMB,
                    micro_rebal_ratio=pt.HS300_MICRO_REBAL_MIN_RATIO if is_stk else pt.M4_MICRO_REBAL_MIN_RATIO,
                    frozen_codes=frozen,
                )

                # Invariant 1: ZERO same-day sell+buy wash trades on ANY code
                sold = {t["code"] for t in trades if t["action"] == "SELL"}
                bought = {t["code"] for t in trades if t["action"] == "BUY"}
                self.assertEqual(sold & bought, set(), f"{mode} trial {trial}: wash trade {sold & bought}")

                # Invariant 2: off-cycle gov_only_switch produces ZERO stock trades
                if gov_only:
                    self.assertTrue(all(t["code"] == cfg.GOV5Y_ETF_CODE for t in trades))

                # Invariant 3: ZERO negative cash
                self.assertGreaterEqual(float(acct["cash"]), -1e-6, f"{mode} trial {trial}: negative cash {acct['cash']}")

                # Invariant 4: FIFO lot sum == shares on stocks; sh511010 never charged stamp/div tax
                for t in trades:
                    if t["code"] == cfg.GOV5Y_ETF_CODE:
                        self.assertEqual(t["commission"], pt._calc_commission(t["amount"]))
                        self.assertNotIn("补扣红利税", t.get("reason", ""))
                if is_stk:
                    for c, pos in acct["positions"].items():
                        if not pt._is_etf_code(c):
                            lot_sum = sum(int(lt["shares"]) for lt in (pos.get("lots") or []))
                            self.assertEqual(lot_sum, int(pos["shares"]), f"FIFO mismatch {c} at trial {trial}")

                # Invariant 5: equity == cash + sum(shares * last_price)
                calc_mv = sum(int(p["shares"]) * float(quotes[c]["price"]) for c, p in acct["positions"].items())
                self.assertAlmostEqual(mv_now, calc_mv, delta=0.05)
                self.assertAlmostEqual(eq_now, float(acct["cash"]) + calc_mv, delta=0.05)

    def test_07_strategy8_fault_isolation_and_email_and_dashboard(self) -> None:
        """Dashboard renders valid JS/IDs/null-safety + plain-language diff; email builds cleanly; fault isolates."""
        # 1) Regenerate dashboard and validate HTML, JS syntax, IDs, plain-language diff & pre-launch null-safety
        out_path = Path(generate_dashboard())
        expected_path = cfg.DOCS_DIR / "index.html"
        self.assertEqual(out_path.resolve(), expected_path.resolve())
        html_txt = expected_path.read_text(encoding="utf-8")
        for needle in (
            'id="tab-ultra8"',
            'id="u8-vs7-delta-table"',
            'id="mp-view-etf"',
            'id="mp-view-stock"',
            'id="u8-live-svg"',
            'id="u8l-btn-etf"',
            'id="u8l-btn-stock"',
            "大白话看懂：策略⑧ 和 策略⑦ 到底哪里不一样？",
            "关键数据正面对比：🚀⑦ 双核Pro vs 💎⑧ 错峰Ultra",
            "N5_WedFri_J8",
        ):
            self.assertIn(needle, html_txt)

        # Every getElementById("...") must match an id="..." in HTML
        m_js = re.search(r"<script>\s*(.*)\s*</script>", html_txt, flags=re.S)
        self.assertIsNotNone(m_js)
        js_code = m_js.group(1)
        html_ids = set(re.findall(r'\bid="([^"]+)"', html_txt))
        js_ids = {x for x in re.findall(r'getElementById\("([^"]+)"\)', js_code) if not x.endswith("-")}
        missing_ids = sorted(i for i in js_ids if i not in html_ids)
        self.assertEqual(missing_ids, [], f"Missing HTML ids referenced in JS: {missing_ids}")

        # Verify backfilled Strategy 8 points (2026-12-18..2026-12-31) are all finite positive
        m_data = re.search(r"const DATA = (\{.*\});", js_code)
        self.assertIsNotNone(m_data)
        data_obj = json.loads(m_data.group(1))
        eq_pts = (data_obj.get("multi_paper") or {}).get("equity_curve") or []
        self.assertGreaterEqual(len(eq_pts), 10)
        for pt_row in eq_pts:
            for col in ("combo_ultra_equity", "m4_ultra_wf_equity", "hs300_ultra_equity"):
                val = pt_row.get(col)
                self.assertIsNotNone(val, f"{col} missing on {pt_row.get('date')}")
                self.assertGreater(float(val), 90000.0, f"{col} invalid on {pt_row.get('date')}: {val}")
        self.assertEqual(((data_obj.get("strategy8") or {}).get("live") or {}).get("signal_date"), "2026-12-31")
        self.assertNotIn("NaN", json.dumps(data_obj.get("strategy8") or {}))

        # JS syntax check via node --check (if node available)
        with tempfile.NamedTemporaryFile("w", suffix=".js", encoding="utf-8", delete=False) as tf:
            tf.write(js_code)
            js_tmp = Path(tf.name)
        try:
            try:
                proc = subprocess.run(["node", "--check", str(js_tmp)], capture_output=True, text=True, timeout=15)
                self.assertEqual(proc.returncode, 0, f"node --check failed: {proc.stderr}")
            except FileNotFoundError:
                self.assertIn("function renderUltra8Section()", js_code)
                self.assertIn("u8-vs7-delta-table", js_code)
        finally:
            js_tmp.unlink(missing_ok=True)

        # 2) Test email builds cleanly for pre-launch replay AND simulated live Strategy 8 trades
        replay = rdp._build_replay_result_for_test()
        subj, txt_b, html_b = pt.build_notification_email(replay, is_heartbeat=True)
        self.assertIn("⑧", html_b)
        self.assertIn("#ultra8", html_b)
        self.assertIn("策略⑧详情", html_b)
        self.assertTrue(len(subj) > 5 and len(txt_b) > 100)

        # Simulate live Strategy 8 trade & isolated error banner
        replay_err = dict(replay)
        replay_err["strategy8_result"] = {"status": "ERROR", "error": "boom-s8"}
        subj_e, txt_e, html_e = pt.build_notification_email(replay_err)
        self.assertIn("策略⑧ 双核Ultra模型异常", txt_e)
        self.assertIn("策略⑧ 双核Ultra模型异常", html_e)
        self.assertIn("数据更新异常", subj_e)

        # 3) Verify isolated runtime exception in Strategy 8 inside run_multi_paper_trade does not crash ①–⑦
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            fake_state_p = td_p / "multi_state.json"
            fake_eq_p = td_p / "multi_equity_curve.csv"
            fake_dec_p = td_p / "multi_decisions.csv"
            fake_tr_p = td_p / "multi_trades.csv"
            fake_snap_p = td_p / "snapshots.csv"
            fake_s8_p = td_p / "strategy8_ultra_state.json"

            fake_codes = list(dict.fromkeys([e.code for e in cfg.ETF_UNIVERSE] + [cfg.CSI_DIV_ETF_CODE, cfg.GOV5Y_ETF_CODE]))
            fake_quotes = {c: _make_quote(c, 5.0 if c != cfg.GOV5Y_ETF_CODE else 140.8) for c in fake_codes}
            for c in fake_quotes:
                fake_quotes[c]["quote_date"] = "2027-01-04"
                fake_quotes[c]["source"] = "tencent"

            # Minimal valid panel & stubbed signal outputs
            idx = pd.Index(pd.bdate_range(end="2027-01-04", periods=60).strftime("%Y-%m-%d"))
            panel_cols = [e.code for e in cfg.ETF_UNIVERSE]
            ones = pd.DataFrame(5.0, index=idx, columns=panel_cols)
            zeros = pd.DataFrame(0.0, index=idx, columns=panel_cols)
            fake_panel = {"close": ones, "high": ones, "low": ones, "open": ones, "premium": zeros}

            class _FakeRes:
                def __init__(self, w: float = 0.5) -> None:
                    self.weights = pd.DataFrame(0.0, index=idx, columns=panel_cols)
                    self.weights["sh510300"] = w
                    self.regime = pd.Series("BASE", index=idx)
                    self.reasons = pd.Series("mock", index=idx)

            fake_aw_cfg = {
                "daily_winner": {"family": "m1", "params": {"ma_window": 30, "mom_window": 20}},
                "weekly_winner": {"family": "m4", "params": {"ma_window": 30, "mom_window": 20}},
            }
            fake_csi_cfg = {"winner_params": {}}

            dh.reset_data_health()
            with mock.patch.object(pt, "MULTI_STATE_PATH", fake_state_p), mock.patch.object(
                pt, "MULTI_EQUITY_PATH", fake_eq_p
            ), mock.patch.object(pt, "MULTI_DECISIONS_PATH", fake_dec_p), mock.patch.object(
                pt, "MULTI_TRADES_PATH", fake_tr_p
            ), mock.patch.object(pt, "SNAPSHOTS_PATH", fake_snap_p), mock.patch.object(s8, "STRATEGY8_STATE_PATH", fake_s8_p), mock.patch.object(
                pt, "fetch_realtime_quotes", return_value=fake_quotes
            ), mock.patch.object(pt, "validate_live_quotes", return_value=None), mock.patch.object(
                pt, "build_live_panel", return_value=fake_panel
            ), mock.patch.object(pt, "fetch_nasdaq_index_history", return_value=pd.DataFrame()), mock.patch.object(
                pt, "_load_strategy_configs", return_value=(fake_aw_cfg, fake_csi_cfg)
            ), mock.patch.object(pt, "generate_all_weather_strategy", return_value=_FakeRes(0.5)), mock.patch.object(
                pt, "_compute_live_s15_signal", return_value=(0.0, "CASH", 7.0, 0.5, "mock s15")
            ), mock.patch(
                "etf_quant.ah_signal_model.run_ah_signal_cycle", side_effect=RuntimeError("skip ah")
            ), mock.patch(
                "etf_quant.hs300_div_model.run_hs300_div_cycle", side_effect=RuntimeError("skip hs")
            ), mock.patch.object(
                s8, "generate_m4_ultra_wedfri_signal", side_effect=RuntimeError("injected-s8-boom")
            ), mock.patch.object(
                pt, "fetch_etf_history", return_value=_make_gov_df(120, "up")
            ), mock.patch("etf_quant.entry_index.update_and_evaluate_entry_index", side_effect=RuntimeError("skip ei")):
                out = pt.run_multi_paper_trade(force=True, reset=False)

            self.assertEqual(out["strategy8_result"]["status"], "ERROR")
            self.assertIn("injected-s8-boom", out["strategy8_result"]["error"])
            self.assertIn("m1_daily", out["summary_by_strat"])
            self.assertIn("m4_weekly", out["summary_by_strat"])
            self.assertIn("s15_dividend", out["summary_by_strat"])
            issue_comps = [it.get("component") for it in (out.get("data_health") or {}).get("issues", [])]
            self.assertIn("strategy8_model", issue_comps)

    def test_08_etf_ex_dividend_credit_idempotent(self) -> None:
        """_credit_etf_dividends must credit tax-free sh511010 cash dividend once and be idempotent."""
        gov_df = pd.read_csv(cfg.DATA_CACHE_DIR / f"{cfg.GOV5Y_ETF_CODE}.csv")
        acct = pt._init_account(100000.0)
        acct["cash"] = 1000.0
        acct["positions"][cfg.GOV5Y_ETF_CODE] = {"shares": 300, "avg_cost": 142.013, "last_price": 140.799}
        notes_1 = pt._credit_etf_dividends(acct, "2026-12-22", "2026-12-21", {cfg.GOV5Y_ETF_CODE: gov_df})
        self.assertEqual(len(notes_1), 1)
        self.assertIn("免税", notes_1[0])
        # 141.922 * (147.298 / 147.313) - 140.799 ≈ 1.1085 RMB/share -> ~332.55 RMB
        self.assertAlmostEqual(float(acct["cash"]) - 1000.0, 332.56, delta=0.10)
        cash_after_first = float(acct["cash"])
        notes_2 = pt._credit_etf_dividends(acct, "2026-12-22", "2026-12-21", {cfg.GOV5Y_ETF_CODE: gov_df})
        self.assertEqual(notes_2, [])
        self.assertEqual(float(acct["cash"]), cash_after_first)


if __name__ == "__main__":
    unittest.main()
