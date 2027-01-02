"""Comprehensive bug-guard, stress, fault-isolation & dashboard test suite for Strategy 8 Ultra (Option 2: Pure 3-Upgrade, Zero 511010)."""

from __future__ import annotations

import json
import random
import re
import shutil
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


class TestStrategy8Ultra(unittest.TestCase):
    def test_01_fetch_failover_tencent_and_sina_non_universe_etf(self) -> None:
        """Tencent kline must fail over proxy -> web; Sina+EM fallback must not KeyError on non-universe code."""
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
                            "sh515180": {
                                "hfqday": [
                                    ["2026-12-30", "1.40", "1.41", "1.42", "1.39", "10000"],
                                    ["2026-12-31", "1.41", "1.40", "1.42", "1.39", "12000"],
                                ]
                            }
                        }
                    }
                )
            if "money.finance.sina.com.cn" in url:
                return _FakeResp(
                    [
                        {"day": "2026-12-30", "open": "1.40", "close": "1.41", "high": "1.42", "low": "1.39", "volume": "500000"},
                        {"day": "2026-12-31", "open": "1.41", "close": "1.40", "high": "1.42", "low": "1.39", "volume": "600000"},
                    ]
                )
            raise AssertionError(f"Unexpected URL: {url}")

        fake_nav = pd.DataFrame(
            {
                "date": ["2026-12-30", "2026-12-31"],
                "dwjz": [1.41, 1.40],
                "eq_ret": [0.001, -0.001],
            }
        )
        with mock.patch.object(dfet, "_request_with_retry", side_effect=_fake_req), mock.patch.object(
            dfet, "fetch_fund_nav_history", return_value=fake_nav
        ):
            tx_df = dfet._fetch_tencent_kline_chunk("sh515180", "2026-12-01", "2026-12-31", adj="hfq")
            self.assertEqual(len(tx_df), 2)
            self.assertTrue(any("proxy.finance.qq.com" in u for u in seen_urls))
            self.assertTrue(any("web.ifzq.gtimg.cn" in u for u in seen_urls))

            self.assertNotIn("sh515180", cfg.ETF_MAP)
            sina_df = dfet._fetch_sina_plus_eastmoney_history("sh515180")
            self.assertEqual(len(sina_df), 2)
            self.assertIn("close", sina_df.columns)

    def test_02_pure3_signals_zero_511010(self) -> None:
        """Strategy 8 must produce pure 3-upgrade signals (full 35% dual core, Score/vol60, ZERO sh511010)."""
        self.assertFalse(hasattr(cfg, "GOV5Y_ETF_CODE"))
        self.assertFalse(hasattr(s8, "compute_gov5y_trend_gate"))

        # Panel where US+Gold are rising -> dual core invests full 35% (no 25% dead-cash cap) and zero 511010
        idx = pd.bdate_range(end="2026-12-31", periods=320)
        cols = [e.code for e in cfg.ETF_UNIVERSE]
        close = pd.DataFrame(1.0, index=idx, columns=cols)
        for c in cols:
            close[c] = np.linspace(1.0, 1.05, len(idx))
        close["sh513100"] = np.linspace(1.0, 1.80, len(idx))
        close["sh513500"] = np.linspace(1.0, 1.65, len(idx))
        close["sh518880"] = np.linspace(1.0, 1.55, len(idx))
        close["sh511360"] = np.linspace(100.0, 102.5, len(idx))
        panel = {
            "close": close,
            "open": close,
            "high": close * 1.005,
            "low": close * 0.995,
            "premium": pd.DataFrame(0.0, index=idx, columns=cols),
        }
        m4u_res = s8.generate_m4_ultra_wedfri_signal(panel, {"ma_window": 30, "mom_window": 20})
        self.assertNotIn("sh511010", m4u_res["weights"])
        self.assertNotIn("sh511010", m4u_res["w_wed"])
        self.assertNotIn("sh511010", m4u_res["w_fri"])
        self.assertGreater(sum(m4u_res["weights"].values()), 0.50)
        self.assertIn("核周五", m4u_res["reason"])
        self.assertIn("6%防碎单", m4u_res["reason"])

        # Core-Friday decoupling: force a sharp mid-week drop on Wed/Thu so Wed-core would flip,
        # verify core_codes in merged signal stays anchored to Friday!
        f_base = s8._prepare_ultra_factors(panel, {"ma_window": 30, "mom_window": 20})
        _, _, _, wed_d = s8._run_m4_ultra_weekday(f_base, {"ma_window": 30, "mom_window": 20}, weekday_target=2, return_components=True)
        _, _, _, fri_d = s8._run_m4_ultra_weekday(f_base, {"ma_window": 30, "mom_window": 20}, weekday_target=4, return_components=True)
        # Drop gold steeply only after last Friday (on Mon-Wed tail)
        last_fri_pos = max(i for i, d in enumerate(idx) if d.weekday() == 4)
        panel_mid = {k: v.copy() for k, v in panel.items()}
        for i in range(last_fri_pos + 1, len(idx)):
            panel_mid["close"].iloc[i, cols.index("sh518880")] *= 0.70
            panel_mid["high"].iloc[i, cols.index("sh518880")] *= 0.70
            panel_mid["low"].iloc[i, cols.index("sh518880")] *= 0.70
        res_mid = s8.generate_m4_ultra_wedfri_signal(panel_mid, {"ma_window": 30, "mom_window": 20})
        self.assertEqual(res_mid["fri_diag"]["core_codes"], fri_d["core_codes"])
        self.assertIn("sh518880", res_mid["fri_diag"]["core_codes"])
        self.assertNotIn("sh518880", res_mid["wed_diag"]["core_codes"])
        self.assertIn("sh518880", res_mid["w_wed"])  # Core stays anchored to Friday even on Wednesday!

        # Stock leg: Score/vol60 tilts higher-score stock; defensive remainder stays pure cash (no 511010)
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
        sig = s8.derive_hs300_ultra_signal(hs_res, {}, hs_allow_trade=True, hs_shield_or_event=True)
        self.assertTrue(sig["ok"])
        self.assertNotIn("sh511010", sig["weights"])
        self.assertAlmostEqual(sum(sig["weights"].values()), 0.50, places=3)
        self.assertGreater(sig["weights"]["sh601398"], sig["weights"]["sh600036"])

    def test_03_evening_backfill_monitors_strategy8_without_511010(self) -> None:
        """evening_backfill must prioritize Strategy 8 holdings and NOT watch sh511010."""
        fake_state = {
            "last_run_date": "2026-12-31",
            "accounts": {
                "m4_ultra_wf": {"positions": {"sh513100": {"shares": 100}, "sh511360": {"shares": 200}}},
                "hs300_ultra": {"positions": {"sh601398": {"shares": 1000}}},
            },
        }
        prio = eb._collect_priority_codes(fake_state)
        self.assertIn("sh513100", prio["etf"])
        self.assertIn("sh511360", prio["etf"])
        self.assertIn("sh601398", prio["hs"])
        self.assertNotIn("sh511010", prio["etf"])
        self.assertNotIn("sh511010", prio["hs"])

        with tempfile.TemporaryDirectory() as td:
            st_path = Path(td) / "multi_state.json"
            st_path.write_text(json.dumps(fake_state), encoding="utf-8")
            with mock.patch.object(eb, "MULTI_STATE_PATH", st_path), mock.patch.object(
                eb, "_csv_last_date", return_value="2026-12-31"
            ):
                trig = eb.inspect_evening_triggers(now_bjt=datetime(2026, 12, 31, 21, 30, tzinfo=BJT))
            self.assertNotIn("sh511010", trig.get("stale_etfs", []))

    def test_04_m4_ultra_wedfri_lock_and_high_lot_etf_damper(self) -> None:
        """ETF leg enforces 6.0% / 2000 RMB damper (m4_weekly stays 2.0%), high-lot guard & weekday lock."""
        self.assertEqual(pt.M4_MICRO_REBAL_MIN_RATIO, 0.02)
        self.assertEqual(pt.M4_ULTRA_MICRO_REBAL_MIN_RATIO, 0.06)
        self.assertEqual(pt.M4_ULTRA_MICRO_REBAL_MIN_RMB, 2000.0)

        quotes = {
            "sh513100": _make_quote("sh513100", 1.80),
            "sh518880": _make_quote("sh518880", 6.00),
            "sh511360": _make_quote("sh511360", 114.30),
        }
        acct = pt._init_account(100000.0)
        acct["positions"] = {
            "sh513100": {"shares": 20000, "avg_cost": 1.80, "last_price": 1.80},  # 36,000 (36%)
            "sh518880": {"shares": 6000, "avg_cost": 6.00, "last_price": 6.00},   # 36,000 (36%)
            "sh511360": {"shares": 100, "avg_cost": 114.30, "last_price": 114.30},  # 11,430 (11.43%)
        }
        acct["cash"] = 100000.0 - (20000 * 1.80 + 6000 * 6.00 + 100 * 114.30)

        # 4.5% drift on sh513100/sh518880 + tiny drift on high-lot sh511360 must ALL be suppressed by 6% damper
        tw_45 = {"sh513100": 0.405, "sh518880": 0.315, "sh511360": 0.114}
        tr_tiny, _, _, _, _ = pt._rebalance_account(
            acct, tw_45, quotes,
            sid="m4_ultra_wf", sname="⑧-ETF腿 M4-Ultra中频错峰",
            trade_date="2027-01-06", time_bjt="14:44:00", reason="6% damper test",
            is_stock=False, allow_trade=True, greedy_fill=False,
            micro_rebal_min_rmb=pt.M4_ULTRA_MICRO_REBAL_MIN_RMB,
            micro_rebal_ratio=pt.M4_ULTRA_MICRO_REBAL_MIN_RATIO,
        )
        self.assertEqual(tr_tiny, [])

        # Large shift on non-decision day (allow_trade=False) executes 0 trades
        tw_big = {"sh513100": 0.10, "sh518880": 0.10, "sh511360": 0.70}
        tr_locked, _, _, _, _ = pt._rebalance_account(
            acct, tw_big, quotes,
            sid="m4_ultra_wf", sname="⑧-ETF腿 M4-Ultra中频错峰",
            trade_date="2027-01-07", time_bjt="14:44:00", reason="weekday lock test",
            is_stock=False, allow_trade=False, greedy_fill=False,
            micro_rebal_min_rmb=pt.M4_ULTRA_MICRO_REBAL_MIN_RMB,
            micro_rebal_ratio=pt.M4_ULTRA_MICRO_REBAL_MIN_RATIO,
        )
        self.assertEqual(tr_locked, [])

        # 7.5% drift on decision day passes 6% damper cleanly
        tw_75 = {"sh513100": 0.435, "sh518880": 0.285, "sh511360": 0.114}
        tr_move, _, _, _, _ = pt._rebalance_account(
            acct, tw_75, quotes,
            sid="m4_ultra_wf", sname="⑧-ETF腿 M4-Ultra中频错峰",
            trade_date="2027-01-08", time_bjt="14:44:00", reason=">6% move test",
            is_stock=False, allow_trade=True, greedy_fill=False,
            micro_rebal_min_rmb=pt.M4_ULTRA_MICRO_REBAL_MIN_RMB,
            micro_rebal_ratio=pt.M4_ULTRA_MICRO_REBAL_MIN_RATIO,
        )
        self.assertTrue(len(tr_move) >= 2)
        self.assertNotIn("sh511360", {t["code"] for t in tr_move})

    def test_05_hs300_ultra_pure_stock_tax_and_10pct_damper(self) -> None:
        """hs300_ultra is pure stock + cash: pays stamp/FIFO tax, obeys 10% damper, bypasses on shields."""
        self.assertFalse(pt._is_etf_code("sh601398"))
        self.assertFalse(pt._is_etf_code("sh511010"))  # sh511010 removed globally

        quotes = {
            "sh601398": _make_quote("sh601398", 7.00),
            "sh600036": _make_quote("sh600036", 40.00),
        }
        acct = pt._init_account(100000.0)
        acct["positions"] = {
            "sh601398": {"shares": 5000, "avg_cost": 7.00, "last_price": 7.00, "lots": [{"buy_date": "2027-01-01", "shares": 5000, "unpaid_dps": 0.3}]},
            "sh600036": {"shares": 1500, "avg_cost": 40.00, "last_price": 40.00, "lots": [{"buy_date": "2027-01-01", "shares": 1500, "unpaid_dps": 1.0}]},
        }
        acct["cash"] = 5000.0

        # Small drift < 10% suppressed by ordinary damper (and cash < 10% suppresses micro greedy fill)
        tr_damp, _, _, _, _ = pt._rebalance_account(
            acct, {"sh601398": 0.38, "sh600036": 0.57}, quotes,
            sid="hs300_ultra", sname="⑧-股票腿 HS300-Ultra",
            trade_date="2027-01-08", time_bjt="14:44:00", reason="10% damper",
            is_stock=True, allow_trade=True, greedy_fill=True,
            default_buy_date="2027-01-08",
            micro_rebal_min_rmb=pt.HS300_MICRO_REBAL_MIN_RMB,
            micro_rebal_ratio=pt.HS300_MICRO_REBAL_MIN_RATIO,
        )
        self.assertEqual(tr_damp, [])

        # Shield bypass sells cleanly with stamp duty + FIFO dividend tax
        tr_sell, _, _, _, _ = pt._rebalance_account(
            acct, {"sh600036": 0.20}, quotes,
            sid="hs300_ultra", sname="⑧-股票腿 HS300-Ultra",
            trade_date="2027-01-15", time_bjt="14:44:00", reason="shield exit",
            is_stock=True, allow_trade=True, greedy_fill=False,
            default_buy_date="2027-01-08",
            micro_rebal_min_rmb=pt.HS300_MICRO_REBAL_MIN_RMB,
            micro_rebal_ratio=0.0,
        )
        stk_tr = next(t for t in tr_sell if t["code"] == "sh601398" and t["action"] == "SELL")
        self.assertGreater(stk_tr["commission"], pt._calc_commission(stk_tr["amount"]) + 10.0)
        self.assertIn("补扣红利税", stk_tr["reason"])

    def test_06_randomized_500_trial_wash_trade_cash_fifo_stress(self) -> None:
        """500 randomized trials on m4_ultra_wf & hs300_ultra: 0 wash, 0 neg cash, 0 FIFO/eq mismatch."""
        rng = random.Random(20270104)
        etf_codes = ["sh513100", "sh513500", "sh518880", "sh510300", "sh511360"]
        stk_codes = ["sh601398", "sh600036", "sh601088", "sz000651", "sh600900"]
        base_px = {
            "sh513100": 1.80, "sh513500": 2.20, "sh518880": 6.00, "sh510300": 4.20, "sh511360": 114.30,
            "sh601398": 7.00, "sh600036": 40.00, "sh601088": 42.00, "sz000651": 45.00, "sh600900": 28.00,
        }

        for mode in ("m4_ultra_wf", "hs300_ultra"):
            is_stk = mode == "hs300_ultra"
            universe = stk_codes if is_stk else etf_codes
            acct = pt._init_account(100000.0)
            t_dt = datetime(2027, 1, 4)

            for trial in range(250):
                t_dt += timedelta(days=1)
                td_s = t_dt.strftime("%Y-%m-%d")
                quotes = {}
                for c in universe:
                    px = base_px[c] * rng.uniform(0.88, 1.12)
                    up_l = px * 0.9995 if rng.random() < 0.08 else px * 1.10
                    dn_l = px * 1.0005 if rng.random() < 0.08 else px * 0.90
                    quotes[c] = _make_quote(c, px, spread=max(0.001, px * 0.001), up_limit=round(up_l, 3), down_limit=round(dn_l, 3))

                chosen = rng.sample(universe, rng.randint(0, min(4, len(universe))))
                raw_ws = [rng.uniform(0.1, 1.0) for _ in chosen]
                tot = sum(raw_ws) or 1.0
                scale = rng.choice([0.5, 0.75, 1.0])
                tw = {c: round((w / tot) * scale, 4) for c, w in zip(chosen, raw_ws)}

                trades, eq_now, mv_now, _, _ = pt._rebalance_account(
                    acct, tw, quotes,
                    sid=mode, sname=mode, trade_date=td_s, time_bjt="14:44:00",
                    reason=f"stress-{trial}", is_stock=is_stk,
                    allow_trade=(rng.random() < 0.85), greedy_fill=is_stk,
                    default_buy_date=td_s,
                    micro_rebal_min_rmb=pt.HS300_MICRO_REBAL_MIN_RMB if is_stk else pt.M4_ULTRA_MICRO_REBAL_MIN_RMB,
                    micro_rebal_ratio=pt.HS300_MICRO_REBAL_MIN_RATIO if is_stk else pt.M4_ULTRA_MICRO_REBAL_MIN_RATIO,
                )

                sold = {t["code"] for t in trades if t["action"] == "SELL"}
                bought = {t["code"] for t in trades if t["action"] == "BUY"}
                self.assertEqual(sold & bought, set(), f"{mode} trial {trial}: wash trade {sold & bought}")
                self.assertGreaterEqual(float(acct["cash"]), -1e-6)
                if is_stk:
                    for c, pos in acct["positions"].items():
                        lot_sum = sum(int(lt["shares"]) for lt in (pos.get("lots") or []))
                        self.assertEqual(lot_sum, int(pos["shares"]), f"FIFO mismatch {c}")
                calc_mv = sum(int(p["shares"]) * float(quotes[c]["price"]) for c, p in acct["positions"].items())
                self.assertAlmostEqual(mv_now, calc_mv, delta=0.05)
                self.assertAlmostEqual(eq_now, float(acct["cash"]) + calc_mv, delta=0.05)

    def test_07_dashboard_zero_511010_and_email_and_fault_isolation(self) -> None:
        """Dashboard renders valid DOM/IDs, Option 2 data (zero sh511010), clean email & fault isolation."""
        out_path = Path(generate_dashboard())
        expected_path = cfg.DOCS_DIR / "index.html"
        self.assertEqual(out_path.resolve(), expected_path.resolve())
        html_txt = expected_path.read_text(encoding="utf-8")
        for needle in (
            'id="tab-ultra8"',
            'id="u8-freq-tradeoff-box"',
            'id="u8-vs7-delta-table"',
            'id="c7c-strat-s8"',
            'id="c7c-strat-s7"',
            'id="struct-strat-s8"',
            'id="m4s-strat-s8"',
            "combo8_return_contrib",
            "操作频率",
            'id="mp-view-etf"',
            'id="mp-view-stock"',
            'id="u8-live-svg"',
            'id="u8l-btn-etf"',
            'id="u8l-btn-stock"',
            "纯结构三核 · 核周五+卫三五 · 6%防碎单 · 无长债",
            "大白话看懂：策略⑧ 和 策略⑦ 到底哪里不一样？",
            "关键数据正面对比：🚀⑦ 低频双核Pro vs 💎⑧ 中频错峰Ultra",
            'id="tab-archive"',
            'id="paper-observer-kpis"',
            'id="mp-view-dual"',
            "dual_main",
            "中频错峰",
            "6%防碎单",
            "核周五",
            "19.15%",
            "26.23%",
            "25.65%",
            "193.3",
            "row-combo-u8",
            "g-ultra8",
            "imbuBanner",
            "对照 / 旧版 19y (年化/MDD/Sh)",
        ):
            self.assertIn(needle, html_txt)
        html_ui_only = re.sub(r"const DATA = .*?;\r?\n", "", html_txt, count=1, flags=re.S)
        for stale in ("七大策略", "七策略", "四策略", "五策略", "(N5)", "5%阻尼", "5%阻", "💎⑧ 错峰 Ultra", "💎⑧ 方案2", "222.5笔", "78.9天", "78.9 天", "34.2x"):
            self.assertNotIn(stale, html_ui_only)
        for stale_full in ("5%防碎单", "M4-Ultra错峰", "周三+周五错峰"):
            self.assertNotIn(stale_full, html_txt)

        # Ensure sh511010 does NOT leak into live holdings/positions or universe metadata
        m_js = re.search(r"<script>\s*(.*)\s*</script>", html_txt, flags=re.S)
        self.assertIsNotNone(m_js)
        js_code = m_js.group(1)
        html_ids = set(re.findall(r'\bid="([^"]+)"', html_txt))
        js_ids = {x for x in re.findall(r'getElementById\("([^"]+)"\)', js_code) if not x.endswith("-")}
        self.assertEqual(sorted(i for i in js_ids if i not in html_ids), [])

        # Permanent real V8 JS syntax & render guard (uses node if present, else headless Chrome/Edge)
        node_bin = shutil.which("node")
        if node_bin:
            js_chk = subprocess.run([node_bin, "--check"], input=js_code, text=True, capture_output=True, timeout=15)
            self.assertEqual(js_chk.returncode, 0, msg=js_chk.stderr)
        else:
            browser_bin = next(
                (
                    p for p in (
                        shutil.which("chrome"),
                        shutil.which("msedge"),
                        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
                        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
                        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
                    )
                    if p and Path(p).exists()
                ),
                None,
            )
            if browser_bin:
                br_res = subprocess.run(
                    [
                        browser_bin,
                        "--headless=new",
                        "--disable-gpu",
                        "--no-sandbox",
                        "--enable-logging=stderr",
                        "--v=0",
                        "--dump-dom",
                        expected_path.resolve().as_uri(),
                    ],
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=25,
                )
                self.assertEqual(br_res.returncode, 0, msg=br_res.stderr)
                for bad_tok in ("Uncaught", "SyntaxError", "ReferenceError", "TypeError"):
                    self.assertNotIn(bad_tok, br_res.stderr)
                    self.assertNotIn(bad_tok, br_res.stdout)
                self.assertNotIn("加载中...", br_res.stdout)
                m4_int_str = str(int(json.loads((cfg.PAPER_DIR / "multi_state.json").read_text(encoding="utf-8"))["accounts"]["m4_ultra_wf"]["prev_equity"]))
                for dom_needle in ("g-ultra8", "row-combo-u8", m4_int_str):
                    self.assertIn(dom_needle, br_res.stdout)

        m_data = re.search(r"const DATA = (\{.*\});", js_code)
        self.assertIsNotNone(m_data)
        data_obj = json.loads(m_data.group(1))
        self.assertNotIn("sh511010", json.dumps(data_obj.get("multi_paper") or {}))
        self.assertNotIn("sh511010", json.dumps(data_obj.get("universe_meta") or {}))
        self.assertNotIn("NaN", json.dumps(data_obj.get("strategy8") or {}))
        eq_pts = (data_obj.get("multi_paper") or {}).get("equity_curve") or []
        self.assertGreaterEqual(len(eq_pts), 10)
        for pt_row in eq_pts:
            for col in ("combo_ultra_equity", "m4_ultra_wf_equity", "hs300_ultra_equity"):
                self.assertGreater(float(pt_row[col]), 90000.0)
        self.assertEqual(((data_obj.get("strategy8") or {}).get("live") or {}).get("signal_date"), "2026-12-31")

        # Email rendering (live S8 payload + Section 3 parity + imbalance subject + isolated crash alert)
        replay = rdp._build_replay_result_for_test()
        m4_st = json.loads((cfg.PAPER_DIR / "multi_state.json").read_text(encoding="utf-8"))["accounts"]["m4_ultra_wf"]
        replay["summary_by_strat"]["m4_ultra_wf"] = {
            "name": "⑧-ETF腿 M4-Ultra中频错峰", "equity": float(m4_st["prev_equity"]),
            "cum_ret": round(float(m4_st["prev_equity"]) / cfg.INITIAL_PAPER_CAPITAL - 1.0, 6),
            "daily_ret": -0.010564, "dd": -0.016301, "trades_count": 0, "trades": [],
            "actual_holding": "513500 87% + 510880 13%", "actual_detail": "标普500 87% + 红利 13%",
        }
        replay["summary_by_strat"]["hs300_ultra"] = {
            "name": "⑧-股票腿 HS300-Ultra", "equity": 102084.14, "cum_ret": 0.020841,
            "daily_ret": -0.010027, "dd": -0.010027, "trades_count": 0, "trades": [],
            "actual_holding": "601838 30.7% + 000651 30.2%", "actual_detail": "成都银行 30.7% + 格力电器 30.2%",
        }
        replay["strategy8_result"] = {
            "status": "EXECUTED",
            "live": {
                "m4_ultra": {"weights": {"sh513500": 0.87, "sh510880": 0.13}, "w_wed": {"sh513500": 1.0}, "w_fri": {"sh513500": 0.74, "sh510880": 0.26}},
                "hs300_ultra": {"comparison": [{"rank": 1, "name": "成都银行", "symbol": "601838", "sector": "银行", "price": 21.55, "dy_pct": 6.54, "w_s6": 0.2721, "w_s8": 0.3071}]},
            },
        }
        subj, txt_b, html_b = pt.build_notification_email(replay, is_heartbeat=True)
        self.assertIn("⑧", html_b)
        self.assertIn("#ultra8", html_b)
        self.assertIn("中频错峰", html_b)
        self.assertIn("6%防碎单", html_b)
        self.assertIn("核周五+卫三五", html_b)
        self.assertNotIn("5%防碎单", html_b)
        self.assertIn("⑧-ETF腿当前持仓", html_b)
        self.assertIn("⑧-股票腿当前持仓", html_b)
        self.assertIn("成都银行", html_b)
        self.assertNotIn("511010", html_b)
        self.assertNotIn("⑧-ETF腿当前持仓（周三+周五错峰 · 2%防碎单", html_b)
        for stale in ("七大策略", "七策略", "四策略", "五策略"):
            self.assertNotIn(stale, subj)
            self.assertNotIn(stale, txt_b)
            self.assertNotIn(stale, html_b)
        sec3_txt = txt_b.split("=== 三、八大策略")[1]
        self.assertIn("⑧-ETF腿 M4-Ultra中频错峰", sec3_txt)
        self.assertIn("⑧-股票腿 HS300-Ultra", sec3_txt)
        self.assertTrue(len(subj) > 5 and len(txt_b) > 100)

        # Imbalance prefix test for Strategy 8
        replay_imb = dict(replay)
        replay_imb["summary_by_strat"] = dict(replay["summary_by_strat"])
        replay_imb["summary_by_strat"]["m4_ultra_wf"] = dict(replay["summary_by_strat"]["m4_ultra_wf"], trades_count=0, trades=[])
        replay_imb["summary_by_strat"]["hs300_ultra"] = dict(replay["summary_by_strat"]["hs300_ultra"], trades_count=0, trades=[])
        replay_imb["executed_trades"] = []
        cu_imb = pt.compute_combo_balance(125000.0, 80000.0, m4_label="⑧-ETF腿", light_label="⑧-股票腿")
        subj_imb, txt_imb, html_imb = pt.build_notification_email(replay_imb, combo_ultra_balance=cu_imb)
        self.assertIn("仓位失衡⑧61/39", subj_imb)
        self.assertIn("⑧ 双核Ultra中频错峰 50/50 仓位失衡提醒", txt_imb)
        self.assertIn("⑧ 双核Ultra中频错峰 50/50 仓位失衡提醒", html_imb)

        replay_err = dict(replay)
        replay_err["strategy8_result"] = {"status": "ERROR", "error": "boom-s8"}
        subj_e, txt_e, html_e = pt.build_notification_email(replay_err)
        self.assertIn("策略⑧ 双核Ultra模型异常", txt_e)
        self.assertIn("策略⑧ 双核Ultra模型异常", html_e)
        self.assertIn("数据更新异常", subj_e)

        # Isolated Strategy 8 runtime exception does not crash ①–⑦
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            fake_codes = list(dict.fromkeys([e.code for e in cfg.ETF_UNIVERSE] + [cfg.CSI_DIV_ETF_CODE]))
            fake_quotes = {c: _make_quote(c, 5.0) for c in fake_codes}
            for c in fake_quotes:
                fake_quotes[c]["quote_date"] = "2027-01-04"
                fake_quotes[c]["source"] = "tencent"
            idx = pd.Index(pd.bdate_range(end="2027-01-04", periods=60).strftime("%Y-%m-%d"))
            cols = [e.code for e in cfg.ETF_UNIVERSE]
            ones = pd.DataFrame(5.0, index=idx, columns=cols)
            fake_panel = {"close": ones, "high": ones, "low": ones, "open": ones, "premium": pd.DataFrame(0.0, index=idx, columns=cols)}

            class _FakeRes:
                def __init__(self, w: float = 0.5) -> None:
                    self.weights = pd.DataFrame(0.0, index=idx, columns=cols)
                    self.weights["sh510300"] = w
                    self.regime = pd.Series("BASE", index=idx)
                    self.reasons = pd.Series("mock", index=idx)

            fake_aw_cfg = {
                "daily_winner": {"family": "m1", "params": {"ma_window": 30, "mom_window": 20}},
                "weekly_winner": {"family": "m4", "params": {"ma_window": 30, "mom_window": 20}},
            }
            dh.reset_data_health()
            with mock.patch.object(pt, "MULTI_STATE_PATH", td_p / "multi_state.json"), mock.patch.object(
                pt, "MULTI_EQUITY_PATH", td_p / "multi_equity_curve.csv"
            ), mock.patch.object(pt, "MULTI_DECISIONS_PATH", td_p / "multi_decisions.csv"), mock.patch.object(
                pt, "MULTI_TRADES_PATH", td_p / "multi_trades.csv"
            ), mock.patch.object(pt, "SNAPSHOTS_PATH", td_p / "snapshots.csv"), mock.patch.object(
                s8, "STRATEGY8_STATE_PATH", td_p / "strategy8_ultra_state.json"
            ), mock.patch.object(pt, "fetch_realtime_quotes", return_value=fake_quotes), mock.patch.object(
                pt, "validate_live_quotes", return_value=None
            ), mock.patch.object(pt, "build_live_panel", return_value=fake_panel), mock.patch.object(
                pt, "fetch_nasdaq_index_history", return_value=pd.DataFrame()
            ), mock.patch.object(pt, "_load_strategy_configs", return_value=(fake_aw_cfg, {"winner_params": {}})), mock.patch.object(
                pt, "generate_all_weather_strategy", return_value=_FakeRes(0.5)
            ), mock.patch.object(pt, "_compute_live_s15_signal", return_value=(0.0, "CASH", 7.0, 0.5, "mock s15")), mock.patch(
                "etf_quant.ah_signal_model.run_ah_signal_cycle", side_effect=RuntimeError("skip ah")
            ), mock.patch("etf_quant.hs300_div_model.run_hs300_div_cycle", side_effect=RuntimeError("skip hs")), mock.patch.object(
                s8, "generate_m4_ultra_wedfri_signal", side_effect=RuntimeError("injected-s8-boom")
            ), mock.patch("etf_quant.entry_index.update_and_evaluate_entry_index", side_effect=RuntimeError("skip ei")):
                out = pt.run_multi_paper_trade(force=True, reset=False)

            self.assertEqual(out["strategy8_result"]["status"], "ERROR")
            self.assertIn("m1_daily", out["summary_by_strat"])
            self.assertIn("m4_weekly", out["summary_by_strat"])
            self.assertIn("s15_dividend", out["summary_by_strat"])
            self.assertIn("strategy8_model", [it.get("component") for it in (out.get("data_health") or {}).get("issues", [])])


if __name__ == "__main__":
    unittest.main()
