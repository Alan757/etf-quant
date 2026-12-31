"""6-scenario chaos stress test suite (fully isolated in temp dirs, zero live network, zero repo mutations)."""

from __future__ import annotations

import contextlib
import json
import shutil
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

import etf_quant.ah_data_fetcher as ahf
import etf_quant.ah_signal_model as ahm
import etf_quant.config as cfg
import etf_quant.csi_dividend as csid
import etf_quant.data_fetcher as dfet
import etf_quant.data_health as dh
import etf_quant.entry_index as ei
import etf_quant.hs300_div_fetcher as hsf
import etf_quant.hs300_div_model as hsm
import etf_quant.paper_trader as pt
import scripts.evening_backfill as eb

BJT = timezone(timedelta(hours=8))


def _valid_kl(dates: list[str], base: float = 10.0) -> pd.DataFrame:
    vals = [round(base + i * 0.02, 4) for i in range(len(dates))]
    return pd.DataFrame(
        {
            "date": dates,
            "open": vals,
            "close": vals,
            "high": [v * 1.01 for v in vals],
            "low": [v * 0.99 for v in vals],
            "raw_open": vals,
            "raw_close": vals,
            "raw_high": [v * 1.01 for v in vals],
            "raw_low": [v * 0.99 for v in vals],
            "volume": [10000.0] * len(dates),
            "turnover": [v * 1e6 for v in vals],
        }
    )


class TestChaosStressSuite(unittest.TestCase):
    def setUp(self) -> None:
        dh.reset_data_health()
        hsf.reset_hs300_circuit_breakers()

    def tearDown(self) -> None:
        hsf.reset_hs300_circuit_breakers()

    def test_chaos_01_corrupt_and_zero_byte_cache_apocalypse(self) -> None:
        tmp = Path(tempfile.mkdtemp(prefix="chaos_corrupt_"))
        try:
            ah_dir = tmp / "ah"
            hs_dir = tmp / "hs300_div"
            ah_dir.mkdir()
            hs_dir.mkdir()

            # Write corrupted / 0-byte / header-only / binary-garbage cache files
            (tmp / "sh513500.csv").write_bytes(b"")
            (tmp / "nav_513100.csv").write_bytes(b"\x00\xff\xfeCORRUPT")
            (tmp / "us_IXIC.csv").write_text("date,open,close,high,low,volume\n", encoding="utf-8")
            (tmp / "csi_H00922.csv").write_bytes(b"")
            (ah_dir / "bond_yields.csv").write_text("date,cn10y\nbad,row,extra,cols\n", encoding="utf-8")
            (ah_dir / "kline_sh600036.csv").write_bytes(b"")
            (ah_dir / "div_600036.csv").write_text("not,a,dividend,csv\n1,2\n", encoding="utf-8")
            (ah_dir / "fin_a_600036.csv").write_bytes(b"")
            (hs_dir / "hs300_constituents.json").write_text("{broken json!!!", encoding="utf-8")

            good_dates = ["2014-01-02", "2026-12-23", "2026-12-24"]
            good_etf = _valid_kl(["2026-12-23", "2026-12-24"], base=2.6)
            good_ix = _valid_kl(good_dates, base=25000.0)[["date", "open", "close", "high", "low", "volume"]]
            good_nav = pd.DataFrame({"date": ["2026-12-24"], "dwjz": [1.869], "eq_ret": [0.004]})
            good_bond = pd.DataFrame({"date": ["2026-12-24"], "cn10y": [1.54], "us10y": [4.1]})
            good_div = pd.DataFrame({"report_date": ["2026-06-30"], "notice_date": ["2026-06-30"], "ex_date": ["2026-06-30"], "dps_rmb": [2.0]})
            good_fin = pd.DataFrame({"report_date": ["2026-09-30"], "notice_date": ["2026-11-01"], "eps": [3.0], "bps": [30.0], "roe": [10.0], "profit_yoy": [5.0], "ocf_to_np": [1.1]})
            good_cons = [{"symbol": f"60{i:04d}", "code": f"sh60{i:04d}", "name": f"股{i}", "sector_raw": ""} for i in range(1, 301)]

            class FakeCsiResp:
                def raise_for_status(self) -> None:
                    pass

                def json(self) -> dict:
                    return {
                        "data": [
                            {"tradeDate": "20261224", "close": 12152.73, "open": 12100.0, "high": 12200.0, "low": 12050.0, "tradingValue": 414.2, "peg": 9.08}
                        ]
                    }

            with contextlib.ExitStack() as stack:
                for mod, attr, val in [
                    (dfet, "DATA_CACHE_DIR", tmp),
                    (dfet, "_expected_latest_hist_date", "2026-12-24"),
                    (csid, "DATA_CACHE_DIR", tmp),
                    (ahf, "AH_CACHE_DIR", ah_dir),
                    (ahf, "FUND_META_PATH", ah_dir / "fund_meta.json"),
                    (ahf, "_expected_prev_biz_date", "2026-12-24"),
                    (hsf, "HS300_DIV_CACHE_DIR", hs_dir),
                    (hsf, "HS300_CONSTITUENTS_PATH", hs_dir / "hs300_constituents.json"),
                    (hsf, "HS300_STOCK_META_PATH", hs_dir / "meta.json"),
                ]:
                    if callable(val):
                        stack.enter_context(mock.patch.object(mod, attr, side_effect=val))
                    elif attr.startswith("_expected"):
                        stack.enter_context(mock.patch.object(mod, attr, return_value=val))
                    else:
                        stack.enter_context(mock.patch.object(mod, attr, val))
                stack.enter_context(mock.patch.object(dfet, "_fetch_tencent_kline_chunk", return_value=good_etf[["date", "open", "close", "high", "low", "volume"]]))
                stack.enter_context(mock.patch.object(dfet, "_request_with_retry", side_effect=RuntimeError("pingzhongdata down")))
                stack.enter_context(mock.patch.object(dfet, "_fetch_fund_nav_lsjz", return_value=good_nav))
                stack.enter_context(mock.patch.object(dfet, "_fetch_yahoo_ixic_tail", return_value=good_ix))
                def _routed_get(url: str, *args, **kwargs):
                    if "csindex.com.cn" in str(url):
                        return FakeCsiResp()
                    raise RuntimeError("EM down")

                stack.enter_context(mock.patch.object(csid.requests, "get", side_effect=_routed_get))
                stack.enter_context(mock.patch.object(ahf, "_em_paginate", side_effect=RuntimeError("EM down")))
                stack.enter_context(mock.patch.object(ahf, "_fetch_bond_yields_chinamoney", return_value=good_bond))
                stack.enter_context(mock.patch.object(ahf, "_fetch_tencent_kline_chunk", return_value=good_etf[["date", "open", "close", "high", "low", "volume"]]))
                stack.enter_context(mock.patch.object(ahf, "_fetch_a_dividends_sina", return_value=good_div))
                stack.enter_context(mock.patch.object(ahf, "_fetch_a_financials_sina", return_value=good_fin))
                stack.enter_context(mock.patch.object(hsf, "_fetch_hs300_constituents_sina", return_value=good_cons))
                e_df = dfet.fetch_etf_history("sh513500", use_cache=True)
                n_df = dfet.fetch_fund_nav_history("513100", use_cache=True)
                with mock.patch.object(dfet, "_fetch_tencent_kline_chunk", side_effect=RuntimeError("TX down")):
                    ix_df = dfet.fetch_nasdaq_index_history(use_cache=True)
                c_df = csid._fetch_csi_index("H00922", use_cache=True)
                b_df = ahf.fetch_bond_yields(use_cache=True)
                k_df = ahf.fetch_stock_kline("sh600036", use_cache=True)
                d_df = ahf.fetch_a_dividends("600036", use_cache=True)
                f_df = ahf.fetch_a_financials("600036", use_cache=True)
                cons = hsf.fetch_hs300_constituents(use_cache=True)

            self.assertEqual(str(e_df["date"].iloc[-1]), "2026-12-24")
            self.assertAlmostEqual(float(n_df["dwjz"].iloc[-1]), 1.869, places=3)
            self.assertEqual(str(ix_df["date"].iloc[-1]), "2026-12-24")
            self.assertEqual(str(c_df["date"].iloc[-1]), "2026-12-24")
            self.assertAlmostEqual(float(b_df["cn10y"].iloc[-1]), 1.54, places=2)
            self.assertEqual(str(k_df["date"].iloc[-1]), "2026-12-24")
            self.assertAlmostEqual(float(d_df["dps_rmb"].iloc[-1]), 2.0, places=2)
            self.assertAlmostEqual(float(f_df["roe"].iloc[-1]), 10.0, places=2)
            self.assertEqual(len(cons), 300)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_chaos_02_post_midnight_cron_delay_grace_window(self) -> None:
        tmp = Path(tempfile.mkdtemp(prefix="chaos_ev_"))
        try:
            cache_dir = tmp / "cache"
            ah_dir = cache_dir / "ah"
            hs_dir = cache_dir / "hs300_div"
            ah_dir.mkdir(parents=True)
            hs_dir.mkdir(parents=True)
            csv_txt = "date,close\n2026-12-24,1.0\n"
            for sp in cfg.ETF_UNIVERSE:
                (cache_dir / f"{sp.code}.csv").write_text(csv_txt, encoding="utf-8")
            (cache_dir / f"{cfg.GOV5Y_ETF_CODE}.csv").write_text(csv_txt, encoding="utf-8")
            (cache_dir / "us_IXIC.csv").write_text(csv_txt, encoding="utf-8")
            for cc in ("H00922", "000922", "H00300"):
                (cache_dir / f"csi_{cc}.csv").write_text(csv_txt, encoding="utf-8")
            (ah_dir / "bond_yields.csv").write_text("date,cn10y\n2026-12-24,1.54\n", encoding="utf-8")
            for sp in ahf.A_DIV_UNIVERSE:
                (ah_dir / f"kline_{sp.code}.csv").write_text(csv_txt, encoding="utf-8")
            (hs_dir / "kline_sz000651.csv").write_text(csv_txt, encoding="utf-8")
            (hs_dir / "hs300_constituents.json").write_text(json.dumps({"updated_date": "2026-12-25", "constituents": []}), encoding="utf-8")

            state_path = tmp / "multi_state.json"
            hs_state_path = tmp / "hs300_div_state.json"
            hs_state_path.write_text(json.dumps({"reset_overdue": False}), encoding="utf-8")
            state = {
                "last_run_date": "2026-12-25",
                "accounts": {"hs300_div20": {"positions": {"sz000651": {"shares": 100}}}},
                "last_data_health": {
                    "ok": False,
                    "urgent_send": True,
                    "urgent_count": 1,
                    "warn_count": 0,
                    "issues": [{"severity": "ERROR", "component": "hs300_kline", "title": "fail", "detail": "x"}],
                    "summary_line": "存在 1 项紧急异常",
                },
            }
            state_path.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
            fake_pool = [ahf.AssetSpec("sz000651", "000651", "格力", "HS300_DIV", "家电")]

            with mock.patch.object(eb, "MULTI_STATE_PATH", state_path), \
                 mock.patch.object(hsm, "HS300_STATE_PATH", hs_state_path), \
                 mock.patch.object(cfg, "DATA_CACHE_DIR", cache_dir), \
                 mock.patch.object(ahf, "AH_CACHE_DIR", ah_dir), \
                 mock.patch.object(hsf, "HS300_DIV_CACHE_DIR", hs_dir), \
                 mock.patch.object(hsf, "HS300_CONSTITUENTS_PATH", hs_dir / "hs300_constituents.json"), \
                 mock.patch.object(hsf, "load_active_pool_specs", return_value=(fake_pool, "2026-05", "2026-05-06")), \
                 mock.patch.object(eb, "send_smtp_email", return_value=True) as m_mail:
                # 1. Fri 21:30 -> BACKFILL for 2026-12-25
                p_fri = eb.inspect_evening_triggers(now_bjt=datetime(2026, 12, 25, 21, 30, tzinfo=BJT))
                self.assertEqual(p_fri["action"], "BACKFILL")
                self.assertEqual(p_fri["today_bjt"], "2026-12-25")

                # 2. Sat 02:30 (5h delayed cron) -> STILL BACKFILLS 2026-12-25 and heals!
                r_sat_early = eb.run_evening_backfill(now_bjt=datetime(2026, 12, 26, 2, 30, tzinfo=BJT))
                self.assertEqual(r_sat_early["status"], "BACKFILLED")
                self.assertEqual(r_sat_early["plan"]["today_bjt"], "2026-12-25")
                self.assertTrue(r_sat_early["health"]["evening_healed"])
                self.assertEqual(m_mail.call_count, 1)

                # 3. Sat 04:00 (after already healed) -> HEALTHY_SKIP, zero duplicate email
                r_sat_dup = eb.run_evening_backfill(now_bjt=datetime(2026, 12, 26, 4, 0, tzinfo=BJT))
                self.assertEqual(r_sat_dup["status"], "HEALTHY_SKIP")
                self.assertEqual(m_mail.call_count, 1)

                # 4. Sat 21:30, Sun 02:30, Mon 08:00 -> SKIP_NON_TRADING_DAY
                for dt_chk in (
                    datetime(2026, 12, 26, 21, 30, tzinfo=BJT),
                    datetime(2026, 12, 27, 2, 30, tzinfo=BJT),
                    datetime(2026, 12, 28, 8, 0, tzinfo=BJT),
                ):
                    self.assertEqual(eb.inspect_evening_triggers(now_bjt=dt_chk)["action"], "SKIP_NON_TRADING_DAY")
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_chaos_03_nan_quotes_and_malformed_dividend_dates(self) -> None:
        # validate_live_quotes must reject NaN price
        bad_q = {"sh510300": {"price": float("nan"), "prev_close": 4.0, "quote_date": "2026-12-25"}}
        with self.assertRaises(ValueError):
            dfet.validate_live_quotes(bad_q, required_codes=["sh510300"])

        # build_live_panel must carry forward previous close on NaN quote
        dates = pd.date_range("2026-12-18", periods=3, freq="B").strftime("%Y-%m-%d").tolist()
        base_mat = pd.DataFrame(
            {sp.code: [2.0, 2.1, 2.2] for sp in cfg.ETF_UNIVERSE},
            index=pd.Index(dates, name="date"),
        )
        fake_panel = {k: base_mat.copy() for k in ("close", "open", "high", "low", "raw_close", "turnover", "premium")}
        live_quotes = {
            sp.code: {
                "price": float("nan") if sp.code == "sh513500" else 2.3,
                "prev_close": 2.2,
                "open": 2.25,
                "high": 2.35,
                "low": 2.22,
                "turnover_rmb": 1e7,
                "premium_pct": 0.5,
                "quote_date": "2026-12-23",
            }
            for sp in cfg.ETF_UNIVERSE
        }
        with mock.patch.object(dfet, "load_market_panel", return_value=fake_panel):
            out_panel = dfet.build_live_panel(live_quotes, use_cache=True)
        self.assertTrue(np.isfinite(float(out_panel["close"].loc["2026-12-23", "sh513500"])))
        self.assertAlmostEqual(float(out_panel["close"].loc["2026-12-23", "sh513500"]), 2.2, places=4)

        # _append_live_quote_row handles NaN quote & empty DataFrame safely
        empty_df = pd.DataFrame()
        self.assertTrue(ahm._append_live_quote_row(empty_df, {"price": 10.0, "quote_date": "2026-12-25"}).empty)
        kl = _valid_kl(["2026-12-23", "2026-12-24"], base=10.0)
        res_nan = ahm._append_live_quote_row(kl, {"price": float("nan"), "quote_date": "2026-12-25"})
        self.assertEqual(len(res_nan), 2)

        # _compute_causal_ttm_dps ignores bad dates/NaN/negative DPS
        div_dirty = pd.DataFrame(
            {
                "report_date": ["2025-12-31", "2025-12-31", "2025-12-31", "2025-12-31"],
                "ex_date": ["--", "bad-date", "2026-06-15", "2026-06-16"],
                "dps_rmb": [1.0, 2.0, float("nan"), 1.5],
            }
        )
        ttm = ahm._compute_causal_ttm_dps(pd.Series(["2026-06-14", "2026-06-20"]), div_dirty)
        self.assertAlmostEqual(float(ttm[0]), 0.0, places=4)
        self.assertAlmostEqual(float(ttm[1]), 1.5, places=4)

    def test_chaos_04_long_holiday_gap_and_us_holiday_tolerance(self) -> None:
        tmp = Path(tempfile.mkdtemp(prefix="chaos_hol_"))
        try:
            dts = ["2014-01-02"] + pd.bdate_range("2025-12-01", periods=220).strftime("%Y-%m-%d").tolist()
            last_d = dts[-1]
            seed = _valid_kl(dts, base=24000.0)[["date", "open", "close", "high", "low", "volume"]]
            seed.to_csv(tmp / "us_IXIC.csv", index=False)

            # 3 calendar-day lag (US holiday weekend) -> NO WARN
            exp_3d = (pd.Timestamp(last_d) + pd.Timedelta(days=3)).strftime("%Y-%m-%d")
            dh.reset_data_health()
            with mock.patch.object(dfet, "DATA_CACHE_DIR", tmp), \
                 mock.patch.object(dfet, "_expected_latest_hist_date", return_value=exp_3d), \
                 mock.patch.object(dfet, "_fetch_tencent_kline_chunk", side_effect=RuntimeError("TX down")), \
                 mock.patch.object(dfet, "_fetch_yahoo_ixic_tail", side_effect=RuntimeError("YF down")), \
                 mock.patch.object(dfet, "_fetch_eastmoney_kline_raw", side_effect=RuntimeError("EM down")):
                dfet.fetch_nasdaq_index_history(use_cache=True)
            self.assertEqual(dh.summarize_data_health()["warn_count"], 0)

            # 5 calendar-day lag (beyond tolerance) -> non-urgent WARN
            exp_5d = (pd.Timestamp(last_d) + pd.Timedelta(days=5)).strftime("%Y-%m-%d")
            dh.reset_data_health()
            with mock.patch.object(dfet, "DATA_CACHE_DIR", tmp), \
                 mock.patch.object(dfet, "_expected_latest_hist_date", return_value=exp_5d), \
                 mock.patch.object(dfet, "_fetch_tencent_kline_chunk", side_effect=RuntimeError("TX down")), \
                 mock.patch.object(dfet, "_fetch_yahoo_ixic_tail", side_effect=RuntimeError("YF down")), \
                 mock.patch.object(dfet, "_fetch_eastmoney_kline_raw", side_effect=RuntimeError("EM down")):
                dfet.fetch_nasdaq_index_history(use_cache=True)
            h = dh.summarize_data_health()
            self.assertEqual(h["warn_count"], 1)
            self.assertFalse(h["urgent_send"])
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_chaos_05_high_concurrency_16_thread_atomic_writes(self) -> None:
        tmp = Path(tempfile.mkdtemp(prefix="chaos_thr_"))
        try:
            csv_p = tmp / "shared.csv"
            js_p = tmp / "shared.json"
            meta_p = tmp / "fund_meta.json"
            errs: list[Exception] = []
            lock = threading.Lock()

            def worker(idx: int) -> None:
                try:
                    dfet.atomic_to_csv(pd.DataFrame({"date": ["2026-12-24"], "v": [idx]}), csv_p)
                    hsf._atomic_write_json(js_p, {"worker": idx})
                    hsf._save_fund_meta(f"k_{idx:02d}", "2026-12-25")
                except Exception as exc:
                    with lock:
                        errs.append(exc)

            with mock.patch.object(hsf, "HS300_DIV_CACHE_DIR", tmp), \
                 mock.patch.object(hsf, "HS300_FUND_META_PATH", meta_p):
                with ThreadPoolExecutor(max_workers=16) as pool:
                    list(pool.map(worker, range(32)))

            self.assertEqual(errs, [], f"concurrent write errors: {errs}")
            self.assertEqual(len(list(tmp.glob("*.tmp"))), 0)
            self.assertEqual(len(pd.read_csv(csv_p)), 1)
            self.assertIn("worker", json.loads(js_p.read_text(encoding="utf-8")))
            meta = json.loads(meta_p.read_text(encoding="utf-8"))
            self.assertEqual(len(meta), 32)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_chaos_06_entry_index_and_email_under_isolated_strategy_crash(self) -> None:
        # Entry index must degrade gracefully when hs_live=None
        res = ei.update_and_evaluate_entry_index(trade_date="2026-12-25", eq_df=None, hs_live=None, persist=False)
        if res is not None:
            self.assertIn("score", res)
            self.assertTrue(np.isfinite(float(res["score"])))

        # Notification email must render cleanly with Strategy 4 ERROR + Strategy 6 warning + delayed banner
        fake_res = {
            "status": "EXECUTED",
            "trade_date": "2026-12-25",
            "time_bjt": "2026-12-25 15:10:00",
            "is_delayed": True,
            "quote_source": "sina",
            "executed_trades": [],
            "summary_by_strat": {
                sid: {
                    "id": sid,
                    "name": sname,
                    "equity": 100000.0,
                    "cum_ret": 0.0,
                    "daily_ret": 0.0,
                    "dd": 0.0,
                    "regime": "HOLD",
                    "before_holding": "100% 现金",
                    "before_detail": "100% 现金",
                    "target_holding": "100% 现金",
                    "actual_holding": "100% 现金",
                    "actual_detail": "100% 现金",
                    "trades": [],
                    "trades_count": 0,
                    "skipped_limits": [],
                    "reason": "ok",
                }
                for sid, sname in pt.STRATEGY_SPECS
            },
            "combo_summary": {"id": "combo_m4_ah", "name": "⑤", "formula": "", "equity": 100000.0, "cum_ret": 0.0, "daily_ret": 0.0, "dd": 0.0},
            "combo_v2_summary": {"id": "combo_m4_hs300", "name": "⑦", "formula": "", "equity": 100000.0, "cum_ret": 0.0, "daily_ret": 0.0, "dd": 0.0},
            "bench_summary": {k: {"equity": 100000.0, "cum_ret": 0.0, "daily_ret": 0.0, "dd": 0.0} for k, _, _ in pt.BENCH_SPECS + [("bench_ixic", "", "")]},
            "prem_513100": 1.0,
            "prem_513500": 0.5,
            "prem_spread": 0.5,
            "entry_index": res,
            "data_health": {
                "ok": False,
                "urgent_send": True,
                "urgent_count": 1,
                "warn_count": 1,
                "issues": [
                    {"severity": "ERROR", "component": "ah_model", "title": "策略④ 异常（已隔离）", "detail": "simulated crash", "urgent": True, "count": 1},
                    {"severity": "WARN", "component": "hs300_kline", "title": "策略⑥ 单只滞后", "detail": "sh600036", "urgent": False, "count": 1},
                ],
                "summary_line": "存在 1 项紧急异常、1 项一般提示",
            },
        }
        subj, txt, htm = pt.build_notification_email(
            fake_res,
            is_delayed=True,
            is_heartbeat=True,
            ah_result={"status": "ERROR", "error": "simulated crash", "events": {"triggered": []}},
            hs300_result={"status": "EXECUTED", "events": {"triggered": []}},
        )
        self.assertTrue(len(subj) > 0 and len(txt) > 50 and len(htm) > 200)
        self.assertIn("数据", subj + htm)
        self.assertTrue(("延迟" in htm) or ("收盘" in htm))

    def test_chaos_07_worst_case_blackhole_timeout_budget(self) -> None:
        # Part A: ETF CB stops redundant dead-host stalls across 14 ETFs and held ETFs try healthy Yahoo FIRST
        tmp = Path(tempfile.mkdtemp(prefix="chaos_cb_"))
        try:
            dfet.reset_etf_circuit_breakers()
            dh.reset_data_health()
            dates = pd.date_range("2025-12-01", periods=220, freq="B").strftime("%Y-%m-%d").tolist()
            old_last = dates[-1]
            next_dt = (pd.Timestamp(old_last) + pd.offsets.BDay(1)).strftime("%Y-%m-%d")
            for sp in cfg.ETF_UNIVERSE:
                _valid_kl(dates, base=2.5).to_csv(tmp / f"{sp.code}.csv", index=False)
            yf_tail = _valid_kl([old_last, next_dt], base=2.5 + 219 * 0.02)
            tx_calls = [0]
            sina_calls = [0]

            def dead_tx(*a, **k):
                tx_calls[0] += 1
                raise RuntimeError("TX blackhole")

            def dead_sina(*a, **k):
                sina_calls[0] += 1
                raise RuntimeError("Sina blackhole")

            with mock.patch.object(dfet, "DATA_CACHE_DIR", tmp), \
                 mock.patch.object(dfet, "_expected_latest_hist_date", return_value=next_dt), \
                 mock.patch.object(dfet, "_fetch_tencent_kline_chunk", side_effect=dead_tx), \
                 mock.patch.object(dfet, "_fetch_sina_plus_eastmoney_history", side_effect=dead_sina), \
                 mock.patch.object(dfet, "fetch_yahoo_stock_kline", return_value=yf_tail), \
                 mock.patch.object(dfet, "fetch_fund_nav_history", side_effect=RuntimeError("skip")):
                panel = dfet.load_market_panel(use_cache=True, priority_codes=["sh513500", "sh510880"])

            self.assertEqual(str(panel["close"].index[-1]), next_dt)
            # Threshold=3: CB opens after 3 non-held/held failures; must NOT hammer TX 14 times
            self.assertLessEqual(tx_calls[0], 5)
            self.assertLessEqual(sina_calls[0], 5)
            self.assertEqual(dh.summarize_data_health()["urgent_count"], 0)
        finally:
            dfet.reset_etf_circuit_breakers()
            shutil.rmtree(tmp, ignore_errors=True)

        # Part B: evening_backfill respects time_budget_sec=0.0, still saves state & sends receipt email
        tmp2 = Path(tempfile.mkdtemp(prefix="chaos_eb_"))
        try:
            cache_dir = tmp2 / "cache"
            ah_dir = cache_dir / "ah"
            hs_dir = cache_dir / "hs300_div"
            ah_dir.mkdir(parents=True)
            hs_dir.mkdir(parents=True)
            csv_txt = "date,close\n2026-12-20,1.0\n"
            for sp in cfg.ETF_UNIVERSE:
                (cache_dir / f"{sp.code}.csv").write_text(csv_txt, encoding="utf-8")
            (cache_dir / f"{cfg.GOV5Y_ETF_CODE}.csv").write_text(csv_txt, encoding="utf-8")
            (cache_dir / "us_IXIC.csv").write_text(csv_txt, encoding="utf-8")
            for cc in ("H00922", "000922", "H00300"):
                (cache_dir / f"csi_{cc}.csv").write_text(csv_txt, encoding="utf-8")
            (ah_dir / "bond_yields.csv").write_text("date,cn10y\n2026-12-20,1.54\n", encoding="utf-8")
            for sp in ahf.A_DIV_UNIVERSE:
                (ah_dir / f"kline_{sp.code}.csv").write_text(csv_txt, encoding="utf-8")
            (hs_dir / "kline_sz000651.csv").write_text(csv_txt, encoding="utf-8")
            (hs_dir / "hs300_constituents.json").write_text(json.dumps({"updated_date": "2026-12-25", "constituents": []}), encoding="utf-8")
            state_path = tmp2 / "multi_state.json"
            hs_state_path = tmp2 / "hs300_div_state.json"
            hs_state_path.write_text(json.dumps({"reset_overdue": False}), encoding="utf-8")
            state_path.write_text(
                json.dumps({"last_run_date": "2026-12-25", "accounts": {}, "last_data_health": {"ok": False, "warn_count": 1, "issues": []}}),
                encoding="utf-8",
            )
            fake_pool = [ahf.AssetSpec("sz000651", "000651", "格力", "HS300_DIV", "家电")]
            with mock.patch.object(eb, "MULTI_STATE_PATH", state_path), \
                 mock.patch.object(hsm, "HS300_STATE_PATH", hs_state_path), \
                 mock.patch.object(cfg, "DATA_CACHE_DIR", cache_dir), \
                 mock.patch.object(ahf, "AH_CACHE_DIR", ah_dir), \
                 mock.patch.object(hsf, "HS300_DIV_CACHE_DIR", hs_dir), \
                 mock.patch.object(hsf, "HS300_CONSTITUENTS_PATH", hs_dir / "hs300_constituents.json"), \
                 mock.patch.object(hsf, "load_active_pool_specs", return_value=(fake_pool, "2026-05", "2026-05-06")), \
                 mock.patch.object(dfet, "fetch_etf_history", side_effect=AssertionError("must not fetch past budget")), \
                 mock.patch.object(eb, "send_smtp_email", return_value=True) as m_mail:
                res = eb.run_evening_backfill(
                    now_bjt=datetime(2026, 12, 25, 21, 30, tzinfo=BJT),
                    time_budget_sec=0.0,
                )
            self.assertEqual(res["status"], "BACKFILLED")
            self.assertTrue(res["email_sent"])
            self.assertFalse(res["health"]["evening_healed"])
            comps = {it["component"] for it in res["health"]["issues"]}
            self.assertIn("evening_budget", comps)
            m_mail.assert_called_once()
        finally:
            shutil.rmtree(tmp2, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
