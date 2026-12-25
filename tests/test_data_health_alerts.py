"""Unit tests for data-update health tracking and urgent email alerting."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from etf_quant import hs300_div_fetcher as hdf
from etf_quant import hs300_div_model as hdm
from etf_quant import paper_trader as pt
from etf_quant.ah_data_fetcher import AssetSpec
from etf_quant.data_health import record_data_issue, reset_data_health, summarize_data_health


def _base_result(trade_date: str = "2026-12-23") -> dict:
    # 2026-12-23 is Wednesday (non-Friday), 0 trades
    smap = {}
    for sid, sname in pt.STRATEGY_SPECS:
        smap[sid] = {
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
            "reason": "稳态持有",
        }
    bal_ok = {
        "w_m4_pct": 50.0,
        "w_ah_pct": 50.0,
        "short_ratio": "50/50",
        "near_imbalance": False,
        "imbalanced": False,
        "severe": False,
        "urgent_send": False,
    }
    return {
        "status": "EXECUTED",
        "trade_date": trade_date,
        "time_bjt": f"{trade_date} 14:45:00",
        "is_delayed": False,
        "quote_source": "tencent",
        "executed_trades": [],
        "summary_by_strat": smap,
        "combo_summary": {"id": pt.COMBO_SPEC[0], "name": pt.COMBO_SPEC[1], "equity": 100000.0, "cum_ret": 0.0, "daily_ret": 0.0, "dd": 0.0, "balance": bal_ok},
        "combo_v2_summary": {"id": pt.COMBO_V2_SPEC[0], "name": pt.COMBO_V2_SPEC[1], "equity": 100000.0, "cum_ret": 0.0, "daily_ret": 0.0, "dd": 0.0, "balance": bal_ok},
        "bench_summary": {},
        "prem_513100": 1.0,
        "prem_513500": 0.5,
        "prem_spread": 0.5,
    }


class TestDataHealthAlerts(unittest.TestCase):
    def setUp(self) -> None:
        reset_data_health()

    def tearDown(self) -> None:
        reset_data_health()

    def test_01_hs300_constituents_failure_triggers_urgent_email(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            fake_cache = Path(td) / "hs300_constituents.json"
            fake_cons = [
                {"symbol": f"{i:06d}", "code": f"sh{i:06d}", "name": f"S{i}", "sector_raw": "银行"}
                for i in range(600000, 600300)
            ]
            fake_cache.write_text(
                json.dumps({"updated_date": "2026-11-01", "source": "em_bk0500", "constituents": fake_cons}),
                encoding="utf-8",
            )
            with (
                patch.object(hdf, "HS300_CONSTITUENTS_PATH", fake_cache),
                patch.object(hdf.requests, "get", side_effect=RuntimeError("network down")),
                patch.object(hdf.time, "sleep", return_value=None),
            ):
                got = hdf.fetch_hs300_constituents(use_cache=False)

            self.assertEqual(len(got), 300)
            dh = summarize_data_health()
            self.assertTrue(dh["urgent_send"])
            self.assertEqual(dh["urgent_count"], 1)
            self.assertIn("沪深300成分股名单", dh["issues"][0]["title"])

            res = _base_result("2026-12-23")
            res["data_health"] = dh
            captured: dict[str, str] = {}

            def _fake_send(subj: str, txt: str, htm: str) -> bool:
                captured["subject"] = subj
                captured["text"] = txt
                captured["html"] = htm
                return True

            with (
                patch.object(pt, "send_smtp_email", side_effect=_fake_send),
                patch.object(pt, "get_human_commit_inactivity", return_value={"warn": False, "urgent_send": False, "days_since": 1, "days_left": 59, "last_human_date": "2026-12-22"}),
                patch.object(pt, "get_cron_pat_expiry", return_value={"valid": True, "warn": False, "urgent_send": False, "days_left": 300, "expire_date": "2027-12-22"}),
                patch.dict(pt.os.environ, {"NOTIFY_MODE": "trades_only", "WEEKLY_HEARTBEAT": "true"}, clear=False),
            ):
                out = pt.send_trade_notification(res)

            self.assertTrue(out["sent"])
            self.assertIn("⚠️数据更新异常", captured["subject"])
            self.assertIn("沪深300成分股名单", captured["subject"])
            self.assertIn("数据源更新异常预警", captured["html"])
            self.assertIn("数据源更新异常预警", captured["text"])

    def test_02_hs300_pool_reset_failure_triggers_urgent_email(self) -> None:
        pool_specs = [AssetSpec(f"sh60000{i}", f"60000{i}", f"Test{i}", "HS300_DIV", "银行", is_bank=True) for i in range(4)]
        with (
            patch.object(hdm, "load_active_pool_specs", return_value=(pool_specs, "2026-05", "2026-05-06")),
            patch.object(hdm, "fetch_hs300_constituents", return_value=[]),
            patch.object(hdm, "load_hs300_active_dataset", return_value=({"bonds": None, "assets": {}}, {})),
            patch.object(hdm, "evaluate_hs300_live_signals", return_value={
                "model_id": hdm.MODEL_ID,
                "model_name": hdm.MODEL_DISPLAY_NAME,
                "rebal_days": 20,
                "signal_date": "2027-01-04",
                "generated_at_bjt": "2027-01-04 14:45:00",
                "pool_reset_tag": "2026-05",
                "next_reset_hint": "2027-05 首个交易日",
                "last_rebal_date": "2026-12-17",
                "days_since_rebal": 10,
                "days_to_next_rebal": 10,
                "dd_250_pct": 0.0,
                "dd_brake_active": False,
                "pool_dvol20_pct": 5.0,
                "dvol_breaker_active": False,
                "target_equity_exposure": 1.0,
                "macro": {"bond_date": "2027-01-04", "cn10y": 1.5},
                "raw_weights": {},
                "trimmed_codes": [],
                "pool_index_history": {},
                "pool_ret_history": {},
                "events": {"triggered": [], "should_email": False, "is_init": False},
                "signals": [],
            }),
            patch.object(hdm, "datetime") as mock_dt,
        ):
            from datetime import datetime
            mock_dt.now.return_value = datetime(2027, 1, 4, 14, 45, 0, tzinfo=hdm.BJT)
            hdm.run_hs300_div_cycle(force=True, use_cache=True, dry_run=True)

        dh = summarize_data_health()
        self.assertTrue(dh["urgent_send"])
        self.assertEqual(dh["issues"][0]["component"], "hs300_pool_reset")
        self.assertIn("2027-01", dh["issues"][0]["title"])

    def test_03_isolated_strategy_error_triggers_email(self) -> None:
        res = _base_result("2026-12-23")
        captured: dict[str, str] = {}
        with (
            patch.object(pt, "send_smtp_email", side_effect=lambda s, t, h: (captured.update(subject=s, text=t, html=h) or True)),
            patch.object(pt, "get_human_commit_inactivity", return_value={"warn": False, "urgent_send": False, "days_since": 1, "days_left": 59, "last_human_date": "2026-12-22"}),
            patch.object(pt, "get_cron_pat_expiry", return_value={"valid": True, "warn": False, "urgent_send": False, "days_left": 300, "expire_date": "2027-12-22"}),
            patch.dict(pt.os.environ, {"NOTIFY_MODE": "trades_only", "WEEKLY_HEARTBEAT": "true"}, clear=False),
        ):
            out = pt.send_trade_notification(res, hs300_result={"status": "ERROR", "error": "HS300 timeout", "events": {"triggered": []}})
        self.assertTrue(out["sent"])
        self.assertIn("⚠️数据更新异常", captured["subject"])
        self.assertIn("策略⑥", captured["html"])

    def test_04_batch_escalation_and_no_spam_on_single_warn(self) -> None:
        record_data_issue("WARN", "ah_div", "策略④ 个股分红记录更新失败", "600036 timeout", urgent=False, item_key="600036")
        record_data_issue("WARN", "ah_div", "策略④ 个股分红记录更新失败", "601398 timeout", urgent=False, item_key="601398")
        dh2 = summarize_data_health()
        self.assertFalse(dh2["urgent_send"])
        self.assertEqual(dh2["warn_count"], 1)
        self.assertEqual(dh2["issues"][0]["count"], 2)

        # Adding 3rd distinct stock escalates automatically to urgent ERROR
        record_data_issue("WARN", "ah_div", "策略④ 个股分红记录更新失败", "600900 timeout", urgent=False, item_key="600900")
        dh3 = summarize_data_health()
        self.assertTrue(dh3["urgent_send"])
        self.assertEqual(dh3["urgent_count"], 1)
        self.assertEqual(dh3["issues"][0]["severity"], "ERROR")
        self.assertIn("(3只)", dh3["issues"][0]["title"])

    def test_05_clean_run_has_no_alert_banner(self) -> None:
        dh = summarize_data_health()
        self.assertTrue(dh["ok"])
        self.assertFalse(dh["urgent_send"])
        res = _base_result("2026-12-23")
        res["data_health"] = dh
        with (
            patch.object(pt, "get_human_commit_inactivity", return_value={"warn": False, "urgent_send": False, "days_since": 1, "days_left": 59, "last_human_date": "2026-12-22"}),
            patch.object(pt, "get_cron_pat_expiry", return_value={"valid": True, "warn": False, "urgent_send": False, "days_left": 300, "expire_date": "2027-12-22"}),
        ):
            subj, txt, htm = pt.build_notification_email(res, is_heartbeat=True, data_health=dh)
        self.assertNotIn("⚠️数据更新异常", subj)
        self.assertNotIn("数据源更新异常预警", htm)
        self.assertNotIn("数据源更新提示", htm)
        self.assertIn("数据更新：全部正常", htm)

    def test_06_hs300_kline_reuses_ah_cache_and_falls_back_to_eastmoney(self) -> None:
        import pandas as pd

        dates_old = pd.bdate_range("2025-11-01", periods=220).strftime("%Y-%m-%d").tolist()
        dates_fresh = pd.bdate_range("2025-11-01", periods=222).strftime("%Y-%m-%d").tolist()

        def _mk_kl(dts: list[str], hfq_mult: float = 1.0) -> pd.DataFrame:
            return pd.DataFrame({
                "date": dts,
                "raw_open": [10.0] * len(dts),
                "raw_close": [10.0] * len(dts),
                "raw_high": [10.2] * len(dts),
                "raw_low": [9.8] * len(dts),
                "volume": [1000.0] * len(dts),
                "open": [10.0 * hfq_mult] * len(dts),
                "close": [10.0 * hfq_mult] * len(dts),
                "high": [10.2 * hfq_mult] * len(dts),
                "low": [9.8 * hfq_mult] * len(dts),
                "turnover": [1000000.0] * len(dts),
            })

        with tempfile.TemporaryDirectory() as td:
            hs_dir = Path(td) / "hs"
            ah_dir = Path(td) / "ah"
            hs_dir.mkdir()
            ah_dir.mkdir()
            # Layer 2: AH cache is fresher than HS300 -> 0 network calls
            _mk_kl(dates_old).to_csv(hs_dir / "kline_sh601225.csv", index=False)
            _mk_kl(dates_fresh).to_csv(ah_dir / "kline_sh601225.csv", index=False)
            with (
                patch.object(hdf, "HS300_DIV_CACHE_DIR", hs_dir),
                patch.object(hdf, "AH_CACHE_DIR", ah_dir),
                patch.object(hdf, "_expected_prev_biz_date", return_value=dates_fresh[-1]),
                patch.object(hdf, "_fetch_tencent_kline_chunk", side_effect=AssertionError("should not hit TX")),
                patch.object(hdf, "fetch_eastmoney_stock_kline", side_effect=AssertionError("should not hit EM")),
            ):
                got = hdf.fetch_hs300_kline("sh601225", use_cache=True)
            self.assertEqual(str(got["date"].iloc[-1]), dates_fresh[-1])
            self.assertTrue(summarize_data_health()["ok"])

            # Layer 4: TX fails -> EM fallback with hfq seam alignment (2x multiplier normalized cleanly)
            _mk_kl(dates_old, hfq_mult=2.0).to_csv(hs_dir / "kline_sh600027.csv", index=False)
            em_tail = _mk_kl(dates_fresh[-5:], hfq_mult=1.0)
            with (
                patch.object(hdf, "HS300_DIV_CACHE_DIR", hs_dir),
                patch.object(hdf, "AH_CACHE_DIR", ah_dir),
                patch.object(hdf, "_expected_prev_biz_date", return_value=dates_fresh[-1]),
                patch.object(hdf, "_fetch_tencent_kline_chunk", side_effect=RuntimeError("TX timeout")),
                patch.object(hdf, "fetch_eastmoney_stock_kline", return_value=em_tail) as m_em,
            ):
                got2 = hdf.fetch_hs300_kline("sh600027", use_cache=True)
            m_em.assert_called_once()
            self.assertEqual(str(got2["date"].iloc[-1]), dates_fresh[-1])
            self.assertAlmostEqual(float(got2["close"].iloc[-1]), 20.0, places=4)
            self.assertTrue(summarize_data_health()["ok"])

    def test_07_nasdaq_index_incremental_failover_and_holiday_tolerance(self) -> None:
        import pandas as pd
        from etf_quant import data_fetcher as dfm

        with tempfile.TemporaryDirectory() as td:
            cdir = Path(td)
            dts = ["2014-01-02"] + pd.bdate_range("2025-11-01", periods=210).strftime("%Y-%m-%d").tolist()
            base_df = pd.DataFrame({
                "date": dts,
                "open": [25000.0] * len(dts),
                "close": [25000.0] * len(dts),
                "high": [25100.0] * len(dts),
                "low": [24900.0] * len(dts),
                "volume": [1e9] * len(dts),
            })
            base_df.to_csv(cdir / "us_IXIC.csv", index=False)
            last_d = dts[-1]
            nxt_d = (pd.Timestamp(last_d) + pd.offsets.BDay(1)).strftime("%Y-%m-%d")
            em_tail = pd.DataFrame({
                "date": [nxt_d], "open": [25100.0], "close": [25187.15],
                "high": [25250.0], "low": [25050.0], "volume": [5e9], "turnover": [0.0],
            })
            # TX + Yahoo fail -> EM 100.NDX succeeds cleanly (0 warnings)
            with (
                patch.object(dfm, "DATA_CACHE_DIR", cdir),
                patch.object(dfm, "_expected_latest_hist_date", return_value=nxt_d),
                patch.object(dfm, "_fetch_tencent_kline_chunk", side_effect=RuntimeError("TX fail")),
                patch.object(dfm, "_fetch_yahoo_ixic_tail", side_effect=RuntimeError("Yahoo fail")),
                patch.object(dfm, "_fetch_eastmoney_kline_raw", return_value=em_tail) as m_em,
            ):
                out = dfm.fetch_nasdaq_index_history(use_cache=True)
            m_em.assert_called_once()
            self.assertEqual(str(out["date"].iloc[-1]), nxt_d)
            self.assertAlmostEqual(float(out["close"].iloc[-1]), 25187.15, places=2)
            self.assertEqual(summarize_data_health()["warn_count"], 0)

            # All 3 sources fail on a 2-day US holiday lag -> NO false WARN
            reset_data_health()
            lag2_expected = (pd.Timestamp(nxt_d) + pd.Timedelta(days=2)).strftime("%Y-%m-%d")
            with (
                patch.object(dfm, "DATA_CACHE_DIR", cdir),
                patch.object(dfm, "_expected_latest_hist_date", return_value=lag2_expected),
                patch.object(dfm, "_fetch_tencent_kline_chunk", side_effect=RuntimeError("TX fail")),
                patch.object(dfm, "_fetch_eastmoney_kline_raw", side_effect=RuntimeError("EM fail")),
                patch.object(dfm, "_fetch_yahoo_ixic_tail", side_effect=RuntimeError("Yahoo fail")),
            ):
                dfm.fetch_nasdaq_index_history(use_cache=True)
            self.assertEqual(summarize_data_health()["warn_count"], 0)

    def test_08_semi_annual_reset_overdue_and_incomplete_coverage_alert(self) -> None:
        from datetime import datetime

        pool_specs = [AssetSpec(f"sh60000{i}", f"60000{i}", f"Test{i}", "HS300_DIV", "银行", is_bank=True) for i in range(4)]
        fake_live = {
            "model_id": hdm.MODEL_ID, "model_name": hdm.MODEL_DISPLAY_NAME, "rebal_days": 20,
            "signal_date": "2027-02-02", "generated_at_bjt": "2027-02-02 14:45:00",
            "pool_reset_tag": "2026-05", "next_reset_hint": "2027-05 首个交易日",
            "last_rebal_date": "2027-01-15", "days_since_rebal": 10, "days_to_next_rebal": 10,
            "dd_250_pct": 0.0, "dd_brake_active": False, "pool_dvol20_pct": 5.0, "dvol_breaker_active": False,
            "target_equity_exposure": 1.0, "macro": {"bond_date": "2027-02-02", "cn10y": 1.5},
            "raw_weights": {}, "trimmed_codes": [], "pool_index_history": {}, "pool_ret_history": {},
            "events": {"triggered": [], "should_email": False, "is_init": False}, "signals": [],
        }
        # In Feb (2027-02-02) with last_reset_tag="2026-05" and incomplete 50/100 (<75%) coverage:
        # must abort reset safely, mark reset_overdue=True, and send urgent email with Actions link.
        partial_specs = [AssetSpec(f"sh601{i:03d}", f"601{i:03d}", f"P{i}", "HS300_DIV", "银行", is_bank=True) for i in range(50)]
        fake_cons = [{"code": f"sh601{i:03d}", "symbol": f"601{i:03d}", "name": f"C{i}"} for i in range(260)]
        fake_ds = {"bonds": None, "assets": {}, "reset_stats": {"total_candidates": 100, "ok_count": 50, "failed_count": 50, "coverage_ratio": 0.5}}
        with (
            patch.object(hdm, "load_active_pool_specs", return_value=(pool_specs, "2026-05", "2026-05-06")),
            patch.object(hdm, "fetch_hs300_constituents", return_value=fake_cons),
            patch.object(hdm, "fetch_hs300_reset_candidates", return_value=(fake_ds, partial_specs, {})),
            patch.object(hdm, "load_hs300_active_dataset", return_value=({"bonds": None, "assets": {}}, {})),
            patch.object(hdm, "evaluate_hs300_live_signals", return_value=dict(fake_live)),
            patch.object(hdm, "datetime") as mock_dt,
        ):
            mock_dt.now.return_value = datetime(2027, 2, 2, 14, 45, 0, tzinfo=hdm.BJT)
            hs_out = hdm.run_hs300_div_cycle(force=True, use_cache=True, dry_run=True)

        self.assertTrue(hs_out["live"]["reset_overdue"])
        self.assertEqual(hs_out["live"]["expected_reset_tag"], "2027-01")
        dh = summarize_data_health()
        self.assertTrue(dh["urgent_send"])
        self.assertIn("半年动态20池换血未完成", dh["issues"][0]["title"])
        self.assertIn("50/100", dh["issues"][0]["detail"])

        # Email trigger also fires purely from reset_overdue flag even if data_health dict omitted
        res = _base_result("2027-02-02")
        captured: dict[str, str] = {}
        with (
            patch.object(pt, "send_smtp_email", side_effect=lambda s, t, h: (captured.update(subject=s, text=t, html=h) or True)),
            patch.object(pt, "get_human_commit_inactivity", return_value={"warn": False, "urgent_send": False, "days_since": 1, "days_left": 59, "last_human_date": "2027-02-01"}),
            patch.object(pt, "get_cron_pat_expiry", return_value={"valid": True, "warn": False, "urgent_send": False, "days_left": 300, "expire_date": "2027-12-22"}),
            patch.dict(pt.os.environ, {"NOTIFY_MODE": "trades_only", "WEEKLY_HEARTBEAT": "true"}, clear=False),
        ):
            out = pt.send_trade_notification(res, hs300_result=hs_out)
        self.assertTrue(out["sent"])
        self.assertIn("半年动态20池换血未完成", captured["subject"])
        self.assertIn("半年换血安全保护提示", captured["html"])
        self.assertIn("actions/workflows/daily_paper.yml", captured["html"])

    def test_09_history_csv_preserves_six_digit_symbols(self) -> None:
        import pandas as pd

        p = ROOT / "paper_trading" / "hs300_div_history.csv"
        df = pd.read_csv(p, dtype={"symbol": str})
        self.assertGreater(len(df), 0)
        syms = df["symbol"].astype(str).tolist()
        self.assertTrue(all(len(s) == 6 and s.isdigit() for s in syms), f"Found malformed symbols: {[s for s in syms if len(s) != 6][:5]}")
        for expected in ("000333", "000651", "000001"):
            self.assertIn(expected, syms)

    def test_10_cold_kline_stitch_yahoo_third_failover_and_cache_prune(self) -> None:
        import pandas as pd

        dts = pd.bdate_range("2025-11-01", periods=220).strftime("%Y-%m-%d").tolist()

        def _mk_tx(mult: float = 1.0) -> pd.DataFrame:
            return pd.DataFrame({
                "date": dts,
                "open": [10.0 * mult] * len(dts),
                "close": [10.0 * mult] * len(dts),
                "high": [10.2 * mult] * len(dts),
                "low": [9.8 * mult] * len(dts),
                "volume": [1000.0] * len(dts),
            })

        def _mk_full() -> pd.DataFrame:
            return pd.DataFrame({
                "date": dts,
                "raw_open": [10.0] * len(dts),
                "raw_close": [10.0] * len(dts),
                "raw_high": [10.2] * len(dts),
                "raw_low": [9.8] * len(dts),
                "volume": [1000.0] * len(dts),
                "open": [12.0] * len(dts),
                "close": [12.0] * len(dts),
                "high": [12.2] * len(dts),
                "low": [11.8] * len(dts),
                "turnover": [1000000.0] * len(dts),
            })

        with tempfile.TemporaryDirectory() as td:
            hs_dir = Path(td) / "hs"
            ah_dir = Path(td) / "ah"
            hs_dir.mkdir()
            ah_dir.mkdir()

            # 1) Cold TX fetch exercises _stitch_chunks(..., adj="") and adj="hfq" without TypeError
            with (
                patch.object(hdf, "HS300_DIV_CACHE_DIR", hs_dir),
                patch.object(hdf, "AH_CACHE_DIR", ah_dir),
                patch.object(hdf, "_expected_prev_biz_date", return_value=dts[-1]),
                patch.object(hdf, "_fetch_tencent_kline_chunk", side_effect=lambda c, s, e, adj: _mk_tx(1.5 if adj == "hfq" else 1.0)),
            ):
                got_cold = hdf.fetch_hs300_kline("sh600000", use_cache=True)
            self.assertEqual(len(got_cold), len(dts))
            self.assertAlmostEqual(float(got_cold["close"].iloc[-1]), 15.0, places=4)
            self.assertTrue(summarize_data_health()["ok"])

            # 2) Both TX and EM fail -> 3rd backup Yahoo Finance saves the day cleanly (0 errors)
            hdf.reset_hs300_circuit_breakers()
            with (
                patch.object(hdf, "HS300_DIV_CACHE_DIR", hs_dir),
                patch.object(hdf, "AH_CACHE_DIR", ah_dir),
                patch.object(hdf, "_expected_prev_biz_date", return_value=dts[-1]),
                patch.object(hdf, "_fetch_tencent_kline_chunk", side_effect=RuntimeError("TX down")),
                patch.object(hdf, "fetch_eastmoney_stock_kline", side_effect=RuntimeError("EM down")),
                patch.object(hdf, "fetch_yahoo_stock_kline", return_value=_mk_full()) as m_yf,
            ):
                got_yf = hdf.fetch_hs300_kline("sh600016", use_cache=True)
            m_yf.assert_called_once()
            self.assertEqual(len(got_yf), len(dts))
            self.assertTrue(summarize_data_health()["ok"])

            # 3) Cache pruning removes rejected candidate CSVs and preserves active pool CSVs
            (hs_dir / "div_600000.csv").write_text("a,b\n1,2\n", encoding="utf-8")
            (hs_dir / "fin_a_600016.csv").write_text("a,b\n1,2\n", encoding="utf-8")
            active = [AssetSpec("sh600000", "600000", "浦发银行", "HS300_DIV", "银行", is_bank=True)]
            with patch.object(hdf, "HS300_DIV_CACHE_DIR", hs_dir):
                removed = hdf.prune_inactive_hs300_caches(active)
            self.assertEqual(removed, 2)
            self.assertTrue((hs_dir / "kline_sh600000.csv").exists())
            self.assertTrue((hs_dir / "div_600000.csv").exists())
            self.assertFalse((hs_dir / "kline_sh600016.csv").exists())
            self.assertFalse((hs_dir / "fin_a_600016.csv").exists())


if __name__ == "__main__":
    unittest.main()
