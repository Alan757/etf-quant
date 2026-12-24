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


if __name__ == "__main__":
    unittest.main()
