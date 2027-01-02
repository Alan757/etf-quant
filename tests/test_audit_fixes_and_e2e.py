"""Regression & E2E tests for C-tier audit fixes (ETF dividends, S8 bond_ok lock, E2E cycle, email size, backfill)."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

from etf_quant import config as cfg
from etf_quant import paper_trader as pt
from etf_quant import strategy8_ultra as s8
from scripts import evening_backfill as eb
from scripts import run_daily_paper as rdp


class TestAuditFixesAndE2E(unittest.TestCase):
    def test_01_credit_etf_dividends_exact_idempotent_and_capped(self) -> None:
        acct = {
            "cash": 1000.0,
            "positions": {
                "sh510880": {"shares": 10000, "name": "红利ETF"},
                "sh510300": {"shares": 5000, "name": "沪深300ETF"},
                "sh513100": {"shares": 10000, "name": "纳指ETF"},
            },
        }
        etf_dfs = {
            # Ex-dividend: raw 3.00 -> 2.94 (-2%), hfq flat (0%) => dps = 0.06 RMB => +600.00 RMB
            "sh510880": pd.DataFrame(
                {
                    "date": ["2026-12-30", "2026-12-31"],
                    "raw_close": [3.00, 2.94],
                    "close": [10.00, 10.00],
                }
            ),
            # Corrupt spike > 15% of prev_raw => ignored safely
            "sh510300": pd.DataFrame(
                {
                    "date": ["2026-12-30", "2026-12-31"],
                    "raw_close": [4.00, 2.00],
                    "close": [10.00, 10.00],
                }
            ),
            # Ex-dividend +5% intraday rally: prev_raw=3.00, dps=0.06 => (3.00-0.06)*1.05=3.087, hfq 10.00->10.50
            "sh513100": pd.DataFrame(
                {
                    "date": ["2026-12-30", "2026-12-31"],
                    "raw_close": [3.00, 3.087],
                    "close": [10.00, 10.50],
                }
            ),
        }
        notes1 = pt._credit_etf_dividends(acct, "2026-12-31", "2026-12-30", etf_dfs)
        self.assertEqual(len(notes1), 2)
        self.assertTrue(any("红利ETF现金分红+600.00元" in n for n in notes1))
        self.assertTrue(any("纳指ETF现金分红+600.00元" in n for n in notes1))
        self.assertAlmostEqual(acct["cash"], 2200.0, places=2)

        # Idempotent on repeated call
        notes2 = pt._credit_etf_dividends(acct, "2026-12-31", "2026-12-30", etf_dfs)
        self.assertEqual(notes2, [])
        self.assertAlmostEqual(acct["cash"], 2200.0, places=2)

    def test_02_strategy8_bond_ok_frozen_on_non_decision_days(self) -> None:
        # 2026-12-28 (Mon) is a non-decision day; Wed=12-23, Fri=12-25
        dates = pd.bdate_range(end="2026-12-28", periods=140).strftime("%Y-%m-%d")
        idx = pd.Index(dates)
        cols = [e.code for e in cfg.ETF_UNIVERSE]
        # Down-trending equities so defensive remainder > 5% is guaranteed
        base_vals = np.linspace(10.0, 6.0, len(idx))
        df_c = pd.DataFrame({c: base_vals for c in cols}, index=idx)
        df_c["sh511360"] = np.linspace(100.0, 102.0, len(idx))
        panel = {
            "close": df_c,
            "open": df_c,
            "high": df_c * 1.005,
            "low": df_c * 0.995,
            "raw_close": df_c,
            "premium": pd.DataFrame(0.0, index=idx, columns=cols),
        }
        res_ok = s8.generate_m4_ultra_wedfri_signal(panel, {"ma_window": 30, "mom_window": 20})
        self.assertFalse(res_ok["is_decision_day"])

        # Flip ONLY today's (Monday's) sh511360 close sharply down to break MA20
        panel_flip = {k: v.copy() for k, v in panel.items()}
        panel_flip["close"].iloc[-1, panel_flip["close"].columns.get_loc("sh511360")] = 80.0
        res_flip = s8.generate_m4_ultra_wedfri_signal(panel_flip, {"ma_window": 30, "mom_window": 20})
        self.assertEqual(res_ok["weights"], res_flip["weights"], "Mon bond_ok flip must not change frozen S8 weights")

    def test_03_e2e_successful_run_multi_paper_trade_cycle(self) -> None:
        td = Path(tempfile.mkdtemp(prefix="e2e_s8_"))
        try:
            fake_codes = list(dict.fromkeys([e.code for e in cfg.ETF_UNIVERSE] + [cfg.CSI_DIV_ETF_CODE]))
            fake_quotes = {
                c: {
                    "code": c, "name": c, "price": 5.0, "prev_close": 5.0,
                    "open": 5.0, "high": 5.05, "low": 4.95, "bid1": 4.999, "ask1": 5.001,
                    "volume_lots": 100000, "turnover_wan": 5000.0, "turnover_rmb": 5e7,
                    "up_limit": 5.5, "down_limit": 4.5, "premium_pct": 0.0,
                    "quote_date": "2027-01-04", "quote_ts": "2027-01-04 14:44:00", "source": "tencent",
                }
                for c in fake_codes
            }
            idx = pd.Index(pd.bdate_range(end="2027-01-04", periods=80).strftime("%Y-%m-%d"))
            cols = [e.code for e in cfg.ETF_UNIVERSE]
            ones = pd.DataFrame(5.0, index=idx, columns=cols)
            fake_panel = {
                "close": ones, "open": ones, "high": ones, "low": ones, "raw_close": ones,
                "premium": pd.DataFrame(0.0, index=idx, columns=cols),
            }

            class _FakeRes:
                def __init__(self, code: str, w: float) -> None:
                    self.weights = pd.DataFrame(0.0, index=idx, columns=cols)
                    self.weights[code] = w
                    self.regime = pd.Series("BASE", index=idx)
                    self.reasons = pd.Series("ok", index=idx)

            fake_ah = {
                "status": "EXECUTED", "signal_date": "2027-01-04", "triggered_count": 0,
                "live": {
                    "signal_date": "2027-01-04", "signals": [
                        {"code": "sh600900", "symbol": "600900", "name": "长江电力", "sector": "电力", "rank": 1, "price": 25.0, "target_weight": 0.5, "dy_pct": 4.0, "pool_score": 0.8, "vol60_pct": 15.0}
                    ],
                    "macro": {"cn10y": 1.6}, "breadth_pct": 80.0, "pool_dvol20_pct": 12.0,
                },
                "events": {"is_init": False, "should_email": False, "triggered": []},
            }
            fake_hs = {
                "status": "EXECUTED", "signal_date": "2027-01-04", "triggered_count": 0,
                "live": {
                    "signal_date": "2027-01-04", "pool_reset_tag": "2027-01",
                    "signals": [
                        {"code": "sh601838", "symbol": "601838", "name": "成都银行", "sector": "银行", "rank": 1, "price": 18.0, "target_weight": 0.5, "dy_pct": 6.0, "pool_score": 0.85, "vol60_pct": 18.0, "board": "主板", "is_trimmed": False},
                        {"code": "sz000651", "symbol": "000651", "name": "格力电器", "sector": "家电", "rank": 2, "price": 40.0, "target_weight": 0.5, "dy_pct": 5.5, "pool_score": 0.80, "vol60_pct": 20.0, "board": "主板", "is_trimmed": False},
                    ],
                    "target_equity_exposure": 1.0, "trimmed_codes": [],
                    "dd_250_pct": -2.0, "pool_dvol20_pct": 10.0, "dd_brake_active": False, "dvol_breaker_active": False,
                    "days_to_next_rebal": 10, "macro": {"cn10y": 1.6},
                },
                "events": {"is_init": False, "should_email": False, "triggered": []},
            }

            with mock.patch.object(pt, "MULTI_STATE_PATH", td / "multi_state.json"), \
                 mock.patch.object(pt, "MULTI_EQUITY_PATH", td / "multi_equity_curve.csv"), \
                 mock.patch.object(pt, "MULTI_DECISIONS_PATH", td / "multi_decisions.csv"), \
                 mock.patch.object(pt, "MULTI_TRADES_PATH", td / "multi_trades.csv"), \
                 mock.patch.object(pt, "SNAPSHOTS_PATH", td / "daily_snapshots.csv"), \
                 mock.patch.object(s8, "STRATEGY8_STATE_PATH", td / "strategy8_ultra_state.json"), \
                 mock.patch.object(pt, "fetch_realtime_quotes", return_value=fake_quotes), \
                 mock.patch.object(pt, "validate_live_quotes"), \
                 mock.patch.object(pt, "build_live_panel", return_value=fake_panel), \
                 mock.patch.object(pt, "_fetch_latest_ixic_close", return_value=19500.0), \
                 mock.patch.object(pt, "_compute_live_s15_signal", return_value=(0.5, "BASE", 50.0, 50.0, "ok")), \
                 mock.patch("etf_quant.all_weather._prepare_factors", return_value={}), \
                 mock.patch.object(pt, "generate_all_weather_strategy", side_effect=[_FakeRes("sh510300", 0.5), _FakeRes("sh513100", 0.5)]) as m_aw, \
                 mock.patch("etf_quant.ah_signal_model.run_ah_signal_cycle", return_value=fake_ah), \
                 mock.patch("etf_quant.hs300_div_model.run_hs300_div_cycle", return_value=fake_hs), \
                 mock.patch("etf_quant.entry_index.update_and_evaluate_entry_index", return_value={"score": 55.0, "tier": {"label": "舒适区"}}), \
                 mock.patch.object(pt, "_credit_stock_dividends", return_value=[]):
                res = pt.run_multi_paper_trade(force=True)

            self.assertEqual(res["status"], "EXECUTED")
            # Shared _cache passed to BOTH M1 and M4
            self.assertEqual(m_aw.call_count, 2)
            for call in m_aw.call_args_list:
                self.assertIn("_cache", call.kwargs)
            self.assertTrue((td / "multi_state.json").exists())
            self.assertTrue((td / "multi_equity_curve.csv").exists())
            self.assertTrue((td / "strategy8_ultra_state.json").exists())
            self.assertGreater(float(res["combo_ultra_summary"]["equity"]), 90000.0)
            self.assertEqual(res["entry_index"]["score"], 55.0)
        finally:
            shutil.rmtree(td, ignore_errors=True)

    def test_04_replay_includes_s8_and_extreme_email_under_gmail_102kb(self) -> None:
        replay = rdp._build_replay_result_for_test()
        self.assertIsNotNone(replay.get("strategy8_result"))
        self.assertIn("m4_ultra", (replay["strategy8_result"] or {}).get("live", {}))

        # Extreme heavy day: ALL 7 accounts trading 4 orders each + 3x imbalance + delayed + error + AH/HS events
        heavy = dict(replay)
        heavy["summary_by_strat"] = {}
        heavy_trades = []
        for sid, sname in pt.STRATEGY_SPECS:
            ts = [
                {
                    "strategy": sid, "action": ("BUY" if i % 2 == 0 else "SELL"),
                    "code": f"sh51030{i}", "name": f"标的{i}", "shares": 1000 * (i + 1),
                    "exec_price": 3.1234, "amount": 3123.4 * (i + 1), "commission": 5.0,
                    "realized_pnl": (123.45 if i % 2 else 0.0),
                }
                for i in range(4)
            ]
            heavy_trades.extend(ts)
            heavy["summary_by_strat"][sid] = {
                "id": sid, "name": sname, "equity": 101234.56, "cum_ret": 0.0123, "daily_ret": 0.005, "dd": -0.01,
                "before_holding": "现金 100%", "before_detail": "现金 100%",
                "actual_holding": "标的0 25% + 标的1 25% + 标的2 25% + 标的3 25%",
                "actual_detail": "标的0 25% + 标的1 25% + 标的2 25% + 标的3 25%",
                "trades_count": 4, "trades": ts, "skipped_limits": ["涨停未买: 600000"],
                "reason": "extreme-rebalance-test",
            }
        heavy["executed_trades"] = heavy_trades
        cu_imb = pt.compute_combo_balance(125000.0, 80000.0, m4_label="⑧-ETF腿", light_label="⑧-股票腿")
        c7_imb = pt.compute_combo_balance(80000.0, 125000.0, m4_label="②M4", light_label="⑥HS300-Pro")
        c5_imb = pt.compute_combo_balance(122000.0, 80000.0)
        subj, txt_b, html_b = pt.build_notification_email(
            heavy,
            hs300_result=rdp._load_hs300_replay_for_test(),
            is_delayed=True,
            is_heartbeat=True,
            combo_balance=c5_imb,
            combo_v2_balance=c7_imb,
            combo_ultra_balance=cu_imb,
            inactivity={"warn": True, "days_since": 55, "days_left": 5, "last_human_date": "2026-11-01"},
            pat_expiry={"valid": True, "warn": True, "days_left": 10, "expire_date": "2027-01-12"},
            data_health={"ok": False, "urgent_send": True, "urgent_count": 1, "warn_count": 2, "summary_line": "test warn", "issues": [{"level": "ERROR", "component": "test", "title": "测试异常", "detail": "detail"}]},
        )
        html_bytes = len(html_b.encode("utf-8"))
        self.assertLess(html_bytes, 90 * 1024, f"Extreme email HTML too close to Gmail 102KB wall: {html_bytes} B")
        self.assertNotIn("{_repo_url}", txt_b + html_b)
        self.assertNotIn("0.45手", txt_b + html_b)
        self.assertNotIn("0.45 手", txt_b + html_b)
        self.assertIn("0.69", txt_b)
        self.assertIn("0.69", html_b)

    def test_05_notify_observer_trades_toggle(self) -> None:
        replay = rdp._build_replay_result_for_test()
        replay["trade_date"] = "2027-01-05"  # Tuesday (not Friday heartbeat)
        obs_tr = {"strategy": "m1_daily", "action": "BUY", "code": "sh513100", "name": "纳指ETF", "shares": 1000, "exec_price": 1.5, "amount": 1500.0, "commission": 1.0, "realized_pnl": 0.0}
        replay["executed_trades"] = [obs_tr]
        replay["data_health"] = {"ok": True, "urgent_send": False}
        replay["strategy8_result"] = {"status": "EXECUTED", "live": {}}
        with mock.patch.dict(os.environ, {"NOTIFY_OBSERVER_TRADES": "false", "NOTIFY_MODE": "trades_only", "WEEKLY_HEARTBEAT": "true"}), \
             mock.patch.object(pt, "get_human_commit_inactivity", return_value={"urgent_send": False}), \
             mock.patch.object(pt, "get_cron_pat_expiry", return_value={"urgent_send": False}), \
             mock.patch.object(pt, "send_smtp_email", return_value=True) as m_mail:
            r_obs = pt.send_trade_notification(replay)
            self.assertFalse(r_obs["sent"])
            m_mail.assert_not_called()

            # Flagship trade MUST still send
            replay2 = dict(replay)
            replay2["executed_trades"] = [dict(obs_tr, strategy="m4_ultra_wf")]
            r_main = pt.send_trade_notification(replay2)
            self.assertTrue(r_main["sent"])
            m_mail.assert_called_once()

    def test_06_evening_backfill_post_holiday_expected_hist(self) -> None:
        td = Path(tempfile.mkdtemp(prefix="eb_hol_"))
        try:
            st_p = td / "multi_state.json"
            eq_p = td / "multi_equity_curve.csv"
            # First trading day after New Year (2027-01-04 Monday); previous real trading day was 2026-12-31!
            st_p.write_text(json.dumps({"last_run_date": "2027-01-04", "accounts": {}, "last_data_health": {"ok": True, "warn_count": 0}}), encoding="utf-8")
            eq_p.write_text("date,m4_weekly_equity\n2026-12-30,100000\n2026-12-31,100500\n2027-01-04,101000\n", encoding="utf-8")
            with mock.patch.object(eb, "MULTI_STATE_PATH", st_p), \
                 mock.patch.object(eb.hsm, "HS300_STATE_PATH", td / "hs.json"), \
                 mock.patch.object(eb.cfg, "DATA_CACHE_DIR", td / "cache"), \
                 mock.patch.object(eb.ahf, "AH_CACHE_DIR", td / "ah"), \
                 mock.patch.object(eb.hsf, "HS300_DIV_CACHE_DIR", td / "hs"), \
                 mock.patch.object(eb.hsf, "HS300_CONSTITUENTS_PATH", td / "cons.json"), \
                 mock.patch.object(eb.hsf, "load_active_pool_specs", return_value=([], "", "")):
                plan = eb.inspect_evening_triggers(now_bjt=datetime(2027, 1, 4, 16, 20, tzinfo=cfg.BJT))
            self.assertEqual(plan["expected_hist"], "2026-12-31")
        finally:
            shutil.rmtree(td, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
