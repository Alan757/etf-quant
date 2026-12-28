"""Audit tests for Strategy ② M4_V2 (weekly lock + 2% damper), 19y structure data, and dashboard HTML."""

from __future__ import annotations

import json
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from etf_quant.paper_trader import (
    M4_MICRO_REBAL_MIN_RMB,
    M4_MICRO_REBAL_MIN_RATIO,
    _rebalance_account,
)


class TestM4V2AndStructureCharts(unittest.TestCase):
    def test_01_m4_weekly_lock_blocks_weekday_micro_trade(self) -> None:
        acct = {
            "cash": 2679.67,
            "positions": {
                "sh513500": {"code": "sh513500", "name": "标普500ETF", "shares": 38600, "avg_cost": 2.5213, "last_price": 2.595}
            },
        }
        quotes = {"sh513500": {"price": 2.595, "bid1": 2.594, "ask1": 2.595, "up_limit": 0.0, "down_limit": 0.0}}
        trades, _, _, _, _ = _rebalance_account(
            acct,
            {"sh513500": 0.90},
            quotes,
            sid="m4_weekly",
            sname="周频冠军 M4",
            trade_date="2026-12-24",
            time_bjt="2026-12-24 14:45:00",
            reason="lock test",
            allow_trade=False,
            micro_rebal_min_rmb=M4_MICRO_REBAL_MIN_RMB,
            micro_rebal_ratio=M4_MICRO_REBAL_MIN_RATIO,
        )
        self.assertEqual(trades, [])
        self.assertEqual(acct["positions"]["sh513500"]["shares"], 38600)

    def test_02_m4_2pct_damper_blocks_small_drift_but_allows_real_rebal_and_switch(self) -> None:
        # Total equity = 100,000 -> effective damper = max(2000, 2000) = 2000 RMB
        quotes = {
            "sh513500": {"price": 2.50, "bid1": 2.50, "ask1": 2.50, "up_limit": 0.0, "down_limit": 0.0},
            "sh518880": {"price": 5.00, "bid1": 5.00, "ask1": 5.00, "up_limit": 0.0, "down_limit": 0.0},
        }
        # Case A: 1,500 RMB same-ETF drift (< 2,000 RMB) -> blocked
        acct_a = {
            "cash": 2000.0,
            "positions": {"sh513500": {"code": "sh513500", "name": "标普500ETF", "shares": 39200, "avg_cost": 2.50, "last_price": 2.50}},
        }
        tr_a, _, _, _, _ = _rebalance_account(
            acct_a, {"sh513500": 0.965}, quotes,
            sid="m4_weekly", sname="周频冠军 M4",
            trade_date="2026-12-25", time_bjt="2026-12-25 14:45:00", reason="small drift",
            allow_trade=True, micro_rebal_min_rmb=M4_MICRO_REBAL_MIN_RMB, micro_rebal_ratio=M4_MICRO_REBAL_MIN_RATIO,
        )
        self.assertEqual(tr_a, [])

        # Case B: 3,000 RMB same-ETF move (>= 2,000 RMB) -> executes
        acct_b = {
            "cash": 2000.0,
            "positions": {"sh513500": {"code": "sh513500", "name": "标普500ETF", "shares": 39200, "avg_cost": 2.50, "last_price": 2.50}},
        }
        tr_b, _, _, _, _ = _rebalance_account(
            acct_b, {"sh513500": 0.95}, quotes,
            sid="m4_weekly", sname="周频冠军 M4",
            trade_date="2026-12-25", time_bjt="2026-12-25 14:45:00", reason="real trim",
            allow_trade=True, micro_rebal_min_rmb=M4_MICRO_REBAL_MIN_RMB, micro_rebal_ratio=M4_MICRO_REBAL_MIN_RATIO,
        )
        self.assertEqual(len(tr_b), 1)
        self.assertEqual(tr_b[0]["action"], "SELL")

        # Case C: ETF switch (even if < 2,000 RMB? Here 100% exit/entry) -> executes cleanly
        acct_c = {
            "cash": 0.0,
            "positions": {"sh513500": {"code": "sh513500", "name": "标普500ETF", "shares": 40000, "avg_cost": 2.50, "last_price": 2.50}},
        }
        tr_c, _, _, _, _ = _rebalance_account(
            acct_c, {"sh518880": 0.95}, quotes,
            sid="m4_weekly", sname="周频冠军 M4",
            trade_date="2026-12-25", time_bjt="2026-12-25 14:45:00", reason="switch",
            allow_trade=True, micro_rebal_min_rmb=M4_MICRO_REBAL_MIN_RMB, micro_rebal_ratio=M4_MICRO_REBAL_MIN_RATIO,
        )
        self.assertEqual(len(tr_c), 2)
        self.assertEqual({t["action"] for t in tr_c}, {"SELL", "BUY"})

    def test_03_strategy_structure_19y_json_integrity(self) -> None:
        p = ROOT / "reports" / "strategy_structure_19y.json"
        self.assertTrue(p.exists())
        data = json.loads(p.read_text(encoding="utf-8"))
        for key in ("m4_19y", "combo7_19y"):
            blk = data[key]
            dates = blk["dates"]
            self.assertEqual(dates[0], "2008-01")
            self.assertGreaterEqual(len(dates), 225)
            series = blk["series"]
            for i in range(len(dates)):
                tot = sum(float(series[c][i]) for c in series)
                self.assertAlmostEqual(tot, 100.0, delta=0.3, msg=f"{key} {dates[i]} sum={tot}")
        # Check Strategy 6 attribution sums strictly to 100.0%
        ha = data["hs300_hold_attribution"]
        for hk in ("8y", "12.5y", "19y"):
            a = ha[hk]["attribution"]
            self.assertAlmostEqual(a["share_price_pct"] + a["share_div_pct"] + a["share_cash_pct"], 100.0, delta=0.2)
            self.assertAlmostEqual(a["stock_only_price_pct"] + a["stock_only_div_pct"], 100.0, delta=0.2)
            self.assertGreater(ha[hk]["holding"]["avg_hold_td"], 50.0)

        # Check Strategy 7 Carino return contribution attribution (8y / 12.5y / 19y)
        rc = data.get("combo7_return_contrib")
        self.assertIsNotNone(rc, "Missing combo7_return_contrib in strategy_structure_19y.json")
        hz = rc["horizons"]
        for hk in ("8y", "12.5y", "19y"):
            self.assertIn(hk, hz)
            h = hz[hk]
            ref_cagr = float(data["metrics"]["combo7"][hk]["cagr"])
            self.assertAlmostEqual(float(h["cagr_pct"]), ref_cagr, delta=0.15, msg=f"{hk} cagr mismatch")
            for mode in ("buckets", "details"):
                items = h[mode]
                self.assertGreater(len(items), 4)
                sum_sh = sum(float(x["share_pct"]) for x in items)
                sum_cc = sum(float(x["cagr_contrib"]) for x in items)
                sum_w = sum(float(x["avg_w_pct"]) for x in items)
                self.assertAlmostEqual(sum_sh, 100.0, delta=0.3, msg=f"{hk}/{mode} share sum={sum_sh}")
                self.assertAlmostEqual(sum_cc, float(h["cagr_pct"]), delta=0.05, msg=f"{hk}/{mode} cagr sum={sum_cc}")
                self.assertAlmostEqual(sum_w, 100.0, delta=0.4, msg=f"{hk}/{mode} weight sum={sum_w}")
            # Confirm negative contributions are preserved unclipped in details
            neg_items = [x for x in h["details"] if float(x["cagr_contrib"]) < 0]
            self.assertGreaterEqual(len(neg_items), 1, f"Expected negative contributor preserved in {hk}/details")

    def test_04_dashboard_and_standalone_dom_and_js_syntax(self) -> None:
        idx_html = (ROOT / "docs" / "index.html").read_text(encoding="utf-8")
        hs_html = (ROOT / "docs" / "hs300_div_signals.html").read_text(encoding="utf-8")
        for tok in (
            "struct-m4-svg",
            "struct-c7-svg",
            "hs300-attrib-wrap",
            "drawStackedAreaSvg",
            "renderStructCharts",
            "周频锁仓",
            "gviz-tab-c7contrib",
            "gviz-panel-c7contrib",
            "c7-contrib-svg",
            "c7-contrib-table",
            "struct-c7-contrib-table",
            "c7c-mode-buckets",
            "c7c-mode-details",
            "drawCombo7ContribChart",
            "renderCombo7Contrib",
        ):
            self.assertIn(tok, idx_html, f"Missing {tok} in docs/index.html")
        self.assertNotIn("原版不动", idx_html)
        self.assertNotIn("原版不动", (ROOT / "README.md").read_text(encoding="utf-8"))
        for tok in ("平均持股时间与历史收益拆解", "股价波动", "税后红利", "纯现金息"):
            self.assertIn(tok, hs_html, f"Missing {tok} in docs/hs300_div_signals.html")

        # Validate JS syntax with node --check if node is installed
        m = re.search(r"<script>(.*)</script>\s*</body>", idx_html, re.S)
        self.assertIsNotNone(m, "Main <script> block not found in docs/index.html")
        js = m.group(1)
        try:
            with tempfile.NamedTemporaryFile("w", suffix=".js", encoding="utf-8", delete=False) as tf:
                tf.write(js)
                tmp_path = tf.name
            proc = subprocess.run(["node", "--check", tmp_path], capture_output=True, text=True, timeout=15)
            Path(tmp_path).unlink(missing_ok=True)
            self.assertEqual(proc.returncode, 0, f"JS syntax error: {proc.stderr}")
        except FileNotFoundError:
            pass

    def test_05_us_peer_liquidity_gate_and_email_routing(self) -> None:
        from etf_quant.config import (
            NASDAQ_PEER_CODES,
            SP500_PEER_CODES,
            US_PEER_MIN_TURNOVER_RMB,
        )
        from etf_quant.data_fetcher import recommend_us_peer_replacement
        from etf_quant.paper_trader import build_notification_email
        from scripts.run_daily_paper import _build_replay_result_for_test

        # 1) Config constants: only verified sh513500 <-> sh513650 retained
        self.assertEqual(NASDAQ_PEER_CODES, [])
        self.assertEqual(SP500_PEER_CODES, ["sh513500", "sh513650"])
        self.assertEqual(US_PEER_MIN_TURNOVER_RMB, 1.0e8)

        # 2a) Liquid 513650 cheaper by >= 0.5% -> recommended
        sp_rows_ok = [
            {"code": "sh513650", "symbol": "513650", "name": "标普500ETF南方", "price": 1.96, "up_limit": 2.15, "premium_pct": 7.72, "turnover_rmb": 3.74e8},
            {"code": "sh513500", "symbol": "513500", "name": "标普500ETF博时", "price": 2.59, "up_limit": 2.85, "premium_pct": 10.01, "turnover_rmb": 1.60e8},
        ]
        rec_sp = recommend_us_peer_replacement("sh513500", sp_rows_ok)
        self.assertIsNotNone(rec_sp)
        assert rec_sp is not None
        self.assertEqual(rec_sp["best_code"], "sh513650")
        self.assertTrue(rec_sp["recommend_replace"])
        self.assertAlmostEqual(rec_sp["save_pct"], 2.29, places=2)
        self.assertEqual(rec_sp["switch_min_save_pct"], 1.5)
        self.assertEqual(rec_sp["blocked_illiquid"], [])

        # 2b) Illiquid 513650 (<1.0亿) -> blocked into blocked_illiquid, falls back to 513500
        sp_rows_illiquid = [
            {"code": "sh513650", "symbol": "513650", "name": "标普500ETF南方", "price": 1.96, "up_limit": 2.15, "premium_pct": 7.50, "turnover_rmb": 0.72e8},
            {"code": "sh513500", "symbol": "513500", "name": "标普500ETF博时", "price": 2.59, "up_limit": 2.85, "premium_pct": 10.01, "turnover_rmb": 1.60e8},
        ]
        rec_blk = recommend_us_peer_replacement("sh513500", sp_rows_illiquid)
        self.assertIsNotNone(rec_blk)
        assert rec_blk is not None
        self.assertEqual(rec_blk["best_code"], "sh513500")
        self.assertFalse(rec_blk["recommend_replace"])
        self.assertEqual(len(rec_blk["blocked_illiquid"]), 1)
        self.assertEqual(rec_blk["blocked_illiquid"][0]["code"], "sh513650")

        # 3) Up-limit / extreme / NaN premium guards on 513650
        for bad_row in [
            {"code": "sh513650", "symbol": "513650", "name": "标普500ETF南方", "price": 2.145, "up_limit": 2.150, "premium_pct": 7.50, "turnover_rmb": 3.0e8},  # near limit-up
            {"code": "sh513650", "symbol": "513650", "name": "标普500ETF南方", "price": 1.96, "up_limit": 2.15, "premium_pct": 36.50, "turnover_rmb": 3.0e8},   # >= 35% invalid
            {"code": "sh513650", "symbol": "513650", "name": "标普500ETF南方", "price": 1.96, "up_limit": 2.15, "premium_pct": float("nan"), "turnover_rmb": 3.0e8},
        ]:
            rec_bad = recommend_us_peer_replacement(
                "sh513500",
                [bad_row, {"code": "sh513500", "symbol": "513500", "name": "标普500ETF博时", "price": 2.59, "up_limit": 2.85, "premium_pct": 10.01, "turnover_rmb": 1.60e8}],
            )
            self.assertIsNotNone(rec_bad)
            assert rec_bad is not None
            self.assertEqual(rec_bad["best_code"], "sh513500")
            self.assertFalse(rec_bad["recommend_replace"])

        # 4) Email integration: shows tip when M4 holds 513500; zero noise when M4 holds 513100 (Nasdaq!) or 511360
        replay = _build_replay_result_for_test()
        us_peers_mock = {
            "min_turnover_yi": 1.0,
            "peers": [],
            "sp500_peers": sp_rows_ok,
            "recommendations": {"sh513500": rec_sp},
        }
        replay_sp = dict(replay)
        replay_sp["us_peers"] = us_peers_mock
        replay_sp["summary_by_strat"] = dict(replay["summary_by_strat"])
        replay_sp["summary_by_strat"]["m4_weekly"] = {
            **replay["summary_by_strat"]["m4_weekly"],
            "actual_holding": "标普500ETF(513500) 97%",
            "actual_detail": "标普500ETF(513500) 97%",
            "target_weights": {"sh513500": 0.97},
            "trades": [],
        }
        _, txt_sp, html_sp = build_notification_email(replay_sp)
        self.assertIn("② 标普500低溢价平替", txt_sp)
        self.assertIn("513650", txt_sp)
        self.assertIn("2.29%", txt_sp)
        self.assertIn("② 标普500低溢价平替", html_sp)
        self.assertIn("513650", html_sp)
        self.assertIn("2.29%", html_sp)

        for quiet_code, quiet_label in [("sh513100", "纳指ETF(513100) 97%"), ("sh511360", "短融ETF(511360) 100%")]:
            replay_q = dict(replay)
            replay_q["us_peers"] = us_peers_mock
            replay_q["summary_by_strat"] = dict(replay["summary_by_strat"])
            replay_q["summary_by_strat"]["m4_weekly"] = {
                **replay["summary_by_strat"]["m4_weekly"],
                "actual_holding": quiet_label,
                "actual_detail": quiet_label,
                "target_weights": {quiet_code: 0.97},
                "trades": [],
            }
            _, txt_q, html_q = build_notification_email(replay_q)
            self.assertNotIn("② 标普500低溢价平替", txt_q)
            self.assertNotIn("② 标普500低溢价平替", html_q)
            self.assertNotIn("② 美股低溢价平替", txt_q)
            self.assertNotIn("② 美股低溢价平替", html_q)


if __name__ == "__main__":
    unittest.main()
