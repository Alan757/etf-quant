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
        self.assertFalse((ROOT / "docs" / "hs300_div_signals.html").exists())
        self.assertFalse((ROOT / "docs" / "ah_signals.html").exists())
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
            "平均持股时间与历史收益拆解",
            "股价波动",
            "税后红利",
            "纯现金息",
        ):
            self.assertIn(tok, idx_html, f"Missing {tok} in docs/index.html")
        self.assertNotIn("原版不动", idx_html)
        self.assertNotIn("原版不动", (ROOT / "README.md").read_text(encoding="utf-8"))
        self.assertNotIn("hs300_div_signals.html", idx_html)
        self.assertNotIn("ah_signals.html", idx_html)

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

    def test_05_no_us_peer_replacement_noise_in_email_and_dashboard(self) -> None:
        from pathlib import Path
        import etf_quant.config as cfg
        from etf_quant.paper_trader import build_notification_email
        from scripts.run_daily_paper import _build_replay_result_for_test

        # 1) Removed config constants & nasdaq_peers.json
        self.assertFalse(hasattr(cfg, "NASDAQ_PEER_CODES"))
        self.assertFalse(hasattr(cfg, "SP500_PEER_CODES"))
        self.assertFalse(hasattr(cfg, "US_PEER_MIN_TURNOVER_RMB"))
        self.assertFalse(Path("paper_trading/nasdaq_peers.json").exists())

        # 2) Email emits zero peer-replacement advice regardless of M4 holding
        replay = _build_replay_result_for_test()
        for code, label in [
            ("sh513500", "标普500ETF(513500) 97%"),
            ("sh513100", "纳指ETF(513100) 97%"),
            ("sh511360", "短融ETF(511360) 100%"),
        ]:
            rep = dict(replay)
            rep["summary_by_strat"] = dict(replay["summary_by_strat"])
            rep["summary_by_strat"]["m4_weekly"] = {
                **replay["summary_by_strat"]["m4_weekly"],
                "actual_holding": label,
                "actual_detail": label,
                "target_weights": {code: 0.97},
                "trades": [],
            }
            _, txt, htm = build_notification_email(rep)
            self.assertNotIn("平替", txt)
            self.assertNotIn("平替", htm)

        # 3) Dashboard HTML contains zero peer-replacement table or heading
        dash_html = Path("docs/index.html").read_text(encoding="utf-8")
        self.assertNotIn("nasdaq-peers-table", dash_html)
        self.assertNotIn("标普 500 实盘平替对比", dash_html)
        self.assertNotIn("标普500 平替溢价对比", dash_html)


if __name__ == "__main__":
    unittest.main()
