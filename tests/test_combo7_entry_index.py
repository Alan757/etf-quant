"""Tests for Strategy ⑦ (Dual-Core Pro) Entry Recommendation Index (baseline, live module, email & dashboard)."""

from __future__ import annotations

import json
import re
import subprocess
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from etf_quant.entry_index import (
    ENTRY_BASELINE_PATH,
    ENTRY_LIVE_HISTORY_PATH,
    load_entry_index_public_ref,
    update_and_evaluate_entry_index,
)
from etf_quant.paper_trader import MULTI_EQUITY_PATH, build_notification_email
from scripts.run_daily_paper import _build_replay_result_for_test, _load_ah_replay_for_test, _load_hs300_replay_for_test

REPO_ROOT = Path(__file__).resolve().parent.parent


class TestCombo7EntryIndex(unittest.TestCase):
    def test_01_baseline_schema_and_statistical_gates(self) -> None:
        self.assertTrue(ENTRY_BASELINE_PATH.exists())
        base = json.loads(ENTRY_BASELINE_PATH.read_text(encoding="utf-8"))
        self.assertEqual(base["formula_id"], "W9_Orth3_Val50_z_cdf_ema3")
        self.assertEqual(base["transform"], "z_cdf")
        self.assertEqual(base["ema_span"], 3)
        self.assertGreaterEqual(len(base["seed_daily"]["dates"]), 1500)

        w_sum = sum(float(p["weight"]) for p in base["pillars"])
        self.assertAlmostEqual(w_sum, 1.0, places=6)

        ic = base["scorecard"]["ic_summary"]
        self.assertTrue(ic["all_sh_pos"])
        self.assertGreater(ic["med5_recent"]["r120"], 0.20)
        self.assertGreater(ic["med5_recent"]["r250"], 0.20)
        self.assertGreater(ic["med5_recent"]["dd120"], 0.25)

        full_rows = base["scorecard"]["full"]
        self.assertEqual(len(full_rows), 4)
        # Strict monotonicity across all 4 tiers on 1y return, 1y win rate, and 6m avg floating loss
        for i in range(3):
            self.assertLess(full_rows[i]["h250"]["mean_ret"], full_rows[i + 1]["h250"]["mean_ret"])
            self.assertLess(full_rows[i]["h250"]["win_rate"], full_rows[i + 1]["h250"]["win_rate"])
            self.assertLess(full_rows[i]["h120"]["mean_dd"], full_rows[i + 1]["h120"]["mean_dd"])

        # Public ref omits bulky seed_daily & carries full 19y monthly history
        pub = load_entry_index_public_ref()
        self.assertIsNotNone(pub)
        self.assertNotIn("seed_daily", pub)
        h19 = base["history_monthly_19y"]
        self.assertEqual(h19["dates"][0], "2008-01")
        self.assertEqual(len(h19["dates"]), 228)
        self.assertIsNone(h19["score"][0])
        self.assertIsNotNone(h19["score"][-1])

    def test_02_parity_live_chain_and_idempotency(self) -> None:
        edf = pd.read_csv(MULTI_EQUITY_PATH)
        r21 = update_and_evaluate_entry_index(trade_date="2026-12-21", eq_df=edf, persist=False)
        self.assertIsNotNone(r21)
        self.assertAlmostEqual(r21["score"], 57.0, delta=0.1)
        pmap = {p["id"]: p["score"] for p in r21["pillars"]}
        self.assertAlmostEqual(pmap["p_val"], 44.2, delta=0.2)
        self.assertAlmostEqual(pmap["p_m4"], 86.1, delta=0.2)
        self.assertAlmostEqual(pmap["p_d6"], 59.5, delta=0.2)

        r24_a = update_and_evaluate_entry_index(trade_date="2026-12-24", eq_df=edf, persist=False)
        r24_b = update_and_evaluate_entry_index(trade_date="2026-12-24", eq_df=edf, persist=False)
        self.assertIsNotNone(r24_a)
        self.assertEqual(r24_a["score"], r24_b["score"])
        self.assertAlmostEqual(r24_a["pool_dy_med"], 4.54, delta=0.05)
        self.assertIn("长期赔率分", r24_a["reason_summary"])
        self.assertIn("18年同档位一把满仓实测", r24_a["history_summary"])
        self.assertTrue(r24_a["advice"])
        self.assertTrue(r24_a["method_oneliner"])
        self.assertNotIn("）（", r24_a["history_summary"])
        self.assertTrue(ENTRY_LIVE_HISTORY_PATH.exists())

    def test_03_email_includes_entry_index_and_plain_explanation(self) -> None:
        replay = _build_replay_result_for_test()
        ah = _load_ah_replay_for_test()
        hs = _load_hs300_replay_for_test()
        subj, text_b, html_b = build_notification_email(replay, is_heartbeat=True, ah_result=ah, hs300_result=hs)
        self.assertNotIn("推荐入市指数", subj)  # Never alter subject / trigger rules
        self.assertIn("推荐入市指数", text_b)
        self.assertIn("长期赔率分", text_b)
        self.assertIn("短期防坑分", text_b)
        self.assertIn("推荐入市指数", html_b)
        self.assertIn("满仓行动建议", html_b)
        self.assertIn("当前档位18年满仓实测", html_b)
        self.assertIn("白话状态", html_b)

    def test_04_dashboard_dom_and_js_syntax(self) -> None:
        idx_html = (REPO_ROOT / "docs" / "index.html").read_text(encoding="utf-8")
        for needle in (
            'id="entry-idx-live-card"',
            'id="entry-idx-live-svg"',
            'id="entry-idx-svg"',
            'id="gviz-tab-entry"',
            'id="gviz-tab-c7"',
            'id="gviz-tab-m4"',
            'id="st-btn-8y"',
            'id="st-btn-12y"',
            'id="st-btn-19y"',
            'id="entry-idx-tiers-table"',
            'id="entry-idx-wait-table"',
            'id="entry-idx-guide-summary"',
            "W9_Orth3_Val50_z_cdf_ema3",
            "stroke-dasharray=\"5,4\"",
            "history_monthly_19y",
            "长期赔率分",
            "短期防坑分",
            "30 秒看懂指数怎么算、怎么用",
        ):
            self.assertIn(needle, idx_html, f"Missing expected content in docs/index.html: {needle}")
        self.assertNotIn('"seed_daily":', idx_html)  # Bulky raw seed must NOT be embedded in HTML

        m = re.search(r"<script>(.*)</script>", idx_html, re.S)
        self.assertIsNotNone(m)
        js_code = m.group(1)
        html_no_js = idx_html[: m.start()] + idx_html[m.end() :]
        ids_in_html = set(re.findall(r'id="([^"]+)"', html_no_js))
        for gid in set(re.findall(r'getElementById\("([^"]+)"\)', js_code)):
            self.assertIn(gid, ids_in_html, f"Missing DOM element id='{gid}' referenced in JS!")

        with tempfile.NamedTemporaryFile("w", suffix=".js", encoding="utf-8", delete=False) as tf:
            tf.write(js_code)
            tmp_js = tf.name
        try:
            proc = subprocess.run(["node", "--check", tmp_js], capture_output=True, text=True)
            if proc.returncode != 0:
                self.fail(f"JS syntax error: {proc.stderr}")
        except FileNotFoundError:
            # Lightweight structural sanity check when node is absent
            self.assertEqual(js_code.count("{"), js_code.count("}"), "Unbalanced JS braces")
            self.assertEqual(js_code.count("("), js_code.count(")"), "Unbalanced JS parens")
        finally:
            Path(tmp_js).unlink(missing_ok=True)


if __name__ == "__main__":
    unittest.main()
