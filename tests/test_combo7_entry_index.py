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
        self.assertEqual(base["formula_id"], "V2_DualAnchor_Val50_ema3")
        self.assertEqual(base["transform"], "dual_anchor")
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
        # Strict monotonicity across all 4 tiers on 1y return, 1y win rate, 6m avg loss, mean_loss, rec_med_td, p_trapped_20d
        for i in range(3):
            self.assertLess(full_rows[i]["h250"]["mean_ret"], full_rows[i + 1]["h250"]["mean_ret"])
            self.assertLess(full_rows[i]["h250"]["win_rate"], full_rows[i + 1]["h250"]["win_rate"])
            self.assertLess(full_rows[i]["h120"]["mean_dd"], full_rows[i + 1]["h120"]["mean_dd"])
            self.assertLess(full_rows[i]["lifetime"]["mean_loss"], full_rows[i + 1]["lifetime"]["mean_loss"])
            self.assertGreater(full_rows[i]["lifetime"]["rec_med_td"], full_rows[i + 1]["lifetime"]["rec_med_td"])
            self.assertGreater(full_rows[i]["lifetime"]["p_trapped_20d"], full_rows[i + 1]["lifetime"]["p_trapped_20d"])
        # V2 achieves STRICT monotonicity across all 4 tiers on BOTH mean & median recovery durations
        for key in ("rec_mean_td", "trapped20_rec_mean_td"):
            for i in range(3):
                self.assertGreater(full_rows[i]["lifetime"][key], full_rows[i + 1]["lifetime"][key])
        for wk in ("full", "early", "recent"):
            self.assertIn(wk, base["scorecard"]["unconditional_lifetime"])
            self.assertIn(wk, base["scorecard"]["s8_unconditional_lifetime"])
            self.assertEqual(len(base["scorecard"][f"s8_{wk}"]), 4)
            for r in base["scorecard"][wk]:
                self.assertIn("lifetime", r)
            for r8 in base["scorecard"][f"s8_{wk}"]:
                self.assertIn("lifetime", r8)
        self.assertIn("s8_ic_summary", base["scorecard"])
        self.assertLess(
            base["scorecard"]["s8_full"][0]["lifetime"]["p_loss_le8"],
            base["scorecard"]["full"][0]["lifetime"]["p_loss_le8"],
        )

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
        self.assertAlmostEqual(r21["score"], 71.3, delta=0.1)
        pmap = {p["id"]: p["score"] for p in r21["pillars"]}
        self.assertAlmostEqual(pmap["p_val"], 65.2, delta=0.2)
        self.assertAlmostEqual(pmap["p_m4"], 81.9, delta=0.2)
        self.assertAlmostEqual(pmap["p_c7"], 73.4, delta=0.2)

        r24_a = update_and_evaluate_entry_index(trade_date="2026-12-24", eq_df=edf, persist=False)
        r24_b = update_and_evaluate_entry_index(trade_date="2026-12-24", eq_df=edf, persist=False)
        self.assertIsNotNone(r24_a)
        self.assertEqual(r24_a["score"], r24_b["score"])
        self.assertAlmostEqual(r24_a["pool_dy_med"], 4.54, delta=0.05)
        self.assertIn("长期赔率分", r24_a["reason_summary"])
        self.assertIn("18年同档位一把满仓实测", r24_a["history_summary"])
        self.assertIn("s8_tier_stats_full", r24_a)
        self.assertIn("💎⑧中频Ultra 同档18年满仓实测", r24_a["s8_history_summary"])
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
        self.assertIn("持股体验", text_b)
        self.assertIn("总体均浮亏", text_b)
        self.assertIn("浮亏8%以上概率", text_b)
        self.assertIn("被套概率", text_b)
        self.assertIn("20天不回本", text_b)
        self.assertIn("连续20天不回本是被套", text_b)
        self.assertIn("若被套回本平均", text_b)
        self.assertIn("长期赔率分", text_b)
        self.assertIn("短期防坑分", text_b)
        self.assertIn("推荐入市指数", html_b)
        self.assertIn("持股体验", html_b)
        self.assertIn("总体均浮亏", html_b)
        self.assertIn("浮亏8%以上概率", html_b)
        self.assertIn("被套概率", html_b)
        self.assertIn("连续20天不回本是被套", html_b)
        self.assertIn("若被套回本平均", html_b)
        self.assertNotIn("行动建议：", text_b)
        self.assertNotIn("满仓行动建议", html_b)
        self.assertIn("当前档位18年满仓实测", html_b)
        self.assertNotIn("白话状态", html_b)
        self.assertNotIn("经5年平滑Z分布+EMA(3)合成", html_b)
        self.assertIn("双核⑦/⑧通用推荐入市指数", text_b)
        self.assertIn("💎⑧中频Ultra 同档18年满仓实测", text_b)
        self.assertIn("双核 ⑦/⑧ 通用推荐入市指数", html_b)
        self.assertIn("一分双表", html_b)
        self.assertIn("💎⑧ 中频Ultra", html_b)
        self.assertIn("18年回测显示偏热区持币等高分在1年/2年维度几乎全部跑输直接满仓。", html_b)
        self.assertIn("18年回测显示偏热区持币等高分在1年/2年维度几乎全部跑输直接满仓。", text_b)

    def test_06_email_mobile_responsive_markup(self) -> None:
        from scripts.run_daily_paper import _build_replay_result_for_test, _load_ah_replay_for_test, _load_hs300_replay_for_test

        replay = _build_replay_result_for_test()
        ah = _load_ah_replay_for_test()
        hs = _load_hs300_replay_for_test()
        _, _, html_b = build_notification_email(replay, is_heartbeat=True, ah_result=ah, hs300_result=hs)
        self.assertIn('name="viewport"', html_b)
        self.assertIn("x-apple-disable-message-reformatting", html_b)
        self.assertIn("format-detection", html_b)
        self.assertIn("@media only screen and (max-width: 620px)", html_b)
        self.assertIn("-webkit-overflow-scrolling:touch", html_b)
        self.assertIn("m-stack", html_b)
        self.assertIn("m-swipe-hint", html_b)
        self.assertIn("max-width:780px", html_b)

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
            "V2_DualAnchor_Val50_ema3",
            "stroke-dasharray=\"5,4\"",
            "history_monthly_19y",
            "长期赔率分",
            "短期防坑分",
            "30 秒看懂指数怎么算、怎么用",
            "推荐入市指数 · 持股体验",
            "总体最大浮亏",
            "单次最长水下",
            "浮亏8%以上概率",
            "被套概率",
            "连续20天不回本是被套",
            "若被套单次回本",
            "若被套回本平均",
            'id="ei-strat-s8"',
            'id="ei-strat-s7"',
            "双核 ⑦/⑧ 通用推荐入市指数",
            "一分双表",
            "s8_full",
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

    def test_05_email_prioritizes_strategy_2_6_7_together(self) -> None:
        import copy

        replay = _build_replay_result_for_test()
        ah = _load_ah_replay_for_test()
        hs = _load_hs300_replay_for_test()

        # Case A: Pure heartbeat (no trades anywhere) — 3-second executive zone + visual divider + non-focus/tables below
        r_clean = copy.deepcopy(replay)
        r_clean["executed_trades"] = []
        for s_item in r_clean.get("summary_by_strat", {}).values():
            s_item["trades_count"] = 0
            s_item["trades"] = []
        subj_a, text_a, html_a = build_notification_email(r_clean, is_heartbeat=True, ah_result=ah, hs300_result=hs)
        self.assertIn("[八策略周报·主力不动]", subj_a)
        self.assertIn("⑧中频Ultra", subj_a)
        self.assertIn("⑦Pro", subj_a)
        self.assertNotIn("推荐入市指数", subj_a)
        self.assertIn("今日主力无需动手", html_a)
        self.assertNotIn("本日无动态池换血", html_a)
        self.assertNotIn("尾盘信号已准时生成", html_a)
        self.assertLess(html_a.index("主力组合专区"), html_a.index("推荐入市指数"))
        self.assertLess(html_a.index("推荐入市指数"), html_a.index("沪深300高股息 Top4(Pro"))
        self.assertLess(html_a.index("沪深300高股息 Top4(Pro"), html_a.index("以下为非主力观察池"))
        self.assertLess(html_a.index("以下为非主力观察池"), html_a.index("二、非主力观察池今日操作"))
        self.assertLess(html_a.index("二、非主力观察池今日操作"), html_a.index("三、八大策略"))
        # Plain text ordering matches (use section header bracket to avoid KPI summary bullet)
        self.assertLess(text_a.index("主力组合专区"), text_a.index("推荐入市指数"))
        self.assertLess(text_a.index("推荐入市指数"), text_a.index("[⑥ 沪深300高股息 Top4(Pro"))
        self.assertLess(text_a.index("[⑥ 沪深300高股息 Top4(Pro"), text_a.index("以下为非主力观察池"))
        self.assertLess(text_a.index("以下为非主力观察池"), text_a.index("二、非主力观察池今日操作"))
        self.assertLess(text_a.index("二、非主力观察池今日操作"), text_a.index("三、八大策略"))

        # Case B: Simulated trade on ② (m4_weekly) + ① (m1_daily)
        r_tr = copy.deepcopy(r_clean)
        t_m4 = {
            "action": "BUY", "code": "sh513100", "name": "纳指ETF_M4模拟", "shares": 1000,
            "exec_price": 1.50, "amount": 1500.0, "commission": 5.0, "realized_pnl": 0.0,
        }
        t_m1 = {
            "action": "SELL", "code": "sh518880", "name": "黄金ETF_M1模拟", "shares": 500,
            "exec_price": 6.00, "amount": 3000.0, "commission": 5.0, "realized_pnl": 120.0,
        }
        r_tr["executed_trades"] = [t_m4, t_m1]
        r_tr["summary_by_strat"]["m4_weekly"]["trades_count"] = 1
        r_tr["summary_by_strat"]["m4_weekly"]["trades"] = [t_m4]
        r_tr["summary_by_strat"]["m1_daily"]["trades_count"] = 1
        r_tr["summary_by_strat"]["m1_daily"]["trades"] = [t_m1]
        subj_b, text_b, html_b = build_notification_email(r_tr, ah_result=ah, hs300_result=hs)
        self.assertTrue(subj_b.startswith("[🔴主力调仓]"), f"Unexpected subject: {subj_b}")
        div_h = html_b.index("以下为非主力观察池")
        sec2_h = html_b.index("二、非主力观察池今日操作")
        self.assertLess(html_b.index("纳指ETF_M4模拟"), div_h)
        self.assertGreater(html_b.index("黄金ETF_M1模拟"), sec2_h)
        self.assertIn("主力今日需操作（共 1 笔）", html_b)
        self.assertIn("共 1 笔变动", html_b)
        div_t = text_b.index("以下为非主力观察池")
        sec2_t = text_b.index("二、非主力观察池今日操作")
        self.assertLess(text_b.index("纳指ETF_M4模拟"), div_t)
        self.assertGreater(text_b.index("黄金ETF_M1模拟"), sec2_t)

        # Case C: ONLY non-focus ① (m1_daily) trades — subject & top bar explicitly say 主力不动
        r_obs = copy.deepcopy(r_clean)
        r_obs["executed_trades"] = [t_m1]
        r_obs["summary_by_strat"]["m1_daily"]["trades_count"] = 1
        r_obs["summary_by_strat"]["m1_daily"]["trades"] = [t_m1]
        subj_c, text_c, html_c = build_notification_email(r_obs, ah_result=ah, hs300_result=hs)
        self.assertTrue(subj_c.startswith("[观察池调仓·主力不动]"), f"Unexpected subject: {subj_c}")
        self.assertIn("今日主力无需动手", html_c)
        self.assertIn("观察池另有 1 笔变动", html_c)
        self.assertGreater(html_c.index("黄金ETF_M1模拟"), html_c.index("二、非主力观察池今日操作"))
        self.assertIn("观察池另有 1 笔变动", text_c)
        self.assertGreater(text_c.index("黄金ETF_M1模拟"), text_c.index("二、非主力观察池今日操作"))


if __name__ == "__main__":
    unittest.main()
