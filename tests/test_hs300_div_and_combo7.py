"""Comprehensive essence audit & regression test suite for Strategy 6 (HS300-Pro) & Strategy 7 (Combo Pro)."""

from __future__ import annotations

import json
import re
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent

from etf_quant.ah_data_fetcher import AssetSpec
from etf_quant.hs300_div_fetcher import (
    HS300_CONSTITUENTS_PATH,
    HS300_DIV_CACHE_DIR,
    HS300_STOCK_META_PATH,
    load_active_pool_specs,
    load_hs300_active_dataset,
)
from etf_quant.hs300_div_model import (
    DEFAULT_HS300_DIV_PARAMS,
    HS300_DASHBOARD_PATH,
    HS300_STATE_PATH,
    enrich_hs300_features,
    evaluate_hs300_live_signals,
    select_hs300_top20_pool,
)
from etf_quant.paper_trader import (
    COMBO_SPEC,
    COMBO_ULTRA_SPEC,
    COMBO_V2_SPEC,
    MULTI_DECISIONS_PATH,
    MULTI_EQUITY_PATH,
    MULTI_STATE_PATH,
    MULTI_TRADES_PATH,
    STRATEGY_SPECS,
    _calc_fifo_div_tax,
    _credit_stock_dividends,
    _etf_name,
    _init_account,
    _rebalance_account,
    compute_combo_balance,
)


class TestHS300DivAndCombo7(unittest.TestCase):
    def test_01_strategy_specs_and_pool(self) -> None:
        ids = [s[0] for s in STRATEGY_SPECS]
        self.assertEqual(ids, ["m1_daily", "m4_weekly", "s15_dividend", "ah_div20", "hs300_div20", "m4_ultra_wf", "hs300_ultra"])
        self.assertEqual(COMBO_SPEC[0], "combo_m4_ah")
        self.assertEqual(COMBO_V2_SPEC[0], "combo_m4_hs300")
        self.assertEqual(COMBO_ULTRA_SPEC[0], "combo_ultra")

        pool, tag, rdate = load_active_pool_specs()
        self.assertEqual(len(pool), 20)
        self.assertEqual(tag, "2026-05")
        self.assertTrue(len(rdate) == 10)
        # Verify Chinese names resolve for every pool stock
        for sp in pool:
            self.assertNotEqual(_etf_name(sp.code), sp.code)

    def test_02_parity_rules_annualized_roe_and_payout(self) -> None:
        pool, _, _ = load_active_pool_specs()
        ds, _ = load_hs300_active_dataset(pool, use_cache=True, refresh_quotes=False)
        non_bank = next(sp for sp in pool if not sp.is_bank)
        df = enrich_hs300_features(non_bank, ds, as_of_date="2026-12-23")
        for col in ("roe_ann", "eps_ann", "roe_3y_avg", "roe_to_pb_ann", "payout_ratio", "decay_r2_fail", "eff_fund_ok", "vol250", "avg_turn60"):
            self.assertIn(col, df.columns)
        # Verify annualized ROE/PB equals roe_ann / pb where pb > 0.1
        valid = df[(df["pb"] > 0.1) & df["roe_ann"].notna()]
        self.assertGreater(len(valid), 100)
        diff = np.nanmax(np.abs(valid["roe_to_pb_ann"] - (valid["roe_ann"] / valid["pb"])))
        self.assertLess(diff, 1e-8)

        # Verify pure-cash parameter lock (NO bond ETFs, P1 -12/-6 -> 50%, F2 22/16 -> 0%, G4 20%, G5a buf 12)
        p = DEFAULT_HS300_DIV_PARAMS
        self.assertEqual(p["buffer_k"], 12)
        self.assertEqual(p["ret90_no_chase"], 0.20)
        self.assertEqual(p["dd_brake_trigger"], -0.12)
        self.assertEqual(p["dd_brake_release"], -0.06)
        self.assertEqual(p["dd_brake_scale"], 0.50)
        self.assertEqual(p["dvol_trigger"], 0.22)
        self.assertEqual(p["dvol_release"], 0.16)

    def test_03_reset_failsafe_under_12_stocks(self) -> None:
        # Simulate broken/empty candidate fetch -> must return [] so caller keeps previous pool
        res = select_hs300_top20_pool({}, [], ["sz000651"], as_of_date="2027-01-04")
        self.assertEqual(res, [])

    def test_04_chain_link_continuity_and_shield_hysteresis(self) -> None:
        pool, tag, _ = load_active_pool_specs()
        ds, _ = load_hs300_active_dataset(pool, use_cache=True, refresh_quotes=False)
        st = json.loads(HS300_STATE_PATH.read_text(encoding="utf-8"))
        # Re-evaluating the same signal date (2026-12-23) must be strictly idempotent on pool_index_history
        live1 = evaluate_hs300_live_signals(ds, pool, st, as_of_date="2026-12-23", pool_reset_tag=tag)
        live2 = evaluate_hs300_live_signals(ds, pool, {**st, "pool_index_history": live1["pool_index_history"]}, as_of_date="2026-12-23", pool_reset_tag=tag)
        self.assertAlmostEqual(
            live1["pool_index_history"]["2026-12-23"],
            live2["pool_index_history"]["2026-12-23"],
            places=8,
        )
        # Verify P1 brake (-12% -> 0.50) and F2 breaker (>22% -> 0.00) hysteresis flags
        fake_dd_st = dict(st)
        hist = dict(st["pool_index_history"])
        le_keys = sorted(k for k in hist.keys() if k <= "2026-12-23")
        peak_v = max(hist[k] for k in le_keys[-250:])
        # Drop pool index below -13% from peak on the signal day and prior day -> dd_brake must activate
        hist[le_keys[-1]] = round(peak_v * 0.85, 8)
        hist[le_keys[-2]] = round(peak_v * 0.85, 8)
        fake_dd_st["pool_index_history"] = hist
        fake_dd_st["dd_brake_active"] = False
        live_dd = evaluate_hs300_live_signals(ds, pool, fake_dd_st, as_of_date="2026-12-23", pool_reset_tag=tag)
        self.assertTrue(live_dd["dd_brake_active"])
        self.assertEqual(live_dd["target_equity_exposure"], 0.50)

        # Inject severe 20d downside shock -> F2 breaker must cut to 0% pure cash
        fake_dv_st = dict(fake_dd_st)
        ret_le_keys = sorted(k for k in st["pool_ret_history"].keys() if k <= "2026-12-23")
        fake_dv_st["pool_ret_history"] = {k: -0.025 for k in ret_le_keys[-25:]}
        fake_dv_st["dvol_breaker_active"] = False
        live_dv = evaluate_hs300_live_signals(ds, pool, fake_dv_st, as_of_date="2026-12-23", pool_reset_tag=tag)
        self.assertTrue(live_dv["dvol_breaker_active"])
        self.assertEqual(live_dv["target_equity_exposure"], 0.0)
        self.assertEqual(sum(s["target_weight"] for s in live_dv["signals"]), 0.0)

    def test_05_greedy_fill_and_dual_cache_div_tax(self) -> None:
        m_st = json.loads(MULTI_STATE_PATH.read_text(encoding="utf-8"))
        hs_acct = m_st["accounts"]["hs300_div20"]
        # Must hold all 4 target stocks including high-priced 山西汾酒 (600809) with >85% utilization
        self.assertEqual(len(hs_acct["positions"]), 4)
        self.assertIn("sh600809", hs_acct["positions"])
        util = 1.0 - float(hs_acct["cash"]) / float(hs_acct["prev_equity"])
        self.assertGreater(util, 0.90)

        # Test dual-cache dividend crediting + FIFO tax on a HS300-only stock (601838 成都银行)
        acct = _init_account(100000.0)
        acct["positions"]["sh601838"] = {
            "code": "sh601838",
            "name": "成都银行",
            "shares": 1000,
            "avg_cost": 15.0,
            "last_price": 15.0,
            "lots": [{"buy_date": "2025-07-01", "shares": 1000, "unpaid_dps": 0.0}],
        }
        div_csv = HS300_DIV_CACHE_DIR / "div_601838.csv"
        self.assertTrue(div_csv.exists())
        ddf = pd.read_csv(div_csv)
        ex_sample = str(ddf["ex_date"].iloc[-1])[:10]
        prev_day = (pd.to_datetime(ex_sample) - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
        cash_before = float(acct["cash"])
        notes = _credit_stock_dividends(acct, ex_sample, prev_day, default_buy_date="2025-07-01")
        self.assertTrue(len(notes) >= 1)
        self.assertGreater(float(acct["cash"]), cash_before)
        # Selling within 10 days of buy_date triggers 20% FIFO tax
        acct["positions"]["sh601838"]["lots"][0]["buy_date"] = prev_day
        tax = _calc_fifo_div_tax(acct["positions"]["sh601838"], 1000, ex_sample, prev_day)
        self.assertGreater(tax, 0.0)

    def test_06_backfill_ledgers_and_zero_mutation_vs_baseline(self) -> None:
        snap_dir = Path(r"C:\Users\nrlin2\.gemini\antigravity\brain\9976e66c-e7e1-4d72-aebf-c83590d91d02\scratch\pre_7strat_snapshot")
        if not (snap_dir / "multi_equity_curve.csv").exists():
            self.skipTest("Local pre_7strat_snapshot directory not present in this environment.")
        base_eq = pd.read_csv(snap_dir / "multi_equity_curve.csv")
        cur_eq = pd.read_csv(MULTI_EQUITY_PATH)
        self.assertGreaterEqual(len(cur_eq), len(base_eq))
        cur_base = cur_eq[cur_eq["date"].astype(str).isin(set(base_eq["date"].astype(str)))].reset_index(drop=True)
        self.assertEqual(len(cur_base), len(base_eq))
        for col in base_eq.columns:
            if col == "date":
                self.assertTrue((base_eq[col].astype(str) == cur_base[col].astype(str)).all())
            else:
                diff = np.max(np.abs(base_eq[col].astype(float).to_numpy() - cur_base[col].astype(float).to_numpy()))
                self.assertLessEqual(diff, 1e-12, f"Baseline column mutated: {col} ({diff})")
        for new_col in ("hs300_div20_equity", "combo_m4_hs300_equity"):
            self.assertIn(new_col, cur_eq.columns)
            self.assertTrue(np.isfinite(cur_eq[new_col].astype(float)).all())

        base_st = json.loads((snap_dir / "multi_state.json").read_text(encoding="utf-8"))
        cur_st = json.loads(MULTI_STATE_PATH.read_text(encoding="utf-8"))
        if cur_st.get("last_run_date") == base_st.get("last_run_date"):
            for sid in ("m1_daily", "m4_weekly", "s15_dividend", "ah_div20"):
                self.assertEqual(base_st["accounts"][sid], cur_st["accounts"][sid])
            self.assertEqual(base_st["combo_state"], cur_st["combo_state"])
        else:
            self.assertGreater(str(cur_st.get("last_run_date")), str(base_st.get("last_run_date")))
            for sid in ("m1_daily", "m4_weekly", "s15_dividend", "ah_div20", "hs300_div20"):
                self.assertIn(sid, cur_st["accounts"])
                self.assertTrue(np.isfinite(float(cur_st["accounts"][sid]["prev_equity"])))
            for k in base_st["combo_state"].keys():
                self.assertIn(k, cur_st["combo_state"])

    def test_07_dashboard_js_dom_and_workflow(self) -> None:
        idx_html = (REPO_ROOT / "docs" / "index.html").read_text(encoding="utf-8")
        self.assertIn("被套天数", idx_html)
        self.assertIn("回撤修复", idx_html)
        self.assertIn("combo_m4_hs300", idx_html)
        self.assertIn('id="tab-hs300"', idx_html)
        self.assertIn('data-tab="hs300"', idx_html)
        self.assertIn('id="tab-archive"', idx_html)
        self.assertNotIn('id="div-panel-hs300"', idx_html)
        self.assertIn('id="hs300-years-table"', idx_html)
        self.assertFalse(HS300_DASHBOARD_PATH.exists(), "Standalone hs300_div_signals.html should be removed")

        # Extract inline <script> and validate syntax with node if installed
        m = re.search(r"<script>(.*)</script>", idx_html, re.S)
        self.assertIsNotNone(m)
        js_code = m.group(1)
        # Cross-check every literal getElementById("...") exists as id="..." in HTML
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
            pass
        finally:
            Path(tmp_js).unlink(missing_ok=True)

        # Workflow check: keep docs/index.html & drop removed standalone HTMLs, keep workflow_dispatch + cron
        wf = (REPO_ROOT / ".github" / "workflows" / "daily_paper.yml").read_text(encoding="utf-8")
        self.assertIn("docs/index.html", wf)
        self.assertNotIn("docs/hs300_div_signals.html", wf)
        self.assertNotIn("docs/ah_signals.html", wf)
        self.assertIn("workflow_dispatch:", wf)
        self.assertIn('cron: "52 6 * * 1-5"', wf)
        self.assertIn('cron: "24 7 * * 1-5"', wf)

    def test_08_cache_size_and_required_files(self) -> None:
        self.assertTrue(HS300_CONSTITUENTS_PATH.exists())
        self.assertTrue(HS300_STOCK_META_PATH.exists())
        total_bytes = sum(p.stat().st_size for p in HS300_DIV_CACHE_DIR.rglob("*") if p.is_file())
        # Keep repo lean (< 25 MB for all 20 stocks x 19y klines + fin/div + json meta)
        self.assertLess(total_bytes, 25 * 1024 * 1024, f"Cache too large: {total_bytes/1e6:.2f} MB")

    def test_09_high_price_cap_blocks_moutai_and_flex_one_lot_no_churn(self) -> None:
        from etf_quant.paper_trader import FLEX_ONE_LOT_MAX_RATIO, MAX_STOCK_LOT_COST_RMB

        self.assertEqual(DEFAULT_HS300_DIV_PARAMS["max_share_price"], 300.0)
        self.assertEqual(MAX_STOCK_LOT_COST_RMB, 30000.0)
        self.assertEqual(FLEX_ONE_LOT_MAX_RATIO, 1.45)

        # 1) Pool filter strictly blocks 1,530 RMB stock (茅台 class) while allowing 200 RMB stock (宁德时代/汾酒 class)
        def _mk_df(px: float, dy: float = 5.0) -> pd.DataFrame:
            return pd.DataFrame([{
                "date": "2027-01-04",
                "raw_close": px,
                "listed_days": 500,
                "eff_fund_ok": True,
                "avg_turn60": 5e8,
                "dy_pct": dy,
                "ttm_dps": px * dy / 100.0,
                "ttm_dps_1y": px * dy / 100.0,
                "roe_3y_avg": 25.0,
                "vol250": 0.20,
            }])

        specs = [
            AssetSpec("sh600519", "600519", "贵州茅台", "HS300_DIV", "饮料"),
            AssetSpec("sh600809", "600809", "山西汾酒", "HS300_DIV", "饮料"),
            AssetSpec("sz300750", "300750", "宁德时代", "HS300_DIV", "电源设备"),
        ]
        frames = {
            "sh600519": _mk_df(1530.0, 5.0),
            "sh600809": _mk_df(152.0, 4.3),
            "sz300750": _mk_df(208.0, 4.0),
        }
        chosen = select_hs300_top20_pool(frames, specs, [], as_of_date="2027-01-04", params={"pool_min_valid_abort": 1})
        chosen_codes = {s.code for s in chosen}
        self.assertNotIn("sh600519", chosen_codes)
        self.assertIn("sh600809", chosen_codes)
        self.assertIn("sz300750", chosen_codes)

        # 2) Flexible 1-lot rounding buys 100 shares of 汾酒 (149元, 1手=14,900 vs tw=12.6%=12,600, ratio=1.18<=1.45)
        quotes = {
            "sz000651": {"price": 39.5, "bid1": 39.5, "ask1": 39.5, "up_limit": 0.0, "down_limit": 0.0},
            "sh601838": {"price": 20.8, "bid1": 20.8, "ask1": 20.8, "up_limit": 0.0, "down_limit": 0.0},
            "sz000333": {"price": 93.3, "bid1": 93.3, "ask1": 93.3, "up_limit": 0.0, "down_limit": 0.0},
            "sh600809": {"price": 149.0, "bid1": 149.0, "ask1": 149.0, "up_limit": 0.0, "down_limit": 0.0},
        }
        tgt = {"sz000651": 0.353, "sh601838": 0.272, "sz000333": 0.249, "sh600809": 0.126}
        acct = _init_account(100000.0)
        trs1, _, _, _, _ = _rebalance_account(
            acct, tgt, quotes, sid="hs300_div20", sname="HS300-Pro",
            trade_date="2026-12-18", time_bjt="2026-12-18 15:00:00", reason="init",
            is_stock=True, allow_trade=True, greedy_fill=True,
        )
        self.assertEqual(acct["positions"]["sh600809"]["shares"], 100)
        self.assertTrue(len(trs1) == 4)

        # 3) Anti-churn check: re-running rebalance on identical prices & weights must produce ZERO trades
        trs2, _, _, _, _ = _rebalance_account(
            acct, tgt, quotes, sid="hs300_div20", sname="HS300-Pro",
            trade_date="2026-12-21", time_bjt="2026-12-21 15:00:00", reason="recheck",
            is_stock=True, allow_trade=True, greedy_fill=True,
        )
        self.assertEqual(trs2, [], f"Expected zero churn trades, got: {trs2}")

        # 4) Ultra-expensive stock (茅台 1,530元, 1手=153,000 > 30,000) is NEVER bought even at high target weight
        acct_m = _init_account(100000.0)
        quotes_m = {"sh600519": {"price": 1530.0, "bid1": 1530.0, "ask1": 1530.0, "up_limit": 0.0, "down_limit": 0.0}}
        _rebalance_account(
            acct_m, {"sh600519": 0.35}, quotes_m, sid="hs300_div20", sname="HS300-Pro",
            trade_date="2026-12-24", time_bjt="2026-12-24 15:00:00", reason="moutai_guard",
            is_stock=True, allow_trade=True, greedy_fill=True,
        )
        self.assertNotIn("sh600519", acct_m["positions"])

        # 5) Defensive 50% P1 brake (tw=6.3%, target=6,300 vs 1手=14,900, ratio=2.36>1.45) does NOT force-buy 1 lot
        acct_b = _init_account(100000.0)
        _rebalance_account(
            acct_b, {"sh600809": 0.063}, quotes, sid="hs300_div20", sname="HS300-Pro",
            trade_date="2026-12-24", time_bjt="2026-12-24 15:00:00", reason="brake_guard",
            is_stock=True, allow_trade=True, greedy_fill=True,
        )
        self.assertNotIn("sh600809", acct_b["positions"])

    def test_10_star_chinext_optional_filter_and_mainboard_fallback(self) -> None:
        from etf_quant.hs300_div_model import (
            _select_top4_raw_weights,
            board_label,
            is_star_or_chinext,
        )
        from etf_quant.paper_trader import build_notification_email
        from scripts.run_daily_paper import _build_replay_result_for_test, _load_ah_replay_for_test, _load_hs300_replay_for_test

        self.assertEqual(board_label("sz300628"), "创业板")
        self.assertEqual(board_label("sh688981"), "科创板")
        self.assertEqual(board_label("sh600036"), "主板")
        self.assertTrue(is_star_or_chinext("sz300628"))
        self.assertTrue(is_star_or_chinext("sh688001"))
        self.assertFalse(is_star_or_chinext("sz000651"))
        self.assertFalse(DEFAULT_HS300_DIV_PARAMS["exclude_star_chinext"])

        def _mk(code: str, name: str, sector: str, px: float = 40.0, vol60: float = 0.20) -> dict:
            return {
                "spec": AssetSpec(code, code[2:], name, "HS300_DIV", sector),
                "price": px,
                "vol60": vol60,
                "overheated": False,
                "ret90": 0.05,
                "fund_ok": True,
            }

        elig = [
            _mk("sz300628", "亿联网络", "通信"),
            _mk("sh601838", "成都银行", "银行"),
            _mk("sz000651", "格力电器", "消费家电"),
            _mk("sz000333", "美的集团", "消费家电"),
            _mk("sh600900", "长江电力", "电力公用"),
            _mk("sh688001", "科创示例", "电子"),
        ]
        by_code = {x["spec"].code: x for x in elig}
        rank_pos = {x["spec"].code: i + 1 for i, x in enumerate(elig)}

        # Default (exclude_sc=False): ChiNext stock enters Top4
        rw_def, _, _ = _select_top4_raw_weights(elig, by_code, rank_pos, [], DEFAULT_HS300_DIV_PARAMS, exclude_sc=False)
        self.assertIn("sz300628", rw_def)
        self.assertAlmostEqual(sum(rw_def.values()), 1.0, places=6)

        # Method-A opt-in (exclude_sc=True): skips 300/688 and promotes 长江电力 (600900)
        rw_main, _, _ = _select_top4_raw_weights(elig, by_code, rank_pos, ["sz300628"], DEFAULT_HS300_DIV_PARAMS, exclude_sc=True)
        self.assertNotIn("sz300628", rw_main)
        self.assertNotIn("sh688001", rw_main)
        self.assertIn("sh600900", rw_main)
        self.assertEqual(len(rw_main), 4)
        self.assertAlmostEqual(sum(rw_main.values()), 1.0, places=6)

        # Email rendering: hidden when False, visible amber card + GitHub link when True
        replay = _build_replay_result_for_test()
        ah = _load_ah_replay_for_test()
        hs_clean = _load_hs300_replay_for_test()
        hs_clean["live"]["exclude_star_chinext"] = False
        hs_clean["live"]["mainboard_fallback"] = {"has_star_chinext_in_top4": False, "blocked_stocks": [], "alt_top4": []}
        _, txt0, html0 = build_notification_email(replay, ah_result=ah, hs300_result=hs_clean)
        self.assertNotIn("无双创板权限 · 纯主板替代 Top4 方案", html0)
        self.assertNotIn("无双创板权限 · 纯主板替代 Top4 方案", txt0)

        hs_sc = _load_hs300_replay_for_test()
        hs_sc["live"]["exclude_star_chinext"] = False
        hs_sc["live"]["mainboard_fallback"] = {
            "has_star_chinext_in_top4": True,
            "blocked_stocks": [{"code": "sz300628", "symbol": "300628", "name": "亿联网络", "board": "创业板", "target_weight": 0.25}],
            "alt_top4": [{"rank": 5, "code": "sh600900", "symbol": "600900", "name": "长江电力", "sector": "电力公用", "board": "主板", "price": 28.5, "dy_pct": 3.8, "ret90_pct": 2.0, "target_weight": 0.25}],
        }
        _, txt1, html1 = build_notification_email(replay, ah_result=ah, hs300_result=hs_sc)
        self.assertIn("无双创板权限 · 纯主板替代 Top4 方案", html1)
        self.assertIn("HS300_EXCLUDE_STAR_CHINEXT", html1)
        self.assertIn("长江电力", html1)
        self.assertIn("settings/variables/actions", html1)
        self.assertIn("无双创板权限 · 纯主板替代 Top4 方案", txt1)

        # Workflow check
        wf = (REPO_ROOT / ".github" / "workflows" / "daily_paper.yml").read_text(encoding="utf-8")
        self.assertIn("exclude_star_chinext:", wf)
        self.assertIn("HS300_EXCLUDE_STAR_CHINEXT:", wf)
        self.assertIn("vars.HS300_EXCLUDE_STAR_CHINEXT", wf)

    def test_11_hs300_10pct_micro_rebal_damper_and_shield_bypass(self) -> None:
        from etf_quant.paper_trader import HS300_MICRO_REBAL_MIN_RATIO, HS300_MICRO_REBAL_MIN_RMB

        # 1) Constants locked to validated 10% drift deadband
        self.assertEqual(HS300_MICRO_REBAL_MIN_RMB, 2000.0)
        self.assertEqual(HS300_MICRO_REBAL_MIN_RATIO, 0.10)

        quotes = {
            "sz000651": {"price": 35.0, "bid1": 35.0, "ask1": 35.0, "up_limit": 0.0, "down_limit": 0.0},
            "sh601838": {"price": 20.0, "bid1": 20.0, "ask1": 20.0, "up_limit": 0.0, "down_limit": 0.0},
            "sz000333": {"price": 85.0, "bid1": 85.0, "ask1": 85.0, "up_limit": 0.0, "down_limit": 0.0},
            "sh600900": {"price": 25.0, "bid1": 25.0, "ask1": 25.0, "up_limit": 0.0, "down_limit": 0.0},
            "sh600809": {"price": 150.0, "bid1": 150.0, "ask1": 150.0, "up_limit": 0.0, "down_limit": 0.0},
        }

        # 2) Ordinary rebalance: kept stocks drift <10% AND leftover cash 4,500 (<10%) -> ZERO trades (greedy_fill suppressed)
        acct2 = {
            "cash": 4500.0,
            "positions": {
                "sz000651": {"code": "sz000651", "name": "格力电器", "shares": 900, "avg_cost": 35.0, "last_price": 35.0},
                "sh601838": {"code": "sh601838", "name": "成都银行", "shares": 1500, "avg_cost": 20.0, "last_price": 20.0},
                "sz000333": {"code": "sz000333", "name": "美的集团", "shares": 400, "avg_cost": 85.0, "last_price": 85.0},
            },
        }
        trs2, _, _, _, _ = _rebalance_account(
            acct2, {"sz000651": 0.35, "sh601838": 0.27, "sz000333": 0.38}, quotes,
            sid="hs300_div20", sname="HS300-Pro",
            trade_date="2026-12-26", time_bjt="2026-12-26 15:00:00", reason="damp_ok",
            is_stock=True, allow_trade=True, greedy_fill=True,
            micro_rebal_min_rmb=HS300_MICRO_REBAL_MIN_RMB, micro_rebal_ratio=HS300_MICRO_REBAL_MIN_RATIO,
        )
        self.assertEqual(trs2, [], f"Expected 0 trades when drift <10% and cash <10%, got: {trs2}")
        self.assertEqual(acct2["positions"]["sz000651"]["shares"], 900)
        self.assertEqual(acct2["positions"]["sh601838"]["shares"], 1500)
        self.assertEqual(acct2["positions"]["sz000333"]["shares"], 400)

        # 3) Kept stock drifting >=10% executes adjustment while untouched stock stays put
        acct3 = {
            "cash": 3500.0,
            "positions": {
                "sz000651": {"code": "sz000651", "name": "格力电器", "shares": 700, "avg_cost": 35.0, "last_price": 35.0},   # 24.5% -> 38%
                "sh601838": {"code": "sh601838", "name": "成都银行", "shares": 1900, "avg_cost": 20.0, "last_price": 20.0},  # 38.0% -> 24%
                "sz000333": {"code": "sz000333", "name": "美的集团", "shares": 400, "avg_cost": 85.0, "last_price": 85.0},   # 34.0% -> 38%
            },
        }
        trs3, _, _, _, _ = _rebalance_account(
            acct3, {"sz000651": 0.38, "sh601838": 0.24, "sz000333": 0.38}, quotes,
            sid="hs300_div20", sname="HS300-Pro",
            trade_date="2026-12-26", time_bjt="2026-12-26 15:00:00", reason="big_drift",
            is_stock=True, allow_trade=True, greedy_fill=True,
            micro_rebal_min_rmb=HS300_MICRO_REBAL_MIN_RMB, micro_rebal_ratio=HS300_MICRO_REBAL_MIN_RATIO,
        )
        self.assertGreaterEqual(len(trs3), 2)
        self.assertGreater(acct3["positions"]["sz000651"]["shares"], 700)
        self.assertLess(acct3["positions"]["sh601838"]["shares"], 1900)
        self.assertEqual(acct3["positions"]["sz000333"]["shares"], 400)

        # 4) Stock swap: exits old to 0, buys new, keeps untouched stocks intact, greedy_fill deploys freed cash
        acct4 = {
            "cash": 3000.0,
            "positions": {
                "sz000651": {"code": "sz000651", "name": "格力电器", "shares": 1000, "avg_cost": 35.0, "last_price": 35.0},  # 35% -> 35%
                "sz000333": {"code": "sz000333", "name": "美的集团", "shares": 400, "avg_cost": 85.0, "last_price": 85.0},   # 34% -> 37%
                "sh601838": {"code": "sh601838", "name": "成都银行", "shares": 1400, "avg_cost": 20.0, "last_price": 20.0},  # 28% -> 0%
            },
        }
        trs4, _, _, _, _ = _rebalance_account(
            acct4, {"sz000651": 0.35, "sz000333": 0.37, "sh600900": 0.28}, quotes,
            sid="hs300_div20", sname="HS300-Pro",
            trade_date="2026-12-26", time_bjt="2026-12-26 15:00:00", reason="swap",
            is_stock=True, allow_trade=True, greedy_fill=True,
            micro_rebal_min_rmb=HS300_MICRO_REBAL_MIN_RMB, micro_rebal_ratio=HS300_MICRO_REBAL_MIN_RATIO,
        )
        self.assertNotIn("sh601838", acct4["positions"])
        self.assertIn("sh600900", acct4["positions"])
        self.assertEqual(acct4["positions"]["sz000651"]["shares"], 1000)
        self.assertEqual(acct4["positions"]["sz000333"]["shares"], 400)
        self.assertLess(acct4["cash"], 2600.0)
        self.assertGreaterEqual(len(trs4), 2)

        # 5) High-price 1-lot retention when still in Top4 (tw=9.0%, drift 6% < 10%) & liquidation when tw=0.0
        acct5 = {
            "cash": 1000.0,
            "positions": {
                "sh600809": {"code": "sh600809", "name": "山西汾酒", "shares": 100, "avg_cost": 150.0, "last_price": 150.0},
                "sz000651": {"code": "sz000651", "name": "格力电器", "shares": 2400, "avg_cost": 35.0, "last_price": 35.0},
            },
        }
        trs5_keep, _, _, _, _ = _rebalance_account(
            acct5, {"sh600809": 0.090, "sz000651": 0.910}, quotes,
            sid="hs300_div20", sname="HS300-Pro",
            trade_date="2026-12-26", time_bjt="2026-12-26 15:00:00", reason="retain_1lot",
            is_stock=True, allow_trade=True, greedy_fill=True,
            micro_rebal_min_rmb=HS300_MICRO_REBAL_MIN_RMB, micro_rebal_ratio=HS300_MICRO_REBAL_MIN_RATIO,
        )
        self.assertEqual(trs5_keep, [])
        self.assertEqual(acct5["positions"]["sh600809"]["shares"], 100)

        trs5_exit, _, _, _, _ = _rebalance_account(
            acct5, {"sz000651": 0.910}, quotes,
            sid="hs300_div20", sname="HS300-Pro",
            trade_date="2026-12-26", time_bjt="2026-12-26 15:00:00", reason="exit_top4",
            is_stock=True, allow_trade=True, greedy_fill=True,
            micro_rebal_min_rmb=HS300_MICRO_REBAL_MIN_RMB, micro_rebal_ratio=HS300_MICRO_REBAL_MIN_RATIO,
        )
        self.assertNotIn("sh600809", acct5["positions"])
        self.assertGreaterEqual(len(trs5_exit), 1)

        # 6a) Shield bypass (micro_rebal_ratio=0.0) halves 12.6% -> 6.3% even though delta <10%
        acct6 = {
            "cash": 87400.0,
            "positions": {
                "sh601838": {"code": "sh601838", "name": "成都银行", "shares": 600, "avg_cost": 21.0, "last_price": 20.0},
            },
        }
        trs6, _, _, _, _ = _rebalance_account(
            acct6, {"sh601838": 0.063}, quotes,
            sid="hs300_div20", sname="HS300-Pro",
            trade_date="2026-12-26", time_bjt="2026-12-26 15:00:00", reason="p1_brake",
            is_stock=True, allow_trade=True, greedy_fill=False,
            micro_rebal_min_rmb=500.0, micro_rebal_ratio=0.0,
        )
        self.assertEqual(acct6["positions"]["sh601838"]["shares"], 300)
        self.assertGreaterEqual(len(trs6), 1)

        # 6b) Accumulated dividend cash >=10% on kept stocks triggers greedy_fill reinvestment
        acct6b = {
            "cash": 13000.0,
            "positions": {
                "sz000651": {"code": "sz000651", "name": "格力电器", "shares": 1000, "avg_cost": 35.0, "last_price": 35.0},  # 35% -> 40%
                "sh601838": {"code": "sh601838", "name": "成都银行", "shares": 2600, "avg_cost": 20.0, "last_price": 20.0},  # 52% -> 60%
            },
        }
        trs6b, _, _, _, _ = _rebalance_account(
            acct6b, {"sz000651": 0.40, "sh601838": 0.60}, quotes,
            sid="hs300_div20", sname="HS300-Pro",
            trade_date="2026-12-26", time_bjt="2026-12-26 15:00:00", reason="div_cash_reinvest",
            is_stock=True, allow_trade=True, greedy_fill=True,
            micro_rebal_min_rmb=HS300_MICRO_REBAL_MIN_RMB, micro_rebal_ratio=HS300_MICRO_REBAL_MIN_RATIO,
        )
        self.assertGreaterEqual(len(trs6b), 1)
        self.assertLess(acct6b["cash"], 13000.0)

    def test_12_net_target_greedy_fill_no_wash_trade_and_global_dampers(self) -> None:
        from etf_quant.paper_trader import (
            HS300_MICRO_REBAL_MIN_RATIO,
            HS300_MICRO_REBAL_MIN_RMB,
            M4_MICRO_REBAL_MIN_RATIO,
            M4_MICRO_REBAL_MIN_RMB,
        )

        def _assert_no_wash(trades: list[dict]) -> None:
            actions_by_code: dict[str, set[str]] = {}
            for t in trades:
                actions_by_code.setdefault(t["code"], set()).add(t["action"])
            for c, acts in actions_by_code.items():
                self.assertEqual(len(acts), 1, f"Same-day wash trade detected on {c}: {trades}")

        # 1) Exact 2026-12-31 ah_div20 replay with micro_ratio=0.0:
        #    sh600919 (1800 -> raw 1600, greedy +100 -> net 1700) must emit ONE SELL 100, NOT SELL 200 + BUY 100!
        q_ah = {
            "sh600036": {"price": 44.87, "bid1": 44.87, "ask1": 44.87, "up_limit": 0.0, "down_limit": 0.0},
            "sh600887": {"price": 34.66, "bid1": 34.66, "ask1": 34.66, "up_limit": 0.0, "down_limit": 0.0},
            "sh600919": {"price": 13.53, "bid1": 13.53, "ask1": 13.53, "up_limit": 0.0, "down_limit": 0.0},
            "sz000333": {"price": 94.17, "bid1": 94.17, "ask1": 94.17, "up_limit": 0.0, "down_limit": 0.0},
            "sh600377": {"price": 14.52, "bid1": 14.52, "ask1": 14.52, "up_limit": 0.0, "down_limit": 0.0},
        }
        tgt_ah = {"sh600036": 0.2842, "sh600377": 0.2809, "sz000333": 0.2227, "sh600919": 0.2121}
        acct_ah0 = {
            "cash": 144.02,
            "positions": {
                "sh600036": {"code": "sh600036", "name": "招商银行", "shares": 700, "avg_cost": 43.0, "last_price": 44.87, "lots": [{"buy_date": "2026-12-18", "shares": 700, "unpaid_dps": 0.0}]},
                "sh600887": {"code": "sh600887", "name": "伊利股份", "shares": 800, "avg_cost": 33.9, "last_price": 34.66, "lots": [{"buy_date": "2026-12-18", "shares": 800, "unpaid_dps": 0.0}]},
                "sh600919": {"code": "sh600919", "name": "江苏银行", "shares": 1800, "avg_cost": 13.4, "last_price": 13.53, "lots": [{"buy_date": "2026-12-18", "shares": 1800, "unpaid_dps": 0.0}]},
                "sz000333": {"code": "sz000333", "name": "美的集团", "shares": 200, "avg_cost": 93.0, "last_price": 94.17, "lots": [{"buy_date": "2026-12-18", "shares": 200, "unpaid_dps": 0.0}]},
            },
        }
        trs_ah0, _, _, _, _ = _rebalance_account(
            acct_ah0, tgt_ah, q_ah,
            sid="ah_div20", sname="高股息 Top4(双护盾)",
            trade_date="2026-12-31", time_bjt="2026-12-31 14:40:59", reason="rebal",
            is_stock=True, allow_trade=True, greedy_fill=True,
            micro_rebal_min_rmb=500.0, micro_rebal_ratio=0.0,
        )
        _assert_no_wash(trs_ah0)
        js_trs = [t for t in trs_ah0 if t["code"] == "sh600919"]
        self.assertEqual(len(js_trs), 1)
        self.assertEqual(js_trs[0]["action"], "SELL")
        self.assertEqual(js_trs[0]["shares"], 100)
        self.assertEqual(acct_ah0["positions"]["sh600919"]["shares"], 1700)
        # FIFO lot buy_date preserved intact (no new 2026-12-31 lot created!)
        self.assertEqual(acct_ah0["positions"]["sh600919"]["lots"], [{"buy_date": "2026-12-18", "shares": 1700, "unpaid_dps": 0.0}])

        # 2) Same 2026-12-31 ah_div20 replay WITH unified 10% ordinary-rebalance damper:
        #    sh600919 (24% -> 21%, <10% drift) stays completely untouched!
        acct_ah10 = {
            "cash": 144.02,
            "positions": {
                "sh600036": {"code": "sh600036", "name": "招商银行", "shares": 700, "avg_cost": 43.0, "last_price": 44.87, "lots": [{"buy_date": "2026-12-18", "shares": 700, "unpaid_dps": 0.0}]},
                "sh600887": {"code": "sh600887", "name": "伊利股份", "shares": 800, "avg_cost": 33.9, "last_price": 34.66, "lots": [{"buy_date": "2026-12-18", "shares": 800, "unpaid_dps": 0.0}]},
                "sh600919": {"code": "sh600919", "name": "江苏银行", "shares": 1800, "avg_cost": 13.4, "last_price": 13.53, "lots": [{"buy_date": "2026-12-18", "shares": 1800, "unpaid_dps": 0.0}]},
                "sz000333": {"code": "sz000333", "name": "美的集团", "shares": 200, "avg_cost": 93.0, "last_price": 94.17, "lots": [{"buy_date": "2026-12-18", "shares": 200, "unpaid_dps": 0.0}]},
            },
        }
        trs_ah10, _, _, _, _ = _rebalance_account(
            acct_ah10, tgt_ah, q_ah,
            sid="ah_div20", sname="高股息 Top4(双护盾)",
            trade_date="2026-12-31", time_bjt="2026-12-31 14:40:59", reason="rebal10",
            is_stock=True, allow_trade=True, greedy_fill=True,
            micro_rebal_min_rmb=HS300_MICRO_REBAL_MIN_RMB, micro_rebal_ratio=HS300_MICRO_REBAL_MIN_RATIO,
        )
        _assert_no_wash(trs_ah10)
        self.assertEqual([t for t in trs_ah10 if t["code"] == "sh600919"], [])
        self.assertEqual(acct_ah10["positions"]["sh600919"]["shares"], 1800)
        self.assertNotIn("sh600887", acct_ah10["positions"])
        self.assertIn("sh600377", acct_ah10["positions"])

        # 3) Exact cancel-to-zero case (same equity_pre=102,467.72, cur=1700 -> raw=1600, greedy restores +100 -> 1700 => ZERO trades on sh600919)
        acct_z = {
            "cash": 144.02 + 1353.0,
            "positions": {
                "sh600036": {"code": "sh600036", "name": "招商银行", "shares": 700, "avg_cost": 43.0, "last_price": 44.87, "lots": [{"buy_date": "2026-12-18", "shares": 700, "unpaid_dps": 0.0}]},
                "sh600887": {"code": "sh600887", "name": "伊利股份", "shares": 800, "avg_cost": 33.9, "last_price": 34.66, "lots": [{"buy_date": "2026-12-18", "shares": 800, "unpaid_dps": 0.0}]},
                "sh600919": {"code": "sh600919", "name": "江苏银行", "shares": 1700, "avg_cost": 13.4, "last_price": 13.53, "lots": [{"buy_date": "2026-12-18", "shares": 1700, "unpaid_dps": 0.0}]},
                "sz000333": {"code": "sz000333", "name": "美的集团", "shares": 200, "avg_cost": 93.0, "last_price": 94.17, "lots": [{"buy_date": "2026-12-18", "shares": 200, "unpaid_dps": 0.0}]},
            },
        }
        trs_z, _, _, _, _ = _rebalance_account(
            acct_z, tgt_ah, q_ah,
            sid="ah_div20", sname="高股息 Top4(双护盾)",
            trade_date="2026-12-31", time_bjt="2026-12-31 14:40:59", reason="cancel_zero",
            is_stock=True, allow_trade=True, greedy_fill=True,
            micro_rebal_min_rmb=500.0, micro_rebal_ratio=0.0,
        )
        _assert_no_wash(trs_z)
        self.assertEqual([t for t in trs_z if t["code"] == "sh600919"], [])
        self.assertEqual(acct_z["positions"]["sh600919"]["shares"], 1700)

        # 4) Limit-up fallback guard: when planned BUY hits up_limit, Step 3 MUST NOT buy back a sold stock
        q_lim = {
            "sh601838": {"price": 20.0, "bid1": 20.0, "ask1": 20.0, "up_limit": 0.0, "down_limit": 0.0},
            "sh600900": {"price": 25.0, "bid1": 25.0, "ask1": 25.0, "up_limit": 25.0, "down_limit": 0.0},  # limit-up!
            "sz000651": {"price": 35.0, "bid1": 35.0, "ask1": 35.0, "up_limit": 0.0, "down_limit": 0.0},
        }
        acct_lim = {
            "cash": 0.0,
            "positions": {
                "sh601838": {"code": "sh601838", "name": "成都银行", "shares": 2500, "avg_cost": 20.0, "last_price": 20.0},  # 50% -> 25%
                "sz000651": {"code": "sz000651", "name": "格力电器", "shares": 1400, "avg_cost": 35.0, "last_price": 35.0},  # 49% -> 45%
            },
        }
        trs_lim, _, _, _, skipped_lim = _rebalance_account(
            acct_lim, {"sh601838": 0.25, "sh600900": 0.30, "sz000651": 0.45}, q_lim,
            sid="hs300_div20", sname="HS300-Pro",
            trade_date="2027-01-04", time_bjt="2027-01-04 14:40:00", reason="lim_up_guard",
            is_stock=True, allow_trade=True, greedy_fill=True,
            micro_rebal_min_rmb=500.0, micro_rebal_ratio=0.0,
        )
        _assert_no_wash(trs_lim)
        self.assertTrue(len(skipped_lim) >= 1)
        self.assertEqual([t for t in trs_lim if t["code"] == "sh601838" and t["action"] == "BUY"], [])
        self.assertEqual([t for t in trs_lim if t["code"] == "sz000651" and t["action"] == "BUY"], [])

        # 5) Strategy 6 (hs300_div20) event scenario (micro_ratio=0.0) with high-price unaffordable stocks
        q_hs = {
            "sh601838": {"price": 21.65, "bid1": 21.65, "ask1": 21.65, "up_limit": 0.0, "down_limit": 0.0},
            "sz000651": {"price": 39.32, "bid1": 39.32, "ask1": 39.32, "up_limit": 0.0, "down_limit": 0.0},
            "sz000333": {"price": 94.17, "bid1": 94.17, "ask1": 94.17, "up_limit": 0.0, "down_limit": 0.0},
            "sh600809": {"price": 157.74, "bid1": 157.74, "ask1": 157.74, "up_limit": 0.0, "down_limit": 0.0},
            "sh601169": {"price": 6.16, "bid1": 6.16, "ask1": 6.16, "up_limit": 0.0, "down_limit": 0.0},
        }
        acct_hs = {
            "cash": 1700.0,
            "positions": {
                "sh601838": {"code": "sh601838", "name": "成都银行", "shares": 1600, "avg_cost": 20.8, "last_price": 21.65},
                "sz000651": {"code": "sz000651", "name": "格力电器", "shares": 800, "avg_cost": 39.0, "last_price": 39.32},
                "sz000333": {"code": "sz000333", "name": "美的集团", "shares": 200, "avg_cost": 93.0, "last_price": 94.17},
                "sh600809": {"code": "sh600809", "name": "山西汾酒", "shares": 100, "avg_cost": 149.0, "last_price": 157.74},
            },
        }
        trs_hs, _, _, _, _ = _rebalance_account(
            acct_hs, {"sh601838": 0.27, "sh601169": 0.26, "sz000333": 0.27, "sh600809": 0.20}, q_hs,
            sid="hs300_div20", sname="HS300-Pro",
            trade_date="2027-01-04", time_bjt="2027-01-04 14:40:00", reason="hs_reset",
            is_stock=True, allow_trade=True, greedy_fill=True,
            micro_rebal_min_rmb=500.0, micro_rebal_ratio=0.0,
        )
        _assert_no_wash(trs_hs)

        # 6) Observation ETF damper (s15_dividend): 563 RMB drift suppressed, 50% -> 75% tier shift executes
        q_s15 = {"sh515180": {"price": 1.408, "bid1": 1.408, "ask1": 1.408, "up_limit": 0.0, "down_limit": 0.0}}
        acct_s15 = {
            "cash": 50000.0,
            "positions": {"sh515180": {"code": "sh515180", "name": "中证红利ETF", "shares": 36100, "avg_cost": 1.40, "last_price": 1.408}},
        }
        trs_s15_tiny, _, _, _, _ = _rebalance_account(
            acct_s15, {"sh515180": 0.50}, q_s15,
            sid="s15_dividend", sname="红利冠军 S15",
            trade_date="2026-12-30", time_bjt="2026-12-30 14:40:47", reason="tiny_drift",
            allow_trade=True, micro_rebal_min_rmb=M4_MICRO_REBAL_MIN_RMB, micro_rebal_ratio=M4_MICRO_REBAL_MIN_RATIO,
        )
        self.assertEqual(trs_s15_tiny, [])
        trs_s15_tier, _, _, _, _ = _rebalance_account(
            acct_s15, {"sh515180": 0.75}, q_s15,
            sid="s15_dividend", sname="红利冠军 S15",
            trade_date="2026-12-31", time_bjt="2026-12-31 14:40:47", reason="tier_up",
            allow_trade=True, micro_rebal_min_rmb=M4_MICRO_REBAL_MIN_RMB, micro_rebal_ratio=M4_MICRO_REBAL_MIN_RATIO,
        )
        self.assertEqual(len(trs_s15_tier), 1)
        self.assertEqual(trs_s15_tier[0]["action"], "BUY")


if __name__ == "__main__":
    unittest.main()
