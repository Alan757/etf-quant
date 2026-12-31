"""Unit tests for constituent filtering, circuit-breaker cooldowns, holdings-first sorting, and evening backfill."""

from __future__ import annotations

import json
import shutil
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

import pandas as pd

import etf_quant.ah_data_fetcher as ahf
import etf_quant.config as cfg
import etf_quant.data_fetcher as dfet
import etf_quant.hs300_div_fetcher as hsf
import etf_quant.hs300_div_model as hsm
import scripts.evening_backfill as eb

BJT = timezone(timedelta(hours=8))


class TestConstituentAndBoardFilter(unittest.TestCase):
    def test_valid_ashare_constituent_symbol(self) -> None:
        # Reject index codes
        self.assertFalse(hsf._is_valid_ashare_constituent_symbol("000300"))
        self.assertFalse(hsf._is_valid_ashare_constituent_symbol("399001"))
        self.assertFalse(hsf._is_valid_ashare_constituent_symbol("899050"))
        self.assertFalse(hsf._is_valid_ashare_constituent_symbol("930001"))
        self.assertFalse(hsf._is_valid_ashare_constituent_symbol("931001"))
        self.assertFalse(hsf._is_valid_ashare_constituent_symbol("932001"))
        # Reject Shanghai market (f13=1) 000xxx indices
        self.assertFalse(hsf._is_valid_ashare_constituent_symbol("000001", market=1))
        self.assertFalse(hsf._is_valid_ashare_constituent_symbol("000300", market="1"))
        # Allow real A-share stocks including SZ 000xxx and ChiNext 302xxx / STAR 688xxx
        self.assertTrue(hsf._is_valid_ashare_constituent_symbol("000001", market=0))
        self.assertTrue(hsf._is_valid_ashare_constituent_symbol("000016", market=0))
        self.assertTrue(hsf._is_valid_ashare_constituent_symbol("000905", market=0))
        self.assertTrue(hsf._is_valid_ashare_constituent_symbol("302132"))
        self.assertTrue(hsf._is_valid_ashare_constituent_symbol("688981"))
        self.assertTrue(hsf._is_valid_ashare_constituent_symbol("600519", market=1))

    def test_board_label_supports_302_chinext(self) -> None:
        self.assertEqual(hsm.board_label("sz302132"), "创业板")
        self.assertEqual(hsm.board_label("300750"), "创业板")
        self.assertEqual(hsm.board_label("sh688981"), "科创板")
        self.assertEqual(hsm.board_label("sh600519"), "主板")


class TestCircuitBreakerCooldown(unittest.TestCase):
    def setUp(self) -> None:
        hsf.reset_hs300_circuit_breakers()
        ahf.reset_circuit_breakers()

    def tearDown(self) -> None:
        hsf.reset_hs300_circuit_breakers()
        ahf.reset_circuit_breakers()

    def test_hs300_non_kline_and_kline_half_open_recovery(self) -> None:
        fake_now = [1000.0]
        with mock.patch("etf_quant.hs300_div_fetcher.time.time", side_effect=lambda: fake_now[0]):
            # Non-kline threshold = 3, cooldown = 60s
            hsf._cb_fail("em_datacenter", is_kline=False)
            hsf._cb_fail("em_datacenter", is_kline=False)
            self.assertFalse(hsf._cb_open("em_datacenter"))
            hsf._cb_fail("em_datacenter", is_kline=False)
            self.assertTrue(hsf._cb_open("em_datacenter"))
            fake_now[0] += 59.0
            self.assertTrue(hsf._cb_open("em_datacenter"))
            fake_now[0] += 2.0
            self.assertFalse(hsf._cb_open("em_datacenter"))  # half-open recovered

            # Kline threshold = 4, cooldown = 45s
            for _ in range(4):
                hsf._cb_fail("tx_kline", is_kline=True)
            self.assertTrue(hsf._kline_cb_open("tx_kline"))
            fake_now[0] += 46.0
            self.assertFalse(hsf._kline_cb_open("tx_kline"))

    def test_ah_kline_and_fund_half_open_recovery(self) -> None:
        fake_now = [2000.0]
        with mock.patch("etf_quant.ah_data_fetcher.time.time", side_effect=lambda: fake_now[0]):
            for _ in range(3):
                ahf._record_host_fail("em_datacenter", is_kline=False)
            self.assertTrue(ahf._circuit_open("em_datacenter"))
            fake_now[0] += 61.0
            self.assertFalse(ahf._circuit_open("em_datacenter"))

            for _ in range(4):
                ahf._record_host_fail("em_kline", is_kline=True)
            self.assertTrue(ahf._kline_cb_open("em_kline"))
            fake_now[0] += 46.0
            self.assertFalse(ahf._kline_cb_open("em_kline"))


class TestHoldingsFirstPriority(unittest.TestCase):
    def test_stable_stagger_bucket_independent_of_order(self) -> None:
        b1 = hsf._stable_stagger_bucket("600519")
        b2 = hsf._stable_stagger_bucket("600519")
        self.assertEqual(b1, b2)
        self.assertEqual(b1, 600519 % 5)

    def test_etf_load_market_panel_priority_keeps_column_order(self) -> None:
        calls: list[str] = []
        dates = pd.date_range("2026-12-01", periods=5, freq="B").strftime("%Y-%m-%d").tolist()

        def fake_fetch(code: str, use_cache: bool = True, refresh_tail: bool = False, is_held: bool = False) -> pd.DataFrame:
            calls.append(code)
            return pd.DataFrame({
                "date": dates,
                "open": [1.0] * 5,
                "close": [1.0] * 5,
                "high": [1.0] * 5,
                "low": [1.0] * 5,
                "raw_close": [1.0] * 5,
                "turnover": [1e8] * 5,
            })

        with mock.patch("etf_quant.data_fetcher.fetch_etf_history", side_effect=fake_fetch), \
             mock.patch("etf_quant.data_fetcher.fetch_fund_nav_history", side_effect=RuntimeError("skip")):
            panel = dfet.load_market_panel(use_cache=True, priority_codes=["sh513500", "sh510880"])

        self.assertEqual(calls[0], "sh510300")
        self.assertEqual(set(calls[1:3]), {"sh513500", "sh510880"})
        # Final panel column order remains ETF_UNIVERSE order
        self.assertEqual(list(panel["close"].columns), [e.code for e in cfg.ETF_UNIVERSE])

    def test_ah_load_all_datasets_priority_order(self) -> None:
        calls: list[str] = []
        dummy_df = pd.DataFrame({"date": ["2026-12-24"]})
        with mock.patch("etf_quant.ah_data_fetcher.fetch_bond_yields", return_value=dummy_df), \
             mock.patch("etf_quant.ah_data_fetcher.fetch_stock_kline", side_effect=lambda c, **kw: calls.append(c) or dummy_df), \
             mock.patch("etf_quant.ah_data_fetcher.fetch_a_dividends", return_value=dummy_df), \
             mock.patch("etf_quant.ah_data_fetcher.fetch_a_financials", return_value=dummy_df):
            ahf.load_all_ah_datasets(use_cache=True, priority_codes=["sh600887", "sz000333"])
        self.assertEqual(set(calls[:2]), {"sh600887", "sz000333"})

    def test_hs300_active_dataset_priority_order(self) -> None:
        specs = [
            ahf.AssetSpec("sh600001", "600001", "A", "HS300_DIV", "银行", is_bank=True),
            ahf.AssetSpec("sh600002", "600002", "B", "HS300_DIV", "银行", is_bank=True),
            ahf.AssetSpec("sz000651", "000651", "格力", "HS300_DIV", "家电"),
            ahf.AssetSpec("sh601838", "601838", "成都银行", "HS300_DIV", "银行", is_bank=True),
        ]
        calls: list[str] = []
        buckets: dict[str, int] = {}
        dummy_df = pd.DataFrame({"date": ["2026-12-24"]})
        def fake_div(s: str, **kw):
            buckets[s] = kw["stagger_bucket"]
            return dummy_df

        with mock.patch("etf_quant.hs300_div_fetcher.fetch_bond_yields", return_value=dummy_df), \
             mock.patch("etf_quant.hs300_div_fetcher.fetch_hs300_kline", side_effect=lambda c, **kw: calls.append(c) or dummy_df), \
             mock.patch("etf_quant.hs300_div_fetcher.fetch_hs300_dividends", side_effect=fake_div), \
             mock.patch("etf_quant.hs300_div_fetcher.fetch_hs300_financials", return_value=dummy_df):
            hsf.load_hs300_active_dataset(specs, refresh_quotes=False, priority_codes=["sh601838", "sz000651"])
        self.assertEqual(calls[:2], ["sz000651", "sh601838"])
        self.assertEqual(buckets["000651"], 651 % 5)
        self.assertEqual(buckets["601838"], 601838 % 5)

    def test_hs300_reset_candidates_four_tier_order(self) -> None:
        tmp = Path(tempfile.mkdtemp(prefix="hs300_prio_"))
        try:
            hs_dir = tmp / "hs300_div"
            ah_dir = tmp / "ah"
            hs_dir.mkdir(parents=True)
            ah_dir.mkdir(parents=True)
            # Local cached candidate: sh600003
            (hs_dir / "kline_sh600003.csv").write_text("date,close\n2026-12-24,10\n", encoding="utf-8")

            cons = [
                {"symbol": "600004", "code": "sh600004", "name": "Cold", "sector_raw": "其他"},
                {"symbol": "600003", "code": "sh600003", "name": "Cached", "sector_raw": "其他"},
                {"symbol": "600002", "code": "sh600002", "name": "Prev", "sector_raw": "其他"},
                {"symbol": "600001", "code": "sh600001", "name": "Held", "sector_raw": "其他"},
                {"symbol": "000300", "code": "sz000300", "name": "BadIdx", "sector_raw": "其他"},
            ]
            prev_pool = [
                ahf.AssetSpec("sh600001", "600001", "Held", "HS300_DIV", "其他"),
                ahf.AssetSpec("sh600002", "600002", "Prev", "HS300_DIV", "其他"),
            ]
            quotes = {
                c["code"]: {"price": 10.0, "dy_pct": 4.0, "pe_ttm": 8.0}
                for c in cons
                if c["symbol"] != "000300"
            }
            order_seen: list[str] = []
            dummy_kl = pd.DataFrame({"date": [f"2026-01-{i:02d}" for i in range(1, 130)] if False else pd.date_range("2025-01-01", periods=150, freq="B").strftime("%Y-%m-%d")})

            with mock.patch.object(hsf, "HS300_DIV_CACHE_DIR", hs_dir), \
                 mock.patch.object(hsf, "AH_CACHE_DIR", ah_dir), \
                 mock.patch.object(hsf, "HS300_STOCK_META_PATH", hs_dir / "meta.json"), \
                 mock.patch("etf_quant.hs300_div_fetcher.fetch_bond_yields", return_value=pd.DataFrame()), \
                 mock.patch("etf_quant.hs300_div_fetcher.fetch_tencent_batch_quotes", return_value=quotes), \
                 mock.patch("etf_quant.hs300_div_fetcher.fetch_hs300_kline", side_effect=lambda c, **kw: order_seen.append(c) or dummy_kl), \
                 mock.patch("etf_quant.hs300_div_fetcher.fetch_hs300_dividends", return_value=pd.DataFrame()), \
                 mock.patch("etf_quant.hs300_div_fetcher.fetch_hs300_financials", return_value=pd.DataFrame()):
                ds, ok, _ = hsf.fetch_hs300_reset_candidates(
                    cons, prev_pool, max_workers=1, priority_codes=["sh600001"]
                )
            self.assertEqual(order_seen, ["sh600001", "sh600002", "sh600003", "sh600004"])
            self.assertNotIn("sz000300", order_seen)
            self.assertEqual(len(ok), 4)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


class TestEveningSelectiveBackfill(unittest.TestCase):
    def _seed_clean_env(self, root: Path, *, today_s: str, hist_s: str, health_ok: bool = True) -> dict:
        cache_dir = root / "cache"
        ah_dir = cache_dir / "ah"
        hs_dir = cache_dir / "hs300_div"
        ah_dir.mkdir(parents=True, exist_ok=True)
        hs_dir.mkdir(parents=True, exist_ok=True)

        csv_txt = f"date,close\n{hist_s},1.0\n"
        for sp in cfg.ETF_UNIVERSE:
            (cache_dir / f"{sp.code}.csv").write_text(csv_txt, encoding="utf-8")
        (cache_dir / f"{cfg.GOV5Y_ETF_CODE}.csv").write_text(csv_txt, encoding="utf-8")
        (cache_dir / "us_IXIC.csv").write_text(csv_txt, encoding="utf-8")
        for csi_code in ("H00922", "000922", "H00300"):
            (cache_dir / f"csi_{csi_code}.csv").write_text(csv_txt, encoding="utf-8")
        (ah_dir / "bond_yields.csv").write_text(f"date,cn10y\n{hist_s},1.54\n", encoding="utf-8")
        for sp in ahf.A_DIV_UNIVERSE:
            (ah_dir / f"kline_{sp.code}.csv").write_text(csv_txt, encoding="utf-8")
        (hs_dir / "kline_sz000651.csv").write_text(csv_txt, encoding="utf-8")
        (hs_dir / "hs300_constituents.json").write_text(
            json.dumps({"updated_date": today_s, "constituents": []}), encoding="utf-8"
        )

        state = {
            "last_run_date": today_s,
            "accounts": {
                "m4_weekly": {"cash": 100.0, "positions": {"sh513500": {"shares": 100}}},
                "ah_div20": {"cash": 200.0, "positions": {"sh600036": {"shares": 100}}},
                "hs300_div20": {"cash": 300.0, "positions": {"sz000651": {"shares": 100}}},
            },
            "last_data_health": {
                "ok": health_ok,
                "urgent_send": not health_ok,
                "urgent_count": 0 if health_ok else 1,
                "warn_count": 0,
                "issues": [] if health_ok else [{"severity": "ERROR", "component": "hs300_kline", "title": "fail", "detail": "x"}],
                "summary_line": "全部数据源更新正常" if health_ok else "存在 1 项紧急异常",
            },
        }
        state_path = root / "multi_state.json"
        state_path.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
        hs_state_path = root / "hs300_div_state.json"
        hs_state_path.write_text(json.dumps({"reset_overdue": False}), encoding="utf-8")
        return {
            "cache_dir": cache_dir,
            "ah_dir": ah_dir,
            "hs_dir": hs_dir,
            "state_path": state_path,
            "hs_state_path": hs_state_path,
            "state": state,
        }

    def test_skip_non_trading_day_and_healthy_day(self) -> None:
        tmp = Path(tempfile.mkdtemp(prefix="ev_skip_"))
        try:
            env = self._seed_clean_env(tmp, today_s="2026-12-25", hist_s="2026-12-24", health_ok=True)
            fake_pool = [ahf.AssetSpec("sz000651", "000651", "格力", "HS300_DIV", "家电")]
            with mock.patch.object(eb, "MULTI_STATE_PATH", env["state_path"]), \
                 mock.patch.object(hsm, "HS300_STATE_PATH", env["hs_state_path"]), \
                 mock.patch.object(cfg, "DATA_CACHE_DIR", env["cache_dir"]), \
                 mock.patch.object(ahf, "AH_CACHE_DIR", env["ah_dir"]), \
                 mock.patch.object(hsf, "HS300_DIV_CACHE_DIR", env["hs_dir"]), \
                 mock.patch.object(hsf, "HS300_CONSTITUENTS_PATH", env["hs_dir"] / "hs300_constituents.json"), \
                 mock.patch.object(hsf, "load_active_pool_specs", return_value=(fake_pool, "2026-05", "2026-05-06")), \
                 mock.patch.object(eb, "send_smtp_email") as m_mail:
                # Non-trading day (today is 12-26 Sat, last_run_date is 12-25)
                r_ntd = eb.run_evening_backfill(now_bjt=datetime(2026, 12, 26, 20, 30, tzinfo=BJT))
                self.assertEqual(r_ntd["status"], "SKIP_NON_TRADING_DAY")
                m_mail.assert_not_called()

                # Healthy trading day (12-25 20:30, caches at 12-24 prev biz date -> ZERO false trigger!)
                r_ok = eb.run_evening_backfill(now_bjt=datetime(2026, 12, 25, 20, 30, tzinfo=BJT))
                self.assertEqual(r_ok["status"], "HEALTHY_SKIP")
                m_mail.assert_not_called()
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_backfill_repairs_stale_cache_without_touching_accounts(self) -> None:
        tmp = Path(tempfile.mkdtemp(prefix="ev_fix_"))
        try:
            env = self._seed_clean_env(tmp, today_s="2026-12-25", hist_s="2026-12-24", health_ok=False)
            # Make one HS300 stock stale
            (env["hs_dir"] / "kline_sz000651.csv").write_text("date,close\n2026-12-18,1.0\n", encoding="utf-8")
            orig_accounts_json = json.dumps(env["state"]["accounts"], sort_keys=True)
            fake_pool = [ahf.AssetSpec("sz000651", "000651", "格力", "HS300_DIV", "家电")]
            fixed_df = pd.DataFrame({"date": ["2026-12-24"], "close": [40.0]})

            with mock.patch.object(eb, "MULTI_STATE_PATH", env["state_path"]), \
                 mock.patch.object(hsm, "HS300_STATE_PATH", env["hs_state_path"]), \
                 mock.patch.object(cfg, "DATA_CACHE_DIR", env["cache_dir"]), \
                 mock.patch.object(ahf, "AH_CACHE_DIR", env["ah_dir"]), \
                 mock.patch.object(hsf, "HS300_DIV_CACHE_DIR", env["hs_dir"]), \
                 mock.patch.object(hsf, "HS300_CONSTITUENTS_PATH", env["hs_dir"] / "hs300_constituents.json"), \
                 mock.patch.object(hsf, "load_active_pool_specs", return_value=(fake_pool, "2026-05", "2026-05-06")), \
                 mock.patch.object(hsf, "fetch_hs300_kline", return_value=fixed_df) as m_kl, \
                 mock.patch.object(eb, "send_smtp_email", return_value=True) as m_mail:
                res = eb.run_evening_backfill(now_bjt=datetime(2026, 12, 25, 20, 30, tzinfo=BJT))

            self.assertEqual(res["status"], "BACKFILLED")
            self.assertTrue(res["health"]["ok"])
            self.assertTrue(res["health"]["evening_healed"])
            m_kl.assert_called_once_with("sz000651", use_cache=True, is_held=True)
            m_mail.assert_called_once()
            self.assertIn("夜间数据自愈完成", m_mail.call_args.args[0])

            after_state = json.loads(env["state_path"].read_text(encoding="utf-8"))
            self.assertEqual(json.dumps(after_state["accounts"], sort_keys=True), orig_accounts_json)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_evening_backfill_detects_csi_and_refuses_false_green_on_warn(self) -> None:
        tmp = Path(tempfile.mkdtemp(prefix="ev_csi_"))
        try:
            env = self._seed_clean_env(tmp, today_s="2026-12-25", hist_s="2026-12-24", health_ok=True)
            (env["cache_dir"] / "csi_H00922.csv").write_text("date,close\n2026-12-18,1.0\n", encoding="utf-8")
            fake_pool = [ahf.AssetSpec("sz000651", "000651", "格力", "HS300_DIV", "家电")]
            with mock.patch.object(eb, "MULTI_STATE_PATH", env["state_path"]), \
                 mock.patch.object(hsm, "HS300_STATE_PATH", env["hs_state_path"]), \
                 mock.patch.object(cfg, "DATA_CACHE_DIR", env["cache_dir"]), \
                 mock.patch.object(ahf, "AH_CACHE_DIR", env["ah_dir"]), \
                 mock.patch.object(hsf, "HS300_DIV_CACHE_DIR", env["hs_dir"]), \
                 mock.patch.object(hsf, "HS300_CONSTITUENTS_PATH", env["hs_dir"] / "hs300_constituents.json"), \
                 mock.patch.object(hsf, "load_active_pool_specs", return_value=(fake_pool, "2026-05", "2026-05-06")):
                plan = eb.inspect_evening_triggers(now_bjt=datetime(2026, 12, 25, 20, 30, tzinfo=BJT))
                self.assertEqual(plan["action"], "BACKFILL")
                self.assertEqual(plan["stale_csi_codes"], ["H00922"])

                with mock.patch("etf_quant.csi_dividend._fetch_csi_index", side_effect=RuntimeError("csi down")), \
                     mock.patch.object(eb, "send_smtp_email", return_value=True) as m_mail:
                    res = eb.run_evening_backfill(now_bjt=datetime(2026, 12, 25, 20, 30, tzinfo=BJT))
                self.assertFalse(res["health"]["evening_healed"])
                self.assertGreater(res["health"]["warn_count"], 0)
                m_mail.assert_called_once()
                self.assertIn("夜间补齐仍有残留", m_mail.call_args.args[0])
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


class TestGlobalAuditBugFixes(unittest.TestCase):
    def test_fund_meta_concurrent_writes_no_loss(self) -> None:
        from concurrent.futures import ThreadPoolExecutor

        tmp = Path(tempfile.mkdtemp(prefix="fm_lock_"))
        try:
            fm_path = tmp / "fund_meta.json"
            with mock.patch.object(hsf, "HS300_DIV_CACHE_DIR", tmp), \
                 mock.patch.object(hsf, "HS300_FUND_META_PATH", fm_path):
                def _write_one(i: int) -> None:
                    hsf._save_fund_meta(f"div_{i:06d}", "2026-12-25")

                with ThreadPoolExecutor(max_workers=4) as pool:
                    list(pool.map(_write_one, range(80)))

            saved = json.loads(fm_path.read_text(encoding="utf-8"))
            self.assertEqual(len(saved), 80)
            for i in range(80):
                self.assertEqual(saved[f"div_{i:06d}"], "2026-12-25")
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_credit_stock_dividends_ignores_nan(self) -> None:
        import math
        import etf_quant.paper_trader as pt

        tmp = Path(tempfile.mkdtemp(prefix="div_nan_"))
        try:
            div_csv = tmp / "div_600036.csv"
            div_csv.write_text(
                "report_date,notice_date,ex_date,dps_rmb\n"
                "2026-12-01,2026-12-01,2026-12-25,NaN\n"
                "2026-12-01,2026-12-01,2026-12-25,inf\n",
                encoding="utf-8",
            )
            acct = {
                "cash": 1000.0,
                "positions": {
                    "sh600036": {"code": "sh600036", "shares": 100, "avg_cost": 40.0, "lots": [{"buy_date": "2026-12-01", "shares": 100, "unpaid_dps": 0.0}]}
                },
                "credited_dividends": [],
            }
            with mock.patch.object(pt, "AH_CACHE_DIR", tmp), \
                 mock.patch.object(hsf, "HS300_DIV_CACHE_DIR", tmp / "missing"):
                notes = pt._credit_stock_dividends(acct, "2026-12-25", "2026-12-24")
            self.assertEqual(notes, [])
            self.assertTrue(math.isfinite(acct["cash"]))
            self.assertEqual(acct["cash"], 1000.0)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_stitch_chunks_guards_zero_close(self) -> None:
        c1 = pd.DataFrame({"date": ["2026-01-01", "2026-01-02"], "open": [10.0, 10.0], "close": [10.0, 10.0], "high": [10.0, 10.0], "low": [10.0, 10.0], "volume": [100.0, 100.0]})
        c2 = pd.DataFrame({"date": ["2026-01-02", "2026-01-03"], "open": [0.0, 11.0], "close": [0.0, 11.0], "high": [0.0, 11.0], "low": [0.0, 11.0], "volume": [100.0, 100.0]})
        out = dfet._stitch_chunks([c1, c2], adj="hfq")
        self.assertEqual(len(out), 3)
        self.assertEqual(float(out.iloc[-1]["close"]), 11.0)


class TestHeldStockVipResilience(unittest.TestCase):
    def setUp(self) -> None:
        import etf_quant.data_health as dh

        dh.reset_data_health()
        hsf.reset_hs300_circuit_breakers()
        ahf.reset_circuit_breakers()

    def tearDown(self) -> None:
        import etf_quant.data_health as dh

        dh.reset_data_health()
        hsf.reset_hs300_circuit_breakers()
        ahf.reset_circuit_breakers()

    def _make_kl(self, dates: list[str], close_val: float = 10.0) -> pd.DataFrame:
        return pd.DataFrame({
            "date": dates,
            "raw_open": [close_val] * len(dates),
            "raw_close": [close_val] * len(dates),
            "raw_high": [close_val] * len(dates),
            "raw_low": [close_val] * len(dates),
            "volume": [1000.0] * len(dates),
            "open": [close_val] * len(dates),
            "close": [close_val] * len(dates),
            "high": [close_val] * len(dates),
            "low": [close_val] * len(dates),
            "turnover": [close_val * 100000.0] * len(dates),
        })

    def test_held_stock_bypasses_open_circuit_breakers(self) -> None:
        tmp = Path(tempfile.mkdtemp(prefix="vip_cb_"))
        try:
            dates = pd.date_range("2025-01-01", periods=220, freq="B").strftime("%Y-%m-%d").tolist()
            old_kl = self._make_kl(dates[:-3], 10.0)
            new_kl = self._make_kl(dates[-5:], 11.0)
            (tmp / "kline_sz000651.csv").write_text(old_kl.to_csv(index=False), encoding="utf-8")

            # Force all 3 kline circuit breakers OPEN
            for h in ("tx_kline", "em_kline", "yf_kline"):
                for _ in range(4):
                    hsf._cb_fail(h, is_kline=True)
            self.assertTrue(hsf._kline_cb_open("tx_kline"))
            self.assertTrue(hsf._kline_cb_open("em_kline"))
            self.assertTrue(hsf._kline_cb_open("yf_kline"))

            with mock.patch.object(hsf, "HS300_DIV_CACHE_DIR", tmp), \
                 mock.patch.object(hsf, "AH_CACHE_DIR", tmp / "empty_ah"), \
                 mock.patch("etf_quant.hs300_div_fetcher.fetch_eastmoney_stock_kline", return_value=new_kl) as m_em, \
                 mock.patch("etf_quant.hs300_div_fetcher._fetch_tencent_kline_chunk", side_effect=RuntimeError("tx down")), \
                 mock.patch("etf_quant.hs300_div_fetcher.fetch_yahoo_stock_kline", side_effect=RuntimeError("yf down")):
                # Non-held skips open circuit breakers completely
                hsf.fetch_hs300_kline("sz000651", use_cache=True, is_held=False)
                self.assertEqual(m_em.call_count, 0)

                # Held VIP bypasses open circuit breakers and recovers via EM
                res = hsf.fetch_hs300_kline("sz000651", use_cache=True, is_held=True)
                self.assertEqual(m_em.call_count, 1)
                self.assertEqual(str(res["date"].iloc[-1])[:10], dates[-1])
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_held_stock_second_chance_recovery(self) -> None:
        import etf_quant.data_health as dh

        tmp = Path(tempfile.mkdtemp(prefix="vip_2nd_"))
        try:
            dates = pd.date_range("2025-01-01", periods=220, freq="B").strftime("%Y-%m-%d").tolist()
            old_kl = self._make_kl(dates[:-3], 10.0)
            new_kl = self._make_kl(dates[-5:], 12.0)
            (tmp / "kline_sz000651.csv").write_text(old_kl.to_csv(index=False), encoding="utf-8")

            yf_calls = [0]

            def _yf_flaky(*a, **kw):
                yf_calls[0] += 1
                if yf_calls[0] == 1:
                    raise RuntimeError("transient yf fail")
                return new_kl

            with mock.patch.object(hsf, "HS300_DIV_CACHE_DIR", tmp), \
                 mock.patch.object(hsf, "AH_CACHE_DIR", tmp / "empty_ah"), \
                 mock.patch("etf_quant.hs300_div_fetcher.time.sleep"), \
                 mock.patch("etf_quant.hs300_div_fetcher._fetch_tencent_kline_chunk", side_effect=RuntimeError("tx down")), \
                 mock.patch("etf_quant.hs300_div_fetcher.fetch_eastmoney_stock_kline", side_effect=RuntimeError("em down")), \
                 mock.patch("etf_quant.hs300_div_fetcher.fetch_yahoo_stock_kline", side_effect=_yf_flaky):
                res = hsf.fetch_hs300_kline("sz000651", use_cache=True, is_held=True)

            self.assertEqual(yf_calls[0], 2)
            self.assertEqual(str(res["date"].iloc[-1])[:10], dates[-1])
            self.assertTrue(dh.summarize_data_health()["ok"])
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_single_held_stock_failure_escalates_to_urgent(self) -> None:
        import etf_quant.data_health as dh

        tmp = Path(tempfile.mkdtemp(prefix="vip_urg_"))
        try:
            dates = pd.date_range("2025-01-01", periods=220, freq="B").strftime("%Y-%m-%d").tolist()
            old_kl = self._make_kl(dates[:-3], 10.0)
            (tmp / "kline_sz000651.csv").write_text(old_kl.to_csv(index=False), encoding="utf-8")

            with mock.patch.object(hsf, "HS300_DIV_CACHE_DIR", tmp), \
                 mock.patch.object(hsf, "AH_CACHE_DIR", tmp / "empty_ah"), \
                 mock.patch("etf_quant.hs300_div_fetcher.time.sleep"), \
                 mock.patch("etf_quant.hs300_div_fetcher._fetch_tencent_kline_chunk", side_effect=RuntimeError("tx down")), \
                 mock.patch("etf_quant.hs300_div_fetcher.fetch_eastmoney_stock_kline", side_effect=RuntimeError("em down")), \
                 mock.patch("etf_quant.hs300_div_fetcher.fetch_yahoo_stock_kline", side_effect=RuntimeError("yf down")):
                # Non-held single failure stays WARN (below batch threshold of 3)
                dh.reset_data_health()
                hsf.fetch_hs300_kline("sz000651", use_cache=True, is_held=False)
                h_non = dh.summarize_data_health()
                self.assertFalse(h_non["urgent_send"])
                self.assertEqual(h_non["warn_count"], 1)

                # Held single failure escalates IMMEDIATELY to urgent ERROR
                dh.reset_data_health()
                hsf.fetch_hs300_kline("sz000651", use_cache=True, is_held=True)
                h_vip = dh.summarize_data_health()
                self.assertTrue(h_vip["urgent_send"])
                self.assertEqual(h_vip["urgent_count"], 1)
                self.assertIn("主力持仓", h_vip["issues"][0]["title"])
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_live_quote_third_source_eastmoney_fallback(self) -> None:
        import etf_quant.data_health as dh

        em_hit = {"sz000651": {"code": "sz000651", "price": 39.58, "quote_date": "2026-12-25", "source": "eastmoney"}}
        with mock.patch("etf_quant.hs300_div_fetcher.requests.get", side_effect=RuntimeError("tx+sina down")), \
             mock.patch("etf_quant.hs300_div_fetcher.fetch_eastmoney_realtime_quotes", return_value=em_hit) as m_em:
            q = hsf.fetch_tencent_batch_quotes(["sz000651"], priority_codes=["sz000651"])
            self.assertEqual(q["sz000651"]["source"], "eastmoney")
            self.assertEqual(q["sz000651"]["price"], 39.58)
            m_em.assert_called_once()
            self.assertTrue(dh.summarize_data_health()["ok"])

        # All 3 sources fail on a single held stock -> immediate urgent alert
        dh.reset_data_health()
        with mock.patch("etf_quant.hs300_div_fetcher.requests.get", side_effect=RuntimeError("all down")), \
             mock.patch("etf_quant.hs300_div_fetcher.fetch_eastmoney_realtime_quotes", return_value={}):
            hsf.fetch_tencent_batch_quotes(["sz000651"], priority_codes=["sz000651"])
        h = dh.summarize_data_health()
        self.assertTrue(h["urgent_send"])
        self.assertIn("主力持仓", h["issues"][0]["title"])

    def test_anti_garbage_kline_rejects_zero_or_nan(self) -> None:
        self.assertFalse(dfet._is_valid_kline_tail(None))
        self.assertFalse(dfet._is_valid_kline_tail(pd.DataFrame()))
        self.assertFalse(dfet._is_valid_kline_tail(pd.DataFrame({"close": [10.0, 0.0], "raw_close": [10.0, 10.0]})))
        self.assertFalse(dfet._is_valid_kline_tail(pd.DataFrame({"close": [10.0, 10.0], "raw_close": [10.0, float("nan")]})))
        self.assertTrue(dfet._is_valid_kline_tail(pd.DataFrame({"close": [10.0, 10.5], "raw_close": [10.0, 10.5]})))


if __name__ == "__main__":
    unittest.main()
