"""Unit tests for global data-resilience upgrades across all 7 strategies."""

from __future__ import annotations

import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

import etf_quant.ah_data_fetcher as ahf
import etf_quant.csi_dividend as csid
import etf_quant.data_fetcher as dfet
import etf_quant.data_health as dh
import etf_quant.hs300_div_fetcher as hsf


def _make_kline_df(dates: list[str], base: float = 10.0, *, include_raw: bool = True) -> pd.DataFrame:
    vals = [round(base + i * 0.01, 4) for i in range(len(dates))]
    data = {
        "date": dates,
        "open": vals,
        "close": vals,
        "high": [v * 1.01 for v in vals],
        "low": [v * 0.99 for v in vals],
        "volume": [10000.0] * len(dates),
    }
    if include_raw:
        data.update(
            {
                "raw_open": vals,
                "raw_close": vals,
                "raw_high": [v * 1.01 for v in vals],
                "raw_low": [v * 0.99 for v in vals],
                "turnover": [v * 10000.0 * 100.0 for v in vals],
            }
        )
    return pd.DataFrame(data)


class TestAtomicAndNavFailover(unittest.TestCase):
    def setUp(self) -> None:
        dh.reset_data_health()

    def test_atomic_to_csv_and_json_no_leftover_tmp(self) -> None:
        tmp = Path(tempfile.mkdtemp(prefix="atomic_test_"))
        try:
            csv_p = tmp / "sub" / "sample.csv"
            df = pd.DataFrame({"date": ["2026-12-24"], "close": [1.23]})
            dfet.atomic_to_csv(df, csv_p)
            self.assertTrue(csv_p.exists())
            self.assertEqual(len(list(csv_p.parent.glob("*.tmp"))), 0)
            self.assertEqual(float(pd.read_csv(csv_p)["close"].iloc[0]), 1.23)

            js_p = tmp / "sub" / "sample.json"
            hsf._atomic_write_json(js_p, {"b": 2, "a": 1}, sort_keys=True)
            self.assertTrue(js_p.exists())
            self.assertEqual(len(list(js_p.parent.glob("*.tmp"))), 0)
            self.assertEqual(json.loads(js_p.read_text(encoding="utf-8")), {"a": 1, "b": 2})
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_fund_nav_failover_to_lsjz_and_rejects_bad_tail(self) -> None:
        tmp = Path(tempfile.mkdtemp(prefix="nav_fb_"))
        try:
            seed = pd.DataFrame(
                {
                    "date": ["2026-12-20", "2026-12-21"],
                    "dwjz": [1.80, 1.81],
                    "eq_ret": [0.0, 0.0055],
                }
            )
            nav_path = tmp / "nav_513100.csv"
            seed.to_csv(nav_path, index=False)
            lsjz_tail = pd.DataFrame(
                {
                    "date": ["2026-12-21", "2026-12-24"],
                    "dwjz": [1.81, 1.869],
                    "eq_ret": [0.0055, 0.0043],
                }
            )
            with mock.patch.object(dfet, "DATA_CACHE_DIR", tmp), \
                 mock.patch.object(dfet, "_expected_latest_hist_date", return_value="2026-12-24"), \
                 mock.patch.object(dfet, "_request_with_retry", side_effect=RuntimeError("pingzhongdata down")), \
                 mock.patch.object(dfet, "_fetch_fund_nav_lsjz", return_value=lsjz_tail):
                res = dfet.fetch_fund_nav_history("513100", use_cache=True)
            self.assertEqual(str(res["date"].iloc[-1]), "2026-12-24")
            self.assertAlmostEqual(float(res["dwjz"].iloc[-1]), 1.869, places=4)
            self.assertEqual(dh.summarize_data_health()["urgent_count"], 0)

            # Corrupt tail (dwjz=0) must NOT overwrite existing valid cache
            bad_tail = pd.DataFrame({"date": ["2026-12-25"], "dwjz": [0.0], "eq_ret": [0.0]})
            with mock.patch.object(dfet, "DATA_CACHE_DIR", tmp), \
                 mock.patch.object(dfet, "_expected_latest_hist_date", return_value="2026-12-25"), \
                 mock.patch.object(dfet, "_request_with_retry", side_effect=RuntimeError("pingzhongdata down")), \
                 mock.patch.object(dfet, "_fetch_fund_nav_lsjz", return_value=bad_tail):
                res2 = dfet.fetch_fund_nav_history("513100", use_cache=True)
            self.assertEqual(str(res2["date"].iloc[-1]), "2026-12-24")
            self.assertAlmostEqual(float(res2["dwjz"].iloc[-1]), 1.869, places=4)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


class TestIncrementalEtfAndIxicAndCsi(unittest.TestCase):
    def setUp(self) -> None:
        dh.reset_data_health()
        dfet.reset_etf_circuit_breakers()

    def tearDown(self) -> None:
        dfet.reset_etf_circuit_breakers()

    def test_etf_incremental_uses_only_2_tx_calls_and_fails_over_to_yahoo(self) -> None:
        tmp = Path(tempfile.mkdtemp(prefix="etf_inc_"))
        try:
            dates = pd.date_range("2025-12-01", periods=250, freq="B").strftime("%Y-%m-%d").tolist()
            old_last = dates[-1]
            seed = _make_kline_df(dates, base=2.50, include_raw=True)
            seed.to_csv(tmp / "sh513500.csv", index=False)

            new_dates = pd.date_range(old_last, periods=3, freq="B").strftime("%Y-%m-%d").tolist()
            tail_raw = _make_kline_df(new_dates, base=float(seed["close"].iloc[-1]), include_raw=False)
            tx_calls: list[tuple[str, str]] = []

            def fake_tx(code: str, s_d: str, e_d: str, adj: str):
                tx_calls.append((code, adj))
                return tail_raw

            with mock.patch.object(dfet, "DATA_CACHE_DIR", tmp), \
                 mock.patch.object(dfet, "_expected_latest_hist_date", return_value=new_dates[-1]), \
                 mock.patch.object(dfet, "_fetch_tencent_kline_chunk", side_effect=fake_tx):
                out = dfet.fetch_etf_history("sh513500", use_cache=True)
            self.assertEqual(len(tx_calls), 2)
            self.assertEqual(str(out["date"].iloc[-1]), new_dates[-1])

            # Now simulate TX + Sina + EM dead -> Yahoo recovers
            new_dates2 = pd.date_range(new_dates[-1], periods=2, freq="B").strftime("%Y-%m-%d").tolist()
            yf_tail = _make_kline_df(new_dates2, base=float(out["close"].iloc[-1]), include_raw=True)
            with mock.patch.object(dfet, "DATA_CACHE_DIR", tmp), \
                 mock.patch.object(dfet, "_expected_latest_hist_date", return_value=new_dates2[-1]), \
                 mock.patch.object(dfet, "_fetch_tencent_kline_chunk", side_effect=RuntimeError("TX down")), \
                 mock.patch.object(dfet, "_fetch_sina_plus_eastmoney_history", side_effect=RuntimeError("Sina down")), \
                 mock.patch.object(dfet, "fetch_eastmoney_stock_kline", side_effect=RuntimeError("EM down")), \
                 mock.patch.object(dfet, "fetch_yahoo_stock_kline", return_value=yf_tail):
                out2 = dfet.fetch_etf_history("sh513500", use_cache=True)
            self.assertEqual(str(out2["date"].iloc[-1]), new_dates2[-1])
            self.assertEqual(dh.summarize_data_health()["urgent_count"], 0)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_merge_zero_overlap_rejected_and_keep_old_on_overlap(self) -> None:
        d_old = ["2026-12-22", "2026-12-23", "2026-12-24"]
        df_old = _make_kline_df(d_old, base=100.0, include_raw=True)
        # Simulate Yahoo sh511880 returning only 1 non-overlapping row (unaligned raw price)
        df_no_ov = _make_kline_df(["2026-12-25"], base=101.09, include_raw=True)
        with self.assertRaises(ValueError):
            dfet.merge_kline_with_hfq_seam(df_old, df_no_ov, require_overlap=True)

        # With overlap, existing historical close must be preserved (keep_old_on_overlap=True)
        df_ov = _make_kline_df(["2026-12-24", "2026-12-25"], base=999.0, include_raw=True)
        merged = dfet.merge_kline_with_hfq_seam(df_old, df_ov, require_overlap=True)
        row_24 = merged[merged["date"] == "2026-12-24"].iloc[0]
        self.assertAlmostEqual(float(row_24["close"]), float(df_old["close"].iloc[-1]), places=4)
        self.assertEqual(str(merged["date"].iloc[-1]), "2026-12-25")

    def test_etf_prefers_sina_over_yahoo_and_skips_zero_overlap_yahoo(self) -> None:
        tmp = Path(tempfile.mkdtemp(prefix="etf_ord_"))
        try:
            dates = pd.date_range("2025-12-01", periods=250, freq="B").strftime("%Y-%m-%d").tolist()
            seed = _make_kline_df(dates, base=100.0, include_raw=True)
            seed.to_csv(tmp / "sh511880.csv", index=False)
            next_dt = (pd.Timestamp(dates[-1]) + pd.offsets.BDay(1)).strftime("%Y-%m-%d")

            # Case 1: TX down -> Sina+NAV wins before Yahoo is even called
            sina_full = _make_kline_df(dates + [next_dt], base=100.0, include_raw=True)
            with mock.patch.object(dfet, "DATA_CACHE_DIR", tmp), \
                 mock.patch.object(dfet, "_expected_latest_hist_date", return_value=next_dt), \
                 mock.patch.object(dfet, "_fetch_tencent_kline_chunk", side_effect=RuntimeError("TX down")), \
                 mock.patch.object(dfet, "_fetch_sina_plus_eastmoney_history", return_value=sina_full), \
                 mock.patch.object(dfet, "fetch_yahoo_stock_kline", side_effect=AssertionError("Yahoo should not be called when Sina succeeds")):
                res = dfet.fetch_etf_history("sh511880", use_cache=True)
            self.assertEqual(str(res["date"].iloc[-1]), next_dt)

            # Case 2: TX + Sina down, Yahoo returns 1-row zero-overlap -> skipped cleanly, EM recovers
            next_dt2 = (pd.Timestamp(next_dt) + pd.offsets.BDay(1)).strftime("%Y-%m-%d")
            yf_1row = _make_kline_df([next_dt2], base=101.09, include_raw=True)
            em_ov = _make_kline_df([next_dt, next_dt2], base=float(res["close"].iloc[-1]), include_raw=True)
            with mock.patch.object(dfet, "DATA_CACHE_DIR", tmp), \
                 mock.patch.object(dfet, "_expected_latest_hist_date", return_value=next_dt2), \
                 mock.patch.object(dfet, "_fetch_tencent_kline_chunk", side_effect=RuntimeError("TX down")), \
                 mock.patch.object(dfet, "_fetch_sina_plus_eastmoney_history", side_effect=RuntimeError("Sina down")), \
                 mock.patch.object(dfet, "fetch_yahoo_stock_kline", return_value=yf_1row), \
                 mock.patch.object(dfet, "fetch_eastmoney_stock_kline", return_value=em_ov):
                res2 = dfet.fetch_etf_history("sh511880", use_cache=True)
            self.assertEqual(str(res2["date"].iloc[-1]), next_dt2)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_paper_trader_ixic_single_call_use_cache_false(self) -> None:
        import etf_quant.paper_trader as pt

        dummy = pd.DataFrame({"date": ["2026-12-24"], "close": [25187.15]})
        with mock.patch.object(pt, "fetch_nasdaq_index_history", return_value=dummy) as m_ix:
            val = pt._fetch_latest_ixic_close()
        m_ix.assert_called_once_with(start_date="2024-01-01", use_cache=False)
        self.assertAlmostEqual(val, 25187.15, places=2)

    def test_etf_held_vip_second_chance_and_rejects_zero_tail(self) -> None:
        tmp = Path(tempfile.mkdtemp(prefix="etf_vip_"))
        try:
            dates = pd.date_range("2025-12-01", periods=250, freq="B").strftime("%Y-%m-%d").tolist()
            seed = _make_kline_df(dates, base=3.40, include_raw=True)
            seed.to_csv(tmp / "sh510880.csv", index=False)
            next_dt = (pd.Timestamp(dates[-1]) + pd.offsets.BDay(1)).strftime("%Y-%m-%d")
            good_yf = _make_kline_df([dates[-1], next_dt], base=float(seed["close"].iloc[-1]), include_raw=True)
            bad_yf = good_yf.copy()
            bad_yf.loc[bad_yf.index[-1], "close"] = 0.0
            yf_calls = [0]

            def fake_yf(*args, **kwargs):
                yf_calls[0] += 1
                return bad_yf if yf_calls[0] == 1 else good_yf

            with mock.patch.object(dfet, "DATA_CACHE_DIR", tmp), \
                 mock.patch.object(dfet, "_expected_latest_hist_date", return_value=next_dt), \
                 mock.patch.object(dfet.time, "sleep"), \
                 mock.patch.object(dfet, "_fetch_tencent_kline_chunk", side_effect=RuntimeError("TX down")), \
                 mock.patch.object(dfet, "fetch_yahoo_stock_kline", side_effect=fake_yf), \
                 mock.patch.object(dfet, "fetch_eastmoney_stock_kline", side_effect=RuntimeError("EM down")), \
                 mock.patch.object(dfet, "_fetch_sina_plus_eastmoney_history", side_effect=RuntimeError("Sina down")):
                res = dfet.fetch_etf_history("sh510880", use_cache=True, is_held=True)
            self.assertEqual(yf_calls[0], 2)
            self.assertEqual(str(res["date"].iloc[-1]), next_dt)
            self.assertGreater(float(res["close"].iloc[-1]), 0.0)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_ixic_prefers_yahoo_over_em_when_tx_fails(self) -> None:
        tmp = Path(tempfile.mkdtemp(prefix="ixic_yf_"))
        try:
            dates = pd.date_range("2014-01-02", periods=220, freq="B").strftime("%Y-%m-%d").tolist()
            seed = _make_kline_df(dates, base=4100.0, include_raw=False)
            seed.to_csv(tmp / "us_IXIC.csv", index=False)
            next_dt = (pd.Timestamp(dates[-1]) + pd.offsets.BDay(1)).strftime("%Y-%m-%d")
            y_tail = _make_kline_df([dates[-1], next_dt], base=float(seed["close"].iloc[-1]), include_raw=False)
            order: list[str] = []

            def fake_tx(*a, **k):
                order.append("tx")
                raise RuntimeError("TX down")

            def fake_yf(*a, **k):
                order.append("yf")
                return y_tail

            def fake_em(*a, **k):
                order.append("em")
                raise RuntimeError("EM down")

            with mock.patch.object(dfet, "DATA_CACHE_DIR", tmp), \
                 mock.patch.object(dfet, "_expected_latest_hist_date", return_value=next_dt), \
                 mock.patch.object(dfet, "_fetch_tencent_kline_chunk", side_effect=fake_tx), \
                 mock.patch.object(dfet, "_fetch_yahoo_ixic_tail", side_effect=fake_yf), \
                 mock.patch.object(dfet, "_fetch_eastmoney_kline_raw", side_effect=fake_em):
                out = dfet.fetch_nasdaq_index_history(start_date="2014-01-01", use_cache=True)
            self.assertEqual(order, ["tx", "yf"])
            self.assertEqual(str(out["date"].iloc[-1]), next_dt)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_validate_live_quotes_20pct_etf_and_missing_alert(self) -> None:
        quotes = {
            "sh510300": {"price": 4.0, "prev_close": 3.9, "quote_date": "2026-12-25"},
            "sh513100": {"price": 2.1, "prev_close": 2.0, "quote_date": "2026-12-25"},
            "sz159915": {"price": 2.38, "prev_close": 2.0, "quote_date": "2026-12-25"},  # +19% legal ChiNext ETF
        }
        dfet.validate_live_quotes(quotes, required_codes=["sh510300", "sh513100", "sz159915"])
        # +19% on standard 10% ETF must fail
        bad_quotes = dict(quotes)
        bad_quotes["sh510300"] = {"price": 4.76, "prev_close": 4.0, "quote_date": "2026-12-25"}
        with self.assertRaises(ValueError):
            dfet.validate_live_quotes(bad_quotes, required_codes=["sh510300"])

        # Missing held ETF triggers immediate urgent alert
        dh.reset_data_health()
        with mock.patch.object(dfet, "_request_with_retry", side_effect=RuntimeError("TX down")), \
             mock.patch.object(dfet, "_fetch_realtime_quotes_sina", side_effect=RuntimeError("Sina down")), \
             mock.patch.object(dfet, "fetch_eastmoney_realtime_quotes", return_value={}):
            dfet.fetch_realtime_quotes(["sh513500"], priority_codes=["sh513500"])
        sum_h = dh.summarize_data_health()
        self.assertTrue(sum_h["urgent_send"])
        self.assertIn("主力持仓", sum_h["issues"][0]["title"])

    def test_csi_index_incremental_45d_and_bad_tail_guard(self) -> None:
        tmp = Path(tempfile.mkdtemp(prefix="csi_inc_"))
        try:
            dates = pd.date_range("2025-12-01", periods=250, freq="B").strftime("%Y-%m-%d").tolist()
            seed = pd.DataFrame(
                {
                    "date": dates,
                    "open": [5500.0] * 250,
                    "high": [5520.0] * 250,
                    "low": [5480.0] * 250,
                    "close": [5500.0] * 250,
                    "turnover": [400.0] * 250,
                    "pe": [9.0] * 250,
                }
            )
            seed.to_csv(tmp / "csi_H00922.csv", index=False)
            seen_urls: list[str] = []
            next_dt_s = (pd.Timestamp(dates[-1]) + pd.offsets.BDay(1)).strftime("%Y%m%d")
            next_dt = f"{next_dt_s[:4]}-{next_dt_s[4:6]}-{next_dt_s[6:8]}"

            class FakeResp:
                def raise_for_status(self) -> None:
                    pass

                def json(self) -> dict:
                    return {
                        "data": [
                            {"tradeDate": next_dt_s, "close": 5560.0, "open": 5510.0, "high": 5570.0, "low": 5500.0, "tradingValue": 420.0, "peg": 9.1}
                        ]
                    }

            def fake_get(url: str, **kwargs):
                seen_urls.append(url)
                return FakeResp()

            with mock.patch.object(csid, "DATA_CACHE_DIR", tmp), \
                 mock.patch.object(csid.requests, "get", side_effect=fake_get):
                out = csid._fetch_csi_index("H00922", use_cache=True)
            self.assertEqual(len(seen_urls), 1)
            self.assertNotIn("startDate=20130101", seen_urls[0])
            self.assertEqual(str(out["date"].iloc[-1]), next_dt)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


class TestAhAndHs300Resilience(unittest.TestCase):
    def setUp(self) -> None:
        dh.reset_data_health()
        hsf.reset_hs300_circuit_breakers()

    def tearDown(self) -> None:
        hsf.reset_hs300_circuit_breakers()

    def test_ah_held_stock_bypasses_open_em_cb_and_retries_twice(self) -> None:
        tmp = Path(tempfile.mkdtemp(prefix="ah_vip_"))
        try:
            # Force em_datacenter CB open
            for _ in range(3):
                ahf._record_host_fail("em_datacenter")
            self.assertTrue(ahf._circuit_open("em_datacenter"))

            calls = [0]

            def fake_pag(*args, **kwargs):
                calls[0] += 1
                self.assertTrue(kwargs.get("bypass_cb"))
                if calls[0] == 1:
                    raise RuntimeError("transient glitch")
                return [
                    {
                        "REPORT_DATE": "2025-12-31",
                        "PLAN_NOTICE_DATE": "2026-03-30",
                        "EX_DIVIDEND_DATE": "2026-06-15",
                        "PRETAX_BONUS_RMB": 20.0,
                    }
                ]

            with mock.patch.object(ahf, "AH_CACHE_DIR", tmp), \
                 mock.patch.object(ahf, "FUND_META_PATH", tmp / "fund_meta.json"), \
                 mock.patch.object(ahf.time, "sleep"), \
                 mock.patch.object(ahf, "_em_paginate", side_effect=fake_pag), \
                 mock.patch.object(ahf, "_fetch_a_dividends_sina", side_effect=RuntimeError("Sina down")), \
                 mock.patch.object(ahf, "_fetch_a_dividends_yahoo", side_effect=RuntimeError("Yahoo down")):
                out = ahf.fetch_a_dividends("600036", use_cache=False, is_held=True)
            self.assertEqual(calls[0], 2)
            self.assertEqual(len(out), 1)
            self.assertAlmostEqual(float(out["dps_rmb"].iloc[0]), 2.0, places=4)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_hs300_reset_clears_ah_cb_and_respects_record_health_false(self) -> None:
        tmp = Path(tempfile.mkdtemp(prefix="hs_cb_"))
        try:
            # Poison AH circuit breaker for sina & yahoo
            for _ in range(3):
                ahf._record_host_fail("sina")
                ahf._record_host_fail("yahoo")
            self.assertTrue(ahf._circuit_open("sina"))
            self.assertTrue(ahf._circuit_open("yahoo"))

            # Resetting HS300 CBs must also clear AH CBs
            hsf.reset_hs300_circuit_breakers()
            self.assertFalse(ahf._circuit_open("sina"))
            self.assertFalse(ahf._circuit_open("yahoo"))

            # record_health=False must suppress Pass-1 transient alerts
            with mock.patch.object(hsf, "HS300_DIV_CACHE_DIR", tmp), \
                 mock.patch.object(hsf, "AH_CACHE_DIR", tmp / "ah"), \
                 mock.patch.object(hsf, "HS300_FUND_META_PATH", tmp / "fund_meta.json"), \
                 mock.patch.object(hsf.requests, "get", side_effect=RuntimeError("EM down")), \
                 mock.patch.object(hsf, "_fetch_a_dividends_sina", side_effect=RuntimeError("Sina down")), \
                 mock.patch.object(hsf, "_fetch_a_dividends_yahoo", side_effect=RuntimeError("Yahoo down")):
                hsf.fetch_hs300_dividends("600036", use_cache=False, record_health=False)
            self.assertEqual(dh.summarize_data_health()["warn_count"], 0)
            self.assertEqual(dh.summarize_data_health()["urgent_count"], 0)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_hs300_constituents_sina_source3_and_batch_quote_min_missing(self) -> None:
        tmp = Path(tempfile.mkdtemp(prefix="hs_sina_"))
        try:
            fake_rows = [
                {"symbol": f"60{i:04d}", "code": f"sh60{i:04d}", "name": f"股{i}", "sector_raw": ""}
                for i in range(1, 301)
            ]
            with mock.patch.object(hsf, "HS300_DIV_CACHE_DIR", tmp), \
                 mock.patch.object(hsf, "HS300_CONSTITUENTS_PATH", tmp / "hs300_constituents.json"), \
                 mock.patch.object(hsf, "HS300_STOCK_META_PATH", tmp / "meta.json"), \
                 mock.patch.object(hsf.requests, "get", side_effect=RuntimeError("EM dead")), \
                 mock.patch.object(hsf, "_fetch_hs300_constituents_sina", return_value=fake_rows):
                cons = hsf.fetch_hs300_constituents(use_cache=False)
            self.assertEqual(len(cons), 300)
            saved = json.loads((tmp / "hs300_constituents.json").read_text(encoding="utf-8"))
            self.assertEqual(saved["source"], "sina_newest_comp")

            # min_missing_urgent=15 suppresses alert on 3 suspended non-held stocks
            dh.reset_data_health()
            with mock.patch.object(hsf.requests, "get", side_effect=RuntimeError("TX+Sina down")), \
                 mock.patch.object(hsf, "fetch_eastmoney_realtime_quotes", return_value={}), \
                 mock.patch.object(hsf.time, "sleep"):
                hsf.fetch_tencent_batch_quotes(
                    ["sh600001", "sh600002", "sh600003"],
                    priority_codes=["sh600999"],
                    min_missing_urgent=15,
                )
            self.assertFalse(dh.summarize_data_health()["urgent_send"])
            self.assertEqual(dh.summarize_data_health()["warn_count"], 0)

            # Still urgently alerts when a held stock is missing
            with mock.patch.object(hsf.requests, "get", side_effect=RuntimeError("TX+Sina down")), \
                 mock.patch.object(hsf, "fetch_eastmoney_realtime_quotes", return_value={}), \
                 mock.patch.object(hsf.time, "sleep"):
                hsf.fetch_tencent_batch_quotes(
                    ["sh600001", "sh600999"],
                    priority_codes=["sh600999"],
                    min_missing_urgent=15,
                )
            self.assertTrue(dh.summarize_data_health()["urgent_send"])
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_hs300_partial_sina_preserves_300_cache_and_backdates_bootstrap(self) -> None:
        tmp = Path(tempfile.mkdtemp(prefix="hs_sina_part_"))
        try:
            cons_path = tmp / "hs300_constituents.json"
            sina_290 = [
                {"symbol": f"60{i:04d}", "code": f"sh60{i:04d}", "name": f"股{i}", "sector_raw": ""}
                for i in range(1, 291)
            ]
            # Case 1: Empty cache bootstrap with 290-stock Sina -> writes backdated updated_date so EM retries next day
            dh.reset_data_health()
            with mock.patch.object(hsf, "HS300_DIV_CACHE_DIR", tmp), \
                 mock.patch.object(hsf, "HS300_CONSTITUENTS_PATH", cons_path), \
                 mock.patch.object(hsf, "HS300_STOCK_META_PATH", tmp / "meta.json"), \
                 mock.patch.object(hsf.requests, "get", side_effect=RuntimeError("EM dead")), \
                 mock.patch.object(hsf, "_fetch_hs300_constituents_sina", return_value=sina_290):
                got_boot = hsf.fetch_hs300_constituents(use_cache=False, max_age_days=30)
            self.assertEqual(len(got_boot), 290)
            saved_boot = json.loads(cons_path.read_text(encoding="utf-8"))
            age_days = (hsf.datetime.now(hsf.BJT).date() - hsf.datetime.strptime(saved_boot["updated_date"], "%Y-%m-%d").date()).days
            self.assertGreaterEqual(age_days, 29)

            # Case 2: Existing complete 300-stock cache -> MUST NOT be overwritten by partial 290-stock Sina
            full_300 = [
                {"symbol": f"60{i:04d}", "code": f"sh60{i:04d}", "name": f"股{i}", "sector_raw": "银行"}
                for i in range(1, 301)
            ]
            cons_path.write_text(
                json.dumps({"updated_date": "2026-11-20", "source": "em_bk0500", "count": 300, "constituents": full_300}),
                encoding="utf-8",
            )
            dh.reset_data_health()
            with mock.patch.object(hsf, "HS300_DIV_CACHE_DIR", tmp), \
                 mock.patch.object(hsf, "HS300_CONSTITUENTS_PATH", cons_path), \
                 mock.patch.object(hsf, "HS300_STOCK_META_PATH", tmp / "meta.json"), \
                 mock.patch.object(hsf.requests, "get", side_effect=RuntimeError("EM dead")), \
                 mock.patch.object(hsf, "_fetch_hs300_constituents_sina", return_value=sina_290):
                got_keep = hsf.fetch_hs300_constituents(use_cache=False, max_age_days=30)
            self.assertEqual(len(got_keep), 300)
            saved_keep = json.loads(cons_path.read_text(encoding="utf-8"))
            self.assertEqual(saved_keep["count"], 300)
            self.assertEqual(saved_keep["source"], "em_bk0500")
            h = dh.summarize_data_health()
            self.assertFalse(h["urgent_send"])
            self.assertEqual(h["warn_count"], 1)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_round2_sweep_recovers_and_clears_alerts_and_respects_budget(self) -> None:
        # 1. Direct data_health helpers
        dh.reset_data_health()
        dh.record_data_issue("WARN", "etf_kline", "fail A", "d", item_key="sh510880")
        dh.record_data_issue("WARN", "etf_kline", "fail B", "d", item_key="sh512880")
        self.assertEqual(dh.list_failed_item_keys("etf_kline"), ["sh510880", "sh512880"])
        self.assertTrue(dh.clear_data_issue("etf_kline", "sh510880"))
        self.assertEqual(dh.list_failed_item_keys("etf_kline"), ["sh512880"])
        self.assertFalse(dh.clear_data_issue("etf_kline", "missing"))

        dates = pd.date_range("2025-12-01", periods=5, freq="B").strftime("%Y-%m-%d").tolist()
        good_df = _make_kline_df(dates, base=3.0, include_raw=True)

        # 2. ETF load_market_panel: healthy day = 0 round-2 calls; 1 transient fail = recovered & alert cleared
        dh.reset_data_health()
        seen_etf: dict[str, int] = {}

        def fake_etf(code: str, **kw):
            n = seen_etf.get(code, 0) + 1
            seen_etf[code] = n
            if code == "sh512880" and n == 1:
                dh.record_data_issue("WARN", "etf_kline", "fail", "transient", item_key=code)
                return good_df
            if code == "sh512880" and n == 2:
                dh.clear_data_issue("etf_kline", code)
            return good_df

        with mock.patch.object(dfet, "fetch_etf_history", side_effect=fake_etf), \
             mock.patch.object(dfet, "fetch_fund_nav_history", side_effect=RuntimeError("skip")), \
             mock.patch.object(dfet.time, "sleep"):
            dfet.load_market_panel(use_cache=True, priority_codes=["sh513500"], sweep_budget_sec=45.0)
        self.assertEqual(seen_etf["sh512880"], 2)
        self.assertEqual(seen_etf["sh513500"], 1)  # healthy item NOT retried
        self.assertEqual(dh.summarize_data_health()["warn_count"], 0)

        # sweep_budget_sec=0.0 strictly skips round-2
        dh.reset_data_health()
        seen_etf.clear()
        with mock.patch.object(dfet, "fetch_etf_history", side_effect=fake_etf), \
             mock.patch.object(dfet, "fetch_fund_nav_history", side_effect=RuntimeError("skip")), \
             mock.patch.object(dfet.time, "sleep"):
            dfet.load_market_panel(use_cache=True, sweep_budget_sec=0.0)
        self.assertEqual(seen_etf["sh512880"], 1)
        self.assertEqual(dh.summarize_data_health()["warn_count"], 1)

        # 3. Strategy 4 load_all_ah_datasets round-2 sweep recovers & clears ah_kline alert
        dh.reset_data_health()
        seen_ah: dict[str, int] = {}

        def fake_ah_kl(code: str, **kw):
            n = seen_ah.get(code, 0) + 1
            seen_ah[code] = n
            if code == "sh600036" and n == 1:
                dh.record_data_issue("WARN", "ah_kline", "fail", "transient", item_key=code)
                return good_df
            if code == "sh600036" and n == 2:
                dh.clear_data_issue("ah_kline", code)
            return good_df

        with mock.patch.object(ahf, "fetch_bond_yields", return_value=pd.DataFrame()), \
             mock.patch.object(ahf, "fetch_stock_kline", side_effect=fake_ah_kl), \
             mock.patch.object(ahf, "fetch_a_dividends", return_value=pd.DataFrame()), \
             mock.patch.object(ahf, "fetch_a_financials", return_value=pd.DataFrame()), \
             mock.patch.object(ahf.time, "sleep"):
            ahf.load_all_ah_datasets(use_cache=True, sweep_budget_sec=45.0)
        self.assertEqual(seen_ah["sh600036"], 2)
        self.assertEqual(dh.summarize_data_health()["warn_count"], 0)

        # 4. Strategy 6 load_hs300_active_dataset round-2 sweep recovers & clears hs300_kline alert
        dh.reset_data_health()
        seen_hs: dict[str, int] = {}
        specs = [
            ahf.AssetSpec("sz000651", "000651", "格力", "HS300_DIV", "家电"),
            ahf.AssetSpec("sh601838", "601838", "成都银行", "HS300_DIV", "银行", is_bank=True),
        ]

        def fake_hs_kl(code: str, **kw):
            n = seen_hs.get(code, 0) + 1
            seen_hs[code] = n
            if code == "sz000651" and n == 1:
                dh.record_data_issue("WARN", "hs300_kline", "fail", "transient", item_key=code)
                return good_df
            if code == "sz000651" and n == 2:
                dh.clear_data_issue("hs300_kline", code)
            return good_df

        with mock.patch.object(hsf, "fetch_bond_yields", return_value=pd.DataFrame()), \
             mock.patch.object(hsf, "fetch_hs300_kline", side_effect=fake_hs_kl), \
             mock.patch.object(hsf, "fetch_hs300_dividends", return_value=pd.DataFrame()), \
             mock.patch.object(hsf, "fetch_hs300_financials", return_value=pd.DataFrame()), \
             mock.patch.object(hsf.time, "sleep"):
            hsf.load_hs300_active_dataset(specs, refresh_quotes=False, sweep_budget_sec=45.0)
        self.assertEqual(seen_hs["sz000651"], 2)
        self.assertEqual(seen_hs["sh601838"], 1)
        self.assertEqual(dh.summarize_data_health()["warn_count"], 0)


if __name__ == "__main__":
    unittest.main()
