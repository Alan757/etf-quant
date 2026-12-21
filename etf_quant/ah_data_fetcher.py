"""Zero-dependency data fetcher & cache for A-share high-dividend stocks and H-share Big Three.

Data sources (pure requests + pandas, compatible with GitHub Actions ubuntu-latest):
  - Tencent fqkline / qt.gtimg.cn: daily OHLCV (hfq + raw) & live quotes for A-share and HK stocks
  - China Securities Index (csindex.com.cn): CSI Dividend Total Return (H00922) & HS300 (H00300)
  - Eastmoney datacenter-web:
      * RPTA_WEB_TREASURYYIELD: daily China 10Y & US 10Y treasury yields
      * RPT_MUTUAL_DEAL_HISTORY (MUTUAL_TYPE=006): daily Southbound HK Connect total net inflow
      * RPT_MUTUAL_HOLD_DET: recent stock-level Southbound holding ratios (00700 / 09988 / 03690)
      * RPT_SHAREBONUS_DET: A-share historical cash dividend payouts
      * RPT_F10_FINANCE_MAINFINADATA: A-share quarterly financials (ROE, cashflow, profit YoY)
      * RPT_HKF10_FN_MAININDICATOR: HK quarterly financials (EPS_TTM, BPS, ROE, dividend rate)
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests

from etf_quant.config import DATA_CACHE_DIR, ensure_dirs
from etf_quant.data_fetcher import _fetch_tencent_kline_chunk, _stitch_chunks

BJT = timezone(timedelta(hours=8))
AH_CACHE_DIR = DATA_CACHE_DIR / "ah"
FUND_META_PATH = AH_CACHE_DIR / "fund_meta.json"

AH_CHUNK_RANGES: list[tuple[str, str]] = [
    ("2017-01-01", "2018-12-31"),
    ("2018-12-01", "2020-12-31"),
    ("2020-12-01", "2022-12-31"),
    ("2022-12-01", "2024-12-31"),
    ("2024-12-01", "2027-12-31"),
]

EM_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
    ),
    "Referer": "https://data.eastmoney.com/",
}

TX_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
    ),
    "Referer": "https://gu.qq.com/",
}


@dataclass(frozen=True)
class AssetSpec:
    code: str           # e.g. 'sh600900', 'hk00700', 'csi_H00922'
    symbol: str         # e.g. '600900', '00700', 'H00922'
    name: str
    pool: str           # 'A_DIV' or 'HK_BIG3'
    sector: str         # e.g. '水电', '煤炭', '银行', '互联网'
    is_index: bool = False
    is_bank: bool = False


A_DIV_UNIVERSE: list[AssetSpec] = [
    # 1. 电力公用 (Utilities / Hydro)
    AssetSpec("sh600900", "600900", "长江电力", "A_DIV", "电力公用"),
    AssetSpec("sh600886", "600886", "国投电力", "A_DIV", "电力公用"),
    # 2. 银行 (Banks: State + Joint-Stock + Top City)
    AssetSpec("sh601398", "601398", "工商银行", "A_DIV", "银行", is_bank=True),
    AssetSpec("sh601288", "601288", "农业银行", "A_DIV", "银行", is_bank=True),
    AssetSpec("sh600036", "600036", "招商银行", "A_DIV", "银行", is_bank=True),
    AssetSpec("sh601166", "601166", "兴业银行", "A_DIV", "银行", is_bank=True),
    AssetSpec("sh600919", "600919", "江苏银行", "A_DIV", "银行", is_bank=True),
    # 3. 煤炭能源 (Coal)
    AssetSpec("sh601088", "601088", "中国神华", "A_DIV", "煤炭能源"),
    AssetSpec("sh601225", "601225", "陕西煤业", "A_DIV", "煤炭能源"),
    # 4. 油气能源 (Oil & Gas)
    AssetSpec("sh600938", "600938", "中国海油", "A_DIV", "油气能源"),
    AssetSpec("sh601857", "601857", "中国石油", "A_DIV", "油气能源"),
    AssetSpec("sh600028", "600028", "中国石化", "A_DIV", "油气能源"),
    # 5. 通信运营 (Telecom)
    AssetSpec("sh600941", "600941", "中国移动", "A_DIV", "通信运营"),
    AssetSpec("sh601728", "601728", "中国电信", "A_DIV", "通信运营"),
    # 6. 交运收租 (Highways & Heavy Rail)
    AssetSpec("sh600377", "600377", "宁沪高速", "A_DIV", "交运收租"),
    AssetSpec("sh601006", "601006", "大秦铁路", "A_DIV", "交运收租"),
    AssetSpec("sz001965", "001965", "招商公路", "A_DIV", "交运收租"),
    # 7. 消费家电现金牛 (Cash-Cow Consumer & Appliances)
    AssetSpec("sz000333", "000333", "美的集团", "A_DIV", "消费家电"),
    AssetSpec("sz000651", "000651", "格力电器", "A_DIV", "消费家电"),
    AssetSpec("sh600887", "600887", "伊利股份", "A_DIV", "消费家电"),
]

HK_BIG3_UNIVERSE: list[AssetSpec] = []
ALL_AH_ASSETS: list[AssetSpec] = A_DIV_UNIVERSE
ASSET_MAP: dict[str, AssetSpec] = {a.code: a for a in ALL_AH_ASSETS}


def ensure_ah_dirs() -> None:
    ensure_dirs()
    AH_CACHE_DIR.mkdir(parents=True, exist_ok=True)


def _load_fund_meta() -> dict[str, str]:
    if not FUND_META_PATH.exists():
        return {}
    try:
        data = json.loads(FUND_META_PATH.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _save_fund_meta(key: str, date_str: str | None = None) -> None:
    ensure_ah_dirs()
    meta = _load_fund_meta()
    meta[key] = date_str or datetime.now(BJT).strftime("%Y-%m-%d")
    FUND_META_PATH.write_text(json.dumps(meta, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")


def _is_fund_cache_fresh(key: str, max_age_days: int = 7) -> bool:
    """Date-metadata freshness check immune to git checkout resetting file mtime in CI."""
    meta = _load_fund_meta()
    last_s = str(meta.get(key, ""))[:10]
    if len(last_s) != 10:
        return False
    try:
        last_dt = datetime.strptime(last_s, "%Y-%m-%d").date()
    except ValueError:
        return False
    today_dt = datetime.now(BJT).date()
    return (today_dt - last_dt).days < max_age_days


def _expected_prev_biz_date(now_dt: datetime | None = None) -> str:
    d = (now_dt or datetime.now(BJT)).date() - timedelta(days=1)
    while d.weekday() >= 5:
        d -= timedelta(days=1)
    return d.strftime("%Y-%m-%d")


def _em_get_json(url: str, timeout: int = 12, retries: int = 3) -> dict[str, Any]:
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            r = requests.get(url, headers=EM_HEADERS, timeout=timeout)
            r.raise_for_status()
            return r.json()
        except Exception as exc:
            last_err = exc
            if attempt < retries - 1:
                time.sleep(1.2 * (attempt + 1))
    raise RuntimeError(f"Eastmoney request failed: {url}") from last_err


def _em_paginate(
    report_name: str,
    columns: str,
    *,
    filter_expr: str = "",
    sort_col: str = "",
    sort_type: str = "-1",
    page_size: int = 500,
    max_pages: int = 15,
    stop_before_date: str = "",
    date_field: str = "",
) -> list[dict[str, Any]]:
    """Fetch paginated records from Eastmoney datacenter-web safely."""
    rows: list[dict[str, Any]] = []
    for page in range(1, max_pages + 1):
        params = [
            f"reportName={report_name}",
            f"columns={columns}",
            f"pageNumber={page}",
            f"pageSize={page_size}",
        ]
        if filter_expr:
            params.append(f"filter={filter_expr}")
        if sort_col:
            params.append(f"sortColumns={sort_col}")
            params.append(f"sortTypes={sort_type}")
        url = "https://datacenter-web.eastmoney.com/api/data/v1/get?" + "&".join(params)
        payload = _em_get_json(url)
        if not payload.get("success") or not payload.get("result"):
            break
        res = payload["result"]
        data = res.get("data") or []
        if not data:
            break
        rows.extend(data)
        if stop_before_date and date_field:
            oldest_in_page = str(data[-1].get(date_field) or "")[:10]
            if oldest_in_page and oldest_in_page < stop_before_date:
                break
        total_pages = int(res.get("pages") or 1)
        if page >= total_pages:
            break
        time.sleep(0.08)
    return rows


def fetch_bond_yields(use_cache: bool = True, start_date: str = "2015-01-01") -> pd.DataFrame:
    """Fetch daily China 10Y (cn10y) and US 10Y (us10y) treasury yields (%)."""
    ensure_ah_dirs()
    cache_path = AH_CACHE_DIR / "bond_yields.csv"
    expected_dt = _expected_prev_biz_date()
    cached_df: pd.DataFrame | None = None
    if cache_path.exists():
        tmp = pd.read_csv(cache_path)
        if not tmp.empty and "cn10y" in tmp.columns:
            cached_df = tmp
            if use_cache and str(cached_df["date"].iloc[-1])[:10] >= expected_dt:
                return cached_df[cached_df["date"] >= start_date].reset_index(drop=True)

    try:
        # Incremental refresh if cache exists, otherwise full fetch back to 2015-01-01
        stop_dt = str(cached_df["date"].iloc[-1])[:10] if cached_df is not None else start_date
        max_p = 2 if cached_df is not None else 12
        raw = _em_paginate(
            "RPTA_WEB_TREASURYYIELD",
            "SOLAR_DATE,EMM00166466,EMG00001310",
            sort_col="SOLAR_DATE",
            sort_type="-1",
            page_size=500,
            max_pages=max_p,
            stop_before_date=stop_dt,
            date_field="SOLAR_DATE",
        )
        parsed = []
        for item in raw:
            dt = str(item.get("SOLAR_DATE") or "")[:10]
            if not dt or dt < start_date:
                continue
            cn = item.get("EMM00166466")
            us = item.get("EMG00001310")
            parsed.append(
                {
                    "date": dt,
                    "cn10y": float(cn) if cn is not None else np.nan,
                    "us10y": float(us) if us is not None else np.nan,
                }
            )
        new_df = pd.DataFrame(parsed)
        if cached_df is not None and not new_df.empty:
            df = pd.concat([cached_df, new_df], ignore_index=True)
        elif not new_df.empty:
            df = new_df
        elif cached_df is not None:
            return cached_df[cached_df["date"] >= start_date].reset_index(drop=True)
        else:
            raise ValueError("Empty bond yields response")

        df = df.drop_duplicates(subset=["date"], keep="last").sort_values("date").reset_index(drop=True)
        df["cn10y"] = df["cn10y"].ffill().bfill()
        df["us10y"] = df["us10y"].ffill().bfill()
        df.to_csv(cache_path, index=False)
        return df[df["date"] >= start_date].reset_index(drop=True)
    except Exception as exc:
        if cached_df is not None:
            print(f"Warning: bond yields refresh failed, using cache: {exc}")
            return cached_df[cached_df["date"] >= start_date].reset_index(drop=True)
        raise


def fetch_southbound_daily(use_cache: bool = True, start_date: str = "2016-01-01") -> pd.DataFrame:
    """Fetch daily Southbound HK Connect total net inflow (MUTUAL_TYPE=006, million HKD)."""
    ensure_ah_dirs()
    cache_path = AH_CACHE_DIR / "southbound_daily.csv"
    expected_dt = _expected_prev_biz_date()
    cached_df: pd.DataFrame | None = None
    if cache_path.exists():
        tmp = pd.read_csv(cache_path)
        if not tmp.empty and "net_deal_amt" in tmp.columns:
            cached_df = tmp
            if use_cache and str(cached_df["date"].iloc[-1])[:10] >= expected_dt:
                return cached_df[cached_df["date"] >= start_date].reset_index(drop=True)

    try:
        stop_dt = str(cached_df["date"].iloc[-1])[:10] if cached_df is not None else start_date
        max_p = 2 if cached_df is not None else 10
        raw = _em_paginate(
            "RPT_MUTUAL_DEAL_HISTORY",
            "TRADE_DATE,NET_DEAL_AMT,BUY_AMT,SELL_AMT",
            filter_expr='(MUTUAL_TYPE="006")',
            sort_col="TRADE_DATE",
            sort_type="-1",
            page_size=500,
            max_pages=max_p,
            stop_before_date=stop_dt,
            date_field="TRADE_DATE",
        )
        parsed = []
        for item in raw:
            dt = str(item.get("TRADE_DATE") or "")[:10]
            if not dt or dt < start_date:
                continue
            net_v = item.get("NET_DEAL_AMT")
            buy_v = item.get("BUY_AMT")
            sell_v = item.get("SELL_AMT")
            if net_v is None:
                continue
            parsed.append(
                {
                    "date": dt,
                    "net_deal_amt": float(net_v),
                    "buy_amt": float(buy_v) if buy_v is not None else 0.0,
                    "sell_amt": float(sell_v) if sell_v is not None else 0.0,
                }
            )
        new_df = pd.DataFrame(parsed)
        if cached_df is not None and not new_df.empty:
            df = pd.concat([cached_df, new_df], ignore_index=True)
        elif not new_df.empty:
            df = new_df
        elif cached_df is not None:
            return cached_df[cached_df["date"] >= start_date].reset_index(drop=True)
        else:
            raise ValueError("Empty southbound daily response")

        df = df.drop_duplicates(subset=["date"], keep="last").sort_values("date").reset_index(drop=True)
        df.to_csv(cache_path, index=False)
        return df[df["date"] >= start_date].reset_index(drop=True)
    except Exception as exc:
        if cached_df is not None:
            print(f"Warning: southbound daily refresh failed, using cache: {exc}")
            return cached_df[cached_df["date"] >= start_date].reset_index(drop=True)
        raise


def fetch_hk_stock_southbound_hold(symbol: str, use_cache: bool = True) -> pd.DataFrame:
    """Fetch recent stock-level Southbound holding ratio (sum of SH+SZ Connect) for a HK stock."""
    ensure_ah_dirs()
    cache_path = AH_CACHE_DIR / f"sb_hold_{symbol}.csv"
    expected_dt = _expected_prev_biz_date()
    cached_df: pd.DataFrame | None = None
    if cache_path.exists():
        tmp = pd.read_csv(cache_path)
        if not tmp.empty and "hold_ratio_pct" in tmp.columns:
            cached_df = tmp
            if use_cache and str(cached_df["date"].iloc[-1])[:10] >= expected_dt:
                return cached_df

    try:
        raw = _em_paginate(
            "RPT_MUTUAL_HOLD_DET",
            "HOLD_DATE,SECURITY_CODE,HOLD_NUM,HOLD_SHARES_RATIO",
            filter_expr=f'(SECURITY_CODE="{symbol}")',
            sort_col="HOLD_DATE",
            sort_type="-1",
            page_size=200,
            max_pages=2,
        )
        if not raw:
            return cached_df if cached_df is not None else pd.DataFrame(columns=["date", "hold_shares", "hold_ratio_pct"])
        rows = []
        for item in raw:
            dt = str(item.get("HOLD_DATE") or "")[:10]
            if not dt:
                continue
            rows.append(
                {
                    "date": dt,
                    "hold_shares": float(item.get("HOLD_NUM") or 0.0),
                    "hold_ratio_pct": float(item.get("HOLD_SHARES_RATIO") or 0.0),
                }
            )
        rdf = pd.DataFrame(rows)
        # Sum SH-HK and SZ-HK Connect holdings on each HOLD_DATE
        agg = rdf.groupby("date", as_index=False).agg(
            hold_shares=("hold_shares", "sum"),
            hold_ratio_pct=("hold_ratio_pct", "sum"),
        )
        if cached_df is not None:
            agg = pd.concat([cached_df, agg], ignore_index=True)
        agg = agg.drop_duplicates(subset=["date"], keep="last").sort_values("date").reset_index(drop=True)
        agg.to_csv(cache_path, index=False)
        return agg
    except Exception as exc:
        if cached_df is not None:
            print(f"Warning: southbound hold refresh failed for {symbol}, using cache: {exc}")
            return cached_df
        return pd.DataFrame(columns=["date", "hold_shares", "hold_ratio_pct"])


def fetch_stock_kline(code: str, use_cache: bool = True, start_date: str = "2017-01-01") -> pd.DataFrame:
    """Fetch daily raw + hfq OHLCV + turnover for an A-share or HK stock via Tencent fqkline."""
    ensure_ah_dirs()
    cache_path = AH_CACHE_DIR / f"kline_{code}.csv"
    expected_dt = _expected_prev_biz_date()
    cached_df: pd.DataFrame | None = None
    if cache_path.exists():
        tmp = pd.read_csv(cache_path)
        if not tmp.empty and "close" in tmp.columns:
            cached_df = tmp
            if use_cache and str(cached_df["date"].iloc[-1])[:10] >= expected_dt:
                return cached_df[cached_df["date"] >= start_date].reset_index(drop=True)

    is_hk = code.startswith("hk")
    try:
        # Incremental tail fetch when cache is already populated
        if cached_df is not None and len(cached_df) > 60:
            tail_start = (pd.to_datetime(cached_df["date"].iloc[-1]) - timedelta(days=30)).strftime("%Y-%m-%d")
            ranges = [(tail_start, "2027-12-31")]
        else:
            ranges = AH_CHUNK_RANGES

        raw_chunks = []
        hfq_chunks = []
        for s_date, e_date in ranges:
            c_raw = _fetch_tencent_kline_chunk(code, s_date, e_date, "")
            if not c_raw.empty:
                raw_chunks.append(c_raw)
            if not is_hk:
                c_hfq = _fetch_tencent_kline_chunk(code, s_date, e_date, "hfq")
                if not c_hfq.empty:
                    hfq_chunks.append(c_hfq)
            time.sleep(0.05)

        if not raw_chunks:
            if cached_df is not None:
                return cached_df[cached_df["date"] >= start_date].reset_index(drop=True)
            raise ValueError(f"No K-line returned for {code}")

        df_raw = _stitch_chunks(raw_chunks, adj="")
        if is_hk:
            # Tencent HK kline returns unadjusted prices in 'day'; volume is in shares
            df_new = df_raw.rename(
                columns={
                    "open": "raw_open",
                    "close": "raw_close",
                    "high": "raw_high",
                    "low": "raw_low",
                }
            )
            df_new["open"] = df_new["raw_open"]
            df_new["close"] = df_new["raw_close"]
            df_new["high"] = df_new["raw_high"]
            df_new["low"] = df_new["raw_low"]
            df_new["turnover"] = df_new["raw_close"] * df_new["volume"]
        else:
            df_hfq = _stitch_chunks(hfq_chunks, adj="hfq")
            df_new = pd.merge(
                df_raw.rename(
                    columns={
                        "open": "raw_open",
                        "close": "raw_close",
                        "high": "raw_high",
                        "low": "raw_low",
                    }
                ),
                df_hfq[["date", "open", "close", "high", "low"]],
                on="date",
                how="inner",
            )
            # Tencent A-share volume is in lots (100 shares)
            df_new["turnover"] = df_new["raw_close"] * df_new["volume"] * 100.0

        if cached_df is not None:
            # Align hfq seam if incremental refresh was used for A-shares
            if not is_hk:
                overlap = pd.merge(
                    cached_df[["date", "close"]],
                    df_new[["date", "close"]],
                    on="date",
                    suffixes=("_old", "_new"),
                )
                if not overlap.empty:
                    ratio = float(overlap.iloc[-1]["close_old"]) / max(float(overlap.iloc[-1]["close_new"]), 1e-6)
                    if abs(ratio - 1.0) > 1e-4:
                        for col in ("open", "close", "high", "low"):
                            df_new[col] = df_new[col] * ratio
            df = pd.concat([cached_df, df_new], ignore_index=True)
            df = df.drop_duplicates(subset=["date"], keep="last").sort_values("date").reset_index(drop=True)
        else:
            df = df_new.sort_values("date").reset_index(drop=True)

        df = df[df["date"] >= start_date].reset_index(drop=True)
        df.to_csv(cache_path, index=False)
        return df
    except Exception as exc:
        if cached_df is not None:
            print(f"Warning: kline refresh failed for {code}, using cache: {exc}")
            return cached_df[cached_df["date"] >= start_date].reset_index(drop=True)
        raise


def fetch_a_dividends(symbol: str, use_cache: bool = True) -> pd.DataFrame:
    """Fetch historical A-share cash dividend payouts (per share RMB, ex-dividend date)."""
    ensure_ah_dirs()
    cache_path = AH_CACHE_DIR / f"div_{symbol}.csv"
    meta_key = f"div_{symbol}"
    cached_df = pd.read_csv(cache_path) if cache_path.exists() else None
    if use_cache and cached_df is not None and _is_fund_cache_fresh(meta_key, max_age_days=7):
        return cached_df

    try:
        raw = _em_paginate(
            "RPT_SHAREBONUS_DET",
            "REPORT_DATE,PLAN_NOTICE_DATE,EX_DIVIDEND_DATE,PRETAX_BONUS_RMB",
            filter_expr=f'(SECURITY_CODE="{symbol}")',
            sort_col="REPORT_DATE",
            sort_type="-1",
            page_size=100,
            max_pages=2,
        )
        rows = []
        for item in raw:
            bonus10 = item.get("PRETAX_BONUS_RMB")
            ex_dt = str(item.get("EX_DIVIDEND_DATE") or "")[:10]
            notice_dt = str(item.get("PLAN_NOTICE_DATE") or "")[:10]
            rep_dt = str(item.get("REPORT_DATE") or "")[:10]
            if bonus10 is None or float(bonus10) <= 0:
                continue
            eff_dt = ex_dt if len(ex_dt) == 10 else notice_dt
            if len(eff_dt) != 10:
                continue
            rows.append(
                {
                    "report_date": rep_dt,
                    "notice_date": notice_dt,
                    "ex_date": eff_dt,
                    "dps_rmb": float(bonus10) / 10.0,
                }
            )
        df = pd.DataFrame(rows, columns=["report_date", "notice_date", "ex_date", "dps_rmb"])
        if not df.empty:
            df = df.drop_duplicates(subset=["report_date", "ex_date"]).sort_values("ex_date").reset_index(drop=True)
        df.to_csv(cache_path, index=False)
        _save_fund_meta(meta_key)
        return df
    except Exception as exc:
        if cached_df is not None:
            print(f"Warning: dividend refresh failed for {symbol}, using cache: {exc}")
            return cached_df
        return pd.DataFrame(columns=["report_date", "notice_date", "ex_date", "dps_rmb"])


def fetch_a_financials(symbol: str, use_cache: bool = True) -> pd.DataFrame:
    """Fetch quarterly A-share financials for causal fundamental trap gate & PB."""
    ensure_ah_dirs()
    cache_path = AH_CACHE_DIR / f"fin_a_{symbol}.csv"
    meta_key = f"fin_a_{symbol}"
    cached_df: pd.DataFrame | None = None
    if cache_path.exists() and cache_path.stat().st_size > 20:
        tmp = pd.read_csv(cache_path)
        if not tmp.empty and "bps" in tmp.columns:
            cached_df = tmp
            if use_cache and _is_fund_cache_fresh(meta_key, max_age_days=7):
                return cached_df

    try:
        raw = _em_paginate(
            "RPT_F10_FINANCE_MAINFINADATA",
            "REPORT_DATE,NOTICE_DATE,EPSJB,BPS,ROEJQ,PARENTNETPROFITTZ,NCO_NETPROFIT",
            filter_expr=f'(SECURITY_CODE="{symbol}")',
            sort_col="REPORT_DATE",
            sort_type="-1",
            page_size=50,
            max_pages=2,
        )
        rows = []
        for item in raw:
            rep = str(item.get("REPORT_DATE") or "")[:10]
            notc = str(item.get("NOTICE_DATE") or "")[:10]
            if len(rep) != 10:
                continue
            if len(notc) != 10:
                notc = (pd.to_datetime(rep) + timedelta(days=60)).strftime("%Y-%m-%d")
            rows.append(
                {
                    "report_date": rep,
                    "notice_date": notc,
                    "eps": float(item["EPSJB"]) if item.get("EPSJB") is not None else np.nan,
                    "bps": float(item["BPS"]) if item.get("BPS") is not None else np.nan,
                    "roe": float(item["ROEJQ"]) if item.get("ROEJQ") is not None else np.nan,
                    "profit_yoy": float(item["PARENTNETPROFITTZ"]) if item.get("PARENTNETPROFITTZ") is not None else np.nan,
                    "ocf_to_np": float(item["NCO_NETPROFIT"]) if item.get("NCO_NETPROFIT") is not None else np.nan,
                }
            )
        cols = ["report_date", "notice_date", "eps", "bps", "roe", "profit_yoy", "ocf_to_np"]
        df = pd.DataFrame(rows, columns=cols)
        if not df.empty:
            df = df.drop_duplicates(subset=["report_date"]).sort_values("notice_date").reset_index(drop=True)
            df.to_csv(cache_path, index=False)
            _save_fund_meta(meta_key)
            return df
        if cached_df is not None:
            return cached_df
        return df
    except Exception as exc:
        if cached_df is not None:
            print(f"Warning: A-share financials refresh failed for {symbol}, using cache: {exc}")
            return cached_df
        return pd.DataFrame(columns=["report_date", "notice_date", "eps", "bps", "roe", "profit_yoy", "ocf_to_np"])


def fetch_hk_financials(symbol: str, use_cache: bool = True) -> pd.DataFrame:
    """Fetch quarterly HK financials (EPS_TTM, BPS, ROE, dividend rate) with conservative 60d lag."""
    ensure_ah_dirs()
    cache_path = AH_CACHE_DIR / f"fin_hk_{symbol}.csv"
    meta_key = f"fin_hk_{symbol}"
    cached_df = pd.read_csv(cache_path) if cache_path.exists() else None
    if use_cache and cached_df is not None and _is_fund_cache_fresh(meta_key, max_age_days=7):
        return cached_df

    try:
        raw = _em_paginate(
            "RPT_HKF10_FN_MAININDICATOR",
            "REPORT_DATE,EPS_TTM,BPS,ROE_YEARLY,PER_NETCASH_OPERATE,DIVIDEND_RATE,PE_TTM,PB_TTM,CURRENCY",
            filter_expr=f'(SECURITY_CODE="{symbol}")',
            sort_col="REPORT_DATE",
            sort_type="-1",
            page_size=60,
            max_pages=2,
        )
        rows = []
        for item in raw:
            rep = str(item.get("REPORT_DATE") or "")[:10]
            if len(rep) != 10:
                continue
            # Strictly causal public availability lag (+60 calendar days after period end)
            eff = (pd.to_datetime(rep) + timedelta(days=60)).strftime("%Y-%m-%d")
            rows.append(
                {
                    "report_date": rep,
                    "effective_date": eff,
                    "eps_ttm": float(item["EPS_TTM"]) if item.get("EPS_TTM") is not None else np.nan,
                    "bps": float(item["BPS"]) if item.get("BPS") is not None else np.nan,
                    "roe_yearly": float(item["ROE_YEARLY"]) if item.get("ROE_YEARLY") is not None else np.nan,
                    "ocf_ps": float(item["PER_NETCASH_OPERATE"]) if item.get("PER_NETCASH_OPERATE") is not None else np.nan,
                    "div_rate_pct": float(item["DIVIDEND_RATE"]) if item.get("DIVIDEND_RATE") is not None else 0.0,
                    "rep_pe_ttm": float(item["PE_TTM"]) if item.get("PE_TTM") is not None else np.nan,
                    "rep_pb_ttm": float(item["PB_TTM"]) if item.get("PB_TTM") is not None else np.nan,
                    "currency": str(item.get("CURRENCY") or "HKD"),
                }
            )
        df = pd.DataFrame(rows)
        if not df.empty:
            df = df.drop_duplicates(subset=["report_date"]).sort_values("effective_date").reset_index(drop=True)
        df.to_csv(cache_path, index=False)
        _save_fund_meta(meta_key)
        return df
    except Exception as exc:
        if cached_df is not None:
            print(f"Warning: HK financials refresh failed for {symbol}, using cache: {exc}")
            return cached_df
        return pd.DataFrame(
            columns=["report_date", "effective_date", "eps_ttm", "bps", "roe_yearly", "ocf_ps", "div_rate_pct", "rep_pe_ttm", "rep_pb_ttm", "currency"]
        )


def fetch_ah_live_quotes(codes: list[str] | None = None) -> dict[str, dict[str, Any]]:
    """Fetch batch live quotes (price, prev_close, turnover, PE-TTM, PB, DY%) via Tencent qt.gtimg.cn."""
    target = codes if codes is not None else [a.code for a in ALL_AH_ASSETS]
    url = "https://qt.gtimg.cn/q=" + ",".join(target)
    r = requests.get(url, headers=TX_HEADERS, timeout=10)
    r.raise_for_status()
    r.encoding = "gbk"

    quotes: dict[str, dict[str, Any]] = {}
    for line in r.text.strip().splitlines():
        if "~" not in line or '=""' in line:
            continue
        m = re.match(r'v_([a-z]{2}\d{5,6})="(.*)";?', line.strip())
        if not m:
            continue
        full_code = m.group(1)
        p = m.group(2).split("~")
        if len(p) < 48:
            continue

        def _f(idx: int, default: float = np.nan) -> float:
            if idx >= len(p):
                return default
            v = p[idx].strip()
            if not v or v == "-":
                return default
            try:
                return float(v)
            except ValueError:
                return default

        is_hk = full_code.startswith("hk")
        ts_raw = p[30].strip() if len(p) > 30 else ""
        if is_hk:
            # Format: '2026/12/18 16:08:51'
            q_date = ts_raw[:10].replace("/", "-") if len(ts_raw) >= 10 else ""
            turnover = _f(37, 0.0)
            pe_ttm = _f(39, np.nan)
            pb = _f(58, np.nan)
            dy_pct = _f(47, 0.0)
            mkt_cap_yi = _f(44, np.nan)
        else:
            # Format: '20261218161443'
            q_date = f"{ts_raw[:4]}-{ts_raw[4:6]}-{ts_raw[6:8]}" if len(ts_raw) >= 8 else ""
            turnover = _f(37, 0.0) * 10000.0
            pe_ttm = _f(39, np.nan)
            pb = _f(46, np.nan)
            dy_pct = _f(64, np.nan)
            mkt_cap_yi = _f(45, np.nan)

        quotes[full_code] = {
            "code": full_code,
            "symbol": p[2].strip(),
            "name": p[1].strip(),
            "price": _f(3, 0.0),
            "prev_close": _f(4, 0.0),
            "open": _f(5, 0.0),
            "high": _f(33, 0.0),
            "low": _f(34, 0.0),
            "chg_pct": _f(32, 0.0),
            "volume": _f(6, 0.0),
            "turnover": turnover,
            "pe_ttm": pe_ttm,
            "pb": pb,
            "dy_pct": dy_pct,
            "mkt_cap_yi": mkt_cap_yi,
            "quote_ts": ts_raw,
            "quote_date": q_date,
        }
    return quotes


def load_all_ah_datasets(use_cache: bool = True) -> dict[str, Any]:
    """Load complete cached/refreshed datasets needed for the 20-stock A-share high-dividend model."""
    ensure_ah_dirs()
    bonds = fetch_bond_yields(use_cache=use_cache)

    assets: dict[str, dict[str, Any]] = {}
    for spec in A_DIV_UNIVERSE:
        assets[spec.code] = {
            "spec": spec,
            "kline": fetch_stock_kline(spec.code, use_cache=use_cache),
            "dividends": fetch_a_dividends(spec.symbol, use_cache=use_cache),
            "financials": fetch_a_financials(spec.symbol, use_cache=use_cache),
        }

    return {
        "bonds": bonds,
        "assets": assets,
    }
