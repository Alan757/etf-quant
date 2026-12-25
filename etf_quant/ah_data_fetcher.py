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
import os
import re
import threading
import time
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
import requests

from etf_quant.config import DATA_CACHE_DIR, ensure_dirs
from etf_quant.data_fetcher import (
    _fetch_tencent_kline_chunk,
    _is_valid_kline_tail,
    _stitch_chunks,
    atomic_to_csv,
    fetch_eastmoney_realtime_quotes,
    fetch_eastmoney_stock_kline,
    fetch_yahoo_stock_kline,
    merge_kline_with_hfq_seam,
    safe_read_csv,
)
from etf_quant.data_health import (
    clear_data_issue,
    is_date_stale,
    list_failed_item_keys,
    record_data_issue,
)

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

SINA_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
    ),
    "Referer": "https://finance.sina.com.cn/",
}

CM_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
    ),
    "Referer": "https://www.chinamoney.com.cn/",
}

EM_F10_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
    ),
    "Referer": "https://emweb.securities.eastmoney.com/",
}


def _symbol_to_em_secucode(symbol: str) -> str:
    return ("SH" if symbol.startswith("6") else "SZ") + symbol


def _symbol_to_yahoo(symbol: str) -> str:
    return f"{symbol}.SS" if symbol.startswith("6") else f"{symbol}.SZ"


def _safe_float(val: Any, default: float = np.nan) -> float:
    if val is None:
        return default
    s = str(val).strip().replace(",", "")
    if not s or s in ("--", "-", "null", "None", "nan", "NaN"):
        return default
    try:
        return float(s)
    except ValueError:
        return default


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

# Deterministic weekday staggering: 20 leaders / 5 weekdays = at most 4 stocks refresh per trading day
_SYMBOL_WEEKDAY_BUCKET: dict[str, int] = {sp.symbol: idx % 5 for idx, sp in enumerate(A_DIV_UNIVERSE)}

# Thread-safe per-host circuit breakers with half-open cooldown recovery
CIRCUIT_BREAKER_THRESHOLD = 3
FUND_COOLDOWN_SEC = 60.0
KLINE_CB_THRESHOLD = 3
KLINE_COOLDOWN_SEC = 45.0
_AH_CB_LOCK = threading.Lock()
_HOST_CONSEC_FAILS: dict[str, int] = {}
_HOST_COOLDOWN_UNTIL: dict[str, float] = {}


def reset_circuit_breakers() -> None:
    """Clear per-host consecutive failure counters and cooldown timers."""
    with _AH_CB_LOCK:
        _HOST_CONSEC_FAILS.clear()
        _HOST_COOLDOWN_UNTIL.clear()


def _circuit_open(host: str, threshold: int | None = None) -> bool:
    lim = CIRCUIT_BREAKER_THRESHOLD if threshold is None else threshold
    with _AH_CB_LOCK:
        fails = _HOST_CONSEC_FAILS.get(host, 0)
        if fails < lim:
            return False
        cd = _HOST_COOLDOWN_UNTIL.get(host, 0.0)
        if cd > 0.0 and time.time() >= cd:
            _HOST_CONSEC_FAILS[host] = 0
            _HOST_COOLDOWN_UNTIL.pop(host, None)
            return False
        return True


def _record_host_ok(host: str) -> None:
    with _AH_CB_LOCK:
        _HOST_CONSEC_FAILS[host] = 0
        _HOST_COOLDOWN_UNTIL.pop(host, None)


def _record_host_fail(host: str, *, is_kline: bool = False) -> None:
    lim = KLINE_CB_THRESHOLD if is_kline else CIRCUIT_BREAKER_THRESHOLD
    cd_sec = KLINE_COOLDOWN_SEC if is_kline else FUND_COOLDOWN_SEC
    with _AH_CB_LOCK:
        cnt = _HOST_CONSEC_FAILS.get(host, 0) + 1
        _HOST_CONSEC_FAILS[host] = cnt
        if cnt == lim:
            _HOST_COOLDOWN_UNTIL[host] = time.time() + cd_sec
            print(f"Warning: circuit breaker OPENED for host '{host}' after {lim} consecutive failures (cooldown {cd_sec:.0f}s).")


def ensure_ah_dirs() -> None:
    ensure_dirs()
    AH_CACHE_DIR.mkdir(parents=True, exist_ok=True)


_AH_FUND_META_LOCK = threading.RLock()


def _load_fund_meta() -> dict[str, str]:
    with _AH_FUND_META_LOCK:
        if not FUND_META_PATH.exists():
            return {}
        try:
            data = json.loads(FUND_META_PATH.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}


def _save_fund_meta(key: str, date_str: str | None = None) -> None:
    ensure_ah_dirs()
    with _AH_FUND_META_LOCK:
        meta = _load_fund_meta()
        meta[key] = date_str or datetime.now(BJT).strftime("%Y-%m-%d")
        tmp_path = FUND_META_PATH.with_name(
            f".{FUND_META_PATH.name}.{os.getpid()}.{threading.get_ident()}.tmp"
        )
        tmp_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
        os.replace(tmp_path, FUND_META_PATH)


def _extract_symbol_from_meta_key(key: str) -> str:
    if key.startswith("div_"):
        return key[4:]
    if key.startswith("fin_a_"):
        return key[6:]
    return ""


def _is_fund_cache_fresh(
    key: str,
    max_age_days: int = 7,
    *,
    today: date | None = None,
) -> bool:
    """Date-metadata freshness check with 7-day weekday staggering (immune to git mtime reset)."""
    meta = _load_fund_meta()
    last_s = str(meta.get(key, ""))[:10]
    if len(last_s) != 10:
        return False
    try:
        last_dt = datetime.strptime(last_s, "%Y-%m-%d").date()
    except ValueError:
        return False
    today_dt = today if today is not None else datetime.now(BJT).date()
    age_days = (today_dt - last_dt).days
    if age_days < max_age_days:
        return True
    # Hard upper bound so caches never stay stale indefinitely even if a weekday is repeatedly skipped
    if age_days >= max_age_days + 5:
        return False
    sym = _extract_symbol_from_meta_key(key)
    bucket = _SYMBOL_WEEKDAY_BUCKET.get(sym)
    if bucket is not None and today_dt.weekday() != bucket:
        return True
    return False


def _expected_prev_biz_date(now_dt: datetime | None = None) -> str:
    d = (now_dt or datetime.now(BJT)).date() - timedelta(days=1)
    while d.weekday() >= 5:
        d -= timedelta(days=1)
    return d.strftime("%Y-%m-%d")


def _em_get_json(url: str, timeout: int = 8, retries: int = 2, *, bypass_cb: bool = False) -> dict[str, Any]:
    if (not bypass_cb) and _circuit_open("em_datacenter"):
        raise RuntimeError("Circuit open for em_datacenter")
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            r = requests.get(url, headers=EM_HEADERS, timeout=timeout)
            r.raise_for_status()
            payload = r.json()
            _record_host_ok("em_datacenter")
            return payload
        except Exception as exc:
            last_err = exc
            if attempt < retries - 1:
                time.sleep(0.8 * (attempt + 1))
    _record_host_fail("em_datacenter")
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
    bypass_cb: bool = False,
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
        payload = _em_get_json(url, bypass_cb=bypass_cb)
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


def _fetch_bond_yields_chinamoney(start_date: str) -> pd.DataFrame:
    """Backup 1: Official CFETS ChinaMoney 10Y CGB yield curve."""
    end_dt = datetime.now(BJT).date()
    start_dt = max(end_dt - timedelta(days=25), datetime.strptime(start_date, "%Y-%m-%d").date())
    url = (
        "https://www.chinamoney.com.cn/ags/ms/cm-u-bk-currency/ClsYldCurvHis"
        f"?lang=CN&reference=1&bondType=CYCC000"
        f"&startDate={start_dt.strftime('%Y-%m-%d')}&endDate={end_dt.strftime('%Y-%m-%d')}"
        "&termId=10&pageNum=1&pageSize=30"
    )
    r = requests.get(url, headers=CM_HEADERS, timeout=12)
    r.raise_for_status()
    payload = r.json()
    rows = []
    for item in payload.get("records") or []:
        term = str(item.get("yearTermStr") or "")
        if not term.startswith("10"):
            continue
        dt = str(item.get("newDateValueCN") or "")[:10]
        yv = _safe_float(item.get("maturityYieldStr"))
        if len(dt) == 10 and not np.isnan(yv):
            rows.append({"date": dt, "cn10y": yv, "us10y": np.nan})
    if not rows:
        raise ValueError("Empty ChinaMoney 10Y yield response")
    return pd.DataFrame(rows)


def _fetch_bond_yields_em_push2(limit: int = 60) -> pd.DataFrame:
    """Backup 2: Eastmoney push2his alternate host for CN10Y."""
    url = (
        "https://push2his.eastmoney.com/api/qt/stock/kline/get"
        f"?secid=171.CN10Y&fields1=f1,f2,f3&fields2=f51,f53&klt=101&fqt=0&end=20500101&lmt={limit}"
    )
    hdr = dict(EM_HEADERS)
    hdr["Referer"] = "https://quote.eastmoney.com/"
    r = requests.get(url, headers=hdr, timeout=12)
    r.raise_for_status()
    klines = ((r.json().get("data") or {}).get("klines")) or []
    rows = []
    for ln in klines:
        parts = str(ln).split(",")
        if len(parts) >= 2 and len(parts[0]) == 10:
            yv = _safe_float(parts[1])
            if not np.isnan(yv):
                rows.append({"date": parts[0], "cn10y": yv, "us10y": np.nan})
    if not rows:
        raise ValueError("Empty push2his CN10Y response")
    return pd.DataFrame(rows)


def fetch_bond_yields(use_cache: bool = True, start_date: str = "2015-01-01") -> pd.DataFrame:
    """Fetch daily China 10Y (cn10y) and US 10Y (us10y) treasury yields with multi-source failover."""
    ensure_ah_dirs()
    cache_path = AH_CACHE_DIR / "bond_yields.csv"
    expected_dt = _expected_prev_biz_date()
    cached_df: pd.DataFrame | None = None
    if cache_path.exists():
        tmp = safe_read_csv(cache_path)
        if tmp is not None and "cn10y" in tmp.columns:
            cached_df = tmp
            if use_cache and str(cached_df["date"].iloc[-1])[:10] >= expected_dt:
                return cached_df[cached_df["date"] >= start_date].reset_index(drop=True)

    new_df: pd.DataFrame | None = None
    errors: list[str] = []

    # Primary: Eastmoney datacenter-web
    try:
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
            parsed.append(
                {
                    "date": dt,
                    "cn10y": _safe_float(item.get("EMM00166466")),
                    "us10y": _safe_float(item.get("EMG00001310")),
                }
            )
        if parsed:
            new_df = pd.DataFrame(parsed)
        else:
            errors.append("EM_datacenter: empty")
    except Exception as exc:
        errors.append(f"EM_datacenter: {exc}")

    # Backup 1: Official CFETS ChinaMoney
    if new_df is None or new_df.empty:
        try:
            new_df = _fetch_bond_yields_chinamoney(start_date)
            print("Info: bond yields fetched via backup ChinaMoney API.")
        except Exception as exc:
            errors.append(f"ChinaMoney: {exc}")

    # Backup 2: Eastmoney push2his alternate host
    if new_df is None or new_df.empty:
        try:
            new_df = _fetch_bond_yields_em_push2(limit=60)
            print("Info: bond yields fetched via backup EM push2his API.")
        except Exception as exc:
            errors.append(f"EM_push2his: {exc}")

    if new_df is not None and not new_df.empty:
        if cached_df is not None:
            # Preserve existing us10y values where backup only provides cn10y
            df = pd.concat([cached_df, new_df], ignore_index=True)
            df = df.sort_values("date")
            df = df.groupby("date", as_index=False).agg(
                cn10y=("cn10y", "last"),
                us10y=("us10y", lambda s: s.dropna().iloc[-1] if s.notna().any() else np.nan),
            )
        else:
            df = new_df.drop_duplicates(subset=["date"], keep="last").sort_values("date").reset_index(drop=True)
        df["cn10y"] = df["cn10y"].ffill().bfill()
        df["us10y"] = df["us10y"].ffill().bfill()
        cn_tail = pd.to_numeric(df["cn10y"].iloc[-1], errors="coerce") if not df.empty else np.nan
        if np.isfinite(cn_tail) and float(cn_tail) > 0.0:
            atomic_to_csv(df, cache_path)
            clear_data_issue("bond_yields", "")
            return df[df["date"] >= start_date].reset_index(drop=True)
        errors.append("tail_validation: invalid cn10y")

    if cached_df is not None:
        print(f"Warning: all bond yield sources failed ({' | '.join(errors)}), using cache.")
        last_dt = str(cached_df["date"].iloc[-1])[:10]
        stale = is_date_stale(last_dt, _expected_prev_biz_date(), max_lag_days=7)
        record_data_issue(
            "ERROR" if stale else "WARN",
            "bond_yields",
            "10年期国债收益率更新失败" + ("（缓存已陈旧）" if stale else ""),
            f"三大源均失败({' | '.join(errors)[:160]})；已回退缓存({last_dt})",
            urgent=stale,
        )
        return cached_df[cached_df["date"] >= start_date].reset_index(drop=True)
    raise RuntimeError(f"All bond yield sources failed: {' | '.join(errors)}")


def fetch_southbound_daily(use_cache: bool = True, start_date: str = "2016-01-01") -> pd.DataFrame:
    """Fetch daily Southbound HK Connect total net inflow (MUTUAL_TYPE=006, million HKD)."""
    ensure_ah_dirs()
    cache_path = AH_CACHE_DIR / "southbound_daily.csv"
    expected_dt = _expected_prev_biz_date()
    cached_df: pd.DataFrame | None = None
    if cache_path.exists():
        tmp = safe_read_csv(cache_path)
        if tmp is not None and "net_deal_amt" in tmp.columns:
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
        atomic_to_csv(df, cache_path)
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
        tmp = safe_read_csv(cache_path)
        if tmp is not None and "hold_ratio_pct" in tmp.columns:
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
        atomic_to_csv(agg, cache_path)
        return agg
    except Exception as exc:
        if cached_df is not None:
            print(f"Warning: southbound hold refresh failed for {symbol}, using cache: {exc}")
            return cached_df
        return pd.DataFrame(columns=["date", "hold_shares", "hold_ratio_pct"])


def _kline_cb_open(host: str, threshold: int | None = None) -> bool:
    return _circuit_open(host, threshold=(KLINE_CB_THRESHOLD if threshold is None else threshold))


def fetch_stock_kline(
    code: str,
    use_cache: bool = True,
    start_date: str = "2017-01-01",
    *,
    is_held: bool = False,
) -> pd.DataFrame:
    """Fetch daily raw + hfq OHLCV + turnover for an A-share (TX -> EM push2his) or HK stock."""
    ensure_ah_dirs()
    cache_path = AH_CACHE_DIR / f"kline_{code}.csv"
    expected_dt = _expected_prev_biz_date()
    cached_df: pd.DataFrame | None = None
    if cache_path.exists():
        tmp = safe_read_csv(cache_path)
        if tmp is not None and "close" in tmp.columns and "date" in tmp.columns:
            tmp["date"] = tmp["date"].astype(str).str[:10]
            cached_df = tmp
            if use_cache and str(cached_df["date"].iloc[-1])[:10] >= expected_dt:
                return cached_df[cached_df["date"] >= start_date].reset_index(drop=True)

    is_hk = code.startswith("hk")
    if cached_df is not None and len(cached_df) > 60:
        tail_start = (pd.to_datetime(cached_df["date"].iloc[-1]) - timedelta(days=30)).strftime("%Y-%m-%d")
        end_s = (datetime.now(BJT).date() + timedelta(days=3)).strftime("%Y-%m-%d")
        ranges = [(tail_start, end_s)]
    else:
        tail_start = start_date
        end_s = (datetime.now(BJT).date() + timedelta(days=3)).strftime("%Y-%m-%d")
        ranges = AH_CHUNK_RANGES

    df_new: pd.DataFrame | None = None
    errors: list[str] = []
    cached_last = str(cached_df["date"].iloc[-1])[:10] if (cached_df is not None and not cached_df.empty) else ""

    def _try_ah_kline_pass(src_seq: tuple[str, ...]) -> pd.DataFrame | None:
        eff_seq = (
            tuple(sorted(src_seq, key=lambda s: 1 if _kline_cb_open(f"{s}_kline") else 0))
            if is_held
            else src_seq
        )
        for src in eff_seq:
            if src == "tx":
                if (not is_held) and _kline_cb_open("tx_kline"):
                    errors.append("TX: circuit open")
                    continue
                try:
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
                        time.sleep(0.15)
                    if raw_chunks:
                        df_raw = _stitch_chunks(raw_chunks, adj="")
                        if is_hk:
                            cand = df_raw.rename(
                                columns={"open": "raw_open", "close": "raw_close", "high": "raw_high", "low": "raw_low"}
                            )
                            cand["open"] = cand["raw_open"]
                            cand["close"] = cand["raw_close"]
                            cand["high"] = cand["raw_high"]
                            cand["low"] = cand["raw_low"]
                            cand["turnover"] = cand["raw_close"] * cand["volume"]
                        else:
                            df_hfq = _stitch_chunks(hfq_chunks, adj="hfq")
                            cand = pd.merge(
                                df_raw.rename(
                                    columns={"open": "raw_open", "close": "raw_close", "high": "raw_high", "low": "raw_low"}
                                ),
                                df_hfq[["date", "open", "close", "high", "low"]],
                                on="date",
                                how="inner",
                            )
                            cand["turnover"] = cand["raw_close"] * cand["volume"] * 100.0
                        if not _is_valid_kline_tail(cand):
                            errors.append("TX: bad_tail")
                            continue
                        _record_host_ok("tx_kline")
                        return cand
                    errors.append("TX: empty")
                except Exception as exc:
                    _record_host_fail("tx_kline", is_kline=True)
                    errors.append(f"TX: {str(exc)[:80]}")
            elif src == "em" and (not is_hk):
                if (not is_held) and _kline_cb_open("em_kline"):
                    errors.append("EM: circuit open")
                    continue
                try:
                    df_em = fetch_eastmoney_stock_kline(code, tail_start, end_s)
                    if not df_em.empty and _is_valid_kline_tail(df_em):
                        _record_host_ok("em_kline")
                        print(f"Info: [ah] kline for {code} fetched via backup Eastmoney push2his API.")
                        return df_em
                    errors.append("EM: empty_or_bad_tail")
                except Exception as exc:
                    _record_host_fail("em_kline", is_kline=True)
                    errors.append(f"EM: {str(exc)[:80]}")
            elif src == "yf" and (not is_hk):
                if (not is_held) and _kline_cb_open("yf_kline"):
                    errors.append("YF: circuit open")
                    continue
                try:
                    df_yf = fetch_yahoo_stock_kline(code, tail_start, end_s)
                    if not df_yf.empty and _is_valid_kline_tail(df_yf):
                        _record_host_ok("yf_kline")
                        print(f"Info: [ah] kline for {code} fetched via backup Yahoo Finance API.")
                        return df_yf
                    errors.append("YF: empty_or_bad_tail")
                except Exception as exc:
                    _record_host_fail("yf_kline", is_kline=True)
                    errors.append(f"YF: {str(exc)[:80]}")
        return None

    df_new = _try_ah_kline_pass(("tx", "em", "yf"))
    if (df_new is None or df_new.empty) and is_held and (not is_hk):
        time.sleep(0.8)
        df_new = _try_ah_kline_pass(("yf", "em", "tx"))
        if df_new is not None and not df_new.empty:
            print(f"Info: [ah] [VIP held] kline for {code} recovered on 2nd-chance retry.")

    if df_new is not None and not df_new.empty:
        try:
            need_ov = (not is_hk) and (cached_df is not None) and (len(cached_df) > 60)
            df = merge_kline_with_hfq_seam(cached_df, df_new, require_overlap=need_ov) if not is_hk else (
                pd.concat([cached_df, df_new], ignore_index=True).drop_duplicates(subset=["date"], keep="first").sort_values("date").reset_index(drop=True)
                if cached_df is not None else df_new.sort_values("date").reset_index(drop=True)
            )
            if _is_valid_kline_tail(df) and ((not cached_last) or str(df["date"].iloc[-1])[:10] >= cached_last):
                df = df[df["date"] >= start_date].reset_index(drop=True)
                atomic_to_csv(df, cache_path)
                clear_data_issue("ah_kline", code)
                return df
        except ValueError as exc_ov:
            errors.append(f"merge: {exc_ov}")

    if cached_df is not None:
        err_s = "; ".join(errors) or "unknown"
        print(f"Warning: kline refresh failed for {code}, using cache: {err_s}")
        record_data_issue(
            "ERROR" if is_held else "WARN",
            "ah_kline",
            "🚨策略④ 持仓日K更新失败" if is_held else "策略④ 个股日K线更新失败",
            f"{code} K线三源刷新失败({err_s[:100]})，已回退本地旧缓存",
            urgent=bool(is_held),
            item_key=code,
        )
        return cached_df[cached_df["date"] >= start_date].reset_index(drop=True)
    raise RuntimeError(f"K-line fetch failed for {code}: {'; '.join(errors)}")


def _fetch_a_dividends_sina(symbol: str, *, bypass_cb: bool = False) -> pd.DataFrame:
    """Backup 1: Sina Finance ShareBonus HTML table (per-10-shares cash dividend)."""
    if (not bypass_cb) and _circuit_open("sina"):
        raise RuntimeError("Circuit open for sina")
    url = f"https://vip.stock.finance.sina.com.cn/corp/go.php/vISSUE_ShareBonus/stockid/{symbol}.phtml"
    try:
        r = requests.get(url, headers=SINA_HEADERS, timeout=8)
        r.raise_for_status()
        _record_host_ok("sina")
    except Exception:
        _record_host_fail("sina")
        raise
    r.encoding = "gbk"
    m = re.search(r'id="sharebonus_1".*?<tbody>(.*?)</tbody>', r.text, re.S)
    if not m:
        raise ValueError(f"Sina sharebonus table missing for {symbol}")
    rows = []
    for tr in re.findall(r"<tr[^>]*>(.*?)</tr>", m.group(1), re.S):
        tds = [re.sub(r"<[^>]+>", "", x).strip() for x in re.findall(r"<td[^>]*>(.*?)</td>", tr, re.S)]
        if len(tds) < 6:
            continue
        notice_dt = tds[0][:10]
        bonus10 = _safe_float(tds[3], 0.0)
        prog = tds[4]
        ex_dt = tds[5][:10]
        if bonus10 <= 0 or (prog != "实施" and len(ex_dt) != 10) or len(ex_dt) != 10 or ex_dt.startswith("--"):
            continue
        rows.append(
            {
                "report_date": ex_dt,
                "notice_date": notice_dt if len(notice_dt) == 10 and not notice_dt.startswith("--") else ex_dt,
                "ex_date": ex_dt,
                "dps_rmb": round(bonus10 / 10.0, 6),
            }
        )
    if not rows:
        raise ValueError(f"No implemented Sina dividends parsed for {symbol}")
    return pd.DataFrame(rows, columns=["report_date", "notice_date", "ex_date", "dps_rmb"])


def _fetch_a_dividends_yahoo(symbol: str, *, bypass_cb: bool = False) -> pd.DataFrame:
    """Backup 2: Yahoo Finance US-hosted JSON dividend events (.SS / .SZ)."""
    if (not bypass_cb) and _circuit_open("yahoo"):
        raise RuntimeError("Circuit open for yahoo")
    ysym = _symbol_to_yahoo(symbol)
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{ysym}?range=10y&interval=1d&events=div"
    try:
        r = requests.get(url, headers={"User-Agent": TX_HEADERS["User-Agent"]}, timeout=8)
        r.raise_for_status()
        _record_host_ok("yahoo")
    except Exception:
        _record_host_fail("yahoo")
        raise
    res = ((r.json().get("chart") or {}).get("result")) or []
    if not res:
        raise ValueError(f"Yahoo chart result empty for {ysym}")
    divs = ((res[0].get("events") or {}).get("dividends")) or {}
    rows = []
    for item in divs.values():
        ts = item.get("date")
        amt = _safe_float(item.get("amount"), 0.0)
        if ts is None or amt <= 0:
            continue
        ex_dt = datetime.fromtimestamp(float(ts), BJT).strftime("%Y-%m-%d")
        rows.append(
            {
                "report_date": ex_dt,
                "notice_date": ex_dt,
                "ex_date": ex_dt,
                "dps_rmb": round(amt, 6),
            }
        )
    if not rows:
        raise ValueError(f"No Yahoo dividend events parsed for {ysym}")
    return pd.DataFrame(rows, columns=["report_date", "notice_date", "ex_date", "dps_rmb"])


def fetch_a_dividends(symbol: str, use_cache: bool = True, *, is_held: bool = False) -> pd.DataFrame:
    """Fetch historical A-share cash dividend payouts with multi-source failover (EM -> Sina -> Yahoo -> cache)."""
    ensure_ah_dirs()
    cache_path = AH_CACHE_DIR / f"div_{symbol}.csv"
    meta_key = f"div_{symbol}"
    cached_df = safe_read_csv(cache_path) if cache_path.exists() else None
    if cached_df is not None and "ex_date" not in cached_df.columns:
        cached_df = None
    if use_cache and cached_df is not None and _is_fund_cache_fresh(meta_key, max_age_days=7):
        return cached_df

    errors: list[str] = []
    df_new: pd.DataFrame | None = None
    preserve_cached_report_date = False

    for _attempt in range(2 if is_held else 1):
        if _attempt > 0:
            time.sleep(1.0)
        # Primary: Eastmoney datacenter-web
        try:
            raw = _em_paginate(
                "RPT_SHAREBONUS_DET",
                "REPORT_DATE,PLAN_NOTICE_DATE,EX_DIVIDEND_DATE,PRETAX_BONUS_RMB",
                filter_expr=f'(SECURITY_CODE="{symbol}")',
                sort_col="REPORT_DATE",
                sort_type="-1",
                page_size=100,
                max_pages=2,
                bypass_cb=is_held,
            )
            rows = []
            for item in raw:
                bonus10_f = _safe_float(item.get("PRETAX_BONUS_RMB"), 0.0)
                ex_dt = str(item.get("EX_DIVIDEND_DATE") or "")[:10]
                notice_dt = str(item.get("PLAN_NOTICE_DATE") or "")[:10]
                rep_dt = str(item.get("REPORT_DATE") or "")[:10]
                if (not np.isfinite(bonus10_f)) or bonus10_f <= 0:
                    continue
                eff_dt = ex_dt if len(ex_dt) == 10 else notice_dt
                if len(eff_dt) != 10:
                    continue
                rows.append(
                    {
                        "report_date": rep_dt,
                        "notice_date": notice_dt,
                        "ex_date": eff_dt,
                        "dps_rmb": bonus10_f / 10.0,
                    }
                )
            if rows:
                df_new = pd.DataFrame(rows, columns=["report_date", "notice_date", "ex_date", "dps_rmb"])
            else:
                errors.append("EM_datacenter: empty")
        except Exception as exc:
            errors.append(f"EM_datacenter: {exc}")

        # Backup 1: Sina Finance ShareBonus
        if df_new is None or df_new.empty:
            try:
                df_new = _fetch_a_dividends_sina(symbol, bypass_cb=is_held)
                preserve_cached_report_date = True
                print(f"Info: dividends for {symbol} fetched via backup Sina API.")
            except Exception as exc:
                errors.append(f"Sina: {exc}")

        # Backup 2: Yahoo Finance US-hosted API
        if df_new is None or df_new.empty:
            try:
                df_new = _fetch_a_dividends_yahoo(symbol, bypass_cb=is_held)
                preserve_cached_report_date = True
                print(f"Info: dividends for {symbol} fetched via backup Yahoo API.")
            except Exception as exc:
                errors.append(f"Yahoo: {exc}")

        if df_new is not None and not df_new.empty:
            break

    if df_new is not None and not df_new.empty:
        if preserve_cached_report_date and cached_df is not None and not cached_df.empty:
            # Keep existing exact report_date rows from cache and only append missing ex_dates
            df = pd.concat([cached_df, df_new], ignore_index=True)
            df = df.drop_duplicates(subset=["ex_date"], keep="first").sort_values("ex_date").reset_index(drop=True)
        else:
            df = df_new.drop_duplicates(subset=["report_date", "ex_date"]).sort_values("ex_date").reset_index(drop=True)
        atomic_to_csv(df, cache_path)
        _save_fund_meta(meta_key)
        clear_data_issue("ah_div", symbol)
        return df

    if cached_df is not None:
        print(f"Warning: all dividend sources failed for {symbol} ({' | '.join(errors)}), using cache.")
        record_data_issue(
            "ERROR" if is_held else "WARN",
            "ah_div",
            "🚨策略④ 持仓分红更新失败" if is_held else "策略④ 个股分红记录更新失败",
            f"{symbol} 三大源均失败({' | '.join(errors)[:100]})，已回退本地旧缓存",
            urgent=bool(is_held),
            item_key=symbol,
        )
        return cached_df
    return pd.DataFrame(columns=["report_date", "notice_date", "ex_date", "dps_rmb"])


def _fetch_a_financials_em_f10(symbol: str, *, bypass_cb: bool = False) -> pd.DataFrame:
    """Backup 1: Eastmoney F10 alternate host (includes exact NOTICE_DATE)."""
    if (not bypass_cb) and _circuit_open("em_f10"):
        raise RuntimeError("Circuit open for em_f10")
    secucode = _symbol_to_em_secucode(symbol)
    url = f"https://emweb.securities.eastmoney.com/PC_HSF10/NewFinanceAnalysis/ZYZBAjaxNew?type=0&code={secucode}"
    try:
        r = requests.get(url, headers=EM_F10_HEADERS, timeout=8)
        r.raise_for_status()
        _record_host_ok("em_f10")
    except Exception:
        _record_host_fail("em_f10")
        raise
    data = r.json().get("data") or []
    rows = []
    for item in data:
        rep = str(item.get("REPORT_DATE") or "")[:10]
        notc = str(item.get("NOTICE_DATE") or "")[:10]
        if len(rep) != 10:
            continue
        if len(notc) != 10:
            notc = (pd.to_datetime(rep) + timedelta(days=60)).strftime("%Y-%m-%d")
        eps = _safe_float(item.get("EPSJB"))
        bps = _safe_float(item.get("BPS"))
        roe = _safe_float(item.get("ROEJQ"))
        pyoy = _safe_float(item.get("PARENTNETPROFITTZ"))
        ocf_ps = _safe_float(item.get("MGJYXJJE"))
        ocf_to_np = (ocf_ps / eps) if (not np.isnan(ocf_ps) and not np.isnan(eps) and abs(eps) > 1e-6) else np.nan
        rows.append(
            {
                "report_date": rep,
                "notice_date": notc,
                "eps": eps,
                "bps": bps,
                "roe": roe,
                "profit_yoy": pyoy,
                "ocf_to_np": ocf_to_np,
            }
        )
    cols = ["report_date", "notice_date", "eps", "bps", "roe", "profit_yoy", "ocf_to_np"]
    if not rows:
        raise ValueError(f"Empty EM F10 ZYZB response for {symbol}")
    return pd.DataFrame(rows, columns=cols)


def _fetch_a_financials_sina(symbol: str, *, bypass_cb: bool = False) -> pd.DataFrame:
    """Backup 2: Sina Finance FinancialGuideLine HTML (conservative rep + 60d notice_date)."""
    if (not bypass_cb) and _circuit_open("sina"):
        raise RuntimeError("Circuit open for sina")
    url = f"https://vip.stock.finance.sina.com.cn/corp/go.php/vFD_FinancialGuideLine/stockid/{symbol}/displaytype/4.phtml"
    try:
        r = requests.get(url, headers=SINA_HEADERS, timeout=8)
        r.raise_for_status()
        _record_host_ok("sina")
    except Exception:
        _record_host_fail("sina")
        raise
    r.encoding = "gbk"
    m = re.search(r'id="BalanceSheetNewTable0".*?<tbody>(.*?)</tbody>', r.text, re.S)
    if not m:
        raise ValueError(f"Sina FinancialGuideLine table missing for {symbol}")
    table_map: dict[str, list[str]] = {}
    for tr in re.findall(r"<tr[^>]*>(.*?)</tr>", m.group(1), re.S):
        tds = [re.sub(r"<[^>]+>", "", x).strip() for x in re.findall(r"<t[dh][^>]*>(.*?)</t[dh]>", tr, re.S)]
        if len(tds) >= 2 and tds[0]:
            table_map[tds[0]] = tds[1:]
    dates = table_map.get("报告日期") or []
    if not dates:
        raise ValueError(f"Sina report dates missing for {symbol}")

    eps_row = table_map.get("摊薄每股收益(元)") or []
    bps_adj = table_map.get("每股净资产_调整后(元)") or []
    bps_raw = table_map.get("每股净资产_调整前(元)") or []
    roe_w = table_map.get("加权净资产收益率(%)") or []
    roe_d = table_map.get("净资产收益率(%)") or []
    pyoy_row = table_map.get("净利润增长率(%)") or []
    ocf_row = table_map.get("每股经营性现金流(元)") or []

    def _pick(row: list[str], idx: int) -> float:
        return _safe_float(row[idx]) if idx < len(row) else np.nan

    rows = []
    for i, d_raw in enumerate(dates):
        rep = d_raw[:10]
        if len(rep) != 10:
            continue
        notc = (pd.to_datetime(rep) + timedelta(days=60)).strftime("%Y-%m-%d")
        eps = _pick(eps_row, i)
        bps = _pick(bps_adj, i)
        if np.isnan(bps):
            bps = _pick(bps_raw, i)
        roe = _pick(roe_w, i)
        if np.isnan(roe):
            roe = _pick(roe_d, i)
        pyoy = _pick(pyoy_row, i)
        ocf_ps = _pick(ocf_row, i)
        ocf_to_np = (ocf_ps / eps) if (not np.isnan(ocf_ps) and not np.isnan(eps) and abs(eps) > 1e-6) else np.nan
        rows.append(
            {
                "report_date": rep,
                "notice_date": notc,
                "eps": eps,
                "bps": bps,
                "roe": roe,
                "profit_yoy": pyoy,
                "ocf_to_np": ocf_to_np,
            }
        )
    cols = ["report_date", "notice_date", "eps", "bps", "roe", "profit_yoy", "ocf_to_np"]
    if not rows:
        raise ValueError(f"No Sina financial rows parsed for {symbol}")
    return pd.DataFrame(rows, columns=cols)


def fetch_a_financials(symbol: str, use_cache: bool = True, *, is_held: bool = False) -> pd.DataFrame:
    """Fetch quarterly A-share financials with multi-source failover (EM -> EM F10 -> Sina -> cache)."""
    ensure_ah_dirs()
    cache_path = AH_CACHE_DIR / f"fin_a_{symbol}.csv"
    meta_key = f"fin_a_{symbol}"
    cached_df: pd.DataFrame | None = None
    if cache_path.exists() and cache_path.stat().st_size > 20:
        tmp = safe_read_csv(cache_path)
        if tmp is not None and "bps" in tmp.columns:
            cached_df = tmp
            if use_cache and _is_fund_cache_fresh(meta_key, max_age_days=7):
                return cached_df

    cols = ["report_date", "notice_date", "eps", "bps", "roe", "profit_yoy", "ocf_to_np"]
    errors: list[str] = []
    df_new: pd.DataFrame | None = None
    preserve_cached_notice = False

    for _attempt in range(2 if is_held else 1):
        if _attempt > 0:
            time.sleep(1.0)
        # Primary: Eastmoney datacenter-web
        try:
            raw = _em_paginate(
                "RPT_F10_FINANCE_MAINFINADATA",
                "REPORT_DATE,NOTICE_DATE,EPSJB,BPS,ROEJQ,PARENTNETPROFITTZ,NCO_NETPROFIT",
                filter_expr=f'(SECURITY_CODE="{symbol}")',
                sort_col="REPORT_DATE",
                sort_type="-1",
                page_size=50,
                max_pages=2,
                bypass_cb=is_held,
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
                        "eps": _safe_float(item.get("EPSJB")),
                        "bps": _safe_float(item.get("BPS")),
                        "roe": _safe_float(item.get("ROEJQ")),
                        "profit_yoy": _safe_float(item.get("PARENTNETPROFITTZ")),
                        "ocf_to_np": _safe_float(item.get("NCO_NETPROFIT")),
                    }
                )
            if rows:
                df_new = pd.DataFrame(rows, columns=cols)
            else:
                errors.append("EM_datacenter: empty")
        except Exception as exc:
            errors.append(f"EM_datacenter: {exc}")

        # Backup 1: Eastmoney F10 alternate host
        if df_new is None or df_new.empty:
            try:
                df_new = _fetch_a_financials_em_f10(symbol, bypass_cb=is_held)
                preserve_cached_notice = True
                print(f"Info: financials for {symbol} fetched via backup EM F10 API.")
            except Exception as exc:
                errors.append(f"EM_F10: {exc}")

        # Backup 2: Sina Finance FinancialGuideLine
        if df_new is None or df_new.empty:
            try:
                df_new = _fetch_a_financials_sina(symbol, bypass_cb=is_held)
                preserve_cached_notice = True
                print(f"Info: financials for {symbol} fetched via backup Sina API.")
            except Exception as exc:
                errors.append(f"Sina: {exc}")

        if df_new is not None and not df_new.empty:
            break

    if df_new is not None and not df_new.empty:
        if preserve_cached_notice and cached_df is not None and not cached_df.empty:
            # Keep exact cached rows (exact NOTICE_DATE & OCF/NP) and append only new quarters
            df = pd.concat([cached_df, df_new], ignore_index=True)
            df = df.drop_duplicates(subset=["report_date"], keep="first").sort_values("notice_date").reset_index(drop=True)
        else:
            df = df_new.drop_duplicates(subset=["report_date"]).sort_values("notice_date").reset_index(drop=True)
        atomic_to_csv(df, cache_path)
        _save_fund_meta(meta_key)
        clear_data_issue("ah_fin", symbol)
        return df

    if cached_df is not None:
        print(f"Warning: all financial sources failed for {symbol} ({' | '.join(errors)}), using cache.")
        record_data_issue(
            "ERROR" if is_held else "WARN",
            "ah_fin",
            "🚨策略④ 持仓财报更新失败" if is_held else "策略④ 个股财报更新失败",
            f"{symbol} 三大源均失败({' | '.join(errors)[:100]})，已回退本地旧缓存",
            urgent=bool(is_held),
            item_key=symbol,
        )
        return cached_df
    return pd.DataFrame(columns=cols)


def fetch_hk_financials(symbol: str, use_cache: bool = True) -> pd.DataFrame:
    """Fetch quarterly HK financials (EPS_TTM, BPS, ROE, dividend rate) with conservative 60d lag."""
    ensure_ah_dirs()
    cache_path = AH_CACHE_DIR / f"fin_hk_{symbol}.csv"
    meta_key = f"fin_hk_{symbol}"
    cached_df = safe_read_csv(cache_path) if cache_path.exists() else None
    if cached_df is not None and "report_date" not in cached_df.columns:
        cached_df = None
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
        atomic_to_csv(df, cache_path)
        _save_fund_meta(meta_key)
        return df
    except Exception as exc:
        if cached_df is not None:
            print(f"Warning: HK financials refresh failed for {symbol}, using cache: {exc}")
            return cached_df
        return pd.DataFrame(
            columns=["report_date", "effective_date", "eps_ttm", "bps", "roe_yearly", "ocf_ps", "div_rate_pct", "rep_pe_ttm", "rep_pb_ttm", "currency"]
        )


def _fetch_ah_live_quotes_sina(codes: list[str]) -> dict[str, dict[str, Any]]:
    """Backup 1: Sina hq.sinajs.cn batch live quotes for A-share stocks."""
    url = "https://hq.sinajs.cn/list=" + ",".join(codes)
    r = None
    last_exc: Exception | None = None
    for attempt in range(2):
        try:
            r = requests.get(url, headers=SINA_HEADERS, timeout=10)
            r.raise_for_status()
            last_exc = None
            break
        except Exception as exc:
            last_exc = exc
            if attempt == 0:
                time.sleep(0.6)
    if r is None or last_exc is not None:
        raise RuntimeError(f"Sina live quotes failed: {last_exc}") from last_exc
    r.encoding = "gbk"
    quotes: dict[str, dict[str, Any]] = {}
    for line in r.text.strip().splitlines():
        m = re.match(r'var hq_str_([a-z]{2}\d{5,6})="(.*)";?', line.strip())
        if not m:
            continue
        full_code = m.group(1)
        p = m.group(2).split(",")
        if len(p) < 32:
            continue
        open_p = _safe_float(p[1], 0.0)
        prev_c = _safe_float(p[2], 0.0)
        price = _safe_float(p[3], 0.0)
        high_p = _safe_float(p[4], 0.0)
        low_p = _safe_float(p[5], 0.0)
        vol_sh = _safe_float(p[8], 0.0)
        turnover = _safe_float(p[9], 0.0)
        q_date = p[30].strip()[:10]
        q_time = p[31].strip()
        if price <= 0:
            continue
        chg_pct = ((price / prev_c) - 1.0) * 100.0 if prev_c > 0 else 0.0
        quotes[full_code] = {
            "code": full_code,
            "symbol": full_code[2:],
            "name": p[0].strip(),
            "price": price,
            "prev_close": prev_c,
            "open": open_p,
            "high": high_p,
            "low": low_p,
            "chg_pct": chg_pct,
            "volume": vol_sh / 100.0,  # convert shares to lots (100 shares) to match Tencent
            "turnover": turnover,
            "pe_ttm": np.nan,
            "pb": np.nan,
            "dy_pct": np.nan,
            "mkt_cap_yi": np.nan,
            "quote_ts": f"{q_date} {q_time}",
            "quote_date": q_date,
        }
    return quotes


def fetch_ah_live_quotes(
    codes: list[str] | None = None,
    *,
    priority_codes: Iterable[str] | None = None,
) -> dict[str, dict[str, Any]]:
    """Fetch batch live quotes (TX -> Sina -> EM push2) with single-stock urgent alert on held misses."""
    target = codes if codes is not None else [a.code for a in ALL_AH_ASSETS]
    quotes: dict[str, dict[str, Any]] = {}
    try:
        url = "https://qt.gtimg.cn/q=" + ",".join(target)
        r = None
        last_exc: Exception | None = None
        for attempt in range(2):
            try:
                r = requests.get(url, headers=TX_HEADERS, timeout=10)
                r.raise_for_status()
                last_exc = None
                break
            except Exception as exc_req:
                last_exc = exc_req
                if attempt == 0:
                    time.sleep(0.6)
        if r is None or last_exc is not None:
            raise RuntimeError(f"Tencent live quotes failed: {last_exc}") from last_exc
        r.encoding = "gbk"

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
                return _safe_float(p[idx], default)

            is_hk = full_code.startswith("hk")
            ts_raw = p[30].strip() if len(p) > 30 else ""
            if is_hk:
                q_date = ts_raw[:10].replace("/", "-") if len(ts_raw) >= 10 else ""
                turnover = _f(37, 0.0)
                pe_ttm = _f(39, np.nan)
                pb = _f(58, np.nan)
                dy_pct = _f(47, 0.0)
                mkt_cap_yi = _f(44, np.nan)
            else:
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
    except Exception as exc:
        print(f"Warning: Tencent live quotes failed ({exc}), falling back to Sina.")

    missing = [c for c in target if c not in quotes or quotes[c].get("price", 0.0) <= 0]
    if missing:
        try:
            sina_q = _fetch_ah_live_quotes_sina(missing)
            if sina_q:
                print(f"Info: filled {len(sina_q)} live quote(s) via backup Sina API.")
                quotes.update(sina_q)
        except Exception as exc:
            print(f"Warning: Sina live quotes backup also failed: {exc}")
    missing2 = [c for c in target if c not in quotes or quotes[c].get("price", 0.0) <= 0]
    if missing2:
        em_q = fetch_eastmoney_realtime_quotes(missing2)
        if em_q:
            print(f"Info: filled {len(em_q)} live quote(s) via 3rd-source Eastmoney push2.")
            quotes.update(em_q)
    still_missing = [c for c in target if c not in quotes or quotes[c].get("price", 0.0) <= 0]
    prio_set = {str(c) for c in (priority_codes or []) if c}
    held_missing = [c for c in still_missing if c in prio_set]
    if held_missing:
        record_data_issue(
            "ERROR",
            "ah_live_quotes",
            f"🚨策略④ 持仓实时行情缺失({len(held_missing)}只)",
            f"TX+Sina+EM三源均未返回持仓有效价格: {','.join(held_missing)}",
            urgent=True,
        )
    elif len(still_missing) >= 2:
        record_data_issue(
            "ERROR",
            "ah_live_quotes",
            f"策略④ 实时行情缺失({len(still_missing)}只)",
            f"TX+Sina+EM均未返回有效价格: {','.join(still_missing[:8])}",
            urgent=True,
        )
    elif len(still_missing) == 1:
        record_data_issue(
            "WARN",
            "ah_live_quotes",
            "策略④ 单只实时行情缺失",
            f"缺失: {still_missing[0]}（回退历史收盘价）",
            urgent=False,
        )
    return quotes


def load_all_ah_datasets(
    use_cache: bool = True,
    priority_codes: Iterable[str] | None = None,
    *,
    sweep_budget_sec: float = 45.0,
) -> dict[str, Any]:
    """Load complete cached/refreshed datasets needed for the 20-stock A-share high-dividend model (held stocks first)."""
    ensure_ah_dirs()
    reset_circuit_breakers()
    bonds = fetch_bond_yields(use_cache=use_cache)
    prio_set = {str(c) for c in (priority_codes or []) if c}
    ordered_specs = sorted(A_DIV_UNIVERSE, key=lambda sp: 0 if sp.code in prio_set else 1)
    spec_by_code = {sp.code: sp for sp in ordered_specs}
    spec_by_sym = {sp.symbol: sp for sp in ordered_specs}

    pre_kl = set(list_failed_item_keys("ah_kline"))
    pre_div = set(list_failed_item_keys("ah_div"))
    pre_fin = set(list_failed_item_keys("ah_fin"))

    assets: dict[str, dict[str, Any]] = {}
    for spec in ordered_specs:
        held_flag = spec.code in prio_set
        assets[spec.code] = {
            "spec": spec,
            "kline": fetch_stock_kline(spec.code, use_cache=use_cache, is_held=held_flag),
            "dividends": fetch_a_dividends(spec.symbol, use_cache=use_cache, is_held=held_flag),
            "financials": fetch_a_financials(spec.symbol, use_cache=use_cache, is_held=held_flag),
        }

    retry_items: list[tuple[str, AssetSpec]] = []
    for c in list_failed_item_keys("ah_kline"):
        if c in spec_by_code and c not in pre_kl:
            retry_items.append(("kline", spec_by_code[c]))
    for s in list_failed_item_keys("ah_div"):
        if s in spec_by_sym and s not in pre_div:
            retry_items.append(("div", spec_by_sym[s]))
    for s in list_failed_item_keys("ah_fin"):
        if s in spec_by_sym and s not in pre_fin:
            retry_items.append(("fin", spec_by_sym[s]))

    if retry_items and sweep_budget_sec > 0:
        retry_items.sort(key=lambda x: 0 if x[1].code in prio_set else 1)
        print(f"Info: [ah] round-2 sweep (<= {sweep_budget_sec:.0f}s) for {len(retry_items)} failed item(s).")
        time.sleep(0.8)
        reset_circuit_breakers()
        t_sw = time.monotonic()
        for kind, sp in retry_items:
            if (time.monotonic() - t_sw) >= sweep_budget_sec:
                break
            held_flag = sp.code in prio_set
            if kind == "kline":
                assets[sp.code]["kline"] = fetch_stock_kline(sp.code, use_cache=True, is_held=held_flag)
            elif kind == "div":
                assets[sp.code]["dividends"] = fetch_a_dividends(sp.symbol, use_cache=True, is_held=held_flag)
            elif kind == "fin":
                assets[sp.code]["financials"] = fetch_a_financials(sp.symbol, use_cache=True, is_held=held_flag)

    return {
        "bonds": bonds,
        "assets": assets,
    }
