"""Data fetching, caching, Sina+Eastmoney fallback, adjustment stitching, and live quotes."""

from __future__ import annotations

import json
import os
import re
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
import requests

from etf_quant.config import (
    DATA_CACHE_DIR,
    DATA_START_DATE,
    ETF_MAP,
    ETF_UNIVERSE,
    NASDAQ_PEER_CODES,
    NT_PROXY_CODES,
    QDII_CODES,
    SP500_PEER_CODES,
    US_PEER_ENTRY_MIN_SAVE_PCT,
    US_PEER_MIN_TURNOVER_RMB,
    US_PEER_NQ_SWITCH_MIN_SAVE_PCT,
    US_PEER_SP_SWITCH_MIN_SAVE_PCT,
    ensure_dirs,
)
from etf_quant.data_health import (
    clear_data_issue,
    is_date_stale,
    list_failed_item_keys,
    record_data_issue,
)

BJT = timezone(timedelta(hours=8))


def _expected_latest_hist_date(now_dt: datetime | None = None) -> str:
    """Most recent Mon-Fri date strictly before today BJT (immune to git checkout mtime reset)."""
    d = (now_dt or datetime.now(BJT)).date() - timedelta(days=1)
    while d.weekday() >= 5:
        d -= timedelta(days=1)
    return d.strftime("%Y-%m-%d")

CHUNK_RANGES: list[tuple[str, str]] = [
    ("2017-01-01", "2018-12-31"),
    ("2018-12-01", "2020-12-31"),
    ("2020-12-01", "2022-12-31"),
    ("2022-12-01", "2024-12-31"),
    ("2024-12-01", "2027-12-31"),
]

HTTP_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
    ),
    "Referer": "https://gu.qq.com/",
}


def _request_with_retry(
    url: str,
    *,
    headers: dict[str, str] | None = None,
    timeout: int = 10,
    retries: int = 2,
    encoding: str | None = None,
) -> requests.Response:
    merged = dict(HTTP_HEADERS)
    if headers:
        merged.update(headers)
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            resp = requests.get(url, headers=merged, timeout=timeout)
            resp.raise_for_status()
            if encoding:
                resp.encoding = encoding
            return resp
        except Exception as exc:
            last_err = exc
            if attempt < retries - 1:
                time.sleep(0.8 * (attempt + 1))
    raise RuntimeError(f"HTTP request failed after {retries} retries: {url}") from last_err


_HOST_RATE_LOCKS: dict[str, threading.Lock] = {}
_HOST_RATE_LAST: dict[str, float] = {}
_HOST_RATE_META_LOCK = threading.Lock()


def _throttle_host(host: str, min_interval: float) -> None:
    """Thread-safe minimum spacing between outbound requests to the same host."""
    if min_interval <= 0:
        return
    with _HOST_RATE_META_LOCK:
        lk = _HOST_RATE_LOCKS.setdefault(host, threading.Lock())
    with lk:
        now = time.monotonic()
        wait = (_HOST_RATE_LAST.get(host, 0.0) + min_interval) - now
        if wait > 0:
            time.sleep(wait)
        _HOST_RATE_LAST[host] = time.monotonic()


def _fetch_tencent_kline_chunk(
    code: str, start_date: str, end_date: str, adj: str, *, retries: int = 2
) -> pd.DataFrame:
    """Fetch one chunk from Tencent fqkline API.

    Note: Tencent array format is [date, open, close, high, low, volume].
    """
    _throttle_host("tx_kline", 0.12)
    url = (
        f"https://web.ifzq.gtimg.cn/appstock/app/fqkline/get"
        f"?param={code},day,{start_date},{end_date},800,{adj}"
    )
    payload = _request_with_retry(url, timeout=8, retries=retries).json()
    node = payload.get("data", {}).get(code, {})
    key = f"{adj}day" if adj else "day"
    rows = node.get(key) or node.get("day") or []
    if not rows:
        return pd.DataFrame(columns=["date", "open", "close", "high", "low", "volume"])
    parsed = []
    for r in rows:
        if len(r) < 6:
            continue
        parsed.append(
            {
                "date": str(r[0])[:10],
                "open": float(r[1]),
                "close": float(r[2]),
                "high": float(r[3]),
                "low": float(r[4]),
                "volume": float(r[5]),
            }
        )
    df = pd.DataFrame(parsed)
    if not df.empty:
        df = df.drop_duplicates(subset=["date"]).sort_values("date").reset_index(drop=True)
    return df


def _stitch_chunks(chunks: list[pd.DataFrame], adj: str) -> pd.DataFrame:
    """Stitch overlapping chunks, aligning any adjustment seam discontinuities."""
    valid = [c for c in chunks if not c.empty]
    if not valid:
        raise ValueError("No historical K-line chunks returned")

    merged = valid[0].copy()
    for nxt in valid[1:]:
        overlap = pd.merge(
            merged[["date", "close"]],
            nxt[["date", "close"]],
            on="date",
            suffixes=("_prev", "_curr"),
        )
        nxt_adj = nxt.copy()
        if adj == "hfq" and not overlap.empty:
            c_prev = float(overlap.iloc[-1]["close_prev"])
            c_curr = float(overlap.iloc[-1]["close_curr"])
            if np.isfinite(c_prev) and np.isfinite(c_curr) and c_prev > 0 and c_curr > 0:
                ratio = c_prev / c_curr
                if abs(ratio - 1.0) > 1e-4:
                    for col in ("open", "close", "high", "low"):
                        nxt_adj[col] = nxt_adj[col] * ratio
        merged = pd.concat([merged, nxt_adj], ignore_index=True)
        merged = merged.drop_duplicates(subset=["date"], keep="last")

    merged = merged.sort_values("date").reset_index(drop=True)
    return merged


def _fetch_fund_nav_lsjz(symbol: str, page_size: int = 30) -> pd.DataFrame:
    """Backup Source 2 for official daily NAV via Eastmoney api.fund.eastmoney.com/f10/lsjz."""
    _throttle_host("fund_em", 0.08)
    url = (
        f"https://api.fund.eastmoney.com/f10/lsjz"
        f"?fundCode={symbol}&pageIndex=1&pageSize={page_size}"
    )
    payload = _request_with_retry(
        url,
        headers={"Referer": "https://fundf10.eastmoney.com/"},
        timeout=8,
        retries=2,
    ).json()
    items = ((payload.get("Data") or {}).get("LSJZList")) or []
    rows = []
    for item in items:
        dt = str(item.get("FSRQ") or "")[:10]
        if len(dt) != 10 or dt < DATA_START_DATE:
            continue
        dwjz = pd.to_numeric(item.get("DWJZ"), errors="coerce")
        if not (np.isfinite(dwjz) and float(dwjz) > 0.0):
            continue
        jzzzl = pd.to_numeric(item.get("JZZZL"), errors="coerce")
        eq_ret = float(jzzzl) / 100.0 if np.isfinite(jzzzl) else 0.0
        rows.append({"date": dt, "dwjz": float(dwjz), "eq_ret": eq_ret})
    if not rows:
        raise ValueError(f"Empty lsjz NAV response for {symbol}")
    return pd.DataFrame(rows).drop_duplicates(subset=["date"], keep="last").sort_values("date").reset_index(drop=True)


def _is_valid_nav_tail(df: pd.DataFrame | None, cached_last: str = "") -> bool:
    if df is None or df.empty or "dwjz" not in df.columns or "date" not in df.columns:
        return False
    dwjz_last = pd.to_numeric(df["dwjz"].iloc[-1], errors="coerce")
    if not (np.isfinite(dwjz_last) and float(dwjz_last) > 0.0):
        return False
    last_dt = str(df["date"].iloc[-1])[:10]
    if len(last_dt) != 10:
        return False
    if cached_last and last_dt < cached_last:
        return False
    return True


def fetch_fund_nav_history(symbol: str, use_cache: bool = True) -> pd.DataFrame:
    """Fetch complete daily official NAV (DWJZ + equity_ret) with pingzhongdata -> lsjz failover."""
    ensure_dirs()
    cache_path = DATA_CACHE_DIR / f"nav_{symbol}.csv"
    cached_df: pd.DataFrame | None = None
    expected_dt = _expected_latest_hist_date()
    if use_cache and cache_path.exists():
        tmp = safe_read_csv(cache_path)
        if tmp is not None and "eq_ret" in tmp.columns:
            tmp["date"] = tmp["date"].astype(str).str[:10]
            cached_df = tmp
            if str(cached_df["date"].iloc[-1])[:10] >= expected_dt:
                return cached_df

    cached_last = str(cached_df["date"].iloc[-1])[:10] if (cached_df is not None and not cached_df.empty) else ""
    errors: list[str] = []

    # Primary: Eastmoney pingzhongdata JS
    try:
        _throttle_host("fund_em", 0.08)
        url = f"https://fund.eastmoney.com/pingzhongdata/{symbol}.js"
        txt = _request_with_retry(
            url,
            headers={"Referer": "https://fundf10.eastmoney.com/"},
            timeout=10,
            retries=2,
        ).text
        match = re.search(r"Data_netWorthTrend\s*=\s*(\[.*?\]);", txt)
        if not match:
            raise ValueError(f"Could not find Data_netWorthTrend for {symbol}")
        arr = json.loads(match.group(1))
        rows = []
        for item in arr:
            dt = datetime.fromtimestamp(item["x"] / 1000.0, BJT).strftime("%Y-%m-%d")
            if dt >= DATA_START_DATE:
                dwjz_v = pd.to_numeric(item.get("y"), errors="coerce")
                if not (np.isfinite(dwjz_v) and float(dwjz_v) > 0.0):
                    continue
                rows.append(
                    {
                        "date": dt,
                        "dwjz": float(dwjz_v),
                        "eq_ret": float(item.get("equityReturn") or 0.0) / 100.0,
                    }
                )
        df = pd.DataFrame(rows).drop_duplicates(subset=["date"]).sort_values("date").reset_index(drop=True)
        if not _is_valid_nav_tail(df, cached_last):
            raise ValueError(f"Invalid pingzhongdata NAV tail for {symbol}")
        atomic_to_csv(df, cache_path)
        clear_data_issue("etf_nav", symbol)
        return df
    except Exception as exc:
        errors.append(f"pingzhongdata:{str(exc)[:80]}")

    # Backup Source 2: Eastmoney api.fund.eastmoney.com/f10/lsjz
    try:
        tail_df = _fetch_fund_nav_lsjz(symbol, page_size=30)
        if cached_df is not None and not cached_df.empty:
            comb = pd.concat([cached_df, tail_df], ignore_index=True)
            comb["date"] = comb["date"].astype(str).str[:10]
            comb = comb.drop_duplicates(subset=["date"], keep="last").sort_values("date").reset_index(drop=True)
        else:
            comb = tail_df
        if not _is_valid_nav_tail(comb, cached_last):
            raise ValueError(f"Invalid lsjz NAV tail for {symbol}")
        atomic_to_csv(comb, cache_path)
        clear_data_issue("etf_nav", symbol)
        print(f"Info: NAV for {symbol} fetched via backup lsjz API.")
        return comb
    except Exception as exc:
        errors.append(f"lsjz:{str(exc)[:80]}")

    err_txt = "; ".join(errors)
    if cached_df is not None:
        print(f"Warning: NAV refresh failed for {symbol}, falling back to cached CSV: {err_txt}")
        last_dt = str(cached_df["date"].iloc[-1])[:10]
        stale = is_date_stale(last_dt, expected_dt, max_lag_days=3)
        record_data_issue(
            "ERROR" if stale else "WARN",
            "etf_nav",
            "ETF 净值更新失败" + ("（缓存已陈旧）" if stale else ""),
            f"{symbol} 净值双源刷新失败({err_txt[:100]})；已回退缓存({last_dt})",
            urgent=stale,
            item_key=symbol,
        )
        return cached_df
    raise RuntimeError(f"NAV fetch failed for {symbol}: {err_txt}")


def _fetch_sina_plus_eastmoney_history(code: str, symbol: str | None = None) -> pd.DataFrame:
    """Fetch raw OHLCV from Sina CN_MarketData and adjust using Eastmoney NAV equityReturn."""
    sym = symbol or ETF_MAP[code].symbol
    url = (
        f"https://money.finance.sina.com.cn/quotes_service/api/json_v2.php/"
        f"CN_MarketData.getKLineData?symbol={code}&scale=240&ma=no&datalen=2650"
    )
    arr = _request_with_retry(
        url,
        headers={"Referer": "https://finance.sina.com.cn"},
        timeout=10,
        retries=2,
    ).json()
    if not isinstance(arr, list) or not arr:
        raise ValueError(f"Empty Sina K-line data for {code}")

    kdf = pd.DataFrame(arr)[["day", "open", "close", "high", "low", "volume"]].rename(
        columns={"day": "date"}
    )
    for col in ("open", "close", "high", "low", "volume"):
        kdf[col] = kdf[col].astype(float)
    # Normalize Sina shares -> lots (100 shares) to match Tencent convention
    kdf["volume"] = kdf["volume"] / 100.0
    kdf = kdf[kdf["date"] >= DATA_START_DATE].drop_duplicates(subset=["date"]).sort_values("date").reset_index(drop=True)

    ndf = fetch_fund_nav_history(sym, use_cache=True).copy()
    ndf["cum"] = (1.0 + ndf["eq_ret"].fillna(0.0)).cumprod()
    ndf["adj_factor"] = ndf["cum"] / ndf["dwjz"].clip(lower=1e-6)

    merged = kdf.merge(ndf[["date", "dwjz", "adj_factor"]], on="date", how="left")
    merged["adj_factor"] = merged["adj_factor"].ffill().bfill()
    merged["dwjz"] = merged["dwjz"].ffill().bfill()

    # Guard 1-day ETF split timing difference between exchange price and DWJZ
    ratio_pd = merged["close"] / merged["dwjz"].clip(lower=1e-6)
    bad_split = (ratio_pd > 1.8) | (ratio_pd < 0.55)
    if bad_split.any():
        merged.loc[bad_split, "adj_factor"] = merged["adj_factor"].shift(1).bfill().loc[bad_split]

    out = pd.DataFrame(
        {
            "date": merged["date"],
            "raw_open": merged["open"],
            "raw_close": merged["close"],
            "raw_high": merged["high"],
            "raw_low": merged["low"],
            "volume": merged["volume"],
            "open": merged["open"] * merged["adj_factor"],
            "close": merged["close"] * merged["adj_factor"],
            "high": merged["high"] * merged["adj_factor"],
            "low": merged["low"] * merged["adj_factor"],
        }
    )
    return out


_ATOMIC_REPLACE_LOCK = threading.Lock()
_ETF_CB_LOCK = threading.Lock()
_ETF_CB_FAILS: dict[str, int] = {}
_ETF_CB_UNTIL: dict[str, float] = {}
_ETF_CB_THRESHOLD = 3
_ETF_CB_COOLDOWN_SEC = 45.0


def reset_etf_circuit_breakers() -> None:
    """Clear ETF kline per-source circuit breaker counters and cooldowns."""
    with _ETF_CB_LOCK:
        _ETF_CB_FAILS.clear()
        _ETF_CB_UNTIL.clear()


def _etf_cb_open(host: str) -> bool:
    with _ETF_CB_LOCK:
        if _ETF_CB_FAILS.get(host, 0) < _ETF_CB_THRESHOLD:
            return False
        cd = _ETF_CB_UNTIL.get(host, 0.0)
        if cd > 0.0 and time.time() >= cd:
            _ETF_CB_FAILS[host] = 0
            _ETF_CB_UNTIL.pop(host, None)
            return False
        return True


def _etf_cb_ok(host: str) -> None:
    with _ETF_CB_LOCK:
        _ETF_CB_FAILS[host] = 0
        _ETF_CB_UNTIL.pop(host, None)


def _etf_cb_fail(host: str) -> None:
    with _ETF_CB_LOCK:
        cnt = _ETF_CB_FAILS.get(host, 0) + 1
        _ETF_CB_FAILS[host] = cnt
        if cnt == _ETF_CB_THRESHOLD:
            _ETF_CB_UNTIL[host] = time.time() + _ETF_CB_COOLDOWN_SEC
            print(f"Warning: [etf] circuit breaker OPENED for '{host}' after {_ETF_CB_THRESHOLD} failures (cooldown {_ETF_CB_COOLDOWN_SEC:.0f}s).")


def atomic_to_csv(df: pd.DataFrame, path: Path) -> None:
    """Atomically write DataFrame to CSV via thread/pid-unique temp file + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        df.to_csv(tmp_path, index=False)
        with _ATOMIC_REPLACE_LOCK:
            for attempt in range(3):
                try:
                    os.replace(tmp_path, path)
                    return
                except PermissionError:
                    if attempt == 2:
                        raise
                    time.sleep(0.02)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def safe_read_csv(path: Path) -> pd.DataFrame | None:
    """Read a local CSV cache safely, returning None on missing, 0-byte, or corrupted files."""
    if not path.exists():
        return None
    try:
        if path.stat().st_size <= 0:
            return None
        df = pd.read_csv(path)
        if df.empty:
            return None
        if "date" in df.columns:
            tail_d = str(df["date"].iloc[-1])[:10]
            if not re.match(r"^\d{4}-\d{2}-\d{2}$", tail_d):
                print(f"Warning: ignoring cache CSV with invalid tail date {path.name}: {tail_d!r}")
                return None
        return df
    except Exception as exc:
        print(f"Warning: ignoring corrupted/unreadable cache CSV {path.name}: {exc}")
        return None


def _is_valid_kline_tail(df: pd.DataFrame | None) -> bool:
    """Reject empty/NaN/zero/negative kline tails before overwriting local cache."""
    if df is None or df.empty:
        return False
    last = df.iloc[-1]
    if "close" in df.columns:
        c = pd.to_numeric(last["close"], errors="coerce")
        if not (np.isfinite(c) and float(c) > 0.0):
            return False
    if "raw_close" in df.columns:
        rc = pd.to_numeric(last["raw_close"], errors="coerce")
        if not (np.isfinite(rc) and float(rc) > 0.0):
            return False
    return True


def fetch_eastmoney_realtime_quotes(codes: Iterable[str]) -> dict[str, dict]:
    """Third independent live quote source via Eastmoney push2 stock/get (A-shares & ETFs)."""
    quotes: dict[str, dict] = {}
    for code in codes:
        c = str(code).strip().lower()
        try:
            secid = _code_to_em_secid(c)
        except Exception:
            continue
        try:
            _throttle_host("em_quote", 0.08)
            url = (
                "https://push2.eastmoney.com/api/qt/stock/get"
                f"?secid={secid}&fltt=2&fields=f43,f44,f45,f46,f47,f48,f51,f52,f57,f58,f60,f86,f170"
            )
            payload = _request_with_retry(
                url,
                headers={"Referer": "https://quote.eastmoney.com/"},
                timeout=8,
                retries=2,
            ).json()
            d = payload.get("data") or {}
            px = float(d.get("f43") or 0.0)
            if not (np.isfinite(px) and px > 0.0):
                continue
            prev_c = float(d.get("f60") or 0.0)
            open_p = float(d.get("f46") or px)
            high_p = float(d.get("f44") or px)
            low_p = float(d.get("f45") or px)
            vol_lots = float(d.get("f47") or 0.0)
            amt_rmb = float(d.get("f48") or 0.0)
            up_lim = float(d.get("f51") or 0.0)
            dn_lim = float(d.get("f52") or 0.0)
            chg_pct = float(d.get("f170") or (((px / prev_c) - 1.0) * 100.0 if prev_c > 0 else 0.0))
            ts_val = d.get("f86")
            if ts_val:
                dt_obj = datetime.fromtimestamp(int(ts_val), BJT)
                q_date = dt_obj.strftime("%Y-%m-%d")
                ts_raw = dt_obj.strftime("%Y%m%d%H%M%S")
            else:
                q_date = datetime.now(BJT).strftime("%Y-%m-%d")
                ts_raw = datetime.now(BJT).strftime("%Y%m%d%H%M%S")
            last_nav = 0.0
            prem_pct = 0.0
            nav_cache = DATA_CACHE_DIR / f"nav_{c[2:]}.csv"
            if nav_cache.exists() and px > 0:
                try:
                    ndf = pd.read_csv(nav_cache)
                    if not ndf.empty and "dwjz" in ndf.columns:
                        last_nav = float(ndf["dwjz"].iloc[-1])
                        if last_nav > 0:
                            prem_pct = ((px / last_nav) - 1.0) * 100.0
                except Exception:
                    pass
            quotes[c] = {
                "code": c,
                "symbol": str(d.get("f57") or c[2:]),
                "name": str(d.get("f58") or c),
                "price": px,
                "prev_close": prev_c,
                "open": open_p,
                "high": high_p,
                "low": low_p,
                "bid1": px,
                "ask1": px,
                "chg_pct": round(chg_pct, 2),
                "volume": vol_lots,
                "volume_lots": vol_lots,
                "turnover": amt_rmb,
                "turnover_wan": amt_rmb / 10000.0,
                "turnover_rmb": amt_rmb,
                "up_limit": up_lim,
                "down_limit": dn_lim,
                "total_shares": 0.0,
                "premium_pct": round(float(prem_pct), 2),
                "iopv": 0.0,
                "last_nav": last_nav,
                "pe_ttm": np.nan,
                "pb": np.nan,
                "dy_pct": np.nan,
                "mkt_cap_yi": np.nan,
                "quote_ts": ts_raw,
                "quote_date": q_date,
                "source": "eastmoney",
            }
        except Exception as exc:
            print(f"Warning: Eastmoney live quote failed for {c}: {exc}")
    return quotes


def fetch_etf_history(
    code: str,
    use_cache: bool = True,
    refresh_tail: bool = False,
    *,
    is_held: bool = False,
) -> pd.DataFrame:
    """Fetch daily unadjusted + backward-adjusted (hfq) history with incremental tail & 4-source failover.

    Incremental path (cache >= 200 rows and not refresh_tail):
      TX (2 tail chunks) -> Yahoo v8 -> EM push2his -> Sina+NAV
      Held ETFs get a 2nd-chance reversed pass (Yahoo -> Sina+NAV -> EM -> TX).
    Full bootstrap path (no long cache or refresh_tail=True):
      TX chunks -> Sina+NAV -> Yahoo 10y -> EM push2his.
    """
    ensure_dirs()
    cache_path = DATA_CACHE_DIR / f"{code}.csv"
    expected_dt = _expected_latest_hist_date()
    cached_df: pd.DataFrame | None = None

    if use_cache and cache_path.exists() and not refresh_tail:
        tmp = safe_read_csv(cache_path)
        if tmp is not None and "date" in tmp.columns:
            tmp["date"] = tmp["date"].astype(str).str[:10]
            cached_df = tmp
            if str(cached_df["date"].iloc[-1])[:10] >= expected_dt:
                return cached_df

    cached_last = str(cached_df["date"].iloc[-1])[:10] if (cached_df is not None and not cached_df.empty) else ""
    is_incremental = (cached_df is not None) and (len(cached_df) >= 200) and (not refresh_tail) and (len(cached_last) == 10)
    end_s = (datetime.now(BJT).date() + timedelta(days=3)).strftime("%Y-%m-%d")

    def _validate_etf_df(cand_df: pd.DataFrame | None) -> pd.DataFrame | None:
        if cand_df is None or cand_df.empty:
            return None
        out = cand_df.copy()
        out["date"] = out["date"].astype(str).str[:10]
        out = out[out["date"] >= DATA_START_DATE].drop_duplicates(subset=["date"], keep="last").sort_values("date").reset_index(drop=True)
        if out.empty or not _is_valid_kline_tail(out):
            return None
        last_dt = str(out["date"].iloc[-1])[:10]
        if cached_last and last_dt < cached_last:
            return None
        rets = pd.to_numeric(out["close"], errors="coerce").pct_change().dropna()
        if not rets.empty and not rets[(rets > 0.40) | (rets < -0.30)].empty:
            return None
        out["turnover"] = pd.to_numeric(out["raw_close"], errors="coerce") * pd.to_numeric(out["volume"], errors="coerce") * 100.0
        return out

    errors: list[str] = []

    if is_incremental:
        tail_start = (datetime.strptime(cached_last, "%Y-%m-%d").date() - timedelta(days=20)).strftime("%Y-%m-%d")

        _cb_host_map = {"tx": "etf_tx", "sina": "etf_sina", "yf": "etf_yf", "em": "etf_em"}

        def _try_inc_pass(src_seq: tuple[str, ...]) -> pd.DataFrame | None:
            eff_seq = (
                tuple(sorted(src_seq, key=lambda s: 1 if _etf_cb_open(_cb_host_map[s]) else 0))
                if is_held
                else src_seq
            )
            for src in eff_seq:
                cb_host = _cb_host_map[src]
                if (not is_held) and _etf_cb_open(cb_host):
                    errors.append(f"{src.upper()}:circuit_open")
                    continue
                try:
                    if src == "tx":
                        raw_t = _fetch_tencent_kline_chunk(code, tail_start, end_s, "")
                        hfq_t = _fetch_tencent_kline_chunk(code, tail_start, end_s, "hfq")
                        if raw_t.empty or hfq_t.empty:
                            errors.append("TX:empty")
                            continue
                        tail_m = pd.merge(
                            raw_t.rename(
                                columns={
                                    "open": "raw_open",
                                    "close": "raw_close",
                                    "high": "raw_high",
                                    "low": "raw_low",
                                    "volume": "volume",
                                }
                            ),
                            hfq_t[["date", "open", "close", "high", "low"]],
                            on="date",
                            how="inner",
                        )
                        if not _is_valid_kline_tail(tail_m) or str(tail_m["date"].iloc[-1])[:10] < cached_last:
                            errors.append("TX:bad_or_regressed_tail")
                            continue
                        cand = _validate_etf_df(merge_kline_with_hfq_seam(cached_df, tail_m, require_overlap=True))
                        if cand is not None:
                            _etf_cb_ok(cb_host)
                            return cand
                        errors.append("TX:invalid")
                    elif src == "yf":
                        yf_df = fetch_yahoo_stock_kline(code, tail_start, end_s)
                        if not _is_valid_kline_tail(yf_df) or str(yf_df["date"].iloc[-1])[:10] < cached_last:
                            errors.append("YF:bad_or_regressed_tail")
                            continue
                        cand = _validate_etf_df(merge_kline_with_hfq_seam(cached_df, yf_df, require_overlap=True))
                        if cand is not None:
                            _etf_cb_ok(cb_host)
                            print(f"Info: ETF {code} fetched via backup Yahoo Finance API.")
                            return cand
                        errors.append("YF:invalid")
                    elif src == "em":
                        em_df = fetch_eastmoney_stock_kline(code, tail_start, end_s)
                        if not _is_valid_kline_tail(em_df) or str(em_df["date"].iloc[-1])[:10] < cached_last:
                            errors.append("EM:bad_or_regressed_tail")
                            continue
                        cand = _validate_etf_df(merge_kline_with_hfq_seam(cached_df, em_df, require_overlap=True))
                        if cand is not None:
                            _etf_cb_ok(cb_host)
                            print(f"Info: ETF {code} fetched via backup Eastmoney push2his API.")
                            return cand
                        errors.append("EM:invalid")
                    elif src == "sina":
                        s_df = _fetch_sina_plus_eastmoney_history(code)
                        cand = _validate_etf_df(s_df)
                        if cand is not None:
                            _etf_cb_ok(cb_host)
                            print(f"Info: ETF {code} fetched via backup Sina+NAV API.")
                            return cand
                        errors.append("Sina:invalid")
                except Exception as exc:
                    _etf_cb_fail(cb_host)
                    errors.append(f"{src.upper()}:{str(exc)[:70]}")
            return None

        res_df = _try_inc_pass(("tx", "sina", "yf", "em"))
        if res_df is None and is_held:
            time.sleep(0.8)
            res_df = _try_inc_pass(("sina", "yf", "em", "tx"))
            if res_df is not None:
                print(f"Info: [VIP held ETF] {code} recovered via 2nd-chance pass.")
        if res_df is not None:
            atomic_to_csv(res_df, cache_path)
            clear_data_issue("etf_kline", code)
            return res_df
    else:
        for src in ("tx", "sina", "yf", "em"):
            try:
                if src == "tx":
                    unadj_chunks = []
                    hfq_chunks = []
                    for s_date, e_date in CHUNK_RANGES:
                        unadj_chunks.append(_fetch_tencent_kline_chunk(code, s_date, e_date, ""))
                        hfq_chunks.append(_fetch_tencent_kline_chunk(code, s_date, e_date, "hfq"))
                        time.sleep(0.06)
                    df_raw = _stitch_chunks(unadj_chunks, adj="")
                    df_hfq = _stitch_chunks(hfq_chunks, adj="hfq")
                    cand = pd.merge(
                        df_raw.rename(
                            columns={
                                "open": "raw_open",
                                "close": "raw_close",
                                "high": "raw_high",
                                "low": "raw_low",
                                "volume": "volume",
                            }
                        ),
                        df_hfq[["date", "open", "close", "high", "low"]],
                        on="date",
                        how="inner",
                    )
                elif src == "sina":
                    cand = _fetch_sina_plus_eastmoney_history(code)
                elif src == "yf":
                    cand = fetch_yahoo_stock_kline(code, DATA_START_DATE, end_s)
                else:
                    cand = fetch_eastmoney_stock_kline(code, DATA_START_DATE, end_s)
                valid_df = _validate_etf_df(cand)
                if valid_df is not None:
                    if src != "tx":
                        print(f"Info: ETF {code} bootstrapped via backup {src.upper()} API.")
                    atomic_to_csv(valid_df, cache_path)
                    clear_data_issue("etf_kline", code)
                    return valid_df
                errors.append(f"{src.upper()}:invalid")
            except Exception as exc:
                errors.append(f"{src.upper()}:{str(exc)[:70]}")

    err_txt = "; ".join(errors) or "unknown"
    if cached_df is not None:
        print(f"Warning: refresh failed for {code}, falling back to cached CSV: {err_txt}")
        last_dt = str(cached_df["date"].iloc[-1])[:10]
        stale = is_date_stale(last_dt, expected_dt, max_lag_days=3)
        urg = bool(is_held or stale)
        title = (
            "🚨主力持仓ETF日K更新失败"
            if is_held
            else ("ETF 日K线更新失败" + ("（缓存已陈旧）" if stale else ""))
        )
        record_data_issue(
            "ERROR" if urg else "WARN",
            "etf_kline",
            title,
            f"{code} K线四源刷新失败({err_txt[:100]})；已回退缓存({last_dt})",
            urgent=urg,
            item_key=code,
        )
        return cached_df
    raise RuntimeError(f"ETF history fetch failed for {code}: {err_txt}")


def fetch_single_etf_history(
    code: str,
    symbol: str,
    start_date: str = "2019-12-01",
    use_cache: bool = True,
) -> pd.DataFrame:
    """Fetch and cache daily raw + hfq OHLCV history for an arbitrary ETF code."""
    ensure_dirs()
    cache_path = DATA_CACHE_DIR / f"{code}.csv"
    if use_cache and cache_path.exists():
        df = safe_read_csv(cache_path)
        if df is not None and "date" in df.columns:
            mtime = datetime.fromtimestamp(cache_path.stat().st_mtime, BJT)
            if (datetime.now(BJT) - mtime) < timedelta(hours=24):
                return df[df["date"] >= start_date].reset_index(drop=True)

    df = _fetch_sina_plus_eastmoney_history(code, symbol=symbol)
    df = df[df["date"] >= start_date].sort_values("date").reset_index(drop=True)
    rets = df["close"].pct_change().dropna()
    if not rets.empty:
        bad = rets[(rets > 0.40) | (rets < -0.30)]
        if not bad.empty:
            raise ValueError(
                f"Sanity check failed for {code}: suspicious returns at {df.loc[bad.index, 'date'].tolist()}"
            )
    df["turnover"] = df["raw_close"] * df["volume"] * 100.0
    atomic_to_csv(df, cache_path)
    return df


def _fetch_realtime_quotes_sina(target_codes: list[str]) -> dict[str, dict]:
    """Fallback batch real-time quote fetcher via Sina hq.sinajs.cn."""
    url = "https://hq.sinajs.cn/list=" + ",".join(target_codes)
    resp = _request_with_retry(
        url,
        headers={"Referer": "https://finance.sina.com.cn"},
        encoding="gbk",
        timeout=10,
        retries=3,
    )
    quotes: dict[str, dict] = {}
    for line in resp.text.strip().splitlines():
        m = re.match(r"var\s+hq_str_([a-z]{2}\d{6})=\"(.*)\";?", line.strip())
        if not m or not m.group(2):
            continue
        full_code = m.group(1)
        p = m.group(2).split(",")
        if len(p) < 32:
            continue

        def _sf(idx: int, default: float = 0.0) -> float:
            if idx >= len(p):
                return default
            val = p[idx].strip()
            if not val or val == "-":
                return default
            try:
                return float(val)
            except ValueError:
                return default

        price = _sf(3)
        prev_close = _sf(2)
        open_p = _sf(1)
        high_p = _sf(4)
        low_p = _sf(5)
        bid1 = _sf(6) or price
        ask1 = _sf(7) or price
        vol_shares = _sf(8)
        amt_rmb = _sf(9)
        q_date = p[30].strip() if len(p) > 30 else ""
        q_time = p[31].strip() if len(p) > 31 else ""
        ts_raw = (q_date.replace("-", "") + q_time.replace(":", "")) if q_date else ""
        # Estimate up/down limits conservatively (ETF standard 10%)
        up_lim = round(prev_close * 1.10, 3) if prev_close > 0 else 0.0
        dn_lim = round(prev_close * 0.90, 3) if prev_close > 0 else 0.0
        # Derive approximate premium from latest cached fund NAV when available
        last_nav = 0.0
        prem_pct = 0.0
        nav_cache = DATA_CACHE_DIR / f"nav_{full_code[2:]}.csv"
        if nav_cache.exists() and price > 0:
            try:
                ndf = pd.read_csv(nav_cache)
                if not ndf.empty and "dwjz" in ndf.columns:
                    last_nav = float(ndf["dwjz"].iloc[-1])
                    if last_nav > 0:
                        prem_pct = ((price / last_nav) - 1.0) * 100.0
            except Exception:
                pass

        quotes[full_code] = {
            "code": full_code,
            "symbol": full_code[2:],
            "name": p[0].strip(),
            "price": price,
            "prev_close": prev_close,
            "open": open_p,
            "high": high_p,
            "low": low_p,
            "bid1": bid1,
            "ask1": ask1,
            "volume_lots": vol_shares / 100.0,
            "turnover_wan": amt_rmb / 10000.0,
            "turnover_rmb": amt_rmb,
            "up_limit": up_lim,
            "down_limit": dn_lim,
            "total_shares": 0.0,
            "premium_pct": round(float(prem_pct), 2),
            "iopv": 0.0,
            "last_nav": last_nav,
            "quote_ts": ts_raw,
            "quote_date": q_date,
            "source": "sina",
        }
    return quotes


def validate_live_quotes(
    quotes: dict[str, dict],
    required_codes: Iterable[str] | None = None,
) -> None:
    """Sanity-check live quotes before trading; raises ValueError on missing/dirty ticks."""
    req = list(required_codes) if required_codes is not None else [
        "sh510300", "sh513100", "sh513500", "sh518880", "sh511360", "sh515180"
    ]
    for code in req:
        q = quotes.get(code)
        if not q:
            raise ValueError(f"Missing required live quote: {code}")
        px = float(q.get("price", 0.0))
        if not (np.isfinite(px) and px > 0.0):
            raise ValueError(f"Invalid non-positive price for {code}: {px}")
        qd = str(q.get("quote_date", ""))
        if not re.match(r"^\d{4}-\d{2}-\d{2}$", qd):
            raise ValueError(f"Invalid quote_date for {code}: {qd!r}")
        prev = float(q.get("prev_close", 0.0))
        if prev > 0:
            ret = abs(px / prev - 1.0)
            max_move = 0.22 if (code == "sz159915" or code.startswith("sh588")) else 0.15
            if ret > max_move:
                raise ValueError(f"Suspicious daily move for {code}: price={px}, prev={prev} ({ret*100:.1f}%)")


def fetch_realtime_quotes(
    codes: Iterable[str] | None = None,
    *,
    priority_codes: Iterable[str] | None = None,
) -> dict[str, dict]:
    """Fetch batch real-time quotes from Tencent qt.gtimg.cn with Sina fallback."""
    target_codes = list(codes) if codes is not None else [e.code for e in ETF_UNIVERSE]
    quotes: dict[str, dict] = {}
    try:
        url = "https://qt.gtimg.cn/q=" + ",".join(target_codes)
        resp = _request_with_retry(url, encoding="gbk", timeout=10, retries=3)
        for line in resp.text.strip().splitlines():
            if "~" not in line or '=""' in line:
                continue
            m = re.match(r"v_([a-z]{2}\d{6})=\"(.*)\";?", line.strip())
            if not m:
                continue
            full_code = m.group(1)
            p = m.group(2).split("~")
            if len(p) < 49:
                continue

            def _f(idx: int, default: float = 0.0) -> float:
                if idx >= len(p):
                    return default
                val = p[idx].strip()
                if not val or val == "-":
                    return default
                try:
                    return float(val)
                except ValueError:
                    return default

            price = _f(3)
            prev_close = _f(4)
            open_p = _f(5)
            high_p = _f(33)
            low_p = _f(34)
            bid1 = _f(9) or price
            ask1 = _f(19) or price
            vol_lots = _f(6)
            amt_wan = _f(37)
            up_lim = _f(47)
            dn_lim = _f(48)
            total_shares = _f(76) if len(p) > 76 else 0.0
            prem_pct = _f(77, default=np.nan) if len(p) > 77 else np.nan
            iopv = _f(78) if len(p) > 78 else 0.0
            last_nav = _f(81) if len(p) > 81 else 0.0
            ts_raw = p[30].strip() if len(p) > 30 else ""
            quote_date = f"{ts_raw[:4]}-{ts_raw[4:6]}-{ts_raw[6:8]}" if len(ts_raw) >= 8 else ""

            if np.isnan(prem_pct):
                ref_nav = iopv if iopv > 0 else last_nav
                prem_pct = ((price / ref_nav) - 1.0) * 100.0 if (ref_nav > 0 and price > 0) else 0.0

            quotes[full_code] = {
                "code": full_code,
                "symbol": p[2].strip(),
                "name": p[1].strip(),
                "price": price,
                "prev_close": prev_close,
                "open": open_p,
                "high": high_p,
                "low": low_p,
                "bid1": bid1,
                "ask1": ask1,
                "volume_lots": vol_lots,
                "turnover_wan": amt_wan,
                "turnover_rmb": amt_wan * 10000.0,
                "up_limit": up_lim,
                "down_limit": dn_lim,
                "total_shares": total_shares,
                "premium_pct": float(prem_pct),
                "iopv": iopv,
                "last_nav": last_nav,
                "quote_ts": ts_raw,
                "quote_date": quote_date,
                "source": "tencent",
            }
    except Exception as exc:
        print(f"Warning: Tencent realtime quotes failed, falling back to Sina: {exc}")
        quotes = {}

    missing = [c for c in target_codes if c not in quotes or quotes[c].get("price", 0.0) <= 0]
    if missing:
        print(f"Info: Fetching {len(missing)} missing live quote(s) via Sina fallback...")
        try:
            quotes.update(_fetch_realtime_quotes_sina(missing))
        except Exception as exc:
            print(f"Warning: Sina realtime quotes fallback failed: {exc}")
    still_missing = [c for c in target_codes if c not in quotes or quotes[c].get("price", 0.0) <= 0]
    if still_missing:
        print(f"Info: Fetching {len(still_missing)} missing live quote(s) via 3rd-source Eastmoney push2...")
        quotes.update(fetch_eastmoney_realtime_quotes(still_missing))
    final_missing = [c for c in target_codes if c not in quotes or quotes[c].get("price", 0.0) <= 0]
    if final_missing:
        prio_set = {str(c) for c in (priority_codes or []) if c}
        held_miss = [c for c in final_missing if c in prio_set]
        if held_miss:
            record_data_issue(
                "ERROR",
                "etf_live_quotes",
                f"🚨ETF主力持仓实时行情缺失({len(held_miss)}只)",
                f"TX+Sina+EM三源均未返回主力持仓有效价格: {','.join(held_miss)}",
                urgent=True,
            )
        else:
            record_data_issue(
                "WARN",
                "etf_live_quotes",
                f"ETF 实时行情缺失({len(final_missing)}只)",
                f"TX+Sina+EM均未返回有效价格: {','.join(final_missing[:8])}",
                urgent=False,
            )
    return quotes


def _peer_turnover_rmb(row: dict[str, Any]) -> float:
    raw_t = row.get("turnover_rmb")
    if raw_t not in (None, ""):
        try:
            v = float(raw_t)
            if np.isfinite(v):
                return v
        except (TypeError, ValueError):
            pass
    try:
        return float(row.get("turnover_wan") or 0.0) * 1e4
    except (TypeError, ValueError):
        return 0.0


def recommend_us_peer_replacement(
    anchor_code: str,
    peers: list[dict[str, Any]],
    *,
    min_turnover_rmb: float = US_PEER_MIN_TURNOVER_RMB,
    entry_min_save_pct: float = US_PEER_ENTRY_MIN_SAVE_PCT,
    switch_min_save_pct: float | None = None,
) -> dict[str, Any] | None:
    """Return liquidity-gated same-index low-premium ETF replacement recommendation."""
    if not peers:
        return None
    sw_th = (
        float(switch_min_save_pct)
        if switch_min_save_pct is not None
        else (US_PEER_NQ_SWITCH_MIN_SAVE_PCT if anchor_code == "sh513100" else US_PEER_SP_SWITCH_MIN_SAVE_PCT)
    )
    anchor = next((r for r in peers if str(r.get("code", "")) == anchor_code), None)
    if not anchor:
        return None
    try:
        anchor_px = float(anchor.get("price") or 0.0)
        anchor_prem = float(anchor.get("premium_pct"))
    except (TypeError, ValueError):
        return None
    if anchor_px <= 0 or not np.isfinite(anchor_prem):
        return None
    anchor_turn_rmb = _peer_turnover_rmb(anchor)

    eligible: list[tuple[float, dict[str, Any], float]] = []
    blocked_illiquid: list[dict[str, Any]] = []
    for r in peers:
        try:
            px = float(r.get("price") or 0.0)
            prem = float(r.get("premium_pct"))
            up_lim = float(r.get("up_limit") or 0.0)
        except (TypeError, ValueError):
            continue
        if px <= 0 or not np.isfinite(prem) or prem <= -15.0 or prem >= 35.0:
            continue
        if up_lim > 0 and px >= up_lim * 0.995:
            continue
        t_rmb = _peer_turnover_rmb(r)
        if t_rmb < float(min_turnover_rmb):
            if prem < anchor_prem:
                blocked_illiquid.append(
                    {
                        "code": str(r.get("code", "")),
                        "name": str(r.get("name", r.get("code", ""))),
                        "premium_pct": round(prem, 2),
                        "turnover_yi": round(t_rmb / 1e8, 2),
                    }
                )
            continue
        eligible.append((prem, r, t_rmb))

    blocked_illiquid.sort(key=lambda x: x["premium_pct"])
    if eligible:
        eligible.sort(key=lambda x: x[0])
        best_prem, best, best_turn_rmb = eligible[0]
    else:
        best_prem, best, best_turn_rmb = anchor_prem, anchor, anchor_turn_rmb

    best_code = str(best.get("code", anchor_code))
    save_pct = round(anchor_prem - best_prem, 2)
    recommend_replace = (best_code != anchor_code) and (save_pct >= float(entry_min_save_pct))
    return {
        "anchor_code": anchor_code,
        "anchor_name": str(anchor.get("name", anchor_code)),
        "anchor_prem_pct": round(anchor_prem, 2),
        "anchor_turn_yi": round(anchor_turn_rmb / 1e8, 2),
        "best_code": best_code,
        "best_symbol": str(best.get("symbol") or best_code[2:]),
        "best_name": str(best.get("name", best_code)),
        "best_prem_pct": round(best_prem, 2),
        "best_turn_yi": round(best_turn_rmb / 1e8, 2),
        "save_pct": save_pct,
        "recommend_replace": recommend_replace,
        "entry_min_save_pct": float(entry_min_save_pct),
        "switch_min_save_pct": float(sw_th),
        "min_turnover_yi": round(float(min_turnover_rmb) / 1e8, 2),
        "blocked_illiquid": blocked_illiquid,
    }


def fetch_nasdaq_peer_quotes() -> list[dict]:
    """Fetch live quotes for major Nasdaq ETFs sorted ascending by premium_pct."""
    q_map = fetch_realtime_quotes(NASDAQ_PEER_CODES)
    rows = []
    for c in NASDAQ_PEER_CODES:
        if c in q_map:
            row = dict(q_map[c])
            row["liquid_ok"] = bool(_peer_turnover_rmb(row) >= US_PEER_MIN_TURNOVER_RMB)
            rows.append(row)
    rows.sort(key=lambda x: x["premium_pct"])
    return rows


def fetch_sp500_peer_quotes() -> list[dict]:
    """Fetch live quotes for major S&P 500 ETFs sorted ascending by premium_pct."""
    q_map = fetch_realtime_quotes(SP500_PEER_CODES)
    rows = []
    for c in SP500_PEER_CODES:
        if c in q_map:
            row = dict(q_map[c])
            row["liquid_ok"] = bool(_peer_turnover_rmb(row) >= US_PEER_MIN_TURNOVER_RMB)
            rows.append(row)
    rows.sort(key=lambda x: x["premium_pct"])
    return rows


def fetch_us_peer_bundle() -> dict[str, Any]:
    """Fetch Nasdaq + S&P 500 peer quotes in a single batch and compute liquidity-gated recommendations."""
    all_codes = list(NASDAQ_PEER_CODES) + [c for c in SP500_PEER_CODES if c not in NASDAQ_PEER_CODES]
    q_map = fetch_realtime_quotes(all_codes)

    def _collect(codes: list[str]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for c in codes:
            if c in q_map:
                row = dict(q_map[c])
                row["liquid_ok"] = bool(_peer_turnover_rmb(row) >= US_PEER_MIN_TURNOVER_RMB)
                out.append(row)
        out.sort(key=lambda x: float(x.get("premium_pct", 999.0)))
        return out

    nq_rows = _collect(NASDAQ_PEER_CODES)
    sp_rows = _collect(SP500_PEER_CODES)
    recs: dict[str, Any] = {}
    rec_nq = recommend_us_peer_replacement("sh513100", nq_rows)
    if rec_nq:
        recs["sh513100"] = rec_nq
    rec_sp = recommend_us_peer_replacement("sh513500", sp_rows)
    if rec_sp:
        recs["sh513500"] = rec_sp
    return {
        "min_turnover_yi": round(US_PEER_MIN_TURNOVER_RMB / 1e8, 2),
        "peers": nq_rows,
        "sp500_peers": sp_rows,
        "recommendations": recs,
    }


def load_market_panel(
    use_cache: bool = True,
    refresh_tail: bool = False,
    priority_codes: Iterable[str] | None = None,
    *,
    sweep_budget_sec: float = 45.0,
) -> dict[str, pd.DataFrame]:
    """Load aligned historical panel (close, open, high, low, raw_close, turnover, premium) for all ETFs.

    Fetches calendar anchor sh510300 and priority_codes (currently held ETFs) first,
    then runs an optional <=45s round-2 sweep over any newly failed ETF/NAV items (0 cost on healthy days).
    """
    reset_etf_circuit_breakers()
    all_codes = [e.code for e in ETF_UNIVERSE]
    prio_set = {str(c) for c in (priority_codes or []) if c}
    fetch_order = sorted(
        all_codes,
        key=lambda c: 0 if c == "sh510300" else (1 if c in prio_set else 2),
    )
    pre_failed_kl = set(list_failed_item_keys("etf_kline"))
    hist_map: dict[str, pd.DataFrame] = {}
    for code in fetch_order:
        hist_map[code] = fetch_etf_history(
            code,
            use_cache=use_cache,
            refresh_tail=refresh_tail,
            is_held=(code in prio_set),
        )

    t_sw: float | None = None
    newly_failed_kl = [
        c for c in list_failed_item_keys("etf_kline")
        if c in hist_map and c not in pre_failed_kl
    ]
    if newly_failed_kl and sweep_budget_sec > 0:
        newly_failed_kl.sort(key=lambda c: 0 if c == "sh510300" else (1 if c in prio_set else 2))
        print(f"Info: [etf] round-2 sweep (<= {sweep_budget_sec:.0f}s) for {len(newly_failed_kl)} failed ETF(s): {','.join(newly_failed_kl)}")
        time.sleep(0.8)
        reset_etf_circuit_breakers()
        t_sw = time.monotonic()
        for code in newly_failed_kl:
            if (time.monotonic() - t_sw) >= sweep_budget_sec:
                break
            hist_map[code] = fetch_etf_history(
                code,
                use_cache=True,
                refresh_tail=refresh_tail,
                is_held=(code in prio_set),
            )

    cal_dates = pd.Index(hist_map["sh510300"]["date"].unique(), name="date").sort_values()

    fields = ["close", "open", "high", "low", "raw_close", "turnover"]
    panel: dict[str, pd.DataFrame] = {}
    for f in fields:
        mat = pd.DataFrame(index=cal_dates)
        for code in all_codes:
            s = hist_map[code].set_index("date")[f]
            mat[code] = s.reindex(cal_dates)
        panel[f] = mat.ffill().bfill()

    nav_codes = sorted(set(QDII_CODES + NT_PROXY_CODES))
    sym_to_nav_code = {ETF_MAP[c].symbol: c for c in nav_codes}
    pre_failed_nav = set(list_failed_item_keys("etf_nav"))
    prem_df = pd.DataFrame(0.0, index=cal_dates, columns=all_codes)

    def _apply_nav(code_n: str) -> None:
        sym = ETF_MAP[code_n].symbol
        nav_df = fetch_fund_nav_history(sym, use_cache=use_cache)
        nav_s = nav_df.set_index("date")["dwjz"].reindex(cal_dates).ffill()
        raw_c = panel["raw_close"][code_n]
        valid_mask = nav_s > 0
        raw_prem = pd.Series(0.0, index=cal_dates)
        raw_prem.loc[valid_mask] = (raw_c[valid_mask] / nav_s[valid_mask]) - 1.0
        prem_df[code_n] = raw_prem.where(raw_prem.abs() <= 0.35, 0.0)

    for code in nav_codes:
        try:
            _apply_nav(code)
        except Exception:
            pass

    newly_failed_nav_syms = [
        s for s in list_failed_item_keys("etf_nav")
        if s in sym_to_nav_code and s not in pre_failed_nav
    ]
    if newly_failed_nav_syms and sweep_budget_sec > 0:
        if t_sw is None:
            time.sleep(0.8)
            t_sw = time.monotonic()
        for sym in newly_failed_nav_syms:
            if (time.monotonic() - t_sw) >= sweep_budget_sec:
                break
            try:
                _apply_nav(sym_to_nav_code[sym])
            except Exception:
                pass
    panel["premium"] = prem_df.fillna(0.0)
    return panel


def build_live_panel(
    quotes: dict[str, dict],
    use_cache: bool = True,
    priority_codes: Iterable[str] | None = None,
) -> dict[str, pd.DataFrame]:
    """Append today's live real-time snapshot cleanly onto historical backward-adjusted panel."""
    panel = load_market_panel(use_cache=use_cache, refresh_tail=False, priority_codes=priority_codes)
    sample_q = quotes.get("sh510300") or next(iter(quotes.values()))
    live_date = sample_q["quote_date"]
    if not live_date:
        raise ValueError("Real-time quote missing valid quote_date")

    last_hist_date = str(panel["close"].index[-1])
    if live_date < last_hist_date:
        raise ValueError(f"Live date {live_date} is older than history {last_hist_date}")

    all_codes = list(panel["close"].columns)
    if live_date == last_hist_date:
        base_idx = -2 if len(panel["close"].index) >= 2 else -1
        for code in all_codes:
            q = quotes.get(code)
            q_px = float(q.get("price", 0.0)) if q else 0.0
            if not q or not (np.isfinite(q_px) and q_px > 0.0):
                continue
            prev_raw = q["prev_close"] if q["prev_close"] > 0 else float(panel["raw_close"][code].iloc[base_idx])
            prev_hfq = float(panel["close"][code].iloc[base_idx]) if base_idx == -2 else float(panel["close"][code].iloc[-1])
            scale = prev_hfq / prev_raw if prev_raw > 0 else 1.0
            panel["close"].loc[live_date, code] = q_px * scale
            panel["open"].loc[live_date, code] = (q["open"] or q_px) * scale
            panel["high"].loc[live_date, code] = (q["high"] or q_px) * scale
            panel["low"].loc[live_date, code] = (q["low"] or q_px) * scale
            panel["raw_close"].loc[live_date, code] = q_px
            panel["turnover"].loc[live_date, code] = q["turnover_rmb"]
            panel["premium"].loc[live_date, code] = q["premium_pct"] / 100.0
        return panel

    new_rows: dict[str, dict[str, float]] = {k: {} for k in panel}
    for code in all_codes:
        q = quotes.get(code)
        prev_hfq = float(panel["close"][code].iloc[-1])
        prev_raw = float(panel["raw_close"][code].iloc[-1])
        q_px = float(q.get("price", 0.0)) if q else 0.0
        if not q or not (np.isfinite(q_px) and q_px > 0.0):
            for k in panel:
                new_rows[k][code] = float(panel[k][code].iloc[-1])
            continue
        ref_prev = q["prev_close"] if q["prev_close"] > 0 else prev_raw
        scale = prev_hfq / ref_prev if ref_prev > 0 else 1.0
        new_rows["close"][code] = q_px * scale
        new_rows["open"][code] = (q["open"] or q_px) * scale
        new_rows["high"][code] = (q["high"] or q_px) * scale
        new_rows["low"][code] = (q["low"] or q_px) * scale
        new_rows["raw_close"][code] = q_px
        new_rows["turnover"][code] = q["turnover_rmb"]
        new_rows["premium"][code] = q["premium_pct"] / 100.0

    for k, row_dict in new_rows.items():
        row_df = pd.DataFrame([row_dict], index=pd.Index([live_date], name="date"))
        panel[k] = pd.concat([panel[k], row_df])
    return panel


NASDAQ_CHUNK_RANGES: list[tuple[str, str]] = [
    ("2014-01-01", "2016-12-31"),
    ("2016-12-01", "2019-12-31"),
    ("2019-12-01", "2022-12-31"),
    ("2022-12-01", "2025-12-31"),
    ("2025-12-01", "2027-12-31"),
]


def _code_to_em_secid(code: str) -> str:
    c = str(code).strip().lower()
    if c.startswith("sh"):
        return f"1.{c[2:]}"
    if c.startswith("sz"):
        return f"0.{c[2:]}"
    raise ValueError(f"Unsupported A-share code for Eastmoney secid: {code}")


def _fetch_eastmoney_kline_raw(secid: str, start_date: str, end_date: str, fqt: int) -> pd.DataFrame:
    _throttle_host("em_kline", 0.25)
    beg = start_date.replace("-", "")[:8]
    end = end_date.replace("-", "")[:8]
    url = (
        "https://push2his.eastmoney.com/api/qt/stock/kline/get"
        f"?secid={secid}&fields1=f1,f2,f3,f4,f5,f6"
        f"&fields2=f51,f52,f53,f54,f55,f56,f57&klt=101&fqt={fqt}&beg={beg}&end={end}"
    )
    payload = _request_with_retry(
        url,
        headers={"Referer": "https://quote.eastmoney.com/"},
        timeout=8,
        retries=2,
    ).json()
    klines = ((payload.get("data") or {}).get("klines")) or []
    rows = []
    for ln in klines:
        parts = str(ln).split(",")
        if len(parts) < 6:
            continue
        rows.append(
            {
                "date": parts[0][:10],
                "open": float(parts[1]),
                "close": float(parts[2]),
                "high": float(parts[3]),
                "low": float(parts[4]),
                "volume": float(parts[5]),
                "turnover": float(parts[6]) if len(parts) >= 7 and parts[6] else 0.0,
            }
        )
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.drop_duplicates(subset=["date"], keep="last").sort_values("date").reset_index(drop=True)
    return df


def fetch_eastmoney_stock_kline(code: str, start_date: str, end_date: str) -> pd.DataFrame:
    """Backup A-share daily kline fetcher via Eastmoney push2his (raw + hfq + turnover RMB)."""
    secid = _code_to_em_secid(code)
    df_raw = _fetch_eastmoney_kline_raw(secid, start_date, end_date, fqt=0)
    df_hfq = _fetch_eastmoney_kline_raw(secid, start_date, end_date, fqt=2)
    if df_raw.empty or df_hfq.empty:
        raise ValueError(f"Empty Eastmoney K-line for {code} ({start_date}..{end_date})")
    merged = pd.merge(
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
    if "turnover" not in merged.columns or (merged["turnover"] <= 0).all():
        merged["turnover"] = merged["volume"] * 100.0 * merged["raw_close"]
    return merged.drop_duplicates(subset=["date"], keep="last").sort_values("date").reset_index(drop=True)


def merge_kline_with_hfq_seam(
    cached_df: pd.DataFrame | None,
    new_df: pd.DataFrame,
    *,
    require_overlap: bool = False,
    keep_old_on_overlap: bool = True,
) -> pd.DataFrame:
    """Merge new raw+hfq kline tail onto cached_df while preserving hfq continuity at overlap."""
    if new_df is None or new_df.empty:
        return cached_df.copy() if cached_df is not None else pd.DataFrame()
    clean_new = new_df.copy()
    clean_new["date"] = clean_new["date"].astype(str).str[:10]
    clean_new = clean_new.drop_duplicates(subset=["date"], keep="last").sort_values("date").reset_index(drop=True)
    if cached_df is None or cached_df.empty:
        return clean_new

    clean_old = cached_df.copy()
    clean_old["date"] = clean_old["date"].astype(str).str[:10]
    if "close" in clean_old.columns and "close" in clean_new.columns:
        overlap = pd.merge(
            clean_old[["date", "close"]],
            clean_new[["date", "close"]],
            on="date",
            suffixes=("_old", "_new"),
        )
        if overlap.empty:
            if require_overlap:
                raise ValueError("No overlapping date between cached kline and incremental tail; refusing unaligned hfq merge")
        else:
            c_old = float(overlap.iloc[-1]["close_old"])
            c_new = float(overlap.iloc[-1]["close_new"])
            if c_old > 0 and c_new > 0:
                ratio = c_old / c_new
                if abs(ratio - 1.0) > 1e-4:
                    for col in ("open", "close", "high", "low"):
                        if col in clean_new.columns:
                            clean_new[col] = clean_new[col] * ratio

    comb = pd.concat([clean_old, clean_new], ignore_index=True)
    return comb.drop_duplicates(subset=["date"], keep=("first" if keep_old_on_overlap else "last")).sort_values("date").reset_index(drop=True)


def fetch_yahoo_stock_kline(code: str, start_date: str, end_date: str) -> pd.DataFrame:
    """Third independent A-share daily kline backup via Yahoo Finance v8 chart API (raw + adjclose -> hfq)."""
    c = str(code).strip().lower()
    if c.startswith("sh"):
        ysym = f"{c[2:]}.SS"
    elif c.startswith("sz"):
        ysym = f"{c[2:]}.SZ"
    else:
        raise ValueError(f"Unsupported A-share code for Yahoo Finance: {code}")

    _throttle_host("yf_kline", 0.10)
    try:
        span_days = (datetime.strptime(end_date[:10], "%Y-%m-%d").date() - datetime.strptime(start_date[:10], "%Y-%m-%d").date()).days
    except Exception:
        span_days = 1800
    rng = "3mo" if span_days <= 65 else ("5y" if start_date[:10] >= "2022-01-01" else "10y")
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{ysym}?range={rng}&interval=1d"
    payload = _request_with_retry(url, timeout=8, retries=2).json()
    res = ((payload.get("chart") or {}).get("result") or [{}])[0]
    ts_list = res.get("timestamp") or []
    quote = ((res.get("indicators") or {}).get("quote") or [{}])[0]
    adj_list = ((res.get("indicators") or {}).get("adjclose") or [{}])[0].get("adjclose") or []
    opens = quote.get("open") or []
    closes = quote.get("close") or []
    highs = quote.get("high") or []
    lows = quote.get("low") or []
    vols = quote.get("volume") or []

    rows = []
    start_s = start_date[:10]
    end_s = end_date[:10]
    for idx, ts in enumerate(ts_list):
        c_val = closes[idx] if idx < len(closes) else None
        a_val = adj_list[idx] if idx < len(adj_list) else None
        if c_val is None or a_val is None or c_val <= 0 or a_val <= 0:
            continue
        dt = datetime.fromtimestamp(int(ts), timezone.utc).strftime("%Y-%m-%d")
        if dt < start_s or dt > end_s:
            continue
        o_val = float(opens[idx] if (idx < len(opens) and opens[idx] is not None) else c_val)
        h_val = float(highs[idx] if (idx < len(highs) and highs[idx] is not None) else c_val)
        l_val = float(lows[idx] if (idx < len(lows) and lows[idx] is not None) else c_val)
        v_shares = float(vols[idx] if (idx < len(vols) and vols[idx] is not None) else 0.0)
        rc = float(c_val)
        adj_factor = float(a_val) / rc
        rows.append(
            {
                "date": dt,
                "raw_open": o_val,
                "raw_close": rc,
                "raw_high": h_val,
                "raw_low": l_val,
                "volume": v_shares / 100.0,  # normalize shares -> lots (100 shares)
                "open": o_val * adj_factor,
                "close": rc * adj_factor,
                "high": h_val * adj_factor,
                "low": l_val * adj_factor,
                "turnover": rc * v_shares,
            }
        )
    df = pd.DataFrame(rows)
    if df.empty:
        raise ValueError(f"Empty Yahoo Finance K-line for {code} ({start_date}..{end_date})")
    return df.drop_duplicates(subset=["date"], keep="last").sort_values("date").reset_index(drop=True)


def _fetch_yahoo_ixic_tail(range_str: str = "2mo") -> pd.DataFrame:
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/%5EIXIC?range={range_str}&interval=1d"
    payload = _request_with_retry(url, timeout=8, retries=2).json()
    res = ((payload.get("chart") or {}).get("result") or [{}])[0]
    ts_list = res.get("timestamp") or []
    quote = ((res.get("indicators") or {}).get("quote") or [{}])[0]
    opens = quote.get("open") or []
    closes = quote.get("close") or []
    highs = quote.get("high") or []
    lows = quote.get("low") or []
    vols = quote.get("volume") or []
    rows = []
    for idx, ts in enumerate(ts_list):
        c_val = closes[idx] if idx < len(closes) else None
        if c_val is None:
            continue
        dt = datetime.fromtimestamp(int(ts), timezone.utc).strftime("%Y-%m-%d")
        rows.append(
            {
                "date": dt,
                "open": float(opens[idx] if (idx < len(opens) and opens[idx] is not None) else c_val),
                "close": float(c_val),
                "high": float(highs[idx] if (idx < len(highs) and highs[idx] is not None) else c_val),
                "low": float(lows[idx] if (idx < len(lows) and lows[idx] is not None) else c_val),
                "volume": float(vols[idx] if (idx < len(vols) and vols[idx] is not None) else 0.0),
            }
        )
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.drop_duplicates(subset=["date"], keep="last").sort_values("date").reset_index(drop=True)
    return df


def fetch_nasdaq_index_history(
    start_date: str = "2014-01-01",
    use_cache: bool = True,
) -> pd.DataFrame:
    """Fetch Nasdaq Composite Index (us.IXIC) with incremental tail + 3-source failover (TX -> Yahoo -> EM 100.NDX)."""
    ensure_dirs()
    cache_path = DATA_CACHE_DIR / "us_IXIC.csv"
    expected_dt = _expected_latest_hist_date()
    cached_df: pd.DataFrame | None = None
    if cache_path.exists():
        tmp = safe_read_csv(cache_path)
        if tmp is not None and "date" in tmp.columns and str(tmp["date"].iloc[0]) <= "2014-01-10":
            tmp["date"] = tmp["date"].astype(str).str[:10]
            cached_df = tmp
            if use_cache and str(cached_df["date"].iloc[-1])[:10] >= expected_dt:
                return cached_df[cached_df["date"] >= start_date].reset_index(drop=True)

    # Incremental tail path when long cache already exists (avoids re-fetching 2014-2024 chunks)
    if cached_df is not None and len(cached_df) >= 200:
        last_dt_s = str(cached_df["date"].iloc[-1])[:10]
        last_dt = datetime.strptime(last_dt_s, "%Y-%m-%d").date()
        tail_start = (last_dt - timedelta(days=20)).strftime("%Y-%m-%d")
        end_s = (datetime.now(BJT).date() + timedelta(days=3)).strftime("%Y-%m-%d")
        tail_df: pd.DataFrame | None = None
        errors: list[str] = []

        # Source 1: Tencent fqkline us.IXIC
        try:
            t_df = _fetch_tencent_kline_chunk("us.IXIC", tail_start, end_s, "")
            if not t_df.empty and _is_valid_kline_tail(t_df) and str(t_df["date"].iloc[-1])[:10] >= last_dt_s:
                tail_df = t_df
        except Exception as exc:
            errors.append(f"TX:{str(exc)[:80]}")

        # Source 2: Yahoo Finance ^IXIC (US-hosted, exact match to us.IXIC)
        if tail_df is None or tail_df.empty:
            try:
                y_df = _fetch_yahoo_ixic_tail("2mo")
                if not y_df.empty and _is_valid_kline_tail(y_df) and str(y_df["date"].iloc[-1])[:10] >= last_dt_s:
                    tail_df = y_df
                    print("Info: us.IXIC tail fetched via backup Yahoo Finance API.")
            except Exception as exc:
                errors.append(f"Yahoo:{str(exc)[:80]}")

        # Source 3: Eastmoney push2his 100.NDX
        if tail_df is None or tail_df.empty:
            try:
                e_df = _fetch_eastmoney_kline_raw("100.NDX", tail_start, end_s, fqt=0)
                if not e_df.empty and _is_valid_kline_tail(e_df) and str(e_df["date"].iloc[-1])[:10] >= last_dt_s:
                    tail_df = e_df[["date", "open", "close", "high", "low", "volume"]]
            except Exception as exc:
                errors.append(f"EM:{str(exc)[:80]}")

        if tail_df is not None and not tail_df.empty:
            tail_df = tail_df.copy()
            tail_df["date"] = tail_df["date"].astype(str).str[:10]
            comb = pd.concat([cached_df, tail_df], ignore_index=True)
            comb = comb.drop_duplicates(subset=["date"], keep="last").sort_values("date").reset_index(drop=True)
            if _is_valid_kline_tail(comb) and str(comb["date"].iloc[-1])[:10] >= last_dt_s:
                atomic_to_csv(comb, cache_path)
                clear_data_issue("us_ixic", "")
                return comb[comb["date"] >= start_date].reset_index(drop=True)

        # Suppress false alarms on US holidays / 3-day weekends (only warn when genuinely stale)
        stale = is_date_stale(last_dt_s, expected_dt, max_lag_days=3)
        print(f"Warning: refresh failed for us.IXIC across all 3 sources ({'; '.join(errors)}), using cache ({last_dt_s}).")
        if stale:
            record_data_issue(
                "WARN",
                "us_ixic",
                "纳斯达克综指(IXIC)历史更新失败",
                f"TX/Yahoo/EM 均失败({'; '.join(errors)[:120]})；已回退缓存({last_dt_s})",
                urgent=False,
            )
        return cached_df[cached_df["date"] >= start_date].reset_index(drop=True)

    # Full history bootstrap (no usable local cache): TX -> Yahoo(max) -> EM 100.NDX
    errors_full: list[str] = []
    try:
        chunks = [_fetch_tencent_kline_chunk("us.IXIC", s, e, "") for s, e in NASDAQ_CHUNK_RANGES]
        merged = _stitch_chunks(chunks, "")
        merged = merged[merged["date"] >= start_date].reset_index(drop=True)
        if _is_valid_kline_tail(merged):
            atomic_to_csv(merged, cache_path)
            clear_data_issue("us_ixic", "")
            return merged
    except Exception as exc:
        errors_full.append(f"TX:{str(exc)[:80]}")
    try:
        y_full = _fetch_yahoo_ixic_tail("max")
        if not y_full.empty:
            merged = y_full[y_full["date"] >= start_date].reset_index(drop=True)
            if _is_valid_kline_tail(merged):
                atomic_to_csv(merged, cache_path)
                clear_data_issue("us_ixic", "")
                print("Info: us.IXIC bootstrapped via backup Yahoo Finance API.")
                return merged
    except Exception as exc:
        errors_full.append(f"Yahoo:{str(exc)[:80]}")
    try:
        end_s = (datetime.now(BJT).date() + timedelta(days=3)).strftime("%Y-%m-%d")
        e_full = _fetch_eastmoney_kline_raw("100.NDX", start_date, end_s, fqt=0)
        if not e_full.empty:
            merged = e_full[["date", "open", "close", "high", "low", "volume"]]
            merged = merged[merged["date"] >= start_date].reset_index(drop=True)
            if _is_valid_kline_tail(merged):
                atomic_to_csv(merged, cache_path)
                clear_data_issue("us_ixic", "")
                return merged
    except Exception as exc:
        errors_full.append(f"EM:{str(exc)[:80]}")
    err_full = "; ".join(errors_full) or "unknown"
    if cached_df is not None:
        last_dt_s = str(cached_df["date"].iloc[-1])[:10]
        if is_date_stale(last_dt_s, expected_dt, max_lag_days=3):
            record_data_issue(
                "WARN",
                "us_ixic",
                "纳斯达克综指(IXIC)历史更新失败",
                f"us.IXIC 全量刷新失败({err_full[:100]})；已回退缓存({last_dt_s})",
                urgent=False,
            )
        return cached_df[cached_df["date"] >= start_date].reset_index(drop=True)
    raise RuntimeError(f"us.IXIC bootstrap failed: {err_full}")


def align_benchmark_nav(
    bench_df: pd.DataFrame,
    target_dates: pd.Index | list[str],
    date_col: str = "date",
    price_col: str = "close",
) -> list[float]:
    """Align benchmark index closes onto A-share trading dates via ffill and normalize to 1.0."""
    target_idx = pd.Index([str(d)[:10] for d in target_dates])
    if len(target_idx) == 0:
        return []
    s = (
        pd.Series(
            bench_df[price_col].astype(float).values,
            index=pd.Index(bench_df[date_col].astype(str).str[:10]),
        )
        .groupby(level=0)
        .last()
        .sort_index()
    )
    union = s.index.union(target_idx).sort_values()
    aligned = s.reindex(union).ffill().reindex(target_idx).bfill()
    base = float(aligned.iloc[0]) if float(aligned.iloc[0]) > 0 else 1.0
    return (aligned / base).round(6).tolist()
