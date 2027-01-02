"""Data fetcher & cache manager for Strategy 6 (HS300 dynamic 20-stock high-dividend pool).

Zero extra mandatory dependencies (pure requests + pandas + numpy, compatible with
GitHub Actions ubuntu-latest Python 3.11 without xlrd/openpyxl).

Fast daily path (normal trading days):
  - Fetches ONLY the 20 active pool stocks (~3-5s total).
  - Reuses shared China 10Y bond yields from data/cache/ah/bond_yields.csv.
  - Uses explicit date-metadata freshness (data/cache/hs300_div/fund_meta.json)
    with 7-day weekday staggering + 12-day hard cap + 2-fail per-host circuit breaker.
  - Overlays live Tencent qt.gtimg.cn quotes (bid1/ask1/price/turnover) with Sina fallback.

Semi-annual reset path (first trading day of Jan & May):
  - Multi-source HS300 constituent refresh:
      1. EastMoney CSI 300 constituent API (datacenter-web / push2)
      2. Official CSI 000300cons.xls (ONLY if optional xlrd is installed)
      3. Local cached data/cache/hs300_div/hs300_constituents.json fallback
  - Stage 1 fast batch pre-filter via Tencent quotes (300 stocks -> ~100 candidates).
  - Stage 2 bounded parallel fetch (max_workers=4, time budget guard) with multi-source
    failover (EM datacenter -> EM F10 -> Sina -> Yahoo -> local cache).
"""

from __future__ import annotations

import json
import os
import re
import shutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
import requests

from etf_quant.ah_data_fetcher import (
    AH_CACHE_DIR,
    AssetSpec,
    EM_HEADERS,
    SINA_HEADERS,
    TX_HEADERS,
    _expected_prev_biz_date,
    _fetch_a_dividends_sina,
    _fetch_a_dividends_yahoo,
    _fetch_a_financials_em_f10,
    _fetch_a_financials_sina,
    _safe_float,
    fetch_bond_yields,
    reset_circuit_breakers as reset_ah_circuit_breakers,
)
from etf_quant.config import DATA_CACHE_DIR, PAPER_DIR, ensure_dirs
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
from etf_quant.data_health import clear_data_issue, list_failed_item_keys, record_data_issue

BJT = timezone(timedelta(hours=8))

HS300_DIV_CACHE_DIR = DATA_CACHE_DIR / "hs300_div"
HS300_CONSTITUENTS_PATH = HS300_DIV_CACHE_DIR / "hs300_constituents.json"
HS300_STOCK_META_PATH = HS300_DIV_CACHE_DIR / "hs300_stock_meta.json"
HS300_FUND_META_PATH = HS300_DIV_CACHE_DIR / "fund_meta.json"
HS300_POOL_STATE_PATH = PAPER_DIR / "hs300_div_pool.json"

HS300_CHUNK_RANGES: list[tuple[str, str]] = [
    ("2017-01-01", "2018-12-31"),
    ("2018-12-01", "2020-12-31"),
    ("2020-12-01", "2022-12-31"),
    ("2022-12-01", "2024-12-31"),
    ("2024-12-01", "2027-12-31"),
]

# Cold new candidates only need 5+ years (>1,400 trading days vs 756d 3y requirement), saving 40% TX calls
HS300_COLD_CHUNK_RANGES: list[tuple[str, str]] = [
    ("2021-01-01", "2022-12-31"),
    ("2022-12-01", "2024-12-31"),
    ("2024-12-01", "2027-12-31"),
]

# In-memory cache for fast _etf_name lookups
_META_MEM_CACHE: dict[str, dict[str, Any]] | None = None

# Thread-safe per-host circuit breakers with half-open cooldown recovery
_CB_THRESHOLD = 3
_NON_KLINE_COOLDOWN_SEC = 60.0
_KLINE_CB_THRESHOLD = 3
_KLINE_COOLDOWN_SEC = 45.0
_CB_LOCK = threading.Lock()
_HOST_FAILS: dict[str, int] = {}
_HOST_COOLDOWN_UNTIL: dict[str, float] = {}


def _stable_stagger_bucket(symbol: str) -> int:
    """Deterministic Mon-Fri stagger bucket independent of pool fetch order."""
    s = str(symbol).strip()
    if s.isdigit():
        return int(s) % 5
    return sum(ord(ch) for ch in s) % 5


def _is_valid_ashare_constituent_symbol(sym: str, market: Any = None) -> bool:
    """Validate 6-digit A-share stock symbol and exclude known index codes."""
    s = str(sym or "").strip().zfill(6)
    if not re.match(r"^\d{6}$", s):
        return False
    if s == "000300" or s.startswith(("399", "899", "930", "931", "932")):
        return False
    # Eastmoney market code 1 = Shanghai; 000xxx on SH are indices (e.g. sh000001/sh000300),
    # whereas 000xxx on SZ (market 0) are real stocks (e.g. sz000001 平安银行).
    if market is not None and str(market).strip() == "1" and s.startswith("000"):
        return False
    return True


def reset_hs300_circuit_breakers() -> None:
    with _CB_LOCK:
        _HOST_FAILS.clear()
        _HOST_COOLDOWN_UNTIL.clear()
    reset_ah_circuit_breakers()


_JSON_REPLACE_LOCK = threading.Lock()


def _atomic_write_json(path: Path, data: Any, *, sort_keys: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        tmp_path.write_text(json.dumps(data, ensure_ascii=False, indent=2, sort_keys=sort_keys), encoding="utf-8")
        with _JSON_REPLACE_LOCK:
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


def _cb_open(host: str, threshold: int | None = None) -> bool:
    lim = _CB_THRESHOLD if threshold is None else threshold
    with _CB_LOCK:
        fails = _HOST_FAILS.get(host, 0)
        if fails < lim:
            return False
        cd = _HOST_COOLDOWN_UNTIL.get(host, 0.0)
        if cd > 0.0 and time.time() >= cd:
            # Half-open recovery: allow retry after cooldown expires
            _HOST_FAILS[host] = 0
            _HOST_COOLDOWN_UNTIL.pop(host, None)
            return False
        return True


def _kline_cb_open(host: str) -> bool:
    return _cb_open(host, threshold=_KLINE_CB_THRESHOLD)


def _cb_ok(host: str) -> None:
    with _CB_LOCK:
        _HOST_FAILS[host] = 0
        _HOST_COOLDOWN_UNTIL.pop(host, None)


def _cb_fail(host: str, *, is_kline: bool = False) -> None:
    lim = _KLINE_CB_THRESHOLD if is_kline else _CB_THRESHOLD
    cd_sec = _KLINE_COOLDOWN_SEC if is_kline else _NON_KLINE_COOLDOWN_SEC
    with _CB_LOCK:
        cnt = _HOST_FAILS.get(host, 0) + 1
        _HOST_FAILS[host] = cnt
        if cnt == lim:
            _HOST_COOLDOWN_UNTIL[host] = time.time() + cd_sec
            print(f"Warning: [hs300_div] circuit breaker OPENED for '{host}' after {lim} failures (cooldown {cd_sec:.0f}s).")


def ensure_hs300_dirs() -> None:
    ensure_dirs()
    HS300_DIV_CACHE_DIR.mkdir(parents=True, exist_ok=True)


def symbol_to_code(symbol: str) -> str:
    sym = str(symbol).strip().zfill(6)
    return ("sh" if sym.startswith(("5", "6", "9")) else "sz") + sym


def normalize_kline_turnover(kl: pd.DataFrame) -> pd.DataFrame:
    """Ensure kline turnover is in RMB yuan (Tencent fqkline sometimes stores shares/lots or small scale)."""
    if kl is None or kl.empty or "raw_close" not in kl.columns:
        return kl
    out = kl.copy()
    if "turnover" not in out.columns:
        if "volume" in out.columns:
            out["turnover"] = pd.to_numeric(out["volume"], errors="coerce").fillna(0.0) * 100.0 * pd.to_numeric(out["raw_close"], errors="coerce").fillna(0.0)
        else:
            out["turnover"] = 0.0
        return out
    t_vals = pd.to_numeric(out["turnover"], errors="coerce").fillna(0.0)
    v_vals = pd.to_numeric(out["volume"], errors="coerce").fillna(0.0) if "volume" in out.columns else pd.Series(0.0, index=out.index)
    rc = pd.to_numeric(out["raw_close"], errors="coerce").fillna(0.0)
    valid = (t_vals > 0) & (v_vals > 0) & (rc > 0)
    if valid.any():
        ratio = float(np.median((t_vals[valid] / (v_vals[valid] * rc[valid])).to_numpy(dtype=float)))
        # Tencent A-share daily volume is in lots (100 shares): true turnover ~= vol * 100 * price
        if 0.05 <= ratio <= 5.0:
            out["turnover"] = t_vals * 100.0
        elif ratio < 0.05:
            out["turnover"] = v_vals * 100.0 * rc
    else:
        out["turnover"] = t_vals
    return out


def load_hs300_stock_meta(force_reload: bool = False) -> dict[str, dict[str, Any]]:
    global _META_MEM_CACHE
    if _META_MEM_CACHE is not None and not force_reload:
        return _META_MEM_CACHE
    if not HS300_STOCK_META_PATH.exists():
        _META_MEM_CACHE = {}
        return _META_MEM_CACHE
    try:
        raw = json.loads(HS300_STOCK_META_PATH.read_text(encoding="utf-8"))
        _META_MEM_CACHE = raw if isinstance(raw, dict) else {}
    except Exception:
        _META_MEM_CACHE = {}
    return _META_MEM_CACHE


def save_hs300_stock_meta(meta: dict[str, dict[str, Any]]) -> None:
    global _META_MEM_CACHE
    ensure_hs300_dirs()
    _atomic_write_json(HS300_STOCK_META_PATH, meta, sort_keys=True)
    _META_MEM_CACHE = dict(meta)


def lookup_hs300_stock_name(code: str) -> str | None:
    if not code or len(code) < 8:
        return None
    sym = code[2:]
    meta = load_hs300_stock_meta()
    info = meta.get(sym)
    if info and info.get("name"):
        return str(info["name"])
    # Fallback to pool file names
    if HS300_POOL_STATE_PATH.exists():
        try:
            pdata = json.loads(HS300_POOL_STATE_PATH.read_text(encoding="utf-8"))
            for sp in pdata.get("pool") or []:
                if sp.get("code") == code and sp.get("name"):
                    return str(sp["name"])
        except Exception:
            pass
    return None


def load_active_pool_specs() -> tuple[list[AssetSpec], str, str]:
    """Return (pool_specs, last_reset_tag, last_reset_date) from paper_trading/hs300_div_pool.json."""
    if not HS300_POOL_STATE_PATH.exists():
        return [], "", ""
    raw = json.loads(HS300_POOL_STATE_PATH.read_text(encoding="utf-8"))
    specs: list[AssetSpec] = []
    for item in raw.get("pool") or []:
        specs.append(
            AssetSpec(
                code=str(item["code"]),
                symbol=str(item["symbol"]),
                name=str(item["name"]),
                pool="HS300_DIV",
                sector=str(item.get("sector") or "其他"),
                is_bank=bool(item.get("is_bank", False)),
            )
        )
    return specs, str(raw.get("last_reset_tag") or ""), str(raw.get("last_reset_date") or "")


def save_active_pool_specs(
    specs: list[AssetSpec],
    reset_tag: str,
    reset_date: str,
    *,
    source: str = "live",
    note: str = "",
) -> None:
    ensure_hs300_dirs()
    payload = {
        "last_reset_tag": reset_tag,
        "last_reset_date": reset_date,
        "updated_at_bjt": datetime.now(BJT).strftime("%Y-%m-%d %H:%M:%S"),
        "source": source,
        "pool_size": len(specs),
        "note": note,
        "pool": [
            {
                "code": s.code,
                "symbol": s.symbol,
                "name": s.name,
                "sector": s.sector,
                "is_bank": bool(s.is_bank),
            }
            for s in specs
        ],
    }
    _atomic_write_json(HS300_POOL_STATE_PATH, payload)


_FUND_META_LOCK = threading.RLock()


def _load_fund_meta() -> dict[str, str]:
    with _FUND_META_LOCK:
        if not HS300_FUND_META_PATH.exists():
            return {}
        try:
            data = json.loads(HS300_FUND_META_PATH.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}


def _save_fund_meta_batch(updates: dict[str, str]) -> None:
    if not updates:
        return
    ensure_hs300_dirs()
    with _FUND_META_LOCK:
        meta = _load_fund_meta()
        meta.update(updates)
        tmp_path = HS300_FUND_META_PATH.with_name(
            f".{HS300_FUND_META_PATH.name}.{os.getpid()}.{threading.get_ident()}.tmp"
        )
        tmp_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
        os.replace(tmp_path, HS300_FUND_META_PATH)


def _save_fund_meta(key: str, date_str: str | None = None) -> None:
    _save_fund_meta_batch({key: date_str or datetime.now(BJT).strftime("%Y-%m-%d")})


def _is_fund_cache_fresh(
    key: str,
    max_age_days: int = 7,
    *,
    stagger_bucket: int | None = None,
    today: date | None = None,
) -> bool:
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
    if age_days >= max_age_days + 5:
        return False
    if stagger_bucket is not None and today_dt.weekday() != stagger_bucket:
        return True
    return False


def _seed_from_ah_cache_if_missing(filename: str) -> Path:
    """Copy existing AH cache file into HS300 cache dir if missing locally or older than AH."""
    dst = HS300_DIV_CACHE_DIR / filename
    src = AH_CACHE_DIR / filename
    src_valid = src.exists() and src.stat().st_size > 20
    dst_valid = dst.exists() and dst.stat().st_size > 20
    if dst_valid:
        if src_valid:
            try:
                if src.stat().st_mtime > dst.stat().st_mtime + 1.0:
                    shutil.copy2(src, dst)
            except Exception:
                pass
        return dst
    if src_valid:
        try:
            shutil.copy2(src, dst)
        except Exception:
            return src
    return dst


def _fetch_hs300_constituents_sina(cached_sec: dict[str, str]) -> list[dict[str, Any]]:
    """Source 3 (zero xlrd, non-Eastmoney): Sina Finance vII_NewestComponent paginated HTML table."""
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    max_page = 9
    for page in range(1, 10):
        if page > max_page:
            break
        url = (
            "https://vip.stock.finance.sina.com.cn/corp/go.php/vII_NewestComponent/indexid/000300.phtml"
            if page == 1
            else f"https://vip.stock.finance.sina.com.cn/corp/go.php/vII_NewestComponent/indexid/000300.phtml?page={page}"
        )
        r = requests.get(url, headers=SINA_HEADERS, timeout=12)
        r.raise_for_status()
        r.encoding = "gbk"
        if page == 1:
            pnums = [int(x) for x in re.findall(r"page=(\d+)", r.text) if x.isdigit()]
            if pnums:
                max_page = min(12, max(pnums))
        m = re.search(r'id="NewStockTable".*?</table>', r.text, re.S)
        if not m:
            break
        added = 0
        for tr in re.findall(r"<tr[^>]*>(.*?)</tr>", m.group(0), re.S):
            tds = [re.sub(r"<[^>]+>", "", x).strip() for x in re.findall(r"<t[dh][^>]*>(.*?)</t[dh]>", tr, re.S)]
            if len(tds) < 2:
                continue
            sym_raw = tds[0].strip()
            if not re.match(r"^\d{6}$", sym_raw):
                continue
            sym = sym_raw.zfill(6)
            if (not _is_valid_ashare_constituent_symbol(sym)) or sym in seen:
                continue
            seen.add(sym)
            rows.append({
                "symbol": sym,
                "code": symbol_to_code(sym),
                "name": tds[1].strip(),
                "sector_raw": cached_sec.get(sym, ""),
            })
            added += 1
        if added == 0:
            break
        time.sleep(0.15)
    return rows


def fetch_hs300_constituents(use_cache: bool = True, max_age_days: int = 30) -> list[dict[str, Any]]:
    """Fetch current HS300 constituent list (multi-source, ZERO mandatory xlrd dependency)."""
    ensure_hs300_dirs()
    cached: list[dict[str, Any]] = []
    cached_date = ""
    if HS300_CONSTITUENTS_PATH.exists():
        try:
            obj = json.loads(HS300_CONSTITUENTS_PATH.read_text(encoding="utf-8"))
            if isinstance(obj, dict):
                cached = [it for it in (obj.get("constituents") or []) if _is_valid_ashare_constituent_symbol(it.get("symbol", ""))]
                cached_date = str(obj.get("updated_date") or "")
            elif isinstance(obj, list):
                cached = [it for it in obj if _is_valid_ashare_constituent_symbol(it.get("symbol", ""))]
        except Exception:
            cached = []

    if use_cache and len(cached) >= 250 and len(cached_date) == 10:
        try:
            age = (datetime.now(BJT).date() - datetime.strptime(cached_date, "%Y-%m-%d").date()).days
            if age < max_age_days:
                return cached
        except ValueError:
            pass

    live: list[dict[str, Any]] = []
    source_used = ""
    errors: list[str] = []

    # Source 1: EastMoney BK0500 HS300 constituents (paginated, push2 caps pz at 100/page)
    if not live:
        try:
            rows = []
            seen_em: set[str] = set()
            for pn in range(1, 5):
                url = (
                    "https://push2.eastmoney.com/api/qt/clist/get"
                    f"?pn={pn}&pz=100&po=1&np=1&ut=bd1d9ddb04089700cf9c27f6f7426281"
                    "&fltt=2&invt=2&fid=f12&fs=b:BK0500"
                    "&fields=f12,f13,f14,f100"
                )
                d_obj = {}
                last_e: Exception | None = None
                for attempt in range(3):
                    try:
                        r = requests.get(url, headers=EM_HEADERS, timeout=12)
                        r.raise_for_status()
                        d_obj = r.json().get("data") or {}
                        last_e = None
                        break
                    except Exception as exc_p:
                        last_e = exc_p
                        time.sleep(0.4 * (attempt + 1))
                if last_e is not None:
                    raise last_e
                time.sleep(0.15)
                diff = d_obj.get("diff") or []
                if not isinstance(diff, list) or not diff:
                    break
                for it in diff:
                    sym = str(it.get("f12") or "").strip().zfill(6)
                    if (not _is_valid_ashare_constituent_symbol(sym, market=it.get("f13"))) or sym in seen_em:
                        continue
                    seen_em.add(sym)
                    rows.append({
                        "symbol": sym,
                        "code": symbol_to_code(sym),
                        "name": str(it.get("f14") or "").strip(),
                        "sector_raw": str(it.get("f100") or "").strip(),
                    })
                total = int(d_obj.get("total") or 0)
                if total > 0 and len(seen_em) >= total:
                    break
            if len(rows) >= 250:
                live = rows
                source_used = "em_bk0500"
            else:
                errors.append(f"em_bk0500: 仅{len(rows)}只")
        except Exception as exc:
            errors.append(f"em_bk0500: {str(exc)[:80]}")
            print(f"Warning: [hs300_div] EM BK0500 constituents failed: {exc}")

    # Source 2: EastMoney datacenter-web RPT_INDEX_CONSTITUENT (000300)
    if not live:
        try:
            url = (
                "https://datacenter-web.eastmoney.com/api/data/v1/get"
                "?reportName=RPT_INDEX_CONSTITUENT"
                "&columns=SECURITY_CODE,SECURITY_NAME_ABBR,INDEX_CODE,SECUCODE"
                "&filter=(INDEX_CODE%3D%22000300%22)"
                "&pageNumber=1&pageSize=400"
            )
            r = requests.get(url, headers=EM_HEADERS, timeout=12)
            r.raise_for_status()
            data = ((r.json().get("result") or {}).get("data")) or []
            cached_sec = {str(x.get("symbol", "")).zfill(6): str(x.get("sector_raw") or "") for x in cached}
            rows = []
            for it in data:
                sym = str(it.get("SECURITY_CODE") or "").strip().zfill(6)
                secucode = str(it.get("SECUCODE") or "").upper()
                mkt = 1 if secucode.endswith(".SH") else (0 if secucode.endswith(".SZ") else None)
                if not _is_valid_ashare_constituent_symbol(sym, market=mkt):
                    continue
                rows.append({
                    "symbol": sym,
                    "code": symbol_to_code(sym),
                    "name": str(it.get("SECURITY_NAME_ABBR") or "").strip(),
                    "sector_raw": cached_sec.get(sym, ""),
                })
            if len(rows) >= 250:
                live = rows
                source_used = "em_rpt_index_con"
            else:
                errors.append(f"em_rpt_index_con: 仅{len(rows)}只")
        except Exception as exc:
            errors.append(f"em_rpt_index_con: {str(exc)[:80]}")
            print(f"Warning: [hs300_div] EM RPT_INDEX_CONSTITUENT failed: {exc}")

    # Source 3: Sina Finance vII_NewestComponent (non-Eastmoney domain, zero xlrd)
    if not live:
        try:
            cached_sec = {str(x.get("symbol", "")).zfill(6): str(x.get("sector_raw") or "") for x in cached}
            rows = _fetch_hs300_constituents_sina(cached_sec)
            if len(rows) >= 250:
                live = rows
                source_used = "sina_newest_comp"
            else:
                errors.append(f"sina_comp: 仅{len(rows)}只")
        except Exception as exc:
            errors.append(f"sina_comp: {str(exc)[:80]}")
            print(f"Warning: [hs300_div] Sina constituents failed: {exc}")

    # Source 4: Official CSI 000300cons.xls (ONLY when optional xlrd is installed)
    if not live:
        try:
            import io
            import xlrd  # noqa: F401
            url = (
                "https://csi-web-dev.oss-cn-shanghai-finance-1-pub.aliyuncs.com/"
                "static/html/csindex/public/uploads/file/autofile/cons/000300cons.xls"
            )
            r = requests.get(url, timeout=15)
            r.raise_for_status()
            df = pd.read_excel(io.BytesIO(r.content), dtype=str)
            sym_col = next((c for c in df.columns if "代码" in str(c) or "Constituent Code" in str(c)), None)
            name_col = next((c for c in df.columns if "简称" in str(c) or "Constituent Name" in str(c)), None)
            if sym_col:
                rows = []
                for _, row in df.iterrows():
                    sym = str(row[sym_col]).strip().zfill(6)
                    if _is_valid_ashare_constituent_symbol(sym):
                        rows.append({
                            "symbol": sym,
                            "code": symbol_to_code(sym),
                            "name": str(row[name_col]).strip() if name_col else "",
                            "sector_raw": "",
                        })
                if len(rows) >= 250:
                    live = rows
                    source_used = "csi_xls"
                else:
                    errors.append(f"csi_xls: 仅{len(rows)}只")
            else:
                errors.append("csi_xls: 未找到代码列")
        except ImportError:
            errors.append("csi_xls: xlrd未安装")
        except Exception as exc:
            errors.append(f"csi_xls: {str(exc)[:80]}")
            print(f"Warning: [hs300_div] CSI 000300cons.xls failed: {exc}")

    if len(live) >= 250:
        # Deduplicate while preserving order
        seen = set()
        uniq = []
        for it in live:
            if it["symbol"] not in seen:
                seen.add(it["symbol"])
                uniq.append(it)
        if len(uniq) >= 250:
            is_partial_sina = (source_used == "sina_newest_comp") and (len(uniq) < 298)
            if is_partial_sina and len(cached) >= len(uniq):
                print(
                    f"Warning: [hs300_div] Sina fallback returned partial list ({len(uniq)} < 298); "
                    f"preserving complete local cache ({len(cached)} stocks, date={cached_date})."
                )
                record_data_issue(
                    "WARN",
                    "hs300_constituents",
                    "东财成分股接口暂不可用（已保底）",
                    f"新浪兜底仅返回{len(uniq)}只(<298)，已继续保留本地完整{len(cached)}只名单，下个交易日自动重刷",
                    urgent=False,
                )
                return cached
            upd_date = (
                (datetime.now(BJT).date() - timedelta(days=max(max_age_days - 1, 1))).strftime("%Y-%m-%d")
                if is_partial_sina
                else datetime.now(BJT).strftime("%Y-%m-%d")
            )
            payload = {
                "updated_date": upd_date,
                "source": source_used,
                "count": len(uniq),
                "constituents": uniq,
            }
            _atomic_write_json(HS300_CONSTITUENTS_PATH, payload)
            # Update sector/name meta if missing
            meta = load_hs300_stock_meta()
            changed = False
            for it in uniq:
                sym = it["symbol"]
                if sym not in meta:
                    sec_raw = str(it.get("sector_raw") or "").strip() or "其他"
                    is_bank = "银行" in sec_raw or "银行" in str(it.get("name") or "")
                    meta[sym] = {
                        "code": it["code"],
                        "name": it["name"],
                        "sector": sec_raw,
                        "is_bank": is_bank,
                    }
                    changed = True
            if changed:
                save_hs300_stock_meta(meta)
            print(f"Info: [hs300_div] refreshed {len(uniq)} HS300 constituents from {source_used}.")
            return uniq

    err_txt = " | ".join(errors)[:220] if errors else "未知原因"
    if len(cached) >= 250:
        print(f"Warning: [hs300_div] using cached HS300 constituents ({len(cached)} stocks, date={cached_date}).")
        record_data_issue(
            "ERROR",
            "hs300_constituents",
            "沪深300成分股名单在线更新失败",
            f"三大在线源均失败({err_txt})；已暂用本地旧缓存({len(cached)}只, 日期={cached_date or '未知'})，请检查接口或网络",
            urgent=True,
        )
        return cached
    record_data_issue(
        "ERROR",
        "hs300_constituents",
        "沪深300成分股名单更新失败且无可用缓存",
        f"三大在线源均失败({err_txt})且本地无有效缓存",
        urgent=True,
    )
    return []


def _fetch_sina_batch_quotes(codes: list[str]) -> dict[str, dict[str, Any]]:
    quotes: dict[str, dict[str, Any]] = {}
    for i in range(0, len(codes), 80):
        chunk = codes[i : i + 80]
        try:
            url = "https://hq.sinajs.cn/list=" + ",".join(chunk)
            r = None
            last_exc: Exception | None = None
            for attempt in range(2):
                try:
                    r = requests.get(url, headers=SINA_HEADERS, timeout=10)
                    r.raise_for_status()
                    last_exc = None
                    break
                except Exception as exc_req:
                    last_exc = exc_req
                    if attempt == 0:
                        time.sleep(0.6)
            if r is None or last_exc is not None:
                raise last_exc or RuntimeError("Sina chunk failed")
            r.encoding = "gbk"
            for line in r.text.strip().splitlines():
                m = re.match(r'var hq_str_([a-z]{2}\d{5,6})="(.*)";?', line.strip())
                if not m:
                    continue
                fc = m.group(1)
                p = m.group(2).split(",")
                if len(p) < 32:
                    continue
                price = _safe_float(p[3], 0.0)
                if price <= 0:
                    continue
                prev_c = _safe_float(p[2], 0.0)
                bid1 = _safe_float(p[6], price)
                ask1 = _safe_float(p[7], price)
                q_date = p[30].strip()[:10]
                q_time = p[31].strip()
                quotes[fc] = {
                    "code": fc,
                    "symbol": fc[2:],
                    "name": p[0].strip(),
                    "price": price,
                    "prev_close": prev_c,
                    "open": _safe_float(p[1], price),
                    "high": _safe_float(p[4], price),
                    "low": _safe_float(p[5], price),
                    "bid1": bid1 if bid1 > 0 else price,
                    "ask1": ask1 if ask1 > 0 else price,
                    "chg_pct": ((price / prev_c) - 1.0) * 100.0 if prev_c > 0 else 0.0,
                    "volume": _safe_float(p[8], 0.0) / 100.0,
                    "turnover": _safe_float(p[9], 0.0),
                    "pe_ttm": np.nan,
                    "pb": np.nan,
                    "dy_pct": np.nan,
                    "quote_ts": f"{q_date} {q_time}",
                    "quote_date": q_date,
                    "source": "sina",
                }
        except Exception as exc:
            print(f"Warning: [hs300_div] Sina batch quote chunk failed: {exc}")
    return quotes


def fetch_tencent_batch_quotes(
    codes: list[str],
    *,
    priority_codes: Iterable[str] | None = None,
    min_missing_urgent: int = 2,
) -> dict[str, dict[str, Any]]:
    """Fetch batch live quotes (TX -> Sina -> EM push2) with single-stock urgent alert on held misses."""
    if not codes:
        return {}
    quotes: dict[str, dict[str, Any]] = {}
    for i in range(0, len(codes), 80):
        chunk = codes[i : i + 80]
        try:
            url = "https://qt.gtimg.cn/q=" + ",".join(chunk)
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
                raise last_exc or RuntimeError("Tencent chunk failed")
            r.encoding = "gbk"
            for line in r.text.strip().splitlines():
                if "~" not in line or '=""' in line:
                    continue
                m = re.match(r'v_([a-z]{2}\d{5,6})="(.*)";?', line.strip())
                if not m:
                    continue
                fc = m.group(1)
                p = m.group(2).split("~")
                if len(p) < 48:
                    continue

                def _f(idx: int, default: float = np.nan) -> float:
                    return _safe_float(p[idx], default) if idx < len(p) else default

                price = _f(3, 0.0)
                if price <= 0:
                    continue
                ts_raw = p[30].strip() if len(p) > 30 else ""
                q_date = f"{ts_raw[:4]}-{ts_raw[4:6]}-{ts_raw[6:8]}" if len(ts_raw) >= 8 else ""
                bid1 = _f(9, price)
                ask1 = _f(19, price)
                quotes[fc] = {
                    "code": fc,
                    "symbol": p[2].strip() or fc[2:],
                    "name": p[1].strip(),
                    "price": price,
                    "prev_close": _f(4, 0.0),
                    "open": _f(5, price),
                    "high": _f(33, price),
                    "low": _f(34, price),
                    "bid1": bid1 if (np.isfinite(bid1) and bid1 > 0) else price,
                    "ask1": ask1 if (np.isfinite(ask1) and ask1 > 0) else price,
                    "chg_pct": _f(32, 0.0),
                    "volume": _f(6, 0.0),
                    "turnover": _f(37, 0.0) * 10000.0,
                    "pe_ttm": _f(39, np.nan),
                    "pb": _f(46, np.nan),
                    "dy_pct": _f(64, np.nan),
                    "quote_ts": ts_raw,
                    "quote_date": q_date,
                    "source": "tencent",
                }
        except Exception as exc:
            print(f"Warning: [hs300_div] Tencent batch quote chunk failed: {exc}")

    missing = [c for c in codes if c not in quotes or quotes[c].get("price", 0.0) <= 0]
    if missing:
        sina_q = _fetch_sina_batch_quotes(missing)
        quotes.update(sina_q)
    missing2 = [c for c in codes if c not in quotes or quotes[c].get("price", 0.0) <= 0]
    if missing2:
        em_q = fetch_eastmoney_realtime_quotes(missing2)
        if em_q:
            print(f"Info: [hs300_div] filled {len(em_q)} live quote(s) via 3rd-source Eastmoney push2.")
            quotes.update(em_q)
    still_missing = [c for c in codes if c not in quotes or quotes[c].get("price", 0.0) <= 0]
    prio_set = {str(c) for c in (priority_codes or []) if c}
    held_missing = [c for c in still_missing if c in prio_set]
    if held_missing:
        record_data_issue(
            "ERROR",
            "hs300_live_quotes",
            f"🚨策略⑥ 主力持仓实时行情缺失({len(held_missing)}只)",
            f"TX+Sina+EM三源均未返回主力持仓有效价格: {','.join(held_missing)}",
            urgent=True,
        )
    elif len(still_missing) >= min_missing_urgent:
        record_data_issue(
            "ERROR",
            "hs300_live_quotes",
            f"策略⑥ 实时行情缺失({len(still_missing)}只)",
            f"TX+Sina+EM均未返回有效价格: {','.join(still_missing[:8])}",
            urgent=True,
        )
    elif len(still_missing) >= 1 and min_missing_urgent <= 2:
        record_data_issue(
            "WARN",
            "hs300_live_quotes",
            "策略⑥ 单只实时行情缺失",
            f"缺失: {still_missing[0]}（回退历史收盘价）",
            urgent=False,
        )
    return quotes


def prune_inactive_hs300_caches(active_specs: list[AssetSpec]) -> int:
    """Remove cached kline/div/fin CSVs for inactive stocks to keep repo lean (<25 MB gate)."""
    if not active_specs:
        return 0
    keep_codes = {s.code for s in active_specs}
    keep_syms = {s.symbol for s in active_specs}
    removed = 0
    for p in HS300_DIV_CACHE_DIR.glob("*.csv"):
        name = p.name
        drop = False
        if name.startswith("kline_") and name.endswith(".csv"):
            code = name[6:-4]
            drop = code not in keep_codes
        elif name.startswith("div_") and name.endswith(".csv"):
            sym = name[4:-4]
            drop = sym not in keep_syms
        elif name.startswith("fin_a_") and name.endswith(".csv"):
            sym = name[6:-4]
            drop = sym not in keep_syms
        if drop:
            try:
                p.unlink()
                removed += 1
            except Exception:
                pass
    return removed


def fetch_hs300_kline(
    code: str,
    use_cache: bool = True,
    *,
    prefer_em: bool = False,
    record_health: bool = True,
    source_order: tuple[str, ...] | None = None,
    is_held: bool = False,
) -> pd.DataFrame:
    """Multi-layer A-share daily kline fetcher:
      Layer 1: fresh local HS300 cache (0 requests)
      Layer 2: fresh shared AH cache reuse (0 requests, lossless hfq seam merge)
      Layer 3 & 4: 3-source failover (TX fqkline <-> EM push2his <-> Yahoo v8) with rate locks & cooldown CB
      Layer 5: fallback to cached_df + WARN only if ALL 3 sources fail
    """
    ensure_hs300_dirs()
    hs_path = HS300_DIV_CACHE_DIR / f"kline_{code}.csv"
    ah_path = AH_CACHE_DIR / f"kline_{code}.csv"
    prev_biz = _expected_prev_biz_date()

    def _read_kline(path: Path) -> pd.DataFrame | None:
        if not (path.exists() and path.stat().st_size > 40):
            return None
        try:
            tmp = pd.read_csv(path)
            if not tmp.empty and "close" in tmp.columns and "raw_close" in tmp.columns:
                tmp["date"] = tmp["date"].astype(str).str[:10]
                return normalize_kline_turnover(tmp)
        except Exception:
            return None
        return None

    cached_df = _read_kline(hs_path)
    hs_last = str(cached_df["date"].iloc[-1])[:10] if (cached_df is not None and not cached_df.empty) else ""

    # Layer 1: fresh local HS300 cache
    if use_cache and cached_df is not None and len(cached_df) >= 200 and hs_last >= prev_biz:
        return cached_df

    # Layer 2: reuse fresh AH cache (merge via hfq seam so longer HS300 history is never truncated)
    if use_cache:
        ah_df = _read_kline(ah_path)
        if ah_df is not None and len(ah_df) >= 200:
            ah_last = str(ah_df["date"].iloc[-1])[:10]
            if ah_last >= prev_biz and ah_last > hs_last:
                merged_ah = merge_kline_with_hfq_seam(cached_df, ah_df) if cached_df is not None else ah_df
                merged_ah = normalize_kline_turnover(merged_ah)
                atomic_to_csv(merged_ah, hs_path)
                return merged_ah
            if cached_df is None or len(cached_df) < 200:
                cached_df = ah_df
                hs_last = ah_last

    # Layer 3 & 4: 3-source failover (TX <-> EM <-> Yahoo) with rate locks & hfq seam alignment
    is_incremental = cached_df is not None and len(cached_df) >= 200
    end_s = (datetime.now(BJT).date() + timedelta(days=3)).strftime("%Y-%m-%d")
    if is_incremental:
        last_dt = datetime.strptime(hs_last, "%Y-%m-%d").date()
        start_s = (last_dt - timedelta(days=20)).strftime("%Y-%m-%d")
    else:
        start_s = HS300_COLD_CHUNK_RANGES[0][0]

    order = source_order if source_order is not None else (("em", "yf", "tx") if prefer_em else ("tx", "em", "yf"))
    errors: list[str] = []

    def _try_kline_pass(src_seq: tuple[str, ...]) -> pd.DataFrame | None:
        eff_seq = (
            tuple(sorted(src_seq, key=lambda s: 1 if _kline_cb_open(f"{s}_kline") else 0))
            if is_held
            else src_seq
        )
        for src in eff_seq:
            if src == "tx":
                if (not is_held) and _kline_cb_open("tx_kline"):
                    errors.append("TX:circuit_open")
                    continue
                try:
                    if is_incremental:
                        raw_new = _fetch_tencent_kline_chunk(code, start_s, end_s, "")
                        hfq_new = _fetch_tencent_kline_chunk(code, start_s, end_s, "hfq")
                    else:
                        raw_chunks, hfq_chunks = [], []
                        for s_d, e_d in HS300_COLD_CHUNK_RANGES:
                            rc = _fetch_tencent_kline_chunk(code, s_d, e_d, "")
                            hc = _fetch_tencent_kline_chunk(code, s_d, e_d, "hfq")
                            if rc is not None and not rc.empty:
                                raw_chunks.append(rc)
                            if hc is not None and not hc.empty:
                                hfq_chunks.append(hc)
                        raw_new = _stitch_chunks(raw_chunks, adj="")
                        hfq_new = _stitch_chunks(hfq_chunks, adj="hfq")
                    if raw_new is not None and not raw_new.empty and hfq_new is not None and not hfq_new.empty:
                        m = pd.merge(
                            raw_new[["date", "open", "close", "high", "low", "volume"]].rename(
                                columns={"open": "raw_open", "close": "raw_close", "high": "raw_high", "low": "raw_low"}
                            ),
                            hfq_new[["date", "open", "close", "high", "low"]],
                            on="date",
                            how="inner",
                        )
                        m["turnover"] = m["volume"] * 100.0 * m["raw_close"]
                        comb = merge_kline_with_hfq_seam(cached_df if is_incremental else None, m, require_overlap=is_incremental)
                        comb = normalize_kline_turnover(comb)
                        if not _is_valid_kline_tail(comb) or (hs_last and str(comb["date"].iloc[-1])[:10] < hs_last):
                            errors.append("TX:bad_tail")
                            continue
                        atomic_to_csv(comb, hs_path)
                        _cb_ok("tx_kline")
                        clear_data_issue("hs300_kline", code)
                        return comb
                    errors.append("TX:empty")
                except Exception as exc:
                    _cb_fail("tx_kline", is_kline=True)
                    errors.append(f"TX:{str(exc)[:80]}")
            elif src == "em":
                if (not is_held) and _kline_cb_open("em_kline"):
                    errors.append("EM:circuit_open")
                    continue
                try:
                    em_df = fetch_eastmoney_stock_kline(code, start_s, end_s)
                    if em_df is not None and not em_df.empty:
                        comb = merge_kline_with_hfq_seam(cached_df if is_incremental else None, em_df, require_overlap=is_incremental)
                        comb = normalize_kline_turnover(comb)
                        if not _is_valid_kline_tail(comb) or (hs_last and str(comb["date"].iloc[-1])[:10] < hs_last):
                            errors.append("EM:bad_tail")
                            continue
                        atomic_to_csv(comb, hs_path)
                        _cb_ok("em_kline")
                        clear_data_issue("hs300_kline", code)
                        if not prefer_em:
                            print(f"Info: [hs300_div] kline for {code} fetched via backup Eastmoney push2his API.")
                        return comb
                    errors.append("EM:empty")
                except Exception as exc:
                    _cb_fail("em_kline", is_kline=True)
                    errors.append(f"EM:{str(exc)[:80]}")
            else:
                if (not is_held) and _kline_cb_open("yf_kline"):
                    errors.append("YF:circuit_open")
                    continue
                try:
                    yf_df = fetch_yahoo_stock_kline(code, start_s, end_s)
                    if yf_df is not None and not yf_df.empty:
                        comb = merge_kline_with_hfq_seam(cached_df if is_incremental else None, yf_df, require_overlap=is_incremental)
                        comb = normalize_kline_turnover(comb)
                        if not _is_valid_kline_tail(comb) or (hs_last and str(comb["date"].iloc[-1])[:10] < hs_last):
                            errors.append("YF:bad_tail")
                            continue
                        atomic_to_csv(comb, hs_path)
                        _cb_ok("yf_kline")
                        clear_data_issue("hs300_kline", code)
                        if not prefer_em and source_order is None:
                            print(f"Info: [hs300_div] kline for {code} fetched via backup Yahoo Finance API.")
                        return comb
                    errors.append("YF:empty")
                except Exception as exc:
                    _cb_fail("yf_kline", is_kline=True)
                    errors.append(f"YF:{str(exc)[:80]}")
        return None

    res_df = _try_kline_pass(order)
    if res_df is not None:
        return res_df

    # VIP 2nd-chance reversed-order retry for currently held stocks
    if is_held:
        time.sleep(0.8)
        res_df = _try_kline_pass(("yf", "em", "tx"))
        if res_df is not None:
            print(f"Info: [hs300_div] [VIP held] kline for {code} recovered on 2nd-chance retry.")
            return res_df

    # Layer 5: all 3 sources failed
    err_s = "; ".join(errors) or "unknown"
    if record_health:
        print(f"Warning: [hs300_div] kline refresh failed for {code} (TX+EM+YF): {err_s}")
        urg = bool(is_held)
        sev = "ERROR" if urg else "WARN"
        if cached_df is not None:
            record_data_issue(
                sev,
                "hs300_kline",
                "🚨策略⑥ 主力持仓日K更新失败" if urg else "策略⑥ 个股日K线更新失败",
                f"{code} K线三源(TX+EM+YF)刷新失败({err_s[:100]})，已回退本地旧缓存({hs_last})",
                urgent=urg,
                item_key=code,
            )
            return cached_df
        record_data_issue(
            sev,
            "hs300_kline",
            "🚨策略⑥ 主力持仓日K缺失" if urg else "策略⑥ 个股日K线缺失",
            f"{code} 三源(TX+EM+YF)刷新失败({err_s[:100]})且无本地缓存",
            urgent=urg,
            item_key=code,
        )
    elif cached_df is not None:
        return cached_df
    return pd.DataFrame(columns=["date", "raw_open", "raw_close", "raw_high", "raw_low", "volume", "open", "close", "high", "low", "turnover"])


def fetch_hs300_dividends(
    symbol: str,
    use_cache: bool = True,
    stagger_bucket: int | None = None,
    *,
    is_held: bool = False,
    record_health: bool = True,
) -> pd.DataFrame:
    """Fetch cash dividends into HS300 cache (EM datacenter -> Sina -> Yahoo -> local cache)."""
    ensure_hs300_dirs()
    dst = HS300_DIV_CACHE_DIR / f"div_{symbol}.csv"
    src_path = _seed_from_ah_cache_if_missing(f"div_{symbol}.csv")
    meta_key = f"div_{symbol}"
    cols = ["report_date", "notice_date", "ex_date", "dps_rmb"]
    cached_df: pd.DataFrame | None = None
    if src_path.exists() and src_path.stat().st_size > 20:
        tmp = safe_read_csv(src_path)
        if tmp is not None and not tmp.empty and "ex_date" in tmp.columns:
            cached_df = tmp
            if use_cache and _is_fund_cache_fresh(meta_key, max_age_days=7, stagger_bucket=stagger_bucket):
                return cached_df

    df_new: pd.DataFrame | None = None
    preserve_rep = False

    for _attempt in range(2 if is_held else 1):
        if _attempt > 0:
            time.sleep(1.0)
        if (is_held or not _cb_open("em_datacenter")):
            try:
                url = (
                    "https://datacenter-web.eastmoney.com/api/data/v1/get"
                    "?reportName=RPT_SHAREBONUS_DET"
                    "&columns=REPORT_DATE,NOTICE_DATE,EX_DIVIDEND_DATE,PRETAX_BONUS_RMB"
                    f"&filter=(SECURITY_CODE%3D%22{symbol}%22)"
                    "&sortColumns=REPORT_DATE&sortTypes=-1&pageNumber=1&pageSize=60"
                )
                r = requests.get(url, headers=EM_HEADERS, timeout=8)
                r.raise_for_status()
                _cb_ok("em_datacenter")
                raw = ((r.json().get("result") or {}).get("data")) or []
                rows = []
                for item in raw:
                    bonus10_f = _safe_float(item.get("PRETAX_BONUS_RMB"), 0.0)
                    ex_dt = str(item.get("EX_DIVIDEND_DATE") or "")[:10]
                    rep_dt = str(item.get("REPORT_DATE") or "")[:10]
                    not_dt = str(item.get("NOTICE_DATE") or "")[:10]
                    if (not np.isfinite(bonus10_f)) or bonus10_f <= 0 or len(ex_dt) != 10:
                        continue
                    if len(rep_dt) != 10:
                        rep_dt = ex_dt
                    if len(not_dt) != 10:
                        not_dt = rep_dt
                    rows.append({"report_date": rep_dt, "notice_date": not_dt, "ex_date": ex_dt, "dps_rmb": bonus10_f / 10.0})
                if rows:
                    df_new = pd.DataFrame(rows, columns=cols)
            except Exception:
                _cb_fail("em_datacenter")

        if (df_new is None or df_new.empty) and (is_held or not _cb_open("sina")):
            try:
                df_new = _fetch_a_dividends_sina(symbol, bypass_cb=True)
                preserve_rep = True
                _cb_ok("sina")
            except Exception:
                _cb_fail("sina")

        if (df_new is None or df_new.empty) and (is_held or not _cb_open("yahoo")):
            try:
                df_new = _fetch_a_dividends_yahoo(symbol, bypass_cb=True)
                preserve_rep = True
                _cb_ok("yahoo")
            except Exception:
                _cb_fail("yahoo")

        if df_new is not None and not df_new.empty:
            break

    if df_new is not None and not df_new.empty:
        if preserve_rep and cached_df is not None and not cached_df.empty:
            df = pd.concat([cached_df, df_new], ignore_index=True)
            df = df.drop_duplicates(subset=["ex_date"], keep="first").sort_values("ex_date").reset_index(drop=True)
        else:
            df = df_new.drop_duplicates(subset=["report_date", "ex_date"]).sort_values("ex_date").reset_index(drop=True)
        atomic_to_csv(df, dst)
        _save_fund_meta(meta_key)
        clear_data_issue("hs300_div", symbol)
        return df

    if cached_df is not None:
        if record_health:
            record_data_issue(
                "ERROR" if is_held else "WARN",
                "hs300_div",
                "🚨策略⑥ 主力持仓分红更新失败" if is_held else "策略⑥ 个股分红记录更新失败",
                f"{symbol} 三大源(EM/Sina/Yahoo)均失败，已回退本地旧缓存",
                urgent=bool(is_held),
                item_key=symbol,
            )
        return cached_df
    if record_health:
        record_data_issue(
            "ERROR" if is_held else "WARN",
            "hs300_div",
            "🚨策略⑥ 主力持仓分红缺失" if is_held else "策略⑥ 个股分红记录更新失败",
            f"{symbol} 三大源均失败且无本地缓存",
            urgent=bool(is_held),
            item_key=symbol,
        )
    return pd.DataFrame(columns=cols)


def fetch_hs300_financials(
    symbol: str,
    use_cache: bool = True,
    stagger_bucket: int | None = None,
    *,
    is_held: bool = False,
    record_health: bool = True,
) -> pd.DataFrame:
    """Fetch quarterly A-share financials (EM datacenter -> EM F10 -> Sina -> cache)."""
    ensure_hs300_dirs()
    dst = HS300_DIV_CACHE_DIR / f"fin_a_{symbol}.csv"
    src_path = _seed_from_ah_cache_if_missing(f"fin_a_{symbol}.csv")
    meta_key = f"fin_a_{symbol}"
    cols = ["report_date", "notice_date", "eps", "bps", "roe", "profit_yoy", "ocf_to_np"]
    cached_df: pd.DataFrame | None = None
    if src_path.exists() and src_path.stat().st_size > 20:
        try:
            tmp = pd.read_csv(src_path)
            if not tmp.empty and "bps" in tmp.columns:
                cached_df = tmp
                if use_cache and _is_fund_cache_fresh(meta_key, max_age_days=7, stagger_bucket=stagger_bucket):
                    return cached_df
        except Exception:
            cached_df = None

    df_new: pd.DataFrame | None = None
    preserve_notc = False

    for _attempt in range(2 if is_held else 1):
        if _attempt > 0:
            time.sleep(1.0)
        if (is_held or not _cb_open("em_datacenter")):
            try:
                url = (
                    "https://datacenter-web.eastmoney.com/api/data/v1/get"
                    "?reportName=RPT_F10_FINANCE_MAINFINADATA"
                    "&columns=REPORT_DATE,NOTICE_DATE,EPSJB,BPS,ROEJQ,PARENTNETPROFITTZ,NCO_NETPROFIT"
                    f"&filter=(SECURITY_CODE%3D%22{symbol}%22)"
                    "&sortColumns=REPORT_DATE&sortTypes=-1&pageNumber=1&pageSize=60"
                )
                r = requests.get(url, headers=EM_HEADERS, timeout=8)
                r.raise_for_status()
                _cb_ok("em_datacenter")
                raw = ((r.json().get("result") or {}).get("data")) or []
                rows = []
                for item in raw:
                    rep = str(item.get("REPORT_DATE") or "")[:10]
                    notc = str(item.get("NOTICE_DATE") or "")[:10]
                    if len(rep) != 10:
                        continue
                    if len(notc) != 10:
                        notc = (pd.to_datetime(rep) + timedelta(days=60)).strftime("%Y-%m-%d")
                    rows.append({
                        "report_date": rep,
                        "notice_date": notc,
                        "eps": _safe_float(item.get("EPSJB")),
                        "bps": _safe_float(item.get("BPS")),
                        "roe": _safe_float(item.get("ROEJQ")),
                        "profit_yoy": _safe_float(item.get("PARENTNETPROFITTZ")),
                        "ocf_to_np": _safe_float(item.get("NCO_NETPROFIT")),
                    })
                if rows:
                    df_new = pd.DataFrame(rows, columns=cols)
            except Exception:
                _cb_fail("em_datacenter")

        if (df_new is None or df_new.empty) and (is_held or not _cb_open("em_f10")):
            try:
                df_new = _fetch_a_financials_em_f10(symbol, bypass_cb=True)
                preserve_notc = True
                _cb_ok("em_f10")
            except Exception:
                _cb_fail("em_f10")

        if (df_new is None or df_new.empty) and (is_held or not _cb_open("sina")):
            try:
                df_new = _fetch_a_financials_sina(symbol, bypass_cb=True)
                preserve_notc = True
                _cb_ok("sina")
            except Exception:
                _cb_fail("sina")

        if df_new is not None and not df_new.empty:
            break

    if df_new is not None and not df_new.empty:
        if preserve_notc and cached_df is not None and not cached_df.empty:
            df = pd.concat([cached_df, df_new], ignore_index=True)
            df = df.drop_duplicates(subset=["report_date"], keep="first").sort_values("notice_date").reset_index(drop=True)
        else:
            df = df_new.drop_duplicates(subset=["report_date"]).sort_values("notice_date").reset_index(drop=True)
        atomic_to_csv(df, dst)
        _save_fund_meta(meta_key)
        clear_data_issue("hs300_fin", symbol)
        return df

    if cached_df is not None:
        if record_health:
            record_data_issue(
                "ERROR" if is_held else "WARN",
                "hs300_fin",
                "🚨策略⑥ 主力持仓财报更新失败" if is_held else "策略⑥ 个股财报更新失败",
                f"{symbol} 三大源(EM/F10/Sina)均失败，已回退本地旧缓存",
                urgent=bool(is_held),
                item_key=symbol,
            )
        return cached_df
    if record_health:
        record_data_issue(
            "ERROR" if is_held else "WARN",
            "hs300_fin",
            "🚨策略⑥ 主力持仓财报缺失" if is_held else "策略⑥ 个股财报更新失败",
            f"{symbol} 三大源均失败且无本地缓存",
            urgent=bool(is_held),
            item_key=symbol,
        )
    return pd.DataFrame(columns=cols)


def load_hs300_active_dataset(
    pool_specs: list[AssetSpec],
    *,
    use_cache: bool = True,
    refresh_quotes: bool = True,
    priority_codes: Iterable[str] | None = None,
    sweep_budget_sec: float = 45.0,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Fast daily path: load/refresh ONLY the 20 active HS300 pool stocks (held stocks first) + <=45s round-2 sweep + live quotes."""
    ensure_hs300_dirs()
    reset_hs300_circuit_breakers()
    bonds = fetch_bond_yields(use_cache=use_cache)
    prio_set = {str(c) for c in (priority_codes or []) if c}
    ordered_specs = sorted(pool_specs, key=lambda sp: 0 if sp.code in prio_set else 1)
    spec_by_code = {sp.code: sp for sp in ordered_specs}
    spec_by_sym = {sp.symbol: sp for sp in ordered_specs}

    pre_kl = set(list_failed_item_keys("hs300_kline"))
    pre_div = set(list_failed_item_keys("hs300_div"))
    pre_fin = set(list_failed_item_keys("hs300_fin"))

    assets: dict[str, dict[str, Any]] = {}
    for spec in ordered_specs:
        bucket = _stable_stagger_bucket(spec.symbol)
        held_flag = spec.code in prio_set
        assets[spec.code] = {
            "spec": spec,
            "kline": fetch_hs300_kline(spec.code, use_cache=use_cache, is_held=held_flag),
            "dividends": fetch_hs300_dividends(spec.symbol, use_cache=use_cache, stagger_bucket=bucket, is_held=held_flag),
            "financials": fetch_hs300_financials(spec.symbol, use_cache=use_cache, stagger_bucket=bucket, is_held=held_flag),
        }

    retry_items: list[tuple[str, AssetSpec]] = []
    for c in list_failed_item_keys("hs300_kline"):
        if c in spec_by_code and c not in pre_kl:
            retry_items.append(("kline", spec_by_code[c]))
    for s in list_failed_item_keys("hs300_div"):
        if s in spec_by_sym and s not in pre_div:
            retry_items.append(("div", spec_by_sym[s]))
    for s in list_failed_item_keys("hs300_fin"):
        if s in spec_by_sym and s not in pre_fin:
            retry_items.append(("fin", spec_by_sym[s]))

    if retry_items and sweep_budget_sec > 0:
        retry_items.sort(key=lambda x: 0 if x[1].code in prio_set else 1)
        print(f"Info: [hs300_div] round-2 sweep (<= {sweep_budget_sec:.0f}s) for {len(retry_items)} failed item(s).")
        time.sleep(0.8)
        reset_hs300_circuit_breakers()
        t_sw = time.monotonic()
        for kind, sp in retry_items:
            if (time.monotonic() - t_sw) >= sweep_budget_sec:
                break
            bkt = _stable_stagger_bucket(sp.symbol)
            held_flag = sp.code in prio_set
            if kind == "kline":
                assets[sp.code]["kline"] = fetch_hs300_kline(sp.code, use_cache=True, is_held=held_flag)
            elif kind == "div":
                assets[sp.code]["dividends"] = fetch_hs300_dividends(sp.symbol, use_cache=True, stagger_bucket=bkt, is_held=held_flag)
            elif kind == "fin":
                assets[sp.code]["financials"] = fetch_hs300_financials(sp.symbol, use_cache=True, stagger_bucket=bkt, is_held=held_flag)

    live_quotes: dict[str, dict[str, Any]] = {}
    if refresh_quotes and pool_specs:
        live_quotes = fetch_tencent_batch_quotes([s.code for s in ordered_specs], priority_codes=prio_set)
    return {"bonds": bonds, "assets": assets}, live_quotes


def fetch_hs300_reset_candidates(
    constituents: list[dict[str, Any]],
    prev_pool: list[AssetSpec],
    *,
    time_budget_sec: float = 240.0,
    max_workers: int = 4,
    priority_codes: Iterable[str] | None = None,
) -> tuple[dict[str, Any], list[AssetSpec], dict[str, dict[str, Any]]]:
    """Semi-annual reset path (Jan & May): pre-filter 300 -> ~110 candidates, 4-tier priority order, 2-pass fetch."""
    t0 = time.time()
    ensure_hs300_dirs()
    reset_hs300_circuit_breakers()
    bonds = fetch_bond_yields(use_cache=True)
    meta = load_hs300_stock_meta()
    prev_syms = {s.symbol for s in prev_pool}
    prio_set = {str(c) for c in (priority_codes or []) if c}

    all_codes = [c["code"] for c in constituents if _is_valid_ashare_constituent_symbol(c.get("symbol", ""))]
    live_quotes = fetch_tencent_batch_quotes(all_codes, priority_codes=prio_set, min_missing_urgent=15)

    def _has_local_kline(code: str) -> bool:
        return (HS300_DIV_CACHE_DIR / f"kline_{code}.csv").exists() or (AH_CACHE_DIR / f"kline_{code}.csv").exists()

    def _cand_tier(sp: AssetSpec) -> int:
        if sp.code in prio_set:
            return 0
        if sp.symbol in prev_syms:
            return 1
        if _has_local_kline(sp.code):
            return 2
        return 3

    candidates: list[AssetSpec] = []
    seen: set[str] = set()
    for c in constituents:
        sym = str(c.get("symbol") or "").strip().zfill(6)
        if (not _is_valid_ashare_constituent_symbol(sym)) or sym in seen:
            continue
        code = c["code"]
        q = live_quotes.get(code) or {}
        dy = _safe_float(q.get("dy_pct"), np.nan)
        pe = _safe_float(q.get("pe_ttm"), np.nan)
        has_local = _has_local_kline(code)
        # Broad pre-filter: never miss any >=3% DY candidate while skipping clear growth/zero-div stocks
        keep = (
            (code in prio_set)
            or (sym in prev_syms)
            or has_local
            or (np.isfinite(dy) and dy >= 2.0)
            or (np.isnan(dy) and np.isfinite(pe) and 0 < pe <= 28.0)
        )
        if not keep:
            continue
        seen.add(sym)
        info = meta.get(sym) or {}
        name = str(info.get("name") or c.get("name") or q.get("name") or sym)
        sec = str(info.get("sector") or c.get("sector_raw") or "其他")
        is_bank = bool(info.get("is_bank", ("银行" in sec or "银行" in name)))
        candidates.append(AssetSpec(code=code, symbol=sym, name=name, pool="HS300_DIV", sector=sec, is_bank=is_bank))

    candidates.sort(key=_cand_tier)
    t_cnt = [sum(1 for sp in candidates if _cand_tier(sp) == k) for k in range(4)]
    print(
        f"Info: [hs300_div] reset pre-filter {len(constituents)} -> {len(candidates)} candidate stocks "
        f"(tiers: held={t_cnt[0]}, prev_pool={t_cnt[1]}, cached={t_cnt[2]}, cold={t_cnt[3]}; {time.time()-t0:.1f}s)."
    )

    def _fetch_one(spec: AssetSpec, *, prefer_em: bool = False, record_health: bool = False) -> tuple[str, dict[str, Any] | None]:
        if (time.time() - t0) > time_budget_sec:
            return spec.code, None
        held_flag = spec.code in prio_set
        has_local_kl = _has_local_kline(spec.code)
        # Cold uncached candidates during bulk 140-stock reset use Yahoo 1-call 5y history FIRST (avoids 6-chunk TX/EM burst limits);
        # existing cached stocks keep authoritative TX->EM->YF incremental order.
        s_ord = ("em", "yf", "tx") if prefer_em else (("tx", "em", "yf") if has_local_kl else ("yf", "tx", "em"))
        kl = fetch_hs300_kline(
            spec.code,
            use_cache=True,
            prefer_em=prefer_em,
            record_health=record_health,
            source_order=s_ord,
            is_held=held_flag,
        )
        if kl is None or len(kl) < 120:
            return spec.code, None
        dv = fetch_hs300_dividends(spec.symbol, use_cache=True, is_held=held_flag, record_health=record_health)
        fn = fetch_hs300_financials(spec.symbol, use_cache=True, is_held=held_flag, record_health=record_health)
        return spec.code, {"spec": spec, "kline": kl, "dividends": dv, "financials": fn}

    assets: dict[str, dict[str, Any]] = {}
    ok_specs: list[AssetSpec] = []
    failed_specs: list[AssetSpec] = []
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = {pool.submit(_fetch_one, sp, prefer_em=False, record_health=False): sp for sp in candidates}
        for fut in as_completed(futs):
            sp = futs[fut]
            try:
                code, rec = fut.result(timeout=45)
                if rec is not None:
                    assets[code] = rec
                    ok_specs.append(sp)
                else:
                    failed_specs.append(sp)
            except Exception as exc:
                print(f"Warning: [hs300_div] reset fetch failed for {sp.symbol}: {exc}")
                failed_specs.append(sp)

    # Pass-2 sequential recovery sweep (EM -> Yahoo -> TX) for any transient failures
    still_failed: list[AssetSpec] = []
    if failed_specs and (time.time() - t0) < (time_budget_sec - 10):
        failed_specs.sort(key=_cand_tier)
        print(f"Info: [hs300_div] reset pass-2 recovery sweep (EM->YF->TX) for {len(failed_specs)} failed stocks...")
        time.sleep(1.5)
        reset_hs300_circuit_breakers()
        for sp in failed_specs:
            if (time.time() - t0) >= time_budget_sec:
                still_failed.append(sp)
                continue
            try:
                code, rec = _fetch_one(sp, prefer_em=True, record_health=True)
                if rec is not None:
                    assets[code] = rec
                    ok_specs.append(sp)
                else:
                    still_failed.append(sp)
            except Exception as exc:
                print(f"Warning: [hs300_div] reset pass-2 failed for {sp.symbol}: {exc}")
                still_failed.append(sp)
    else:
        still_failed = failed_specs

    cov = len(ok_specs) / max(len(candidates), 1)
    reset_stats = {
        "total_candidates": len(candidates),
        "ok_count": len(ok_specs),
        "failed_count": len(candidates) - len(ok_specs),
        "coverage_ratio": round(cov, 4),
        "failed_symbols": [s.symbol for s in still_failed[:15]],
    }
    print(
        f"Info: [hs300_div] reset fetched {len(ok_specs)}/{len(candidates)} valid stocks "
        f"(coverage={cov*100:.1f}%, failed={len(still_failed)}) in {time.time()-t0:.1f}s."
    )
    return {"bonds": bonds, "assets": assets, "reset_stats": reset_stats}, ok_specs, live_quotes
