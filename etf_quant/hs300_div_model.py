"""Production Strategy 6 Engine: HS300-Pro (F2_Dvol22_16).

Exact production parity with the validated research winner:
  - Mother Pool: Real current CSI 300 (000300), semi-annual reset on the first trading
    day of Jan & May -> Top 20 (DY >= 3.0%, 2Y consec div, avg_turn60 >= 5e7,
    fund_ok_ann [annualized ROE fix], non-bank payout <= 100%, equal-weight
    1/3 3Y avg ROE + 1/3 DY + 1/3 -vol250, pool buffer 26, max 4 per sector).
  - Selection (every 20 trading days):
      * Equal-weight 3-pillar (1/3 Value using annualized roe_ann/pb [Q2 fix]
        + 1/3 Quality using roe_ann + 1/3 Trend)
      * Top 4, holding rank buffer Top 12 (G5a), sector cap <= 2, 1/vol60 weights (cap 35%)
      * Gator #2 Overheated halve (DY bottom 20% of 3Y & ret90 >= 30%)
      * G4 No-Chase (block new buy if ret90 >= 20%)
  - Dual Pure-Cash Shields (NO bond ETFs / NO 城投债) on chain-linked 20-stock pool index:
      1. Slow-bear drawdown brake (P1): dd_250 <= -12% -> 50% equity, release >= -6% -> 100%
      2. Emergency crash breaker (F2): 20d annualized downside semi-dev > 22% -> 0% cash,
         release < 16% -> restore
"""

from __future__ import annotations

import html
import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from etf_quant.ah_data_fetcher import AssetSpec
from etf_quant.ah_signal_model import DEFAULT_DIV_PARAMS, build_stock_features
from etf_quant.config import DOCS_DIR, PAPER_DIR, ensure_dirs
from etf_quant.data_health import record_data_issue
from etf_quant.hs300_div_fetcher import (
    HS300_POOL_STATE_PATH,
    fetch_hs300_constituents,
    fetch_hs300_reset_candidates,
    load_active_pool_specs,
    load_hs300_active_dataset,
    normalize_kline_turnover,
    prune_inactive_hs300_caches,
    save_active_pool_specs,
)

BJT = timezone(timedelta(hours=8))

MODEL_ID = "hs300_pro_p1q2_dvol22_16"
MODEL_DISPLAY_NAME = "HS300-Pro · Top4/Buf12/Cap2 + P1回撤刹车 + 22/16%急杀熔断 (20交易日)"

HS300_STATE_PATH = PAPER_DIR / "hs300_div_state.json"
HS300_HISTORY_PATH = PAPER_DIR / "hs300_div_history.csv"
HS300_DASHBOARD_PATH = DOCS_DIR / "hs300_div_signals.html"

DEFAULT_HS300_DIV_PARAMS: dict[str, Any] = {
    "pool_size": 20,
    "pool_buffer": 26,
    "pool_max_per_sector": 4,
    "pool_min_dy": 3.0,
    "pool_min_turn60": 5e7,
    "pool_min_listed_days": 250,
    "pool_min_valid_abort": 12,  # Fail-safe: keep previous pool if <12 stocks qualify
    "max_share_price": 300.0,    # Hard retail affordability cap (1 lot <= 30,000 RMB; blocks 茅台)
    "top_k": 4,
    "buffer_k": 12,              # G5a holding rank buffer
    "max_per_sector": 2,
    "rebal_days": 20,
    "max_single_weight": 0.35,
    "ret90_no_chase": 0.20,      # G4 no-chase cap on new buys
    "dd_brake_window": 250,
    "dd_brake_trigger": -0.12,   # P1 slow-bear brake trigger
    "dd_brake_release": -0.06,   # P1 slow-bear brake release
    "dd_brake_scale": 0.50,      # 50% equity / 50% cash
    "dvol_window": 20,
    "dvol_trigger": 0.22,        # F2 crash breaker trigger (>22% -> 0%)
    "dvol_release": 0.16,        # F2 crash breaker release (<16%)
    "exclude_star_chinext": False,  # Default unchanged; set True (or env HS300_EXCLUDE_STAR_CHINEXT=true) to skip 300/301/688/689 at Top4 order layer
}


def board_label(code: str) -> str:
    """Return A-share board name ('科创板' / '创业板' / '主板') from stock code or symbol."""
    sym = str(code).strip().lower()
    for pfx in ("sh", "sz", "bj"):
        if sym.startswith(pfx):
            sym = sym[len(pfx) :]
    if sym.startswith(("688", "689")):
        return "科创板"
    if sym.startswith(("300", "301", "302")):
        return "创业板"
    return "主板"


def is_star_or_chinext(code: str) -> bool:
    """Return True if stock belongs to ChiNext (300/301) or STAR Market (688/689)."""
    return board_label(code) != "主板"


def resolve_exclude_star_chinext(override: bool | None = None) -> bool:
    """Resolve optional mainboard-only flag (default False; opt-in via arg or HS300_EXCLUDE_STAR_CHINEXT env)."""
    if override is not None:
        return bool(override)
    return os.environ.get("HS300_EXCLUDE_STAR_CHINEXT", "").strip().lower() in ("1", "true", "yes", "on")


def _select_top4_raw_weights(
    elig: list[dict[str, Any]],
    by_code: dict[str, dict[str, Any]],
    rank_pos: dict[str, int],
    prev_held: list[str],
    p: dict[str, Any],
    *,
    exclude_sc: bool = False,
) -> tuple[dict[str, float], set[str], list[str]]:
    """Select Top4 raw weights with Method-A board filtering (never alters 20-stock pool or scores)."""
    top_k = int(p["top_k"])
    buf_k = int(p["buffer_k"])
    max_per_sec = int(p["max_per_sector"])
    max_w = float(p["max_single_weight"])
    ret90_cap = float(p["ret90_no_chase"])
    max_px = float(p.get("max_share_price", 300.0))

    selected: list[str] = []
    sec_cnt: dict[str, int] = {}
    for c in prev_held:
        if exclude_sc and is_star_or_chinext(c):
            continue
        if c in rank_pos and rank_pos[c] <= buf_k:
            sn = by_code[c]["spec"].sector
            if sec_cnt.get(sn, 0) < max_per_sec:
                selected.append(c)
                sec_cnt[sn] = sec_cnt.get(sn, 0) + 1
        if len(selected) >= top_k:
            break
    for x in elig:
        if len(selected) >= top_k:
            break
        c = x["spec"].code
        if c in selected or x["overheated"]:
            continue
        if exclude_sc and is_star_or_chinext(c):
            continue
        if max_px > 0 and float(x["price"]) > max_px:
            continue
        if np.isfinite(x["ret90"]) and x["ret90"] >= ret90_cap:
            continue
        sn = x["spec"].sector
        if sec_cnt.get(sn, 0) < max_per_sec:
            selected.append(c)
            sec_cnt[sn] = sec_cnt.get(sn, 0) + 1

    raw_w: dict[str, float] = {}
    trimmed: set[str] = set()
    trims: list[str] = []
    if selected:
        iv = np.array([1.0 / by_code[c]["vol60"] for c in selected], dtype=float)
        alloc = np.minimum(iv / iv.sum(), max_w)
        alloc = alloc / alloc.sum()
        freed = 0.0
        non_hot_q = []
        for q, c in enumerate(selected):
            if by_code[c]["overheated"]:
                freed += alloc[q] * 0.5
                alloc[q] *= 0.5
                trimmed.add(c)
                trims.append(c)
            else:
                non_hot_q.append(q)
        if freed > 0 and non_hot_q:
            sub = alloc[non_hot_q]
            alloc[non_hot_q] = np.minimum(sub + freed * (sub / sub.sum()), max_w)
            alloc = alloc / alloc.sum()
        for q, c in enumerate(selected):
            raw_w[c] = float(alloc[q])
    return raw_w, trimmed, trims

# Verified 5-offset median stats (F2_Dvol22_16 & Combo 7 vs upgraded ② M4_V2, strict FIFO tax + 15bps, pure cash)
HS300_VERIFIED_STATS: dict[str, Any] = {
    "8y": {
        "label": "近 8 年 (2019–2026)",
        "solo": {"cagr": "+25.78%", "mdd": "-18.30%", "p2t": 108, "t2r": 127, "p2r": 235, "uw": 235, "vol": "18.58%", "sharpe": "1.32", "calmar": "1.27", "to": "3.9x"},
        "combo7": {"cagr": "+25.25%", "mdd": "-11.48%", "p2t": 9, "t2r": 102, "p2r": 111, "uw": 136, "vol": "14.13%", "sharpe": "1.66", "calmar": "2.19", "rebs": 2},
    },
    "12.5y": {
        "label": "12.5 年 (2014.07–2026)",
        "solo": {"cagr": "+26.62%", "mdd": "-18.30%", "p2t": 108, "t2r": 127, "p2r": 235, "uw": 441, "vol": "17.72%", "sharpe": "1.40", "calmar": "1.33", "to": "4.0x"},
        "combo7": {"cagr": "+25.22%", "mdd": "-12.74%", "p2t": 60, "t2r": 201, "p2r": 261, "uw": 363, "vol": "13.78%", "sharpe": "1.69", "calmar": "1.93", "rebs": 3},
    },
    "19y": {
        "label": "19 年 (2008–2026)",
        "solo": {"cagr": "+19.32%", "mdd": "-20.66%", "p2t": 353, "t2r": 150, "p2r": 503, "uw": 503, "vol": "15.46%", "sharpe": "1.18", "calmar": "0.94", "to": "4.2x"},
        "combo7": {"cagr": "+19.10%", "mdd": "-12.66%", "p2t": 11, "t2r": 91, "p2r": 102, "uw": 363, "vol": "12.93%", "sharpe": "1.40", "calmar": "1.48", "rebs": 5},
    },
}

# Exact 5-offset median annual returns (%) from reports/strategy_structure_19y.json
HS300_VERIFIED_YEARS: dict[str, dict[str, float]] = {
    "solo": {"2019": 54.86, "2020": 1.00, "2021": 18.02, "2022": 22.22, "2023": 29.68, "2024": 52.62, "2025": 16.51, "2026": 14.62},
    "combo7": {"2019": 47.24, "2020": 17.86, "2021": 14.96, "2022": 9.94, "2023": 21.51, "2024": 45.10, "2025": 31.77, "2026": 14.16},
}

# Exact Strategy 6 continuous holding spells & Carino-linked return attribution (price/vol vs net div vs cash)
HS300_HOLD_ATTRIBUTION: dict[str, dict[str, Any]] = {
    "8y": {
        "label": "近 8 年 (2019–2026)",
        "holding": {"avg_hold_td": 196.2, "avg_hold_months": 9.3, "median_hold_td": 100, "max_hold_td": 856, "pct_over_1y": 24.4, "spell_count": 39},
        "attribution": {"cagr_pct": 25.63, "price_net_cagr": 18.97, "div_net_cagr": 6.53, "cash_cagr": 0.13, "tax_drag_cagr": 0.31, "share_price_pct": 73.9, "share_div_pct": 25.6, "share_cash_pct": 0.5, "stock_only_price_pct": 74.3, "stock_only_div_pct": 25.7},
    },
    "12.5y": {
        "label": "12.5 年 (2014.07–2026)",
        "holding": {"avg_hold_td": 148.5, "avg_hold_months": 7.1, "median_hold_td": 78, "max_hold_td": 856, "pct_over_1y": 15.9, "spell_count": 76},
        "attribution": {"cagr_pct": 26.78, "price_net_cagr": 21.25, "div_net_cagr": 5.14, "cash_cagr": 0.39, "tax_drag_cagr": 0.27, "share_price_pct": 78.9, "share_div_pct": 19.6, "share_cash_pct": 1.5, "stock_only_price_pct": 80.2, "stock_only_div_pct": 19.8},
    },
    "19y": {
        "label": "19 年 (2008–2026)",
        "holding": {"avg_hold_td": 108.0, "avg_hold_months": 5.1, "median_hold_td": 59, "max_hold_td": 856, "pct_over_1y": 11.5, "spell_count": 139},
        "attribution": {"cagr_pct": 19.92, "price_net_cagr": 15.41, "div_net_cagr": 3.75, "cash_cagr": 0.76, "tax_drag_cagr": 0.22, "share_price_pct": 77.0, "share_div_pct": 19.2, "share_cash_pct": 3.8, "stock_only_price_pct": 80.1, "stock_only_div_pct": 19.9},
    },
}


def _pct_rank_1d(vals: np.ndarray, fill_nan: float = 0.5) -> np.ndarray:
    """Exact tie-averaged percentile rank in (0, 1] matching run_csi000922_comparison._pct_rank_1d."""
    out = np.full(len(vals), fill_nan, dtype=np.float64)
    mask = np.isfinite(vals)
    m = int(mask.sum())
    if m == 0:
        return out
    if m == 1:
        out[mask] = 1.0
        return out
    valid = vals[mask]
    order = np.argsort(valid, kind="mergesort")
    sv = valid[order]
    ranks = np.empty(m, dtype=np.float64)
    i = 0
    while i < m:
        j = i
        while j + 1 < m and sv[j + 1] == sv[i]:
            j += 1
        ranks[order[i : j + 1]] = (0.5 * (i + j) + 1.0) / m
        i = j + 1
    out[mask] = ranks
    return out


def enrich_hs300_features(
    sp: AssetSpec,
    ds: dict[str, Any],
    *,
    live_quotes: dict[str, dict[str, Any]] | None = None,
    as_of_date: str | None = None,
) -> pd.DataFrame:
    """Strictly causal feature builder matching enrich_features + Q2 annualized roe/pb + vol250."""
    item = ds["assets"][sp.code]
    kl_norm = normalize_kline_turnover(item["kline"])
    if as_of_date:
        kl_norm = kl_norm[kl_norm["date"].astype(str).str[:10] <= as_of_date].reset_index(drop=True)
    # Build a shallow dataset wrapper so original ds isn't mutated
    ds_one = {"bonds": ds["bonds"], "assets": {sp.code: {**item, "kline": kl_norm}}}
    l_q = None if as_of_date else live_quotes
    out = build_stock_features(sp, ds_one, params=DEFAULT_DIV_PARAMS, live_quotes=l_q)
    out["avg_turn60"] = pd.to_numeric(out["turnover"], errors="coerce").rolling(60, min_periods=20).mean().fillna(0.0)
    out["ttm_dps_1y"] = out["ttm_dps"].shift(252).fillna(0.0)
    out["listed_days"] = np.arange(1, len(out) + 1)
    out["vol250"] = (out["ret1"].rolling(250, min_periods=120).std() * np.sqrt(252.0))

    fin = item["financials"].copy()
    if not fin.empty:
        fin["rep_str"] = fin["report_date"].astype(str).str[:10]
        fin["notice_dt"] = pd.to_datetime(fin["notice_date"], errors="coerce")
        fin = fin.dropna(subset=["notice_dt"]).sort_values("notice_dt").drop_duplicates(subset=["rep_str"], keep="last").reset_index(drop=True)
        fin["month"] = pd.to_datetime(fin["rep_str"], errors="coerce").dt.month.clip(lower=1)
        ann_mult = 12.0 / fin["month"]
        fin["roe_ann"] = pd.to_numeric(fin["roe"], errors="coerce") * ann_mult
        fin["eps_ann"] = pd.to_numeric(fin["eps"], errors="coerce") * ann_mult

        fy = fin[fin["rep_str"].str.endswith("12-31")].sort_values("notice_dt").reset_index(drop=True)
        fy_vals = fy["roe_ann"].to_numpy(dtype=float)
        fy_3y_avg = np.full(len(fy), np.nan)
        for k in range(len(fy)):
            seg = fy_vals[max(0, k - 2) : k + 1]
            seg = seg[np.isfinite(seg)]
            if len(seg) >= 1:
                fy_3y_avg[k] = float(np.mean(seg))
        fy["roe_3y_avg"] = fy_3y_avg
    else:
        fy = pd.DataFrame(columns=["notice_dt", "roe_3y_avg"])

    out_dt = pd.DataFrame({"dt": pd.to_datetime(out["date"])})
    if not fin.empty:
        m_q = pd.merge_asof(
            out_dt,
            fin[["notice_dt", "roe_ann", "eps_ann"]].rename(columns={"notice_dt": "dt"}).sort_values("dt"),
            on="dt",
            direction="backward",
        )
        out["roe_ann"] = m_q["roe_ann"].to_numpy()
        out["eps_ann"] = m_q["eps_ann"].to_numpy()
    else:
        out["roe_ann"] = np.nan
        out["eps_ann"] = np.nan

    if not fy.empty:
        m_fy = pd.merge_asof(
            out_dt,
            fy[["notice_dt", "roe_3y_avg"]].rename(columns={"notice_dt": "dt"}).sort_values("dt"),
            on="dt",
            direction="backward",
        )
        out["roe_3y_avg"] = m_fy["roe_3y_avg"].to_numpy()
    else:
        out["roe_3y_avg"] = np.nan

    # Q2 fix: annualized ROE / PB
    out["roe_to_pb_ann"] = np.where((out["pb"] > 0.1) & out["roe_ann"].notna(), out["roe_ann"] / out["pb"], np.nan)

    p = DEFAULT_DIV_PARAMS
    no_div_cut = out["dps_yoy"] > float(p["max_dps_cut"])
    has_yield = out["dy_pct"] >= float(p["min_dy_pct"])
    if sp.is_bank:
        out["fund_ok_ann"] = (
            (out["roe_ann"].fillna(10.0) > 6.0)
            & (out["profit_yoy"].fillna(0.0) > -18.0)
            & no_div_cut
            & has_yield
        ).astype(bool)
        out["payout_ratio"] = np.nan
        out["decay_r2_fail"] = False
    else:
        out["fund_ok_ann"] = (
            (out["roe_ann"].fillna(10.0) > 5.0)
            & (out["ocf_to_np"].fillna(1.0) > 0.50)
            & (out["profit_yoy"].fillna(0.0) > -30.0)
            & no_div_cut
            & has_yield
        ).astype(bool)
        payout = np.where(out["eps_ann"].notna() & (out["eps_ann"] > 1e-6), out["ttm_dps"] / out["eps_ann"], np.nan)
        out["payout_ratio"] = payout
        out["decay_r2_fail"] = (out["eps_ann"].notna() & (out["eps_ann"] > 1e-6) & (payout > 1.0)).astype(bool)

    out["eff_fund_ok"] = (out["fund_ok_ann"] & (~out["decay_r2_fail"])).astype(bool)

    # Human-readable failure reasons on latest row
    fail_reasons: list[str] = []
    if not out.empty:
        r = out.iloc[-1]
        if float(r["dy_pct"]) < float(p["min_dy_pct"]):
            fail_reasons.append(f"股息<{float(p['min_dy_pct']):.1f}%")
        if float(r["dps_yoy"]) <= float(p["max_dps_cut"]):
            fail_reasons.append(f"分红缩水({float(r['dps_yoy'])*100:+.0f}%)")
        if sp.is_bank:
            if pd.notna(r["roe_ann"]) and float(r["roe_ann"]) <= 6.0:
                fail_reasons.append(f"年化ROE≤6%({float(r['roe_ann']):.1f}%)")
            if pd.notna(r["profit_yoy"]) and float(r["profit_yoy"]) <= -18.0:
                fail_reasons.append(f"净利下滑({float(r['profit_yoy']):+.1f}%)")
        else:
            if pd.notna(r["roe_ann"]) and float(r["roe_ann"]) <= 5.0:
                fail_reasons.append(f"年化ROE≤5%({float(r['roe_ann']):.1f}%)")
            if pd.notna(r["ocf_to_np"]) and float(r["ocf_to_np"]) <= 0.50:
                fail_reasons.append(f"现金流不足({float(r['ocf_to_np']):.2f})")
            if pd.notna(r["profit_yoy"]) and float(r["profit_yoy"]) <= -30.0:
                fail_reasons.append(f"净利下滑({float(r['profit_yoy']):+.1f}%)")
            if bool(r["decay_r2_fail"]):
                fail_reasons.append(f"派息率>100%({float(r['payout_ratio'])*100:.0f}%)")
    out.attrs["fail_reasons"] = fail_reasons
    return out


def select_hs300_top20_pool(
    frames_by_code: dict[str, pd.DataFrame],
    candidate_specs: list[AssetSpec],
    prev_pool_codes: list[str],
    as_of_date: str | None = None,
    params: dict[str, Any] | None = None,
) -> list[AssetSpec]:
    """Exact parity with select_pool_pareto (Top 20, buf 26, sec_cap 4, DY>=3%, 2Y consec div, turn>=5e7)."""
    p = {**DEFAULT_HS300_DIV_PARAMS, **(params or {})}
    pool_size = int(p["pool_size"])
    buf_rank = int(p["pool_buffer"])
    max_per_sec = int(p["pool_max_per_sector"])
    min_dy = float(p["pool_min_dy"])
    min_turn = float(p["pool_min_turn60"])
    min_days = int(p["pool_min_listed_days"])
    min_valid_abort = int(p["pool_min_valid_abort"])
    max_px = float(p.get("max_share_price", 300.0))

    elig_specs: list[AssetSpec] = []
    roe3_vals, dy_vals, nvol_vals = [], [], []
    for sp in candidate_specs:
        df = frames_by_code.get(sp.code)
        if df is None or df.empty:
            continue
        sub = df[df["date"].astype(str).str[:10] <= as_of_date] if as_of_date else df
        if sub.empty:
            continue
        r = sub.iloc[-1]
        raw_px = float(r.get("raw_close", 0.0) or 0.0)
        if max_px > 0 and raw_px > max_px:
            continue
        if int(r.get("listed_days", 0)) < min_days:
            continue
        if not bool(r.get("eff_fund_ok", False)):
            continue
        t60 = float(r.get("avg_turn60", 0.0) or 0.0)
        if not np.isfinite(t60) or t60 < min_turn:
            continue
        dy = float(r.get("dy_pct", 0.0) or 0.0)
        if not np.isfinite(dy) or dy < min_dy:
            continue
        dps = float(r.get("ttm_dps", 0.0) or 0.0)
        dps1y = float(r.get("ttm_dps_1y", 0.0) or 0.0)
        if not (np.isfinite(dps) and dps > 0 and np.isfinite(dps1y) and dps1y > 0):
            continue
        elig_specs.append(sp)
        roe3_vals.append(float(r["roe_3y_avg"]) if pd.notna(r.get("roe_3y_avg")) else np.nan)
        dy_vals.append(dy)
        v250 = r.get("vol250")
        nvol_vals.append(-float(v250) if pd.notna(v250) else np.nan)

    if len(elig_specs) < min_valid_abort:
        print(f"Warning: [hs300_div] only {len(elig_specs)} stocks qualified (<{min_valid_abort}); aborting reset to keep previous pool.")
        return []

    sc = (
        _pct_rank_1d(np.asarray(roe3_vals, dtype=float), 0.0)
        + _pct_rank_1d(np.asarray(dy_vals, dtype=float), 0.0)
        + _pct_rank_1d(np.asarray(nvol_vals, dtype=float), 0.5)
    ) / 3.0
    ordered = [elig_specs[int(k)] for k in np.argsort(-sc)]
    if len(ordered) <= pool_size:
        return ordered

    chosen: list[AssetSpec] = []
    chosen_codes: set[str] = set()
    sec_cnt: dict[str, int] = {}
    top_buf = {s.code for s in ordered[:buf_rank]}
    prev_set = set(prev_pool_codes)

    for sp in ordered:
        if len(chosen) >= pool_size:
            break
        if sp.code in prev_set and sp.code in top_buf and sec_cnt.get(sp.sector, 0) < max_per_sec:
            chosen.append(sp)
            chosen_codes.add(sp.code)
            sec_cnt[sp.sector] = sec_cnt.get(sp.sector, 0) + 1
    for sp in ordered:
        if len(chosen) >= pool_size:
            break
        if sp.code not in chosen_codes and sec_cnt.get(sp.sector, 0) < max_per_sec:
            chosen.append(sp)
            chosen_codes.add(sp.code)
            sec_cnt[sp.sector] = sec_cnt.get(sp.sector, 0) + 1
    return chosen


def _next_reset_hint(signal_date: str) -> str:
    try:
        dt = datetime.strptime(signal_date[:10], "%Y-%m-%d").date()
    except Exception:
        return "每年 1月 / 5月"
    if dt.month < 5:
        return f"{dt.year}-05 首个交易日"
    return f"{dt.year + 1}-01 首个交易日"


def _trading_days_between(all_dates: list[str], start_d: str, end_d: str) -> int:
    if not start_d or end_d <= start_d:
        return 0
    return sum(1 for d in all_dates if start_d < d <= end_d)


def evaluate_hs300_live_signals(
    ds: dict[str, Any],
    pool_specs: list[AssetSpec],
    prev_state: dict[str, Any] | None = None,
    *,
    live_quotes: dict[str, dict[str, Any]] | None = None,
    as_of_date: str | None = None,
    pool_reset_tag: str = "2026-05",
    pool_reset_today: bool = False,
    params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Strictly causal live signal evaluator matching F2_Dvol22_16."""
    p = {**DEFAULT_HS300_DIV_PARAMS, **(params or {})}
    st = prev_state or {}

    top_k = int(p["top_k"])
    buf_k = int(p["buffer_k"])
    max_per_sec = int(p["max_per_sector"])
    rebal_days = int(p["rebal_days"])
    max_w = float(p["max_single_weight"])
    ret90_cap = float(p["ret90_no_chase"])
    dd_win = int(p["dd_brake_window"])
    dd_in = float(p["dd_brake_trigger"])
    dd_out = float(p["dd_brake_release"])
    dd_scale = float(p["dd_brake_scale"])
    dv_win = int(p["dvol_window"])
    dv_hi = float(p["dvol_trigger"])
    dv_lo = float(p["dvol_release"])

    frames: dict[str, pd.DataFrame] = {}
    for sp in pool_specs:
        if sp.code in ds["assets"]:
            frames[sp.code] = enrich_hs300_features(sp, ds, live_quotes=live_quotes, as_of_date=as_of_date)

    active_specs = [sp for sp in pool_specs if sp.code in frames and not frames[sp.code].empty]
    all_dates = sorted(set().union(*[set(frames[s.code]["date"].astype(str).str[:10]) for s in active_specs]))
    if as_of_date:
        all_dates = [d for d in all_dates if d <= as_of_date]
    if not all_dates:
        raise RuntimeError("No trading dates available for HS300 active pool.")
    sig_date = all_dates[-1]

    # --- 1. Chain-linked 20-stock pool index & daily return history (idempotent on same-day re-run) ---
    idx_hist: dict[str, float] = {str(k)[:10]: float(v) for k, v in (st.get("pool_index_history") or {}).items()}
    ret_hist: dict[str, float] = {str(k)[:10]: float(v) for k, v in (st.get("pool_ret_history") or {}).items()}

    def _pool_ret_on(dt_s: str) -> float:
        rs = []
        for sp in active_specs:
            df = frames[sp.code]
            sub = df[df["date"].astype(str).str[:10] == dt_s]
            if not sub.empty:
                rv = float(sub["ret1"].iloc[-1])
                if np.isfinite(rv):
                    rs.append(rv)
        return float(np.mean(rs)) if rs else 0.0

    # Seed if empty using last ~320 days
    if not idx_hist:
        seed_dates = all_dates[-320:]
        lvl = 1.0
        for d in seed_dates:
            pr = _pool_ret_on(d)
            lvl *= (1.0 + pr)
            idx_hist[d] = round(lvl, 8)
            ret_hist[d] = round(pr, 8)
    else:
        max_prev_d = max(idx_hist.keys())
        # Fill any new dates strictly after max_prev_d
        new_dates = [d for d in all_dates if d > max_prev_d]
        for d in new_dates:
            prev_key = max(k for k in idx_hist.keys() if k < d)
            pr = _pool_ret_on(d)
            idx_hist[d] = round(float(idx_hist[prev_key]) * (1.0 + pr), 8)
            ret_hist[d] = round(pr, 8)
        # Recompute sig_date idempotently from strictly earlier day (handles intraday quote updates!)
        if sig_date in idx_hist:
            earlier = [k for k in idx_hist.keys() if k < sig_date]
            if earlier:
                prev_key = max(earlier)
                pr_today = _pool_ret_on(sig_date)
                idx_hist[sig_date] = round(float(idx_hist[prev_key]) * (1.0 + pr_today), 8)
                ret_hist[sig_date] = round(pr_today, 8)

    # Trim histories to keep state compact
    idx_keys_sorted = sorted(k for k in idx_hist.keys() if k <= sig_date)
    idx_hist = {k: idx_hist[k] for k in idx_keys_sorted[-400:]}
    ret_keys_sorted = sorted(k for k in ret_hist.keys() if k <= sig_date)
    ret_hist = {k: ret_hist[k] for k in ret_keys_sorted[-80:]}

    # --- 2. Dual Pure-Cash Shields (P1 dd250 brake + F2 dvol20 breaker) ---
    idx_vals = [idx_hist[k] for k in sorted(idx_hist.keys())]
    pk_250 = float(max(idx_vals[-dd_win:])) if idx_vals else 1.0
    cur_lvl = float(idx_vals[-1]) if idx_vals else 1.0
    dd_250 = cur_lvl / max(pk_250, 1e-9) - 1.0

    prev_dd_on = bool(st.get("dd_brake_active", False))
    dd_brake_on = prev_dd_on
    if (not prev_dd_on) and dd_250 <= dd_in:
        dd_brake_on = True
    elif prev_dd_on and dd_250 >= dd_out:
        dd_brake_on = False

    r_vals = [ret_hist[k] for k in sorted(ret_hist.keys())][-dv_win:]
    if len(r_vals) >= 10:
        neg = np.minimum(np.asarray(r_vals, dtype=float), 0.0)
        pool_dvol20 = float(np.sqrt(np.mean(neg * neg)) * np.sqrt(252.0))
    else:
        pool_dvol20 = 0.0

    prev_brk_on = bool(st.get("dvol_breaker_active", False))
    dvol_brk_on = prev_brk_on
    if (not prev_brk_on) and pool_dvol20 > dv_hi:
        dvol_brk_on = True
    elif prev_brk_on and pool_dvol20 < dv_lo:
        dvol_brk_on = False

    eq_scale = 0.0 if dvol_brk_on else (dd_scale if dd_brake_on else 1.0)

    # --- 3. Cross-Sectional 3-Pillar Scoring (exact F2 parity, Q2 roe_to_pb_ann) ---
    n_p = len(active_specs)
    rows_raw: list[dict[str, Any]] = []
    for sp in active_specs:
        df = frames[sp.code]
        r = df.iloc[-1]
        r_prev = df.iloc[-2] if len(df) >= 2 else r
        px = float(r["raw_close"])
        prev_px = float(r_prev["raw_close"])
        chg_pct = ((px / prev_px) - 1.0) * 100.0 if prev_px > 0 else 0.0
        l_q = (live_quotes or {}).get(sp.code) if not as_of_date else None
        if l_q and str(l_q.get("quote_date", "")) == sig_date and np.isfinite(l_q.get("chg_pct", np.nan)):
            chg_pct = float(l_q["chg_pct"])
        rows_raw.append({
            "spec": sp,
            "date": str(r["date"])[:10],
            "price": px,
            "chg_pct": chg_pct,
            "vol60": max(float(r.get("vol60", 0.20) or 0.20), 0.10),
            "div_spread": float(r["div_spread"]) if pd.notna(r.get("div_spread")) else np.nan,
            "roe_to_pb_ann": float(r["roe_to_pb_ann"]) if pd.notna(r.get("roe_to_pb_ann")) else np.nan,
            "dy_pct_rank_3y": float(r["dy_pct_rank_3y"]) if pd.notna(r.get("dy_pct_rank_3y")) else 0.5,
            "roe_ann": float(r["roe_ann"]) if pd.notna(r.get("roe_ann")) else np.nan,
            "dps_yoy": float(np.clip(float(r.get("dps_yoy", 0.0) or 0.0), -0.40, 0.60)),
            "dps_yoy_raw": float(r.get("dps_yoy", 0.0) or 0.0),
            "slope_r2": float(r["slope_r2"]) if pd.notna(r.get("slope_r2")) else np.nan,
            "trend_health": float(r["trend_health"]) if pd.notna(r.get("trend_health")) else 0.5,
            "dy_pct": float(r.get("dy_pct", 0.0) or 0.0),
            "ret90": float(r["ret90"]) if pd.notna(r.get("ret90")) else np.nan,
            "pb": float(r["pb"]) if pd.notna(r.get("pb")) else None,
            "payout_ratio": float(r["payout_ratio"]) if pd.notna(r.get("payout_ratio")) else None,
            "fund_ok": bool(r.get("eff_fund_ok", False)),
            "fail_reasons": list(df.attrs.get("fail_reasons") or []),
            "overheated": bool(r.get("overheated", False)),
            "cn10y": float(r.get("cn10y", 0.0) or 0.0),
        })

    p_val = (
        _pct_rank_1d(np.array([x["div_spread"] for x in rows_raw], dtype=float))
        + _pct_rank_1d(np.array([x["roe_to_pb_ann"] for x in rows_raw], dtype=float))
        + np.array([x["dy_pct_rank_3y"] for x in rows_raw], dtype=float)
    ) / 3.0
    p_qual = (
        0.50 * _pct_rank_1d(np.array([x["roe_ann"] for x in rows_raw], dtype=float))
        + 0.50 * _pct_rank_1d(np.array([x["dps_yoy"] for x in rows_raw], dtype=float))
    )
    p_tr = (
        0.50 * _pct_rank_1d(np.array([x["slope_r2"] for x in rows_raw], dtype=float))
        + 0.50 * np.array([x["trend_health"] for x in rows_raw], dtype=float)
    )
    tot_sc = (p_val + p_qual + p_tr) / 3.0

    for i, x in enumerate(rows_raw):
        x["p_val"] = float(p_val[i])
        x["p_qual"] = float(p_qual[i])
        x["p_tr"] = float(p_tr[i])
        x["score"] = float(tot_sc[i])

    # Sort eligible first by score desc, ineligible after by score desc
    elig = [x for x in rows_raw if x["fund_ok"] and np.isfinite(x["score"])]
    elig.sort(key=lambda z: -z["score"])
    inelig = [x for x in rows_raw if not (x["fund_ok"] and np.isfinite(x["score"]))]
    inelig.sort(key=lambda z: -z["score"] if np.isfinite(z["score"]) else 0.0)

    rank_pos = {x["spec"].code: idx + 1 for idx, x in enumerate(elig)}
    by_code = {x["spec"].code: x for x in rows_raw}

    # --- 4. Holding Selection & Weighting (Rebalance vs Intra-period) ---
    prev_signals = st.get("signals") or []
    prev_target_map = {s["code"]: float(s.get("target_weight", 0.0)) for s in prev_signals}
    prev_raw_map = dict(st.get("raw_weights") or {})
    if not prev_raw_map:
        prev_raw_map = {s["code"]: float(s.get("raw_weight", s.get("target_weight", 0.0))) for s in prev_signals if float(s.get("raw_weight", s.get("target_weight", 0.0))) > 1e-6}
    prev_held = [c for c, w in prev_raw_map.items() if float(w) > 1e-6]
    prev_trimmed = set(st.get("trimmed_codes") or [])
    last_rebal_date = str(st.get("last_rebal_date") or "")

    # Only compute trading days strictly after last_rebal_date
    days_since_rebal = _trading_days_between(all_dates, last_rebal_date, sig_date) if last_rebal_date else rebal_days
    is_first_run = not bool(prev_signals)
    is_same_rebal_day = (last_rebal_date == sig_date)
    is_rebal = is_first_run or pool_reset_today or (not is_same_rebal_day and days_since_rebal >= rebal_days)

    cur_raw: dict[str, float] = {}
    cur_trimmed: set[str] = set()
    trap_exits: list[str] = []
    hot_trims: list[str] = []
    exclude_sc = bool(p.get("exclude_star_chinext", False))
    sc_forced_switch = bool(exclude_sc and any(is_star_or_chinext(c) for c in prev_held))

    if is_rebal or sc_forced_switch:
        new_last_rebal = sig_date if is_rebal else last_rebal_date
        cur_raw, cur_trimmed, hot_trims = _select_top4_raw_weights(
            elig, by_code, rank_pos, prev_held, p, exclude_sc=exclude_sc
        )
        if is_rebal:
            days_since_rebal = 0
    else:
        new_last_rebal = last_rebal_date
        cur_raw = {c: float(w) for c, w in prev_raw_map.items() if float(w) > 1e-6}
        cur_trimmed = set(prev_trimmed)
        pool_code_set = set(by_code.keys())
        for c in list(cur_raw.keys()):
            if (c not in pool_code_set) or (not by_code[c]["fund_ok"]):
                cur_raw.pop(c, None)
                cur_trimmed.discard(c)
                trap_exits.append(c)
        for c in list(cur_raw.keys()):
            if (c not in cur_trimmed) and by_code[c]["overheated"] and cur_raw[c] > 1e-6:
                freed = cur_raw[c] * 0.5
                cur_raw[c] *= 0.5
                cur_trimmed.add(c)
                hot_trims.append(c)
                non_hot = [k for k in cur_raw if k != c and (k not in cur_trimmed) and cur_raw[k] > 1e-6]
                if non_hot:
                    sub = np.array([cur_raw[k] for k in non_hot], dtype=float)
                    upd = np.minimum(sub + freed * (sub / sub.sum()), max_w)
                    for k, v in zip(non_hot, upd):
                        cur_raw[k] = float(v)

    days_to_next = max(0, rebal_days - days_since_rebal)

    # --- 5. Format Output Signals & Detect Events ---
    ordered_all = elig + inelig
    signals: list[dict[str, Any]] = []
    for idx, x in enumerate(ordered_all, start=1):
        sp = x["spec"]
        c = sp.code
        rw = float(cur_raw.get(c, 0.0))
        tw = round(rw * eq_scale, 4)
        no_chase = bool(np.isfinite(x["ret90"]) and x["ret90"] >= ret90_cap and c not in cur_raw)
        too_exp = bool(float(p.get("max_share_price", 300.0)) > 0 and float(x["price"]) > float(p.get("max_share_price", 300.0)))
        if not x["fund_ok"]:
            tier, tier_cn, color = "TRAP", "🚫排雷剔除", "#991b1b"
        elif c in cur_raw and dvol_brk_on:
            tier, tier_cn, color = "BREAKER_CASH", "🚨熔断空仓(原核心)", "#dc2626"
        elif c in cur_raw and dd_brake_on:
            tier, tier_cn, color = "BRAKE_HOLD", "🛡️半仓核心(P1)", "#0284c7"
        elif c in cur_raw and c in cur_trimmed:
            tier, tier_cn, color = "TRIM_HOLD", "✂️超涨减半持有", "#ea580c"
        elif c in cur_raw:
            tier, tier_cn, color = "TOP4_HOLD", "🟢Top4核心持有", "#0891b2"
        elif exclude_sc and is_star_or_chinext(c):
            tier, tier_cn, color = "NO_BOARD_ACCESS", "🔒双创板跳过(仅主板)", "#64748b"
        elif too_exp:
            tier, tier_cn, color = "TOO_EXPENSIVE", "💰1手超3万跳过", "#64748b"
        elif x["overheated"]:
            tier, tier_cn, color = "OVERHEATED", "⚠️过热不追高", "#ea580c"
        elif no_chase:
            tier, tier_cn, color = "NO_CHASE", "⏳90日≥20%不追", "#d97706"
        elif rank_pos.get(c, 999) <= buf_k:
            tier, tier_cn, color = "BUFFER", f"🟡缓冲观察(前{buf_k})", "#ca8a04"
        else:
            tier, tier_cn, color = "WATCH", "⚪池内观察", "#64748b"

        t_lbl = "双均线多头" if x["trend_health"] >= 0.99 else ("单均线震荡" if x["trend_health"] >= 0.49 else "均线弱势")
        pb_s = f"PB={x['pb']:.2f}" if x["pb"] is not None else "PB=-"
        roe_s = f"年化ROE={x['roe_ann']:.1f}%" if np.isfinite(x["roe_ann"]) else "年化ROE=-"
        r2p_s = f"ROE/PB={x['roe_to_pb_ann']:.1f}%" if np.isfinite(x["roe_to_pb_ann"]) else "ROE/PB=-"
        po_s = f"派息率={x['payout_ratio']*100:.0f}%" if x["payout_ratio"] is not None else "银行豁免"
        sr2_v = x["slope_r2"] if np.isfinite(x["slope_r2"]) else 0.0
        reason = (
            f"三柱[{int(round(x['p_val']*100))}/{int(round(x['p_qual']*100))}/{int(round(x['p_tr']*100))}] | "
            f"股息{x['dy_pct']:.2f}%(分位{int(round(x['dy_pct_rank_3y']*100))}%, 同比{x['dps_yoy_raw']*100:+.0f}%) | "
            f"90日{(x['ret90']*100 if np.isfinite(x['ret90']) else 0.0):+.1f}% | "
            f"{pb_s} {roe_s} {r2p_s} ({po_s}) | {t_lbl}(斜率R²={sr2_v:+.2f}) | 波动{x['vol60']*100:.1f}%"
        )
        if x["fail_reasons"]:
            reason += " | 剔除:" + "·".join(x["fail_reasons"])

        signals.append({
            "code": c,
            "symbol": sp.symbol,
            "name": sp.name,
            "pool": "HS300_DIV",
            "sector": sp.sector,
            "board": board_label(c),
            "is_bank": bool(sp.is_bank),
            "date": x["date"],
            "price": round(x["price"], 2),
            "chg_pct": round(x["chg_pct"], 2),
            "tier": tier,
            "tier_cn": tier_cn,
            "color": color,
            "raw_weight": round(rw, 4),
            "target_weight": tw,
            "rank": idx,
            "pool_score": round(x["score"], 3) if np.isfinite(x["score"]) else 0.0,
            "p_value_pct": int(round(x["p_val"] * 100)),
            "p_qual_pct": int(round(x["p_qual"] * 100)),
            "p_trend_pct": int(round(x["p_tr"] * 100)),
            "dy_pct": round(x["dy_pct"], 2),
            "dy_pct_rank_3y_pct": int(round(x["dy_pct_rank_3y"] * 100)),
            "div_spread": round(x["div_spread"], 2) if np.isfinite(x["div_spread"]) else 0.0,
            "dps_yoy_pct": round(x["dps_yoy_raw"] * 100.0, 1),
            "ret90_pct": round(x["ret90"] * 100.0, 1) if np.isfinite(x["ret90"]) else 0.0,
            "overheated": bool(x["overheated"]),
            "is_trimmed": bool(c in cur_trimmed),
            "no_chase_blocked": no_chase,
            "too_expensive": too_exp,
            "pb": round(x["pb"], 2) if x["pb"] is not None else None,
            "roe_ann": round(x["roe_ann"], 1) if np.isfinite(x["roe_ann"]) else None,
            "roe_to_pb_ann": round(x["roe_to_pb_ann"], 1) if np.isfinite(x["roe_to_pb_ann"]) else None,
            "payout_pct": round(x["payout_ratio"] * 100.0, 0) if x["payout_ratio"] is not None else None,
            "slope_r2": round(sr2_v, 2),
            "vol60_pct": round(x["vol60"] * 100.0, 1),
            "fund_ok": bool(x["fund_ok"]),
            "fail_reasons": x["fail_reasons"],
            "reason": reason,
        })

    # Bond macro date
    bonds_df = ds["bonds"]
    bond_date = str(bonds_df["date"].iloc[-1])[:10] if not bonds_df.empty else ""
    cn10y = float(bonds_df["cn10y"].iloc[-1]) if not bonds_df.empty else 0.0

    # Events detection
    triggered: list[dict[str, Any]] = []
    if not is_first_run:
        if pool_reset_today:
            triggered.append({
                "code": "POOL_RESET",
                "symbol": "000300",
                "name": f"沪深300动态池换血({pool_reset_tag})",
                "sector": "半年度池",
                "event_type": "🔄动态池换血",
                "tier_cn": "🔄动态池换血",
                "color": "#0284c7",
                "prev_weight": prev_state.get("target_equity_exposure", 1.0) if prev_state else 1.0,
                "target_weight": eq_scale,
                "reason": f"按每年1/5月首日规则重置 Top20 动态母池（期次 {pool_reset_tag}）",
            })
        if dvol_brk_on != prev_brk_on:
            prev_exp = 0.0 if prev_brk_on else (dd_scale if prev_dd_on else 1.0)
            triggered.append({
                "code": "BREAKER",
                "symbol": "DVOL22",
                "name": "20日下行波动急杀熔断",
                "sector": "风控护盾",
                "event_type": "🚨急杀熔断清仓" if dvol_brk_on else "🟢急杀熔断解除",
                "tier_cn": "🚨急杀熔断" if dvol_brk_on else "🟢熔断解除",
                "color": "#dc2626" if dvol_brk_on else "#059669",
                "prev_weight": prev_exp,
                "target_weight": eq_scale,
                "reason": f"池20日下行波动率 {pool_dvol20*100:.2f}%（触发>22%清仓 / <16%恢复）",
            })
        elif dd_brake_on != prev_dd_on:
            prev_exp = dd_scale if prev_dd_on else 1.0
            triggered.append({
                "code": "DD_BRAKE",
                "symbol": "DD12",
                "name": "P1 250日回撤刹车",
                "sector": "风控护盾",
                "event_type": "🛡️回撤刹车半仓" if dd_brake_on else "🟢回撤刹车解除",
                "tier_cn": "🛡️回撤刹车" if dd_brake_on else "🟢刹车解除",
                "color": "#0284c7" if dd_brake_on else "#059669",
                "prev_weight": prev_exp,
                "target_weight": eq_scale,
                "reason": f"链式池250日回撤 {dd_250*100:.2f}%（触发≤-12%半仓 / ≥-6%恢复）",
            })
        if is_rebal and not pool_reset_today:
            for s in signals:
                pw = float(prev_target_map.get(s["code"], 0.0))
                cw = float(s["target_weight"])
                if abs(cw - pw) >= 0.03:
                    ev_t = "🟢月度换入" if pw < 0.01 else ("⚪月度换出" if cw < 0.01 else "🔄月度调权")
                    triggered.append({**s, "event_type": ev_t, "prev_weight": pw})
        elif sc_forced_switch:
            for s in signals:
                pw = float(prev_target_map.get(s["code"], 0.0))
                cw = float(s["target_weight"])
                if abs(cw - pw) >= 0.03:
                    ev_t = "🔒双创板切纯主板" if is_star_or_chinext(s["code"]) else ("🟢主板顺延补位" if pw < 0.01 else "🔄权重调整")
                    triggered.append({**s, "event_type": ev_t, "prev_weight": pw})
        else:
            for c in trap_exits:
                s = next((z for z in signals if z["code"] == c), None)
                if s:
                    triggered.append({**s, "event_type": "🚫排雷清仓", "prev_weight": float(prev_target_map.get(c, 0.0))})
            for c in hot_trims:
                if not is_rebal:
                    s = next((z for z in signals if z["code"] == c), None)
                    if s:
                        triggered.append({**s, "event_type": "✂️超涨减半", "prev_weight": float(prev_target_map.get(c, 0.0))})

    # Method-A automatic mainboard-only fallback plan when default mode selects ChiNext/STAR into Top4
    blocked_sc = [s for s in signals if float(s["target_weight"]) >= 0.01 and is_star_or_chinext(s["code"])]
    if (not exclude_sc) and blocked_sc:
        prev_main = [c for c in prev_held if not is_star_or_chinext(c)]
        alt_raw, _, _ = _select_top4_raw_weights(elig, by_code, rank_pos, prev_main, p, exclude_sc=True)
        alt_top4 = []
        sig_by_code = {s["code"]: s for s in signals}
        for c, rw in sorted(alt_raw.items(), key=lambda kv: -kv[1]):
            sb = sig_by_code.get(c)
            if not sb:
                continue
            alt_top4.append({
                "rank": sb["rank"],
                "code": c,
                "symbol": sb["symbol"],
                "name": sb["name"],
                "sector": sb["sector"],
                "board": sb["board"],
                "price": sb["price"],
                "dy_pct": sb["dy_pct"],
                "ret90_pct": sb["ret90_pct"],
                "target_weight": round(float(rw) * eq_scale, 4),
            })
        mainboard_fallback: dict[str, Any] = {
            "has_star_chinext_in_top4": True,
            "blocked_stocks": [
                {"code": s["code"], "symbol": s["symbol"], "name": s["name"], "board": s["board"], "target_weight": s["target_weight"]}
                for s in blocked_sc
            ],
            "alt_top4": alt_top4,
        }
    else:
        mainboard_fallback = {"has_star_chinext_in_top4": False, "blocked_stocks": [], "alt_top4": []}

    return {
        "model_id": MODEL_ID,
        "model_name": MODEL_DISPLAY_NAME,
        "signal_date": sig_date,
        "generated_at_bjt": datetime.now(BJT).strftime("%Y-%m-%d %H:%M:%S"),
        "pool_reset_tag": pool_reset_tag,
        "pool_reset_today": pool_reset_today,
        "next_reset_hint": _next_reset_hint(sig_date),
        "last_rebal_date": new_last_rebal,
        "days_since_rebal": days_since_rebal,
        "days_to_next_rebal": days_to_next,
        "rebal_days": rebal_days,
        "is_rebal_day": bool(is_rebal),
        "exclude_star_chinext": bool(exclude_sc),
        "mainboard_fallback": mainboard_fallback,
        "dd_250_pct": round(dd_250 * 100.0, 2),
        "dd_brake_active": bool(dd_brake_on),
        "pool_dvol20_pct": round(pool_dvol20 * 100.0, 2),
        "dvol_breaker_active": bool(dvol_brk_on),
        "target_equity_exposure": round(eq_scale, 2),
        "macro": {"bond_date": bond_date, "cn10y": round(cn10y, 3)},
        "signals": signals,
        "raw_weights": {k: round(v, 6) for k, v in cur_raw.items()},
        "trimmed_codes": sorted(cur_trimmed),
        "pool_index_history": idx_hist,
        "pool_ret_history": ret_hist,
        "events": {
            "is_init": is_first_run,
            "should_email": bool(triggered) and (not is_first_run),
            "triggered": triggered,
            "top4": [s for s in signals if float(s["target_weight"]) >= 0.01],
        },
    }


def render_hs300_html_page(live_payload: dict[str, Any]) -> Path:
    """Render standalone lightweight HTML view at docs/hs300_div_signals.html."""
    ensure_dirs()
    macro = live_payload.get("macro") or {"bond_date": "-", "cn10y": 0.0}
    sigs = live_payload.get("signals") or []
    top_h = [s for s in sigs if float(s.get("target_weight", 0.0)) >= 0.01]
    avg_dy = float(np.mean([s["dy_pct"] for s in top_h])) if top_h else 0.0
    n_sec = len({s["sector"] for s in top_h})
    dd_pct = float(live_payload.get("dd_250_pct", 0.0))
    dd_on = bool(live_payload.get("dd_brake_active", False))
    dv_pct = float(live_payload.get("pool_dvol20_pct", 0.0))
    dv_on = bool(live_payload.get("dvol_breaker_active", False))
    dd_badge = "🛡️半仓刹车(50%)" if dd_on else "🟢正常满仓"
    dv_badge = "🚨熔断清仓(0%)" if dv_on else "🟢波动正常"
    board_badge = " · 🔒仅主板下单模式" if live_payload.get("exclude_star_chinext") else ""
    mb_fb = live_payload.get("mainboard_fallback") or {}
    fb_html = ""
    if mb_fb.get("has_star_chinext_in_top4"):
        blk_names = "、".join(f"{html.escape(b['name'])}({html.escape(b['symbol'])}·{html.escape(b['board'])})" for b in (mb_fb.get("blocked_stocks") or []))
        alt_rows = "".join(
            f"<tr><td class='center'>#{a['rank']}</td><td><b>{html.escape(a['name'])}</b> ({html.escape(a['symbol'])}) · {html.escape(a['sector'])}</td>"
            f"<td class='num'><b>{float(a['target_weight'])*100:.1f}%</b></td><td class='num'>{a['price']:.2f}</td><td class='num'>{a['dy_pct']:.2f}%</td></tr>"
            for a in (mb_fb.get("alt_top4") or [])
        )
        fb_html = (
            f"<section class='card' style='border-left:4px solid #d97706;background:#fffbeb;'>"
            f"<h2 style='border-left-color:#d97706;'>⚠️ 无双创板权限 · 纯主板替代 Top4 方案</h2>"
            f"<div class='small' style='margin-bottom:8px;'>本期 Top4 含双创板：<b>{blk_names}</b>。若无权限，可按下方纯主板顺延方案跟单（20股池打分标尺不变）；或在 GitHub Variables 设置 <code>HS300_EXCLUDE_STAR_CHINEXT=true</code> 切换仅主板模式。</div>"
            f"<div class='table-wrap'><table><thead><tr><th class='center'>排名</th><th>替代标的</th><th class='num'>权重</th><th class='num'>现价</th><th class='num'>股息率</th></tr></thead><tbody>{alt_rows}</tbody></table></div>"
            f"</section>"
        )

    rows_html = []
    for s in sigs:
        bg = "background:#f0f9ff;" if float(s["target_weight"]) >= 0.01 else ("background:#fef2f2;" if not s["fund_ok"] else "")
        rows_html.append(
            f"<tr style='{bg}'>"
            f"<td class='center'><b>{s['rank']}</b></td>"
            f"<td><b>{html.escape(s['name'])}</b> <span class='muted'>({html.escape(s['symbol'])}) · {html.escape(s['sector'])}</span></td>"
            f"<td class='num'>{s['price']:.2f}<br><span class='muted'>{s['chg_pct']:+.2f}%</span></td>"
            f"<td class='center'><span class='pill' style='background:{s['color']};'>{html.escape(s['tier_cn'])}</span></td>"
            f"<td class='num'><b>{s['target_weight']*100:.1f}%</b></td>"
            f"<td class='num'>{s['dy_pct']:.2f}%<br><span class='muted'>分位 {s['dy_pct_rank_3y_pct']}%</span></td>"
            f"<td class='num'>{s['ret90_pct']:+.1f}%</td>"
            f"<td class='center'>{s['p_value_pct']} / {s['p_qual_pct']} / {s['p_trend_pct']}</td>"
            f"<td class='small'>{html.escape(s['reason'])}</td>"
            f"</tr>"
        )

    cmp_rows = []
    for k in ("8y", "12.5y", "19y"):
        st_k = HS300_VERIFIED_STATS[k]
        s6 = st_k["solo"]
        c7 = st_k["combo7"]
        cmp_rows.append(
            f"<tr><td><b>{st_k['label']}</b></td>"
            f"<td class='num'><b>{s6['cagr']}</b></td><td class='num'>{s6['mdd']}</td>"
            f"<td class='num'>{s6['t2r']}天</td><td class='num'>{s6['p2r']}天" + (f" (最长{s6['uw']}天)" if s6['uw'] > s6['p2r'] else "") + "</td>"
            f"<td class='num'>{s6['sharpe']} / {s6['calmar']}</td>"
            f"<td class='num'><b>{c7['cagr']}</b></td><td class='num'>{c7['mdd']}</td>"
            f"<td class='num'>{c7['t2r']}天</td><td class='num'>{c7['p2r']}天" + (f" (最长{c7['uw']}天)" if c7['uw'] > c7['p2r'] else "") + "</td>"
            f"<td class='num'>{c7['sharpe']} / {c7['calmar']}</td></tr>"
        )

    attrib_rows = []
    for k in ("8y", "12.5y", "19y"):
        ha = HS300_HOLD_ATTRIBUTION[k]
        h, a = ha["holding"], ha["attribution"]
        bar = (
            f'<div style="display:flex;height:14px;width:180px;border-radius:4px;overflow:hidden;background:#e2e8f0;">'
            f'<div style="width:{a["share_price_pct"]}%;background:#0284c7;" title="波动价差 {a["share_price_pct"]}%"></div>'
            f'<div style="width:{a["share_div_pct"]}%;background:#d97706;" title="税后红利 {a["share_div_pct"]}%"></div>'
            f'<div style="width:{a["share_cash_pct"]}%;background:#64748b;" title="纯现金 {a["share_cash_pct"]}%"></div>'
            f'</div>'
        )
        attrib_rows.append(
            f"<tr><td><b>{ha['label']}</b></td>"
            f"<td class='num'><b>{h['avg_hold_td']:.1f}天 (~{h['avg_hold_months']:.1f}月)</b></td>"
            f"<td class='num'>{h['median_hold_td']}天 / {h['max_hold_td']}天</td>"
            f"<td class='num'>{h['pct_over_1y']:.1f}%</td>"
            f"<td class='center'>{bar}</td>"
            f"<td class='num'><b>{a['share_price_pct']:.1f}%</b> ({a['price_net_cagr']:+.2f}%)</td>"
            f"<td class='num'><b>{a['share_div_pct']:.1f}%</b> ({a['div_net_cagr']:+.2f}%)</td>"
            f"<td class='num'>{a['share_cash_pct']:.1f}% ({a['cash_cagr']:+.2f}%)</td>"
            f"<td class='num'>{a['stock_only_price_pct']:.1f}% / {a['stock_only_div_pct']:.1f}%</td></tr>"
        )

    page = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>策略⑥ 沪深300高股息 Top4(Pro) 实时看板</title>
<style>
  body {{ margin:0; padding:20px; background:#f1f5f9; color:#0f172a; font-family:-apple-system,BlinkMacSystemFont,'Segoe UI','Microsoft YaHei',sans-serif; }}
  .wrap {{ max-width:1240px; margin:0 auto; }}
  .top {{ display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:10px; margin-bottom:16px; }}
  h1 {{ margin:0; font-size:21px; }}
  .sub {{ font-size:13px; color:#475569; margin-top:4px; }}
  .btn {{ display:inline-block; padding:7px 14px; background:#0284c7; color:#fff; text-decoration:none; border-radius:6px; font-size:13px; font-weight:600; }}
  .kpis {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(200px,1fr)); gap:12px; margin-bottom:16px; }}
  .kpi {{ background:#fff; border:1px solid #cbd5e1; border-radius:8px; padding:12px 14px; }}
  .kpi-lbl {{ font-size:12px; color:#64748b; }}
  .kpi-val {{ font-size:19px; font-weight:700; margin-top:4px; }}
  .card {{ background:#fff; border:1px solid #cbd5e1; border-radius:10px; padding:16px 18px; margin-bottom:16px; }}
  h2 {{ margin:0 0 10px 0; font-size:16px; border-left:4px solid #0284c7; padding-left:8px; }}
  .table-wrap {{ overflow-x:auto; }}
  table {{ width:100%; border-collapse:collapse; font-size:12.5px; }}
  th, td {{ padding:8px 10px; border-bottom:1px solid #e2e8f0; vertical-align:middle; }}
  th {{ background:#0f172a; color:#fff; text-align:left; white-space:nowrap; }}
  .num {{ text-align:right; white-space:nowrap; }}
  .center {{ text-align:center; white-space:nowrap; }}
  .small {{ font-size:11.5px; color:#334155; }}
  .muted {{ font-size:11px; color:#64748b; }}
  .pill {{ display:inline-block; padding:3px 8px; border-radius:999px; color:#fff; font-weight:700; font-size:11.5px; }}
</style>
</head>
<body>
<div class="wrap">
  <div class="top">
    <div>
      <h1>策略⑥ 沪深300动态20 高股息 Top4 (Pro · 纯现金双盾)</h1>
      <div class="sub">信号日: {html.escape(live_payload['signal_date'])} · 动态池期次: {html.escape(live_payload['pool_reset_tag'])} (下次换血: {html.escape(live_payload['next_reset_hint'])}) · 更新: {html.escape(live_payload['generated_at_bjt'])} BJT{board_badge}</div>
    </div>
    <a class="btn" href="index.html">← 返回 七策略总览看板</a>
  </div>
  <div class="kpis">
    <div class="kpi"><div class="kpi-lbl">10年期国债 ({html.escape(macro['bond_date'])})</div><div class="kpi-val">{macro['cn10y']:.2f}%</div></div>
    <div class="kpi"><div class="kpi-lbl">Top{len(top_h)} 平均股息率</div><div class="kpi-val">{avg_dy:.2f}% <span class="muted">(覆盖 {n_sec} 行业)</span></div></div>
    <div class="kpi"><div class="kpi-lbl">P1 250日回撤刹车 (-12%/-6%)</div><div class="kpi-val">{dd_pct:+.2f}% <span class="muted">· {dd_badge}</span></div></div>
    <div class="kpi"><div class="kpi-lbl">F2 20日下行波动熔断 (22%/16%)</div><div class="kpi-val">{dv_pct:.2f}% <span class="muted">· {dv_badge}</span></div></div>
    <div class="kpi"><div class="kpi-lbl">月度调仓倒计时 (上次 {html.escape(live_payload['last_rebal_date'])})</div><div class="kpi-val">距下次 {live_payload['days_to_next_rebal']} 天</div></div>
  </div>
  {fb_html}
  <section class="card">
    <h2>一、当期沪深300高股息 Top20 动态池完整排位（Top4 / Buf12 / Cap2 / 90日≥20%不追高）</h2>
    <div class="table-wrap"><table>
      <thead><tr><th class="center">排名</th><th>标的 &amp; 行业</th><th class="num">现价</th><th class="center">状态</th><th class="num">目标权重</th><th class="num">股息/分位</th><th class="num">90日</th><th class="center">价/质/趋</th><th>因子拆解 &amp; 排雷</th></tr></thead>
      <tbody>{''.join(rows_html)}</tbody>
    </table></div>
  </section>
  <section class="card">
    <h2>二、多周期严格税后回测（5偏移中位数 · 严格FIFO红利税 + 15bps成本 · 纯现金无债）</h2>
    <div class="table-wrap"><table>
      <thead><tr><th>周期</th><th class="num">⑥年化</th><th class="num">⑥回撤</th><th class="num">⑥回撤修复</th><th class="num">⑥被套天数</th><th class="num">⑥夏普/卡玛</th><th class="num">⑦双核Pro年化</th><th class="num">⑦回撤</th><th class="num">⑦回撤修复</th><th class="num">⑦被套天数</th><th class="num">⑦夏普/卡玛</th></tr></thead>
      <tbody>{''.join(cmp_rows)}</tbody>
    </table></div>
  </section>
  <section class="card">
    <h2>三、平均持股时间与历史收益拆解（波动价差 vs 税后红利 vs 纯现金 · 5偏移中位数）</h2>
    <div class="table-wrap"><table>
      <thead><tr><th>周期</th><th class="num">平均持股时间</th><th class="num">中位 / 最长</th><th class="num">≥1年免税段</th><th class="center">收益来源构成</th><th class="num">股价波动(净)</th><th class="num">税后红利</th><th class="num">纯现金息</th><th class="num">纯股票 波动/红利</th></tr></thead>
      <tbody>{''.join(attrib_rows)}</tbody>
    </table></div>
    <div class="muted" style="margin-top:6px;">说明：蓝=股票价格波动（已扣15bps交易成本），橙=税后现金红利（已扣FIFO红利税），灰=防守空仓期纯现金2.2%计息；三项按 Carino 对数连接严格相加=100%。</div>
  </section>
</div>
</body>
</html>"""
    HS300_DASHBOARD_PATH.write_text(page, encoding="utf-8")
    return HS300_DASHBOARD_PATH


def _expected_semi_annual_reset_tag(ref_date_str: str) -> str:
    yr, mo = ref_date_str[:4], int(ref_date_str[5:7])
    return f"{yr}-05" if mo >= 5 else f"{yr}-01"


def run_hs300_div_cycle(
    *,
    force: bool = False,
    use_cache: bool = True,
    dry_run: bool = False,
    as_of_date: str | None = None,
    exclude_star_chinext: bool | None = None,
    priority_codes: list[str] | None = None,
) -> dict[str, Any]:
    """Top-level daily runner for Strategy 6 (fault-isolated inside paper_trader.py)."""
    ensure_dirs()
    pool_specs, last_reset_tag, last_reset_date = load_active_pool_specs()
    if not pool_specs:
        raise RuntimeError(f"HS300 active pool file missing or empty: {HS300_POOL_STATE_PATH}")

    prev_state: dict[str, Any] = {}
    if HS300_STATE_PATH.exists():
        try:
            prev_state = json.loads(HS300_STATE_PATH.read_text(encoding="utf-8"))
        except Exception:
            prev_state = {}

    if priority_codes is not None:
        eff_priority = [str(c) for c in priority_codes if c]
    else:
        eff_priority = [
            str(k) for k, v in (prev_state.get("raw_weights") or {}).items()
            if float(v or 0.0) > 1e-6
        ]

    now_bjt = datetime.now(BJT)
    ref_date_str = as_of_date or now_bjt.strftime("%Y-%m-%d")
    tag_target = _expected_semi_annual_reset_tag(ref_date_str)
    need_reset = bool(tag_target and ((not last_reset_tag) or (last_reset_tag < tag_target)) and as_of_date is None)

    pool_reset_today = False
    ds: dict[str, Any] | None = None
    live_quotes: dict[str, dict[str, Any]] = {}

    if need_reset:
        print(f"Info: [hs300_div] semi-annual reset window detected ({last_reset_tag or 'none'} -> {tag_target}); attempting fail-safe HS300 pool refresh.")
        try:
            cons = fetch_hs300_constituents(use_cache=False)
            if len(cons) >= 250:
                ds_r, cand_specs, lq_r = fetch_hs300_reset_candidates(cons, pool_specs, priority_codes=eff_priority)
                reset_stats = (ds_r or {}).get("reset_stats") or {}
                total_cand = int(reset_stats.get("total_candidates", len(cand_specs)))
                cov_ratio = float(len(cand_specs)) / max(total_cand, 1) if total_cand > 0 else 1.0
                if len(cand_specs) >= 40 and (total_cand == 0 or cov_ratio >= 0.75):
                    frames_r = {sp.code: enrich_hs300_features(sp, ds_r, live_quotes=lq_r) for sp in cand_specs if sp.code in ds_r["assets"]}
                    new_pool = select_hs300_top20_pool(frames_r, cand_specs, [s.code for s in pool_specs])
                    if len(new_pool) >= DEFAULT_HS300_DIV_PARAMS["pool_min_valid_abort"]:
                        pool_specs = new_pool
                        last_reset_tag = tag_target
                        last_reset_date = ref_date_str
                        pool_reset_today = True
                        ds = ds_r
                        live_quotes = lq_r
                        if not dry_run:
                            save_active_pool_specs(pool_specs, last_reset_tag, last_reset_date, source="semi_annual_reset")
                            pruned_n = prune_inactive_hs300_caches(pool_specs)
                            if pruned_n > 0:
                                print(f"Info: [hs300_div] pruned {pruned_n} inactive candidate cache files.")
                    else:
                        print("Warning: [hs300_div] reset pool <12 valid stocks; keeping previous active pool.")
                        record_data_issue(
                            "ERROR",
                            "hs300_pool_reset",
                            f"策略⑥ {tag_target} 半年动态20池换血未完成",
                            f"筛选有效股不足({len(new_pool)}只<12)；已安全沿用旧池({last_reset_tag})，下个交易日将自动重试",
                            urgent=True,
                        )
                else:
                    record_data_issue(
                        "ERROR",
                        "hs300_pool_reset",
                        f"策略⑥ {tag_target} 半年动态20池换血未完成",
                        f"候选股数据覆盖不足({len(cand_specs)}/{total_cand}只, {cov_ratio*100:.1f}%<75%)；已安全沿用旧池({last_reset_tag})，下个交易日将自动重试",
                        urgent=True,
                    )
            else:
                record_data_issue(
                    "ERROR",
                    "hs300_pool_reset",
                    f"策略⑥ {tag_target} 半年动态20池换血未完成",
                    f"沪深300成分股不足({len(cons)}只<250)；已安全沿用旧池({last_reset_tag})，下个交易日将自动重试",
                    urgent=True,
                )
        except Exception as exc:
            print(f"Warning: [hs300_div] semi-annual reset failed ({exc}); keeping previous active pool safely.")
            record_data_issue(
                "ERROR",
                "hs300_pool_reset",
                f"策略⑥ {tag_target} 半年动态20池换血未完成",
                f"异常: {str(exc)[:180]}；已安全沿用旧池({last_reset_tag})，下个交易日将自动重试",
                urgent=True,
            )

    reset_overdue = bool(tag_target and ((not last_reset_tag) or (last_reset_tag < tag_target)) and as_of_date is None)

    if ds is None:
        ds, live_quotes = load_hs300_active_dataset(
            pool_specs,
            use_cache=use_cache,
            refresh_quotes=(as_of_date is None),
            priority_codes=eff_priority,
        )

    eff_exclude_sc = resolve_exclude_star_chinext(exclude_star_chinext)
    live = evaluate_hs300_live_signals(
        ds,
        pool_specs,
        prev_state,
        live_quotes=live_quotes,
        as_of_date=as_of_date,
        pool_reset_tag=last_reset_tag or "2026-05",
        pool_reset_today=pool_reset_today,
        params={"exclude_star_chinext": eff_exclude_sc},
    )
    live["reset_overdue"] = reset_overdue
    live["expected_reset_tag"] = tag_target if reset_overdue else ""

    if not dry_run:
        state_out = {
            "model_id": MODEL_ID,
            "model_name": MODEL_DISPLAY_NAME,
            "rebal_days": live["rebal_days"],
            "last_signal_date": live["signal_date"],
            "updated_at_bjt": live["generated_at_bjt"],
            "pool_reset_tag": live["pool_reset_tag"],
            "last_pool_reset_date": last_reset_date,
            "reset_overdue": reset_overdue,
            "expected_reset_tag": tag_target if reset_overdue else "",
            "next_reset_hint": live["next_reset_hint"],
            "last_rebal_date": live["last_rebal_date"],
            "days_since_rebal": live["days_since_rebal"],
            "days_to_next_rebal": live["days_to_next_rebal"],
            "dd_250_pct": live["dd_250_pct"],
            "dd_brake_active": live["dd_brake_active"],
            "pool_dvol20_pct": live["pool_dvol20_pct"],
            "dvol_breaker_active": live["dvol_breaker_active"],
            "target_equity_exposure": live["target_equity_exposure"],
            "exclude_star_chinext": live["exclude_star_chinext"],
            "mainboard_fallback": live["mainboard_fallback"],
            "macro": live["macro"],
            "raw_weights": live["raw_weights"],
            "trimmed_codes": live["trimmed_codes"],
            "pool_index_history": live["pool_index_history"],
            "pool_ret_history": live["pool_ret_history"],
            "last_triggered_count": len(live["events"]["triggered"]),
            "signals": live["signals"],
        }
        HS300_STATE_PATH.write_text(json.dumps(state_out, ensure_ascii=False, indent=2), encoding="utf-8")

        # Append idempotently to hs300_div_history.csv
        hist_rows = [
            {
                "date": live["signal_date"],
                "pool_tag": live["pool_reset_tag"],
                "rank": s["rank"],
                "code": s["code"],
                "symbol": s["symbol"],
                "name": s["name"],
                "sector": s["sector"],
                "price": s["price"],
                "dy_pct": s["dy_pct"],
                "ret90_pct": s["ret90_pct"],
                "pool_score": s["pool_score"],
                "target_weight": s["target_weight"],
                "tier": s["tier"],
                "dd_250_pct": live["dd_250_pct"],
                "pool_dvol20_pct": live["pool_dvol20_pct"],
                "eq_scale": live["target_equity_exposure"],
            }
            for s in live["signals"]
        ]
        new_df = pd.DataFrame(hist_rows)
        if HS300_HISTORY_PATH.exists() and HS300_HISTORY_PATH.stat().st_size > 10:
            old_df = pd.read_csv(HS300_HISTORY_PATH, dtype={"symbol": str})
            old_df = old_df[old_df["date"].astype(str) != live["signal_date"]]
            comb = pd.concat([old_df, new_df], ignore_index=True)
        else:
            comb = new_df
        if "symbol" in comb.columns:
            comb["symbol"] = comb["symbol"].astype(str).str.strip().str.zfill(6)
        comb.to_csv(HS300_HISTORY_PATH, index=False)
        render_hs300_html_page(live)

    return {
        "status": "EXECUTED",
        "signal_date": live["signal_date"],
        "triggered_count": len(live["events"]["triggered"]),
        "live": live,
        "events": live["events"],
        "live_quotes": live_quotes,
    }
