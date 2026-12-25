"""Refined, anti-overfitting 20-stock A-share High-Dividend Selection Model (V5 + 鳄鱼两精华 · Top4/Cap2 + 双护盾(广度+急杀熔断) · 月度版).

Pure A-share high-dividend blue-chip architecture (HK strategy removed per user request):
  - Universe: 20 liquid A-share high-dividend leaders across 7 distinct sectors
    (电力公用 / 银行 / 煤炭能源 / 油气能源 / 通信运营 / 交运收租 / 消费家电).
  - Hard Fundamental & Dividend-Sustainability Trap Gate (strictly causal NOTICE_DATE + ex_date):
      * Real yield floor (TTM DY >= 2.0%) & no severe dividend cut (DPS YoY > -40%)
      * Non-banks: ROE > 5%, OCF/NetProfit > 0.50, Net Profit YoY > -30%
      * Banks: ROE > 6%, Net Profit YoY > -18%
  - Equal-Weight 3-Pillar Cross-Sectional Rank (1/3 + 1/3 + 1/3, zero weight curve-fitting):
      1. Value & Safety Margin (1/3): 1/3 Dividend-Bond Spread (DY - CN10Y) + 1/3 PB-ROE Yield (ROE/PB)
         + 1/3 Own 3Y Dividend Yield Percentile [Gator Essence #1]
      2. Dividend Quality & Growth (1/3): 50% ROE + 50% 1Y Dividend Growth (DPS YoY)
      3. Institutional Trend Smoothness (1/3): 50% Slope*R^2 (120d) + 50% MA120/MA250 Health
  - Institutional Portfolio Construction + Gator Essence #2 + Dual Shield (Breadth + Downside-Vol Breaker):
      * Top 4 holdings with Top 7 Rank Buffer (hysteresis band cuts turnover & noise)
      * Sector diversification cap: max 2 stocks per industry
      * Monthly (20 trading days) scheduled cadence + immediate intra-period trap exit
      * Dual Shield (drawdown & crash defense):
          1) Market Breadth Shield (slow bear): when <35% of the 20-stock universe closes above MA120,
             scale target equity exposure down to 50% (remaining 50% stays in cash / money-fund yield)
          2) Downside-Volatility Breaker (crash): when the 20-stock pool's 20d annualized downside
             semi-deviation exceeds 24%, cut target equity exposure to 0% cash; restore once it falls <18%
      * Overheated ("lost dividend halo"): DY in bottom 20% of own 3Y history AND 90d return >= +30%:
        never initiate fresh buys; halve existing holding (keep half base) and rotate freed half to
        non-overheated peers (both on rebalance days and intra-period).
      * Inverse-Volatility (1/vol60) risk-balanced weights (single stock capped at 35%)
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

from etf_quant.ah_data_fetcher import (
    A_DIV_UNIVERSE,
    AssetSpec,
    fetch_ah_live_quotes,
    load_all_ah_datasets,
)
from etf_quant.config import DOCS_DIR, PAPER_DIR, REPORTS_DIR, ensure_dirs
from etf_quant.csi_dividend import load_csi_dividend_dataset
from etf_quant.paper_trader import send_smtp_email

BJT = timezone(timedelta(hours=8))

AH_STATE_PATH = PAPER_DIR / "ah_signal_state.json"
AH_HISTORY_PATH = PAPER_DIR / "ah_signal_history.csv"
AH_VALIDATION_JSON_PATH = REPORTS_DIR / "ah_signal_validation.json"
AH_VALIDATION_MD_PATH = REPORTS_DIR / "ah_signal_validation.md"
AH_DASHBOARD_PATH = DOCS_DIR / "ah_signals.html"

MODEL_DISPLAY_NAME = "V5 + 鳄鱼两精华 · Top4/Cap2 + 双护盾(广度+急杀熔断 · 20交易日)"
MODEL_ID = "v5_gator2_top4_breadth_20d"

# Clean, round, economically grounded parameters (ZERO grid-searched magic decimals)
DEFAULT_DIV_PARAMS: dict[str, Any] = {
    "top_k": 4,               # Hold Top 4 high-dividend leaders out of 20
    "buffer_k": 7,            # Keep existing holdings while still inside Top 7 (anti-churn hysteresis)
    "max_per_sector": 2,      # Hard sector cap: at most 2 stocks from any single industry
    "rebal_days": 20,         # Monthly (~1 month / 20 trading days) cadence
    "ma_mid": 120,            # ~6 months medium cycle line & Slope*R^2 window
    "ma_long": 250,           # ~1 year bull/bear line
    "max_single_weight": 0.35,# Inverse-volatility single-stock cap
    "breadth_min": 0.35,      # Market breadth shield trigger: <35% of 20 leaders above MA120
    "breadth_def_scale": 0.50,# Defensive equity scale when breadth shield activates (50% equity / 50% cash)
    "dvol_window": 20,        # 20-trading-day endogenous pool downside semi-deviation window
    "dvol_breaker_hi": 0.24,  # Trigger emergency 0% cash breaker when 20-stock pool dvol20 > 24%
    "dvol_breaker_lo": 0.18,  # Release emergency breaker once pool dvol20 cools < 18% (hysteresis)
    "min_dy_pct": 2.0,        # Minimum TTM cash dividend yield (%)
    "max_dps_cut": -0.40,     # Exclude stocks whose TTM DPS dropped >40% YoY
    "dy_rank_win": 756,       # ~3 years rolling window for own DY historical percentile
    "dy_rank_min_periods": 120,
    "hot_dy_rank_max": 0.20,  # Overheated: DY compressed into bottom 20% of own 3Y history
    "hot_ret90_min": 0.30,    # AND surged >= +30% in last 90 trading days
}


def _rolling_pct_rank(series: pd.Series, win: int = 756, min_p: int = 120) -> pd.Series:
    """Strictly causal rolling percentile rank in [0, 1] of s[t] vs s[t-win+1..t]."""
    arr = series.to_numpy(dtype=np.float64)
    n = len(arr)
    out = np.full(n, np.nan, dtype=np.float64)
    for i in range(n):
        lo = max(0, i - win + 1)
        seg = arr[lo : i + 1]
        valid = seg[~np.isnan(seg)]
        if len(valid) >= min_p and not np.isnan(arr[i]):
            out[i] = float(np.mean(valid <= arr[i]))
    return pd.Series(out, index=series.index)


def _calc_slope_r2(series: pd.Series, win: int = 120) -> pd.Series:
    """Strictly causal log-price annualized slope * R^2 (institutional trend smoothness)."""
    y = np.log(series.clip(lower=1e-6)).to_numpy(dtype=np.float64)
    n = len(y)
    out = np.zeros(n, dtype=np.float64)
    if win < 10 or n < win:
        return pd.Series(out, index=series.index)
    x = np.arange(win, dtype=np.float64)
    x = x - x.mean()
    xx = float((x * x).sum())
    for i in range(win - 1, n):
        seg = y[i - win + 1 : i + 1]
        yc = seg - seg.mean()
        xy = float((x * yc).sum())
        yy = float((yc * yc).sum())
        if yy <= 1e-12:
            continue
        out[i] = (xy / xx) * 252.0 * ((xy * xy) / (xx * yy))
    return pd.Series(out, index=series.index)


def _compute_causal_ttm_dps(dates: pd.Series, div_df: pd.DataFrame) -> np.ndarray:
    """Strictly causal trailing-12M DPS per share using ex_date <= t and report_date window."""
    n = len(dates)
    out = np.zeros(n, dtype=np.float64)
    if div_df is None or div_df.empty:
        return out

    work = div_df.dropna(subset=["ex_date", "dps_rmb"]).copy()
    if work.empty:
        return out
    work["ex_dt"] = pd.to_datetime(work["ex_date"].astype(str).str[:10], format="%Y-%m-%d", errors="coerce")
    work["dps_num"] = pd.to_numeric(work["dps_rmb"], errors="coerce")
    work = work[work["ex_dt"].notna() & np.isfinite(work["dps_num"]) & (work["dps_num"] > 0.0)].copy()
    if work.empty:
        return out
    work["rep_dt"] = pd.to_datetime(work["report_date"], errors="coerce").fillna(work["ex_dt"])
    work = work.sort_values("ex_dt").reset_index(drop=True)

    ex_ns = work["ex_dt"].to_numpy(dtype="datetime64[D]")
    rep_ns = work["rep_dt"].to_numpy(dtype="datetime64[D]")
    dps_arr = work["dps_num"].to_numpy(dtype=np.float64)
    date_ns = pd.to_datetime(dates).to_numpy(dtype="datetime64[D]")

    for i, d in enumerate(date_ns):
        paid_mask = ex_ns <= d
        if not paid_mask.any():
            continue
        paid_reps = rep_ns[paid_mask]
        paid_dps = dps_arr[paid_mask]
        latest_rep = paid_reps.max()
        cutoff = latest_rep - np.timedelta64(364, "D")
        out[i] = float(paid_dps[(paid_reps > cutoff) & (paid_reps <= latest_rep)].sum())
    return out


def _append_live_quote_row(
    kline_df: pd.DataFrame,
    quote: dict[str, Any] | None,
) -> pd.DataFrame:
    """Causally append or update today's live intraday quote onto daily K-line DataFrame."""
    df = kline_df.copy()
    if df is None or df.empty or not quote:
        return df
    try:
        px = float(quote.get("price", 0.0))
    except (TypeError, ValueError):
        return df
    if not (np.isfinite(px) and px > 0.0):
        return df
    q_date = str(quote.get("quote_date", ""))
    if len(q_date) != 10:
        return df

    def _fin(val: Any, default: float) -> float:
        try:
            f = float(val)
            return f if (np.isfinite(f) and f > 0.0) else default
        except (TypeError, ValueError):
            return default

    prev_c = _fin(quote.get("prev_close"), 0.0)
    open_p = _fin(quote.get("open"), px)
    high_p = _fin(quote.get("high"), px)
    low_p = _fin(quote.get("low"), px)
    vol = _fin(quote.get("volume"), 0.0)
    turnover = _fin(quote.get("turnover"), 0.0)
    last_date = str(df["date"].iloc[-1])[:10]

    if q_date < last_date:
        return df

    if q_date == last_date:
        base_idx = -2 if len(df) >= 2 else -1
        prev_raw = prev_c if prev_c > 0 else float(df["raw_close"].iloc[base_idx])
        prev_hfq = float(df["close"].iloc[base_idx]) if base_idx == -2 else float(df["close"].iloc[-1])
        scale = prev_hfq / prev_raw if prev_raw > 0 else 1.0
        idx = df.index[-1]
        df.loc[idx, "raw_open"] = open_p
        df.loc[idx, "raw_close"] = px
        df.loc[idx, "raw_high"] = high_p
        df.loc[idx, "raw_low"] = low_p
        df.loc[idx, "open"] = open_p * scale
        df.loc[idx, "close"] = px * scale
        df.loc[idx, "high"] = high_p * scale
        df.loc[idx, "low"] = low_p * scale
        if vol > 0:
            df.loc[idx, "volume"] = vol
        if turnover > 0:
            df.loc[idx, "turnover"] = turnover
        return df

    prev_raw = prev_c if prev_c > 0 else float(df["raw_close"].iloc[-1])
    prev_hfq = float(df["close"].iloc[-1])
    scale = prev_hfq / prev_raw if prev_raw > 0 else 1.0
    new_row = {
        "date": q_date,
        "raw_open": open_p,
        "raw_close": px,
        "raw_high": high_p,
        "raw_low": low_p,
        "volume": vol if vol > 0 else float(df["volume"].iloc[-1]),
        "open": open_p * scale,
        "close": px * scale,
        "high": high_p * scale,
        "low": low_p * scale,
        "turnover": turnover if turnover > 0 else float(df["turnover"].iloc[-1]),
    }
    return pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)


def build_stock_features(
    spec: AssetSpec,
    datasets: dict[str, Any],
    *,
    params: dict[str, Any] | None = None,
    live_quotes: dict[str, dict[str, Any]] | None = None,
) -> pd.DataFrame:
    """Build strictly causal daily features & fundamental trap gate for one A-share dividend stock."""
    p = dict(DEFAULT_DIV_PARAMS)
    if params:
        p.update(params)

    ma_m, ma_l = int(p["ma_mid"]), int(p["ma_long"])
    min_dy = float(p["min_dy_pct"])
    max_cut = float(p["max_dps_cut"])

    bonds = datasets["bonds"].copy()
    bonds["dt"] = pd.to_datetime(bonds["date"])
    bonds = bonds.sort_values("dt")

    item = datasets["assets"][spec.code]
    live_q = (live_quotes or {}).get(spec.code)

    kl = _append_live_quote_row(item["kline"], live_q)
    df = kl[["date", "close", "raw_close", "turnover"]].copy()
    df["dt"] = pd.to_datetime(df["date"])
    df = df.sort_values("dt").reset_index(drop=True)
    df = pd.merge_asof(df, bonds[["dt", "cn10y"]], on="dt", direction="backward")
    df["cn10y"] = df["cn10y"].ffill().bfill()

    ret1 = df["close"].pct_change().fillna(0.0)
    df["ret1"] = ret1
    df["vol60"] = (ret1.rolling(60, min_periods=20).std() * np.sqrt(252.0)).fillna(0.20).clip(lower=0.10)
    df["ma_mid"] = df["close"].rolling(ma_m, min_periods=min(ma_m, 60)).mean()
    df["ma_long"] = df["close"].rolling(ma_l, min_periods=min(ma_l, 120)).mean()
    df["ret90"] = df["close"] / df["close"].shift(90).clip(lower=1e-6) - 1.0
    df["trend_health"] = ((df["close"] > df["ma_mid"]).astype(float) + (df["close"] > df["ma_long"]).astype(float)) / 2.0
    df["slope_r2"] = _calc_slope_r2(df["close"], ma_m)

    # Strictly causal TTM dividend yield, 1-year dividend growth & 3Y own DY percentile
    df["ttm_dps"] = _compute_causal_ttm_dps(df["date"], item["dividends"])
    dps_1y = df["ttm_dps"].shift(252)
    df["dps_yoy"] = np.where(dps_1y > 1e-6, df["ttm_dps"] / dps_1y - 1.0, 0.0)
    df["dy_pct"] = np.where(df["raw_close"] > 0, (df["ttm_dps"] / df["raw_close"]) * 100.0, 0.0)
    if live_q and not np.isnan(live_q.get("dy_pct", np.nan)) and float(live_q["dy_pct"]) > 0:
        if float(df["dy_pct"].iloc[-1]) <= 0.01:
            df.loc[df.index[-1], "dy_pct"] = float(live_q["dy_pct"])
    df["div_spread"] = df["dy_pct"] - df["cn10y"]
    df["dy_pct_rank_3y"] = _rolling_pct_rank(
        df["dy_pct"].replace(0.0, np.nan),
        win=int(p.get("dy_rank_win", 756)),
        min_p=int(p.get("dy_rank_min_periods", 120)),
    ).fillna(0.5)
    df["overheated"] = (
        (df["dy_pct_rank_3y"] <= float(p.get("hot_dy_rank_max", 0.20)))
        & (df["ret90"].fillna(0.0) >= float(p.get("hot_ret90_min", 0.30)))
    ).astype(bool)

    # Strictly causal quarterly financials via NOTICE_DATE
    fin = item["financials"].copy()
    if not fin.empty:
        fin["dt"] = pd.to_datetime(fin["notice_date"])
        fin = fin.sort_values("dt").drop_duplicates(subset=["dt"], keep="last")
        df = pd.merge_asof(
            df,
            fin[["dt", "eps", "bps", "roe", "profit_yoy", "ocf_to_np"]],
            on="dt",
            direction="backward",
        )
    else:
        for c in ("eps", "bps", "roe", "profit_yoy", "ocf_to_np"):
            df[c] = np.nan

    df["pb"] = np.where(df["bps"] > 0, df["raw_close"] / df["bps"], np.nan)
    df["roe_to_pb"] = np.where((df["pb"] > 0.1) & df["roe"].notna(), df["roe"] / df["pb"], np.nan)

    # Hard Fundamental & Dividend-Sustainability Trap Gate
    no_div_cut = df["dps_yoy"] > max_cut
    has_yield = df["dy_pct"] >= min_dy
    if spec.is_bank:
        ok_mask = (df["roe"].fillna(10.0) > 6.0) & (df["profit_yoy"].fillna(0.0) > -18.0) & no_div_cut & has_yield
    else:
        ok_mask = (
            (df["roe"].fillna(10.0) > 5.0)
            & (df["ocf_to_np"].fillna(1.0) > 0.50)
            & (df["profit_yoy"].fillna(0.0) > -30.0)
            & no_div_cut
            & has_yield
        )
    df["fund_ok"] = ok_mask.astype(bool)

    # Human-readable failure reason on latest row if excluded
    reasons = []
    r_last = df.iloc[-1]
    if float(r_last["dy_pct"]) < min_dy:
        reasons.append(f"股息率<{min_dy:.1f}%")
    if float(r_last["dps_yoy"]) <= max_cut:
        reasons.append(f"分红大幅缩水({float(r_last['dps_yoy'])*100:+.0f}%)")
    if spec.is_bank:
        if pd.notna(r_last["roe"]) and float(r_last["roe"]) <= 6.0:
            reasons.append(f"ROE过低({float(r_last['roe']):.1f}%)")
        if pd.notna(r_last["profit_yoy"]) and float(r_last["profit_yoy"]) <= -18.0:
            reasons.append(f"净利下滑({float(r_last['profit_yoy']):+.1f}%)")
    else:
        if pd.notna(r_last["roe"]) and float(r_last["roe"]) <= 5.0:
            reasons.append(f"ROE过低({float(r_last['roe']):.1f}%)")
        if pd.notna(r_last["ocf_to_np"]) and float(r_last["ocf_to_np"]) <= 0.50:
            reasons.append(f"现金流不足(OCF/NP={float(r_last['ocf_to_np']):.2f})")
        if pd.notna(r_last["profit_yoy"]) and float(r_last["profit_yoy"]) <= -30.0:
            reasons.append(f"净利大幅下滑({float(r_last['profit_yoy']):+.1f}%)")
    df.attrs["fail_reasons"] = reasons
    return df


def run_div_selection_history(
    frames: dict[str, pd.DataFrame],
    *,
    specs: list[AssetSpec] | None = None,
    params: dict[str, Any] | None = None,
    start_date: str = "2019-01-01",
    end_date: str | None = None,
    rebal_offset: int = 0,
) -> dict[str, Any]:
    """Compute strictly causal V5 + Gator2 + Market Breadth Shield monthly scores, Top-4+Buffer+Cap2 holdings, and weights."""
    p = dict(DEFAULT_DIV_PARAMS)
    if params:
        p.update(params)

    top_k = int(p["top_k"])
    buffer_k = int(p["buffer_k"])
    max_per_sec = int(p["max_per_sector"])
    rebal_days = int(p["rebal_days"])
    max_w = float(p["max_single_weight"])
    breadth_min = float(p.get("breadth_min", 0.35))
    breadth_def_scale = float(p.get("breadth_def_scale", 0.50))
    dvol_win = int(p.get("dvol_window", 20))
    dvol_hi = float(p.get("dvol_breaker_hi", 0.24))
    dvol_lo = float(p.get("dvol_breaker_lo", 0.18))

    use_specs = specs if specs is not None else A_DIV_UNIVERSE
    codes = [s.code for s in use_specs]
    sec_map = {s.code: s.sector for s in use_specs}
    dates = sorted(
        d
        for d in set().union(*[set(frames[c]["date"].astype(str)) for c in codes])
        if d >= start_date and (end_date is None or d <= end_date)
    )

    ret_mat = pd.DataFrame(index=dates, columns=codes, dtype=float)
    vol_mat = pd.DataFrame(index=dates, columns=codes, dtype=float)
    fund_mat = pd.DataFrame(False, index=dates, columns=codes)
    hot_mat = pd.DataFrame(False, index=dates, columns=codes)
    ma120_ok_mat = pd.DataFrame(False, index=dates, columns=codes)
    feat_names = ["div_spread", "roe_to_pb", "dy_pct_rank_3y", "roe", "dps_yoy", "slope_r2", "trend_health"]
    mats = {k: pd.DataFrame(index=dates, columns=codes, dtype=float) for k in feat_names}

    for c in codes:
        df = frames[c].set_index("date")
        elig = df.index[120:] if len(df) > 120 else df.index
        ret_mat[c] = df["close"].pct_change().reindex(dates)
        vol_mat[c] = df["vol60"].reindex(dates).ffill().fillna(0.20)
        fund_mat[c] = (df["fund_ok"] & df.index.isin(elig)).reindex(dates, fill_value=False).astype(bool)
        hot_mat[c] = (df["overheated"] & df.index.isin(elig)).reindex(dates, fill_value=False).astype(bool)
        ma120_ok_mat[c] = (df["ma_mid"].notna() & (df["close"] > df["ma_mid"])).reindex(dates, fill_value=False).astype(bool)
        for k in feat_names:
            mats[k][c] = df[k].where(df.index.isin(elig), np.nan).reindex(dates)

    breadth120 = ma120_ok_mat.mean(axis=1)
    shield_active = (breadth120 < breadth_min) if (breadth_min > 0 and breadth_def_scale < 0.999) else pd.Series(False, index=dates)

    # Endogenous 20-stock pool 20d downside semi-deviation hysteresis circuit breaker (strictly causal)
    # Uses ONLY stocks listed on each day (NaN excluded from row mean).
    pool_r = ret_mat.mean(axis=1).fillna(0.0)
    pool_dvol20 = np.sqrt((np.minimum(pool_r, 0.0) ** 2).rolling(dvol_win, min_periods=10).mean() * 252.0).fillna(0.0)
    brk_flags: list[bool] = []
    if dvol_hi > 0:
        _act = False
        for _dv in pool_dvol20.to_numpy(dtype=np.float64):
            if (not _act) and _dv > dvol_hi:
                _act = True
            elif _act and _dv < dvol_lo:
                _act = False
            brk_flags.append(_act)
        dvol_breaker_active = pd.Series(brk_flags, index=dates, dtype=bool)
    else:
        dvol_breaker_active = pd.Series(False, index=dates, dtype=bool)

    def _cs_rank(mat: pd.DataFrame) -> pd.DataFrame:
        return mat.rank(axis=1, pct=True, ascending=True).fillna(0.5)

    # Equal-Weight 3-Pillar Cross-Sectional Score (1/3 + 1/3 + 1/3 — ZERO weight fitting!)
    #   Gator Essence #1: Own 3Y DY percentile inside Value & Safety Margin pillar
    p_value = (_cs_rank(mats["div_spread"]) + _cs_rank(mats["roe_to_pb"]) + mats["dy_pct_rank_3y"].fillna(0.5)) / 3.0
    p_qual = 0.50 * _cs_rank(mats["roe"]) + 0.50 * _cs_rank(mats["dps_yoy"].clip(-0.40, 0.60))
    p_trend = 0.50 * _cs_rank(mats["slope_r2"]) + 0.50 * mats["trend_health"].fillna(0.5)
    score_mat = (p_value + p_qual + p_trend) / 3.0

    w_mat = pd.DataFrame(0.0, index=dates, columns=codes)
    cur_held: list[str] = []
    cur_w = pd.Series(0.0, index=codes)
    trimmed_flags: set[str] = set()
    rebal_dates: list[str] = []

    for i, d in enumerate(dates):
        if i == 0 or (i - rebal_offset) % rebal_days == 0:
            rebal_dates.append(d)
            row = score_mat.loc[d].dropna()
            elig_codes = [c for c in row.index if bool(fund_mat.loc[d, c])]
            ranked = list(row.loc[elig_codes].sort_values(ascending=False).index) if elig_codes else []
            rank_pos = {c: idx + 1 for idx, c in enumerate(ranked)}

            selected: list[str] = []
            sec_cnt: dict[str, int] = {}

            # 1. Retain current holdings still within Rank Buffer (Top 9) and Sector Cap (max 2/sector)
            for c in cur_held:
                if c in rank_pos and rank_pos[c] <= buffer_k:
                    sn = sec_map[c]
                    if sec_cnt.get(sn, 0) < max_per_sec:
                        selected.append(c)
                        sec_cnt[sn] = sec_cnt.get(sn, 0) + 1
                if len(selected) >= top_k:
                    break

            # 2. Fill remaining slots by highest composite rank; Gator discipline: NEVER initiate fresh buy on overheated stock
            for c in ranked:
                if len(selected) >= top_k:
                    break
                if c in selected or bool(hot_mat.loc[d, c]):
                    continue
                sn = sec_map[c]
                if sec_cnt.get(sn, 0) < max_per_sec:
                    selected.append(c)
                    sec_cnt[sn] = sec_cnt.get(sn, 0) + 1

            cur_held = selected
            trimmed_flags = set()
            cur_w = pd.Series(0.0, index=codes)
            if selected:
                iv = 1.0 / vol_mat.loc[d, selected].clip(lower=0.10)
                alloc = (iv / iv.sum()).clip(upper=max_w)
                alloc = alloc / alloc.sum()
                # Gator Essence #2: if a retained holding is overheated, halve its weight & rotate freed half to non-hot peers
                freed = 0.0
                non_hot: list[str] = []
                for c in selected:
                    if bool(hot_mat.loc[d, c]):
                        freed += float(alloc.loc[c]) * 0.5
                        alloc.loc[c] *= 0.5
                        trimmed_flags.add(c)
                    else:
                        non_hot.append(c)
                if freed > 0 and non_hot:
                    sub = alloc.loc[non_hot]
                    alloc.loc[non_hot] = (sub + freed * (sub / sub.sum())).clip(upper=max_w)
                    alloc = alloc / alloc.sum()
                cur_w.loc[selected] = alloc
        else:
            # Intra-period hard trap defense: immediately drop a holding if fundamentals collapse
            for c in list(cur_held):
                if not bool(fund_mat.loc[d, c]):
                    cur_w[c] = 0.0
                    cur_held.remove(c)
                    trimmed_flags.discard(c)
            # Intra-period Gator Essence #2: halve untrimmed holding if it surges >=30% & DY drops to bottom 20%
            for c in list(cur_held):
                if c not in trimmed_flags and bool(hot_mat.loc[d, c]) and cur_w[c] > 0.01:
                    freed = float(cur_w[c]) * 0.5
                    cur_w[c] *= 0.5
                    trimmed_flags.add(c)
                    peers = [q for q in cur_held if q != c and q not in trimmed_flags and cur_w[q] > 0]
                    if peers:
                        pw = cur_w.loc[peers]
                        cur_w.loc[peers] = (pw + freed * (pw / pw.sum())).clip(upper=max_w)
        # Keep base cur_w unscaled so exiting breaker / breadth shield restores full weight cleanly
        if bool(dvol_breaker_active.loc[d]):
            eff_w = cur_w * 0.0
        elif bool(shield_active.loc[d]):
            eff_w = cur_w * breadth_def_scale
        else:
            eff_w = cur_w
        w_mat.loc[d] = eff_w

    return {
        "dates": dates,
        "w_mat": w_mat,
        "ret_mat": ret_mat,
        "score_mat": score_mat,
        "p_value": p_value,
        "p_qual": p_qual,
        "p_trend": p_trend,
        "fund_mat": fund_mat,
        "hot_mat": hot_mat,
        "ma120_ok_mat": ma120_ok_mat,
        "breadth120": breadth120,
        "shield_active": shield_active,
        "pool_dvol20": pool_dvol20,
        "dvol_breaker_active": dvol_breaker_active,
        "trimmed_codes": sorted(trimmed_flags),
        "rebal_dates": rebal_dates,
    }


# =============================================================================
# BACKTEST & 5-LAYER ANTI-OVERFITTING VALIDATION SUITE
# =============================================================================
def _calc_perf_metrics(nav: pd.Series, exec_w: pd.Series) -> dict[str, float]:
    rets = nav.pct_change().dropna()
    n = len(rets)
    if n < 20:
        return {"total_ret": 0.0, "cagr": 0.0, "vol": 0.0, "sharpe": 0.0, "max_dd": 0.0, "calmar": 0.0, "avg_pos": 0.0}
    total_ret = float(nav.iloc[-1] / nav.iloc[0] - 1.0)
    years = n / 252.0
    cagr = (1.0 + total_ret) ** (1.0 / max(years, 0.1)) - 1.0
    vol = float(rets.std() * np.sqrt(252.0))
    sharpe = (float(rets.mean()) * 252.0) / vol if vol > 1e-8 else 0.0
    dd = nav / nav.cummax() - 1.0
    max_dd = float(dd.min())
    calmar = cagr / abs(max_dd) if abs(max_dd) > 1e-6 else 0.0
    return {
        "total_ret": round(total_ret, 4),
        "cagr": round(cagr, 4),
        "vol": round(vol, 4),
        "sharpe": round(sharpe, 3),
        "max_dd": round(max_dd, 4),
        "calmar": round(calmar, 3),
        "avg_pos": round(float(exec_w.mean()), 3),
    }


def _build_true_tr_mat(
    ds: dict[str, Any],
    frames: dict[str, pd.DataFrame],
    specs: list[AssetSpec],
    dates: list[str],
) -> pd.DataFrame:
    """Compute true ex-date cash-dividend total return matrix using raw_close + div_rmb."""
    codes = [s.code for s in specs]
    true_r = pd.DataFrame(0.0, index=dates, columns=codes, dtype=float)
    if not dates:
        return true_r
    d0, d1 = dates[0], dates[-1]
    for sp in specs:
        c = sp.code
        df = frames[c].set_index("date")
        raw = df["raw_close"].reindex(dates).ffill()
        div_s = pd.Series(0.0, index=dates, dtype=float)
        ddf = ds["assets"][c].get("dividends")
        if ddf is not None and not ddf.empty:
            work = ddf.dropna(subset=["ex_date", "dps_rmb"]).copy()
            work["ex_date"] = work["ex_date"].astype(str).str[:10]
            for ex, dps in work.groupby("ex_date")["dps_rmb"].sum().items():
                if d0 <= ex <= d1 and float(dps) > 0:
                    mapped = next((dt for dt in dates if dt >= ex), None)
                    if mapped is not None:
                        div_s.loc[mapped] += float(dps)
        tr = (raw + div_s) / raw.shift(1) - 1.0
        true_r[c] = tr.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return true_r


def _compute_fifo_after_tax_nav(
    ds: dict[str, Any],
    frames: dict[str, pd.DataFrame],
    specs: list[AssetSpec],
    w_mat: pd.DataFrame,
    ret_mat: pd.DataFrame,
    dates: list[str],
    *,
    cost_rate: float = 0.0015,
    cash_yield_annual: float = 0.022,
) -> pd.Series:
    """Compute strict CSDC FIFO differential dividend-tax after-tax NAV series.

    Tax tiers on sell date (calendar holding days from buy lot):
      - <= 30 days: 20%
      - 31..365 days: 10%
      - > 365 days: 0%
    Adjusts FIFO lots ONLY on actual trade days (avoids spurious daily drift turnover).
    """
    codes = [s.code for s in specs]
    if not dates:
        return pd.Series(dtype=float)
    exec_w = w_mat.reindex(dates).shift(1).fillna(0.0)
    raw_mat = pd.DataFrame(index=dates, columns=codes, dtype=float)
    div_mat = pd.DataFrame(0.0, index=dates, columns=codes, dtype=float)
    d0, d1 = dates[0], dates[-1]
    for sp in specs:
        c = sp.code
        df_c = frames[c].set_index("date")
        raw_mat[c] = df_c["raw_close"].reindex(dates).ffill().bfill()
        ddf = ds["assets"][c].get("dividends")
        if ddf is not None and not ddf.empty:
            work = ddf.dropna(subset=["ex_date", "dps_rmb"]).copy()
            work["ex_date"] = work["ex_date"].astype(str).str[:10]
            for ex, dps in work.groupby("ex_date")["dps_rmb"].sum().items():
                if d0 <= ex <= d1 and float(dps) > 0:
                    mapped = next((dt for dt in dates if dt >= ex), None)
                    if mapped is not None:
                        div_mat.loc[mapped, c] += float(dps)

    daily_cash_r = (1.0 + cash_yield_annual) ** (1.0 / 252.0) - 1.0
    dt_objs = [pd.Timestamp(d) for d in dates]
    rm_vals = ret_mat.reindex(dates)[codes].fillna(0.0).to_numpy()
    ew_vals = exec_w[codes].to_numpy()
    raw_vals = raw_mat[codes].to_numpy()
    div_vals = div_mat[codes].to_numpy()

    # FIFO lots per stock: list of [buy_dt, shares, unpaid_dps_sum]
    lots: dict[int, list[list[Any]]] = {j: [] for j in range(len(codes))}
    nav = 1.0
    nav_arr = np.empty(len(dates), dtype=float)
    prev_w = np.zeros(len(codes), dtype=float)
    for i in range(len(dates)):
        dt = dt_objs[i]
        w_cur = ew_vals[i]
        dw_row = float(np.abs(w_cur - prev_w).sum())
        cw = max(0.0, 1.0 - float(w_cur.sum()))
        day_r_pre = float((w_cur * rm_vals[i]).sum()) + cw * daily_cash_r - dw_row * cost_rate

        tax_today = 0.0
        if dw_row > 1e-6:
            for j in range(len(codes)):
                if abs(w_cur[j] - prev_w[j]) <= 1e-6:
                    continue
                px_ref = raw_vals[i - 1, j] if (i > 0 and raw_vals[i - 1, j] > 0) else raw_vals[i, j]
                if not np.isfinite(px_ref) or px_ref <= 0:
                    continue
                target_sh = (w_cur[j] * nav) / px_ref if w_cur[j] > 1e-9 else 0.0
                cur_sh = sum(lot[1] for lot in lots[j])
                diff_sh = target_sh - cur_sh
                if diff_sh > 1e-12:
                    b_dt = dt_objs[i - 1] if i > 0 else dt
                    lots[j].append([b_dt, diff_sh, 0.0])
                elif diff_sh < -1e-12:
                    to_sell = -diff_sh
                    new_lots: list[list[Any]] = []
                    for lot in lots[j]:
                        if to_sell <= 1e-12:
                            new_lots.append(lot)
                            continue
                        take = min(lot[1], to_sell)
                        rem = lot[1] - take
                        to_sell -= take
                        if lot[2] > 0.0:
                            hold_days = (dt - lot[0]).days
                            rate = 0.20 if hold_days <= 30 else (0.10 if hold_days <= 365 else 0.00)
                            tax_today += take * lot[2] * rate
                        if rem > 1e-12:
                            new_lots.append([lot[0], rem, lot[2]])
                    lots[j] = new_lots

        for j in range(len(codes)):
            dps = div_vals[i, j]
            if dps > 0.0 and lots[j]:
                for lot in lots[j]:
                    lot[2] += dps

        nav = max(1e-6, nav * (1.0 + day_r_pre) - tax_today)
        nav_arr[i] = nav
        prev_w = w_cur
    return pd.Series(nav_arr, index=dates, dtype=float)


def _eval_portfolio(
    ds: dict[str, Any],
    params: dict[str, Any],
    *,
    cost_rate: float = 0.0015,
    rebal_offset: int = 0,
    specs: list[AssetSpec] | None = None,
    cached_frames: dict[str, pd.DataFrame] | None = None,
    use_true_tr: bool = False,
    cash_yield_annual: float = 0.022,
    true_ret_cache: pd.DataFrame | None = None,
) -> dict[str, Any]:
    use_specs = specs if specs is not None else A_DIV_UNIVERSE
    frames = (
        cached_frames
        if cached_frames is not None
        else {sp.code: build_stock_features(sp, ds, params=params) for sp in use_specs}
    )
    rot = run_div_selection_history(
        frames,
        specs=use_specs,
        params=params,
        start_date="2019-01-01",
        rebal_offset=rebal_offset,
    )
    w_mat = rot["w_mat"]
    if use_true_tr:
        codes = [s.code for s in use_specs]
        ret_mat = (
            true_ret_cache[codes]
            if true_ret_cache is not None
            else _build_true_tr_mat(ds, frames, use_specs, rot["dates"])
        )
    else:
        ret_mat = rot["ret_mat"]
    exec_w = w_mat.shift(1).fillna(0.0)
    dw = exec_w.diff().abs().fillna(0.0).sum(axis=1)
    to_yr = float(dw.sum() / max(len(rot["dates"]) / 252.0, 0.1))
    if use_true_tr:
        port_nav = _compute_fifo_after_tax_nav(
            ds,
            frames,
            use_specs,
            w_mat,
            ret_mat,
            rot["dates"],
            cost_rate=cost_rate,
            cash_yield_annual=cash_yield_annual,
        )
        port_r = port_nav.pct_change().fillna(0.0)
    else:
        port_r = (exec_w * ret_mat.fillna(0.0)).sum(axis=1) - dw * cost_rate
    bh_r = ret_mat.mean(axis=1).fillna(0.0)

    def _seg(rs: pd.Series, rb: pd.Series, ws: pd.Series) -> tuple[dict[str, float], dict[str, float]]:
        return (
            _calc_perf_metrics((1.0 + rs).cumprod(), ws),
            _calc_perf_metrics((1.0 + rb).cumprod(), pd.Series(1.0, index=rb.index)),
        )

    full_s, full_b = _seg(port_r, bh_r, exec_w.sum(axis=1))
    full_s["turnover_yr"] = round(to_yr, 2)
    m1 = port_r.index <= "2022-12-31"
    m2 = port_r.index >= "2023-01-01"
    early_s, early_b = _seg(port_r[m1], bh_r[m1], exec_w.sum(axis=1)[m1])
    oos_s, oos_b = _seg(port_r[m2], bh_r[m2], exec_w.sum(axis=1)[m2])
    yr_rets: dict[str, float] = {}
    for yr in sorted(set(str(d)[:4] for d in port_r.index)):
        sub = port_r[port_r.index.str.startswith(yr)]
        if len(sub) >= 10:
            yr_rets[yr] = round(float((1.0 + sub).prod() - 1.0), 4)
    return {
        "full_strategy": full_s,
        "full_buy_hold": full_b,
        "early_strategy": early_s,
        "early_buy_hold": early_b,
        "oos_strategy": oos_s,
        "oos_buy_hold": oos_b,
        "years": yr_rets,
    }


def _avg_offset_evals(
    ds: dict[str, Any],
    params: dict[str, Any],
    *,
    offsets: tuple[int, ...] = (0, 4, 8, 12, 16),
    cost_rate: float = 0.0015,
    cached_frames: dict[str, pd.DataFrame] | None = None,
    use_true_tr: bool = False,
    true_ret_cache: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Average portfolio metrics across 5 evenly-spaced monthly start-day offsets."""
    runs = [
        _eval_portfolio(
            ds,
            params,
            cost_rate=cost_rate,
            rebal_offset=off,
            cached_frames=cached_frames,
            use_true_tr=use_true_tr,
            true_ret_cache=true_ret_cache,
        )
        for off in offsets
    ]

    def _avg_dict(key: str) -> dict[str, float]:
        fields = runs[0][key].keys()
        return {f: round(float(np.mean([r[key][f] for r in runs])), 4) for f in fields}

    years_avg = {
        yr: round(float(np.mean([r["years"][yr] for r in runs if yr in r["years"]])), 4)
        for yr in runs[0]["years"]
    }
    return {
        "full_strategy": _avg_dict("full_strategy"),
        "full_buy_hold": runs[0]["full_buy_hold"],
        "early_strategy": _avg_dict("early_strategy"),
        "early_buy_hold": runs[0]["early_buy_hold"],
        "oos_strategy": _avg_dict("oos_strategy"),
        "oos_buy_hold": runs[0]["oos_buy_hold"],
        "years": years_avg,
        "cagr_min": round(min(r["full_strategy"]["cagr"] for r in runs), 4),
        "cagr_max": round(max(r["full_strategy"]["cagr"] for r in runs), 4),
    }


def run_validation_suite(
    datasets: dict[str, Any] | None = None,
    use_cache: bool = True,
) -> dict[str, Any]:
    """Run 5-layer anti-overfitting validation on Top4/Cap2 + Market Breadth Shield (20d) in both true TR and hfq."""
    ds = datasets if datasets is not None else load_all_ah_datasets(use_cache=use_cache)
    base_frames = {sp.code: build_stock_features(sp, ds, params=DEFAULT_DIV_PARAMS) for sp in A_DIV_UNIVERSE}
    dates_all = sorted(
        d for d in set().union(*[set(base_frames[c]["date"].astype(str)) for c in base_frames]) if d >= "2019-01-01"
    )
    true_ret_cache = _build_true_tr_mat(ds, base_frames, A_DIV_UNIVERSE, dates_all)
    base_res = _eval_portfolio(ds, DEFAULT_DIV_PARAMS, cached_frames=base_frames)
    offsets = (0, 4, 8, 12, 16)
    avg5_res = _avg_offset_evals(ds, DEFAULT_DIV_PARAMS, offsets=offsets, cached_frames=base_frames)
    avg5_true_res = _avg_offset_evals(
        ds,
        DEFAULT_DIV_PARAMS,
        offsets=offsets,
        cached_frames=base_frames,
        use_true_tr=True,
        true_ret_cache=true_ret_cache,
    )

    # CSI Dividend Index (H00922) Total Return benchmark for reference
    csi_bench: dict[str, Any] = {}
    try:
        csi = load_csi_dividend_dataset(use_cache=True)
        csi = csi[csi.index >= "2019-01-01"]
        cr = csi["tr_close"].pct_change().fillna(0.0)
        m1 = cr.index <= "2022-12-31"
        m2 = cr.index >= "2023-01-01"
        csi_bench = {
            "full": _calc_perf_metrics((1.0 + cr).cumprod(), pd.Series(1.0, index=cr.index)),
            "early": _calc_perf_metrics((1.0 + cr[m1]).cumprod(), pd.Series(1.0, index=cr[m1].index)),
            "oos": _calc_perf_metrics((1.0 + cr[m2]).cumprod(), pd.Series(1.0, index=cr[m2].index)),
            "years": {
                yr: round(float((1.0 + cr[cr.index.str.startswith(yr)]).prod() - 1.0), 4)
                for yr in sorted(set(str(d)[:4] for d in cr.index))
                if len(cr[cr.index.str.startswith(yr)]) >= 10
            },
        }
    except Exception:
        pass

    # Layer 2: +-20% Parameter Perturbation + Ablation + Double Transaction Cost Stress Test (5-offset avg)
    f_fast = {sp.code: build_stock_features(sp, ds, params={**DEFAULT_DIV_PARAMS, "ma_mid": 96, "ma_long": 200}) for sp in A_DIV_UNIVERSE}
    f_slow = {sp.code: build_stock_features(sp, ds, params={**DEFAULT_DIV_PARAMS, "ma_mid": 144, "ma_long": 300}) for sp in A_DIV_UNIVERSE}
    perturbs: list[tuple[str, dict[str, pd.DataFrame], dict[str, Any], float]] = [
        ("Top4/Buf7/Cap2 + 双护盾 (当前上线)", base_frames, {}, 0.0015),
        ("Top4/Buf7/Cap2 无护盾 (对照)", base_frames, {"breadth_min": 0.0, "breadth_def_scale": 1.0}, 0.0015),
        ("Top6/Buf9/Cap2 无护盾 (上一版)", base_frames, {"top_k": 6, "buffer_k": 9, "max_single_weight": 0.30, "breadth_min": 0.0, "breadth_def_scale": 1.0}, 0.0015),
        ("Top3/Buf6/Cap1 + 广度护盾", base_frames, {"top_k": 3, "buffer_k": 6, "max_per_sector": 1, "max_single_weight": 0.40}, 0.0015),
        ("Bi-Monthly Cadence (40d)", base_frames, {"rebal_days": 40}, 0.0015),
        ("MA Faster (-20%: 96/200)", f_fast, {"ma_mid": 96, "ma_long": 200}, 0.0015),
        ("MA Slower (+20%: 144/300)", f_slow, {"ma_mid": 144, "ma_long": 300}, 0.0015),
        ("Double Cost Stress (30bps one-way!)", base_frames, {}, 0.0030),
    ]
    stress_rows = []
    for lbl, fr, ov, cr in perturbs:
        cfg = dict(DEFAULT_DIV_PARAMS)
        cfg.update(ov)
        r = _avg_offset_evals(ds, cfg, offsets=offsets, cost_rate=cr, cached_frames=fr)
        rt = _avg_offset_evals(
            ds,
            cfg,
            offsets=offsets,
            cost_rate=cr,
            cached_frames=fr,
            use_true_tr=True,
            true_ret_cache=true_ret_cache,
        )
        stress_rows.append(
            {
                "scenario": lbl,
                "cagr": r["full_strategy"]["cagr"],
                "sharpe": r["full_strategy"]["sharpe"],
                "max_dd": r["full_strategy"]["max_dd"],
                "calmar": r["full_strategy"]["calmar"],
                "turnover_yr": r["full_strategy"]["turnover_yr"],
                "early_cagr": r["early_strategy"]["cagr"],
                "oos_cagr": r["oos_strategy"]["cagr"],
                "oos_sharpe": r["oos_strategy"]["sharpe"],
                "true_cagr": rt["full_strategy"]["cagr"],
                "true_sharpe": rt["full_strategy"]["sharpe"],
                "true_max_dd": rt["full_strategy"]["max_dd"],
                "true_calmar": rt["full_strategy"]["calmar"],
                "true_oos_cagr": rt["oos_strategy"]["cagr"],
            }
        )

    # Layer 3: Rebalance Calendar Start-Day Offset Anti-Luck Check (0/4/8/12/16d)
    offset_rows = []
    for off in offsets:
        ro = _eval_portfolio(ds, DEFAULT_DIV_PARAMS, rebal_offset=off, cached_frames=base_frames)
        rto = _eval_portfolio(
            ds,
            DEFAULT_DIV_PARAMS,
            rebal_offset=off,
            cached_frames=base_frames,
            use_true_tr=True,
            true_ret_cache=true_ret_cache,
        )
        offset_rows.append(
            {
                "offset": off,
                "cagr": ro["full_strategy"]["cagr"],
                "sharpe": ro["full_strategy"]["sharpe"],
                "max_dd": ro["full_strategy"]["max_dd"],
                "true_cagr": rto["full_strategy"]["cagr"],
                "true_sharpe": rto["full_strategy"]["sharpe"],
                "true_max_dd": rto["full_strategy"]["max_dd"],
            }
        )

    # Layer 4: Leave-One-Sector-Out Jackknife (drop each of the 7 industries one by one)
    sectors = sorted(set(s.sector for s in A_DIV_UNIVERSE))
    sector_jk = []
    for sec in sectors:
        sub_u = [s for s in A_DIV_UNIVERSE if s.sector != sec]
        rj = _eval_portfolio(ds, DEFAULT_DIV_PARAMS, specs=sub_u, cached_frames=base_frames)
        sector_jk.append(
            {
                "dropped_sector": sec,
                "strat_cagr": rj["full_strategy"]["cagr"],
                "bh_cagr": rj["full_buy_hold"]["cagr"],
                "strat_sharpe": rj["full_strategy"]["sharpe"],
                "bh_sharpe": rj["full_buy_hold"]["sharpe"],
                "strat_dd": rj["full_strategy"]["max_dd"],
                "bh_dd": rj["full_buy_hold"]["max_dd"],
            }
        )

    out = {
        "model_name": MODEL_DISPLAY_NAME,
        "model_id": MODEL_ID,
        "generated_at_bjt": datetime.now(BJT).strftime("%Y-%m-%d %H:%M:%S"),
        "params": DEFAULT_DIV_PARAMS,
        "universe_size": len(A_DIV_UNIVERSE),
        "sectors": sectors,
        "portfolio": avg5_res,
        "portfolio_true_tr": avg5_true_res,
        "portfolio_offset0": base_res,
        "csi_dividend_bench": csi_bench,
        "stress_tests": stress_rows,
        "rebal_offsets": offset_rows,
        "sector_jackknife": sector_jk,
    }
    ensure_dirs()
    AH_VALIDATION_JSON_PATH.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    _write_validation_markdown(out)
    return out


def _write_validation_markdown(val: dict[str, Any]) -> None:
    p = val["portfolio"]
    pt = val.get("portfolio_true_tr") or {}
    csi = val.get("csi_dividend_bench") or {}
    lines = [
        f"# A股高股息 20 龙头选股模型验证报告 ({val.get('model_name', MODEL_DISPLAY_NAME)})",
        "",
        f"- 生成时间: `{val['generated_at_bjt']} BJT`",
        "- 战略聚焦: 纯 **A 股 7 大行业 20 只高股息核心龙头**（电力公用 / 银行 / 煤炭 / 油气 / 通信 / 交运收租 / 消费家电）。",
        "- 核心规则: 严格因果（`NOTICE_DATE` 公告日 + 除息日 + `T+1` 执行 + 单边 `15bps` 成本）；**1/3 价值安全垫（含鳄鱼精华①自身 3 年股息率历史分位） + 1/3 分红质量 + 1/3 平滑趋势（`Slope*R²` + 双均线）**，叠加 **Top4 持股 / Top7 缓冲 / 单行业≤2只 / 月度（20交易日）调仓 / 双护盾（MA120 慢熊广度<35%降至半仓 + 20股池20日下行波动>24%急杀熔断空仓/<18%恢复） / 鳄鱼精华②超涨失光环减半轮换 + 反波动配权（单股上限35%）**。",
        "- 双口径透明度: 同时呈现 **真实含息·税后口径（`raw_close + 除息日现金分红 - 中国结算FIFO差异化红利税(≤30天20%/31-365天10%/>365天0%) + 现金 2.2% 年化`）** 与 **保守 `hfq` 复权口径**（5 组均匀错位起始日 0/4/8/12/16 平均）。",
        "",
    ]
    if pt:
        lines.extend([
            "## 一（A）、真实含息·税后全收益口径（`raw_close + 除息分红 - 严格FIFO红利税 + 现金2.2%`，5偏移均值）",
            "",
            "| 区间 | **Top4+双护盾(含息税后)** | 20股等权(含息) | 中证红利(H00922) | **策略夏普** | **策略回撤** | **Calmar** | 平均权益仓位 |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ])
        for seg, slabel in (("full", "全样本 2019-2026"), ("early", "前半段 2019-2022"), ("oos", "样本外 2023-2026")):
            ms, mb = pt[f"{seg}_strategy"], pt[f"{seg}_buy_hold"]
            mc = csi.get(seg, {})
            c_ret = f"{mc['cagr']*100:+.2f}%" if mc else "-"
            lines.append(
                f"| {slabel} | **{ms['cagr']*100:+.2f}%** | {mb['cagr']*100:+.2f}% | {c_ret} | "
                f"**{ms['sharpe']:.2f}** | **{ms['max_dd']*100:.2f}%** | **{ms['calmar']:.2f}** | {ms['avg_pos']*100:.1f}% |"
            )
        lines.append("")

    lines.extend([
        "## 一（B）、保守 `hfq` 口径绩效对比（腾讯后复权，5偏移均值）",
        "",
        "| 区间 | **Top4+双护盾(hfq)** | 20股等权(hfq) | 中证红利(H00922) | **策略夏普** | 20股夏普 | 中证红利夏普 | **策略最大回撤** | 20股回撤 | 中证红利回撤 |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for seg, slabel in (("full", "全样本 2019-2026"), ("early", "前半段 2019-2022"), ("oos", "样本外 2023-2026")):
        ms = p[f"{seg}_strategy"]
        mb = p[f"{seg}_buy_hold"]
        mc = csi.get(seg, {})
        c_ret = f"{mc['cagr']*100:+.2f}%" if mc else "-"
        c_sh = f"{mc['sharpe']:.2f}" if mc else "-"
        c_dd = f"{mc['max_dd']*100:.2f}%" if mc else "-"
        lines.append(
            f"| {slabel} | **{ms['cagr']*100:+.2f}%** | {mb['cagr']*100:+.2f}% | {c_ret} | "
            f"**{ms['sharpe']:.2f}** | {mb['sharpe']:.2f} | {c_sh} | "
            f"**{ms['max_dd']*100:.2f}%** | {mb['max_dd']*100:.2f}% | {c_dd} |"
        )

    yrs = (pt or p).get("years") or {}
    hfq_yrs = p.get("years") or {}
    csi_yrs = csi.get("years") or {}
    if yrs:
        lines.extend(["", "## 二、分年度收益率对比（2019–2026，5 偏移均值）", ""])
        hdr = "| 标的 | " + " | ".join(sorted(yrs.keys())) + " |"
        sep = "| :--- | " + " | ".join("---:" for _ in sorted(yrs.keys())) + " |"
        row_t = "| **Top4+双护盾(真实含息·税后)** | " + " | ".join(f"{yrs[y]*100:+.1f}%" for y in sorted(yrs.keys())) + " |"
        row_h = "| Top4+双护盾(保守hfq) | " + " | ".join(f"{hfq_yrs[y]*100:+.1f}%" for y in sorted(yrs.keys())) + " |"
        row_c = "| 中证红利(H00922) | " + " | ".join(
            f"{csi_yrs[y]*100:+.1f}%" if y in csi_yrs else "-" for y in sorted(yrs.keys())
        ) + " |"
        lines.extend([hdr, sep, row_t, row_h, row_c])

    lines.extend(
        [
            "",
            "## 三、方案消融、±20% 参数扰动与双倍成本（30bps）压力测试（5偏移均值）",
            "",
            "| 压力测试场景 | 真实含息年化 | 含息夏普 | 含息回撤 | 含息OOS | 保守hfq年化 | hfq夏普 | hfq回撤 | 年换手 |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for r in val["stress_tests"]:
        lines.append(
            f"| {r['scenario']} | **{r.get('true_cagr', r['cagr'])*100:+.2f}%** | {r.get('true_sharpe', r['sharpe']):.2f} | "
            f"{r.get('true_max_dd', r['max_dd'])*100:.2f}% | {r.get('true_oos_cagr', r['oos_cagr'])*100:+.2f}% | "
            f"{r['cagr']*100:+.2f}% | {r['sharpe']:.2f} | {r['max_dd']*100:.2f}% | {r['turnover_yr']:.1f}x |"
        )

    offs = val["rebal_offsets"]
    mean_tc = float(np.mean([x.get("true_cagr", x["cagr"]) for x in offs])) * 100.0
    mean_oc = float(np.mean([x["cagr"] for x in offs])) * 100.0
    mean_os = float(np.mean([x["sharpe"] for x in offs]))
    jk = val["sector_jackknife"]
    jk_c_wins = sum(1 for x in jk if x["strat_cagr"] > x["bh_cagr"])
    jk_s_wins = sum(1 for x in jk if x["strat_sharpe"] > x["bh_sharpe"])

    lines.extend(
        [
            "",
            "## 四、防日历运气与留一行业（Leave-One-Sector-Out）审计",
            "",
            f"- **月度调仓起始日偏移测试（偏移 0/4/8/12/16 交易日）**：真实含息平均 **{mean_tc:+.2f}%**、保守 `hfq` 平均 **{mean_oc:+.2f}%**（夏普 {mean_os:.2f}）："
            + " / ".join(f"+{x['offset']}d: {x.get('true_cagr', x['cagr'])*100:+.2f}% (hfq {x['cagr']*100:+.2f}%)" for x in offs),
            f"- **留一行业审计（依次删掉 7 大行业中的任意 1 个行业，hfq）**：年化 **{jk_c_wins}/{len(jk)} 胜出**、夏普 **{jk_s_wins}/{len(jk)} 胜出**：",
            "",
            "| 剔除行业 | 策略年化 | 剩余等权持有 | 策略夏普 | 剩余等权夏普 | 策略回撤 | 剩余等权回撤 |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for x in jk:
        lines.append(
            f"| 剔除 {x['dropped_sector']} | **{x['strat_cagr']*100:+.2f}%** | {x['bh_cagr']*100:+.2f}% | "
            f"{x['strat_sharpe']:.2f} | {x['bh_sharpe']:.2f} | {x['strat_dd']*100:.2f}% | {x['bh_dd']*100:.2f}% |"
        )

    AH_VALIDATION_MD_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


# =============================================================================
# LIVE SIGNAL EVALUATION, EVENT DETECTION, & SEPARATE EMAIL ALERT
# =============================================================================
def evaluate_live_ah_signals(
    use_cache: bool = True,
    *,
    use_live_quotes: bool = True,
    as_of_date: str | None = None,
    priority_codes: list[str] | None = None,
) -> dict[str, Any]:
    """Compute live V5 Top4/Cap2 + Market Breadth Shield scores, weights, and trap diagnostics."""
    if priority_codes is not None:
        eff_priority = [str(c) for c in priority_codes if c]
    elif AH_STATE_PATH.exists():
        try:
            st_prev = json.loads(AH_STATE_PATH.read_text(encoding="utf-8"))
            eff_priority = [
                str(s["code"]) for s in (st_prev.get("signals") or [])
                if float(s.get("target_weight", 0.0) or 0.0) >= 0.01 and s.get("code")
            ]
        except Exception:
            eff_priority = []
    else:
        eff_priority = []
    ds = load_all_ah_datasets(use_cache=use_cache, priority_codes=eff_priority)
    live_quotes: dict[str, dict[str, Any]] = {}
    if use_live_quotes:
        try:
            live_quotes = fetch_ah_live_quotes(priority_codes=eff_priority)
        except Exception as exc:
            print(f"Warning: live A-share quotes fetch failed, using latest cached close: {exc}")

    now_bjt = datetime.now(BJT).strftime("%Y-%m-%d %H:%M:%S")
    bonds_df = ds["bonds"]
    if as_of_date:
        b_sub = bonds_df[bonds_df["date"].astype(str).str[:10] <= as_of_date]
        latest_bond = b_sub.iloc[-1] if not b_sub.empty else bonds_df.iloc[-1]
    else:
        latest_bond = bonds_df.iloc[-1]

    frames = {sp.code: build_stock_features(sp, ds, params=DEFAULT_DIV_PARAMS, live_quotes=live_quotes) for sp in A_DIV_UNIVERSE}
    if as_of_date:
        trimmed_frames: dict[str, pd.DataFrame] = {}
        for sp in A_DIV_UNIVERSE:
            sub = frames[sp.code][frames[sp.code]["date"].astype(str).str[:10] <= as_of_date].copy()
            sub.attrs["fail_reasons"] = frames[sp.code].attrs.get("fail_reasons", [])
            trimmed_frames[sp.code] = sub
        frames = trimmed_frames

    rot = run_div_selection_history(
        frames,
        specs=A_DIV_UNIVERSE,
        params=DEFAULT_DIV_PARAMS,
        start_date="2019-01-01",
        end_date=as_of_date,
    )

    latest_w = rot["w_mat"].iloc[-1]
    latest_sc = rot["score_mat"].iloc[-1]
    latest_pv = rot["p_value"].iloc[-1]
    latest_pq = rot["p_qual"].iloc[-1]
    latest_pt = rot["p_trend"].iloc[-1]
    trimmed_set = set(rot.get("trimmed_codes", []))
    latest_date = str(rot["dates"][-1])
    last_rebal_date = str(rot["rebal_dates"][-1]) if rot["rebal_dates"] else latest_date
    days_since_rebal = (len(rot["dates"]) - 1) % int(DEFAULT_DIV_PARAMS["rebal_days"])
    days_to_next_rebal = int(DEFAULT_DIV_PARAMS["rebal_days"]) - days_since_rebal

    breadth_pct = round(float(rot["breadth120"].iloc[-1]) * 100.0, 1)
    breadth_above_count = int(rot["ma120_ok_mat"].iloc[-1].sum())
    shield_active = bool(rot["shield_active"].iloc[-1])
    pool_dvol20_pct = round(float(rot["pool_dvol20"].iloc[-1]) * 100.0, 2)
    dvol_breaker_active = bool(rot["dvol_breaker_active"].iloc[-1])
    target_equity_exposure = round(float(latest_w.sum()), 4)

    # Live eligible ranking order (excluded trap stocks go to bottom)
    sort_keys = {}
    for sp in A_DIV_UNIVERSE:
        fok = bool(frames[sp.code]["fund_ok"].iloc[-1])
        sc_v = float(latest_sc.get(sp.code, 0.0)) if pd.notna(latest_sc.get(sp.code)) else 0.0
        sort_keys[sp.code] = sc_v if fok else (-10.0 + sc_v)
    rank_order = {c: idx + 1 for idx, c in enumerate(sorted(sort_keys, key=lambda k: -sort_keys[k]))}

    signals: list[dict[str, Any]] = []
    for sp in A_DIV_UNIVERSE:
        df = frames[sp.code]
        row = df.iloc[-1]
        prev_row = df.iloc[-2] if len(df) >= 2 else row
        d_str = str(row["date"])[:10]
        lq = live_quotes.get(sp.code)
        chg_pct = (
            float(lq["chg_pct"])
            if (lq and str(lq.get("quote_date", "")) == d_str)
            else float((row["close"] / max(float(prev_row["close"]), 1e-6) - 1.0) * 100.0)
        )
        w = round(float(latest_w.get(sp.code, 0.0)), 4)
        fok = bool(row["fund_ok"])
        is_hot = bool(row.get("overheated", False))
        is_trimmed = bool(sp.code in trimmed_set and w >= 0.01)
        dy_rank_pct = int(round(float(row.get("dy_pct_rank_3y", 0.5)) * 100.0))
        ret90_pct = round(float(row.get("ret90", 0.0)) * 100.0, 1) if pd.notna(row.get("ret90")) else 0.0
        rk = rank_order[sp.code]
        sc_v = round(float(latest_sc.get(sp.code, 0.0)), 3)
        pv_v = round(float(latest_pv.get(sp.code, 0.5)) * 100.0, 0)
        pq_v = round(float(latest_pq.get(sp.code, 0.5)) * 100.0, 0)
        pt_v = round(float(latest_pt.get(sp.code, 0.5)) * 100.0, 0)
        fail_reasons = df.attrs.get("fail_reasons", [])

        if not fok:
            tier, tier_cn, color = "FUND_TRAP", "🚫排雷剔除", "#991b1b"
        elif is_trimmed:
            tier, tier_cn, color = "TOP4_TRIMMED", "✂️超涨减半底仓", "#ea580c"
        elif w >= 0.01:
            tier, tier_cn, color = "TOP4_HOLD", ("🛡️Top4护盾持有" if shield_active else "🟢Top4核心持有"), ("#0284c7" if shield_active else "#dc2626")
        elif rk <= int(DEFAULT_DIV_PARAMS["buffer_k"]):
            tier, tier_cn, color = "CANDIDATE", f"🟡候补观察(前{int(DEFAULT_DIV_PARAMS['buffer_k'])})", "#d97706"
        else:
            tier, tier_cn, color = "STANDBY", "⚪轮出观望", "#64748b"

        trend_txt = (
            "双均线多头" if float(row["trend_health"]) >= 0.99
            else ("单均线震荡" if float(row["trend_health"]) >= 0.49 else "双均线弱势")
        )
        pb_s = f"PB={float(row['pb']):.2f}" if pd.notna(row["pb"]) else "PB=-"
        roe_s = f"ROE={float(row['roe']):.1f}%" if pd.notna(row["roe"]) else "ROE=-"
        r2p_s = f"ROE/PB={float(row['roe_to_pb']):.1f}%" if pd.notna(row["roe_to_pb"]) else ""
        reason = (
            f"三支柱分[价值{pv_v:.0f} / 质量{pq_v:.0f} / 趋势{pt_v:.0f}] | "
            f"股息{float(row['dy_pct']):.2f}%(利差{float(row['div_spread']):+.2f}%, 3年分位{dy_rank_pct}%, 分红同比{float(row['dps_yoy'])*100:+.0f}%) | "
            f"90日涨跌{ret90_pct:+.1f}% | {pb_s} {roe_s} {r2p_s} | {trend_txt}(斜率R²={float(row['slope_r2']):+.2f}) | 波动{float(row['vol60'])*100:.1f}%"
        )
        if is_trimmed:
            reason += " | ✂️超涨失光环(已减半留底仓)"
        elif is_hot and fok:
            reason += " | ⚠️过热(不新开仓)"
        if not fok and fail_reasons:
            reason += " | 🚫排雷: " + "、".join(fail_reasons)

        signals.append(
            {
                "code": sp.code,
                "symbol": sp.symbol,
                "name": sp.name,
                "pool": "A_DIV",
                "sector": sp.sector,
                "date": d_str,
                "price": round(float(row["raw_close"]), 3),
                "chg_pct": round(chg_pct, 2),
                "tier": tier,
                "tier_cn": tier_cn,
                "color": color,
                "target_weight": w,
                "rank": rk,
                "pool_score": sc_v,
                "p_value_pct": int(pv_v),
                "p_qual_pct": int(pq_v),
                "p_trend_pct": int(pt_v),
                "dy_pct": round(float(row["dy_pct"]), 2),
                "dy_pct_rank_3y_pct": dy_rank_pct,
                "div_spread": round(float(row["div_spread"]), 2),
                "dps_yoy_pct": round(float(row["dps_yoy"]) * 100.0, 1),
                "ret90_pct": ret90_pct,
                "overheated": is_hot,
                "is_trimmed": is_trimmed,
                "pb": round(float(row["pb"]), 2) if pd.notna(row["pb"]) else None,
                "roe": round(float(row["roe"]), 1) if pd.notna(row["roe"]) else None,
                "roe_to_pb": round(float(row["roe_to_pb"]), 1) if pd.notna(row["roe_to_pb"]) else None,
                "slope_r2": round(float(row["slope_r2"]), 2),
                "vol60_pct": round(float(row["vol60"]) * 100.0, 1),
                "fund_ok": fok,
                "fail_reasons": fail_reasons,
                "reason": reason,
            }
        )

    signals.sort(key=lambda x: x["rank"])
    return {
        "model_name": MODEL_DISPLAY_NAME,
        "model_id": MODEL_ID,
        "rebal_days": int(DEFAULT_DIV_PARAMS["rebal_days"]),
        "signal_date": latest_date,
        "generated_at_bjt": now_bjt,
        "last_rebal_date": last_rebal_date,
        "days_since_rebal": int(days_since_rebal),
        "days_to_next_rebal": int(days_to_next_rebal),
        "breadth_pct": breadth_pct,
        "breadth_above_count": breadth_above_count,
        "shield_active": shield_active,
        "pool_dvol20_pct": pool_dvol20_pct,
        "dvol_breaker_active": dvol_breaker_active,
        "dvol_breaker_hi_pct": round(float(DEFAULT_DIV_PARAMS["dvol_breaker_hi"]) * 100.0, 1),
        "dvol_breaker_lo_pct": round(float(DEFAULT_DIV_PARAMS["dvol_breaker_lo"]) * 100.0, 1),
        "target_equity_exposure": target_equity_exposure,
        "macro": {
            "bond_date": str(latest_bond["date"])[:10],
            "cn10y": round(float(latest_bond["cn10y"]), 3),
        },
        "signals": signals,
    }


def detect_signal_events(
    live_payload: dict[str, Any],
    prev_state: dict[str, Any] | None,
) -> dict[str, Any]:
    """Edge-triggered event detector: emails ONLY on Top-4 rotation, breadth-shield flip, overheated half-trim, or trap exit."""
    is_init = not prev_state or not prev_state.get("assets")
    prev_assets = (prev_state or {}).get("assets", {})
    prev_shield = bool((prev_state or {}).get("shield_active", False))
    cur_shield = bool(live_payload.get("shield_active", False))
    breadth_pct = float(live_payload.get("breadth_pct", 100.0))
    prev_breaker = bool((prev_state or {}).get("dvol_breaker_active", False))
    cur_breaker = bool(live_payload.get("dvol_breaker_active", False))
    dvol_pct = float(live_payload.get("pool_dvol20_pct", 0.0))
    dvol_hi_pct = float(live_payload.get("dvol_breaker_hi_pct", float(DEFAULT_DIV_PARAMS["dvol_breaker_hi"]) * 100.0))
    dvol_lo_pct = float(live_payload.get("dvol_breaker_lo_pct", float(DEFAULT_DIV_PARAMS["dvol_breaker_lo"]) * 100.0))
    breaker_flipped = (not is_init) and (cur_breaker != prev_breaker)

    triggered: list[dict[str, Any]] = []
    if breaker_flipped:
        prev_exp = 0.0 if prev_breaker else (0.50 if prev_shield else 1.00)
        cur_exp = 0.0 if cur_breaker else (0.50 if cur_shield else 1.00)
        triggered.append(
            {
                "code": "BREAKER",
                "symbol": "DVOL20",
                "name": "急杀下行波动熔断",
                "sector": "全池风控",
                "rank": 0,
                "price": dvol_pct,
                "chg_pct": 0.0,
                "dy_pct": 0.0,
                "div_spread": 0.0,
                "dy_pct_rank_3y_pct": 0,
                "ret90_pct": 0.0,
                "prev_weight": prev_exp,
                "target_weight": cur_exp,
                "color": "#dc2626" if cur_breaker else "#059669",
                "tier_cn": "🚨急杀熔断" if cur_breaker else "🟢熔断解除",
                "event_type": (
                    f"🚨 触发急杀下行波动熔断(清仓避险至0%，池下行波动={dvol_pct:.2f}%)"
                    if cur_breaker
                    else f"🟢 解除急杀下行波动熔断(恢复{cur_exp*100:.0f}%权益，池下行波动={dvol_pct:.2f}%)"
                ),
                "reason": (
                    f"20只高股息龙头池20日下行波动率 {dvol_pct:.2f}% "
                    f"({'> ' + f'{dvol_hi_pct:.0f}% 触发紧急避险' if cur_breaker else '< ' + f'{dvol_lo_pct:.0f}% 波动冷却解除'})"
                ),
            }
        )
    if not is_init and cur_shield != prev_shield:
        triggered.append(
            {
                "code": "SHIELD",
                "symbol": "BREADTH",
                "name": "市场广度护盾",
                "sector": "全池风控",
                "rank": 0,
                "price": breadth_pct,
                "chg_pct": 0.0,
                "dy_pct": 0.0,
                "div_spread": 0.0,
                "dy_pct_rank_3y_pct": 0,
                "ret90_pct": 0.0,
                "prev_weight": 0.50 if prev_shield else 1.00,
                "target_weight": 0.50 if cur_shield else 1.00,
                "color": "#0284c7" if cur_shield else "#059669",
                "tier_cn": "🛡️护盾降仓" if cur_shield else "🟢解除护盾",
                "event_type": (
                    f"🛡️ 触发市场广度护盾(权益降至50%，站上MA120={breadth_pct:.0f}%)"
                    if cur_shield
                    else f"🟢 解除市场广度护盾(恢复满仓，站上MA120={breadth_pct:.0f}%)"
                ),
                "reason": (
                    f"20只龙头中站上MA120比例 {breadth_pct:.1f}% "
                    f"({'<' if cur_shield else '>='} {float(DEFAULT_DIV_PARAMS['breadth_min'])*100:.0f}% 阈值)"
                ),
            }
        )

    for item in live_payload["signals"]:
        code = item["code"]
        cur_w = float(item["target_weight"])
        cur_tier = item["tier"]
        cur_trimmed = bool(item.get("is_trimmed", False))
        is_hot = bool(item.get("overheated", False))
        old = prev_assets.get(code, {})
        prev_w = float(old.get("target_weight", 0.0)) if old else 0.0
        prev_tier = str(old.get("tier", "NONE"))
        prev_trimmed = bool(old.get("is_trimmed", prev_tier in ("TOP6_TRIMMED", "TOP4_TRIMMED"))) if old else False

        if is_init:
            if cur_w >= 0.01:
                ev = dict(item)
                ev["prev_weight"] = 0.0
                ev["event_type"] = f"初始核心持仓 ({cur_w*100:.1f}%)"
                ev["prev_tier"] = "初始化"
                triggered.append(ev)
        else:
            entered = (cur_w >= 0.01) and (prev_w < 0.01)
            exited = (cur_w < 0.01) and (prev_w >= 0.01)
            trap_hit = (not bool(item.get("fund_ok", True))) and (prev_w >= 0.01)
            overheated_trim = (
                (prev_w >= 0.01)
                and (cur_w >= 0.01)
                and ((cur_trimmed and not prev_trimmed) or (is_hot and (prev_w - cur_w) >= 0.04))
            )
            if trap_hit:
                ev = dict(item)
                ev["prev_weight"] = prev_w
                ev["event_type"] = "🚫 持仓触发基本面排雷(立即清仓)"
                ev["prev_tier"] = prev_tier
                triggered.append(ev)
            elif overheated_trim:
                ev = dict(item)
                ev["prev_weight"] = prev_w
                ev["event_type"] = f"✂️ 触发鳄鱼超涨失光环(减半止盈 {prev_w*100:.1f}%→{cur_w*100:.1f}%)"
                ev["prev_tier"] = prev_tier
                triggered.append(ev)
            elif entered and (not breaker_flipped):
                ev = dict(item)
                ev["prev_weight"] = prev_w
                ev["event_type"] = f"🟢 月度轮入Top4核心组合 (0%→{cur_w*100:.1f}%)"
                ev["prev_tier"] = prev_tier
                triggered.append(ev)
            elif exited and (not breaker_flipped):
                ev = dict(item)
                ev["prev_weight"] = prev_w
                ev["event_type"] = f"🔴 月度轮出Top4核心组合 ({prev_w*100:.1f}%→0%)"
                ev["prev_tier"] = prev_tier
                triggered.append(ev)

    top_holds = [s for s in live_payload["signals"] if s["target_weight"] >= 0.01]
    return {
        "is_init": is_init,
        "should_email": len(triggered) > 0,
        "triggered": triggered,
        "top4": top_holds,
        "top6": top_holds,  # backward-compatible alias
    }


def persist_ah_signal_state(live_payload: dict[str, Any], events: dict[str, Any]) -> None:
    """Persist latest state JSON (including full signals & breadth shield state) and history CSV."""
    ensure_dirs()
    state_obj = {
        "model_name": live_payload.get("model_name", MODEL_DISPLAY_NAME),
        "model_id": live_payload.get("model_id", MODEL_ID),
        "rebal_days": live_payload.get("rebal_days", int(DEFAULT_DIV_PARAMS["rebal_days"])),
        "last_signal_date": live_payload["signal_date"],
        "updated_at_bjt": live_payload["generated_at_bjt"],
        "last_rebal_date": live_payload["last_rebal_date"],
        "days_since_rebal": live_payload.get("days_since_rebal", 0),
        "days_to_next_rebal": live_payload["days_to_next_rebal"],
        "breadth_pct": live_payload.get("breadth_pct", 100.0),
        "breadth_above_count": live_payload.get("breadth_above_count", 20),
        "shield_active": bool(live_payload.get("shield_active", False)),
        "pool_dvol20_pct": float(live_payload.get("pool_dvol20_pct", 0.0)),
        "dvol_breaker_active": bool(live_payload.get("dvol_breaker_active", False)),
        "target_equity_exposure": float(live_payload.get("target_equity_exposure", 1.0)),
        "macro": live_payload["macro"],
        "last_triggered_count": len(events["triggered"]),
        "signals": live_payload["signals"],
        "assets": {
            s["code"]: {
                "name": s["name"],
                "sector": s["sector"],
                "rank": s["rank"],
                "tier": s["tier"],
                "tier_cn": s["tier_cn"],
                "target_weight": s["target_weight"],
                "is_trimmed": bool(s.get("is_trimmed", False)),
                "overheated": bool(s.get("overheated", False)),
                "price": s["price"],
                "date": s["date"],
            }
            for s in live_payload["signals"]
        },
    }
    AH_STATE_PATH.write_text(json.dumps(state_obj, ensure_ascii=False, indent=2), encoding="utf-8")

    rows = [
        {
            "signal_date": live_payload["signal_date"],
            "code": s["code"],
            "name": s["name"],
            "sector": s["sector"],
            "rank": s["rank"],
            "price": s["price"],
            "chg_pct": s["chg_pct"],
            "tier": s["tier"],
            "target_weight": s["target_weight"],
            "pool_score": s["pool_score"],
            "p_value_pct": s["p_value_pct"],
            "p_qual_pct": s["p_qual_pct"],
            "p_trend_pct": s["p_trend_pct"],
            "dy_pct": s["dy_pct"],
            "dy_pct_rank_3y_pct": s.get("dy_pct_rank_3y_pct", 50),
            "div_spread": s["div_spread"],
            "dps_yoy_pct": s["dps_yoy_pct"],
            "ret90_pct": s.get("ret90_pct", 0.0),
            "overheated": s.get("overheated", False),
            "is_trimmed": s.get("is_trimmed", False),
            "pb": s["pb"],
            "roe": s["roe"],
            "vol60_pct": s["vol60_pct"],
            "fund_ok": s["fund_ok"],
        }
        for s in live_payload["signals"]
    ]
    new_df = pd.DataFrame(rows)
    if AH_HISTORY_PATH.exists() and AH_HISTORY_PATH.stat().st_size > 0:
        old_df = pd.read_csv(AH_HISTORY_PATH, dtype={"symbol": str})
        old_df = old_df[old_df["signal_date"].astype(str) != str(live_payload["signal_date"])]
        combined = pd.concat([old_df, new_df], ignore_index=True)
    else:
        combined = new_df
    if "symbol" in combined.columns:
        combined["symbol"] = combined["symbol"].astype(str).str.strip().str.zfill(6)
    combined.to_csv(AH_HISTORY_PATH, index=False, encoding="utf-8-sig")


def build_ah_signal_email(
    live_payload: dict[str, Any],
    events: dict[str, Any],
    *,
    is_test: bool = False,
) -> tuple[str, str, str]:
    """Build standalone SMTP email for A-share High-Dividend 20-Leader Top-6 rotation alerts."""
    sig_date = live_payload["signal_date"]
    macro = live_payload["macro"]
    triggered = events["triggered"]
    dash_url = os.environ.get("DASHBOARD_URL", "").strip()
    board_url = (dash_url.rstrip("/") + "/ah_signals.html") if dash_url else ""

    if is_test:
        tag = "[测试·高股息月度选股]"
    elif any("熔断" in x.get("event_type", "") or x.get("code") == "BREAKER" for x in triggered):
        tag = "[🚨高股息急杀熔断]"
    elif any("排雷" in x.get("event_type", "") for x in triggered):
        tag = "[🚫高股息排雷警报]"
    elif any("广度护盾" in x.get("event_type", "") for x in triggered):
        tag = "[🛡️高股息市场广度护盾切换]"
    elif any("超涨" in x.get("event_type", "") for x in triggered):
        tag = "[✂️高股息超涨减半]"
    elif any("轮入" in x.get("event_type", "") or "轮出" in x.get("event_type", "") for x in triggered):
        tag = "[🔔高股息Top4月度调仓]"
    else:
        tag = "[🟢高股息Top4初始组合]"

    hl = " / ".join(x["name"] for x in triggered[:4]) if triggered else "当前Top4持仓快照"
    subject = f"{tag} {sig_date} | {hl}"

    shield_txt = "🛡️ 防御半仓(50%权益)" if live_payload.get("shield_active") else "🟢 满仓进攻(100%权益)"
    dvol_pct = float(live_payload.get("pool_dvol20_pct", 0.0))
    breaker_txt = "🚨 急杀熔断清仓(0%权益)" if live_payload.get("dvol_breaker_active") else "🟢 波动正常"
    t_lines = [
        subject,
        f"生成时间: {live_payload['generated_at_bjt']} BJT | 中债10Y={macro['cn10y']:.2f}% | "
        f"广度={live_payload.get('breadth_pct', 0):.0f}%({live_payload.get('breadth_above_count', 0)}/20站上MA120) {shield_txt} | "
        f"池20日下行波动={dvol_pct:.2f}% {breaker_txt} | "
        f"上次调仓日={live_payload['last_rebal_date']} (距下次月度调仓 {live_payload['days_to_next_rebal']} 交易日)",
        "",
        "【一、本次触发调仓/预警信号】",
    ]
    for ev in triggered:
        if ev.get("code") in ("SHIELD", "BREAKER"):
            pw = float(ev.get("prev_weight", 1.0))
            cw = float(ev.get("target_weight", 1.0))
            t_lines.append(
                f"- {ev['name']}({ev['symbol']}) [{ev['sector']}] {ev.get('event_type', ev['tier_cn'])} | "
                f"目标权益仓位 {pw*100:.0f}%→{cw*100:.0f}% | {ev['reason']}"
            )
        else:
            t_lines.append(
                f"- {ev['name']}({ev['symbol']}) [{ev['sector']}] {ev.get('event_type', ev['tier_cn'])} | "
                f"目标权重 {ev['target_weight']*100:.1f}% | 现价 {ev['price']:.2f} ({ev['chg_pct']:+.2f}%) | "
                f"3年股息分位 {ev.get('dy_pct_rank_3y_pct', 50)}% | 90日涨跌 {ev.get('ret90_pct', 0.0):+.1f}%"
            )
            t_lines.append(f"  依据: {ev['reason']}")
    if not triggered:
        t_lines.append("- 本日无调仓、超涨减半或排雷预警。")

    t_lines.append("")
    t_lines.append("【二、A股高股息 20 龙头排位表（V5+鳄鱼两精华 · 月度20日 · Top4/缓冲Top7/单行业≤2只 + 双护盾(广度+急杀熔断)）】")
    for s in live_payload["signals"]:
        t_lines.append(
            f"- #{s['rank']:2d} {s['name']}({s['symbol']}) [{s['sector']}]: {s['tier_cn']} | "
            f"权重 {s['target_weight']*100:4.1f}% | 股息 {s['dy_pct']:.2f}%(分位{s.get('dy_pct_rank_3y_pct',50)}%) | "
            f"90日 {s.get('ret90_pct',0.0):+.1f}% | 综合分 {s['pool_score']:.3f} "
            f"(价值{s['p_value_pct']}/质量{s['p_qual_pct']}/趋势{s['p_trend_pct']})"
        )
    text_body = "\n".join(t_lines)

    btn_html = (
        f'<a href="{html.escape(board_url)}" style="display:inline-block;background:#0f172a;color:#ffffff;'
        f'text-decoration:none;padding:6px 12px;border-radius:6px;font-size:12px;font-weight:700;">打开高股息选股看板</a>'
        if board_url
        else ""
    )

    cards_html = ""
    for ev in triggered:
        bd = ev["color"]
        if ev.get("code") in ("SHIELD", "BREAKER"):
            pw = float(ev.get("prev_weight", 1.0))
            cw = float(ev.get("target_weight", 1.0))
            ev_bg = "#fef2f2" if ev.get("code") == "BREAKER" else "#f0f9ff"
            cards_html += f"""
        <div style="border:1px solid #e2e8f0;border-left:4px solid {bd};border-radius:6px;padding:10px 12px;margin-bottom:8px;background:{ev_bg};">
          <div style="font-size:14px;font-weight:700;color:#0f172a;">
            {html.escape(ev['name'])} ({html.escape(ev['symbol'])}) · {html.escape(ev['sector'])}
            <span style="display:inline-block;margin-left:6px;padding:2px 7px;border-radius:4px;font-size:11.5px;color:#ffffff;background:{bd};">{html.escape(ev.get('event_type', ev['tier_cn']))}</span>
          </div>
          <div style="font-size:12px;color:#334155;margin-top:4px;">
            <b>目标权益仓位：</b><span style="color:{bd};font-weight:700;">{pw*100:.0f}% → {cw*100:.0f}%</span> &nbsp;|&nbsp;
            {html.escape(ev['reason'])}
          </div>
        </div>"""
        else:
            cards_html += f"""
        <div style="border:1px solid #e2e8f0;border-left:4px solid {bd};border-radius:6px;padding:10px 12px;margin-bottom:8px;background:#ffffff;">
          <div style="font-size:14px;font-weight:700;color:#0f172a;">
            #{ev['rank']} {html.escape(ev['name'])} ({html.escape(ev['symbol'])}) · {html.escape(ev['sector'])}
            <span style="display:inline-block;margin-left:6px;padding:2px 7px;border-radius:4px;font-size:11.5px;color:#ffffff;background:{bd};">{html.escape(ev.get('event_type', ev['tier_cn']))}</span>
          </div>
          <div style="font-size:12px;color:#334155;margin-top:4px;">
            <b>现价：</b>{ev['price']:.2f} ({ev['chg_pct']:+.2f}%) &nbsp;|&nbsp;
            <b>目标权重：</b><span style="color:{bd};font-weight:700;">{ev['target_weight']*100:.1f}%</span> &nbsp;|&nbsp;
            <b>股息率：</b>{ev['dy_pct']:.2f}% (利差 {ev.get('div_spread', 0.0):+.2f}%)
          </div>
          <div style="font-size:11.5px;color:#475569;margin-top:4px;background:#f8fafc;padding:5px 8px;border-radius:4px;">
            {html.escape(ev['reason'])}
          </div>
        </div>"""
    if not cards_html:
        cards_html = '<div style="padding:10px;background:#f8fafc;border-radius:6px;font-size:12.5px;color:#475569;">本日无新增调仓或排雷信号。</div>'

    t_rows = []
    for s in live_payload["signals"]:
        bg = "#fef2f2" if s["target_weight"] >= 0.01 else ("#fff1f2" if not s["fund_ok"] else "#ffffff")
        t_rows.append(
            f'<tr style="background:{bg};">'
            f'<td style="padding:6px 8px;border:1px solid #e2e8f0;text-align:center;font-weight:700;">#{s["rank"]}</td>'
            f'<td style="padding:6px 8px;border:1px solid #e2e8f0;font-weight:700;white-space:nowrap;">{html.escape(s["name"])}({html.escape(s["symbol"])})</td>'
            f'<td style="padding:6px 8px;border:1px solid #e2e8f0;white-space:nowrap;">{html.escape(s["sector"])}</td>'
            f'<td style="padding:6px 8px;border:1px solid #e2e8f0;text-align:center;font-weight:700;color:{s["color"]};">{html.escape(s["tier_cn"])}</td>'
            f'<td style="padding:6px 8px;border:1px solid #e2e8f0;text-align:right;font-weight:700;">{s["target_weight"]*100:.1f}%</td>'
            f'<td style="padding:6px 8px;border:1px solid #e2e8f0;text-align:right;">{s["dy_pct"]:.2f}% ({s["dps_yoy_pct"]:+.0f}%)</td>'
            f'<td style="padding:6px 8px;border:1px solid #e2e8f0;text-align:center;">{s["p_value_pct"]}/{s["p_qual_pct"]}/{s["p_trend_pct"]}</td>'
            f'<td style="padding:6px 8px;border:1px solid #e2e8f0;text-align:right;">{s["vol60_pct"]:.1f}%</td>'
            f"</tr>"
        )

    html_body = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head><meta charset="UTF-8" /><title>{html.escape(subject)}</title></head>
<body style="margin:0;padding:16px;background:#f1f5f9;font-family:-apple-system,BlinkMacSystemFont,'Segoe UI','Microsoft YaHei',sans-serif;color:#0f172a;">
  <div style="max-width:900px;margin:0 auto;background:#ffffff;border-radius:10px;padding:18px 20px;border:1px solid #cbd5e1;">
    <div style="display:flex;justify-content:space-between;align-items:center;border-bottom:2px solid #0f172a;padding-bottom:10px;margin-bottom:12px;">
      <div>
        <div style="font-size:16.5px;font-weight:700;color:#0f172a;">{html.escape(subject)}</div>
        <div style="font-size:12px;color:#64748b;margin-top:3px;">
          生成时间: {html.escape(live_payload['generated_at_bjt'])} BJT · 中债10Y <b>{macro['cn10y']:.2f}%</b> · 池下行波动 <b>{dvol_pct:.2f}%</b> ({breaker_txt}) · 上次调仓 <b>{html.escape(live_payload['last_rebal_date'])}</b> (距下次 {live_payload['days_to_next_rebal']} 交易日)
        </div>
      </div>
      <div>{btn_html}</div>
    </div>

    <div style="font-size:14px;font-weight:700;margin-bottom:8px;">一、本次触发信号（Top4 调仓 / 双护盾 / 超涨减半 / 排雷）</div>
    {cards_html}

    <div style="font-size:14px;font-weight:700;margin:14px 0 6px 0;">二、A股高股息 20 龙头精细化排位表（Top4/Buf7/Cap2 + 双护盾(广度+急杀熔断) · 单行业≤2只）</div>
    <div style="overflow-x:auto;">
      <table style="width:100%;border-collapse:collapse;font-size:12px;">
        <thead>
          <tr style="background:#1e293b;color:#ffffff;">
            <th style="padding:6px 8px;text-align:center;">排名</th>
            <th style="padding:6px 8px;text-align:left;">标的</th>
            <th style="padding:6px 8px;text-align:left;">行业</th>
            <th style="padding:6px 8px;text-align:center;">状态</th>
            <th style="padding:6px 8px;text-align:right;">目标权重</th>
            <th style="padding:6px 8px;text-align:right;">股息率(增速)</th>
            <th style="padding:6px 8px;text-align:center;">价/质/趋分位</th>
            <th style="padding:6px 8px;text-align:right;">60日波动</th>
          </tr>
        </thead>
        <tbody>{''.join(t_rows)}</tbody>
      </table>
    </div>

    <div style="margin-top:12px;padding-top:8px;border-top:1px solid #e2e8f0;font-size:11px;color:#94a3b8;">
      注：仅在高股息 Top4 发生轮动调仓、双护盾(MA120广度/急杀熔断)切换、超涨减半或排雷时触发。仅作量化研究参考，不构成投资建议。
    </div>
  </div>
</body>
</html>"""
    return subject, text_body, html_body


def generate_ah_signals_html(
    live_payload: dict[str, Any],
    validation: dict[str, Any] | None = None,
) -> Path:
    """Write standalone zero-dependency HTML board at docs/ah_signals.html."""
    ensure_dirs()
    val = validation
    if val is None and AH_VALIDATION_JSON_PATH.exists():
        val = json.loads(AH_VALIDATION_JSON_PATH.read_text(encoding="utf-8"))

    macro = live_payload["macro"]
    top_holds = [s for s in live_payload["signals"] if s["target_weight"] >= 0.01]
    avg_dy = float(np.mean([s["dy_pct"] for s in top_holds])) if top_holds else 0.0
    n_sectors = len(set(s["sector"] for s in top_holds))
    breadth_pct = float(live_payload.get("breadth_pct", 100.0))
    breadth_cnt = int(live_payload.get("breadth_above_count", 20))
    shield_on = bool(live_payload.get("shield_active", False))
    shield_badge = "🛡️ 防御半仓 (50%)" if shield_on else "🟢 满仓进攻 (100%)"
    dvol_pct = float(live_payload.get("pool_dvol20_pct", 0.0))
    breaker_on = bool(live_payload.get("dvol_breaker_active", False))
    breaker_badge = "🚨 急杀熔断 (0%)" if breaker_on else "🟢 正常"

    rows_html = []
    for s in live_payload["signals"]:
        row_bg = "#fef2f2" if s["target_weight"] >= 0.01 else ("#fff1f2" if not s["fund_ok"] else "#ffffff")
        rows_html.append(
            f"<tr style='background:{row_bg};'>"
            f"<td class='center'><b>#{s['rank']}</b></td>"
            f"<td><b>{html.escape(s['name'])}</b> <span class='muted'>({html.escape(s['symbol'])}) · {html.escape(s['sector'])}</span></td>"
            f"<td class='num'>{s['price']:.2f}<br><span class='muted'>{s['chg_pct']:+.2f}%</span></td>"
            f"<td class='center'><span class='pill' style='background:{s['color']};'>{html.escape(s['tier_cn'])}</span></td>"
            f"<td class='num'><b>{s['target_weight']*100:.1f}%</b></td>"
            f"<td class='num'>{s['dy_pct']:.2f}%<br><span class='muted'>分位 {s.get('dy_pct_rank_3y_pct', 50)}%</span></td>"
            f"<td class='num'>{s.get('ret90_pct', 0.0):+.1f}%</td>"
            f"<td class='center'>{s['p_value_pct']} / {s['p_qual_pct']} / {s['p_trend_pct']}</td>"
            f"<td class='small'>{html.escape(s['reason'])}</td>"
            f"</tr>"
        )

    val_section = ""
    if val and val.get("portfolio"):
        p = val["portfolio"]
        pt = val.get("portfolio_true_tr") or {}
        csi = val.get("csi_dividend_bench") or {}
        p_rows = []
        for seg, slabel in (("full", "全样本 2019-2026"), ("early", "前半段 2019-2022"), ("oos", "样本外 2023-2026")):
            ms, mb = p[f"{seg}_strategy"], p[f"{seg}_buy_hold"]
            mts = pt.get(f"{seg}_strategy", {})
            mc = csi.get(seg, {})
            t_cagr = f"{mts['cagr']*100:+.2f}%" if mts else "-"
            t_dd = f"{mts['max_dd']*100:.2f}%" if mts else "-"
            p_rows.append(
                f"<tr><td>{slabel}</td>"
                f"<td class='num'><b>{t_cagr}</b></td><td class='num'>{t_dd}</td>"
                f"<td class='num'><b>{ms['cagr']*100:+.2f}%</b></td><td class='num'>{mb['cagr']*100:+.2f}%</td><td class='num'>{mc.get('cagr',0)*100:+.2f}%</td>"
                f"<td class='num'><b>{ms['sharpe']:.2f}</b></td><td class='num'>{mc.get('sharpe',0):.2f}</td>"
                f"<td class='num'><b>{ms['max_dd']*100:.2f}%</b></td></tr>"
            )
        st_rows = "".join(
            f"<tr><td>{html.escape(r['scenario'])}</td>"
            f"<td class='num'><b>{r.get('true_cagr', r['cagr'])*100:+.2f}%</b></td><td class='num'>{r.get('true_max_dd', r['max_dd'])*100:.2f}%</td>"
            f"<td class='num'>{r['cagr']*100:+.2f}%</td><td class='num'>{r['sharpe']:.2f}</td>"
            f"<td class='num'>{r['turnover_yr']:.1f}x</td><td class='num'>{r.get('true_oos_cagr', r['oos_cagr'])*100:+.2f}%</td></tr>"
            for r in val.get("stress_tests", [])
        )
        jk_rows = "".join(
            f"<tr><td>剔除 {html.escape(x['dropped_sector'])}</td><td class='num'><b>{x['strat_cagr']*100:+.2f}%</b></td>"
            f"<td class='num'>{x['bh_cagr']*100:+.2f}%</td><td class='num'>{x['strat_sharpe']:.2f}</td><td class='num'>{x['bh_sharpe']:.2f}</td></tr>"
            for x in val.get("sector_jackknife", [])
        )
        offs = val.get("rebal_offsets", [])
        off_txt = " · ".join(
            f"+{x['offset']}日: 含息{x.get('true_cagr', x['cagr'])*100:+.2f}% / hfq {x['cagr']*100:+.2f}%"
            for x in offs
        )
        yrs = (pt or p).get("years") or {}
        hfq_yrs = p.get("years") or {}
        csi_yrs = csi.get("years") or {}
        yr_strip = ""
        if yrs:
            yr_cols = "".join(f"<th class='num'>{y}</th>" for y in sorted(yrs))
            yr_t = "".join(f"<td class='num'><b>{yrs[y]*100:+.1f}%</b></td>" for y in sorted(yrs))
            yr_h = "".join(f"<td class='num'>{hfq_yrs[y]*100:+.1f}%</td>" if y in hfq_yrs else "<td class='num'>-</td>" for y in sorted(yrs))
            yr_c = "".join(f"<td class='num'>{csi_yrs[y]*100:+.1f}%</td>" if y in csi_yrs else "<td class='num'>-</td>" for y in sorted(yrs))
            yr_strip = f"""
            <div style="margin-top:12px;">
              <h3 style="font-size:13.5px;margin:0 0 6px 0;">分年度收益率（2019–2026，5 偏移均值）</h3>
              <div class="table-wrap"><table><thead><tr><th>标的</th>{yr_cols}</tr></thead><tbody>
                <tr><td><b>Top4+双护盾(真实含息·税后)</b></td>{yr_t}</tr>
                <tr><td>Top4+双护盾(保守hfq)</td>{yr_h}</tr>
                <tr><td>中证红利(H00922)</td>{yr_c}</tr>
              </tbody></table></div>
            </div>"""
        val_section = f"""
        <section class="card">
          <h2>二、严格因果回测 &amp; 双口径反过拟合审计 (2019–2026 · 5偏移均值 · T+1执行 · 15bps成本 · 含严格FIFO红利税)</h2>
          <div class="table-wrap">
            <table>
              <thead><tr><th>区间</th><th class="num">真实含息税后年化</th><th class="num">税后回撤</th><th class="num">保守hfq年化</th><th class="num">20股hfq</th><th class="num">中证红利</th><th class="num">hfq夏普</th><th class="num">红利夏普</th><th class="num">hfq回撤</th></tr></thead>
              <tbody>{''.join(p_rows)}</tbody>
            </table>
          </div>
          {yr_strip}
          <div style="margin-top:10px;padding:8px 12px;background:#f8fafc;border-radius:6px;font-size:12px;color:#334155;">
            <b>防日历运气测试（月度调仓起始日偏移 0/4/8/12/16 交易日）：</b>{html.escape(off_txt)}
          </div>
          <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(440px,1fr));gap:14px;margin-top:14px;">
            <div>
              <h3 style="font-size:13.5px;margin:0 0 6px 0;">消融 + ±20% 参数扰动 + 双倍成本(30bps)压力测试</h3>
              <table>
                <thead><tr><th>场景</th><th class="num">真实含息</th><th class="num">含息回撤</th><th class="num">hfq年化</th><th class="num">hfq夏普</th><th class="num">换手</th><th class="num">23-26含息</th></tr></thead>
                <tbody>{st_rows}</tbody>
              </table>
            </div>
            <div>
              <h3 style="font-size:13.5px;margin:0 0 6px 0;">留一行业（Leave-One-Sector-Out）泛化审计</h3>
              <table>
                <thead><tr><th>测试场景</th><th class="num">策略年化</th><th class="num">剩余B&amp;H</th><th class="num">策略夏普</th><th class="num">剩余夏普</th></tr></thead>
                <tbody>{jk_rows}</tbody>
              </table>
            </div>
          </div>
        </section>"""

    page_html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>A股高股息 20 龙头精细化选股看板 (V5)</title>
<style>
  body {{ margin:0; padding:20px; background:#f1f5f9; color:#0f172a; font-family:-apple-system,BlinkMacSystemFont,'Segoe UI','Microsoft YaHei',sans-serif; }}
  .wrap {{ max-width:1220px; margin:0 auto; }}
  .top {{ display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:10px; margin-bottom:16px; }}
  h1 {{ margin:0; font-size:22px; }}
  .sub {{ font-size:13px; color:#475569; margin-top:4px; }}
  .btn {{ display:inline-block; padding:7px 14px; background:#2563eb; color:#fff; text-decoration:none; border-radius:6px; font-size:13px; font-weight:600; }}
  .kpis {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(200px,1fr)); gap:12px; margin-bottom:16px; }}
  .kpi {{ background:#fff; border:1px solid #cbd5e1; border-radius:8px; padding:12px 14px; }}
  .kpi-lbl {{ font-size:12px; color:#64748b; }}
  .kpi-val {{ font-size:20px; font-weight:700; margin-top:4px; }}
  .card {{ background:#fff; border:1px solid #cbd5e1; border-radius:10px; padding:16px 18px; margin-bottom:16px; }}
  h2 {{ margin:0 0 10px 0; font-size:16px; border-left:4px solid #0f172a; padding-left:8px; }}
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
      <h1>A股高股息 20 龙头月度选股看板 ({html.escape(MODEL_DISPLAY_NAME)})</h1>
      <div class="sub">信号日期: {html.escape(live_payload['signal_date'])} · 更新时间: {html.escape(live_payload['generated_at_bjt'])} BJT · 1/3价值(含3年股息分位) + 1/3分红质量 + 1/3平滑趋势 · 超涨减半轮换 · Top4/缓冲Top7/单行业≤2只 + 双护盾(MA120广度+20股池下行波动熔断)</div>
    </div>
    <a class="btn" href="index.html">← 返回 五策略总览与白话详解看板</a>
  </div>

  <div class="kpis">
    <div class="kpi"><div class="kpi-lbl">10年期中国国债收益率 ({html.escape(macro['bond_date'])})</div><div class="kpi-val">{macro['cn10y']:.2f}%</div></div>
    <div class="kpi"><div class="kpi-lbl">当前 Top4 组合平均股息率</div><div class="kpi-val">{avg_dy:.2f}% <span class="muted">(利差 +{avg_dy - macro['cn10y']:.2f}%)</span></div></div>
    <div class="kpi"><div class="kpi-lbl">MA120 慢熊广度护盾 (&lt;35%→半仓)</div><div class="kpi-val">{breadth_pct:.0f}% <span class="muted">({breadth_cnt}/20) · {shield_badge}</span></div></div>
    <div class="kpi"><div class="kpi-lbl">20股池下行波动熔断 (&gt;24%清仓/&lt;18%恢复)</div><div class="kpi-val">{dvol_pct:.2f}% <span class="muted">· {breaker_badge}</span></div></div>
    <div class="kpi"><div class="kpi-lbl">行业分散度 / 月度倒计时 (上次 {html.escape(live_payload['last_rebal_date'])})</div><div class="kpi-val">{n_sectors}/7 行业 · 距下次 {live_payload['days_to_next_rebal']} 天</div></div>
  </div>

  <section class="card">
    <h2>一、A股高股息 20 龙头三支柱精细排位表（含3年股息分位 &amp; 超涨减半防追高）</h2>
    <div class="table-wrap">
      <table>
        <thead><tr><th class="center">排名</th><th>标的 &amp; 行业</th><th class="num">现价</th><th class="center">信号状态</th><th class="num">目标权重</th><th class="num">股息/3年分位</th><th class="num">90日涨跌</th><th class="center">价/质/趋分位</th><th>三支柱拆解 &amp; 排雷体检</th></tr></thead>
        <tbody>{''.join(rows_html)}</tbody>
      </table>
    </div>
  </section>

  {val_section}
</div>
</body>
</html>"""
    AH_DASHBOARD_PATH.write_text(page_html, encoding="utf-8")
    return AH_DASHBOARD_PATH


def run_ah_signal_cycle(
    *,
    force: bool = False,
    force_email: bool = False,
    test_email: bool = False,
    send_email: bool = True,
    preview_html: str = "",
    run_validation: bool = False,
    use_cache: bool = True,
    priority_codes: list[str] | None = None,
) -> dict[str, Any]:
    """End-to-end daily A-share high-dividend evaluation, idempotent state persistence, and optional SMTP alert."""
    ensure_dirs()
    prev_state = (
        json.loads(AH_STATE_PATH.read_text(encoding="utf-8"))
        if AH_STATE_PATH.exists()
        else None
    )

    live_payload = evaluate_live_ah_signals(use_cache=use_cache, priority_codes=priority_codes)
    val_res = run_validation_suite(use_cache=True) if (run_validation or not AH_VALIDATION_JSON_PATH.exists()) else None
    dash_path = generate_ah_signals_html(live_payload, validation=val_res)

    if test_email:
        events = detect_signal_events(live_payload, prev_state)
        subject, text_b, html_b = build_ah_signal_email(live_payload, events, is_test=True)
        if preview_html:
            p = Path(preview_html)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(html_b, encoding="utf-8")
        sent = send_smtp_email(subject, text_b, html_b) if send_email else False
        return {
            "status": "TEST_EMAIL",
            "signal_date": live_payload["signal_date"],
            "email_sent": sent,
            "subject": subject,
            "dashboard": str(dash_path),
            "live": live_payload,
            "events": events,
        }

    last_date = str((prev_state or {}).get("last_signal_date", ""))
    if not force and last_date == live_payload["signal_date"]:
        top_holds = [s for s in live_payload["signals"] if s["target_weight"] >= 0.01]
        return {
            "status": "ALREADY_UPDATED",
            "signal_date": live_payload["signal_date"],
            "email_sent": False,
            "reason": f"Already updated for {last_date}",
            "dashboard": str(dash_path),
            "live": live_payload,
            "events": {
                "is_init": False,
                "should_email": False,
                "triggered": [],
                "top4": top_holds,
                "top6": top_holds,
            },
        }

    events = detect_signal_events(live_payload, prev_state)
    persist_ah_signal_state(live_payload, events)

    email_sent = False
    subject = ""
    if send_email and (events["should_email"] or force_email):
        subject, text_b, html_b = build_ah_signal_email(live_payload, events, is_test=False)
        if preview_html:
            p = Path(preview_html)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(html_b, encoding="utf-8")
        email_sent = send_smtp_email(subject, text_b, html_b)

    return {
        "status": "EXECUTED",
        "signal_date": live_payload["signal_date"],
        "triggered_count": len(events["triggered"]),
        "email_sent": email_sent,
        "subject": subject,
        "dashboard": str(dash_path),
        "live": live_payload,
        "events": events,
    }
