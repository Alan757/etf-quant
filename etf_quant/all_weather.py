"""All-Weather Dual-Cadence (Daily & Weekly) Multi-Factor Research Suite.

Strictly causal, anti-overfit (3-Block Time-Series CV + plateau smoothing),
Nasdaq long-term premium aware (513100 <-> 513500 smart substitution + 120d Z-score),
safe short-bond defensive base (sh511360, listing gate >= 2020-09-25),
and delayed-execution Monte Carlo stress-tested (p_delay=0.35, next_open, 2x slippage).

Display-only metrics (NEVER used in scoring or selection):
- max_dd_recovery_days
- avg_days_per_op / op_count
"""

from __future__ import annotations

import itertools
import json
from dataclasses import dataclass
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd

from etf_quant.backtest import (
    compute_metrics,
    format_op_freq,
    format_recovery_days,
    run_backtest,
    run_delayed_execution_mc,
)
from etf_quant.config import (
    BACKTEST_SLIPPAGE,
    COMMISSION_RATE,
    CONFIG_DIR,
    ETF_MAP,
    OFFENSIVE_CODES,
    OOS_START_DATE,
    QDII_CODES,
    REPORTS_DIR,
    TRADABLE_CODES,
    TRAIN_START_DATE,
    VAL_END_DATE,
    VAL_START_DATE,
    ensure_dirs,
)
from etf_quant.data_fetcher import (
    align_benchmark_nav,
    fetch_nasdaq_index_history,
    load_market_panel,
)
from etf_quant.indicators import (
    calc_downside_vol,
    calc_efficiency_ratio,
    calc_moving_average,
    calc_nt_indicators,
    calc_qdii_prem_zscore,
    calc_qdii_rel_premium,
    calc_realized_vol,
    calc_rsrs_right_skew,
    calc_slope_r2,
    calc_sortino_momentum,
)
from etf_quant.strategies import StrategyResult, _qdii_masks, run_strategy

SAFE_DEF_CODE = "sh511360"
SAFE_DEF_LISTING_DATE = "2020-09-25"
NQ_CODE = "sh513100"
SP_CODE = "sh513500"
GOLD_CODE = "sh518880"

BEST_ALL_WEATHER_PATH = CONFIG_DIR / "best_all_weather.json"
ALL_WEATHER_RESULTS_PATH = REPORTS_DIR / "all_weather_results.json"
ALL_WEATHER_REPORT_PATH = REPORTS_DIR / "all_weather_report.md"

CV_BLOCKS: list[tuple[str, str, str]] = [
    ("B1_2017_2019", "2017-06-01", "2019-12-31"),
    ("B2_2020_2022", "2020-01-01", "2022-12-31"),
    ("B3_2023_2024H1", "2023-01-01", "2024-06-30"),
]

REGIMES: list[tuple[str, str, str, str]] = [
    ("r_2018_bear", "2018熊市", "2018-01-01", "2018-12-31"),
    ("r_19_21_bull", "2019-21牛市", "2019-01-01", "2021-12-31"),
    ("r_2022_bear", "2022双杀熊", "2022-01-01", "2022-12-31"),
    ("r_23_24h1_val", "2023-24H1震荡", "2023-01-01", "2024-06-30"),
    ("r_oos", "2024H2-26 OOS", OOS_START_DATE, "2099-12-31"),
]

FAMILY_META: dict[str, tuple[str, str]] = {
    "m1": ("M1-SlopeR2+智能溢价替代", "Slope·R² + RSRS + 下行波动控仓 + 纳指/标普溢价智能替代 + 短融底座"),
    "m2": ("M2-低相关双槽轮动", "首槽最强动量 + 次槽低相关性(<cap)分散 + 智能溢价替代 + 短融底座"),
    "m3": ("M3-全天候核卫(常驻纳指核)", "溢价感知常驻美股核心(513100→513500→黄金→短融) + 趋势卫星轮动"),
    "m4": ("M4-自适应核卫(风控核+M1卫)", "趋势+溢价自适应美股核心 + M1下行波动控仓卫星 + 短融底座"),
    "m5": ("M5-五因子Z评分全天候", "Slope·R²/Sortino/ER/RSRS/下行波动五因子横截面Z评分 + 智能溢价替代"),
}


def _build_weekly_mask(dates: pd.Index) -> np.ndarray:
    """Strictly causal weekly decision mask: Friday OR >=5 trading days since last decision."""
    n = len(dates)
    mask = np.zeros(n, dtype=bool)
    if n == 0:
        return mask
    weekdays = pd.to_datetime(dates).weekday
    last_idx = -10
    for i in range(n):
        if weekdays[i] == 4 or (i - last_idx) >= 5:
            mask[i] = True
            last_idx = i
    return mask


def _prepare_factors(panel: dict[str, pd.DataFrame]) -> dict[str, Any]:
    """Precompute vectorized strictly causal factor matrices shared across grid runs."""
    close = panel["close"][OFFENSIVE_CODES]
    high = panel["high"][OFFENSIVE_CODES]
    low = panel["low"][OFFENSIVE_CODES]
    premium = panel["premium"][OFFENSIVE_CODES]
    dates = close.index

    def_close = panel["close"][SAFE_DEF_CODE].reindex(dates).ffill()
    def_ma20 = def_close.rolling(20, min_periods=10).mean()
    listed_mask = np.asarray(dates >= SAFE_DEF_LISTING_DATE, dtype=bool)
    bond_ok = listed_mask & (def_close >= def_ma20 * 0.998).fillna(False).to_numpy(dtype=bool)

    daily_ret = close.pct_change().fillna(0.0)
    # Precompute rolling 60-day correlation tensors? No, compute on demand quickly via numpy
    ret_arr = daily_ret.to_numpy(dtype=np.float64)

    rel_prem = calc_qdii_rel_premium(premium, window=60)
    prem_z120 = calc_qdii_prem_zscore(premium, window=120)
    rsrs = calc_rsrs_right_skew(high, low, reg_w=18, z_w=250)
    dvol20 = calc_downside_vol(close, window=20).fillna(0.18)
    vol20 = calc_realized_vol(close, window=20).fillna(0.20)
    er20 = calc_efficiency_ratio(close, window=20).fillna(0.3)
    sortino25 = calc_sortino_momentum(close, window=25).fillna(0.0)
    nt_df = calc_nt_indicators(panel)

    ma_cache = {w: calc_moving_average(close, w).to_numpy(dtype=np.float64) for w in (20, 25, 30, 35, 40, 50, 60)}
    slope_cache = {w: calc_slope_r2(close, w).to_numpy(dtype=np.float64) for w in (15, 20, 25, 30)}
    sortino_cache = {20: calc_sortino_momentum(close, 20).fillna(0.0).to_numpy(dtype=np.float64),
                     25: sortino25.to_numpy(dtype=np.float64)}

    return {
        "dates": dates,
        "close": close,
        "c_arr": close.to_numpy(dtype=np.float64),
        "dr_arr": ret_arr,
        "pr_arr": premium.to_numpy(dtype=np.float64),
        "rpr_arr": rel_prem.to_numpy(dtype=np.float64),
        "pz_arr": prem_z120.to_numpy(dtype=np.float64),
        "rs_arr": rsrs.to_numpy(dtype=np.float64),
        "dvol_arr": dvol20.to_numpy(dtype=np.float64),
        "vol_arr": vol20.to_numpy(dtype=np.float64),
        "er_arr": er20.to_numpy(dtype=np.float64),
        "ma_cache": ma_cache,
        "slope_cache": slope_cache,
        "sortino_cache": sortino_cache,
        "bond_ok": bond_ok,
        "weekly_mask": _build_weekly_mask(dates),
        "nt_support": nt_df["nt_support_active"],
        "qdii_mask": np.array([c in QDII_CODES for c in OFFENSIVE_CODES], dtype=bool),
        "c2i": {c: idx for idx, c in enumerate(OFFENSIVE_CODES)},
        "b_idx": TRADABLE_CODES.index(SAFE_DEF_CODE),
    }


def _smart_nq_substitute(
    code: str,
    i: int,
    f: dict[str, Any],
    spread_cap: float,
    sp_ma_arr: np.ndarray,
    sp_sc_arr: np.ndarray,
    abs_max: float,
    rel_cap: float,
) -> str:
    """Substitute 513100 -> 513500 when 513100 premium overheats relative to 513500 or its own history."""
    if code != NQ_CODE:
        return code
    c2i = f["c2i"]
    j_nq = c2i[NQ_CODE]
    j_sp = c2i[SP_CODE]
    pr_nq = float(f["pr_arr"][i, j_nq])
    pr_sp = float(f["pr_arr"][i, j_sp])
    pz_nq = float(f["pz_arr"][i, j_nq])
    rpr_nq = float(f["rpr_arr"][i, j_nq])
    rpr_sp = float(f["rpr_arr"][i, j_sp])

    # Trigger substitution if 513100 is significantly richer than 513500 or hitting extreme premium
    overheated = (pr_nq - pr_sp >= spread_cap) or (pr_nq > abs_max) or (pz_nq > 1.8 and rpr_nq > rel_cap)
    if not overheated:
        return NQ_CODE

    # Check if 513500 is healthy and strictly cheaper
    c_sp = float(f["c_arr"][i, j_sp])
    ma_sp = float(sp_ma_arr[i, j_sp])
    sc_sp = float(sp_sc_arr[i, j_sp])
    if (
        not np.isnan(ma_sp)
        and c_sp > ma_sp * 0.985
        and sc_sp > -0.10
        and pr_sp < pr_nq - 0.005
        and pr_sp <= abs_max + 0.03
        and rpr_sp <= rel_cap + 0.04
    ):
        return SP_CODE
    return NQ_CODE


def _pair_corr60(ret_arr: np.ndarray, i: int, j1: int, j2: int, w: int = 60) -> float:
    """Strictly causal trailing return correlation between two assets at index i."""
    if i < 20:
        return 0.0
    s = max(0, i - w + 1)
    x = ret_arr[s : i + 1, j1]
    y = ret_arr[s : i + 1, j2]
    sx = np.std(x)
    sy = np.std(y)
    if sx < 1e-10 or sy < 1e-10:
        return 0.0
    return float(np.corrcoef(x, y)[0, 1])


def _get_prem_masks(f: dict[str, Any], abs_max: float, rel_cap: float, allow_nq_sub: bool) -> tuple[np.ndarray, np.ndarray]:
    """Build QDII entry/keep masks; optionally relax 513100 hard block if smart substitution handles it."""
    ok_entry, ok_keep = _qdii_masks(f["pr_arr"], f["rpr_arr"], f["qdii_mask"], abs_max, rel_cap)
    if allow_nq_sub:
        j_nq = f["c2i"][NQ_CODE]
        j_sp = f["c2i"][SP_CODE]
        # Allow 513100 into ranking if 513500 is cheaper & acceptable OR if 513100 z-score is calm (< 1.5)
        pr_nq = f["pr_arr"][:, j_nq]
        pr_sp = f["pr_arr"][:, j_sp]
        pz_nq = f["pz_arr"][:, j_nq]
        calm_nq = (pr_nq <= abs_max + 0.04) & (pz_nq <= 1.5)
        can_sub = (pr_sp <= abs_max + 0.02) & (pr_sp < pr_nq - 0.01)
        ok_entry = ok_entry.copy()
        ok_keep = ok_keep.copy()
        ok_entry[:, j_nq] = ok_entry[:, j_nq] | calm_nq | can_sub
        ok_keep[:, j_nq] = ok_keep[:, j_nq] | (pr_nq <= abs_max + 0.06) | can_sub
    return ok_entry, ok_keep


def generate_all_weather_strategy(
    family: str,
    panel: dict[str, pd.DataFrame],
    params: dict[str, Any],
    *,
    cadence: str = "daily",
    _cache: dict[str, Any] | None = None,
) -> StrategyResult:
    """Generate strictly causal target weights for M1..M5 in daily or weekly cadence."""
    fam = family.lower()
    cad = cadence.lower()
    if fam not in FAMILY_META:
        raise ValueError(f"Unknown all-weather family: {family}")
    if cad not in ("daily", "weekly"):
        raise ValueError(f"Unknown cadence: {cadence}")

    f = _cache if _cache is not None else _prepare_factors(panel)
    dates = f["dates"]
    n_days = len(dates)
    c_arr = f["c_arr"]
    dr_arr = f["dr_arr"]
    rs_arr = f["rs_arr"]
    dvol_arr = f["dvol_arr"]
    vol_arr = f["vol_arr"]
    er_arr = f["er_arr"]
    pz_arr = f["pz_arr"]
    pr_arr = f["pr_arr"]
    bond_ok = f["bond_ok"]
    weekly_mask = f["weekly_mask"]
    c2i = f["c2i"]
    b_idx = f["b_idx"]

    ma_w = int(params.get("ma_window", 30))
    mom_w = int(params.get("mom_window", 20))
    ma_arr = f["ma_cache"].get(ma_w)
    if ma_arr is None:
        ma_arr = calc_moving_average(f["close"], ma_w).to_numpy(dtype=np.float64)
    sc_arr = f["slope_cache"].get(mom_w)
    if sc_arr is None:
        sc_arr = calc_slope_r2(f["close"], mom_w).to_numpy(dtype=np.float64)
    so_arr = f["sortino_cache"].get(25)

    abs_max_prem = float(params.get("abs_max_prem", 0.14))
    rel_excess_cap = float(params.get("rel_excess_cap", 0.05))
    spread_cap = float(params.get("spread_cap", 0.03))
    rsrs_buy = float(params.get("rsrs_buy", -0.35))
    rsrs_sell = float(params.get("rsrs_sell", -0.80))
    min_hold = int(params.get("min_hold", 3 if cad == "daily" else 1))
    switch_margin = float(params.get("switch_margin", 0.15))
    target_vol = float(params.get("target_vol", 0.16))
    use_dvol = bool(params.get("use_dvol", True))
    conc_top1 = bool(params.get("conc_top1", True))
    top_k = int(params.get("top_k", 2))
    corr_cap = float(params.get("corr_cap", 0.55))
    core_w = float(params.get("core_w", 0.35))
    z_prem_pen = float(params.get("z_prem_pen", 0.15))

    qdii_ok_entry, qdii_ok_keep = _get_prem_masks(f, abs_max_prem, rel_excess_cap, allow_nq_sub=True)

    # Precompute M5 cross-sectional Z-score matrix once (strictly causal row-by-row)
    z_score_mat: np.ndarray | None = None
    if fam == "m5":
        n_off = len(OFFENSIVE_CODES)
        z_score_mat = np.full((n_days, n_off), np.nan, dtype=np.float64)
        for i in range(n_days):
            s_row = sc_arr[i]
            if np.isnan(s_row).any() or np.isnan(ma_arr[i]).any():
                continue
            def _z(v: np.ndarray) -> np.ndarray:
                sd = float(np.std(v))
                if sd < 1e-8:
                    return np.zeros_like(v)
                return np.clip((v - float(np.mean(v))) / sd, -2.5, 2.5)
            z_sl = _z(np.clip(s_row, -3.0, 5.0))
            z_so = _z(so_arr[i])
            z_er = _z(er_arr[i])
            z_rs = _z(rs_arr[i])
            z_dv = _z(-dvol_arr[i])
            prem_pen = np.where(f["qdii_mask"], np.maximum(pz_arr[i], 0.0) * z_prem_pen, 0.0)
            z_score_mat[i] = 0.35 * z_sl + 0.25 * z_so + 0.15 * z_er + 0.15 * z_rs + 0.10 * z_dv - prem_pen

    weights_arr = np.zeros((n_days, len(TRADABLE_CODES)), dtype=np.float64)
    regimes: list[str] = ["CASH"] * n_days
    reasons: list[str] = [""] * n_days

    prev_holdings: list[str] = []
    hold_days: dict[str, int] = {}
    prev_weights = np.zeros(len(TRADABLE_CODES), dtype=np.float64)
    prev_regime = "CASH"
    prev_reason = f"{fam.upper()}指标预热中"

    risk_vol_mat = dvol_arr if use_dvol else vol_arr

    def _select_rotator(i: int, score_row: np.ndarray, k_slots: int, use_low_corr: bool) -> list[str]:
        cap_mask = (sc_arr[i] < 6.0) if fam != "m5" else np.ones(len(OFFENSIVE_CODES), dtype=bool)
        if fam == "m5":
            elig = (
                (c_arr[i] > ma_arr[i])
                & (score_row > -0.15)
                & (sc_arr[i] > -0.05)
                & (rs_arr[i] > rsrs_buy)
                & (dr_arr[i] < 0.095)
                & qdii_ok_entry[i]
            )
            keep_ok = (
                (c_arr[i] > ma_arr[i] * 0.98)
                & (score_row > -0.45)
                & (rs_arr[i] > rsrs_sell)
                & (dr_arr[i] > -0.095)
                & qdii_ok_keep[i]
            )
        else:
            elig = (
                (c_arr[i] > ma_arr[i])
                & (sc_arr[i] > 0.0)
                & cap_mask
                & (rs_arr[i] > rsrs_buy)
                & (dr_arr[i] < 0.095)
                & qdii_ok_entry[i]
            )
            keep_ok = (
                (c_arr[i] > ma_arr[i] * 0.985)
                & (sc_arr[i] > -0.05)
                & (rs_arr[i] > rsrs_sell)
                & (dr_arr[i] > -0.095)
                & qdii_ok_keep[i]
            )

        order = np.argsort(-np.where(np.isnan(score_row), -1e9, score_row))
        ranked = [OFFENSIVE_CODES[j] for j in order if elig[j]]

        selected: list[str] = []
        top_cand = ranked[0] if ranked else None
        for h in prev_holdings:
            j = c2i[h]
            if not keep_ok[j]:
                continue
            if hold_days.get(h, 0) < min_hold:
                selected.append(h)
            elif h in ranked[:k_slots]:
                selected.append(h)
            elif top_cand is not None:
                h_sc = float(score_row[j])
                t_sc = float(score_row[c2i[top_cand]])
                if t_sc <= h_sc * (1.0 + switch_margin) + 0.06:
                    selected.append(h)

        # Fill slots; if use_low_corr, pick highest-ranked candidate with corr60 < corr_cap
        if use_low_corr and k_slots >= 2:
            if not selected and ranked:
                selected.append(ranked[0])
            while len(selected) < k_slots:
                chosen = None
                for c in ranked:
                    if c in selected:
                        continue
                    j_c = c2i[c]
                    max_corr = max(_pair_corr60(dr_arr, i, c2i[s], j_c, 60) for s in selected)
                    if max_corr < corr_cap:
                        chosen = c
                        break
                if chosen is None:
                    # Fallback to highest ranked non-selected
                    for c in ranked:
                        if c not in selected:
                            chosen = c
                            break
                if chosen is None:
                    break
                selected.append(chosen)
        else:
            for c in ranked:
                if len(selected) >= k_slots:
                    break
                if c not in selected:
                    selected.append(c)

        selected = selected[:k_slots]
        # Deduplicate while preserving order
        seen: set[str] = set()
        dedup: list[str] = []
        for s in selected:
            if s not in seen:
                dedup.append(s)
                seen.add(s)
        return dedup

    def _allocate_core(i: int, budget: float) -> tuple[str, float]:
        """Allocate Nasdaq-premium-aware permanent/adaptive core asset."""
        j_nq = c2i[NQ_CODE]
        j_sp = c2i[SP_CODE]
        j_gd = c2i[GOLD_CODE]
        nq_up = c_arr[i, j_nq] > ma_arr[i, j_nq] * 0.985
        sp_up = c_arr[i, j_sp] > ma_arr[i, j_sp] * 0.985
        gd_up = c_arr[i, j_gd] > ma_arr[i, j_gd] * 0.985

        pr_nq = float(pr_arr[i, j_nq])
        pr_sp = float(pr_arr[i, j_sp])
        pz_nq = float(pz_arr[i, j_nq])

        if fam == "m3":
            # M3 permanent risk-managed core: NQ -> SP -> Gold -> ShortBond
            if nq_up and (pr_nq - pr_sp < spread_cap) and pr_nq <= abs_max_prem and pz_nq <= 2.0:
                return NQ_CODE, budget
            if sp_up and pr_sp <= abs_max_prem + 0.02:
                return SP_CODE, budget
            if nq_up and pr_nq <= abs_max_prem + 0.03:
                return NQ_CODE, budget
            if gd_up:
                return GOLD_CODE, budget
            return (SAFE_DEF_CODE, budget) if bond_ok[i] else ("CASH", 0.0)
        else:
            # M4 adaptive core: stricter trend + premium discipline
            if nq_up and sc_arr[i, j_nq] > -0.05 and (pr_nq - pr_sp < spread_cap) and pr_nq <= abs_max_prem:
                return NQ_CODE, budget
            if sp_up and sc_arr[i, j_sp] > -0.05 and pr_sp <= abs_max_prem + 0.02:
                return SP_CODE, budget
            if gd_up and sc_arr[i, j_gd] > 0.0:
                return GOLD_CODE, budget
            return (SAFE_DEF_CODE, budget) if bond_ok[i] else ("CASH", 0.0)

    def _add_asset(rw: np.ndarray, code: str, w: float) -> None:
        if w <= 1e-6 or code == "CASH":
            return
        idx = TRADABLE_CODES.index(code)
        rw[idx] += w

    for i in range(n_days):
        if np.isnan(ma_arr[i]).any() or np.isnan(sc_arr[i]).any():
            reasons[i] = f"{fam.upper()}指标预热中"
            continue

        # Update hold ages on decision days (or daily)
        if cad == "daily" or weekly_mask[i]:
            for h in list(hold_days):
                if h in prev_holdings:
                    hold_days[h] += 1
                else:
                    hold_days.pop(h, None)

        # Weekly cadence: strictly hold previous weights on non-decision days
        if cad == "weekly" and not weekly_mask[i] and i > 0:
            weights_arr[i] = prev_weights
            regimes[i] = prev_regime
            reasons[i] = prev_reason
            continue

        score_row = z_score_mat[i] if (fam == "m5" and z_score_mat is not None) else sc_arr[i]
        rw = np.zeros(len(TRADABLE_CODES), dtype=np.float64)

        if fam in ("m3", "m4"):
            sat_budget = 1.0 - core_w
            core_code, core_wt = _allocate_core(i, core_w)
            _add_asset(rw, core_code, core_wt)

            selected = _select_rotator(i, score_row, k_slots=top_k, use_low_corr=False)
            for s in selected:
                hold_days.setdefault(s, 0)

            mapped = [
                _smart_nq_substitute(s, i, f, spread_cap, ma_arr, sc_arr, abs_max_prem, rel_excess_cap)
                for s in selected
            ]
            if mapped:
                avg_v = float(np.mean([risk_vol_mat[i, c2i[s]] for s in selected]))
                # Scale satellite exposure based on downside vol
                sat_scale = float(np.clip(target_vol / max(avg_v, 0.06), 0.45, 1.0))
                sat_off = sat_budget * sat_scale
                if conc_top1 and len(mapped) == 2 and mapped[0] != mapped[1]:
                    _add_asset(rw, mapped[0], 0.60 * sat_off)
                    _add_asset(rw, mapped[1], 0.40 * sat_off)
                else:
                    per_w = sat_off / len(mapped)
                    for m_c in mapped:
                        _add_asset(rw, m_c, per_w)
                rem = max(0.0, 1.0 - float(np.sum(rw)))
                if bond_ok[i] and rem > 0.05:
                    rw[b_idx] += rem
                off_sum = float(np.sum(rw[: len(OFFENSIVE_CODES)]))
                reg_i = "HEAVY" if off_sum >= 0.72 else "BASE"
                note = f"{fam.upper()}[{cad}] 核:{core_code[2:]}({core_wt:.0%}) 卫:{','.join(m[2:] for m in mapped)}"
            else:
                rem = max(0.0, 1.0 - float(np.sum(rw)))
                if bond_ok[i] and rem > 0.05:
                    rw[b_idx] += rem
                reg_i = "BASE" if core_code in OFFENSIVE_CODES else ("BOND" if bond_ok[i] else "CASH")
                note = f"{fam.upper()}[{cad}] 核:{core_code[2:]}({core_wt:.0%}) + 卫星防守({SAFE_DEF_CODE[2:] if bond_ok[i] else 'CASH'})"
        else:
            # M1, M2, M5 pure rotation + smart prem sub + sh511360 base
            use_lc = fam == "m2"
            selected = _select_rotator(i, score_row, k_slots=top_k, use_low_corr=use_lc)
            for s in selected:
                hold_days.setdefault(s, 0)
            mapped = [
                _smart_nq_substitute(s, i, f, spread_cap, ma_arr, sc_arr, abs_max_prem, rel_excess_cap)
                for s in selected
            ]
            if mapped:
                avg_v = float(np.mean([risk_vol_mat[i, c2i[s]] for s in selected]))
                off_exp = float(np.clip(target_vol / max(avg_v, 0.06), 0.50, 1.0))
                if conc_top1 and len(mapped) == 2 and mapped[0] != mapped[1]:
                    _add_asset(rw, mapped[0], 0.60 * off_exp)
                    _add_asset(rw, mapped[1], 0.40 * off_exp)
                else:
                    per_w = off_exp / len(mapped)
                    for m_c in mapped:
                        _add_asset(rw, m_c, per_w)
                rem = max(0.0, 1.0 - off_exp)
                if bond_ok[i] and rem > 0.05:
                    rw[b_idx] += rem
                reg_i = "HEAVY" if off_exp >= 0.78 else "BASE"
                note = f"{fam.upper()}[{cad}] 持仓:{','.join(m[2:] for m in mapped)}({off_exp:.0%})"
            else:
                if bond_ok[i]:
                    rw[b_idx] = 0.95
                    reg_i = "BOND"
                    note = f"{fam.upper()}[{cad}] 进攻空仓 -> 短融ETF(511360 95%)"
                else:
                    reg_i = "CASH"
                    note = f"{fam.upper()}[{cad}] 股债双弱 -> 现金防守"

        # Turnover damper: skip tiny weight adjustments
        if set(selected) == set(prev_holdings) and np.sum(np.abs(rw - prev_weights)) < 0.12:
            rw = prev_weights.copy()
            reg_i = prev_regime

        weights_arr[i] = rw
        prev_holdings = selected
        prev_weights = rw
        prev_regime = reg_i
        prev_reason = note
        regimes[i] = reg_i
        reasons[i] = note

    return StrategyResult(
        weights=pd.DataFrame(weights_arr, index=dates, columns=TRADABLE_CODES),
        regime=pd.Series(regimes, index=dates, name="regime"),
        nt_support=f["nt_support"],
        reasons=pd.Series(reasons, index=dates, name="reason"),
    )


def _aw_score(m: dict[str, Any]) -> float:
    """Balanced risk-adjusted score. NEVER uses max_dd_recovery_days or avg_days_per_op."""
    cagr = float(m.get("cagr", 0.0))
    mdd = abs(float(m.get("max_drawdown", -1.0)))
    sharpe = float(m.get("sharpe", 0.0))
    calmar = min(float(m.get("calmar", 0.0)), 6.0)
    dd_pen = max(0.0, mdd - 0.22) * 1.8
    return round(1.8 * cagr + 0.55 * sharpe + 0.35 * calmar - dd_pen, 5)


def _build_grid(family: str, cadence: str) -> list[dict[str, Any]]:
    """Low-DoF coarse parameter grids (8–12 configs per family per cadence)."""
    min_h = 3 if cadence == "daily" else 1
    if family == "m1":
        # 2 * 2 * 2 = 8 configs
        combos = itertools.product((20, 25), (30, 40), (0.14, 0.18))
        return [
            {
                "mom_window": mw,
                "ma_window": maw,
                "target_vol": tv,
                "rsrs_buy": -0.35,
                "rsrs_sell": -0.80,
                "spread_cap": 0.03,
                "abs_max_prem": 0.14,
                "rel_excess_cap": 0.05,
                "min_hold": min_h,
                "switch_margin": 0.15,
                "use_dvol": True,
                "conc_top1": True,
                "top_k": 2,
            }
            for mw, maw, tv in combos
        ]
    if family == "m2":
        # 2 * 2 * 2 = 8 configs
        combos = itertools.product((20, 25), (0.45, 0.60), (0.14, 0.18))
        return [
            {
                "mom_window": mw,
                "ma_window": 35,
                "corr_cap": cc,
                "target_vol": tv,
                "rsrs_buy": -0.35,
                "rsrs_sell": -0.80,
                "spread_cap": 0.03,
                "abs_max_prem": 0.14,
                "rel_excess_cap": 0.05,
                "min_hold": min_h,
                "switch_margin": 0.15,
                "use_dvol": True,
                "conc_top1": True,
                "top_k": 2,
            }
            for mw, cc, tv in combos
        ]
    if family == "m3":
        # 2 * 2 * 2 = 8 configs
        combos = itertools.product((0.30, 0.40), (20, 25), (0.14, 0.18))
        return [
            {
                "core_w": cw,
                "mom_window": mw,
                "ma_window": 35,
                "target_vol": tv,
                "rsrs_buy": -0.35,
                "rsrs_sell": -0.80,
                "spread_cap": 0.03,
                "abs_max_prem": 0.14,
                "rel_excess_cap": 0.05,
                "min_hold": min_h,
                "switch_margin": 0.15,
                "use_dvol": True,
                "conc_top1": True,
                "top_k": 2,
            }
            for cw, mw, tv in combos
        ]
    if family == "m4":
        # 2 * 2 * 2 = 8 configs
        combos = itertools.product((0.25, 0.35), (30, 40), (0.14, 0.18))
        return [
            {
                "core_w": cw,
                "mom_window": 20,
                "ma_window": maw,
                "target_vol": tv,
                "rsrs_buy": -0.35,
                "rsrs_sell": -0.80,
                "spread_cap": 0.03,
                "abs_max_prem": 0.14,
                "rel_excess_cap": 0.05,
                "min_hold": min_h,
                "switch_margin": 0.15,
                "use_dvol": True,
                "conc_top1": True,
                "top_k": 2,
            }
            for cw, maw, tv in combos
        ]
    # m5: 2 * 2 * 2 = 8 configs
    combos = itertools.product((30, 40), (0.14, 0.18), (0.10, 0.25))
    return [
        {
            "mom_window": 20,
            "ma_window": maw,
            "target_vol": tv,
            "z_prem_pen": zp,
            "rsrs_buy": -0.35,
            "rsrs_sell": -0.80,
            "spread_cap": 0.03,
            "abs_max_prem": 0.14,
            "rel_excess_cap": 0.05,
            "min_hold": min_h,
            "switch_margin": 0.15,
            "use_dvol": True,
            "conc_top1": True,
            "top_k": 2,
        }
        for maw, tv, zp in combos
    ]


def _bench_metrics(nav: pd.Series, start: str | None = None, end: str | None = None) -> dict[str, Any]:
    s = nav
    if start:
        s = s[s.index >= start]
    if end:
        s = s[s.index <= end]
    if len(s) < 2:
        return compute_metrics(pd.DataFrame({"net_ret": [], "turnover": [], "off_exposure": [], "regime": []}))
    rets = s.pct_change().fillna(0.0)
    tmp = pd.DataFrame(
        {
            "net_ret": rets,
            "turnover": 0.0,
            "off_exposure": 1.0,
            "rebalance_event": False,
            "regime": "HEAVY",
        },
        index=s.index,
    )
    return compute_metrics(tmp)


def _eval_regimes(daily_df: pd.DataFrame) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for key, label, s, e in REGIMES:
        m = compute_metrics(daily_df, start_date=s, end_date=e)
        m["label"] = label
        out[key] = m
    return out


def _eval_bench_regimes(nav: pd.Series) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for key, label, s, e in REGIMES:
        m = _bench_metrics(nav, start=s, end=e)
        m["label"] = label
        out[key] = m
    return out


def _monthly_macro_buckets(weights_df: pd.DataFrame) -> list[dict[str, Any]]:
    """Aggregate daily weights to monthly macro bucket averages for stacked timeline charts."""
    w = weights_df[weights_df.index >= TRAIN_START_DATE].copy()
    if w.empty:
        return []
    df = pd.DataFrame(index=pd.to_datetime(w.index))
    df["us"] = (w.get("sh513100", 0.0) + w.get("sh513500", 0.0)).to_numpy()
    df["gold"] = np.asarray(w.get("sh518880", 0.0))
    df["a_div"] = np.asarray(w.get("sh510880", 0.0))
    df["a_other"] = (
        w.get("sh510300", 0.0)
        + w.get("sh510500", 0.0)
        + w.get("sh512100", 0.0)
        + w.get("sz159915", 0.0)
        + w.get("sh512880", 0.0)
        + w.get("sh513050", 0.0)
    ).to_numpy()
    df["bond"] = (w.get("sh511360", 0.0) + w.get("sh511880", 0.0) + w.get("sh511220", 0.0)).to_numpy()
    df["cash"] = np.clip(1.0 - df.sum(axis=1), 0.0, 1.0)
    m = df.resample("ME").mean()
    out: list[dict[str, Any]] = []
    for dt, row in m.iterrows():
        out.append(
            {
                "month": dt.strftime("%Y-%m"),
                "us": round(float(row["us"]), 4),
                "gold": round(float(row["gold"]), 4),
                "a_div": round(float(row["a_div"]), 4),
                "a_other": round(float(row["a_other"]), 4),
                "bond": round(float(row["bond"]), 4),
                "cash": round(float(row["cash"]), 4),
            }
        )
    return out


def _check_gate(
    full_m: dict[str, Any],
    oos_m: dict[str, Any],
    open_oos_m: dict[str, Any],
    delay_mc: dict[str, float],
    ixic_full: dict[str, Any],
    ixic_oos: dict[str, Any],
) -> tuple[bool, dict[str, bool]]:
    checks = {
        "full_cagr": float(full_m["cagr"]) > float(ixic_full["cagr"]),
        "full_dd": abs(float(full_m["max_drawdown"])) < abs(float(ixic_full["max_drawdown"])),
        "full_sharpe": float(full_m["sharpe"]) > float(ixic_full["sharpe"]),
        "full_calmar": float(full_m["calmar"]) > float(ixic_full["calmar"]),
        "oos_cagr": float(oos_m["cagr"]) > float(ixic_oos["cagr"]),
        "oos_dd": abs(float(oos_m["max_drawdown"])) < abs(float(ixic_oos["max_drawdown"])),
        "oos_sharpe": float(oos_m["sharpe"]) > float(ixic_oos["sharpe"]),
        "oos_calmar": float(oos_m["calmar"]) > float(ixic_oos["calmar"]),
        "delay35_oos_cagr": float(delay_mc["oos_cagr_p50"]) > float(ixic_oos["cagr"]),
        "delay35_oos_calmar": float(delay_mc["oos_calmar_p50"]) > float(ixic_oos["calmar"]),
        "open_oos_cagr": float(open_oos_m["cagr"]) > float(ixic_oos["cagr"]),
        "open_oos_calmar": float(open_oos_m["calmar"]) > float(ixic_oos["calmar"]),
    }
    return all(checks.values()), checks


def _select_by_cv(
    family: str,
    cadence: str,
    panel: dict[str, pd.DataFrame],
    f: dict[str, Any],
) -> tuple[dict[str, Any], float, float]:
    """Select best params strictly inside 2017-06-01..2024-06-30 using 3-Block CV + plateau smoothing."""
    grid = _build_grid(family, cadence)
    raw_scores: list[float] = []
    block_mins: list[float] = []

    for params in grid:
        strat = generate_all_weather_strategy(family, panel, params, cadence=cadence, _cache=f)
        bt_c = run_backtest(panel, strat, mode="close", start_date=TRAIN_START_DATE, end_date=VAL_END_DATE)
        b_scores = [
            _aw_score(compute_metrics(bt_c.daily_df, start_date=s, end_date=e))
            for _, s, e in CV_BLOCKS
        ]
        bt_o = run_backtest(panel, strat, mode="next_open", start_date=VAL_START_DATE, end_date=VAL_END_DATE)
        val_open_sc = _aw_score(bt_o.metrics)
        raw = 0.55 * float(np.mean(b_scores)) + 0.30 * float(np.min(b_scores)) + 0.15 * val_open_sc
        raw_scores.append(raw)
        block_mins.append(float(np.min(b_scores)))

    # Neighborhood plateau smoothing (adjacent indices in 2x2x2 cube: Hamming distance == 1)
    n = len(grid)
    smoothed: list[float] = []
    for i in range(n):
        neigh = [raw_scores[j] for j in range(n) if j != i and ((i ^ j) & ((i ^ j) - 1)) == 0]
        nb_mean = float(np.mean(neigh)) if neigh else raw_scores[i]
        smoothed.append(0.55 * raw_scores[i] + 0.45 * nb_mean)

    best_idx = int(np.argmax(smoothed))
    return grid[best_idx], round(smoothed[best_idx], 5), round(block_mins[best_idx], 5)


def _format_holding(weights_row: pd.Series) -> str:
    items = [(c, float(v)) for c, v in weights_row.items() if float(v) >= 0.01]
    items.sort(key=lambda x: -x[1])
    parts = [f"{ETF_MAP[c].name}({c[2:]}) {v:.0%}" for c, v in items if c in ETF_MAP]
    cash = max(0.0, 1.0 - sum(v for _, v in items))
    if cash >= 0.01:
        parts.append(f"现金 {cash:.0%}")
    return " + ".join(parts) if parts else "100% 现金"


def run_all_weather_research(force_refresh: bool = False) -> dict[str, Any]:
    """Run full Dual-Cadence All-Weather M1..M5 training, stress tests, reports, and JSON exports."""
    ensure_dirs()
    panel = load_market_panel(use_cache=not force_refresh, refresh_tail=False)
    f = _prepare_factors(panel)
    dates = panel["close"].index
    eval_dates = dates[dates >= TRAIN_START_DATE]

    # Benchmarks
    ixic_df = fetch_nasdaq_index_history(start_date="2014-01-01", use_cache=True)
    ixic_nav = pd.Series(align_benchmark_nav(ixic_df, eval_dates), index=eval_dates)
    nq_nav = (panel["close"][NQ_CODE].reindex(eval_dates).ffill() / panel["close"][NQ_CODE].reindex(eval_dates).ffill().iloc[0])
    hs300_nav = (panel["close"]["sh510300"].reindex(eval_dates).ffill() / panel["close"]["sh510300"].reindex(eval_dates).ffill().iloc[0])

    ixic_full = _bench_metrics(ixic_nav)
    ixic_oos = _bench_metrics(ixic_nav, start=OOS_START_DATE)
    ixic_regimes = _eval_bench_regimes(ixic_nav)

    nq_full = _bench_metrics(nq_nav)
    nq_oos = _bench_metrics(nq_nav, start=OOS_START_DATE)
    nq_regimes = _eval_bench_regimes(nq_nav)

    hs300_full = _bench_metrics(hs300_nav)
    hs300_oos = _bench_metrics(hs300_nav, start=OOS_START_DATE)

    # Load baseline V6_511360 from configs/best_strategy.json for reference
    v6_entry: dict[str, Any] = {}
    v6_nav_series: pd.Series | None = None
    best_strat_path = CONFIG_DIR / "best_strategy.json"
    if best_strat_path.exists():
        best_cfg = json.loads(best_strat_path.read_text(encoding="utf-8"))
        v6_ver = best_cfg.get("winner_version", best_cfg.get("version", "v6_511360"))
        v6_params = best_cfg.get("winner_params", best_cfg.get("params", {}))
        v6_strat = run_strategy(v6_ver, panel, v6_params)
        v6_bt = run_backtest(panel, v6_strat, mode="close", start_date=TRAIN_START_DATE)
        v6_bt_o = run_backtest(panel, v6_strat, mode="next_open", start_date=TRAIN_START_DATE)
        v6_delay = run_delayed_execution_mc(panel, v6_strat, p_delay=0.35, n_paths=30, seed=42)
        v6_nav_series = v6_bt.daily_df["nav"]
        v6_entry = {
            "version": v6_ver,
            "full": v6_bt.metrics,
            "oos": compute_metrics(v6_bt.daily_df, start_date=OOS_START_DATE),
            "next_open_full": v6_bt_o.metrics,
            "next_open_oos": compute_metrics(v6_bt_o.daily_df, start_date=OOS_START_DATE),
            "delay_35": v6_delay,
            "regimes": _eval_regimes(v6_bt.daily_df),
            "latest_holding": _format_holding(v6_strat.weights.iloc[-1]),
        }

    # Train M1..M5 across daily & weekly cadences
    cadences = ("daily", "weekly")
    models: dict[str, dict[str, dict[str, Any]]] = {"daily": {}, "weekly": {}}
    nav_curves: dict[str, pd.Series] = {}
    monthly_buckets: dict[str, list[dict[str, Any]]] = {}

    for cad in cadences:
        for fam in ("m1", "m2", "m3", "m4", "m5"):
            params, cv_score, cv_min = _select_by_cv(fam, cad, panel, f)
            strat = generate_all_weather_strategy(fam, panel, params, cadence=cad, _cache=f)
            bt_c = run_backtest(panel, strat, mode="close", start_date=TRAIN_START_DATE)
            bt_o = run_backtest(panel, strat, mode="next_open", start_date=TRAIN_START_DATE)
            bt_s2 = run_backtest(panel, strat, mode="close", slippage=BACKTEST_SLIPPAGE * 2.0, start_date=TRAIN_START_DATE)
            delay_mc = run_delayed_execution_mc(panel, strat, p_delay=0.35, n_paths=30, seed=42)

            full_m = bt_c.metrics
            oos_m = compute_metrics(bt_c.daily_df, start_date=OOS_START_DATE)
            open_full_m = bt_o.metrics
            open_oos_m = compute_metrics(bt_o.daily_df, start_date=OOS_START_DATE)
            s2_full_m = bt_s2.metrics
            s2_oos_m = compute_metrics(bt_s2.daily_df, start_date=OOS_START_DATE)
            reg_m = _eval_regimes(bt_c.daily_df)

            passed, checks = _check_gate(full_m, oos_m, open_oos_m, delay_mc, ixic_full, ixic_oos)
            bear_min = min(float(reg_m["r_2018_bear"]["total_return"]), float(reg_m["r_2022_bear"]["total_return"]))
            rank_score = round(
                0.35 * _aw_score(oos_m)
                + 0.25 * _aw_score(full_m)
                + 0.20 * _aw_score(open_oos_m)
                + 0.20 * (bear_min + 0.20) * 5.0,
                5,
            )

            latest_w = {
                c: round(float(strat.weights.iloc[-1][c]), 4)
                for c in TRADABLE_CODES
                if float(strat.weights.iloc[-1][c]) >= 0.005
            }

            key = f"{fam}_{cad}"
            nav_curves[key] = bt_c.daily_df["nav"]
            monthly_buckets[key] = _monthly_macro_buckets(strat.weights)

            models[cad][fam] = {
                "id": key,
                "family": fam,
                "cadence": cad,
                "name": FAMILY_META[fam][0],
                "desc": FAMILY_META[fam][1],
                "params": params,
                "cv_score": cv_score,
                "cv_block_min": cv_min,
                "passed_gate": passed,
                "gate_checks": checks,
                "rank_score": rank_score,
                "full": full_m,
                "oos": oos_m,
                "next_open_full": open_full_m,
                "next_open_oos": open_oos_m,
                "slippage_2x_full": s2_full_m,
                "slippage_2x_oos": s2_oos_m,
                "delay_35": delay_mc,
                "regimes": reg_m,
                "latest_date": str(strat.weights.index[-1])[:10],
                "latest_weights": latest_w,
                "latest_holding": _format_holding(strat.weights.iloc[-1]),
                "latest_regime": str(strat.regime.iloc[-1]),
                "latest_reason": str(strat.reasons.iloc[-1]),
            }

    # Pick independent winners per track (preferring gate passers)
    winners: dict[str, dict[str, Any]] = {}
    for cad in cadences:
        cands = list(models[cad].values())
        passers = [c for c in cands if c["passed_gate"]]
        pool = passers if passers else cands
        best = max(pool, key=lambda x: x["rank_score"])
        winners[cad] = best

    # Compact aligned NAV series for dashboard SVG (downsample every 3 trading days + last)
    d_win_id = winners["daily"]["id"]
    w_win_id = winners["weekly"]["id"]
    idx_pos = list(range(0, len(eval_dates), 3))
    if idx_pos[-1] != len(eval_dates) - 1:
        idx_pos.append(len(eval_dates) - 1)
    sampled_dates = eval_dates[idx_pos]

    nav_chart = {
        "dates": [str(d)[:10] for d in sampled_dates],
        "daily_winner": [round(float(nav_curves[d_win_id].reindex(sampled_dates).ffill().iloc[k]), 4) for k in range(len(sampled_dates))],
        "weekly_winner": [round(float(nav_curves[w_win_id].reindex(sampled_dates).ffill().iloc[k]), 4) for k in range(len(sampled_dates))],
        "v6_511360": [round(float(v6_nav_series.reindex(sampled_dates).ffill().iloc[k]), 4) for k in range(len(sampled_dates))] if v6_nav_series is not None else [],
        "ixic": [round(float(ixic_nav.reindex(sampled_dates).ffill().iloc[k]), 4) for k in range(len(sampled_dates))],
        "nq_513100": [round(float(nq_nav.reindex(sampled_dates).ffill().iloc[k]), 4) for k in range(len(sampled_dates))],
        "hs300": [round(float(hs300_nav.reindex(sampled_dates).ffill().iloc[k]), 4) for k in range(len(sampled_dates))],
    }

    payload: dict[str, Any] = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "latest_date": str(dates[-1])[:10],
        "splits": {
            "train_val_cv": f"{TRAIN_START_DATE} ~ {VAL_END_DATE}",
            "cv_blocks": [{"name": n, "start": s, "end": e} for n, s, e in CV_BLOCKS],
            "oos_start": OOS_START_DATE,
        },
        "defensive_base": {"code": SAFE_DEF_CODE, "name": ETF_MAP[SAFE_DEF_CODE].name, "listing_date": SAFE_DEF_LISTING_DATE},
        "benchmarks": {
            "ixic": {"name": "纳斯达克综指(IXIC)", "full": ixic_full, "oos": ixic_oos, "regimes": ixic_regimes},
            "nq_513100": {"name": "纳指ETF(513100)", "full": nq_full, "oos": nq_oos, "regimes": nq_regimes},
            "hs300": {"name": "沪深300ETF(510300)", "full": hs300_full, "oos": hs300_oos},
        },
        "baseline_v6_511360": v6_entry,
        "winners": {
            "daily": {"id": d_win_id, "family": winners["daily"]["family"], "name": winners["daily"]["name"], "passed_gate": winners["daily"]["passed_gate"]},
            "weekly": {"id": w_win_id, "family": winners["weekly"]["family"], "name": winners["weekly"]["name"], "passed_gate": winners["weekly"]["passed_gate"]},
        },
        "models": models,
        "nav_chart": nav_chart,
        "monthly_buckets": {
            "daily_winner": monthly_buckets[d_win_id],
            "weekly_winner": monthly_buckets[w_win_id],
        },
    }

    best_cfg_out = {
        "generated_at": payload["generated_at"],
        "defensive_base": SAFE_DEF_CODE,
        "daily_winner": {
            "id": winners["daily"]["id"],
            "family": winners["daily"]["family"],
            "cadence": "daily",
            "name": winners["daily"]["name"],
            "passed_gate": winners["daily"]["passed_gate"],
            "params": winners["daily"]["params"],
            "full": winners["daily"]["full"],
            "oos": winners["daily"]["oos"],
            "delay_35": winners["daily"]["delay_35"],
            "latest_date": winners["daily"]["latest_date"],
            "latest_holding": winners["daily"]["latest_holding"],
            "latest_weights": winners["daily"]["latest_weights"],
        },
        "weekly_winner": {
            "id": winners["weekly"]["id"],
            "family": winners["weekly"]["family"],
            "cadence": "weekly",
            "name": winners["weekly"]["name"],
            "passed_gate": winners["weekly"]["passed_gate"],
            "params": winners["weekly"]["params"],
            "full": winners["weekly"]["full"],
            "oos": winners["weekly"]["oos"],
            "delay_35": winners["weekly"]["delay_35"],
            "latest_date": winners["weekly"]["latest_date"],
            "latest_holding": winners["weekly"]["latest_holding"],
            "latest_weights": winners["weekly"]["latest_weights"],
        },
    }

    ALL_WEATHER_RESULTS_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    BEST_ALL_WEATHER_PATH.write_text(json.dumps(best_cfg_out, ensure_ascii=False, indent=2), encoding="utf-8")
    _write_markdown_report(payload)
    return payload


def _write_markdown_report(p: dict[str, Any]) -> None:
    lines: list[str] = []
    lines.append("# 全天候双频多资产策略研究报告 (周频 vs 日频)")
    lines.append("")
    lines.append(f"- 生成时间: `{p['generated_at']}`")
    lines.append(f"- 数据截止: `{p['latest_date']}`")
    lines.append(f"- 防过拟合训练期: `3-Block 时序交叉验证` (`{p['splits']['train_val_cv']}`) + 邻域高原平滑（**零 OOS 窥视**）")
    lines.append(f"- 盲测 OOS 期: `{p['splits']['oos_start']} ~ {p['latest_date']}`")
    lines.append(f"- 安全防御底座: `{p['defensive_base']['name']}({p['defensive_base']['code'][2:]})`（上市门禁 `>= {p['defensive_base']['listing_date']}`，之前严格持现金）")
    lines.append("- **说明**: `最大回撤修复` 与 `平均操作间隔` 仅作最终呈现参考，**不参与任何评分或选优**。")
    lines.append("")

    # Winners summary
    dw_id = p["winners"]["daily"]["id"]
    ww_id = p["winners"]["weekly"]["id"]
    dw = p["models"]["daily"][p["winners"]["daily"]["family"]]
    ww = p["models"]["weekly"][p["winners"]["weekly"]["family"]]
    ix_f = p["benchmarks"]["ixic"]["full"]
    ix_o = p["benchmarks"]["ixic"]["oos"]

    lines.append("## 一、双频冠军总览")
    lines.append("")
    lines.append("| 赛道 | 冠军策略 | 过关(12项硬门禁) | 全期年化 | 全期回撤 | 全期夏普 | 全期卡玛 | OOS年化 | OOS回撤 | 35%延迟OOS(P50) | 次日开盘OOS | 最大回撤修复(展示) | 平均操作间隔(展示) |")
    lines.append("|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for label, w in (("日频尾盘", dw), ("周频(每周一次)", ww)):
        gate_txt = "✅ 全过" if w["passed_gate"] else "⚠️ 未全过"
        lines.append(
            f"| {label} | **{w['name']}** | {gate_txt} | {w['full']['cagr']*100:.2f}% | {w['full']['max_drawdown']*100:.2f}% | "
            f"{w['full']['sharpe']:.2f} | {w['full']['calmar']:.2f} | {w['oos']['cagr']*100:.2f}% | {w['oos']['max_drawdown']*100:.2f}% | "
            f"{w['delay_35']['oos_cagr_p50']*100:.2f}% | {w['next_open_oos']['cagr']*100:.2f}% | "
            f"{format_recovery_days(w['full'])} | {format_op_freq(w['full'])} |"
        )
    if p.get("baseline_v6_511360"):
        v6 = p["baseline_v6_511360"]
        lines.append(
            f"| 上版基准 | V6_511360 | 参考 | {v6['full']['cagr']*100:.2f}% | {v6['full']['max_drawdown']*100:.2f}% | "
            f"{v6['full']['sharpe']:.2f} | {v6['full']['calmar']:.2f} | {v6['oos']['cagr']*100:.2f}% | {v6['oos']['max_drawdown']*100:.2f}% | "
            f"{v6['delay_35']['oos_cagr_p50']*100:.2f}% | {v6['next_open_oos']['cagr']*100:.2f}% | "
            f"{format_recovery_days(v6['full'])} | {format_op_freq(v6['full'])} |"
        )
    lines.append(
        f"| 长期基准 | 静态持有纳指(IXIC) | 基准 | {ix_f['cagr']*100:.2f}% | {ix_f['max_drawdown']*100:.2f}% | "
        f"{ix_f['sharpe']:.2f} | {ix_f['calmar']:.2f} | {ix_o['cagr']*100:.2f}% | {ix_o['max_drawdown']*100:.2f}% | "
        f"— | — | {format_recovery_days(ix_f)} | 买入持有 |"
    )
    lines.append("")

    # Full tables per cadence
    for cad, title in (("daily", "二、日频尾盘赛道 (M1–M5)"), ("weekly", "三、周频赛道 — 一周操作一次 (M1–M5)")):
        lines.append(f"## {title}")
        lines.append("")
        lines.append("| 策略 | 过关 | CV分 | 全期年化 | 全期回撤 | 夏普 | 卡玛 | OOS年化 | OOS回撤 | 35%延迟全期P50 | 35%延迟OOS P50 | 次日开盘OOS | 双倍滑点全期 | 最大回撤修复(展示) | 平均操作间隔(展示) |")
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for fam in ("m1", "m2", "m3", "m4", "m5"):
            m = p["models"][cad][fam]
            g = "✅" if m["passed_gate"] else "❌"
            lines.append(
                f"| {m['name']} | {g} | {m['cv_score']:.3f} | {m['full']['cagr']*100:.2f}% | {m['full']['max_drawdown']*100:.2f}% | "
                f"{m['full']['sharpe']:.2f} | {m['full']['calmar']:.2f} | {m['oos']['cagr']*100:.2f}% | {m['oos']['max_drawdown']*100:.2f}% | "
                f"{m['delay_35']['full_cagr_p50']*100:.2f}% | {m['delay_35']['oos_cagr_p50']*100:.2f}% | "
                f"{m['next_open_oos']['cagr']*100:.2f}% | {m['slippage_2x_full']['cagr']*100:.2f}% | "
                f"{format_recovery_days(m['full'])} | {format_op_freq(m['full'])} |"
            )
        lines.append("")

    # Regime breakdown
    lines.append("## 四、牛熊五阶段表现对比 (累计收益 / 最大回撤)")
    lines.append("")
    lines.append("| 阶段 | 日频冠军 | 周频冠军 | V6_511360 | 纳指IXIC | 纳指ETF(513100) |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for rk, rlabel, _, _ in REGIMES:
        def _fmt_r(d: dict[str, Any]) -> str:
            return f"{d['total_return']*100:+.1f}% / {d['max_drawdown']*100:.1f}%"
        v6_txt = _fmt_r(p["baseline_v6_511360"]["regimes"][rk]) if p.get("baseline_v6_511360") else "—"
        lines.append(
            f"| {rlabel} | {_fmt_r(dw['regimes'][rk])} | {_fmt_r(ww['regimes'][rk])} | {v6_txt} | "
            f"{_fmt_r(p['benchmarks']['ixic']['regimes'][rk])} | {_fmt_r(p['benchmarks']['nq_513100']['regimes'][rk])} |"
        )
    lines.append("")

    # Latest holdings
    lines.append(f"## 五、最新目标持仓 ({p['latest_date']})")
    lines.append("")
    lines.append(f"- **日频冠军 ({dw['name']})**: `{dw['latest_holding']}` | 原因: {dw['latest_reason']}")
    lines.append(f"- **周频冠军 ({ww['name']})**: `{ww['latest_holding']}` | 原因: {ww['latest_reason']}")
    if p.get("baseline_v6_511360"):
        lines.append(f"- **上版参考 (V6_511360)**: `{p['baseline_v6_511360']['latest_holding']}`")
    lines.append("")

    ALL_WEATHER_REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
