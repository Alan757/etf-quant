"""Multi-asset strategy arena: V1-V5 plus decoupled V6 (Slope*R^2+Bond) & V7 (RSRS-Conviction+Bond)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from etf_quant.config import (
    A_SHARE_OFFENSIVE_CODES,
    DEFENSIVE_BOND_CODE,
    ETF_MAP,
    NT_PROXY_CODES,
    OFFENSIVE_CODES,
    QDII_ABS_MAX_PREMIUM,
    QDII_CODES,
    QDII_PREM_PENALTY,
    QDII_REL_EXCESS_CAP,
    TRADABLE_CODES,
)
from etf_quant.indicators import (
    calc_efficiency_ratio,
    calc_market_breadth,
    calc_moving_average,
    calc_multi_horizon_momentum,
    calc_nt_indicators,
    calc_overheat_bias,
    calc_pv_confirm,
    calc_qdii_rel_premium,
    calc_realized_vol,
    calc_rsrs_right_skew,
    calc_simple_momentum,
    calc_slope_r2,
    calc_sortino_momentum,
    calc_weighted_momentum,
)


@dataclass
class StrategyResult:
    weights: pd.DataFrame     # columns = TRADABLE_CODES (offensive + defensive bond), rows = dates
    regime: pd.Series       # 'CASH', 'BOND', 'BASE', 'HEAVY'
    nt_support: pd.Series   # bool
    reasons: pd.Series      # diagnostic text per day


def _qdii_masks(
    pr_arr: np.ndarray,
    rel_pr_arr: np.ndarray,
    qdii_mask: np.ndarray,
    abs_max: float,
    rel_cap: float,
) -> tuple[np.ndarray, np.ndarray]:
    ok_entry = ~qdii_mask[None, :] | ((pr_arr <= abs_max) & (rel_pr_arr <= rel_cap))
    ok_keep = ~qdii_mask[None, :] | ((pr_arr <= abs_max + 0.03) & (rel_pr_arr <= rel_cap + 0.03))
    return ok_entry, ok_keep


def _run_v1_v2(
    panel: dict[str, pd.DataFrame],
    params: dict[str, Any],
    version: str,
) -> StrategyResult:
    close = panel["close"][OFFENSIVE_CODES]
    turnover = panel["turnover"][OFFENSIVE_CODES]
    premium = panel["premium"][OFFENSIVE_CODES]

    ma_w = int(params["ma_window"])
    mom_w = int(params["mom_window"])
    ma_df = calc_moving_average(close, ma_w)
    score_df = calc_weighted_momentum(close, mom_w)
    ret_mom_df = calc_simple_momentum(close, mom_w)
    daily_ret_df = close.pct_change().fillna(0.0)
    ret_5d_df = close.pct_change(5).fillna(0.0)
    high_40 = close.rolling(40, min_periods=20).max().shift(1)
    breakout_40 = close > high_40
    vol5 = turnover.rolling(5, min_periods=3).mean()
    vol20 = turnover.rolling(20, min_periods=10).mean()
    vol_ratio_5_20 = (vol5 / vol20.clip(lower=1.0)).fillna(1.0)
    a_breadth = calc_market_breadth(close, ma_df, A_SHARE_OFFENSIVE_CODES)
    rel_prem = calc_qdii_rel_premium(premium, window=60)

    nt_df = calc_nt_indicators(
        panel,
        nt_vol_mult=float(params.get("nt_vol_mult", 2.0)),
        nt_lookback=int(params.get("nt_lookback", 25)),
    )

    top_k = int(params["top_k"])
    base_pos = float(params["base_pos"])
    heavy_pos = float(params.get("heavy_pos", 0.95))
    breadth_th = float(params["breadth_th"])
    rank_buffer = int(params.get("rank_buffer", 1))
    exit_buffer = float(params.get("exit_buffer", 0.01))
    abs_max_prem = float(params.get("abs_max_prem", QDII_ABS_MAX_PREMIUM))
    rel_excess_cap = float(params.get("rel_excess_cap", QDII_REL_EXCESS_CAP))
    rebalance_tol = float(params.get("rebalance_tol", 0.08))
    fade_vol_th = float(params.get("fade_vol_th", 0.70))

    dates = close.index
    n_days = len(dates)
    weights_arr = np.zeros((n_days, len(TRADABLE_CODES)), dtype=np.float64)
    regimes: list[str] = ["CASH"] * n_days
    reasons: list[str] = [""] * n_days

    prev_holdings: list[str] = []
    prev_weights = np.zeros(len(TRADABLE_CODES), dtype=np.float64)
    code_to_idx = {c: idx for idx, c in enumerate(OFFENSIVE_CODES)}

    c_arr = close.to_numpy()
    ma_arr = ma_df.to_numpy()
    sc_arr = score_df.to_numpy()
    rm_arr = ret_mom_df.to_numpy()
    dr_arr = daily_ret_df.to_numpy()
    r5_arr = ret_5d_df.to_numpy()
    pr_arr = premium.to_numpy()
    rpr_arr = rel_prem.to_numpy()
    bo_arr = breakout_40.to_numpy()
    vr_arr = vol_ratio_5_20.to_numpy()
    br_arr = a_breadth.to_numpy()
    nt_supp_arr = nt_df["nt_support_active"].to_numpy()
    broad_vr_arr = nt_df["broad_vol_ratio_5_20"].to_numpy()

    qdii_mask = np.array([c in QDII_CODES for c in OFFENSIVE_CODES], dtype=bool)
    a_core_mask = np.array(
        [c in ("sh510300", "sh510500", "sh512100", "sz159915") for c in OFFENSIVE_CODES],
        dtype=bool,
    )
    qdii_ok_entry, qdii_ok_keep = _qdii_masks(pr_arr, rpr_arr, qdii_mask, abs_max_prem, rel_excess_cap)

    for i in range(n_days):
        if np.isnan(ma_arr[i]).any() or np.isnan(sc_arr[i]).any():
            reasons[i] = "指标预热中，空仓等待"
            continue

        elig = (c_arr[i] > ma_arr[i]) & (sc_arr[i] > 0.0) & (rm_arr[i] > 0.0) & (dr_arr[i] < 0.095) & qdii_ok_entry[i]
        keep_ok = (c_arr[i] > ma_arr[i] * (1.0 - exit_buffer)) & (sc_arr[i] > -0.05) & (dr_arr[i] > -0.095) & qdii_ok_keep[i]

        order = np.argsort(-np.where(np.isnan(sc_arr[i]), -1e9, sc_arr[i]))
        rank_of = np.empty(len(OFFENSIVE_CODES), dtype=int)
        rank_of[order] = np.arange(len(OFFENSIVE_CODES))
        elig_ranked = [OFFENSIVE_CODES[j] for j in order if elig[j]]

        selected: list[str] = []
        for h in prev_holdings:
            j = code_to_idx[h]
            if keep_ok[j] and rank_of[j] < (top_k + rank_buffer):
                selected.append(h)
        for c in elig_ranked:
            if len(selected) >= top_k:
                break
            if c not in selected:
                selected.append(c)

        if not selected:
            prev_holdings = []
            prev_weights = np.zeros(len(TRADABLE_CODES), dtype=np.float64)
            regimes[i] = "CASH"
            reasons[i] = "无标的满足趋势与动量条件，空仓防守"
            continue

        top_j = code_to_idx[selected[0]]
        breadth_i = float(br_arr[i])
        top_confirm = bool(bo_arr[i, top_j] or vr_arr[i, top_j] >= 1.15)
        v1_heavy = (breadth_i >= breadth_th) and top_confirm
        nt_active = bool(nt_supp_arr[i])
        broad_vr = float(broad_vr_arr[i])

        if version == "v1":
            is_heavy = v1_heavy
            note_tag = "V1广度+量能共振重仓" if is_heavy else "V1局部趋势试探"
        else:
            has_a_core_elig = bool((elig & a_core_mask).any())
            nt_boost = nt_active and has_a_core_elig and (breadth_i >= max(0.33, breadth_th - 0.17))
            inst_fade = (broad_vr < fade_vol_th) and (r5_arr[i, top_j] < 0.0)
            if (v1_heavy or nt_boost) and not inst_fade:
                is_heavy = True
                note_tag = "V2国家队托底共振提仓" if (nt_boost and not v1_heavy) else "V2主升共振重仓"
            else:
                is_heavy = False
                note_tag = "V2量能衰减降仓保护" if (inst_fade and v1_heavy) else "V2常规趋势试探"

        target_exposure = heavy_pos if is_heavy else base_pos
        regime_i = "HEAVY" if is_heavy else "BASE"

        raw_w = np.zeros(len(TRADABLE_CODES), dtype=np.float64)
        per_w = target_exposure / len(selected)
        for c in selected:
            raw_w[code_to_idx[c]] = per_w

        if set(selected) == set(prev_holdings) and np.sum(np.abs(raw_w - prev_weights)) < rebalance_tol:
            raw_w = prev_weights.copy()
            regime_i = regimes[i - 1] if i > 0 else regime_i

        weights_arr[i] = raw_w
        prev_holdings = selected
        prev_weights = raw_w
        regimes[i] = regime_i
        reasons[i] = f"{note_tag} | 持仓:{','.join(selected)} | 广度:{breadth_i:.0%}"

    return StrategyResult(
        weights=pd.DataFrame(weights_arr, index=dates, columns=TRADABLE_CODES),
        regime=pd.Series(regimes, index=dates, name="regime"),
        nt_support=nt_df["nt_support_active"],
        reasons=pd.Series(reasons, index=dates, name="reason"),
    )


def _run_v3_v5(
    panel: dict[str, pd.DataFrame],
    params: dict[str, Any],
    version: str,
) -> StrategyResult:
    """V3 (Multi-Factor Low-Turnover) and V5 (All-Factor Fusion + Defensive Bond Parking)."""
    close = panel["close"][OFFENSIVE_CODES]
    high = panel["high"][OFFENSIVE_CODES]
    low = panel["low"][OFFENSIVE_CODES]
    turnover = panel["turnover"][OFFENSIVE_CODES]
    premium = panel["premium"][OFFENSIVE_CODES]

    ma_w = int(params["ma_window"])
    ma_df = calc_moving_average(close, ma_w)
    multi_mom = calc_multi_horizon_momentum(close, 15, int(params.get("mom_window", 25)), 60)
    sortino_mom = calc_sortino_momentum(close, int(params.get("mom_window", 25)))
    er_df = calc_efficiency_ratio(close, 20)
    bias20 = calc_overheat_bias(close, 20)
    pv_df = calc_pv_confirm(close, turnover, 20)
    rel_prem = calc_qdii_rel_premium(premium, 60)
    rsrs_df = calc_rsrs_right_skew(high, low, reg_w=18, z_w=250)
    vol20 = calc_realized_vol(close, 20).fillna(0.20)
    daily_ret_df = close.pct_change().fillna(0.0)
    ret_5d_df = close.pct_change(5).fillna(0.0)
    ret_20d_df = calc_simple_momentum(close, 20)
    high_40 = close.rolling(40, min_periods=20).max().shift(1)
    breakout_40 = close > high_40
    a_breadth = calc_market_breadth(close, ma_df, A_SHARE_OFFENSIVE_CODES)

    # Broad A-share RSRS & NT indicators
    broad_rsrs = rsrs_df[[c for c in NT_PROXY_CODES if c in rsrs_df.columns]].mean(axis=1)
    nt_df = calc_nt_indicators(
        panel,
        nt_vol_mult=float(params.get("nt_vol_mult", 2.0)),
        nt_lookback=int(params.get("nt_lookback", 25)),
    )

    # Bond defensive trend filter (sh511220)
    bond_c = panel["close"][DEFENSIVE_BOND_CODE]
    bond_ma20 = bond_c.rolling(20, min_periods=10).mean()
    bond_ret20 = bond_c / bond_c.shift(20) - 1.0
    bond_healthy = ((bond_c > bond_ma20) & (bond_ret20 > -0.005)).fillna(False).to_numpy()

    bias_cap = float(params.get("bias_cap", 0.09))
    prem_penalty = float(params.get("prem_penalty", QDII_PREM_PENALTY))
    abs_max_prem = float(params.get("abs_max_prem", QDII_ABS_MAX_PREMIUM))
    rel_excess_cap = float(params.get("rel_excess_cap", QDII_REL_EXCESS_CAP))
    er_min = float(params.get("er_min", 0.20))
    top_k = int(params["top_k"])
    base_pos = float(params["base_pos"])
    heavy_pos = float(params.get("heavy_pos", 0.95))
    breadth_th = float(params["breadth_th"])
    exit_buffer = float(params.get("exit_buffer", 0.015))
    min_hold_days = int(params.get("min_hold_days", 5))
    switch_margin = float(params.get("switch_margin", 0.20))
    target_vol = float(params.get("target_vol", 0.16))
    rsrs_buy = float(params.get("rsrs_buy", -0.25))

    qdii_mask = np.array([c in QDII_CODES for c in OFFENSIVE_CODES], dtype=bool)
    a_core_mask = np.array(
        [c in ("sh510300", "sh510500", "sh512100", "sz159915") for c in OFFENSIVE_CODES],
        dtype=bool,
    )

    pr_arr = premium.to_numpy()
    rpr_arr = rel_prem.to_numpy()
    overheat_pen = np.maximum(0.0, bias20.to_numpy() - bias_cap) * 4.0
    qdii_prem_pen = np.where(qdii_mask[None, :], np.maximum(0.0, pr_arr) * prem_penalty, 0.0)

    comp_arr = (
        0.40 * multi_mom.to_numpy()
        + 0.30 * (sortino_mom.to_numpy() * 0.25)
        + 0.20 * ((er_df.to_numpy() - 0.30) * 1.5)
        + 0.10 * pv_df.to_numpy()
        - overheat_pen
        - qdii_prem_pen
    )

    c_arr = close.to_numpy()
    ma_arr = ma_df.to_numpy()
    er_arr = er_df.to_numpy()
    r20_arr = ret_20d_df.to_numpy()
    r5_arr = ret_5d_df.to_numpy()
    dr_arr = daily_ret_df.to_numpy()
    bo_arr = breakout_40.to_numpy()
    vol_arr = vol20.to_numpy()
    rsrs_arr = rsrs_df.to_numpy()
    br_arr = a_breadth.to_numpy()
    br_rsrs_arr = broad_rsrs.to_numpy()
    nt_supp_arr = nt_df["nt_support_active"].to_numpy()
    broad_vr_arr = nt_df["broad_vol_ratio_5_20"].to_numpy()

    qdii_ok_entry, qdii_ok_keep = _qdii_masks(pr_arr, rpr_arr, qdii_mask, abs_max_prem, rel_excess_cap)

    dates = close.index
    n_days = len(dates)
    weights_arr = np.zeros((n_days, len(TRADABLE_CODES)), dtype=np.float64)
    regimes: list[str] = ["CASH"] * n_days
    reasons: list[str] = [""] * n_days

    code_to_idx = {c: idx for idx, c in enumerate(OFFENSIVE_CODES)}
    bond_idx = TRADABLE_CODES.index(DEFENSIVE_BOND_CODE)

    prev_holdings: list[str] = []
    hold_days: dict[str, int] = {}
    prev_weights = np.zeros(len(TRADABLE_CODES), dtype=np.float64)

    for i in range(n_days):
        if np.isnan(ma_arr[i]).any() or np.isnan(comp_arr[i]).any() or np.isnan(er_arr[i]).any():
            reasons[i] = "多因子预热中，空仓等待"
            continue

        for h in list(hold_days.keys()):
            if h in prev_holdings:
                hold_days[h] += 1
            else:
                hold_days.pop(h, None)

        rsrs_ok = True if version == "v3" else (rsrs_arr[i] > rsrs_buy)
        elig = (
            (c_arr[i] > ma_arr[i])
            & (comp_arr[i] > 0.0)
            & (r20_arr[i] > 0.0)
            & (er_arr[i] >= er_min)
            & (dr_arr[i] < 0.095)
            & qdii_ok_entry[i]
            & rsrs_ok
        )
        keep_ok = (
            (c_arr[i] > ma_arr[i] * (1.0 - exit_buffer))
            & (comp_arr[i] > -0.05)
            & (dr_arr[i] > -0.095)
            & qdii_ok_keep[i]
        )

        order = np.argsort(-np.where(np.isnan(comp_arr[i]), -1e9, comp_arr[i]))
        elig_ranked = [OFFENSIVE_CODES[j] for j in order if elig[j]]

        selected: list[str] = []
        # Step 1: Retain existing holdings if healthy AND (still in cooldown OR challenger doesn't clear switch_margin)
        best_new_score = float(comp_arr[i, code_to_idx[elig_ranked[0]]]) if elig_ranked else -1e9
        for h in prev_holdings:
            j = code_to_idx[h]
            if not keep_ok[j]:
                continue
            age = hold_days.get(h, 0)
            h_score = float(comp_arr[i, j])
            if age < min_hold_days:
                selected.append(h)
            elif best_new_score <= h_score * (1.0 + switch_margin) or h in elig_ranked[:top_k]:
                selected.append(h)

        # Step 2: Fill remaining slots from top eligible candidates
        for c in elig_ranked:
            if len(selected) >= top_k:
                break
            if c not in selected:
                selected.append(c)

        # Truncate if somehow > top_k
        selected = selected[:top_k]
        for s in selected:
            hold_days.setdefault(s, 0)

        breadth_i = float(br_arr[i])
        nt_active = bool(nt_supp_arr[i])
        broad_vr = float(broad_vr_arr[i])
        b_rsrs = float(br_rsrs_arr[i])

        if not selected:
            raw_w = np.zeros(len(TRADABLE_CODES), dtype=np.float64)
            if version == "v5" and bond_healthy[i]:
                raw_w[bond_idx] = 0.95
                regime_i = "BOND"
                note = "V5进攻空仓 -> 95%停泊城投债ETF(511220)"
            else:
                regime_i = "CASH"
                note = f"{version.upper()}多因子无合格标的，现金空仓防守"
            # Avoid churning bond if previous was also bond
            if np.sum(np.abs(raw_w - prev_weights)) < 0.15 and regimes[i - 1] == regime_i:
                raw_w = prev_weights.copy()
            weights_arr[i] = raw_w
            prev_holdings = []
            prev_weights = raw_w
            regimes[i] = regime_i
            reasons[i] = note
            continue

        top_j = code_to_idx[selected[0]]
        top_confirm = bool(bo_arr[i, top_j] or pv_df.iloc[i, top_j] > 0.08)
        v3_heavy = (breadth_i >= breadth_th) and top_confirm

        if version == "v3":
            off_exp = heavy_pos if v3_heavy else base_pos
            regime_i = "HEAVY" if v3_heavy else "BASE"
            tag = "V3多因子共振重仓" if v3_heavy else "V3多因子常规试探"
        else:
            # V5: Combine breadth + RSRS + V2 NT boost + realized-vol cap + defensive bond parking
            has_a_core = bool((elig & a_core_mask).any())
            nt_boost = nt_active and has_a_core and (breadth_i >= max(0.33, breadth_th - 0.17))
            rsrs_boost = (b_rsrs > 0.35) and (breadth_i >= max(0.40, breadth_th - 0.15))
            inst_fade = (broad_vr < 0.70) and (r5_arr[i, top_j] < 0.0)

            is_heavy = (v3_heavy or nt_boost or rsrs_boost) and not inst_fade
            avg_asset_vol = float(np.mean([vol_arr[i, code_to_idx[s]] for s in selected]))
            vol_cap = float(np.clip(target_vol / max(avg_asset_vol, 0.08), base_pos, heavy_pos))

            if is_heavy:
                off_exp = min(heavy_pos, max(base_pos + 0.15, vol_cap))
                regime_i = "HEAVY"
                tag = "V5全因子+大资金共振重仓"
            else:
                off_exp = min(base_pos, vol_cap)
                regime_i = "BASE"
                tag = "V5多因子波动控仓试探"

        raw_w = np.zeros(len(TRADABLE_CODES), dtype=np.float64)
        per_w = off_exp / len(selected)
        for c in selected:
            raw_w[code_to_idx[c]] = per_w

        # V5 parks remaining idle capital in healthy城投债ETF (511220)
        if version == "v5":
            idle_w = max(0.0, 0.95 - off_exp)
            if idle_w >= 0.25 and bond_healthy[i]:
                raw_w[bond_idx] = idle_w

        if set(selected) == set(prev_holdings) and np.sum(np.abs(raw_w - prev_weights)) < 0.12:
            raw_w = prev_weights.copy()
            regime_i = regimes[i - 1] if i > 0 else regime_i

        weights_arr[i] = raw_w
        prev_holdings = selected
        prev_weights = raw_w
        regimes[i] = regime_i
        bond_txt = f" + 城投债{raw_w[bond_idx]:.0%}" if raw_w[bond_idx] > 0.05 else ""
        reasons[i] = f"{tag} | 持仓:{','.join(selected)}({off_exp:.0%}){bond_txt} | 广度:{breadth_i:.0%}"

    return StrategyResult(
        weights=pd.DataFrame(weights_arr, index=dates, columns=TRADABLE_CODES),
        regime=pd.Series(regimes, index=dates, name="regime"),
        nt_support=nt_df["nt_support_active"],
        reasons=pd.Series(reasons, index=dates, name="reason"),
    )


def _run_v4_rsrs(panel: dict[str, pd.DataFrame], params: dict[str, Any]) -> StrategyResult:
    """V4: Everbright RSRS right-skewed timing + CTA realized-volatility target sizing."""
    close = panel["close"][OFFENSIVE_CODES]
    high = panel["high"][OFFENSIVE_CODES]
    low = panel["low"][OFFENSIVE_CODES]
    premium = panel["premium"][OFFENSIVE_CODES]

    ma_w = int(params.get("ma_window", 40))
    ma_df = calc_moving_average(close, ma_w)
    score_df = calc_weighted_momentum(close, int(params.get("mom_window", 20)))
    rsrs_df = calc_rsrs_right_skew(high, low, reg_w=18, z_w=250)
    vol20 = calc_realized_vol(close, 20).fillna(0.20)
    rel_prem = calc_qdii_rel_premium(premium, 60)
    daily_ret_df = close.pct_change().fillna(0.0)
    a_breadth = calc_market_breadth(close, ma_df, A_SHARE_OFFENSIVE_CODES)
    broad_rsrs = rsrs_df[[c for c in NT_PROXY_CODES if c in rsrs_df.columns]].mean(axis=1)
    nt_df = calc_nt_indicators(panel)

    top_k = int(params.get("top_k", 2))
    rsrs_buy = float(params.get("rsrs_buy", -0.15))
    rsrs_sell = float(params.get("rsrs_sell", -0.75))
    target_vol = float(params.get("target_vol", 0.15))
    heavy_pos = float(params.get("heavy_pos", 0.95))
    min_exp = float(params.get("min_exp", 0.35))
    min_hold_days = int(params.get("min_hold_days", 5))
    abs_max_prem = float(params.get("abs_max_prem", QDII_ABS_MAX_PREMIUM))
    rel_excess_cap = float(params.get("rel_excess_cap", QDII_REL_EXCESS_CAP))

    qdii_mask = np.array([c in QDII_CODES for c in OFFENSIVE_CODES], dtype=bool)
    pr_arr = premium.to_numpy()
    rpr_arr = rel_prem.to_numpy()
    qdii_ok_entry, qdii_ok_keep = _qdii_masks(pr_arr, rpr_arr, qdii_mask, abs_max_prem, rel_excess_cap)

    c_arr = close.to_numpy()
    ma_arr = ma_df.to_numpy()
    sc_arr = score_df.to_numpy()
    rs_arr = rsrs_df.to_numpy()
    vol_arr = vol20.to_numpy()
    dr_arr = daily_ret_df.to_numpy()
    br_arr = a_breadth.to_numpy()
    br_rs_arr = broad_rsrs.to_numpy()

    dates = close.index
    n_days = len(dates)
    weights_arr = np.zeros((n_days, len(TRADABLE_CODES)), dtype=np.float64)
    regimes: list[str] = ["CASH"] * n_days
    reasons: list[str] = [""] * n_days
    code_to_idx = {c: idx for idx, c in enumerate(OFFENSIVE_CODES)}

    prev_holdings: list[str] = []
    hold_days: dict[str, int] = {}
    prev_weights = np.zeros(len(TRADABLE_CODES), dtype=np.float64)

    for i in range(n_days):
        if np.isnan(ma_arr[i]).any() or np.isnan(sc_arr[i]).any():
            reasons[i] = "RSRS预热中，空仓等待"
            continue

        for h in list(hold_days.keys()):
            if h in prev_holdings:
                hold_days[h] += 1
            else:
                hold_days.pop(h, None)

        elig = (
            (c_arr[i] > ma_arr[i])
            & (sc_arr[i] > 0.0)
            & (rs_arr[i] > rsrs_buy)
            & (dr_arr[i] < 0.095)
            & qdii_ok_entry[i]
        )
        keep_ok = (
            (c_arr[i] > ma_arr[i] * 0.985)
            & (rs_arr[i] > rsrs_sell)
            & (dr_arr[i] > -0.095)
            & qdii_ok_keep[i]
        )

        # Rank by RSRS-enhanced momentum
        combo = np.where(np.isnan(sc_arr[i]), -1e9, sc_arr[i] + 0.25 * rs_arr[i])
        order = np.argsort(-combo)
        elig_ranked = [OFFENSIVE_CODES[j] for j in order if elig[j]]

        selected: list[str] = []
        for h in prev_holdings:
            j = code_to_idx[h]
            if not keep_ok[j]:
                continue
            if hold_days.get(h, 0) < min_hold_days or h in elig_ranked[: top_k + 1]:
                selected.append(h)
        for c in elig_ranked:
            if len(selected) >= top_k:
                break
            if c not in selected:
                selected.append(c)
        selected = selected[:top_k]
        for s in selected:
            hold_days.setdefault(s, 0)

        if not selected:
            prev_holdings = []
            prev_weights = np.zeros(len(TRADABLE_CODES), dtype=np.float64)
            regimes[i] = "CASH"
            reasons[i] = f"V4 RSRS择时偏弱(宽基RSRS={br_rs_arr[i]:.2f})，空仓防守"
            continue

        avg_vol = float(np.mean([vol_arr[i, code_to_idx[s]] for s in selected]))
        base_exp = float(np.clip(target_vol / max(avg_vol, 0.08), min_exp, heavy_pos))
        is_heavy = (br_rs_arr[i] > 0.30) and (br_arr[i] >= 0.50)
        off_exp = min(heavy_pos, max(base_exp, 0.75)) if is_heavy else min(base_exp, 0.65)
        regime_i = "HEAVY" if off_exp >= 0.70 else "BASE"

        raw_w = np.zeros(len(TRADABLE_CODES), dtype=np.float64)
        for c in selected:
            raw_w[code_to_idx[c]] = off_exp / len(selected)

        if set(selected) == set(prev_holdings) and np.sum(np.abs(raw_w - prev_weights)) < 0.12:
            raw_w = prev_weights.copy()
            regime_i = regimes[i - 1] if i > 0 else regime_i

        weights_arr[i] = raw_w
        prev_holdings = selected
        prev_weights = raw_w
        regimes[i] = regime_i
        reasons[i] = f"V4 RSRS+波动目标({off_exp:.0%}) | 持仓:{','.join(selected)} | 宽基RSRS:{br_rs_arr[i]:.2f}"

    return StrategyResult(
        weights=pd.DataFrame(weights_arr, index=dates, columns=TRADABLE_CODES),
        regime=pd.Series(regimes, index=dates, name="regime"),
        nt_support=nt_df["nt_support_active"],
        reasons=pd.Series(reasons, index=dates, name="reason"),
    )


def _run_decoupled_conviction(
    panel: dict[str, pd.DataFrame],
    params: dict[str, Any],
    version: str,
) -> StrategyResult:
    """V6 (Slope*R^2 + Safe Base) & V7 (Decoupled RSRS-Momentum + Safe Base)."""
    close = panel["close"][OFFENSIVE_CODES]
    high = panel["high"][OFFENSIVE_CODES]
    low = panel["low"][OFFENSIVE_CODES]
    premium = panel["premium"][OFFENSIVE_CODES]

    ma_w = int(params.get("ma_window", 40))
    ma_df = calc_moving_average(close, ma_w)
    rsrs_df = calc_rsrs_right_skew(high, low, reg_w=18, z_w=250)
    vol20 = calc_realized_vol(close, 20).fillna(0.20)
    rel_prem = calc_qdii_rel_premium(premium, 60)
    daily_ret_df = close.pct_change().fillna(0.0)
    nt_df = calc_nt_indicators(panel)

    ver_low = version.lower()
    core = "v6" if ver_low.startswith("v6") else ("v7" if ver_low.startswith("v7") else "")
    if core == "v6":
        slope_w = int(params.get("slope_w", 20))
        sc_df = calc_slope_r2(close, slope_w)
        if params.get("dual_window", False):
            sc_df = 0.5 * (sc_df + calc_slope_r2(close, slope_w + 5))
    elif core == "v7":
        mom_w = int(params.get("mom_window", 25))
        sc_df = calc_weighted_momentum(close, mom_w) + 0.20 * rsrs_df
    else:
        raise ValueError(f"Unsupported decoupled strategy: {version}")

    def_code = str(params.get("defensive_code", "sh511880"))
    def_name = ETF_MAP[def_code].name if def_code in ETF_MAP else def_code
    bond_c = panel["close"][def_code]
    bond_ma20 = bond_c.rolling(20, min_periods=10).mean()
    dates = close.index
    # Strict causal listing gate: 511360 listed on 2020-09-25 -> strictly 0% CASH prior to listing
    listed = (dates >= "2020-09-25") if def_code == "sh511360" else np.ones(len(dates), dtype=bool)
    bond_ok = listed & (bond_c > bond_ma20 * 0.995).fillna(False).to_numpy()

    top_k = int(params.get("top_k", 1))
    min_hold = int(params.get("min_hold_days", 12))
    switch_margin = float(params.get("switch_margin", 0.25))
    rsrs_buy = float(params.get("rsrs_buy", -0.35))
    rsrs_sell = float(params.get("rsrs_sell", -0.80))
    target_vol = float(params.get("target_vol", 0.35))
    conc_top1 = bool(params.get("conc_top1", False))
    abs_max_prem = float(params.get("abs_max_prem", QDII_ABS_MAX_PREMIUM))
    rel_excess_cap = float(params.get("rel_excess_cap", QDII_REL_EXCESS_CAP))

    qdii_mask = np.array([c in QDII_CODES for c in OFFENSIVE_CODES], dtype=bool)
    qdii_ok_entry, qdii_ok_keep = _qdii_masks(
        premium.to_numpy(), rel_prem.to_numpy(), qdii_mask, abs_max_prem, rel_excess_cap
    )

    c_arr = close.to_numpy()
    ma_arr = ma_df.to_numpy()
    sc_arr = sc_df.to_numpy()
    rs_arr = rsrs_df.to_numpy()
    vol_arr = vol20.to_numpy()
    dr_arr = daily_ret_df.to_numpy()

    dates = close.index
    n_days = len(dates)
    weights_arr = np.zeros((n_days, len(TRADABLE_CODES)), dtype=np.float64)
    regimes: list[str] = ["CASH"] * n_days
    reasons: list[str] = [""] * n_days
    c2i = {c: idx for idx, c in enumerate(OFFENSIVE_CODES)}
    b_idx = TRADABLE_CODES.index(def_code)

    prev_holdings: list[str] = []
    hold_days: dict[str, int] = {}
    prev_weights = np.zeros(len(TRADABLE_CODES), dtype=np.float64)

    for i in range(n_days):
        if np.isnan(ma_arr[i]).any() or np.isnan(sc_arr[i]).any():
            reasons[i] = f"{version.upper()}指标预热中，空仓等待"
            continue

        for h in list(hold_days):
            if h in prev_holdings:
                hold_days[h] += 1
            else:
                hold_days.pop(h, None)

        cap_mask = (sc_arr[i] < 6.0) if core == "v6" else np.ones(len(OFFENSIVE_CODES), dtype=bool)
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

        order = np.argsort(-np.where(np.isnan(sc_arr[i]), -1e9, sc_arr[i]))
        ranked = [OFFENSIVE_CODES[j] for j in order if elig[j]]

        selected: list[str] = []
        top_cand = ranked[0] if ranked else None
        for h in prev_holdings:
            j = c2i[h]
            if not keep_ok[j]:
                continue
            if hold_days.get(h, 0) < min_hold:
                selected.append(h)
            elif h in ranked[:top_k]:
                selected.append(h)
            elif top_cand and sc_arr[i, c2i[top_cand]] <= sc_arr[i, j] * (1.0 + switch_margin) + 0.05:
                selected.append(h)
        for c in ranked:
            if len(selected) >= top_k:
                break
            if c not in selected:
                selected.append(c)
        selected = selected[:top_k]
        for s in selected:
            hold_days.setdefault(s, 0)

        rw = np.zeros(len(TRADABLE_CODES), dtype=np.float64)
        if selected:
            avg_v = float(np.mean([vol_arr[i, c2i[s]] for s in selected]))
            off_exp = float(np.clip(target_vol / max(avg_v, 0.08), 0.55, 1.0))
            if conc_top1 and len(selected) == 2:
                for s, wt in zip(selected, (0.60 * off_exp, 0.40 * off_exp)):
                    rw[c2i[s]] = wt
            else:
                for s in selected:
                    rw[c2i[s]] = off_exp / len(selected)
            rem = max(0.0, 1.0 - off_exp)
            if bond_ok[i] and rem > 0.05:
                rw[b_idx] = rem
            reg_i = "HEAVY" if off_exp >= 0.80 else "BASE"
            note = f"{version.upper()}高置信动量({off_exp:.0%}) | 持仓:{','.join(selected)}"
        else:
            if bond_ok[i]:
                rw[b_idx] = 0.95
                reg_i = "BOND"
                note = f"{version.upper()}进攻转弱，停泊安全底座{def_name}({def_code[2:]} 95%)"
            else:
                reg_i = "CASH"
                note = f"{version.upper()}股债双弱，空仓现金"

        if set(selected) == set(prev_holdings) and np.sum(np.abs(rw - prev_weights)) < 0.12:
            rw = prev_weights.copy()
            reg_i = regimes[i - 1] if i > 0 else reg_i

        weights_arr[i] = rw
        prev_holdings = selected
        prev_weights = rw
        regimes[i] = reg_i
        reasons[i] = note

    return StrategyResult(
        weights=pd.DataFrame(weights_arr, index=dates, columns=TRADABLE_CODES),
        regime=pd.Series(regimes, index=dates, name="regime"),
        nt_support=nt_df["nt_support_active"],
        reasons=pd.Series(reasons, index=dates, name="reason"),
    )


def generate_target_weights_v1(panel: dict[str, pd.DataFrame], params: dict[str, Any]) -> StrategyResult:
    return _run_v1_v2(panel, params, version="v1")


def generate_target_weights_v2(panel: dict[str, pd.DataFrame], params: dict[str, Any]) -> StrategyResult:
    return _run_v1_v2(panel, params, version="v2")


def generate_target_weights_v3(panel: dict[str, pd.DataFrame], params: dict[str, Any]) -> StrategyResult:
    return _run_v3_v5(panel, params, version="v3")


def generate_target_weights_v4(panel: dict[str, pd.DataFrame], params: dict[str, Any]) -> StrategyResult:
    return _run_v4_rsrs(panel, params)


def generate_target_weights_v5(panel: dict[str, pd.DataFrame], params: dict[str, Any]) -> StrategyResult:
    return _run_v3_v5(panel, params, version="v5")


def generate_target_weights_v6(panel: dict[str, pd.DataFrame], params: dict[str, Any]) -> StrategyResult:
    return _run_decoupled_conviction(panel, params, version="v6")


def generate_target_weights_v7(panel: dict[str, pd.DataFrame], params: dict[str, Any]) -> StrategyResult:
    return _run_decoupled_conviction(panel, params, version="v7")


def run_strategy(version: str, panel: dict[str, pd.DataFrame], params: dict[str, Any]) -> StrategyResult:
    """Dispatch strategy generation for v1..v7 and safe-base variants."""
    ver_l = version.lower()
    dispatch = {
        "v1": generate_target_weights_v1,
        "v2": generate_target_weights_v2,
        "v3": generate_target_weights_v3,
        "v4": generate_target_weights_v4,
        "v5": generate_target_weights_v5,
        "v6": generate_target_weights_v6,
        "v7": generate_target_weights_v7,
    }
    fn = dispatch.get(ver_l)
    if fn is not None:
        return fn(panel, params)
    if ver_l.startswith("v6_") or ver_l.startswith("v7_"):
        return _run_decoupled_conviction(panel, params, version=ver_l)
    raise ValueError(f"Unsupported strategy version: {version}")
