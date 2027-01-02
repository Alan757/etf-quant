"""Production Strategy 8 Engine: 💎 双核 Ultra 中频错峰 50/50 (核周五+卫三五 · 6%防碎单 · 无长债).

Ablation- & anti-overfit-verified flagship composite pairing clean structural upgrades (zero 511010 long-bond leg),
Pareto-dominating Strategy 7 across 8y, 12.5y, 19y, OOS, 25-path anti-luck,
10% same-stock damper, and 2x friction + T+1:
  1. ETF Leg (`m4_ultra_wf`, 50%):
       - Core/Satellite cadence decoupling: 35% US+Gold dual core updates strictly on Friday;
         65% Momentum/RSRS satellite merges 50% Wednesday + 50% Friday staggered cadence
       - Live 6.0% / 2000 RMB micro-rebalance damper (cuts 29.2 orders/yr vs 2x5d d=5%, WRC ΔCalmar p=0.078)
       - Full-budget 35% inverse-downside-vol US + Gold dual core (fixes legacy 25% dead-cash cap)
       - Defensive parking uses `sh511360` (short-term bond ETF) / pure cash (zero 511010 duration risk)
  2. Stock Leg (`hs300_ultra`, 50%):
       - Reuses HS300-Pro (`hs300_div20`) Top 4 selections, Buf12, Cap2, G4, trap exits, P1 & F2 shields
       - Re-weights Top 4 by `max(pool_score, 0.10) / max(vol60, 0.10)` (cap 35% + Gator #2 halving)
       - Pure cash defense identical to Strategy 6 (zero mixed-ETF lot barrier)
  3. Composite (`combo_ultra`):
       - 50/50 virtual-leg tracking with ±5% soft hint (55/45) and ±10% hard rebalance (60/40)
"""

from __future__ import annotations

import json
import os
import threading
from typing import Any

import numpy as np
import pandas as pd

from etf_quant.all_weather import (
    GOLD_CODE,
    NQ_CODE,
    SAFE_DEF_CODE,
    SAFE_DEF_LISTING_DATE,
    SP_CODE,
    _get_prem_masks,
    _smart_nq_substitute,
)
from etf_quant.config import (
    OFFENSIVE_CODES,
    PAPER_DIR,
    QDII_CODES,
    REPORTS_DIR,
    ensure_dirs,
)
from etf_quant.io_utils import atomic_write_json
from etf_quant.indicators import (
    calc_downside_vol,
    calc_moving_average,
    calc_qdii_prem_zscore,
    calc_qdii_rel_premium,
    calc_rsrs_right_skew,
    calc_slope_r2,
)

M4_ULTRA_SID = "m4_ultra_wf"
HS300_ULTRA_SID = "hs300_ultra"
COMBO_ULTRA_SID = "combo_ultra"

STRATEGY8_STATE_PATH = PAPER_DIR / "strategy8_ultra_state.json"
STRATEGY8_REPORT_PATH = REPORTS_DIR / "strategy8_ultra_19y.json"


def _build_weekday_mask(dates: pd.Index, weekday_target: int, step_days: int = 5) -> np.ndarray:
    """Strictly causal decision mask: target weekday OR >= step_days since last decision."""
    n = len(dates)
    mask = np.zeros(n, dtype=bool)
    if n == 0:
        return mask
    weekdays = pd.to_datetime(dates).weekday
    last_idx = -step_days - 5
    for i in range(n):
        if weekdays[i] == weekday_target or (i - last_idx) >= step_days:
            mask[i] = True
            last_idx = i
    return mask


def _prepare_ultra_factors(panel: dict[str, pd.DataFrame], base_params: dict[str, Any]) -> dict[str, Any]:
    close = panel["close"][OFFENSIVE_CODES]
    high = panel["high"][OFFENSIVE_CODES]
    low = panel["low"][OFFENSIVE_CODES]
    premium = panel["premium"][OFFENSIVE_CODES]
    dates = close.index

    def_close = panel["close"][SAFE_DEF_CODE].reindex(dates).ffill()
    def_ma20 = def_close.rolling(20, min_periods=10).mean()
    listed_mask = np.asarray(pd.Index([str(x)[:10] for x in dates]) >= SAFE_DEF_LISTING_DATE, dtype=bool)
    bond_ok = listed_mask & (def_close >= def_ma20 * 0.998).fillna(False).to_numpy(dtype=bool)

    ma_w = int(base_params.get("ma_window", 30))
    mom_w = int(base_params.get("mom_window", 20))
    ma_arr = calc_moving_average(close, ma_w).to_numpy(dtype=np.float64)
    sc_arr = calc_slope_r2(close, mom_w).to_numpy(dtype=np.float64)
    rs_arr = calc_rsrs_right_skew(high, low, reg_w=18, z_w=250).to_numpy(dtype=np.float64)
    dvol_arr = calc_downside_vol(close, window=20).fillna(0.18).to_numpy(dtype=np.float64)
    rel_prem = calc_qdii_rel_premium(premium, window=60).to_numpy(dtype=np.float64)
    prem_z120 = calc_qdii_prem_zscore(premium, window=120).to_numpy(dtype=np.float64)

    return {
        "dates": dates,
        "c_arr": close.to_numpy(dtype=np.float64),
        "dr_arr": close.pct_change(fill_method=None).fillna(0.0).to_numpy(dtype=np.float64),
        "ma_arr": ma_arr,
        "sc_arr": sc_arr,
        "rs_arr": rs_arr,
        "dvol_arr": dvol_arr,
        "pr_arr": premium.to_numpy(dtype=np.float64),
        "rpr_arr": rel_prem,
        "pz_arr": prem_z120,
        "bond_ok": bond_ok,
        "qdii_mask": np.array([c in QDII_CODES for c in OFFENSIVE_CODES], dtype=bool),
        "c2i": {c: idx for idx, c in enumerate(OFFENSIVE_CODES)},
    }


def _run_m4_ultra_weekday(
    f: dict[str, Any],
    base_params: dict[str, Any],
    weekday_target: int,
    *,
    return_components: bool = False,
) -> tuple[dict[str, float], bool, str, dict[str, Any]]:
    """Run pure M4-Ultra signal (full-budget 35% US+Gold inv-dvol core + sh511360/cash defense) on one weekday."""
    dates = f["dates"]
    n_days = len(dates)
    if n_days == 0:
        return {}, False, "CASH", {"core_codes": [], "sat_codes": []}

    c_arr = f["c_arr"]
    dr_arr = f["dr_arr"]
    ma_arr = f["ma_arr"]
    sc_arr = f["sc_arr"]
    rs_arr = f["rs_arr"]
    dvol_arr = f["dvol_arr"]
    pr_arr = f["pr_arr"]
    bond_ok = f["bond_ok"]
    c2i = f["c2i"]

    abs_max_prem = float(base_params.get("abs_max_prem", 0.14))
    rel_excess_cap = float(base_params.get("rel_excess_cap", 0.05))
    spread_cap = float(base_params.get("spread_cap", 0.03))
    rsrs_buy = float(base_params.get("rsrs_buy", -0.35))
    rsrs_sell = float(base_params.get("rsrs_sell", -0.80))
    core_w = float(base_params.get("core_w", 0.35))
    target_vol = float(base_params.get("target_vol", 0.18))
    min_hold = int(base_params.get("min_hold", 1))
    switch_margin = float(base_params.get("switch_margin", 0.15))

    wk_mask = _build_weekday_mask(dates, weekday_target=weekday_target, step_days=5)
    qdii_ok_entry, qdii_ok_keep = _get_prem_masks(f, abs_max_prem, rel_excess_cap, allow_nq_sub=True)

    j_nq, j_sp, j_gd = c2i[NQ_CODE], c2i[SP_CODE], c2i[GOLD_CODE]
    core_check_idxs = [j_nq, j_sp, j_gd]

    prev_holdings: list[str] = []
    hold_days: dict[str, int] = {}
    cur_w: dict[str, float] = {}
    cur_core_w: dict[str, float] = {}
    cur_sat_w: dict[str, float] = {}
    last_core: list[str] = []
    last_sat: list[str] = []
    last_dec_idx = -1

    def _park_def(rw: dict[str, float], i: int, amt: float) -> None:
        if amt > 1e-6 and bool(bond_ok[i]):
            rw[SAFE_DEF_CODE] = rw.get(SAFE_DEF_CODE, 0.0) + amt

    for i in range(n_days):
        if any(not np.isfinite(ma_arr[i, j]) or not np.isfinite(sc_arr[i, j]) for j in core_check_idxs):
            continue
        if wk_mask[i]:
            for h in list(hold_days):
                if h in prev_holdings:
                    hold_days[h] += 1
                else:
                    hold_days.pop(h, None)

        if wk_mask[i] or i == 0:
            last_dec_idx = i
            core_rw: dict[str, float] = {}
            sat_rw: dict[str, float] = {}
            sat_budget = 1.0 - core_w
            pr_nq, pr_sp = float(pr_arr[i, j_nq]), float(pr_arr[i, j_sp])
            nq_up = (
                np.isfinite(ma_arr[i, j_nq])
                and (c_arr[i, j_nq] > ma_arr[i, j_nq] * 0.985)
                and (sc_arr[i, j_nq] > -0.05)
                and (pr_nq - pr_sp < spread_cap)
                and (pr_nq <= abs_max_prem)
            )
            sp_up = (
                np.isfinite(ma_arr[i, j_sp])
                and (c_arr[i, j_sp] > ma_arr[i, j_sp] * 0.985)
                and (sc_arr[i, j_sp] > -0.05)
                and (pr_sp <= abs_max_prem + 0.02)
            )
            gd_up = (
                np.isfinite(ma_arr[i, j_gd])
                and (c_arr[i, j_gd] > ma_arr[i, j_gd] * 0.985)
                and (sc_arr[i, j_gd] > 0.0)
            )

            # Full-budget 35% inverse-downside-vol US + Gold dual core (zero dead cash!)
            us_best = NQ_CODE if nq_up else (SP_CODE if sp_up else None)
            cands = []
            if us_best is not None:
                cands.append(us_best)
            if gd_up:
                cands.append(GOLD_CODE)
            if len(cands) == 1:
                core_rw[cands[0]] = core_rw.get(cands[0], 0.0) + core_w
            elif len(cands) == 2:
                inv0 = 1.0 / max(float(dvol_arr[i, c2i[cands[0]]]), 0.06)
                inv1 = 1.0 / max(float(dvol_arr[i, c2i[cands[1]]]), 0.06)
                w0 = core_w * inv0 / (inv0 + inv1)
                core_rw[cands[0]] = core_rw.get(cands[0], 0.0) + w0
                core_rw[cands[1]] = core_rw.get(cands[1], 0.0) + (core_w - w0)
            last_core = list(cands)

            # Satellite Top 2 selection (exact M4 parity)
            score_row = sc_arr[i]
            finite_ok = (
                np.isfinite(c_arr[i])
                & np.isfinite(ma_arr[i])
                & np.isfinite(score_row)
                & np.isfinite(rs_arr[i])
            )
            elig = (
                finite_ok
                & (c_arr[i] > ma_arr[i])
                & (score_row > 0.0)
                & (score_row < 6.0)
                & (rs_arr[i] > rsrs_buy)
                & (dr_arr[i] < 0.095)
                & qdii_ok_entry[i]
            )
            keep_ok = (
                finite_ok
                & (c_arr[i] > ma_arr[i] * 0.985)
                & (score_row > -0.15)
                & (rs_arr[i] > rsrs_sell)
                & qdii_ok_keep[i]
            )
            valid_indices = [j for j in range(len(OFFENSIVE_CODES)) if elig[j]]
            ranked = [OFFENSIVE_CODES[j] for j in sorted(valid_indices, key=lambda j: float(score_row[j]), reverse=True)]
            best_score = float(score_row[c2i[ranked[0]]]) if ranked else -1e9

            kept: list[str] = []
            for h in prev_holdings:
                j = c2i[h]
                if not keep_ok[j]:
                    continue
                if hold_days.get(h, 0) < min_hold:
                    kept.append(h)
                    continue
                if h in ranked[:2]:
                    kept.append(h)
                elif ranked and float(score_row[j]) >= best_score - switch_margin:
                    kept.append(h)

            selected = kept[:2]
            for c_cand in ranked:
                if len(selected) >= 2:
                    break
                if c_cand not in selected:
                    selected.append(c_cand)
            selected = selected[:2]
            for s in selected:
                hold_days.setdefault(s, 0)

            mapped = [
                _smart_nq_substitute(s, i, f, spread_cap, ma_arr, sc_arr, abs_max_prem, rel_excess_cap)
                for s in selected
            ]
            if mapped:
                avg_v = float(np.nanmean([dvol_arr[i, c2i[s]] for s in selected]))
                if not np.isfinite(avg_v):
                    avg_v = target_vol
                sat_off = sat_budget * float(np.clip(target_vol / max(avg_v, 0.06), 0.45, 1.0))
                if len(mapped) == 2 and mapped[0] != mapped[1]:
                    sat_rw[mapped[0]] = sat_rw.get(mapped[0], 0.0) + 0.60 * sat_off
                    sat_rw[mapped[1]] = sat_rw.get(mapped[1], 0.0) + 0.40 * sat_off
                else:
                    per_w = sat_off / len(mapped)
                    for m_c in mapped:
                        sat_rw[m_c] = sat_rw.get(m_c, 0.0) + per_w
            last_sat = list(mapped)

            rw: dict[str, float] = {}
            for k in set(core_rw) | set(sat_rw):
                rw[k] = core_rw.get(k, 0.0) + sat_rw.get(k, 0.0)
            rem = max(0.0, 1.0 - float(sum(rw.values())))
            if rem > 0.05:
                _park_def(rw, i, rem)

            cur_core_w = {k: float(v) for k, v in core_rw.items() if float(v) > 1e-9}
            cur_sat_w = {k: float(v) for k, v in sat_rw.items() if float(v) > 1e-9}
            cur_w = {k: round(float(v), 6) for k, v in rw.items() if float(v) >= 0.005}
            prev_holdings = selected

    off_sum = sum(v for k, v in cur_w.items() if k in OFFENSIVE_CODES)
    def_sum = float(cur_w.get(SAFE_DEF_CODE, 0.0))
    regime = "HEAVY" if off_sum >= 0.72 else ("BASE" if off_sum >= 0.30 else ("BOND" if def_sum >= 0.30 else "CASH"))
    diag: dict[str, Any] = {"core_codes": last_core, "sat_codes": last_sat, "last_dec_idx": last_dec_idx}
    if return_components:
        diag["core_w"] = cur_core_w
        diag["sat_w"] = cur_sat_w
    return cur_w, bool(wk_mask[-1]), regime, diag


def _finalize_ultra_weights(
    core_w: dict[str, float],
    sat_w: dict[str, float],
    bond_ok_last: bool,
) -> dict[str, float]:
    rw: dict[str, float] = {}
    for k in set(core_w) | set(sat_w):
        val = float(core_w.get(k, 0.0)) + float(sat_w.get(k, 0.0))
        if val > 1e-9:
            rw[k] = val
    rem = max(0.0, 1.0 - float(sum(rw.values())))
    if rem > 0.05 and bond_ok_last:
        rw[SAFE_DEF_CODE] = rw.get(SAFE_DEF_CODE, 0.0) + rem
    return {k: round(float(v), 4) for k, v in sorted(rw.items()) if float(v) >= 0.005}


def generate_m4_ultra_wedfri_signal(
    panel: dict[str, pd.DataFrame],
    base_params: dict[str, Any],
) -> dict[str, Any]:
    """Generate merged single-account Strategy 8 ETF-leg target (core Fri + sat 50% Wed / 50% Fri, zero 511010)."""
    f = _prepare_ultra_factors(panel, base_params)
    _, wed_hit, _, wed_diag = _run_m4_ultra_weekday(f, base_params, weekday_target=2, return_components=True)
    _, fri_hit, _, fri_diag = _run_m4_ultra_weekday(f, base_params, weekday_target=4, return_components=True)

    wed_last_idx = int(wed_diag.pop("last_dec_idx", -1))
    fri_last_idx = int(fri_diag.pop("last_dec_idx", -1))
    dec_idx = max(wed_last_idx, fri_last_idx)
    bond_ok_last = bool(f["bond_ok"][dec_idx]) if (len(f["bond_ok"]) and dec_idx >= 0) else (bool(f["bond_ok"][-1]) if len(f["bond_ok"]) else False)
    core_fri = dict(fri_diag.pop("core_w", {}))
    sat_fri = dict(fri_diag.pop("sat_w", {}))
    _ = wed_diag.pop("core_w", {})
    sat_wed = dict(wed_diag.pop("sat_w", {}))

    sat_merged: dict[str, float] = {}
    for k in set(sat_wed) | set(sat_fri):
        sat_merged[k] = 0.5 * float(sat_wed.get(k, 0.0)) + 0.5 * float(sat_fri.get(k, 0.0))

    w_merged = _finalize_ultra_weights(core_fri, sat_merged, bond_ok_last)
    w_wed = _finalize_ultra_weights(core_fri, sat_wed, bond_ok_last)
    w_fri = _finalize_ultra_weights(core_fri, sat_fri, bond_ok_last)

    off_sum = sum(v for k, v in w_merged.items() if k in OFFENSIVE_CODES)
    def_sum = float(w_merged.get(SAFE_DEF_CODE, 0.0))
    regime = "HEAVY" if off_sum >= 0.72 else ("BASE" if off_sum >= 0.30 else ("BOND" if def_sum >= 0.30 else "CASH"))
    is_dec_day = bool(wed_hit or fri_hit)
    day_tag = "周三+周五" if (wed_hit and fri_hit) else ("周三" if wed_hit else ("周五" if fri_hit else "非调仓日"))
    core_txt = "+".join(c[2:] for c in fri_diag["core_codes"]) or "511360"
    sat_w = "+".join(c[2:] for c in wed_diag["sat_codes"]) or "防守"
    sat_f = "+".join(c[2:] for c in fri_diag["sat_codes"]) or "防守"
    reason = f"M4-Ultra中频错峰[{day_tag}] 核周五({core_txt}) + 卫三五(周三:{sat_w}·周五:{sat_f}) | 6%防碎单 · 防守:511360/现金"

    return {
        "weights": w_merged,
        "w_wed": w_wed,
        "w_fri": w_fri,
        "is_decision_day": is_dec_day,
        "is_wed_day": bool(wed_hit),
        "is_fri_day": bool(fri_hit),
        "regime": regime,
        "reason": reason,
        "wed_diag": wed_diag,
        "fri_diag": fri_diag,
    }


def derive_hs300_ultra_signal(
    hs300_result: dict[str, Any] | None,
    prev_target_weights: dict[str, float] | None = None,
    *,
    hs_allow_trade: bool = False,
    hs_shield_or_event: bool = False,
    max_single_weight: float = 0.35,
) -> dict[str, Any]:
    """Derive Strategy 8 Stock Leg (`hs300_ultra`) directly from Strategy 6 live signals (zero extra HTTP calls).

    Pure-stock + pure-cash design (zero 511010):
      - Keeps exact HS300-Pro Top 4 holdings, Buf12, Cap2, G4 no-chase, trap exits, P1 & F2 shields
      - Re-weights Top 4 by `max(pool_score, 0.10) / max(vol60, 0.10)` (cap 35% + Gator #2 halving)
    """
    prev_w = dict(prev_target_weights or {})
    if not hs300_result or hs300_result.get("status") == "ERROR" or not hs300_result.get("live"):
        return {
            "ok": False,
            "weights": prev_w,
            "allow_trade": False,
            "shield_or_event": False,
            "regime": "HOLD",
            "reason": "HS300-Pro 数据异常，⑧-股票腿维持原仓位估值（已隔离）",
            "comparison": [],
            "eq_scale": 0.0,
        }

    live = hs300_result["live"]
    sigs = list(live.get("signals") or [])
    by_code = {str(s["code"]): s for s in sigs}
    raw_map = live.get("raw_weights") or {}
    selected = [str(c) for c, v in raw_map.items() if float(v) > 1e-6 and str(c) in by_code]
    trimmed_set = {str(c) for c in (live.get("trimmed_codes") or [])}
    eq_scale = float(np.clip(float(live.get("target_equity_exposure", 1.0)), 0.0, 1.0))

    raw_ultra: dict[str, float] = {}
    if selected:
        iv = np.array(
            [
                max(float(by_code[c].get("pool_score", 0.30)), 0.10)
                / max(float(by_code[c].get("vol60_pct", 20.0)) / 100.0, 0.10)
                for c in selected
            ],
            dtype=np.float64,
        )
        alloc = np.minimum(iv / max(float(iv.sum()), 1e-12), max_single_weight)
        alloc = alloc / max(float(alloc.sum()), 1e-12)
        freed = 0.0
        non_hot_q = []
        for q, c in enumerate(selected):
            if (c in trimmed_set) or bool(by_code[c].get("is_trimmed", False)):
                freed += float(alloc[q]) * 0.5
                alloc[q] *= 0.5
            else:
                non_hot_q.append(q)
        if freed > 0.0 and non_hot_q:
            sub = alloc[non_hot_q]
            alloc[non_hot_q] = np.minimum(sub + freed * (sub / max(float(sub.sum()), 1e-12)), max_single_weight)
            alloc = alloc / max(float(alloc.sum()), 1e-12)
        for q, c in enumerate(selected):
            raw_ultra[c] = float(alloc[q])

    weights: dict[str, float] = {}
    comparison: list[dict[str, Any]] = []
    for c in sorted(raw_ultra, key=lambda k: -raw_ultra[k]):
        s = by_code[c]
        w_u = round(raw_ultra[c] * eq_scale, 4)
        w_6 = round(float(s.get("target_weight", 0.0)), 4)
        if w_u >= 0.005:
            weights[c] = w_u
        comparison.append(
            {
                "rank": int(s.get("rank", 0)),
                "code": c,
                "symbol": str(s.get("symbol", c[2:])),
                "name": str(s.get("name", c)),
                "sector": str(s.get("sector", "")),
                "board": str(s.get("board", "主板")),
                "price": float(s.get("price", 0.0)),
                "dy_pct": float(s.get("dy_pct", 0.0)),
                "pool_score": float(s.get("pool_score", 0.0)),
                "vol60_pct": float(s.get("vol60_pct", 0.0)),
                "w_s6": w_6,
                "w_s8": w_u,
                "delta_pct": round((w_u - w_6) * 100.0, 2),
                "is_trimmed": bool((c in trimmed_set) or s.get("is_trimmed", False)),
            }
        )

    brk_on = bool(live.get("dvol_breaker_active", False))
    dd_on = bool(live.get("dd_brake_active", False))
    if brk_on:
        regime = "BREAKER"
    elif dd_on:
        regime = "BRAKE"
    elif hs_allow_trade:
        regime = "REBAL"
    else:
        regime = "HOLD"

    avg_dy = float(np.mean([x["dy_pct"] for x in comparison])) if comparison else 0.0
    sh_txt = "🚨熔断→纯现金" if brk_on else ("🛡️P1半仓→纯现金" if dd_on else "满仓")
    reason = (
        f"HS300-Ultra[{live.get('pool_reset_tag', '')}] 评分/波动加权 Top{len(comparison)}均息={avg_dy:.2f}% | "
        f"250d回撤={float(live.get('dd_250_pct', 0.0)):+.2f}% | "
        f"20d下行波动={float(live.get('pool_dvol20_pct', 0.0)):.2f}%({sh_txt}) | "
        f"距调仓{live.get('days_to_next_rebal', '-')}天"
    )

    mb_fb_raw = live.get("mainboard_fallback") or {"has_star_chinext_in_top4": False, "blocked_stocks": [], "alt_top4": []}
    mb_fb = dict(mb_fb_raw)
    if mb_fb.get("has_star_chinext_in_top4") and mb_fb.get("alt_top4"):
        alt_list = list(mb_fb["alt_top4"])
        alt_raw = []
        for a in alt_list:
            code_a = str(a.get("code", ""))
            src_a = by_code.get(code_a, a)
            sc_a = max(float(src_a.get("pool_score", a.get("pool_score", 0.5))), 0.10)
            vl_a = max(float(src_a.get("vol60_pct", a.get("vol60_pct", 20.0))) / 100.0, 0.10)
            alt_raw.append(sc_a / vl_a)
        alt_arr = np.array(alt_raw, dtype=np.float64)
        alt_arr = alt_arr / max(float(alt_arr.sum()), 1e-12)
        alt_arr = np.minimum(alt_arr, max_single_weight)
        alt_arr = alt_arr / max(float(alt_arr.sum()), 1e-12)
        mb_fb["alt_top4"] = [
            dict(a, target_weight=round(float(alt_arr[idx]) * eq_scale, 4))
            for idx, a in enumerate(alt_list)
        ]

    return {
        "ok": True,
        "weights": weights,
        "allow_trade": bool(hs_allow_trade),
        "shield_or_event": bool(hs_shield_or_event),
        "regime": regime,
        "reason": reason,
        "comparison": comparison,
        "eq_scale": round(eq_scale, 4),
        "pool_reset_tag": str(live.get("pool_reset_tag", "")),
        "dd_250_pct": float(live.get("dd_250_pct", 0.0)),
        "pool_dvol20_pct": float(live.get("pool_dvol20_pct", 0.0)),
        "dd_brake_active": dd_on,
        "dvol_breaker_active": brk_on,
        "days_to_next_rebal": live.get("days_to_next_rebal", "-"),
        "exclude_star_chinext": bool(live.get("exclude_star_chinext", False)),
        "mainboard_fallback": mb_fb,
    }


def save_strategy8_state(payload: dict[str, Any]) -> None:
    """Atomically persist Strategy 8 live diagnostic snapshot."""
    ensure_dirs()
    atomic_write_json(STRATEGY8_STATE_PATH, payload, indent=2, ensure_ascii=False)


def load_strategy8_state() -> dict[str, Any]:
    if STRATEGY8_STATE_PATH.exists() and STRATEGY8_STATE_PATH.stat().st_size > 0:
        try:
            return json.loads(STRATEGY8_STATE_PATH.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}
