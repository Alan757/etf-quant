"""Production Strategy 8 Engine: 💎 双核 Ultra 错峰 50/50 (N5_WedFri_J8).

Clean-sheet flagship composite pairing two orthogonal upgrades verified across 19y (2008-2026),
5 rebalance offsets, 25 weekday x offset paths, 2x friction + T+1, and -1.5%/yr bond haircut:
  1. ETF Leg (`m4_ultra_wf`, 50%):
       - Single-account merged 50% Wednesday + 50% Friday staggered cadence
       - Same 10-ETF offensive pool & Momentum/RSRS/QDII-substitution engine as M4_V2
       - Full-budget 35% inverse-downside-vol US + Gold dual core (fixes legacy 25% dead-cash cap)
       - Defensive parking upgrades to weekly-hysteresis MA60 ±0.2% `sh511010` (5Y Treasury ETF),
         falling back cleanly to `sh511360` (short-term bond ETF) / cash in bond bears or fetch errors
  2. Stock Leg (`hs300_ultra`, 50%):
       - Reuses HS300-Pro (`hs300_div20`) Top 4 selections, Buf12, Cap2, G4, trap exits, P1 & F2 shields
       - Re-weights Top 4 by `max(pool_score, 0.10) / max(vol60, 0.10)` (cap 35% + Gator #2 halving)
       - Parks idle defensive cash (`1 - target_equity_exposure`) in `sh511010` when weekly-hysteresis
         MA60 ±0.2% trend gate is ON (otherwise pure cash)
  3. Composite (`combo_ultra`):
       - 50/50 virtual-leg tracking with ±5% soft hint (55/45) and ±10% hard rebalance (60/40)
"""

from __future__ import annotations

import json
import os
import threading
from datetime import datetime, timedelta, timezone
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
    GOV5Y_ETF_CODE,
    OFFENSIVE_CODES,
    PAPER_DIR,
    QDII_CODES,
    REPORTS_DIR,
    ensure_dirs,
)
from etf_quant.indicators import (
    calc_downside_vol,
    calc_moving_average,
    calc_qdii_prem_zscore,
    calc_qdii_rel_premium,
    calc_rsrs_right_skew,
    calc_slope_r2,
)

BJT = timezone(timedelta(hours=8))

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


def compute_gov5y_trend_gate(
    gov_df: pd.DataFrame | None,
    dates: pd.Index,
    check_mask: np.ndarray,
    *,
    ma_win: int = 60,
    hyst: float = 0.002,
    live_quote: dict[str, Any] | None = None,
    live_date: str = "",
) -> tuple[np.ndarray, dict[str, Any]]:
    """Strictly causal weekly-hysteresis MA60 ±0.2% trend gate for `sh511010` (5Y Treasury ETF).

    Fail-safe: if `gov_df` is missing, shorter than `ma_win`, or has invalid tail price,
    returns all-False and `ok=False` so Strategy 8 gracefully parks in `sh511360` / cash.
    """
    n = len(dates)
    all_false = np.zeros(n, dtype=bool)
    dates_str = pd.Index([str(x)[:10] for x in dates])
    meta: dict[str, Any] = {
        "ok": False,
        "code": GOV5Y_ETF_CODE,
        "gov_ok": False,
        "last_date": "",
        "last_close": 0.0,
        "ma60": 0.0,
        "ratio_pct": 0.0,
        "state_label": "⚠️ 数据异常·回退短融/现金",
        "recent_switch_date": "",
        "ma_win": int(ma_win),
        "hyst_pct": round(hyst * 100.0, 2),
        "lot_cost_rmb": 0.0,
    }
    if n == 0 or gov_df is None or gov_df.empty or "date" not in gov_df.columns or "close" not in gov_df.columns:
        return all_false, meta

    try:
        work = gov_df[["date", "close"]].copy()
        work["date"] = work["date"].astype(str).str[:10]
        work["close"] = pd.to_numeric(work["close"], errors="coerce")
        work = work.dropna(subset=["close"])
        work = work[work["close"] > 0.0].drop_duplicates(subset=["date"], keep="last").sort_values("date")
        if len(work) < ma_win:
            return all_false, meta

        # Append causal live quote bar when newer than cached history (preserving hfq ratio via pct_change)
        last_hist_date = str(work["date"].iloc[-1])[:10]
        last_raw = 0.0
        if "raw_close" in gov_df.columns:
            rc_s = pd.to_numeric(gov_df["raw_close"], errors="coerce").dropna()
            if not rc_s.empty:
                last_raw = float(rc_s.iloc[-1])
        if live_quote and live_date and live_date > last_hist_date:
            lq_px = float(live_quote.get("price") or 0.0)
            lq_prev = float(live_quote.get("prev_close") or 0.0)
            if lq_px > 0.0 and lq_prev > 0.0:
                last_adj = float(work["close"].iloc[-1])
                new_adj = last_adj * (lq_px / lq_prev)
                work = pd.concat(
                    [work, pd.DataFrame([{"date": str(live_date)[:10], "close": new_adj}])],
                    ignore_index=True,
                )
                last_raw = lq_px
        elif live_quote and float(live_quote.get("price") or 0.0) > 0.0:
            last_raw = float(live_quote["price"])

        s_close = work.set_index("date")["close"].reindex(dates_str)
        fv = s_close.first_valid_index()
        if fv is None:
            return all_false, meta
        s_close.loc[fv:] = s_close.loc[fv:].ffill()
        s_ma = s_close.rolling(ma_win, min_periods=ma_win).mean()

        c_arr = s_close.to_numpy(dtype=np.float64)
        m_arr = s_ma.to_numpy(dtype=np.float64)
        out = np.zeros(n, dtype=bool)
        state = False
        last_switch = ""
        for i in range(n):
            cv, mv = c_arr[i], m_arr[i]
            if not np.isfinite(cv) or not np.isfinite(mv) or mv <= 0.0:
                state = False
            elif bool(check_mask[i]):
                if (not state) and cv > mv * (1.0 + hyst):
                    state = True
                    last_switch = str(dates_str[i])
                elif state and cv < mv * (1.0 - hyst):
                    state = False
                    last_switch = str(dates_str[i])
            out[i] = state

        last_c = float(c_arr[-1]) if np.isfinite(c_arr[-1]) else 0.0
        last_m = float(m_arr[-1]) if np.isfinite(m_arr[-1]) else 0.0
        ratio_pct = ((last_c / last_m) - 1.0) * 100.0 if (last_c > 0 and last_m > 0) else 0.0
        gov_now = bool(out[-1])
        meta.update(
            {
                "ok": bool(last_c > 0 and last_m > 0),
                "gov_ok": gov_now,
                "last_date": str(work["date"].iloc[-1])[:10],
                "last_close": round(last_c, 4),
                "ma60": round(last_m, 4),
                "ratio_pct": round(ratio_pct, 2),
                "state_label": "🟢 债趋势向上 · 允许停泊511010" if gov_now else "🟡 债趋势偏弱 · 回退短融511360/现金",
                "recent_switch_date": last_switch,
                "lot_cost_rmb": round(last_raw * 100.0, 2) if last_raw > 0 else 0.0,
            }
        )
        return out, meta
    except Exception as exc:
        meta["error"] = str(exc)[:160]
        return all_false, meta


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


def _run_m4_c02c_weekday(
    f: dict[str, Any],
    base_params: dict[str, Any],
    gov_ok_arr: np.ndarray,
    weekday_target: int,
) -> tuple[dict[str, float], bool, str, dict[str, Any]]:
    """Run exact C02c signal (full-budget 35% US+Gold inv-dvol core + weekly-hyst 511010 def) on one weekday."""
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
    last_core: list[str] = []
    last_sat: list[str] = []

    def _park_def(rw: dict[str, float], i: int, amt: float) -> None:
        if amt <= 1e-6:
            return
        if bool(gov_ok_arr[i]):
            rw[GOV5Y_ETF_CODE] = rw.get(GOV5Y_ETF_CODE, 0.0) + amt
        elif bool(bond_ok[i]):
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
            rw: dict[str, float] = {}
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

            # Full-budget 35% inverse-downside-vol US + Gold core (zero dead cash!)
            us_best = NQ_CODE if nq_up else (SP_CODE if sp_up else None)
            cands = []
            if us_best is not None:
                cands.append(us_best)
            if gd_up:
                cands.append(GOLD_CODE)
            if len(cands) == 1:
                rw[cands[0]] = rw.get(cands[0], 0.0) + core_w
            elif len(cands) == 2:
                inv0 = 1.0 / max(float(dvol_arr[i, c2i[cands[0]]]), 0.06)
                inv1 = 1.0 / max(float(dvol_arr[i, c2i[cands[1]]]), 0.06)
                w0 = core_w * inv0 / (inv0 + inv1)
                rw[cands[0]] = rw.get(cands[0], 0.0) + w0
                rw[cands[1]] = rw.get(cands[1], 0.0) + (core_w - w0)
            else:
                _park_def(rw, i, core_w)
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
                    rw[mapped[0]] = rw.get(mapped[0], 0.0) + 0.60 * sat_off
                    rw[mapped[1]] = rw.get(mapped[1], 0.0) + 0.40 * sat_off
                else:
                    per_w = sat_off / len(mapped)
                    for m_c in mapped:
                        rw[m_c] = rw.get(m_c, 0.0) + per_w
            last_sat = list(mapped)

            rem = max(0.0, 1.0 - float(sum(rw.values())))
            if rem > 0.05:
                _park_def(rw, i, rem)

            cur_w = {k: round(float(v), 6) for k, v in rw.items() if float(v) >= 0.005}
            prev_holdings = selected

    off_sum = sum(v for k, v in cur_w.items() if k in OFFENSIVE_CODES)
    def_sum = sum(v for k, v in cur_w.items() if k in (GOV5Y_ETF_CODE, SAFE_DEF_CODE))
    regime = "HEAVY" if off_sum >= 0.72 else ("BASE" if off_sum >= 0.30 else ("BOND" if def_sum >= 0.30 else "CASH"))
    return cur_w, bool(wk_mask[-1]), regime, {"core_codes": last_core, "sat_codes": last_sat}


def generate_m4_ultra_wedfri_signal(
    panel: dict[str, pd.DataFrame],
    gov_df: pd.DataFrame | None,
    base_params: dict[str, Any],
    *,
    gov_live_quote: dict[str, Any] | None = None,
    live_date: str = "",
) -> dict[str, Any]:
    """Generate merged single-account Strategy 8 ETF-leg target (50% Wed + 50% Fri C02c)."""
    f = _prepare_ultra_factors(panel, base_params)
    dates = f["dates"]
    wed_mask = _build_weekday_mask(dates, weekday_target=2, step_days=5)
    fri_mask = _build_weekday_mask(dates, weekday_target=4, step_days=5)

    # Weekly-hysteresis 511010 gate: Wed/Fri check for ETF leg, Friday check for Stock leg
    gov_ok_wf, gov_meta_wf = compute_gov5y_trend_gate(
        gov_df, dates, wed_mask | fri_mask, live_quote=gov_live_quote, live_date=live_date
    )
    gov_ok_fri, gov_meta_fri = compute_gov5y_trend_gate(
        gov_df, dates, fri_mask, live_quote=gov_live_quote, live_date=live_date
    )

    w_wed, wed_hit, _, wed_diag = _run_m4_c02c_weekday(f, base_params, gov_ok_wf, weekday_target=2)
    w_fri, fri_hit, _, fri_diag = _run_m4_c02c_weekday(f, base_params, gov_ok_wf, weekday_target=4)

    all_keys = sorted(set(w_wed) | set(w_fri))
    w_merged: dict[str, float] = {}
    for k in all_keys:
        val = 0.5 * float(w_wed.get(k, 0.0)) + 0.5 * float(w_fri.get(k, 0.0))
        if val >= 0.005:
            w_merged[k] = round(val, 4)

    off_sum = sum(v for k, v in w_merged.items() if k in OFFENSIVE_CODES)
    def_sum = sum(v for k, v in w_merged.items() if k in (GOV5Y_ETF_CODE, SAFE_DEF_CODE))
    regime = "HEAVY" if off_sum >= 0.72 else ("BASE" if off_sum >= 0.30 else ("BOND" if def_sum >= 0.30 else "CASH"))
    is_dec_day = bool(wed_hit or fri_hit)
    day_tag = "周三+周五" if (wed_hit and fri_hit) else ("周三" if wed_hit else ("周五" if fri_hit else "非调仓日"))
    core_txt = "+".join(c[2:] for c in (fri_diag["core_codes"] or wed_diag["core_codes"])) or ("511010" if gov_meta_wf["gov_ok"] else "511360")
    sat_w = "+".join(c[2:] for c in wed_diag["sat_codes"]) or "防守"
    sat_f = "+".join(c[2:] for c in fri_diag["sat_codes"]) or "防守"
    gov_lbl = "511010↑" if gov_meta_wf["gov_ok"] else "511360/现金"
    reason = f"M4-Ultra错峰[{day_tag}] 满额美金逆波核({core_txt}) | 周三:{sat_w} · 周五:{sat_f} | 防守:{gov_lbl}"

    return {
        "weights": w_merged,
        "w_wed": {k: round(float(v), 4) for k, v in w_wed.items() if float(v) >= 0.005},
        "w_fri": {k: round(float(v), 4) for k, v in w_fri.items() if float(v) >= 0.005},
        "is_decision_day": is_dec_day,
        "is_wed_day": bool(wed_hit),
        "is_fri_day": bool(fri_hit),
        "regime": regime,
        "reason": reason,
        "gov_ok_wf": bool(gov_ok_wf[-1]) if len(gov_ok_wf) else False,
        "gov_ok_fri": bool(gov_ok_fri[-1]) if len(gov_ok_fri) else False,
        "gov_meta_wf": gov_meta_wf,
        "gov_meta_fri": gov_meta_fri,
        "wed_diag": wed_diag,
        "fri_diag": fri_diag,
    }


def derive_hs300_ultra_signal(
    hs300_result: dict[str, Any] | None,
    gov_ok_fri: bool,
    prev_target_weights: dict[str, float] | None = None,
    *,
    hs_allow_trade: bool = False,
    hs_shield_or_event: bool = False,
    max_single_weight: float = 0.35,
) -> dict[str, Any]:
    """Derive Strategy 8 Stock Leg (`hs300_ultra`) directly from Strategy 6 live signals (zero extra HTTP calls).

    Exact parity with J8:
      - Keeps exact HS300-Pro Top 4 holdings, Buf12, Cap2, G4 no-chase, trap exits, P1 & F2 shields
      - Re-weights Top 4 by `max(pool_score, 0.10) / max(vol60, 0.10)` (cap 35% + Gator #2 halving)
      - Parks idle defensive weight (`1 - eq_scale`) in `sh511010` when `gov_ok_fri` is True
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
            "gov_parked_w": float(prev_w.get(GOV5Y_ETF_CODE, 0.0)),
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

    idle_w = max(0.0, 1.0 - eq_scale)
    gov_parked_w = 0.0
    if idle_w >= 0.05 and gov_ok_fri:
        gov_parked_w = round(idle_w, 4)
        weights[GOV5Y_ETF_CODE] = gov_parked_w

    prev_gov_w = float(prev_w.get(GOV5Y_ETF_CODE, 0.0))
    gov_switched = abs(gov_parked_w - prev_gov_w) >= 0.05
    allow_trade = bool(hs_allow_trade or gov_switched)
    shield_or_event = bool(hs_shield_or_event)
    gov_only_switch = bool(gov_switched and not hs_allow_trade)

    brk_on = bool(live.get("dvol_breaker_active", False))
    dd_on = bool(live.get("dd_brake_active", False))
    if brk_on:
        regime = "BREAKER_GOV5" if gov_parked_w >= 0.50 else "BREAKER"
    elif dd_on:
        regime = "BRAKE_GOV5" if gov_parked_w >= 0.25 else "BRAKE"
    elif gov_switched:
        regime = "GOV5_SWITCH"
    elif hs_allow_trade:
        regime = "REBAL"
    else:
        regime = "HOLD"

    avg_dy = float(np.mean([x["dy_pct"] for x in comparison])) if comparison else 0.0
    sh_txt = (
        f"🚨熔断{'→511010' if gov_parked_w > 0 else '→纯现金'}"
        if brk_on
        else (f"🛡️P1半仓{'+511010' if gov_parked_w > 0 else '+现金'}" if dd_on else "满仓")
    )
    reason = (
        f"HS300-Ultra[{live.get('pool_reset_tag', '')}] 评分/波动加权 Top{len(comparison)}均息={avg_dy:.2f}% | "
        f"250d回撤={float(live.get('dd_250_pct', 0.0)):+.2f}% | "
        f"20d下行波动={float(live.get('pool_dvol20_pct', 0.0)):.2f}%({sh_txt}) | "
        f"距调仓{live.get('days_to_next_rebal', '-')}天"
    )

    return {
        "ok": True,
        "weights": weights,
        "allow_trade": allow_trade,
        "shield_or_event": shield_or_event,
        "gov_switched": gov_switched,
        "gov_only_switch": gov_only_switch,
        "regime": regime,
        "reason": reason,
        "comparison": comparison,
        "gov_parked_w": gov_parked_w,
        "eq_scale": round(eq_scale, 4),
        "pool_reset_tag": str(live.get("pool_reset_tag", "")),
        "dd_250_pct": float(live.get("dd_250_pct", 0.0)),
        "pool_dvol20_pct": float(live.get("pool_dvol20_pct", 0.0)),
        "dd_brake_active": dd_on,
        "dvol_breaker_active": brk_on,
        "days_to_next_rebal": live.get("days_to_next_rebal", "-"),
        "exclude_star_chinext": bool(live.get("exclude_star_chinext", False)),
        "mainboard_fallback": live.get("mainboard_fallback") or {"has_star_chinext_in_top4": False, "blocked_stocks": [], "alt_top4": []},
    }


def save_strategy8_state(payload: dict[str, Any]) -> None:
    """Atomically persist Strategy 8 live diagnostic snapshot."""
    ensure_dirs()
    tmp = STRATEGY8_STATE_PATH.with_name(f".{STRATEGY8_STATE_PATH.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, STRATEGY8_STATE_PATH)


def load_strategy8_state() -> dict[str, Any]:
    if STRATEGY8_STATE_PATH.exists() and STRATEGY8_STATE_PATH.stat().st_size > 0:
        try:
            return json.loads(STRATEGY8_STATE_PATH.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}
