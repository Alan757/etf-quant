"""Monthly random-month-end V4 strategy training, 100-path Monte Carlo stress test, and comparison vs daily V4."""

from __future__ import annotations

import itertools
import json
from datetime import datetime, timedelta, timezone
from typing import Any

import numpy as np
import pandas as pd

from etf_quant.backtest import compute_metrics, format_recovery_days, run_backtest
from etf_quant.config import (
    A_SHARE_OFFENSIVE_CODES,
    BACKTEST_SLIPPAGE,
    BEST_STRATEGY_PATH,
    COMMISSION_RATE,
    CONFIG_DIR,
    NT_PROXY_CODES,
    OFFENSIVE_CODES,
    OOS_START_DATE,
    QDII_ABS_MAX_PREMIUM,
    QDII_CODES,
    QDII_REL_EXCESS_CAP,
    REPORTS_DIR,
    TRAIN_END_DATE,
    TRAIN_START_DATE,
    VAL_END_DATE,
    VAL_START_DATE,
    ensure_dirs,
)
from etf_quant.data_fetcher import load_market_panel
from etf_quant.indicators import (
    calc_market_breadth,
    calc_moving_average,
    calc_qdii_rel_premium,
    calc_realized_vol,
    calc_rsrs_right_skew,
    calc_weighted_momentum,
)
from etf_quant.strategies import StrategyResult, run_strategy

BJT = timezone(timedelta(hours=8))

BEST_V4M_PATH = CONFIG_DIR / "best_v4_monthly.json"
V4M_RESULTS_PATH = REPORTS_DIR / "v4_monthly_results.json"
V4M_REPORT_PATH = REPORTS_DIR / "v4_monthly_report.md"


def make_fixed_month_end_mask(dates: pd.Index, offset_from_end: int) -> np.ndarray:
    """Return boolean mask marking the `offset_from_end`-th trading day from end of each month (-1 = last)."""
    mask = np.zeros(len(dates), dtype=bool)
    groups: dict[str, list[int]] = {}
    for i, d in enumerate(dates):
        groups.setdefault(str(d)[:7], []).append(i)
    for idxs in groups.values():
        pos = max(0, min(len(idxs) - 1, len(idxs) + offset_from_end))
        mask[idxs[pos]] = True
    return mask


def make_random_month_end_mask(dates: pd.Index, window: int = 5, seed: int = 0) -> np.ndarray:
    """Uniformly pick 1 random trading day within the last `window` trading days of each month."""
    rng = np.random.default_rng(seed)
    mask = np.zeros(len(dates), dtype=bool)
    groups: dict[str, list[int]] = {}
    for i, d in enumerate(dates):
        groups.setdefault(str(d)[:7], []).append(i)
    for idxs in groups.values():
        tail = idxs[-window:]
        picked = int(rng.choice(tail))
        mask[picked] = True
    return mask


def _precompute_v4_features(
    panel: dict[str, pd.DataFrame],
    ma_w: int,
    mom_w: int,
    rsrs_df: pd.DataFrame,
    vol20: pd.DataFrame,
    rel_prem: pd.DataFrame,
) -> dict[str, Any]:
    close = panel["close"][OFFENSIVE_CODES]
    ma_df = calc_moving_average(close, ma_w)
    score_df = calc_weighted_momentum(close, mom_w)
    a_breadth = calc_market_breadth(close, ma_df, A_SHARE_OFFENSIVE_CODES)
    broad_rsrs = rsrs_df[[c for c in NT_PROXY_CODES if c in rsrs_df.columns]].mean(axis=1)
    return {
        "dates": close.index,
        "c_arr": close.to_numpy(dtype=np.float64),
        "o_arr": panel["open"][OFFENSIVE_CODES].to_numpy(dtype=np.float64),
        "ma_arr": ma_df.to_numpy(dtype=np.float64),
        "sc_arr": score_df.to_numpy(dtype=np.float64),
        "rs_arr": rsrs_df[OFFENSIVE_CODES].to_numpy(dtype=np.float64),
        "vol_arr": vol20[OFFENSIVE_CODES].to_numpy(dtype=np.float64),
        "dr_arr": close.pct_change().fillna(0.0).to_numpy(dtype=np.float64),
        "pr_arr": panel["premium"][OFFENSIVE_CODES].to_numpy(dtype=np.float64),
        "rpr_arr": rel_prem[OFFENSIVE_CODES].to_numpy(dtype=np.float64),
        "br_arr": a_breadth.to_numpy(dtype=np.float64),
        "br_rs_arr": broad_rsrs.to_numpy(dtype=np.float64),
    }


def generate_v4_monthly(
    panel: dict[str, pd.DataFrame],
    params: dict[str, Any],
    rebal_mask: np.ndarray,
    *,
    emergency_stop: bool = False,
    feat_cache: dict[str, Any] | None = None,
) -> tuple[pd.DataFrame, np.ndarray, pd.Series]:
    """Causal monthly V4 strategy. Returns (weights_df, actual_trade_mask, regime_series)."""
    ma_w = int(params["ma_window"])
    mom_w = int(params["mom_window"])
    if feat_cache is None:
        close = panel["close"][OFFENSIVE_CODES]
        high = panel["high"][OFFENSIVE_CODES]
        low = panel["low"][OFFENSIVE_CODES]
        rsrs_df = calc_rsrs_right_skew(high, low, reg_w=18, z_w=250)
        vol20 = calc_realized_vol(close, 20).fillna(0.20)
        rel_prem = calc_qdii_rel_premium(panel["premium"][OFFENSIVE_CODES], 60)
        feat = _precompute_v4_features(panel, ma_w, mom_w, rsrs_df, vol20, rel_prem)
    else:
        feat = feat_cache

    dates = feat["dates"]
    n_days = len(dates)
    c_arr = feat["c_arr"]
    ma_arr = feat["ma_arr"]
    sc_arr = feat["sc_arr"]
    rs_arr = feat["rs_arr"]
    vol_arr = feat["vol_arr"]
    dr_arr = feat["dr_arr"]
    pr_arr = feat["pr_arr"]
    rpr_arr = feat["rpr_arr"]
    br_arr = feat["br_arr"]
    br_rs_arr = feat["br_rs_arr"]

    top_k = int(params["top_k"])
    rsrs_buy = float(params["rsrs_buy"])
    rsrs_sell = float(params.get("rsrs_sell", -0.75))
    target_vol = float(params["target_vol"])
    heavy_pos = float(params.get("heavy_pos", 0.95))
    min_exp = float(params.get("min_exp", 0.35))
    abs_max_prem = float(params.get("abs_max_prem", QDII_ABS_MAX_PREMIUM))
    rel_excess_cap = float(params.get("rel_excess_cap", QDII_REL_EXCESS_CAP))

    qdii_mask = np.array([c in QDII_CODES for c in OFFENSIVE_CODES], dtype=bool)
    qdii_ok = ~qdii_mask[None, :] | ((pr_arr <= abs_max_prem) & (rpr_arr <= rel_excess_cap))

    n_off = len(OFFENSIVE_CODES)
    weights = np.zeros((n_days, n_off), dtype=np.float64)
    actual_trade = np.zeros(n_days, dtype=bool)
    regimes = ["CASH"] * n_days

    curr_target = np.zeros(n_off, dtype=np.float64)
    curr_regime = "CASH"
    held_indices: list[int] = []

    for i in range(n_days):
        if np.isnan(ma_arr[i]).any() or np.isnan(sc_arr[i]).any():
            continue

        if rebal_mask[i]:
            elig = (
                (c_arr[i] > ma_arr[i])
                & (sc_arr[i] > 0.0)
                & (rs_arr[i] > rsrs_buy)
                & (dr_arr[i] < 0.095)
                & qdii_ok[i]
            )
            combo = np.where(np.isnan(sc_arr[i]), -1e9, sc_arr[i] + 0.25 * rs_arr[i])
            order = np.argsort(-combo)
            selected = [int(j) for j in order if elig[j]][:top_k]

            new_w = np.zeros(n_off, dtype=np.float64)
            if not selected:
                curr_regime = "CASH"
                held_indices = []
            else:
                avg_vol = float(np.mean([vol_arr[i, j] for j in selected]))
                base_exp = float(np.clip(target_vol / max(avg_vol, 0.08), min_exp, heavy_pos))
                is_heavy = (br_rs_arr[i] > 0.30) and (br_arr[i] >= 0.50)
                off_exp = min(heavy_pos, max(base_exp, 0.75)) if is_heavy else min(base_exp, 0.65)
                curr_regime = "HEAVY" if off_exp >= 0.70 else "BASE"
                for j in selected:
                    new_w[j] = off_exp / len(selected)
                held_indices = selected

            curr_target = new_w
            actual_trade[i] = True
            weights[i] = curr_target
            regimes[i] = curr_regime
            continue

        # Non-rebalance day
        if emergency_stop and held_indices:
            broken = [
                j
                for j in held_indices
                if (c_arr[i, j] < ma_arr[i, j] * 0.94) and (rs_arr[i, j] < -1.10)
            ]
            if broken:
                for j in broken:
                    curr_target[j] = 0.0
                    held_indices.remove(j)
                if not held_indices:
                    curr_regime = "CASH"
                actual_trade[i] = True

        weights[i] = curr_target
        regimes[i] = curr_regime

    w_df = pd.DataFrame(weights, index=dates, columns=OFFENSIVE_CODES)
    return w_df, actual_trade, pd.Series(regimes, index=dates, name="regime")


def backtest_sparse_rebal(
    panel: dict[str, pd.DataFrame],
    target_weights: pd.DataFrame,
    trade_mask: np.ndarray,
    regime_series: pd.Series,
    *,
    mode: str = "close",
    commission: float = COMMISSION_RATE,
    slippage: float = BACKTEST_SLIPPAGE,
    start_date: str | None = None,
) -> pd.DataFrame:
    """Exact sparse-rebalance backtester: held weights drift naturally with 0 turnover on non-trade days."""
    close = panel["close"][OFFENSIVE_CODES]
    open_p = panel["open"][OFFENSIVE_CODES]
    w_sig = target_weights[OFFENSIVE_CODES].reindex(close.index).fillna(0.0).to_numpy(dtype=np.float64)

    dates = close.index
    n_days = len(dates)
    c_arr = close.to_numpy(dtype=np.float64)
    o_arr = open_p.to_numpy(dtype=np.float64)
    cost_rate = commission + slippage

    net_rets = np.zeros(n_days, dtype=np.float64)
    turnovers = np.zeros(n_days, dtype=np.float64)
    exposures = np.zeros(n_days, dtype=np.float64)
    curr_w = np.zeros(len(OFFENSIVE_CODES), dtype=np.float64)

    if mode == "close":
        for t in range(n_days):
            if t == 0:
                gross_r = 0.0
                drifted = curr_w.copy()
            else:
                asset_r = c_arr[t] / c_arr[t - 1] - 1.0
                gross_r = float(np.sum(curr_w * asset_r))
                drifted = (
                    curr_w * (1.0 + asset_r) / (1.0 + gross_r)
                    if (1.0 + gross_r) > 1e-8
                    else curr_w.copy()
                )
            if trade_mask[t]:
                to = float(np.sum(np.abs(w_sig[t] - drifted)))
                net_rets[t] = (1.0 + gross_r) * (1.0 - to * cost_rate) - 1.0
                turnovers[t] = to
                curr_w = w_sig[t].copy()
            else:
                net_rets[t] = gross_r
                turnovers[t] = 0.0
                curr_w = drifted
            exposures[t] = float(np.sum(curr_w))

    elif mode == "next_open":
        for t in range(1, n_days):
            ov_r = o_arr[t] / c_arr[t - 1] - 1.0
            g_ov = float(np.sum(curr_w * ov_r))
            drifted_open = (
                curr_w * (1.0 + ov_r) / (1.0 + g_ov)
                if (1.0 + g_ov) > 1e-8
                else curr_w.copy()
            )
            if trade_mask[t - 1]:
                to = float(np.sum(np.abs(w_sig[t - 1] - drifted_open)))
                curr_after_open = w_sig[t - 1].copy()
            else:
                to = 0.0
                curr_after_open = drifted_open

            in_r = c_arr[t] / o_arr[t] - 1.0
            g_in = float(np.sum(curr_after_open * in_r))
            net_rets[t] = (1.0 + g_ov) * (1.0 - to * cost_rate) * (1.0 + g_in) - 1.0
            turnovers[t] = to
            curr_w = (
                curr_after_open * (1.0 + in_r) / (1.0 + g_in)
                if (1.0 + g_in) > 1e-8
                else curr_after_open.copy()
            )
            exposures[t] = float(np.sum(curr_w))
    else:
        raise ValueError(f"Unsupported mode: {mode}")

    df = pd.DataFrame(
        {
            "net_ret": net_rets,
            "turnover": turnovers,
            "exposure": exposures,
            "off_exposure": exposures,
            "regime": regime_series.reindex(dates).fillna("CASH"),
        },
        index=dates,
    )
    if start_date:
        df = df[df.index >= start_date].copy()
        if not df.empty:
            df.iloc[0, df.columns.get_loc("net_ret")] = 0.0
            df.iloc[0, df.columns.get_loc("turnover")] = 0.0
    df["nav"] = (1.0 + df["net_ret"]).cumprod()
    return df


def _score_monthly(m: dict[str, Any]) -> float:
    """Train/Val score (recovery days NEVER used)."""
    if m["days"] < 20:
        return -99.0
    dd_pen = max(0.0, abs(float(m["max_drawdown"])) - 0.16) * 5.5
    to_pen = max(0.0, float(m["annual_turnover"]) - 15.0) * 0.045
    idle_pen = max(0.0, float(m["cash_ratio"]) - 0.88) * 4.0
    return 0.55 * float(m["calmar"]) + 0.45 * float(m["sharpe"]) - dd_pen - to_pen - idle_pen


def _eval_splits(df: pd.DataFrame) -> dict[str, dict[str, Any]]:
    return {
        "train": compute_metrics(df, TRAIN_START_DATE, TRAIN_END_DATE),
        "val": compute_metrics(df, VAL_START_DATE, VAL_END_DATE),
        "oos": compute_metrics(df, OOS_START_DATE, None),
        "full": compute_metrics(df, TRAIN_START_DATE, None),
    }


def _aggregate_mc_metrics(path_splits: list[dict[str, dict[str, Any]]]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for split_k in ("train", "val", "oos", "full"):
        items = [ps[split_k] for ps in path_splits]
        cagrs = [float(x["cagr"]) for x in items]
        tots = [float(x["total_return"]) for x in items]
        dds = [float(x["max_drawdown"]) for x in items]
        sharpes = [float(x["sharpe"]) for x in items]
        calmars = [float(x["calmar"]) for x in items]
        tos = [float(x["annual_turnover"]) for x in items]
        tds = [float(x["trade_days"]) for x in items]
        cashs = [float(x["cash_ratio"]) for x in items]
        recs = [int(x["max_dd_recovery_days"]) for x in items if int(x["max_dd_recovery_days"]) >= 0]
        unrec_cnt = sum(1 for x in items if int(x["max_dd_recovery_days"]) < 0)
        out[split_k] = {
            "cagr_mean": round(float(np.mean(cagrs)), 6),
            "cagr_p50": round(float(np.median(cagrs)), 6),
            "cagr_p10": round(float(np.quantile(cagrs, 0.10)), 6),
            "cagr_p90": round(float(np.quantile(cagrs, 0.90)), 6),
            "total_return_p50": round(float(np.median(tots)), 6),
            "max_dd_mean": round(float(np.mean(dds)), 6),
            "max_dd_p50": round(float(np.median(dds)), 6),
            "max_dd_p10_worst": round(float(np.quantile(dds, 0.10)), 6),
            "sharpe_mean": round(float(np.mean(sharpes)), 4),
            "sharpe_p50": round(float(np.median(sharpes)), 4),
            "calmar_mean": round(float(np.mean(calmars)), 4),
            "calmar_p50": round(float(np.median(calmars)), 4),
            "turnover_mean": round(float(np.mean(tos)), 4),
            "trade_days_mean": round(float(np.mean(tds)), 1),
            "cash_ratio_mean": round(float(np.mean(cashs)), 4),
            "rec_days_p50": int(np.median(recs)) if recs else -1,
            "unrecovered_paths": int(unrec_cnt),
        }
    return out


def train_and_compare_monthly_v4(n_mc_paths: int = 100) -> dict[str, Any]:
    """Train monthly V4M on 5 month-end offsets (Train+Val), run 100-path MC, and compare vs daily V4."""
    ensure_dirs()
    panel = load_market_panel(use_cache=True)
    dates = panel["close"].index

    # Precompute shared RSRS, Vol20, RelPremium + per-(ma, mom) feature cache
    close_off = panel["close"][OFFENSIVE_CODES]
    rsrs_all = calc_rsrs_right_skew(
        panel["high"][OFFENSIVE_CODES + NT_PROXY_CODES].loc[:, ~pd.Index(OFFENSIVE_CODES + NT_PROXY_CODES).duplicated()],
        panel["low"][OFFENSIVE_CODES + NT_PROXY_CODES].loc[:, ~pd.Index(OFFENSIVE_CODES + NT_PROXY_CODES).duplicated()],
        reg_w=18,
        z_w=250,
    )
    vol20_all = calc_realized_vol(close_off, 20).fillna(0.20)
    rel_prem_all = calc_qdii_rel_premium(panel["premium"][OFFENSIVE_CODES], 60)

    feat_map: dict[tuple[int, int], dict[str, Any]] = {}
    for ma_w, mom_w in itertools.product([40, 50, 60, 90, 120], [20, 40, 60]):
        feat_map[(ma_w, mom_w)] = _precompute_v4_features(
            panel, ma_w, mom_w, rsrs_all, vol20_all, rel_prem_all
        )

    fixed_offsets = [-1, -2, -3, -4, -5]
    fixed_masks = {off: make_fixed_month_end_mask(dates, off) for off in fixed_offsets}

    # Compact parameter grid for V4M-Pure (48 combos)
    grid = [
        {
            "ma_window": ma_w,
            "mom_window": mom_w,
            "top_k": top_k,
            "rsrs_buy": rb,
            "rsrs_sell": -0.75,
            "target_vol": tv,
            "heavy_pos": 0.95,
            "min_exp": 0.35,
            "abs_max_prem": QDII_ABS_MAX_PREMIUM,
            "rel_excess_cap": QDII_REL_EXCESS_CAP,
        }
        for ma_w, mom_w, top_k, rb, tv in itertools.product(
            [40, 60, 90, 120], [20, 40, 60], [1, 2], [-0.30, 0.0], [0.16, 0.22]
        )
        if not (ma_w == 40 and mom_w == 60)  # keep focused & clean
    ][:48]

    records = []
    for p in grid:
        fc = feat_map[(p["ma_window"], p["mom_window"])]
        off_scores = []
        for off in fixed_offsets:
            w_df, t_mask, reg_s = generate_v4_monthly(
                panel, p, fixed_masks[off], emergency_stop=False, feat_cache=fc
            )
            df = backtest_sparse_rebal(panel, w_df, t_mask, reg_s, mode="close", start_date=TRAIN_START_DATE)
            sp = _eval_splits(df)
            s = 0.55 * _score_monthly(sp["train"]) + 0.45 * _score_monthly(sp["val"])
            off_scores.append(s)
        records.append({"params": p, "raw_score": float(np.mean(off_scores))})

    # Neighborhood robustness
    for r in records:
        p = r["params"]
        nb = [
            x["raw_score"]
            for x in records
            if x["params"]["top_k"] == p["top_k"]
            and abs(x["params"]["ma_window"] - p["ma_window"]) <= 30
            and abs(x["params"]["mom_window"] - p["mom_window"]) <= 20
        ]
        r["robust_score"] = 0.60 * r["raw_score"] + 0.40 * (float(np.mean(nb)) if nb else r["raw_score"])

    records.sort(key=lambda x: x["robust_score"], reverse=True)
    best_v4m_params = records[0]["params"]
    best_fc = feat_map[(best_v4m_params["ma_window"], best_v4m_params["mom_window"])]

    # Load daily V4 & Old-V4 params
    main_cfg = json.loads(BEST_STRATEGY_PATH.read_text(encoding="utf-8"))
    daily_v4_params = main_cfg["strategies"]["v4"]["params"]
    old_fc = feat_map[(int(daily_v4_params["ma_window"]), int(daily_v4_params["mom_window"]))]

    # Evaluate daily V4 & CSI 300 on exact same window
    v4_strat = run_strategy("v4", panel, daily_v4_params)
    v4_daily_close = run_backtest(panel, v4_strat, mode="close", start_date=TRAIN_START_DATE).daily_df
    v4_daily_open = run_backtest(panel, v4_strat, mode="next_open", start_date=TRAIN_START_DATE).daily_df
    v4_daily_metrics = {"close": _eval_splits(v4_daily_close), "next_open": _eval_splits(v4_daily_open)}

    csi_r = panel["close"]["sh510300"].pct_change().fillna(0.0).loc[TRAIN_START_DATE:]
    csi_r.iloc[0] = 0.0
    csi_df = pd.DataFrame(
        {"net_ret": csi_r, "turnover": 0.0, "exposure": 1.0, "off_exposure": 1.0, "regime": "BENCH", "nav": (1.0 + csi_r).cumprod()},
        index=csi_r.index,
    )
    csi_metrics = _eval_splits(csi_df)

    # Assert strict monthly trade count on Pure fixed offset -1
    w_chk, m_chk, r_chk = generate_v4_monthly(panel, best_v4m_params, fixed_masks[-1], emergency_stop=False, feat_cache=best_fc)
    df_chk = backtest_sparse_rebal(panel, w_chk, m_chk, r_chk, mode="close", start_date=TRAIN_START_DATE)
    n_months_full = len(set(str(d)[:7] for d in df_chk.index))
    pure_td = int(compute_metrics(df_chk)["trade_days"])
    assert pure_td <= n_months_full + 1, f"Unexpected non-monthly trades in V4M-Pure: {pure_td} > {n_months_full}"

    # Fixed-offset diagnostics (-1..-5) for V4M-Pure
    fixed_offset_evals: dict[str, Any] = {}
    for off in fixed_offsets:
        w_f, m_f, r_f = generate_v4_monthly(panel, best_v4m_params, fixed_masks[off], emergency_stop=False, feat_cache=best_fc)
        df_f = backtest_sparse_rebal(panel, w_f, m_f, r_f, mode="close", start_date=TRAIN_START_DATE)
        fixed_offset_evals[str(off)] = _eval_splits(df_f)

    # 100-Path Monte Carlo Random Month-End Simulation
    mc_masks = [make_random_month_end_mask(dates, window=5, seed=s) for s in range(n_mc_paths)]

    def _run_mc(params: dict[str, Any], fc: dict[str, Any], emerg: bool) -> dict[str, Any]:
        splits_c: list[dict[str, Any]] = []
        splits_o: list[dict[str, Any]] = []
        nav_mat = np.zeros((n_mc_paths, len(v4_daily_close.index)), dtype=np.float64)
        for idx_p, mask in enumerate(mc_masks):
            w_m, t_m, r_m = generate_v4_monthly(panel, params, mask, emergency_stop=emerg, feat_cache=fc)
            df_c = backtest_sparse_rebal(panel, w_m, t_m, r_m, mode="close", start_date=TRAIN_START_DATE)
            df_o = backtest_sparse_rebal(panel, w_m, t_m, r_m, mode="next_open", start_date=TRAIN_START_DATE)
            splits_c.append(_eval_splits(df_c))
            splits_o.append(_eval_splits(df_o))
            nav_mat[idx_p] = df_c["nav"].to_numpy()
        return {
            "close": _aggregate_mc_metrics(splits_c),
            "next_open": _aggregate_mc_metrics(splits_o),
            "nav_p10": np.quantile(nav_mat, 0.10, axis=0),
            "nav_p50": np.quantile(nav_mat, 0.50, axis=0),
            "nav_p90": np.quantile(nav_mat, 0.90, axis=0),
            "full_cagrs": [float(s["full"]["cagr"]) for s in splits_c],
            "oos_cagrs": [float(s["oos"]["cagr"]) for s in splits_c],
        }

    mc_pure = _run_mc(best_v4m_params, best_fc, emerg=False)
    mc_guard = _run_mc(best_v4m_params, best_fc, emerg=True)
    mc_old = _run_mc(daily_v4_params, old_fc, emerg=False)

    now_str = datetime.now(BJT).strftime("%Y-%m-%d %H:%M:%S")
    last_date = str(v4_daily_close.index[-1])

    def _strip_arrays(mc: dict[str, Any]) -> dict[str, Any]:
        return {"close": mc["close"], "next_open": mc["next_open"]}

    best_v4m_cfg = {
        "generated_at_bjt": now_str,
        "data_range": {"start": TRAIN_START_DATE, "end": last_date},
        "rebalance_rule": "每月最后5个交易日中随机抽取1个交易日调仓 (100条蒙特卡洛随机路径)",
        "best_v4m_params": best_v4m_params,
        "daily_v4_params": daily_v4_params,
        "v4m_pure_mc": _strip_arrays(mc_pure),
        "v4m_guard_mc": _strip_arrays(mc_guard),
        "old_v4_monthly_mc": _strip_arrays(mc_old),
        "v4m_fixed_offsets": fixed_offset_evals,
        "daily_v4": v4_daily_metrics,
        "csi300": csi_metrics,
    }
    BEST_V4M_PATH.write_text(json.dumps(best_v4m_cfg, ensure_ascii=False, indent=2), encoding="utf-8")

    results_payload = {
        "generated_at_bjt": now_str,
        "splits": main_cfg["splits"],
        "dates": [str(d) for d in v4_daily_close.index],
        "daily_v4_nav": [round(float(x), 5) for x in v4_daily_close["nav"]],
        "csi300_nav": [round(float(x), 5) for x in csi_df["nav"]],
        "v4m_pure_p10": [round(float(x), 5) for x in mc_pure["nav_p10"]],
        "v4m_pure_p50": [round(float(x), 5) for x in mc_pure["nav_p50"]],
        "v4m_pure_p90": [round(float(x), 5) for x in mc_pure["nav_p90"]],
        "v4m_guard_p50": [round(float(x), 5) for x in mc_guard["nav_p50"]],
        "old_v4_monthly_p50": [round(float(x), 5) for x in mc_old["nav_p50"]],
        "v4m_pure_full_cagrs": [round(x, 5) for x in mc_pure["full_cagrs"]],
        "v4m_pure_oos_cagrs": [round(x, 5) for x in mc_pure["oos_cagrs"]],
        "summary": best_v4m_cfg,
    }
    V4M_RESULTS_PATH.write_text(json.dumps(results_payload, ensure_ascii=False), encoding="utf-8")

    _write_monthly_report(best_v4m_cfg)
    return best_v4m_cfg


def _pct(v: float) -> str:
    return f"{v * 100:.2f}%"


def _write_monthly_report(cfg: dict[str, Any]) -> None:
    d_c = cfg["daily_v4"]["close"]
    d_o = cfg["daily_v4"]["next_open"]
    bm = cfg["csi300"]
    pm = cfg["v4m_pure_mc"]["close"]
    pm_o = cfg["v4m_pure_mc"]["next_open"]
    gm = cfg["v4m_guard_mc"]["close"]
    om = cfg["old_v4_monthly_mc"]["close"]

    def mc_row(label: str, s: dict[str, Any], split_k: str) -> str:
        x = s[split_k]
        rec = f"{x['rec_days_p50']}天" if x["rec_days_p50"] >= 0 else f"未收回({x['unrecovered_paths']}/100)"
        return (
            f"| {label} | {_pct(x['total_return_p50'])} | {_pct(x['cagr_p50'])} "
            f"({_pct(x['cagr_p10'])}~{_pct(x['cagr_p90'])}) | {_pct(x['max_dd_p50'])} | "
            f"{rec} | {x['sharpe_p50']:.2f} | {x['calmar_p50']:.2f} | {x['turnover_mean']:.1f}x | {x['trade_days_mean']:.0f}天 |"
        )

    def single_row(label: str, s: dict[str, Any], split_k: str) -> str:
        x = s[split_k]
        return (
            f"| {label} | {_pct(x['total_return'])} | {_pct(x['cagr'])} | {_pct(x['max_drawdown'])} | "
            f"{format_recovery_days(x)} | {x['sharpe']:.2f} | {x['calmar']:.2f} | "
            f"{x['annual_turnover']:.1f}x | {int(x['trade_days'])}天 |"
        )

    lines = [
        "# 多资产策略月末随机一天调仓（V4M）vs 每日尾盘策略（V4）对比报告",
        "",
        f"- **生成时间**：{cfg['generated_at_bjt']} (北京时间)",
        f"- **测试区间**：`{cfg['data_range']['start']} ~ {cfg['data_range']['end']}`",
        f"- **调仓规则**：{cfg['rebalance_rule']}",
        "- **注**：**最大回撤修复**仅作展示参考，不参与任何评分或训练。",
        "",
        "## 一、全区间对比（2017-06-01 ~ 2026-12-18）",
        "",
        "| 策略 | 累计收益(中位) | 年化收益 (P10~P90) | 最大回撤 | 最大回撤修复 | 夏普 | 卡玛 | 年化换手 | 交易次数 |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        single_row("当前日频最优 V4（每日检查）", d_c, "full"),
        mc_row("新训练 V4M-Pure（纯月末随机1天）", pm, "full"),
        mc_row("新训练 V4M-Guard（月末+极端破位止损）", gm, "full"),
        mc_row("原V4参数直接改月末随机（未重训对照）", om, "full"),
        single_row("沪深300基准", bm, "full"),
        "",
        "## 二、样本外 OOS 对比（2024-07-01 ~ 2026-12-18）",
        "",
        "| 策略 | OOS累计 | OOS年化 (P10~P90) | OOS回撤 | 最大回撤修复 | OOS夏普 | OOS卡玛 | 年化换手 | 交易次数 |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        single_row("当前日频最优 V4（尾盘成交）", d_c, "oos"),
        single_row("当前日频最优 V4（次日开盘）", d_o, "oos"),
        mc_row("新训练 V4M-Pure（尾盘成交）", pm, "oos"),
        mc_row("新训练 V4M-Pure（次日开盘）", pm_o, "oos"),
        mc_row("新训练 V4M-Guard（尾盘成交）", gm, "oos"),
        mc_row("原V4参数直接改月末随机（未重训对照）", om, "oos"),
        single_row("沪深300基准", bm, "oos"),
        "",
        "## 三、月末固定日稳健性检验（倒数第1~第5个交易日）",
        "",
        "| 月末偏移 | 全区间年化 | 全区间回撤 | 全区间卡玛 | OOS年化 | OOS回撤 | OOS卡玛 |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for off in ("-1", "-2", "-3", "-4", "-5"):
        f = cfg["v4m_fixed_offsets"][off]["full"]
        o = cfg["v4m_fixed_offsets"][off]["oos"]
        lines.append(
            f"| 倒数第 {abs(int(off))} 个交易日 | {_pct(f['cagr'])} | {_pct(f['max_drawdown'])} | {f['calmar']:.2f} | "
            f"{_pct(o['cagr'])} | {_pct(o['max_drawdown'])} | {o['calmar']:.2f} |"
        )

    lines += [
        "",
        "## 四、新训练月频 V4M 锁定参数 vs 原日频 V4 参数",
        "",
        "```json",
        json.dumps({"best_v4m_params": cfg["best_v4m_params"], "daily_v4_params": cfg["daily_v4_params"]}, ensure_ascii=False, indent=2),
        "```",
    ]
    V4M_REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
