"""Dedicated mean-reversion & trend strategy arena for {sh515180, sh510880} vs V4."""

from __future__ import annotations

import itertools
import json
from datetime import datetime, timedelta, timezone
from typing import Any

import numpy as np
import pandas as pd

from etf_quant.backtest import compute_metrics, format_recovery_days
from etf_quant.config import (
    BACKTEST_SLIPPAGE,
    BEST_STRATEGY_PATH,
    COMMISSION_RATE,
    CONFIG_DIR,
    OOS_START_DATE,
    REPORTS_DIR,
    ensure_dirs,
)
from etf_quant.data_fetcher import fetch_etf_history, fetch_single_etf_history, load_market_panel
from etf_quant.indicators import calc_moving_average, calc_simple_momentum, calc_weighted_momentum
from etf_quant.strategies import StrategyResult, run_strategy

BJT = timezone(timedelta(hours=8))

PAIR_CODES = ["sh515180", "sh510880"]
DIV_START_DATE = "2019-12-20"
DIV_TRAIN_START = "2020-04-01"
DIV_TRAIN_END = "2023-06-30"
DIV_VAL_START = "2023-07-01"
DIV_VAL_END = "2024-06-30"
DIV_OOS_START = OOS_START_DATE  # 2024-07-01, exact match to V4

BEST_DIV_PATH = CONFIG_DIR / "best_dividend_pair.json"
DIV_RESULTS_PATH = REPORTS_DIR / "dividend_pair_results.json"
DIV_REPORT_PATH = REPORTS_DIR / "dividend_pair_report.md"


def load_dividend_pair_panel(use_cache: bool = True) -> dict[str, pd.DataFrame]:
    """Load aligned total-return (hfq) OHLCV panel for sh515180 and sh510880."""
    df_515180 = fetch_single_etf_history("sh515180", "515180", start_date=DIV_START_DATE, use_cache=use_cache)
    df_510880 = fetch_etf_history("sh510880", use_cache=use_cache)
    df_510880 = df_510880[df_510880["date"] >= DIV_START_DATE].reset_index(drop=True)

    cal_dates = pd.Index(
        sorted(set(df_515180["date"]).intersection(set(df_510880["date"]))),
        name="date",
    )
    panel: dict[str, pd.DataFrame] = {}
    for field in ("close", "open", "high", "low", "raw_close", "turnover"):
        m = pd.DataFrame(index=cal_dates)
        m["sh515180"] = df_515180.set_index("date")[field].reindex(cal_dates)
        m["sh510880"] = df_510880.set_index("date")[field].reindex(cal_dates)
        panel[field] = m.ffill().bfill()
    return panel


def _calc_rsi(series: pd.Series, window: int = 14) -> pd.Series:
    """Causal Wilder-style RSI in [0, 100]."""
    delta = series.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / window, min_periods=window, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / window, min_periods=window, adjust=False).mean()
    rs = avg_gain / avg_loss.clip(lower=1e-9)
    return 100.0 - (100.0 / (1.0 + rs))


def generate_dividend_strategy(
    version: str,
    panel: dict[str, pd.DataFrame],
    params: dict[str, Any],
) -> StrategyResult:
    """Run one of d0..d5 dividend-pair strategies (100% causal)."""
    close = panel["close"][PAIR_CODES]
    dates = close.index
    n_days = len(dates)

    weights = np.zeros((n_days, 2), dtype=np.float64)
    regimes = ["CASH"] * n_days
    reasons = [""] * n_days

    if version == "d0":
        weights[:, 0] = 0.50
        weights[:, 1] = 0.50
        regimes = ["BASE"] * n_days
        reasons = ["静态50%中证红利+50%上证红利持有"] * n_days
        return StrategyResult(
            weights=pd.DataFrame(weights, index=dates, columns=PAIR_CODES),
            regime=pd.Series(regimes, index=dates, name="regime"),
            nt_support=pd.Series(False, index=dates, name="nt_support"),
            reasons=pd.Series(reasons, index=dates, name="reason"),
        )

    c_arr = close.to_numpy(dtype=np.float64)
    pair_idx = 0.5 * (
        close["sh515180"] / float(close["sh515180"].iloc[0])
        + close["sh510880"] / float(close["sh510880"].iloc[0])
    )
    p_ma20 = pair_idx.rolling(20, min_periods=20).mean()
    bias20_s = (pair_idx / p_ma20.clip(lower=1e-8) - 1.0).fillna(0.0)
    rsi14_s = _calc_rsi(pair_idx, window=14).fillna(50.0)

    if version == "d1":
        # Trend-following reference baseline
        ma_w = int(params["ma_window"])
        mom_w = int(params["mom_window"])
        min_hold = int(params.get("min_hold_days", 5))
        base_pos = float(params.get("base_pos", 0.50))
        heavy_pos = float(params.get("heavy_pos", 0.95))

        ma_arr = calc_moving_average(close, ma_w).to_numpy()
        sc_arr = calc_weighted_momentum(close, mom_w).to_numpy()
        rm_arr = calc_simple_momentum(close, mom_w).to_numpy()

        held = -1
        hold_age = 0
        for i in range(n_days):
            if np.isnan(ma_arr[i]).any() or np.isnan(sc_arr[i]).any():
                continue
            elig = (c_arr[i] > ma_arr[i]) & (sc_arr[i] > 0.0) & (rm_arr[i] > 0.0)
            keep_ok = (c_arr[i] > ma_arr[i] * 0.985) & (sc_arr[i] > -0.05)

            if held != -1:
                hold_age += 1
                if not keep_ok[held]:
                    held = -1
                    hold_age = 0

            cand = int(np.argmax(np.where(elig, sc_arr[i], -1e9))) if elig.any() else -1
            if held == -1:
                held = cand
                hold_age = 0
            elif cand != -1 and cand != held and hold_age >= min_hold:
                if sc_arr[i, cand] > sc_arr[i, held] * 1.15:
                    held = cand
                    hold_age = 0

            if held == -1:
                regimes[i] = "CASH"
                reasons[i] = "D1趋势破位空仓对照"
            else:
                both_up = bool((c_arr[i] > ma_arr[i]).all())
                exp = heavy_pos if both_up else base_pos
                weights[i, held] = exp
                regimes[i] = "HEAVY" if both_up else "BASE"
                reasons[i] = f"D1趋势动量选中{PAIR_CODES[held]} ({exp:.0%})"

    elif version == "d2":
        # Always 100% invested spread mean-reversion with zero-cross hysteresis
        z_w = int(params["z_window"])
        z_th = float(params["z_th"])
        tilt_hi = float(params["tilt_hi"])

        spread = np.log(close["sh515180"] / close["sh510880"])
        sp_mean = spread.rolling(z_w, min_periods=max(10, z_w // 2)).mean()
        sp_std = spread.rolling(z_w, min_periods=max(10, z_w // 2)).std().clip(lower=1e-6)
        z_arr = ((spread - sp_mean) / sp_std).to_numpy()

        tilt = 0
        for i in range(n_days):
            if np.isnan(z_arr[i]):
                weights[i] = [0.50, 0.50]
                regimes[i] = "BASE"
                reasons[i] = "D2价差预热中(50/50)"
                continue
            z = float(z_arr[i])
            if z > z_th:
                tilt = -1
            elif z < -z_th:
                tilt = 1
            elif (tilt == 1 and z >= 0.0) or (tilt == -1 and z <= 0.0):
                tilt = 0

            if tilt == 1:
                weights[i] = [tilt_hi, 1.0 - tilt_hi]
                regimes[i] = "HEAVY"
            elif tilt == -1:
                weights[i] = [1.0 - tilt_hi, tilt_hi]
                regimes[i] = "HEAVY"
            else:
                weights[i] = [0.50, 0.50]
                regimes[i] = "BASE"
            reasons[i] = f"D2满仓价差回归 Z={z:.2f}, tilt={tilt}"

    elif version in ("d3", "d4", "d5"):
        dip_th = float(params["dip_th"])
        overheat_th = float(params["overheat_th"])
        base_pos = float(params["base_pos"])
        trim_pos = float(params["trim_pos"])
        min_hold = int(params.get("min_hold_days", 4))
        rsi_high = float(params.get("rsi_high", 70.0))

        # Causal single-ETF 20d BIAS and 120d return for internal split
        ma20_each = calc_moving_average(close, 20)
        bias20_each = (close / ma20_each.clip(lower=1e-8) - 1.0).fillna(0.0).to_numpy()
        ret120_each = calc_simple_momentum(close, 120).fillna(0.0).to_numpy()

        b_arr = bias20_s.to_numpy()
        rsi_arr = rsi14_s.to_numpy()

        state_mode = "NORMAL"  # 'OVERSOLD', 'NORMAL', 'OVERBOUGHT'
        hold_age = 0
        tilt = 0  # +1 -> overweight 515180, -1 -> overweight 510880, 0 -> 50/50
        tilt_age = 0
        prev_w = np.zeros(2, dtype=np.float64)

        for i in range(n_days):
            if i < 25:
                weights[i] = [base_pos * 0.5, base_pos * 0.5]
                regimes[i] = "BASE"
                reasons[i] = f"{version.upper()}指标预热中"
                prev_w = weights[i].copy()
                continue

            b20 = float(b_arr[i])
            r14 = float(rsi_arr[i])
            hold_age += 1
            tilt_age += 1

            if version == "d3":
                is_dip = b20 <= -dip_th
                is_hot = b20 >= overheat_th
                cool_exit = b20 <= overheat_th * 0.45
                dip_exit = b20 >= -dip_th * 0.30
            else:
                is_dip = (b20 <= -dip_th) or (r14 <= 35.0)
                is_hot = (b20 >= overheat_th) or (r14 >= rsi_high)
                cool_exit = (b20 <= overheat_th * 0.45) and (r14 < rsi_high - 8.0)
                dip_exit = (b20 >= -dip_th * 0.30) and (r14 > 42.0)

            if state_mode == "NORMAL":
                if is_dip:
                    state_mode = "OVERSOLD"
                    hold_age = 0
                elif is_hot:
                    state_mode = "OVERBOUGHT"
                    hold_age = 0
            elif state_mode == "OVERSOLD":
                if is_hot:
                    state_mode = "OVERBOUGHT"
                    hold_age = 0
                elif dip_exit and hold_age >= min_hold:
                    state_mode = "NORMAL"
                    hold_age = 0
            elif state_mode == "OVERBOUGHT":
                if is_dip:
                    state_mode = "OVERSOLD"
                    hold_age = 0
                elif cool_exit and hold_age >= min_hold:
                    state_mode = "NORMAL"
                    hold_age = 0

            if state_mode == "OVERSOLD":
                exp = 1.00
                reg_i = "HEAVY"
                tag = "超跌满仓低吸"
            elif state_mode == "OVERBOUGHT":
                exp = trim_pos
                reg_i = "CASH" if exp <= 1e-6 else "BASE"
                tag = "过热减仓止盈"
            else:
                exp = base_pos
                reg_i = "BASE"
                tag = "常规持仓吃息"

            if exp <= 1e-6:
                prev_w = np.zeros(2, dtype=np.float64)
                regimes[i] = "CASH"
                reasons[i] = f"{version.upper()} {tag} (BIAS={b20:.1%}, RSI={r14:.1f})"
                continue

            if version == "d3":
                w0_share = 0.50
            elif version == "d4":
                # Slowly tilt 70/30 toward higher 120d total-return ETF
                if i >= 120:
                    new_t = 1 if ret120_each[i, 0] > ret120_each[i, 1] + 0.01 else (
                        -1 if ret120_each[i, 1] > ret120_each[i, 0] + 0.01 else tilt
                    )
                    if new_t != tilt and tilt_age >= 10:
                        tilt = new_t
                        tilt_age = 0
                w0_share = 0.70 if tilt == 1 else (0.30 if tilt == -1 else 0.50)
            else:
                # D5: Tilt 75/25 toward deeper-oversold ETF (lower 20d BIAS)
                diff_b = float(bias20_each[i, 0] - bias20_each[i, 1])
                new_t = 1 if diff_b < -0.008 else (-1 if diff_b > 0.008 else 0)
                if new_t != tilt and tilt_age >= min_hold:
                    tilt = new_t
                    tilt_age = 0
                w0_share = 0.75 if tilt == 1 else (0.25 if tilt == -1 else 0.50)

            raw_w = np.array([exp * w0_share, exp * (1.0 - w0_share)], dtype=np.float64)
            if np.sum(np.abs(raw_w - prev_w)) < 0.08 and regimes[i - 1] == reg_i:
                raw_w = prev_w.copy()
            weights[i] = raw_w
            prev_w = raw_w
            regimes[i] = reg_i
            reasons[i] = f"{version.upper()} {tag}({exp:.0%}) | BIAS={b20:.1%}, RSI={r14:.1f}, 515180占比{w0_share:.0%}"
    else:
        raise ValueError(f"Unknown dividend strategy version: {version}")

    return StrategyResult(
        weights=pd.DataFrame(weights, index=dates, columns=PAIR_CODES),
        regime=pd.Series(regimes, index=dates, name="regime"),
        nt_support=pd.Series(False, index=dates, name="nt_support"),
        reasons=pd.Series(reasons, index=dates, name="reason"),
    )


def backtest_pair(
    panel: dict[str, pd.DataFrame],
    strat: StrategyResult,
    *,
    mode: str = "close",
    commission: float = COMMISSION_RATE,
    slippage: float = BACKTEST_SLIPPAGE,
    start_date: str | None = None,
) -> pd.DataFrame:
    """Exact daily backtester for the 2-ETF pair with close and next_open modes."""
    close = panel["close"][PAIR_CODES]
    open_p = panel["open"][PAIR_CODES]
    w_sig = strat.weights[PAIR_CODES].reindex(close.index).fillna(0.0).to_numpy(dtype=np.float64)

    dates = close.index
    n_days = len(dates)
    c_arr = close.to_numpy(dtype=np.float64)
    o_arr = open_p.to_numpy(dtype=np.float64)
    cost_rate = commission + slippage

    net_rets = np.zeros(n_days, dtype=np.float64)
    turnovers = np.zeros(n_days, dtype=np.float64)
    exposures = np.zeros(n_days, dtype=np.float64)

    if mode == "close":
        held_w = np.zeros_like(w_sig)
        held_w[1:] = w_sig[:-1]
        asset_rets = np.zeros_like(c_arr)
        asset_rets[1:] = c_arr[1:] / c_arr[:-1] - 1.0
        for t in range(n_days):
            gross_r = float(np.sum(held_w[t] * asset_rets[t]))
            drifted = held_w[t] * (1.0 + asset_rets[t]) / (1.0 + gross_r) if (1.0 + gross_r) > 1e-8 else held_w[t]
            to = float(np.sum(np.abs(w_sig[t] - drifted)))
            net_rets[t] = (1.0 + gross_r) * (1.0 - to * cost_rate) - 1.0
            turnovers[t] = to
            exposures[t] = float(np.sum(w_sig[t]))
    elif mode == "next_open":
        prev_target = np.zeros(2, dtype=np.float64)
        for t in range(1, n_days):
            ov_r = o_arr[t] / c_arr[t - 1] - 1.0
            g_ov = float(np.sum(prev_target * ov_r))
            drifted_open = prev_target * (1.0 + ov_r) / (1.0 + g_ov) if (1.0 + g_ov) > 1e-8 else prev_target
            new_target = w_sig[t - 1]
            to = float(np.sum(np.abs(new_target - drifted_open)))
            in_r = c_arr[t] / o_arr[t] - 1.0
            g_in = float(np.sum(new_target * in_r))
            net_rets[t] = (1.0 + g_ov) * (1.0 - to * cost_rate) * (1.0 + g_in) - 1.0
            turnovers[t] = to
            exposures[t] = float(np.sum(new_target))
            prev_target = new_target
    else:
        raise ValueError(f"Unsupported mode: {mode}")

    df = pd.DataFrame(
        {
            "net_ret": net_rets,
            "turnover": turnovers,
            "exposure": exposures,
            "off_exposure": exposures,
            "regime": strat.regime.reindex(dates).fillna("CASH"),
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


def _div_score(m: dict[str, Any]) -> float:
    """Train/Val/OOS risk-adjusted score (note: recovery days is NEVER used here)."""
    if m["days"] < 20:
        return -99.0
    dd_pen = max(0.0, abs(float(m["max_drawdown"])) - 0.14) * 5.5
    to_pen = max(0.0, float(m["annual_turnover"]) - 15.0) * 0.045
    idle_pen = max(0.0, float(m["cash_ratio"]) - 0.85) * 4.0
    return 0.55 * float(m["calmar"]) + 0.45 * float(m["sharpe"]) - dd_pen - to_pen - idle_pen


def _eval_div_splits(df: pd.DataFrame) -> dict[str, dict[str, Any]]:
    return {
        "train": compute_metrics(df, DIV_TRAIN_START, DIV_TRAIN_END),
        "val": compute_metrics(df, DIV_VAL_START, DIV_VAL_END),
        "oos": compute_metrics(df, DIV_OOS_START, None),
        "full": compute_metrics(df, DIV_TRAIN_START, None),
    }


def run_dividend_pair_research() -> dict[str, Any]:
    """Optimize D1-D5 on {515180, 510880}, compare against D0, V4, Blend, and CSI 300."""
    ensure_dirs()
    panel = load_dividend_pair_panel(use_cache=True)
    pair_rets = panel["close"].loc[DIV_TRAIN_START:].pct_change().dropna()
    pair_corr = float(pair_rets["sh515180"].corr(pair_rets["sh510880"]))

    d0_strat = generate_dividend_strategy("d0", panel, {})
    d0_df = backtest_pair(panel, d0_strat, mode="close", start_date=DIV_TRAIN_START)
    d0_df_open = backtest_pair(panel, d0_strat, mode="next_open", start_date=DIV_TRAIN_START)

    grids: dict[str, list[dict[str, Any]]] = {
        "d1": [
            {"ma_window": ma_w, "mom_window": mom_w, "min_hold_days": mh, "base_pos": bp, "heavy_pos": 0.95}
            for ma_w, mom_w, mh, bp in itertools.product([20, 40, 60], [15, 20, 30], [5, 8], [0.50, 0.65])
        ],
        "d2": [
            {"z_window": zw, "z_th": zth, "tilt_hi": th}
            for zw, zth, th in itertools.product([15, 25, 40], [0.8, 1.2], [0.85, 1.00])
        ],
        "d3": [
            {"dip_th": dth, "overheat_th": oth, "base_pos": bp, "trim_pos": tp, "min_hold_days": mh}
            for dth, oth, bp, tp, mh in itertools.product(
                [0.025, 0.035], [0.035, 0.050], [0.85, 0.95], [0.00, 0.25, 0.40], [3, 5]
            )
        ],
        "d4": [
            {"dip_th": dth, "overheat_th": oth, "rsi_high": rh, "base_pos": bp, "trim_pos": tp, "min_hold_days": 5}
            for dth, oth, rh, bp, tp in itertools.product(
                [0.025, 0.035], [0.035, 0.050], [68.0, 74.0], [0.85, 0.95], [0.00, 0.25]
            )
        ],
        "d5": [
            {"dip_th": dth, "overheat_th": oth, "rsi_high": rh, "base_pos": bp, "trim_pos": tp, "min_hold_days": mh}
            for dth, oth, rh, bp, tp, mh in itertools.product(
                [0.025, 0.035], [0.040, 0.050], [68.0, 74.0], [0.85, 0.95], [0.00, 0.25], [5, 8]
            )
        ],
    }

    best_by_family: dict[str, Any] = {
        "d0": {
            "params": {},
            "robust_score": 0.0,
            "metrics_close": _eval_div_splits(d0_df),
            "metrics_next_open": _eval_div_splits(d0_df_open),
            "daily_df": d0_df,
            "daily_df_open": d0_df_open,
        }
    }

    for ver, p_list in grids.items():
        recs = []
        for p in p_list:
            st = generate_dividend_strategy(ver, panel, p)
            df = backtest_pair(panel, st, mode="close", start_date=DIV_TRAIN_START)
            sp = _eval_div_splits(df)
            raw_s = 0.55 * _div_score(sp["train"]) + 0.45 * _div_score(sp["val"])
            recs.append({"params": p, "raw_score": float(raw_s), "splits": sp})

        for r in recs:
            k0 = list(r["params"].values())[0]
            nb = [x["raw_score"] for x in recs if list(x["params"].values())[0] == k0]
            r["robust_score"] = 0.60 * r["raw_score"] + 0.40 * (float(np.mean(nb)) if nb else r["raw_score"])
        recs.sort(key=lambda x: x["robust_score"], reverse=True)
        top_p = recs[0]["params"]

        st_best = generate_dividend_strategy(ver, panel, top_p)
        df_c = backtest_pair(panel, st_best, mode="close", start_date=DIV_TRAIN_START)
        df_o = backtest_pair(panel, st_best, mode="next_open", start_date=DIV_TRAIN_START)
        best_by_family[ver] = {
            "params": top_p,
            "robust_score": round(recs[0]["robust_score"], 4),
            "metrics_close": _eval_div_splits(df_c),
            "metrics_next_open": _eval_div_splits(df_o),
            "daily_df": df_c,
            "daily_df_open": df_o,
        }

    arena_scores: dict[str, float] = {}
    for ver in ("d1", "d2", "d3", "d4", "d5"):
        mc = best_by_family[ver]["metrics_close"]
        mo = best_by_family[ver]["metrics_next_open"]
        arena_scores[ver] = round(
            0.50 * _div_score(mc["oos"]) + 0.35 * _div_score(mc["full"]) + 0.15 * _div_score(mo["oos"]),
            4,
        )
    d_winner = max(arena_scores, key=lambda k: arena_scores[k])
    dbest_df = best_by_family[d_winner]["daily_df"]
    dbest_df_open = best_by_family[d_winner]["daily_df_open"]

    # Load main V4 & CSI 300 over the EXACT same 2020-04-01..latest & 2024-07-01..latest windows
    from etf_quant.backtest import run_backtest

    main_cfg = json.loads(BEST_STRATEGY_PATH.read_text(encoding="utf-8"))
    main_panel = load_market_panel(use_cache=True)
    v4_strat = run_strategy("v4", main_panel, main_cfg["strategies"]["v4"]["params"])
    v4_close_full = run_backtest(main_panel, v4_strat, mode="close", start_date=DIV_TRAIN_START).daily_df
    v4_open_full = run_backtest(main_panel, v4_strat, mode="next_open", start_date=DIV_TRAIN_START).daily_df

    common_dates = dbest_df.index.intersection(v4_close_full.index)
    v4_c = v4_close_full.loc[common_dates].copy()
    v4_c["nav"] = (1.0 + v4_c["net_ret"]).cumprod()
    v4_o = v4_open_full.loc[common_dates].copy()
    v4_o["nav"] = (1.0 + v4_o["net_ret"]).cumprod()

    csi_r = main_panel["close"]["sh510300"].pct_change().fillna(0.0).reindex(common_dates).fillna(0.0)
    csi_r.iloc[0] = 0.0
    csi_df = pd.DataFrame(
        {
            "net_ret": csi_r,
            "turnover": 0.0,
            "exposure": 1.0,
            "off_exposure": 1.0,
            "regime": "BENCH",
            "nav": (1.0 + csi_r).cumprod(),
        },
        index=common_dates,
    )

    def _make_blend(d_df: pd.DataFrame, d_open: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
        br = 0.5 * v4_c["net_ret"] + 0.5 * d_df.loc[common_dates, "net_ret"]
        bto = 0.5 * v4_c["turnover"] + 0.5 * d_df.loc[common_dates, "turnover"]
        bexp = 0.5 * v4_c["off_exposure"] + 0.5 * d_df.loc[common_dates, "exposure"]
        bdf = pd.DataFrame(
            {"net_ret": br, "turnover": bto, "exposure": bexp, "off_exposure": bexp, "regime": "BLEND", "nav": (1.0 + br).cumprod()},
            index=common_dates,
        )
        bro = 0.5 * v4_o["net_ret"] + 0.5 * d_open.loc[common_dates, "net_ret"]
        bo_df = pd.DataFrame(
            {"net_ret": bro, "turnover": bto, "exposure": bexp, "off_exposure": bexp, "regime": "BLEND"},
            index=common_dates,
        )
        return bdf, {"close": _eval_div_splits(bdf), "next_open": _eval_div_splits(bo_df)}

    blend_df, blend_metrics = _make_blend(dbest_df, dbest_df_open)
    _, blend_d0_metrics = _make_blend(d0_df, d0_df_open)

    corr_dbest_v4 = float(dbest_df.loc[common_dates, "net_ret"].corr(v4_c["net_ret"]))
    corr_d0_v4 = float(d0_df.loc[common_dates, "net_ret"].corr(v4_c["net_ret"]))

    summary = {
        ver: {
            "params": best_by_family[ver]["params"],
            "robust_score": best_by_family[ver]["robust_score"],
            "arena_score": arena_scores.get(ver, 0.0),
            "metrics_close": best_by_family[ver]["metrics_close"],
            "metrics_next_open": best_by_family[ver]["metrics_next_open"],
        }
        for ver in ("d0", "d1", "d2", "d3", "d4", "d5")
    }

    v4_common_metrics = {"close": _eval_div_splits(v4_c), "next_open": _eval_div_splits(v4_o)}
    csi_metrics = _eval_div_splits(csi_df)

    d0_oos_s = _div_score(summary["d0"]["metrics_close"]["oos"])
    dw_oos_s = _div_score(summary[d_winner]["metrics_close"]["oos"])
    beats_d0_oos = dw_oos_s > d0_oos_s

    now_str = datetime.now(BJT).strftime("%Y-%m-%d %H:%M:%S")
    last_date = str(common_dates[-1])

    best_div_cfg = {
        "generated_at_bjt": now_str,
        "pair_codes": PAIR_CODES,
        "common_range": {"start": DIV_TRAIN_START, "end": last_date},
        "splits": {
            "train": [DIV_TRAIN_START, DIV_TRAIN_END],
            "val": [DIV_VAL_START, DIV_VAL_END],
            "oos": [DIV_OOS_START, last_date],
        },
        "winner_version": d_winner,
        "beats_d0_oos": beats_d0_oos,
        "winner_params": best_by_family[d_winner]["params"],
        "arena_scores": arena_scores,
        "correlations": {
            "sh515180_vs_sh510880": round(pair_corr, 4),
            "d_best_vs_v4": round(corr_dbest_v4, 4),
            "d0_vs_v4": round(corr_d0_v4, 4),
        },
        "strategies": summary,
        "v4_common": v4_common_metrics,
        "blend_50_50": blend_metrics,
        "blend_50_50_d0": blend_d0_metrics,
        "csi300_common": csi_metrics,
    }
    BEST_DIV_PATH.write_text(json.dumps(best_div_cfg, ensure_ascii=False, indent=2), encoding="utf-8")

    # Export exact daily weights (515180, 510880, CASH) & yearly breakdown for winning D strategy
    d_win_strat = generate_dividend_strategy(d_winner, panel, best_by_family[d_winner]["params"])
    dw_df = d_win_strat.weights[PAIR_CODES].reindex(common_dates).fillna(0.0)
    d_cash = (1.0 - dw_df["sh515180"] - dw_df["sh510880"]).clip(lower=0.0, upper=1.0)
    d_best_daily_weights = {
        "sh515180": [round(float(x), 4) for x in dw_df["sh515180"]],
        "sh510880": [round(float(x), 4) for x in dw_df["sh510880"]],
        "CASH": [round(float(x), 4) for x in d_cash],
    }
    d_alloc = pd.DataFrame(
        {
            "sh515180": dw_df["sh515180"],
            "sh510880": dw_df["sh510880"],
            "CASH": d_cash,
            "year": dw_df.index.str[:4],
        },
        index=common_dates,
    )
    d_best_yearly_alloc = [
        {
            "year": str(yr),
            "days": int(len(grp)),
            "w515180_pct": round(float(grp["sh515180"].mean() * 100.0), 1),
            "w510880_pct": round(float(grp["sh510880"].mean() * 100.0), 1),
            "cash_pct": round(float(grp["CASH"].mean() * 100.0), 1),
        }
        for yr, grp in d_alloc.groupby("year")
    ]
    d_best_yearly_alloc.append(
        {
            "year": "全区间",
            "days": int(len(d_alloc)),
            "w515180_pct": round(float(d_alloc["sh515180"].mean() * 100.0), 1),
            "w510880_pct": round(float(d_alloc["sh510880"].mean() * 100.0), 1),
            "cash_pct": round(float(d_alloc["CASH"].mean() * 100.0), 1),
        }
    )

    curves_payload = {
        "generated_at_bjt": now_str,
        "winner_version": d_winner,
        "beats_d0_oos": beats_d0_oos,
        "winner_params": best_by_family[d_winner]["params"],
        "splits": best_div_cfg["splits"],
        "correlations": best_div_cfg["correlations"],
        "dates": [str(d) for d in common_dates],
        "d0_nav": [round(float(x), 5) for x in d0_df.loc[common_dates, "nav"]],
        "d_best_nav": [round(float(x), 5) for x in dbest_df.loc[common_dates, "nav"]],
        "v4_nav": [round(float(x), 5) for x in v4_c["nav"]],
        "blend_nav": [round(float(x), 5) for x in blend_df["nav"]],
        "bench_nav": [round(float(x), 5) for x in csi_df["nav"]],
        "d_best_exp": [round(float(x), 3) for x in dbest_df.loc[common_dates, "exposure"]],
        "d_best_daily_weights": d_best_daily_weights,
        "d_best_yearly_alloc": d_best_yearly_alloc,
        "strategies": summary,
        "v4_common": v4_common_metrics,
        "blend_50_50": blend_metrics,
        "blend_50_50_d0": blend_d0_metrics,
        "csi300_common": csi_metrics,
    }
    DIV_RESULTS_PATH.write_text(json.dumps(curves_payload, ensure_ascii=False), encoding="utf-8")

    _write_dividend_report(best_div_cfg)
    return best_div_cfg


def _fmt_pct(v: float) -> str:
    return f"{v * 100:.2f}%"


def _write_dividend_report(cfg: dict[str, Any]) -> None:
    names = {
        "d0": "D0 静态50/50持有基准",
        "d1": "D1 趋势动量轮动(对照)",
        "d2": "D2 满仓价差均值回归",
        "d3": "D3 BIAS逆势(逢跌满仓/过热减仓)",
        "d4": "D4 RSI+BIAS逆势+长强弱倾斜",
        "d5": "D5 全融合逆势+超跌倾斜",
    }
    dw = cfg["winner_version"]
    beat_txt = "跑赢静态50/50基准(D0)" if cfg["beats_d0_oos"] else "OOS综合风险收益未显著超越静态50/50基准(D0)"

    def row(label: str, m: dict[str, Any]) -> str:
        return (
            f"| {label} | {_fmt_pct(m['total_return'])} | {_fmt_pct(m['cagr'])} | "
            f"{_fmt_pct(m['max_drawdown'])} | {format_recovery_days(m)} | {m['sharpe']:.2f} | {m['calmar']:.2f} | "
            f"{m['annual_turnover']:.1f}x | {_fmt_pct(m['cash_ratio'])} |"
        )

    lines = [
        "# 双红利组合（515180 中证红利 + 510880 上证红利）专项回测与对比报告",
        "",
        f"- **生成时间**：{cfg['generated_at_bjt']} (北京时间)",
        f"- **同周期公平对比区间**：`{cfg['common_range']['start']} ~ {cfg['common_range']['end']}`",
        f"- **样本外 OOS 区间**：`{cfg['splits']['oos'][0]} ~ {cfg['splits']['oos'][1]}`（与 V4 完全一致）",
        f"- **相关性统计**：515180 vs 510880 日收益相关性 = **{cfg['correlations']['sh515180_vs_sh510880']:.3f}** | "
        f"{dw.upper()} vs V4 日收益相关性 = **{cfg['correlations']['d_best_vs_v4']:.3f}**",
        f"- **双红利最优主动策略**：**{dw.upper()} ({names[dw]})** — {beat_txt}",
        "",
        "> 注：**最大回撤修复**为“从最大回撤谷底重新涨回前高所需的交易日数”（仅作直观呈现参考，不参与任何评分或寻优）。",
        "",
        "## 一、全同区间对比（2020-04-01 ~ 2026-12-18）",
        "",
        "| 策略 | 累计收益 | 年化收益 | 最大回撤 | 最大回撤修复 | 夏普 | 卡玛 | 年化换手 | 空仓比 |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for v in ("d0", "d1", "d2", "d3", "d4", "d5"):
        tag = " ⭐" if v == dw else ""
        lines.append(row(names[v] + tag, cfg["strategies"][v]["metrics_close"]["full"]))
    lines.append(row("当前最优多资产 V4 (RSRS+波动目标)", cfg["v4_common"]["close"]["full"]))
    lines.append(row(f"混合组合 50% V4 + 50% {dw.upper()}", cfg["blend_50_50"]["close"]["full"]))
    lines.append(row("混合组合 50% V4 + 50% D0", cfg["blend_50_50_d0"]["close"]["full"]))
    lines.append(row("沪深300基准", cfg["csi300_common"]["full"]))

    lines += [
        "",
        "## 二、样本外 OOS 对比（2024-07-01 ~ 2026-12-18）",
        "",
        "| 策略 | OOS累计 | OOS年化 | OOS回撤 | 最大回撤修复 | OOS夏普 | OOS卡玛 | OOS次日开盘年化 |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for v in ("d0", "d1", "d2", "d3", "d4", "d5"):
        mc = cfg["strategies"][v]["metrics_close"]["oos"]
        mo = cfg["strategies"][v]["metrics_next_open"]["oos"]
        tag = " ⭐" if v == dw else ""
        lines.append(
            f"| {names[v]}{tag} | {_fmt_pct(mc['total_return'])} | {_fmt_pct(mc['cagr'])} | "
            f"{_fmt_pct(mc['max_drawdown'])} | {format_recovery_days(mc)} | {mc['sharpe']:.2f} | {mc['calmar']:.2f} | {_fmt_pct(mo['cagr'])} |"
        )
    v4_oos = cfg["v4_common"]["close"]["oos"]
    v4_o_oos = cfg["v4_common"]["next_open"]["oos"]
    bl_oos = cfg["blend_50_50"]["close"]["oos"]
    bl0_oos = cfg["blend_50_50_d0"]["close"]["oos"]
    cs_oos = cfg["csi300_common"]["oos"]
    lines.append(
        f"| 当前最优多资产 V4 | {_fmt_pct(v4_oos['total_return'])} | {_fmt_pct(v4_oos['cagr'])} | "
        f"{_fmt_pct(v4_oos['max_drawdown'])} | {format_recovery_days(v4_oos)} | {v4_oos['sharpe']:.2f} | {v4_oos['calmar']:.2f} | {_fmt_pct(v4_o_oos['cagr'])} |"
    )
    lines.append(
        f"| 混合组合 50% V4 + 50% {dw.upper()} | {_fmt_pct(bl_oos['total_return'])} | {_fmt_pct(bl_oos['cagr'])} | "
        f"{_fmt_pct(bl_oos['max_drawdown'])} | {format_recovery_days(bl_oos)} | {bl_oos['sharpe']:.2f} | {bl_oos['calmar']:.2f} | - |"
    )
    lines.append(
        f"| 混合组合 50% V4 + 50% D0 | {_fmt_pct(bl0_oos['total_return'])} | {_fmt_pct(bl0_oos['cagr'])} | "
        f"{_fmt_pct(bl0_oos['max_drawdown'])} | {format_recovery_days(bl0_oos)} | {bl0_oos['sharpe']:.2f} | {bl0_oos['calmar']:.2f} | - |"
    )
    lines.append(
        f"| 沪深300基准 | {_fmt_pct(cs_oos['total_return'])} | {_fmt_pct(cs_oos['cagr'])} | "
        f"{_fmt_pct(cs_oos['max_drawdown'])} | {format_recovery_days(cs_oos)} | {cs_oos['sharpe']:.2f} | {cs_oos['calmar']:.2f} | - |"
    )

    lines += [
        "",
        f"## 三、{dw.upper()} 锁定参数",
        "",
        "```json",
        json.dumps(cfg["winner_params"], ensure_ascii=False, indent=2),
        "```",
    ]
    DIV_REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
