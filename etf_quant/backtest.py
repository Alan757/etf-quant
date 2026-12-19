"""Exact daily backtester supporting close and next-open stress-test execution."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from etf_quant.config import (
    BACKTEST_SLIPPAGE,
    COMMISSION_RATE,
    OFFENSIVE_CODES,
    OOS_START_DATE,
    TRADABLE_CODES,
    TRAIN_START_DATE,
)
from etf_quant.strategies import StrategyResult


@dataclass
class BacktestOutput:
    daily_df: pd.DataFrame
    metrics: dict[str, float]


def format_op_freq(m: dict[str, Any]) -> str:
    """Format average trading days between deliberate weight changes."""
    ops = int(m.get("op_count", 0))
    if ops <= 0:
        return "不操作"
    return f"{float(m.get('avg_days_per_op', 0.0)):.1f}天"


def format_recovery_days(m: dict[str, float | bool]) -> str:
    """Format max-drawdown recovery days for display."""
    rec = int(m.get("max_dd_recovery_days", 0))
    if rec == 0:
        return "0天"
    if bool(m.get("max_dd_recovered", rec > 0)) and rec > 0:
        return f"{rec}天"
    elapsed = int(m.get("max_dd_elapsed_days", 0))
    return f"未收回(已{elapsed}天)"


def compute_metrics(
    daily_df: pd.DataFrame,
    start_date: str | None = None,
    end_date: str | None = None,
) -> dict[str, float | bool]:
    """Compute risk-adjusted performance metrics over an arbitrary date window."""
    sub = daily_df
    if start_date:
        sub = sub[sub.index >= start_date]
    if end_date:
        sub = sub[sub.index <= end_date]
    if len(sub) < 2:
        return {
            "days": float(len(sub)),
            "total_return": 0.0,
            "cagr": 0.0,
            "max_drawdown": 0.0,
            "max_dd_recovery_days": 0,
            "max_dd_recovered": True,
            "max_dd_elapsed_days": 0,
            "sharpe": 0.0,
            "calmar": 0.0,
            "annual_vol": 0.0,
            "annual_turnover": 0.0,
            "win_rate_daily": 0.0,
            "cash_ratio": 1.0,
            "heavy_ratio": 0.0,
            "trade_days": 0.0,
            "op_count": 0,
            "avg_days_per_op": 0.0,
        }

    rets = sub["net_ret"].to_numpy(dtype=np.float64)
    nav = np.cumprod(1.0 + rets)
    total_return = float(nav[-1] - 1.0)
    n_days = len(rets)
    cagr = float((nav[-1]) ** (252.0 / n_days) - 1.0) if nav[-1] > 0 else -1.0

    peak = np.maximum.accumulate(np.insert(nav, 0, 1.0))[1:]
    dd = nav / peak - 1.0
    trough_idx = int(np.argmin(dd))
    max_dd = float(dd[trough_idx])
    peak_val = float(peak[trough_idx])
    if max_dd >= -1e-9:
        rec_days = 0
        recovered = True
        elapsed_days = 0
    else:
        rec_hits = np.where(nav[trough_idx + 1 :] >= peak_val - 1e-12)[0]
        if len(rec_hits) > 0:
            rec_days = int(rec_hits[0] + 1)
            recovered = True
            elapsed_days = rec_days
        else:
            rec_days = -1
            recovered = False
            elapsed_days = int((n_days - 1) - trough_idx)

    std = float(np.std(rets, ddof=1)) if n_days > 1 else 0.0
    sharpe = float((np.mean(rets) / std) * np.sqrt(252.0)) if std > 1e-12 else 0.0
    annual_vol = float(std * np.sqrt(252.0))
    calmar = float(cagr / abs(max_dd)) if abs(max_dd) > 1e-6 else (10.0 if cagr > 0 else 0.0)

    turnover = sub["turnover"].to_numpy(dtype=np.float64)
    annual_turnover = float(np.mean(turnover) * 252.0)
    active_rets = rets[sub["off_exposure"].to_numpy() > 0.01]
    win_rate = float(np.mean(active_rets > 0)) if len(active_rets) > 0 else 0.0
    if "rebalance_event" in sub.columns:
        op_count = int(sub["rebalance_event"].astype(bool).sum())
    else:
        op_count = int((turnover > 0.05).sum())
    avg_days_per_op = round(float(n_days) / op_count, 1) if op_count > 0 else 0.0

    return {
        "days": float(n_days),
        "total_return": round(total_return, 6),
        "cagr": round(cagr, 6),
        "max_drawdown": round(max_dd, 6),
        "max_dd_recovery_days": rec_days,
        "max_dd_recovered": recovered,
        "max_dd_elapsed_days": elapsed_days,
        "sharpe": round(sharpe, 4),
        "calmar": round(calmar, 4),
        "annual_vol": round(annual_vol, 6),
        "annual_turnover": round(annual_turnover, 4),
        "win_rate_daily": round(win_rate, 4),
        "cash_ratio": round(float(sub["regime"].isin(["CASH", "BOND"]).mean()), 4),
        "heavy_ratio": round(float((sub["regime"] == "HEAVY").mean()), 4),
        "trade_days": float((turnover > 1e-4).sum()),
        "op_count": op_count,
        "avg_days_per_op": avg_days_per_op,
    }


def run_backtest(
    panel: dict[str, pd.DataFrame],
    strat: StrategyResult,
    *,
    mode: str = "close",
    commission: float = COMMISSION_RATE,
    slippage: float = BACKTEST_SLIPPAGE,
    start_date: str | None = None,
    end_date: str | None = None,
) -> BacktestOutput:
    """Run causal daily backtest over TRADABLE_CODES (offensive + defensive bond)."""
    close = panel["close"][TRADABLE_CODES]
    open_p = panel["open"][TRADABLE_CODES]
    target_w = strat.weights[TRADABLE_CODES].reindex(close.index).fillna(0.0)

    dates = close.index
    n_days = len(dates)
    c_arr = close.to_numpy(dtype=np.float64)
    o_arr = open_p.to_numpy(dtype=np.float64)
    w_sig = target_w.to_numpy(dtype=np.float64)
    cost_rate = commission + slippage
    off_n = len(OFFENSIVE_CODES)

    net_rets = np.zeros(n_days, dtype=np.float64)
    turnovers = np.zeros(n_days, dtype=np.float64)
    exposures = np.zeros(n_days, dtype=np.float64)
    off_exposures = np.zeros(n_days, dtype=np.float64)
    rebal_evt = np.zeros(n_days, dtype=bool)

    if mode == "close":
        held_w = np.zeros_like(w_sig)
        held_w[1:] = w_sig[:-1]
        asset_rets = np.zeros_like(c_arr)
        asset_rets[1:] = c_arr[1:] / c_arr[:-1] - 1.0

        for t in range(n_days):
            gross_r = float(np.sum(held_w[t] * asset_rets[t]))
            if 1.0 + gross_r > 1e-8:
                drifted = held_w[t] * (1.0 + asset_rets[t]) / (1.0 + gross_r)
            else:
                drifted = held_w[t]
            to = float(np.sum(np.abs(w_sig[t] - drifted)))
            cost = to * cost_rate
            net_rets[t] = (1.0 + gross_r) * (1.0 - cost) - 1.0
            turnovers[t] = to
            exposures[t] = float(np.sum(w_sig[t]))
            off_exposures[t] = float(np.sum(w_sig[t, :off_n]))
            if t >= 1:
                rebal_evt[t] = float(np.sum(np.abs(w_sig[t] - w_sig[t - 1]))) > 1e-4

    elif mode == "next_open":
        prev_target = np.zeros(len(TRADABLE_CODES), dtype=np.float64)
        for t in range(1, n_days):
            overnight_r = o_arr[t] / c_arr[t - 1] - 1.0
            g_ov = float(np.sum(prev_target * overnight_r))
            drifted_open = (
                prev_target * (1.0 + overnight_r) / (1.0 + g_ov)
                if (1.0 + g_ov) > 1e-8
                else prev_target
            )
            new_target = w_sig[t - 1]
            to = float(np.sum(np.abs(new_target - drifted_open)))
            cost = to * cost_rate

            intraday_r = c_arr[t] / o_arr[t] - 1.0
            g_in = float(np.sum(new_target * intraday_r))

            net_rets[t] = (1.0 + g_ov) * (1.0 - cost) * (1.0 + g_in) - 1.0
            turnovers[t] = to
            exposures[t] = float(np.sum(new_target))
            off_exposures[t] = float(np.sum(new_target[:off_n]))
            if t >= 2:
                rebal_evt[t] = float(np.sum(np.abs(w_sig[t - 1] - w_sig[t - 2]))) > 1e-4
            prev_target = new_target
    else:
        raise ValueError(f"Unsupported backtest mode: {mode}")

    daily_df = pd.DataFrame(
        {
            "net_ret": net_rets,
            "turnover": turnovers,
            "exposure": exposures,
            "off_exposure": off_exposures,
            "rebalance_event": rebal_evt,
            "regime": strat.regime.reindex(dates).fillna("CASH"),
            "nt_support": strat.nt_support.reindex(dates).fillna(False),
        },
        index=dates,
    )
    if start_date:
        daily_df = daily_df[daily_df.index >= start_date]
    if end_date:
        daily_df = daily_df[daily_df.index <= end_date]

    daily_df["nav"] = (1.0 + daily_df["net_ret"]).cumprod()
    metrics = compute_metrics(daily_df)
    return BacktestOutput(daily_df=daily_df, metrics=metrics)


def run_delayed_execution_mc(
    panel: dict[str, pd.DataFrame],
    strat: StrategyResult,
    *,
    p_delay: float = 0.35,
    n_paths: int = 30,
    seed: int = 42,
    commission: float = COMMISSION_RATE,
    slippage: float = BACKTEST_SLIPPAGE,
    start_date: str = TRAIN_START_DATE,
    oos_start: str = OOS_START_DATE,
) -> dict[str, float]:
    """Monte Carlo backtest modeling Bernoulli chance a signal is seen late (executed at next open).

    For each day t where the strategy issues a deliberate weight change (rebalance event),
    with probability (1 - p_delay) it executes at close[t], and with probability p_delay
    it is executed late at open[t+1]. Returns P50 (median) and P10 (adverse) metrics over
    full window [start_date:] and OOS window [oos_start:].
    """
    close = panel["close"][TRADABLE_CODES]
    open_p = panel["open"][TRADABLE_CODES]
    dates = close.index
    n_days = len(dates)
    c_arr = close.to_numpy(dtype=np.float64)
    o_arr = open_p.to_numpy(dtype=np.float64)
    w_sig = strat.weights[TRADABLE_CODES].reindex(dates).fillna(0.0).to_numpy(dtype=np.float64)
    cost_rate = commission + slippage

    # Identify days with deliberate weight changes
    evt_mask = np.zeros(n_days, dtype=bool)
    if n_days > 1:
        evt_mask[1:] = np.sum(np.abs(w_sig[1:] - w_sig[:-1]), axis=1) > 1e-4

    # Precompute daily asset returns for fast MC loop
    ov_r = np.zeros_like(c_arr)
    in_r = np.zeros_like(c_arr)
    cc_r = np.zeros_like(c_arr)
    if n_days > 1:
        ov_r[1:] = o_arr[1:] / c_arr[:-1] - 1.0
        in_r[1:] = c_arr[1:] / o_arr[1:] - 1.0
        cc_r[1:] = c_arr[1:] / c_arr[:-1] - 1.0

    full_mask = np.asarray(dates >= start_date)
    oos_mask = np.asarray(dates >= oos_start)

    rng = np.random.default_rng(seed)
    n_assets = len(TRADABLE_CODES)

    def _window_stats(rets: np.ndarray, mask: np.ndarray) -> tuple[float, float, float]:
        r = rets[mask]
        n = len(r)
        if n < 2:
            return 0.0, 0.0, 0.0
        nav = np.cumprod(1.0 + r)
        cagr = float(nav[-1] ** (252.0 / n) - 1.0) if nav[-1] > 0 else -1.0
        peak = np.maximum.accumulate(np.insert(nav, 0, 1.0))[1:]
        mdd = float(np.min(nav / peak - 1.0))
        calmar = float(cagr / abs(mdd)) if abs(mdd) > 1e-6 else (10.0 if cagr > 0 else 0.0)
        return cagr, mdd, calmar

    f_cagrs, f_mdds, f_cals = [], [], []
    o_cagrs, o_mdds, o_cals = [], [], []

    for _ in range(n_paths):
        is_delayed = (rng.random(n_days) < p_delay) & evt_mask
        net_r = np.zeros(n_days, dtype=np.float64)
        held_w = np.zeros(n_assets, dtype=np.float64)
        pending_w: np.ndarray | None = None

        for t in range(1, n_days):
            executed_open = pending_w is not None
            if pending_w is not None:
                # Execute yesterday's delayed signal at open[t]
                g_ov = float(np.sum(held_w * ov_r[t]))
                d_open = held_w * (1.0 + ov_r[t]) / (1.0 + g_ov) if (1.0 + g_ov) > 1e-8 else held_w
                to_open = float(np.sum(np.abs(pending_w - d_open)))
                c_open = to_open * cost_rate
                g_in = float(np.sum(pending_w * in_r[t]))
                d_close = pending_w * (1.0 + in_r[t]) / (1.0 + g_in) if (1.0 + g_in) > 1e-8 else pending_w
                pre_ret = (1.0 + g_ov) * (1.0 - c_open) * (1.0 + g_in) - 1.0
                pending_w = None
            else:
                g_cc = float(np.sum(held_w * cc_r[t]))
                d_close = held_w * (1.0 + cc_r[t]) / (1.0 + g_cc) if (1.0 + g_cc) > 1e-8 else held_w
                pre_ret = g_cc

            # Handle today's signal
            if is_delayed[t]:
                # Seen late -> hold drifted weight overnight, execute at open[t+1]
                net_r[t] = pre_ret
                held_w = d_close
                pending_w = w_sig[t]
            elif executed_open and not evt_mask[t]:
                # Already filled target at today's open and no new signal change
                net_r[t] = pre_ret
                held_w = d_close
            else:
                # Executed on time at close[t]
                to_close = float(np.sum(np.abs(w_sig[t] - d_close)))
                c_close = to_close * cost_rate
                net_r[t] = (1.0 + pre_ret) * (1.0 - c_close) - 1.0
                held_w = w_sig[t]

        fc, fm, fca = _window_stats(net_r, full_mask)
        oc, om, oca = _window_stats(net_r, oos_mask)
        f_cagrs.append(fc)
        f_mdds.append(fm)
        f_cals.append(fca)
        o_cagrs.append(oc)
        o_mdds.append(om)
        o_cals.append(oca)

    return {
        "p_delay": float(p_delay),
        "n_paths": int(n_paths),
        "full_cagr_p50": round(float(np.percentile(f_cagrs, 50)), 6),
        "full_cagr_p10": round(float(np.percentile(f_cagrs, 10)), 6),
        "full_mdd_p50": round(float(np.percentile(f_mdds, 50)), 6),
        "full_mdd_p10": round(float(np.percentile(f_mdds, 10)), 6),
        "full_calmar_p50": round(float(np.percentile(f_cals, 50)), 4),
        "oos_cagr_p50": round(float(np.percentile(o_cagrs, 50)), 6),
        "oos_cagr_p10": round(float(np.percentile(o_cagrs, 10)), 6),
        "oos_mdd_p50": round(float(np.percentile(o_mdds, 50)), 6),
        "oos_mdd_p10": round(float(np.percentile(o_mdds, 10)), 6),
        "oos_calmar_p50": round(float(np.percentile(o_cals, 50)), 4),
    }
