"""10-factor vectorized indicator library (momentum, Sortino, ER, RSRS, vol, QDII, NT flow)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from etf_quant.config import A_SHARE_OFFENSIVE_CODES, NT_PROXY_CODES


def calc_weighted_momentum(prices: pd.DataFrame, window: int) -> pd.DataFrame:
    """Annualized log-price OLS slope multiplied by R^2 (causal)."""
    log_p = np.log(prices.clip(lower=1e-8)).to_numpy(dtype=np.float64)
    n_rows, n_cols = log_p.shape
    out = np.full((n_rows, n_cols), np.nan, dtype=np.float64)
    if n_rows < window or window < 3:
        return pd.DataFrame(out, index=prices.index, columns=prices.columns)

    x = np.arange(window, dtype=np.float64)
    xc = x - x.mean()
    sxx = float(np.sum(xc * xc))

    win_view = np.lib.stride_tricks.sliding_window_view(log_p, window_shape=window, axis=0)
    yc = win_view - win_view.mean(axis=2, keepdims=True)
    sxy = np.sum(yc * xc[None, None, :], axis=2)
    syy = np.sum(yc * yc, axis=2)

    slope = sxy / sxx
    with np.errstate(divide="ignore", invalid="ignore"):
        r2 = np.where(syy > 1e-12, (sxy * sxy) / (sxx * syy), 0.0)
    out[window - 1 :, :] = slope * 252.0 * r2
    return pd.DataFrame(out, index=prices.index, columns=prices.columns)


def calc_multi_horizon_momentum(
    prices: pd.DataFrame,
    short_w: int = 15,
    mid_w: int = 25,
    long_w: int = 60,
) -> pd.DataFrame:
    """Blend short/mid/long weighted momentum for smoother, lower-churn rankings."""
    m_s = calc_weighted_momentum(prices, short_w)
    m_m = calc_weighted_momentum(prices, mid_w)
    m_l = calc_weighted_momentum(prices, long_w)
    return 0.35 * m_s + 0.45 * m_m + 0.20 * m_l


def calc_simple_momentum(prices: pd.DataFrame, window: int) -> pd.DataFrame:
    """Simple N-day return (causal)."""
    return prices / prices.shift(window) - 1.0


def calc_sortino_momentum(prices: pd.DataFrame, window: int = 25) -> pd.DataFrame:
    """Annualized window return divided by downside deviation (causal)."""
    ret_w = prices / prices.shift(window) - 1.0
    d_ret = prices.pct_change().fillna(0.0)
    down_sq = np.minimum(d_ret, 0.0) ** 2
    down_dev = np.sqrt(down_sq.rolling(window, min_periods=max(5, window // 2)).mean()) * np.sqrt(252.0)
    ann_ret = ret_w * (252.0 / max(1, window))
    sortino = ann_ret / down_dev.clip(lower=0.04)
    return sortino.clip(-4.0, 8.0)


def calc_efficiency_ratio(prices: pd.DataFrame, window: int = 20) -> pd.DataFrame:
    """Kaufman Efficiency Ratio in [0, 1] measuring trend smoothness vs chop."""
    net_chg = (prices - prices.shift(window)).abs()
    path_len = prices.diff().abs().rolling(window, min_periods=window).sum()
    return (net_chg / path_len.clip(lower=1e-8)).clip(0.0, 1.0)


def calc_moving_average(prices: pd.DataFrame, window: int) -> pd.DataFrame:
    """Simple moving average (causal)."""
    return prices.rolling(window=window, min_periods=window).mean()


def calc_overheat_bias(prices: pd.DataFrame, ma_window: int = 20) -> pd.DataFrame:
    """Short-term extension above MA (BIAS) to penalize vertical spike chasing."""
    ma = calc_moving_average(prices, ma_window)
    return prices / ma.clip(lower=1e-8) - 1.0


def calc_pv_confirm(close: pd.DataFrame, turnover: pd.DataFrame, window: int = 20) -> pd.DataFrame:
    """Volume-confirmed price momentum score in [-0.5, 0.5] (causal)."""
    vol5 = turnover.rolling(5, min_periods=3).mean()
    vol_n = turnover.rolling(window, min_periods=max(5, window // 2)).mean()
    vr = (vol5 / vol_n.clip(lower=1.0)).clip(0.4, 2.5)
    ret5 = close.pct_change(5).fillna(0.0)
    raw = (vr - 1.0) * np.sign(ret5)
    return raw.clip(-0.5, 0.5).fillna(0.0)


def calc_rsrs_right_skew(
    high: pd.DataFrame,
    low: pd.DataFrame,
    reg_w: int = 18,
    z_w: int = 250,
) -> pd.DataFrame:
    """Everbright Securities right-skewed RSRS indicator (causal & vectorized).

    Regresses high = alpha + beta * low over rolling `reg_w` bars, computes
    rolling z-score of beta over `z_w` bars, and multiplies by R^2 * beta.
    """
    h_arr = high.to_numpy(dtype=np.float64)
    l_arr = low.to_numpy(dtype=np.float64)
    n_rows, n_cols = h_arr.shape
    beta_mat = np.full((n_rows, n_cols), np.nan, dtype=np.float64)
    r2_mat = np.full((n_rows, n_cols), np.nan, dtype=np.float64)

    if n_rows >= reg_w and reg_w >= 5:
        l_win = np.lib.stride_tricks.sliding_window_view(l_arr, window_shape=reg_w, axis=0)
        h_win = np.lib.stride_tricks.sliding_window_view(h_arr, window_shape=reg_w, axis=0)
        xc = l_win - l_win.mean(axis=2, keepdims=True)
        yc = h_win - h_win.mean(axis=2, keepdims=True)
        sxx = np.sum(xc * xc, axis=2)
        sxy = np.sum(xc * yc, axis=2)
        syy = np.sum(yc * yc, axis=2)
        with np.errstate(divide="ignore", invalid="ignore"):
            beta = np.where(sxx > 1e-12, sxy / sxx, 1.0)
            r2 = np.where((sxx > 1e-12) & (syy > 1e-12), (sxy * sxy) / (sxx * syy), 0.0)
        beta_mat[reg_w - 1 :, :] = beta
        r2_mat[reg_w - 1 :, :] = r2

    beta_df = pd.DataFrame(beta_mat, index=high.index, columns=high.columns)
    r2_df = pd.DataFrame(r2_mat, index=high.index, columns=high.columns)
    mean_b = beta_df.rolling(z_w, min_periods=60).mean()
    std_b = beta_df.rolling(z_w, min_periods=60).std().clip(lower=1e-6)
    z_beta = ((beta_df - mean_b) / std_b).clip(-4.0, 4.0)
    return (z_beta * r2_df * beta_df).fillna(0.0)


def calc_realized_vol(prices: pd.DataFrame, window: int = 20) -> pd.DataFrame:
    """Annualized realized return volatility (causal)."""
    return prices.pct_change().rolling(window, min_periods=max(5, window // 2)).std() * np.sqrt(252.0)


def calc_qdii_rel_premium(premium_df: pd.DataFrame, window: int = 60) -> pd.DataFrame:
    """Excess premium relative to each ETF's rolling 60-day median premium (causal)."""
    med = premium_df.rolling(window, min_periods=20).median().fillna(0.0)
    return premium_df - med


def calc_market_breadth(
    close_df: pd.DataFrame, ma_df: pd.DataFrame, codes: list[str] | None = None
) -> pd.Series:
    """Fraction of A-share offensive ETFs trading above their moving average."""
    target = codes or A_SHARE_OFFENSIVE_CODES
    above = (close_df[target] > ma_df[target]).astype(float)
    return above.mean(axis=1)


def calc_slope_r2(close_df: pd.DataFrame, window: int = 20) -> pd.DataFrame:
    """Strictly causal rolling OLS log-slope (annualized) weighted by goodness-of-fit R^2."""
    logp = np.log(close_df.clip(lower=1e-6).to_numpy(dtype=np.float64))
    n, m = logp.shape
    out = np.full((n, m), np.nan, dtype=np.float64)
    x = np.arange(window, dtype=np.float64)
    xm = x - x.mean()
    xx = float(np.sum(xm * xm))
    for i in range(window - 1, n):
        y = logp[i - window + 1 : i + 1]
        ym = y - y.mean(axis=0, keepdims=True)
        slope = (xm[:, None] * ym).sum(axis=0) / xx
        ss_tot = np.maximum((ym * ym).sum(axis=0), 1e-12)
        y_hat = slope[None, :] * xm[:, None]
        ss_res = ((ym - y_hat) ** 2).sum(axis=0)
        r2 = np.clip(1.0 - ss_res / ss_tot, 0.0, 1.0)
        ann = np.exp(np.clip(slope * 252.0, -4.0, 4.0)) - 1.0
        out[i] = ann * r2
    return pd.DataFrame(out, index=close_df.index, columns=close_df.columns)


def calc_nt_indicators(
    panel: dict[str, pd.DataFrame],
    nt_vol_mult: float = 2.0,
    nt_lookback: int = 25,
) -> pd.DataFrame:
    """Compute V2 National Team / institutional broad-ETF flow indicators (100% causal)."""
    close = panel["close"][NT_PROXY_CODES]
    high = panel["high"][NT_PROXY_CODES]
    low = panel["low"][NT_PROXY_CODES]
    turnover = panel["turnover"][NT_PROXY_CODES]
    premium = panel["premium"][NT_PROXY_CODES]

    ma_turn20 = turnover.rolling(20, min_periods=10).mean()
    vol_ratio = turnover / ma_turn20.clip(lower=1.0)
    daily_ret = close.pct_change()
    intraday_pos = (close - low) / (high - low + 1e-8)

    absorbing = (intraday_pos >= 0.45) | (daily_ret > 0.0) | (premium > 0.0005)
    surge_count = ((vol_ratio >= nt_vol_mult) & absorbing).sum(axis=1)
    nt_surge_day = surge_count >= 2
    nt_surge_cnt_lb = nt_surge_day.astype(int).rolling(nt_lookback, min_periods=1).sum()
    nt_support_active = nt_surge_cnt_lb >= 2

    vol5 = turnover.rolling(5, min_periods=3).mean()
    broad_vol_ratio_5_20 = (vol5 / ma_turn20.clip(lower=1.0)).mean(axis=1).fillna(1.0)
    broad_prem_5d = premium.rolling(5, min_periods=1).mean().mean(axis=1).fillna(0.0)

    return pd.DataFrame(
        {
            "nt_surge_day": nt_surge_day,
            "nt_surge_count": nt_surge_cnt_lb,
            "nt_support_active": nt_support_active,
            "broad_vol_ratio_5_20": broad_vol_ratio_5_20,
            "broad_prem_5d": broad_prem_5d,
        },
        index=close.index,
    )


def calc_downside_vol(prices: pd.DataFrame, window: int = 20) -> pd.DataFrame:
    """Annualized downside semi-volatility (only negative returns, causal)."""
    rets = prices.pct_change().fillna(0.0)
    down_sq = np.minimum(rets, 0.0) ** 2
    min_p = max(5, window // 2)
    return (np.sqrt(down_sq.rolling(window, min_periods=min_p).mean()) * np.sqrt(252.0)).clip(lower=0.04)


def calc_qdii_prem_zscore(premium_df: pd.DataFrame, window: int = 120) -> pd.DataFrame:
    """Rolling Z-score of QDII premium rate relative to its own history (causal)."""
    min_p = max(20, window // 3)
    mu = premium_df.rolling(window, min_periods=min_p).mean()
    sd = premium_df.rolling(window, min_periods=min_p).std().clip(lower=0.005)
    return ((premium_df - mu) / sd).clip(-4.0, 4.0).fillna(0.0)
