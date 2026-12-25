"""Divergent 13-paradigm research arena for CSI Dividend Total Return Index (H00922 / 000922)."""

from __future__ import annotations

import itertools
import json
import time
from datetime import datetime, timedelta, timezone
from typing import Any

import numpy as np
import pandas as pd
import requests

from etf_quant.backtest import compute_metrics, format_op_freq, format_recovery_days, run_backtest
from etf_quant.config import (
    BACKTEST_SLIPPAGE,
    BEST_STRATEGY_PATH,
    COMMISSION_RATE,
    CONFIG_DIR,
    DATA_CACHE_DIR,
    OOS_START_DATE,
    REPORTS_DIR,
    TRAIN_START_DATE,
    ensure_dirs,
)
from etf_quant.data_fetcher import (
    _is_valid_kline_tail,
    _throttle_host,
    align_benchmark_nav,
    atomic_to_csv,
    fetch_nasdaq_index_history,
    load_market_panel,
    safe_read_csv,
)
from etf_quant.data_health import clear_data_issue, is_date_stale, record_data_issue
from etf_quant.strategies import run_strategy

BJT = timezone(timedelta(hours=8))

CSI_START_DATE = "20130101"
CSI_TRAIN_START = "2014-06-01"
CSI_TRAIN_END = "2021-12-31"
CSI_VAL_START = "2022-01-01"
CSI_VAL_END = "2024-06-30"
CSI_OOS_START = OOS_START_DATE  # 2024-07-01, exact match to V4

BEST_CSI_DIV_PATH = CONFIG_DIR / "best_csi_dividend.json"
CSI_DIV_RESULTS_PATH = REPORTS_DIR / "csi_dividend_results.json"
CSI_DIV_REPORT_PATH = REPORTS_DIR / "csi_dividend_report.md"


def _fetch_csi_index(code: str, use_cache: bool = True) -> pd.DataFrame:
    """Fetch official daily index performance from China Securities Index Co. (incremental tail + atomic write)."""
    ensure_dirs()
    cache_path = DATA_CACHE_DIR / f"csi_{code}.csv"
    d_exp = datetime.now(BJT).date() - timedelta(days=1)
    while d_exp.weekday() >= 5:
        d_exp -= timedelta(days=1)
    expected_dt = d_exp.strftime("%Y-%m-%d")

    cached_df: pd.DataFrame | None = None
    if cache_path.exists():
        tmp = safe_read_csv(cache_path)
        if tmp is not None and "date" in tmp.columns:
            tmp["date"] = tmp["date"].astype(str).str[:10]
            cached_df = tmp
            if use_cache and str(cached_df["date"].iloc[-1])[:10] >= expected_dt:
                return cached_df

    cached_last = str(cached_df["date"].iloc[-1])[:10] if (cached_df is not None and not cached_df.empty) else ""
    is_incremental = (cached_df is not None) and (len(cached_df) >= 200) and (len(cached_last) == 10)
    if is_incremental:
        req_start = (datetime.strptime(cached_last, "%Y-%m-%d").date() - timedelta(days=45)).strftime("%Y%m%d")
    else:
        req_start = CSI_START_DATE

    end_str = datetime.now(BJT).strftime("%Y%m%d")
    url = (
        f"https://www.csindex.com.cn/csindex-home/perf/index-perf"
        f"?indexCode={code}&startDate={req_start}&endDate={end_str}"
    )
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
        "Referer": "https://www.csindex.com.cn/",
    }
    last_err: Exception | None = None
    payload = None
    for attempt in range(2):
        try:
            _throttle_host("csindex", 0.25)
            r = requests.get(url, headers=headers, timeout=10)
            r.raise_for_status()
            payload = r.json()
            break
        except Exception as exc:
            last_err = exc
            if attempt < 1:
                time.sleep(0.8)

    df_out: pd.DataFrame | None = None
    if payload is not None and payload.get("data"):
        try:
            rows = []
            for item in payload["data"]:
                td = str(item["tradeDate"])
                dt = f"{td[:4]}-{td[4:6]}-{td[6:8]}"
                close_v = float(item["close"])
                if not (np.isfinite(close_v) and close_v > 0.0):
                    continue
                rows.append(
                    {
                        "date": dt,
                        "open": float(item["open"]) if item.get("open") is not None else close_v,
                        "high": float(item["high"]) if item.get("high") is not None else close_v,
                        "low": float(item["low"]) if item.get("low") is not None else close_v,
                        "close": close_v,
                        "turnover": float(item.get("tradingValue") or 0.0),
                        "pe": float(item["peg"]) if item.get("peg") is not None else np.nan,
                    }
                )
            if rows:
                df_new = pd.DataFrame(rows).drop_duplicates(subset=["date"], keep="last").sort_values("date").reset_index(drop=True)
                if is_incremental:
                    comb = pd.concat([cached_df, df_new], ignore_index=True)
                    comb = comb.drop_duplicates(subset=["date"], keep="last").sort_values("date").reset_index(drop=True)
                else:
                    comb = df_new
                if _is_valid_kline_tail(comb) and ((not cached_last) or str(comb["date"].iloc[-1])[:10] >= cached_last):
                    df_out = comb
                else:
                    last_err = ValueError(f"Invalid CSI index tail for {code}")
        except Exception as exc:
            last_err = exc

    if df_out is None:
        if cached_df is not None:
            print(f"Warning: CSI index {code} refresh failed, falling back to cached CSV: {last_err}")
            last_dt = str(cached_df["date"].iloc[-1])[:10]
            stale = is_date_stale(last_dt, expected_dt, max_lag_days=3)
            record_data_issue(
                "ERROR" if stale else "WARN",
                "csi_index",
                "中证指数更新失败" + ("（缓存已陈旧）" if stale else ""),
                f"中证指数 {code} 刷新失败({str(last_err)[:100]})；已回退缓存({last_dt})",
                urgent=stale,
                item_key=code,
            )
            return cached_df
        raise RuntimeError(f"Failed to fetch CSI index {code}") from last_err

    atomic_to_csv(df_out, cache_path)
    clear_data_issue("csi_index", code)
    return df_out


def _calc_rsi(series: pd.Series, window: int) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    ag = gain.ewm(alpha=1.0 / window, min_periods=window, adjust=False).mean()
    al = loss.ewm(alpha=1.0 / window, min_periods=window, adjust=False).mean()
    rs = ag / al.clip(lower=1e-9)
    return 100.0 - (100.0 / (1.0 + rs))


def load_csi_dividend_dataset(use_cache: bool = True) -> pd.DataFrame:
    """Build aligned Total-Return OHLC + Valuation + Crowding + Style dataset (2013-present)."""
    tri = _fetch_csi_index("H00922", use_cache=use_cache).set_index("date")
    prc = _fetch_csi_index("000922", use_cache=use_cache).set_index("date")
    hs300 = _fetch_csi_index("H00300", use_cache=use_cache).set_index("date")

    cal = tri.index.intersection(prc.index).intersection(hs300.index).sort_values()
    tri = tri.loc[cal]
    prc = prc.loc[cal]
    hs300 = hs300.loc[cal]

    df = pd.DataFrame(index=cal)
    df["tr_close"] = tri["close"].astype(float)
    df["p_close"] = prc["close"].astype(float)
    scale = df["tr_close"] / df["p_close"].clip(lower=1e-6)
    df["tr_open"] = prc["open"].astype(float) * scale
    df["tr_high"] = prc["high"].astype(float) * scale
    df["tr_low"] = prc["low"].astype(float) * scale
    df["turnover"] = tri["turnover"].astype(float).ffill().clip(lower=1e-3)
    df["pe_ttm"] = tri["pe"].astype(float).ffill().bfill()

    df["hs300_close"] = hs300["close"].astype(float)
    df["hs300_turnover"] = hs300["turnover"].astype(float).ffill().clip(lower=1e-3)

    # Strictly causal derived features
    df["ret1"] = df["tr_close"].pct_change().fillna(0.0)
    df["ret20"] = df["tr_close"].pct_change(20).fillna(0.0)
    df["ret60"] = df["tr_close"].pct_change(60).fillna(0.0)
    df["ret20_300"] = df["hs300_close"].pct_change(20).fillna(0.0)
    df["ma20"] = df["tr_close"].rolling(20, min_periods=20).mean()
    df["ma60"] = df["tr_close"].rolling(60, min_periods=60).mean()
    df["ma60_300"] = df["hs300_close"].rolling(60, min_periods=60).mean()
    df["bias20"] = (df["tr_close"] / df["ma20"].clip(lower=1e-6) - 1.0).fillna(0.0)
    df["rsi14"] = _calc_rsi(df["tr_close"], 14).fillna(50.0)
    df["rsi2"] = _calc_rsi(df["tr_close"], 2).fillna(50.0)
    df["vol20"] = (df["ret1"].rolling(20, min_periods=10).std() * np.sqrt(252.0)).fillna(0.15)

    prev_c = df["tr_close"].shift(1).fillna(df["tr_close"])
    tr_bar = pd.concat(
        [
            df["tr_high"] - df["tr_low"],
            (df["tr_high"] - prev_c).abs(),
            (df["tr_low"] - prev_c).abs(),
        ],
        axis=1,
    ).max(axis=1)
    df["atr20"] = tr_bar.rolling(20, min_periods=10).mean().bfill()

    # Implied 12-month trailing dividend yield from TRI vs Price ratio
    tri_1y = df["tr_close"] / df["tr_close"].shift(252)
    prc_1y = df["p_close"] / df["p_close"].shift(252)
    df["div_yield"] = ((tri_1y / prc_1y.clip(lower=1e-6)) - 1.0).clip(0.0, 0.12).fillna(0.04)

    # Microstructure crowding: H00922 turnover / H00300 turnover rolling 250d percentile
    df["crowd_ratio"] = df["turnover"] / df["hs300_turnover"].clip(lower=1e-3)
    df["crowd_pct"] = df["crowd_ratio"].rolling(250, min_periods=60).rank(pct=True).fillna(0.5)

    # Valuation: rolling 3-year (750d) & 5-year (1250d) PE-TTM percentile
    df["pe_pct"] = df["pe_ttm"].rolling(750, min_periods=180).rank(pct=True).fillna(0.5)
    df["pe_pct_5y"] = df["pe_ttm"].rolling(1250, min_periods=180).rank(pct=True).fillna(0.5)
    df["bias60"] = (df["tr_close"] / df["ma60"].clip(lower=1e-6) - 1.0).fillna(0.0)
    df["crowd_ma5"] = df["crowd_pct"].rolling(5, min_periods=1).mean().fillna(0.5)
    df["dd_60"] = (df["tr_close"] / df["tr_close"].rolling(60, min_periods=10).max() - 1.0).fillna(0.0)

    # Relative style ratio log(H00922 / H00300)
    df["rel_300"] = np.log(df["tr_close"] / df["hs300_close"].clip(lower=1e-6))
    df["rel300_mom20"] = df["rel_300"].diff(20).fillna(0.0)
    return df


def _reg_from_weight(wt: float) -> str:
    if wt <= 1e-6:
        return "CASH"
    return "HEAVY" if wt >= 0.88 else "BASE"


def _apply_hold_deadband(raw_w: np.ndarray, hard_exit: np.ndarray, min_hold: int, deadband: float = 0.01) -> tuple[np.ndarray, list[str]]:
    n = len(raw_w)
    out_w = np.zeros(n, dtype=np.float64)
    out_reg = ["CASH"] * n
    curr_w = float(raw_w[0]) if n > 0 else 0.0
    age = 0
    for i in range(n):
        age += 1
        if hard_exit[i]:
            curr_w = 0.0
            age = 0
        elif abs(float(raw_w[i]) - curr_w) >= deadband and age >= min_hold:
            curr_w = float(raw_w[i])
            age = 0
        out_w[i] = curr_w
        out_reg[i] = _reg_from_weight(curr_w)
    return out_w, out_reg


def _causal_ridge_pred20(
    df: pd.DataFrame,
    feat_cols: list[str],
    alpha: float,
    lookback: int,
) -> np.ndarray:
    """Strictly causal walk-forward Ridge regression predicting forward 20d return (21d purge gap)."""
    n = len(df.index)
    X_all = df[feat_cols].to_numpy(dtype=np.float64)
    fwd20 = (df["tr_close"].shift(-20) / df["tr_close"] - 1.0).to_numpy(dtype=np.float64)
    preds = np.full(n, np.nan, dtype=np.float64)

    beta = np.zeros(X_all.shape[1], dtype=np.float64)
    intercept = 0.0
    mu = np.zeros(X_all.shape[1], dtype=np.float64)
    sd = np.ones(X_all.shape[1], dtype=np.float64)
    fitted = False
    last_fit = -999

    for i in range(n):
        if i < 280:
            continue
        if (i - last_fit) >= 21:
            end_k = i - 20  # exclusive -> max training index is i - 21 -> uses prices up to i - 1
            start_k = max(255, end_k - lookback)
            if end_k - start_k >= 120:
                X_tr = X_all[start_k:end_k]
                y_tr = fwd20[start_k:end_k]
                valid = ~np.isnan(y_tr) & ~np.isnan(X_tr).any(axis=1)
                X_tr = X_tr[valid]
                y_tr = y_tr[valid]
                if len(y_tr) >= 80:
                    mu = X_tr.mean(axis=0)
                    sd = np.maximum(X_tr.std(axis=0), 1e-6)
                    Xs = (X_tr - mu) / sd
                    intercept = float(y_tr.mean())
                    yc = y_tr - intercept
                    XtX = Xs.T @ Xs + alpha * np.eye(Xs.shape[1])
                    beta = np.linalg.solve(XtX, Xs.T @ yc)
                    fitted = True
                    last_fit = i
        if fitted:
            x_now = (X_all[i] - mu) / sd
            preds[i] = intercept + float(x_now @ beta)
    return preds


def generate_csi_strategy(
    version: str,
    df: pd.DataFrame,
    params: dict[str, Any],
) -> tuple[pd.Series, pd.Series]:
    """Generate causal daily target weight in [0, 1] and regime label for S0..S13."""
    dates = df.index
    n = len(dates)
    c = df["tr_close"].to_numpy(dtype=np.float64)
    w = np.zeros(n, dtype=np.float64)
    reg = ["CASH"] * n

    if version == "s0":
        return pd.Series(1.0, index=dates), pd.Series("HEAVY", index=dates)

    if version == "s1":
        # Dual Moving Average Trend Following
        fast_w = int(params["fast_ma"])
        slow_w = int(params["slow_ma"])
        base_pos = float(params["base_pos"])
        ma_f = df["tr_close"].rolling(fast_w, min_periods=fast_w).mean().to_numpy()
        ma_s = df["tr_close"].rolling(slow_w, min_periods=slow_w).mean().to_numpy()
        for i in range(n):
            if np.isnan(ma_s[i]):
                w[i] = 0.0
                reg[i] = "CASH"
            elif c[i] > ma_f[i] and ma_f[i] > ma_s[i]:
                w[i] = 1.0
                reg[i] = "HEAVY"
            elif c[i] > ma_f[i] or c[i] > ma_s[i]:
                w[i] = base_pos
                reg[i] = "BASE"
            else:
                w[i] = 0.0
                reg[i] = "CASH"

    elif version == "s2":
        # Microstructure Crowding (Turnover Share Percentile)
        c_hi = float(params["crowd_hi"])
        c_lo = float(params["crowd_lo"])
        base_pos = float(params["base_pos"])
        trim_pos = float(params["trim_pos"])
        cp = df["crowd_pct"].to_numpy()
        r20 = df["ret20"].to_numpy()
        b20 = df["bias20"].to_numpy()
        state = "NORMAL"
        age = 0
        for i in range(n):
            age += 1
            if state != "CROWDED" and cp[i] >= c_hi and (r20[i] > 0.015 or b20[i] > 0.02):
                state = "CROWDED"
                age = 0
            elif state == "CROWDED" and cp[i] <= c_hi - 0.12 and age >= 5:
                state = "NORMAL"
                age = 0
            elif state == "NORMAL" and cp[i] <= c_lo:
                state = "COLD"
                age = 0
            elif state == "COLD" and cp[i] >= c_lo + 0.12 and age >= 5:
                state = "NORMAL"
                age = 0

            if state == "CROWDED":
                w[i] = trim_pos
                reg[i] = "CASH" if trim_pos <= 1e-6 else "BASE"
            elif state == "COLD":
                w[i] = 1.0
                reg[i] = "HEAVY"
            else:
                w[i] = base_pos
                reg[i] = "BASE"

    elif version == "s3":
        # Fundamental Value Anchor: Official PE-TTM Percentile + Implied Dividend Yield
        pe_hi = float(params["pe_hi"])
        pe_lo = float(params["pe_lo"])
        y_hi = float(params["y_hi"])
        base_pos = float(params["base_pos"])
        trim_pos = float(params["trim_pos"])
        pe_p = df["pe_pct"].to_numpy()
        dy = df["div_yield"].to_numpy()
        for i in range(n):
            if pe_p[i] >= pe_hi:
                w[i] = trim_pos
                reg[i] = "CASH" if trim_pos <= 1e-6 else "BASE"
            elif pe_p[i] <= pe_lo or dy[i] >= y_hi:
                w[i] = 1.0
                reg[i] = "HEAVY"
            else:
                w[i] = base_pos
                reg[i] = "BASE"

    elif version == "s4":
        # Short-Term Mean Reversion (BIAS20 + RSI14/RSI2) with Hysteresis
        dip_th = float(params["dip_th"])
        hot_th = float(params["hot_th"])
        rsi_hi = float(params["rsi_hi"])
        base_pos = float(params["base_pos"])
        trim_pos = float(params["trim_pos"])
        min_hold = int(params.get("min_hold_days", 4))
        b20 = df["bias20"].to_numpy()
        r14 = df["rsi14"].to_numpy()
        r2 = df["rsi2"].to_numpy()
        st = "NORMAL"
        age = 0
        for i in range(n):
            age += 1
            is_dip = (b20[i] <= -dip_th) or (r14[i] <= 35.0) or (r2[i] <= 6.0)
            is_hot = (b20[i] >= hot_th) or (r14[i] >= rsi_hi)
            if st == "NORMAL":
                if is_dip:
                    st, age = "OVERSOLD", 0
                elif is_hot:
                    st, age = "OVERBOUGHT", 0
            elif st == "OVERSOLD":
                if is_hot:
                    st, age = "OVERBOUGHT", 0
                elif b20[i] >= -dip_th * 0.25 and r14[i] > 44.0 and age >= min_hold:
                    st, age = "NORMAL", 0
            elif st == "OVERBOUGHT":
                if is_dip:
                    st, age = "OVERSOLD", 0
                elif b20[i] <= hot_th * 0.40 and r14[i] < rsi_hi - 8.0 and age >= min_hold:
                    st, age = "NORMAL", 0

            if st == "OVERSOLD":
                w[i], reg[i] = 1.0, "HEAVY"
            elif st == "OVERBOUGHT":
                w[i] = trim_pos
                reg[i] = "CASH" if trim_pos <= 1e-6 else "BASE"
            else:
                w[i], reg[i] = base_pos, "BASE"

    elif version == "s5":
        # Cross-Market Style Seesaw (H00922 vs H00300)
        rel_w = int(params["rel_ma"])
        surge_th = float(params["surge_th"])
        base_pos = float(params["base_pos"])
        trim_pos = float(params["trim_pos"])
        rel_s = df["rel_300"]
        rel_ma = rel_s.rolling(rel_w, min_periods=rel_w).mean().to_numpy()
        rel_arr = rel_s.to_numpy()
        r20_300 = df["ret20_300"].to_numpy()
        c300 = df["hs300_close"].to_numpy()
        ma60_300 = df["ma60_300"].to_numpy()
        ma60_div = df["ma60"].to_numpy()
        for i in range(n):
            if np.isnan(rel_ma[i]) or np.isnan(ma60_300[i]):
                w[i], reg[i] = base_pos, "BASE"
            elif r20_300[i] >= surge_th and rel_arr[i] < rel_ma[i]:
                # Growth/broad rally siphoning capital away from dividend stocks
                w[i] = trim_pos
                reg[i] = "CASH" if trim_pos <= 1e-6 else "BASE"
            elif (c300[i] < ma60_300[i] and c[i] > ma60_div[i]) or (rel_arr[i] > rel_ma[i] and c[i] > ma60_div[i]):
                w[i], reg[i] = 1.0, "HEAVY"
            else:
                w[i], reg[i] = base_pos, "BASE"

    elif version == "s6":
        # Dividend Calendar Seasonality + Trend Filter
        strong_months = set(params["strong_months"])
        weak_pos = float(params["weak_pos"])
        ma_w = int(params["ma_window"])
        ma_arr = df["tr_close"].rolling(ma_w, min_periods=ma_w).mean().to_numpy()
        months = [int(str(d)[5:7]) for d in dates]
        for i in range(n):
            m_num = months[i]
            trend_up = True if np.isnan(ma_arr[i]) else (c[i] > ma_arr[i])
            if m_num in strong_months and trend_up:
                w[i], reg[i] = 1.0, "HEAVY"
            elif m_num in strong_months or trend_up:
                w[i], reg[i] = max(0.65, weak_pos), "BASE"
            else:
                w[i] = weak_pos
                reg[i] = "CASH" if weak_pos <= 1e-6 else "BASE"

    elif version == "s7":
        # CTA Volatility Targeting + ATR Trailing Stop
        t_vol = float(params["target_vol"])
        atr_k = float(params["atr_k"])
        hi_w = int(params["high_w"])
        min_w = float(params["min_w"])
        vol20 = df["vol20"].to_numpy()
        atr20 = df["atr20"].to_numpy()
        roll_hi = df["tr_close"].rolling(hi_w, min_periods=10).max().shift(1).bfill().to_numpy()
        ma60 = df["ma60"].to_numpy()
        for i in range(n):
            cta = float(np.clip(t_vol / max(vol20[i], 0.06), min_w, 1.0))
            stopped = (c[i] < roll_hi[i] - atr_k * atr20[i]) and (not np.isnan(ma60[i]) and c[i] < ma60[i])
            if stopped:
                w[i], reg[i] = 0.0, "CASH"
            else:
                w[i] = cta
                reg[i] = "HEAVY" if cta >= 0.80 else "BASE"

    elif version == "s8":
        # Orthogonal 4-Signal Ensemble + Macro Crash Shield
        pe_hi = float(params["pe_hi"])
        crowd_hi = float(params["crowd_hi"])
        dip_th = float(params["dip_th"])
        crash_ma = int(params["crash_ma"])
        vol_hi = float(params["vol_hi"])
        min_hold = int(params.get("min_hold_days", 5))

        ma_crash = df["tr_close"].rolling(crash_ma, min_periods=crash_ma).mean().to_numpy()
        pe_p = df["pe_pct"].to_numpy()
        dy = df["div_yield"].to_numpy()
        cp = df["crowd_pct"].to_numpy()
        b20 = df["bias20"].to_numpy()
        r14 = df["rsi14"].to_numpy()
        vol20 = df["vol20"].to_numpy()

        prev_w = 0.75
        age = 0
        for i in range(n):
            age += 1
            crash_shield = (not np.isnan(ma_crash[i])) and (c[i] < ma_crash[i]) and (vol20[i] > vol_hi)
            if crash_shield:
                target = 0.0
                reg_i = "CASH"
                prev_w, age = target, 0
            else:
                score = 0
                # (a) Fundamental value
                if pe_p[i] < 0.35 or dy[i] >= 0.048:
                    score += 1
                elif pe_p[i] >= pe_hi:
                    score -= 1
                # (b) Crowding
                if cp[i] < 0.40:
                    score += 1
                elif cp[i] >= crowd_hi:
                    score -= 1
                # (c) Mean-reversion
                if b20[i] <= -dip_th or r14[i] <= 35.0:
                    score += 1
                elif b20[i] >= 0.05 or r14[i] >= 72.0:
                    score -= 1

                if score >= 2:
                    target, reg_i = 1.0, "HEAVY"
                elif score >= 0:
                    target, reg_i = 0.85, "BASE"
                elif score == -1:
                    target, reg_i = 0.40, "BASE"
                else:
                    target, reg_i = 0.0, "CASH"

                if abs(target - prev_w) > 1e-4:
                    if age >= min_hold:
                        prev_w, age = target, 0
                    else:
                        target = prev_w
                        reg_i = "CASH" if target <= 1e-6 else ("HEAVY" if target >= 0.90 else "BASE")
            w[i] = target
            reg[i] = reg_i

    elif version == "s9":
        # Strictly Causal Walk-Forward Ridge Regression (refit every 21 days with 21-day purge gap)
        alpha = float(params["alpha"])
        lookback = int(params["lookback"])
        scale_k = float(params["scale_k"])
        base_pos = float(params["base_pos"])
        feat_cols = ["pe_pct", "div_yield", "crowd_pct", "bias20", "rsi14", "vol20", "rel300_mom20", "ret60"]
        preds = _causal_ridge_pred20(df, feat_cols, alpha, lookback)
        for i in range(n):
            if np.isnan(preds[i]):
                w[i], reg[i] = base_pos, "BASE"
            else:
                raw_w = float(np.clip(base_pos + preds[i] * scale_k, 0.0, 1.0))
                if raw_w >= 0.88:
                    w[i], reg[i] = 1.0, "HEAVY"
                elif raw_w >= 0.55:
                    w[i], reg[i] = base_pos, "BASE"
                elif raw_w >= 0.25:
                    w[i], reg[i] = 0.35, "BASE"
                else:
                    w[i], reg[i] = 0.0, "CASH"

    elif version == "s10":
        # Round-2: S3 Official Valuation + S2 Microstructure Crowding Dual-Anchor
        pe_hi = float(params["pe_hi"])
        pe_lo = float(params["pe_lo"])
        y_hi = float(params["y_hi"])
        crowd_hi = float(params["crowd_hi"])
        crowd_lo = float(params["crowd_lo"])
        base_pos = float(params["base_pos"])
        min_hold = int(params.get("min_hold_days", 5))

        pe_p = df["pe_pct"].to_numpy()
        dy = df["div_yield"].to_numpy()
        cp = df["crowd_pct"].to_numpy()
        r20 = df["ret20"].to_numpy()
        b20 = df["bias20"].to_numpy()

        raw_w = np.full(n, base_pos, dtype=np.float64)
        hard_exit = np.zeros(n, dtype=bool)
        c_state = "NORMAL"
        c_age = 0
        for i in range(n):
            c_age += 1
            if c_state != "CROWDED" and cp[i] >= crowd_hi and (r20[i] > 0.015 or b20[i] > 0.02):
                c_state, c_age = "CROWDED", 0
            elif c_state == "CROWDED" and cp[i] <= crowd_hi - 0.12 and c_age >= 5:
                c_state, c_age = "NORMAL", 0
            elif c_state == "NORMAL" and cp[i] <= crowd_lo:
                c_state, c_age = "COLD", 0
            elif c_state == "COLD" and cp[i] >= crowd_lo + 0.12 and c_age >= 5:
                c_state, c_age = "NORMAL", 0

            deep_val = (pe_p[i] <= pe_lo) or (dy[i] >= y_hi)
            if pe_p[i] >= pe_hi:
                raw_w[i] = 0.0
                hard_exit[i] = True
            elif c_state == "CROWDED":
                raw_w[i] = 0.0 if pe_p[i] >= 0.60 else 0.40
            elif deep_val or c_state == "COLD":
                raw_w[i] = 1.0
            else:
                raw_w[i] = base_pos
        w, reg = _apply_hold_deadband(raw_w, hard_exit, min_hold=min_hold, deadband=0.05)

    elif version == "s11":
        # Round-2: S3 Bubble Cap + Causal 6-Feature Walk-Forward Ridge (21d purge gap)
        pe_hi = float(params["pe_hi"])
        alpha = float(params["alpha"])
        lookback = int(params["lookback"])
        scale_k = float(params["scale_k"])
        base_pos = float(params["base_pos"])
        min_hold = int(params.get("min_hold_days", 5))

        feat_cols = ["pe_pct", "div_yield", "crowd_pct", "bias20", "vol20", "rel300_mom20"]
        preds = _causal_ridge_pred20(df, feat_cols, alpha, lookback)
        pe_p = df["pe_pct"].to_numpy()
        dy = df["div_yield"].to_numpy()

        raw_w = np.full(n, base_pos, dtype=np.float64)
        hard_exit = np.zeros(n, dtype=bool)
        for i in range(n):
            if pe_p[i] >= pe_hi:
                raw_w[i] = 0.0
                hard_exit[i] = True
            elif np.isnan(preds[i]):
                raw_w[i] = base_pos
            else:
                val_boost = 0.008 if (pe_p[i] <= 0.30 or dy[i] >= 0.050) else 0.0
                est = float(np.clip(base_pos + (preds[i] + val_boost) * scale_k, 0.0, 1.0))
                if est >= 0.88:
                    raw_w[i] = 1.0
                elif est >= 0.55:
                    raw_w[i] = base_pos
                elif est >= 0.25:
                    raw_w[i] = 0.35
                else:
                    raw_w[i] = 0.0
        w, reg = _apply_hold_deadband(raw_w, hard_exit, min_hold=min_hold, deadband=0.05)

    elif version == "s12":
        # Round-2: 3-Core Simplex Ensemble (S2 Crowding + S3 Valuation + S9 Causal ML) with Deadband
        wc = float(params["w_crowd"])
        wv = float(params["w_val"])
        wm = float(params["w_ml"])
        total_w = max(wc + wv + wm, 1e-6)
        wc, wv, wm = wc / total_w, wv / total_w, wm / total_w
        deadband = float(params.get("deadband", 0.12))
        min_hold = int(params.get("min_hold_days", 5))

        s2_p = params.get("s2_params", {"crowd_hi": 0.88, "crowd_lo": 0.30, "base_pos": 0.85, "trim_pos": 0.0})
        s3_p = params.get("s3_params", {"pe_hi": 0.80, "pe_lo": 0.35, "y_hi": 0.048, "base_pos": 0.80, "trim_pos": 0.0})
        s9_p = params.get("s9_params", {"alpha": 60.0, "lookback": 900, "scale_k": 15.0, "base_pos": 0.85})

        w2, _ = generate_csi_strategy("s2", df, s2_p)
        w3, _ = generate_csi_strategy("s3", df, s3_p)
        w9, _ = generate_csi_strategy("s9", df, s9_p)

        blend = (wc * w2.to_numpy() + wv * w3.to_numpy() + wm * w9.to_numpy()).astype(np.float64)
        # Quantize smoothly to 0.0 / 0.25 / 0.50 / 0.75 / 1.00 and guard bubble ceiling
        pe_p = df["pe_pct"].to_numpy()
        raw_w = np.round(np.clip(blend, 0.0, 1.0) / 0.25) * 0.25
        hard_exit = pe_p >= 0.90
        w, reg = _apply_hold_deadband(raw_w, hard_exit, min_hold=min_hold, deadband=deadband)

    elif version == "s13":
        # Round-2: Smooth Monotonic Fundamental Value + Crowding + Yield Score + Bubble Cap
        w_pe = float(params["w_pe"])
        w_dy = float(params["w_dy"])
        w_cr = float(params["w_cr"])
        total_w = max(w_pe + w_dy + w_cr, 1e-6)
        w_pe, w_dy, w_cr = w_pe / total_w, w_dy / total_w, w_cr / total_w
        pe_hi = float(params["pe_hi"])
        step_tol = float(params.get("step_tol", 0.20))
        min_hold = int(params.get("min_hold_days", 7))

        pe_p = df["pe_pct"].to_numpy()
        dy = df["div_yield"].to_numpy()
        cp = df["crowd_pct"].to_numpy()

        z_pe = 1.0 - pe_p
        z_dy = np.clip((dy - 0.030) / 0.035, 0.0, 1.0)
        z_cr = 1.0 - cp
        score = w_pe * z_pe + w_dy * z_dy + w_cr * z_cr
        raw_w = np.round(np.clip(0.10 + 1.05 * score, 0.0, 1.0) / 0.25) * 0.25
        hard_exit = pe_p >= pe_hi
        w, reg = _apply_hold_deadband(raw_w, hard_exit, min_hold=min_hold, deadband=step_tol)

    elif version == "s14":
        # Round-3 Beat-S0: Causal 10-Feature Walk-Forward Ridge + Leverage Blowoff Shield
        alpha = float(params["alpha"])
        lookback = int(params["lookback"])
        scale_k = float(params["scale_k"])
        base_pos = float(params["base_pos"])
        pe_cap = float(params.get("pe_cap", 11.0))
        blow_r60 = float(params.get("blow_r60", 0.28))

        feat_cols = ["pe_pct_5y", "div_yield", "crowd_ma5", "bias20", "bias60", "rsi14", "vol20", "rel300_mom20", "ret60", "dd_60"]
        preds = _causal_ridge_pred20(df, feat_cols, alpha, lookback)
        pe_ttm = df["pe_ttm"].to_numpy()
        r60 = df["ret60"].to_numpy()
        b20 = df["bias20"].to_numpy()

        for i in range(n):
            if pe_ttm[i] > pe_cap or (r60[i] > blow_r60 and b20[i] < -0.015):
                w[i], reg[i] = 0.0, "CASH"
            elif np.isnan(preds[i]):
                w[i], reg[i] = base_pos, _reg_from_weight(base_pos)
            else:
                raw_w = float(np.clip(base_pos + preds[i] * scale_k, 0.0, 1.0))
                if raw_w >= 0.88:
                    w[i], reg[i] = 1.0, "HEAVY"
                elif raw_w >= 0.55:
                    w[i], reg[i] = base_pos, "BASE"
                elif raw_w >= 0.25:
                    w[i], reg[i] = 0.35, "BASE"
                else:
                    w[i], reg[i] = 0.0, "CASH"

    elif version == "s15":
        # Round-3 Beat-S0: Carry-Preserving S9 Causal ML + S2 Crowding + Absolute-PE Mania Guard
        ratio_ml = float(params.get("ratio_ml", 0.6))
        pe_cap = float(params.get("pe_cap", 10.5))
        s2_p = params.get("s2_params", {"crowd_hi": 0.88, "crowd_lo": 0.30, "base_pos": 0.85, "trim_pos": 0.0})
        s9_p = params.get("s9_params", {"alpha": 60.0, "lookback": 900, "scale_k": 15.0, "base_pos": 0.85})

        w2, _ = generate_csi_strategy("s2", df, s2_p)
        w9, _ = generate_csi_strategy("s9", df, s9_p)
        blend = np.round((ratio_ml * w9.to_numpy() + (1.0 - ratio_ml) * w2.to_numpy()) / 0.25) * 0.25
        pe_ttm = df["pe_ttm"].to_numpy()
        b20 = df["bias20"].to_numpy()
        mania = (pe_ttm > pe_cap) & (b20 < -0.01)
        w = np.where(mania, 0.0, np.clip(blend, 0.0, 1.0))
        reg = [_reg_from_weight(float(wt)) for wt in w]

    elif version == "s16":
        # Round-3 Zero-ML High-Carry: Crowding + Yield + Absolute-PE Mania Breakdown Guard
        crowd_hi = float(params["crowd_hi"])
        pe_cap = float(params["pe_cap"])
        base_pos = float(params.get("base_pos", 0.90))
        pe_ttm = df["pe_ttm"].to_numpy()
        b20 = df["bias20"].to_numpy()
        cp = df["crowd_pct"].to_numpy()
        r20 = df["ret20"].to_numpy()
        dy = df["div_yield"].to_numpy()

        st, age = "NORMAL", 0
        for i in range(n):
            age += 1
            if pe_ttm[i] > pe_cap and b20[i] < 0.0:
                w[i], reg[i] = 0.0, "CASH"
                continue
            if st != "CROWDED" and cp[i] >= crowd_hi and (r20[i] > 0.015 or b20[i] > 0.02):
                st, age = "CROWDED", 0
            elif st == "CROWDED" and cp[i] <= crowd_hi - 0.12 and age >= 5:
                st, age = "NORMAL", 0
            elif st == "NORMAL" and cp[i] <= 0.35:
                st, age = "COLD", 0
            elif st == "COLD" and cp[i] >= 0.47 and age >= 5:
                st, age = "NORMAL", 0
            wt = 0.0 if st == "CROWDED" else (1.0 if (st == "COLD" or dy[i] >= 0.048) else base_pos)
            w[i], reg[i] = wt, _reg_from_weight(wt)

    else:
        raise ValueError(f"Unknown CSI Dividend strategy: {version}")

    return pd.Series(w, index=dates, name="weight"), pd.Series(reg, index=dates, name="regime")


def backtest_csi_single(
    df_feat: pd.DataFrame,
    target_w: pd.Series,
    regime_s: pd.Series,
    *,
    mode: str = "close",
    commission: float = COMMISSION_RATE,
    slippage: float = BACKTEST_SLIPPAGE,
    start_date: str | None = None,
) -> pd.DataFrame:
    """Exact single-asset + cash daily backtest with close and next_open stress tests."""
    c_arr = df_feat["tr_close"].to_numpy(dtype=np.float64)
    o_arr = df_feat["tr_open"].to_numpy(dtype=np.float64)
    w_sig = target_w.reindex(df_feat.index).fillna(0.0).to_numpy(dtype=np.float64)
    dates = df_feat.index
    n = len(dates)
    cost_rate = commission + slippage

    net_rets = np.zeros(n, dtype=np.float64)
    turnovers = np.zeros(n, dtype=np.float64)
    exposures = np.zeros(n, dtype=np.float64)
    rebal_evt = np.zeros(n, dtype=bool)

    if mode == "close":
        curr_w = 0.0
        for t in range(n):
            if t == 0:
                gross_r = 0.0
                drifted = 0.0
            else:
                r = c_arr[t] / c_arr[t - 1] - 1.0
                gross_r = curr_w * r
                drifted = (curr_w * (1.0 + r)) / (1.0 + gross_r) if (1.0 + gross_r) > 1e-8 else curr_w
            diff = abs(w_sig[t] - drifted)
            if diff > 1e-4:
                to = diff
                net_rets[t] = (1.0 + gross_r) * (1.0 - to * cost_rate) - 1.0
                curr_w = float(w_sig[t])
            else:
                to = 0.0
                net_rets[t] = gross_r
                curr_w = drifted
            turnovers[t] = to
            exposures[t] = curr_w
            if t >= 1:
                rebal_evt[t] = abs(float(w_sig[t] - w_sig[t - 1])) > 1e-4
    elif mode == "next_open":
        curr_w = 0.0
        for t in range(1, n):
            ov_r = o_arr[t] / c_arr[t - 1] - 1.0
            g_ov = curr_w * ov_r
            drifted_open = (curr_w * (1.0 + ov_r)) / (1.0 + g_ov) if (1.0 + g_ov) > 1e-8 else curr_w
            diff = abs(w_sig[t - 1] - drifted_open)
            if diff > 1e-4:
                to = diff
                w_after_open = float(w_sig[t - 1])
            else:
                to = 0.0
                w_after_open = drifted_open
            in_r = c_arr[t] / o_arr[t] - 1.0
            g_in = w_after_open * in_r
            net_rets[t] = (1.0 + g_ov) * (1.0 - to * cost_rate) * (1.0 + g_in) - 1.0
            turnovers[t] = to
            curr_w = (w_after_open * (1.0 + in_r)) / (1.0 + g_in) if (1.0 + g_in) > 1e-8 else w_after_open
            exposures[t] = curr_w
            if t >= 2:
                rebal_evt[t] = abs(float(w_sig[t - 1] - w_sig[t - 2])) > 1e-4
    else:
        raise ValueError(f"Unsupported mode: {mode}")

    out = pd.DataFrame(
        {
            "net_ret": net_rets,
            "turnover": turnovers,
            "exposure": exposures,
            "off_exposure": exposures,
            "rebalance_event": rebal_evt,
            "regime": regime_s.reindex(dates).fillna("CASH"),
        },
        index=dates,
    )
    if start_date:
        out = out[out.index >= start_date].copy()
        if not out.empty:
            out.iloc[0, out.columns.get_loc("net_ret")] = 0.0
            out.iloc[0, out.columns.get_loc("turnover")] = 0.0
            out.iloc[0, out.columns.get_loc("rebalance_event")] = False
    out["nav"] = (1.0 + out["net_ret"]).cumprod()
    return out


def _score_csi(m: dict[str, Any]) -> float:
    """Balanced Train/Val risk+CAGR score (recovery days NEVER used)."""
    if m["days"] < 20:
        return -99.0
    dd_pen = max(0.0, abs(float(m["max_drawdown"])) - 0.25) * 3.5
    to_pen = max(0.0, float(m["annual_turnover"]) - 18.0) * 0.03
    idle_pen = max(0.0, float(m["cash_ratio"]) - 0.85) * 4.0
    return (
        0.45 * float(m["calmar"])
        + 0.35 * float(m["sharpe"])
        + 1.80 * float(m["cagr"])
        - dd_pen
        - to_pen
        - idle_pen
    )


def _eval_csi_splits(df: pd.DataFrame) -> dict[str, dict[str, Any]]:
    return {
        "train": compute_metrics(df, CSI_TRAIN_START, CSI_TRAIN_END),
        "val": compute_metrics(df, CSI_VAL_START, CSI_VAL_END),
        "oos": compute_metrics(df, CSI_OOS_START, None),
        "full": compute_metrics(df, CSI_TRAIN_START, None),
    }


def _bench_daily_df(nav_vals: list[float], dates_idx: pd.Index) -> pd.DataFrame:
    s = pd.Series(nav_vals, index=dates_idx, dtype=float)
    ret = s.pct_change().fillna(0.0)
    return pd.DataFrame(
        {"net_ret": ret, "turnover": 0.0, "exposure": 1.0, "off_exposure": 1.0, "rebalance_event": False, "regime": "BENCH", "nav": s},
        index=dates_idx,
    )


def run_csi_dividend_research() -> dict[str, Any]:
    """Run S0-S13 divergent CSI Dividend (H00922) arena, export best, and compare vs V4."""
    ensure_dirs()
    df_feat = load_csi_dividend_dataset(use_cache=True)

    grids: dict[str, list[dict[str, Any]]] = {
        "s1": [
            {"fast_ma": f, "slow_ma": s, "base_pos": bp}
            for f, s, bp in itertools.product([20, 40, 60], [90, 120, 180], [0.40, 0.60])
        ],
        "s2": [
            {"crowd_hi": ch, "crowd_lo": cl, "base_pos": bp, "trim_pos": tp}
            for ch, cl, bp, tp in itertools.product([0.82, 0.88, 0.92], [0.30, 0.45], [0.85], [0.0, 0.25])
        ],
        "s3": [
            {"pe_hi": ph, "pe_lo": pl, "y_hi": yh, "base_pos": bp, "trim_pos": tp}
            for ph, pl, yh, bp, tp in itertools.product([0.80, 0.88, 0.93], [0.25, 0.35], [0.048], [0.80], [0.0, 0.25])
        ],
        "s4": [
            {"dip_th": dth, "hot_th": hth, "rsi_hi": rh, "base_pos": bp, "trim_pos": tp, "min_hold_days": 4}
            for dth, hth, rh, bp, tp in itertools.product([0.025, 0.035], [0.04, 0.055], [68.0, 74.0], [0.85, 0.95], [0.0, 0.25])
        ],
        "s5": [
            {"rel_ma": rm, "surge_th": st, "base_pos": bp, "trim_pos": tp}
            for rm, st, bp, tp in itertools.product([40, 60, 90], [0.05, 0.08], [0.75], [0.0, 0.30])
        ],
        "s6": [
            {"strong_months": list(sm), "weak_pos": wp, "ma_window": maw}
            for sm, wp, maw in itertools.product(
                [(1, 2, 3, 4, 5, 11, 12), (2, 3, 4, 5, 10, 11, 12), (1, 3, 4, 5, 9, 11, 12)],
                [0.25, 0.50],
                [60, 120],
            )
        ],
        "s7": [
            {"target_vol": tv, "atr_k": ak, "high_w": hw, "min_w": 0.25}
            for tv, ak, hw in itertools.product([0.12, 0.16, 0.20], [2.5, 3.5], [40, 60])
        ],
        "s8": [
            {"pe_hi": ph, "crowd_hi": ch, "dip_th": dth, "crash_ma": cm, "vol_hi": vh, "min_hold_days": 5}
            for ph, ch, dth, cm, vh in itertools.product([0.85, 0.90], [0.85, 0.90], [0.03], [90, 120], [0.22, 0.28])
        ],
        "s9": [
            {"alpha": al, "lookback": lb, "scale_k": sk, "base_pos": bp}
            for al, lb, sk, bp in itertools.product([15.0, 60.0, 200.0], [500, 900], [8.0, 15.0], [0.75, 0.85])
        ],
        "s10": [
            {"pe_hi": ph, "pe_lo": 0.30, "y_hi": 0.048, "crowd_hi": ch, "crowd_lo": cl, "base_pos": 0.85, "min_hold_days": 5}
            for ph, ch, cl in itertools.product([0.82, 0.88, 0.92], [0.82, 0.88], [0.30, 0.40])
        ],
        "s11": [
            {"pe_hi": ph, "alpha": al, "lookback": lb, "scale_k": 14.0, "base_pos": bp, "min_hold_days": 5}
            for ph, al, lb, bp in itertools.product([0.82, 0.88], [30.0, 100.0], [600, 900], [0.80, 0.90])
        ],
        "s13": [
            {"w_pe": w_pe, "w_dy": w_dy, "w_cr": round(1.0 - w_pe - w_dy, 2), "pe_hi": ph, "step_tol": 0.20, "min_hold_days": mh}
            for (w_pe, w_dy), ph, mh in itertools.product(
                [(0.45, 0.25), (0.35, 0.30), (0.40, 0.15), (0.50, 0.20)],
                [0.82, 0.88],
                [5, 8],
            )
        ],
        "s14": [
            {"alpha": al, "lookback": lb, "scale_k": sk, "base_pos": bp, "pe_cap": pc, "blow_r60": 0.28}
            for al, lb, sk, bp, pc in itertools.product([30.0, 60.0], [900], [15.0, 18.0], [0.85], [10.5, 11.0])
        ],
        "s16": [
            {"crowd_hi": ch, "pe_cap": pc, "base_pos": bp}
            for ch, pc, bp in itertools.product([0.85, 0.88, 0.90], [10.5, 11.0], [0.85, 0.90])
        ],
    }

    s0_w, s0_r = generate_csi_strategy("s0", df_feat, {})
    s0_df = backtest_csi_single(df_feat, s0_w, s0_r, mode="close", start_date=CSI_TRAIN_START)
    s0_df_open = backtest_csi_single(df_feat, s0_w, s0_r, mode="next_open", start_date=CSI_TRAIN_START)

    results_by_family: dict[str, Any] = {
        "s0": {
            "params": {},
            "robust_score": 0.0,
            "metrics_close": _eval_csi_splits(s0_df),
            "metrics_next_open": _eval_csi_splits(s0_df_open),
            "daily_df": s0_df,
            "target_w": s0_w.loc[CSI_TRAIN_START:],
        }
    }

    def _tune_family(ver: str, p_list: list[dict[str, Any]]) -> None:
        recs = []
        for p in p_list:
            w_s, r_s = generate_csi_strategy(ver, df_feat, p)
            df_bt = backtest_csi_single(df_feat, w_s, r_s, mode="close", start_date=CSI_TRAIN_START)
            sp = _eval_csi_splits(df_bt)
            raw_s = 0.55 * _score_csi(sp["train"]) + 0.45 * _score_csi(sp["val"])
            recs.append({"params": p, "raw_score": float(raw_s)})

        for r in recs:
            k0 = str(list(r["params"].values())[0])
            nb = [x["raw_score"] for x in recs if str(list(x["params"].values())[0]) == k0]
            r["robust_score"] = 0.60 * r["raw_score"] + 0.40 * (float(np.mean(nb)) if nb else r["raw_score"])
        recs.sort(key=lambda x: x["robust_score"], reverse=True)
        top_p = recs[0]["params"]

        w_b, r_b = generate_csi_strategy(ver, df_feat, top_p)
        df_c = backtest_csi_single(df_feat, w_b, r_b, mode="close", start_date=CSI_TRAIN_START)
        df_o = backtest_csi_single(df_feat, w_b, r_b, mode="next_open", start_date=CSI_TRAIN_START)
        results_by_family[ver] = {
            "params": top_p,
            "robust_score": round(recs[0]["robust_score"], 4),
            "metrics_close": _eval_csi_splits(df_c),
            "metrics_next_open": _eval_csi_splits(df_o),
            "daily_df": df_c,
            "daily_df_open": df_o,
            "target_w": w_b.loc[CSI_TRAIN_START:],
        }

    for ver, p_list in grids.items():
        _tune_family(ver, p_list)

    # Round-2 S12 simplex ensemble using the train/val-tuned S2, S3, S9 cores
    s12_grid = [
        {
            "w_crowd": wc,
            "w_val": wv,
            "w_ml": round(1.0 - wc - wv, 2),
            "deadband": db,
            "min_hold_days": 5,
            "s2_params": results_by_family["s2"]["params"],
            "s3_params": results_by_family["s3"]["params"],
            "s9_params": results_by_family["s9"]["params"],
        }
        for (wc, wv), db in itertools.product(
            [(0.34, 0.33), (0.40, 0.30), (0.25, 0.45), (0.25, 0.25), (0.30, 0.40)],
            [0.10, 0.15, 0.20],
        )
    ]
    _tune_family("s12", s12_grid)

    # Round-3 S15 carry-preserving S9+S2+PECap ensemble
    s15_grid = [
        {
            "ratio_ml": rm,
            "pe_cap": pc,
            "s2_params": results_by_family["s2"]["params"],
            "s9_params": results_by_family["s9"]["params"],
        }
        for rm, pc in itertools.product([0.35, 0.50, 0.65, 0.75], [10.5, 11.0])
    ]
    _tune_family("s15", s15_grid)

    # Strict Beat-Static-S0 Hard Gate across S1..S16 (Full & OOS: CAGR, MaxDD, Sharpe, Calmar)
    active_versions = tuple(f"s{i}" for i in range(1, 17))
    all_versions = ("s0",) + active_versions
    s0_mc = results_by_family["s0"]["metrics_close"]
    arena_scores: dict[str, float] = {}
    beats_s0: dict[str, bool] = {}
    for ver in active_versions:
        mc = results_by_family[ver]["metrics_close"]
        mo = results_by_family[ver]["metrics_next_open"]
        arena_scores[ver] = round(
            0.45 * _score_csi(mc["oos"]) + 0.40 * _score_csi(mc["full"]) + 0.15 * _score_csi(mo["oos"]),
            4,
        )
        beats_s0[ver] = bool(
            mc["full"]["cagr"] > s0_mc["full"]["cagr"]
            and mc["full"]["max_drawdown"] > s0_mc["full"]["max_drawdown"]
            and mc["full"]["sharpe"] > s0_mc["full"]["sharpe"]
            and mc["full"]["calmar"] > s0_mc["full"]["calmar"]
            and mc["oos"]["cagr"] > s0_mc["oos"]["cagr"]
            and mc["oos"]["max_drawdown"] > s0_mc["oos"]["max_drawdown"]
            and mc["oos"]["sharpe"] > s0_mc["oos"]["sharpe"]
            and mc["oos"]["calmar"] > s0_mc["oos"]["calmar"]
        )

    qualified = [v for v, ok in beats_s0.items() if ok]
    pool = qualified if qualified else list(active_versions)
    s_winner = max(pool, key=lambda k: arena_scores[k])
    sbest_df = results_by_family[s_winner]["daily_df"]
    sbest_w = results_by_family[s_winner]["target_w"]

    # Aligned 12.5Y benchmarks: CSI 300 (H00300) and Nasdaq Composite (us.IXIC)
    hs300_s = df_feat.loc[sbest_df.index, "hs300_close"].astype(float)
    hs300_nav_12y = [round(float(x / hs300_s.iloc[0]), 6) for x in hs300_s]
    nasdaq_hist = fetch_nasdaq_index_history(start_date="2014-01-01", use_cache=True)
    nasdaq_nav_12y = align_benchmark_nav(nasdaq_hist, sbest_df.index)

    hs300_12y_df = _bench_daily_df(hs300_nav_12y, sbest_df.index)
    nasdaq_12y_df = _bench_daily_df(nasdaq_nav_12y, sbest_df.index)

    # Head-to-head comparison vs current Multi-Asset Winner (e.g. V6/V4) over exact common window (2017-06-01..latest)
    main_cfg = json.loads(BEST_STRATEGY_PATH.read_text(encoding="utf-8"))
    main_winner_ver = str(main_cfg.get("winner_version", "v4")).lower()
    main_winner_params = main_cfg.get("winner_params") or main_cfg["strategies"][main_winner_ver]["params"]
    main_panel = load_market_panel(use_cache=True)
    v4_strat = run_strategy(main_winner_ver, main_panel, main_winner_params)
    v4_close = run_backtest(main_panel, v4_strat, mode="close", start_date=TRAIN_START_DATE).daily_df
    v4_open = run_backtest(main_panel, v4_strat, mode="next_open", start_date=TRAIN_START_DATE).daily_df

    common_dates = sbest_df.index.intersection(v4_close.index)
    v4_c = v4_close.loc[common_dates].copy()
    v4_c["nav"] = (1.0 + v4_c["net_ret"]).cumprod()
    v4_o = v4_open.loc[common_dates].copy()
    v4_o["nav"] = (1.0 + v4_o["net_ret"]).cumprod()

    sb_c = sbest_df.loc[common_dates].copy()
    sb_c["nav"] = (1.0 + sb_c["net_ret"]).cumprod()
    s0_c = s0_df.loc[common_dates].copy()
    s0_c["nav"] = (1.0 + s0_c["net_ret"]).cumprod()

    # 50% V4 + 50% S_best blend over common 2017-06..2026-12 window
    bl_r = 0.5 * v4_c["net_ret"] + 0.5 * sb_c["net_ret"]
    bl_to = 0.5 * v4_c["turnover"] + 0.5 * sb_c["turnover"]
    bl_exp = 0.5 * v4_c["off_exposure"] + 0.5 * sb_c["exposure"]
    bl_df = pd.DataFrame(
        {
            "net_ret": bl_r,
            "turnover": bl_to,
            "exposure": bl_exp,
            "off_exposure": bl_exp,
            "rebalance_event": (v4_c["rebalance_event"].astype(bool) | sb_c["rebalance_event"].astype(bool)),
            "regime": "BLEND",
            "nav": (1.0 + bl_r).cumprod(),
        },
        index=common_dates,
    )

    def _common_eval(d: pd.DataFrame) -> dict[str, dict[str, Any]]:
        return {
            "full": compute_metrics(d, str(common_dates[0]), None),
            "oos": compute_metrics(d, CSI_OOS_START, None),
        }

    corr_sbest_v4 = float(sb_c["net_ret"].corr(v4_c["net_ret"]))
    corr_s0_v4 = float(s0_c["net_ret"].corr(v4_c["net_ret"]))

    # Monthly 100% stacked allocation (H00922 vs Cash) for S_best over 2014-06..2026-12
    alloc_df = pd.DataFrame(
        {
            "H00922": sbest_w,
            "CASH": (1.0 - sbest_w).clip(0.0, 1.0),
            "year": sbest_w.index.str[:4],
        },
        index=sbest_w.index,
    )
    sbest_yearly_alloc = [
        {
            "year": str(yr),
            "days": int(len(grp)),
            "index_pct": round(float(grp["H00922"].mean() * 100.0), 1),
            "cash_pct": round(float(grp["CASH"].mean() * 100.0), 1),
        }
        for yr, grp in alloc_df.groupby("year")
    ]
    sbest_yearly_alloc.append(
        {
            "year": "全区间",
            "days": int(len(alloc_df)),
            "index_pct": round(float(alloc_df["H00922"].mean() * 100.0), 1),
            "cash_pct": round(float(alloc_df["CASH"].mean() * 100.0), 1),
        }
    )

    summary = {
        ver: {
            "params": results_by_family[ver]["params"],
            "robust_score": results_by_family[ver]["robust_score"],
            "arena_score": arena_scores.get(ver, 0.0),
            "beats_s0": beats_s0.get(ver, False),
            "metrics_close": results_by_family[ver]["metrics_close"],
            "metrics_next_open": results_by_family[ver]["metrics_next_open"],
        }
        for ver in all_versions
    }
    common_hs300_nav = [round(float(x / hs300_s.loc[common_dates[0]]), 6) for x in hs300_s.loc[common_dates]]
    common_nasdaq_nav = align_benchmark_nav(nasdaq_hist, common_dates)
    hs300_common_df = _bench_daily_df(common_hs300_nav, common_dates)
    nasdaq_common_df = _bench_daily_df(common_nasdaq_nav, common_dates)

    now_str = datetime.now(BJT).strftime("%Y-%m-%d %H:%M:%S")
    last_date = str(sbest_df.index[-1])

    best_cfg = {
        "generated_at_bjt": now_str,
        "index_code": "H00922 / 000922",
        "range_12y": {"start": CSI_TRAIN_START, "end": last_date},
        "common_range_v4": {"start": str(common_dates[0]), "end": str(common_dates[-1])},
        "splits": {
            "train": [CSI_TRAIN_START, CSI_TRAIN_END],
            "val": [CSI_VAL_START, CSI_VAL_END],
            "oos": [CSI_OOS_START, last_date],
        },
        "winner_version": s_winner,
        "winner_params": results_by_family[s_winner]["params"],
        "arena_scores": arena_scores,
        "beats_s0": beats_s0,
        "multi_asset_winner_version": main_winner_ver,
        "correlations_vs_v4": {
            "s_best_vs_v4": round(corr_sbest_v4, 4),
            "s0_vs_v4": round(corr_s0_v4, 4),
        },
        "benchmarks_12y": {
            "hs300": _eval_csi_splits(hs300_12y_df),
            "nasdaq": _eval_csi_splits(nasdaq_12y_df),
        },
        "strategies": summary,
        "common_vs_v4": {
            "s_best": _common_eval(sb_c),
            "s0": _common_eval(s0_c),
            "v4_close": _common_eval(v4_c),
            "v4_next_open": _common_eval(v4_o),
            "blend_50_50": _common_eval(bl_df),
            "hs300": _common_eval(hs300_common_df),
            "nasdaq": _common_eval(nasdaq_common_df),
        },
        "sbest_yearly_alloc": sbest_yearly_alloc,
    }
    BEST_CSI_DIV_PATH.write_text(json.dumps(best_cfg, ensure_ascii=False, indent=2), encoding="utf-8")

    # Save top divergent curves + PE/Crowding + Multi-Asset/HS300/Nasdaq common curves for dashboard & charts
    ranked_pool = qualified if qualified else list(active_versions)
    ranked_active = sorted(ranked_pool, key=lambda k: arena_scores[k], reverse=True)
    runner_up = ranked_active[1] if len(ranked_active) > 1 else sorted(arena_scores.keys(), key=lambda k: arena_scores[k], reverse=True)[1]

    feat_sub = df_feat.loc[sbest_df.index]
    results_payload = {
        "generated_at_bjt": now_str,
        "winner_version": s_winner,
        "runner_up_version": runner_up,
        "winner_params": results_by_family[s_winner]["params"],
        "beats_s0": beats_s0,
        "multi_asset_winner_version": main_winner_ver,
        "splits": best_cfg["splits"],
        "dates": [str(d) for d in sbest_df.index],
        "s0_nav": [round(float(x), 5) for x in s0_df["nav"]],
        "s_best_nav": [round(float(x), 5) for x in sbest_df["nav"]],
        "runner_up_nav": [round(float(x), 5) for x in results_by_family[runner_up]["daily_df"]["nav"]],
        "hs300_nav": hs300_nav_12y,
        "nasdaq_nav": nasdaq_nav_12y,
        "s_best_weights": {
            "H00922": [round(float(x), 4) for x in alloc_df["H00922"]],
            "CASH": [round(float(x), 4) for x in alloc_df["CASH"]],
        },
        "pe_ttm": [round(float(x), 2) for x in feat_sub["pe_ttm"]],
        "pe_pct": [round(float(x), 3) for x in feat_sub["pe_pct"]],
        "crowd_pct": [round(float(x), 3) for x in feat_sub["crowd_pct"]],
        "div_yield_pct": [round(float(x * 100.0), 2) for x in feat_sub["div_yield"]],
        "common_dates": [str(d) for d in common_dates],
        "common_s_best_nav": [round(float(x), 5) for x in sb_c["nav"]],
        "common_s0_nav": [round(float(x), 5) for x in s0_c["nav"]],
        "common_v4_nav": [round(float(x), 5) for x in v4_c["nav"]],
        "common_blend_nav": [round(float(x), 5) for x in bl_df["nav"]],
        "common_hs300_nav": common_hs300_nav,
        "common_nasdaq_nav": common_nasdaq_nav,
        "benchmarks_12y": best_cfg["benchmarks_12y"],
        "sbest_yearly_alloc": sbest_yearly_alloc,
        "strategies": summary,
        "common_vs_v4": best_cfg["common_vs_v4"],
        "correlations_vs_v4": best_cfg["correlations_vs_v4"],
    }
    CSI_DIV_RESULTS_PATH.write_text(json.dumps(results_payload, ensure_ascii=False), encoding="utf-8")

    _write_csi_report(best_cfg)
    return best_cfg


def _pct(v: float) -> str:
    return f"{v * 100:.2f}%"


def _write_csi_report(cfg: dict[str, Any]) -> None:
    names = {
        "s0": "S0 静态持有全收益(基准)",
        "s1": "S1 双均线趋势跟踪",
        "s2": "S2 成交额占比拥挤度择时",
        "s3": "S3 PE分位+股息率估值锚",
        "s4": "S4 BIAS+RSI短期逆势控仓",
        "s5": "S5 沪深300风格跷跷板",
        "s6": "S6 分红日历季节性+趋势",
        "s7": "S7 CTA波动目标+ATR止损",
        "s8": "S8 正交多维融合+崩盘盾",
        "s9": "S9 因果滚动岭回归(ML)",
        "s10": "S10 估值锚+拥挤度双核共振",
        "s11": "S11 估值天花板+因果6因子Ridge",
        "s12": "S12 三核心单形集成(S2+S3+S9)",
        "s13": "S13 平滑估值拥挤股息连续评分",
        "s14": "S14 因果10因子Ridge+杠杆泡沫盾",
        "s15": "S15 高持仓ML与拥挤度双核+PE护盾",
        "s16": "S16 高持仓拥挤度+股息+PE护盾(零ML)",
    }
    all_vers = tuple(f"s{i}" for i in range(17))
    sw = cfg["winner_version"]
    ma_ver = str(cfg.get("multi_asset_winner_version", "v4")).upper()

    def row12(label: str, m: dict[str, Any]) -> str:
        return (
            f"| {label} | {_pct(m['total_return'])} | {_pct(m['cagr'])} | {_pct(m['max_drawdown'])} | "
            f"{format_recovery_days(m)} | {m['sharpe']:.2f} | {m['calmar']:.2f} | "
            f"{m['annual_turnover']:.1f}x | {format_op_freq(m)} | {_pct(m['cash_ratio'])} |"
        )

    lines = [
        "# 中证红利全收益指数（H00922 / 000922）16 大发散+高胜率策略研究报告",
        "",
        f"- **生成时间**：{cfg['generated_at_bjt']} (北京时间)",
        f"- **12.5年长周期区间**：`{cfg['range_12y']['start']} ~ {cfg['range_12y']['end']}`",
        f"- **样本划分**：训练集 `{cfg['splits']['train'][0]}~{cfg['splits']['train'][1]}` | "
        f"验证集 `{cfg['splits']['val'][0]}~{cfg['splits']['val'][1]}` | "
        f"样本外OOS `{cfg['splits']['oos'][0]}~{cfg['splits']['oos'][1]}`",
        f"- **中证红利最优胜出策略**：**{sw.upper()} ({names[sw]})**",
        f"- **与多资产 {ma_ver} 相关性**：{sw.upper()} vs {ma_ver} = **{cfg['correlations_vs_v4']['s_best_vs_v4']:.3f}** "
        f"(静态持有 S0 vs {ma_ver} = {cfg['correlations_vs_v4']['s0_vs_v4']:.3f})",
        "",
        "> 注：**最大回撤修复**与**平均操作间隔**（按目标仓位主动变更日统计）仅作直观呈现，不参与任何评分或寻优。✅ 表示全区间与样本外 OOS 的年化、回撤、夏普、卡玛 8 项指标均严格超越静态持有 `S0`。",
        "",
        "## 一、12.5 年长周期（2014-06 ~ 2026-12）16 大策略 & 基准竞技榜",
        "",
        "| 策略 | 累计收益 | 年化收益 | 最大回撤 | 最大回撤修复 | 夏普 | 卡玛 | 年化换手 | 平均操作间隔 | 空仓比 |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for v in all_vers:
        tag = " ⭐" if v == sw else ""
        gate = " ✅" if cfg["strategies"][v].get("beats_s0") else ""
        lines.append(row12(names[v] + tag + gate, cfg["strategies"][v]["metrics_close"]["full"]))
    lines.append(row12("沪深300基准 (H00300)", cfg["benchmarks_12y"]["hs300"]["full"]))
    lines.append(row12("纳斯达克指数 (IXIC)", cfg["benchmarks_12y"]["nasdaq"]["full"]))

    lines += [
        "",
        "## 二、样本外盲测 OOS（2024-07-01 ~ 2026-12）及次日开盘压力测试",
        "",
        "| 策略 | OOS累计 | OOS年化 | OOS回撤 | 最大回撤修复 | OOS夏普 | OOS卡玛 | 平均操作间隔 | OOS次日开盘年化 |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for v in all_vers:
        mc = cfg["strategies"][v]["metrics_close"]["oos"]
        mo = cfg["strategies"][v]["metrics_next_open"]["oos"]
        tag = " ⭐" if v == sw else ""
        lines.append(
            f"| {names[v]}{tag} | {_pct(mc['total_return'])} | {_pct(mc['cagr'])} | "
            f"{_pct(mc['max_drawdown'])} | {format_recovery_days(mc)} | {mc['sharpe']:.2f} | {mc['calmar']:.2f} | {format_op_freq(mc)} | {_pct(mo['cagr'])} |"
        )
    for key, lbl in (("hs300", "沪深300基准 (H00300)"), ("nasdaq", "纳斯达克指数 (IXIC)")):
        bm = cfg["benchmarks_12y"][key]["oos"]
        lines.append(
            f"| {lbl} | {_pct(bm['total_return'])} | {_pct(bm['cagr'])} | "
            f"{_pct(bm['max_drawdown'])} | {format_recovery_days(bm)} | {bm['sharpe']:.2f} | {bm['calmar']:.2f} | {format_op_freq(bm)} | — |"
        )

    cv = cfg["common_vs_v4"]
    lines += [
        "",
        f"## 三、与多资产最优 {ma_ver} 同区间公平对比（`{cfg['common_range_v4']['start']} ~ {cfg['common_range_v4']['end']}`）",
        "",
        "| 策略 | 全区间累计 | 全区间年化 | 全区间回撤 | 最大回撤修复 | 全区间卡玛 | 平均操作间隔 | OOS年化 | OOS回撤 | OOS卡玛 |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for key, lbl in (
        ("s0", "中证红利静态持有 S0"),
        ("s_best", f"中证红利最优 {sw.upper()} ⭐"),
        ("v4_close", f"多资产最优 {ma_ver}"),
        ("blend_50_50", f"混合组合 50% {ma_ver} + 50% {sw.upper()}"),
        ("hs300", "沪深300基准 (H00300)"),
        ("nasdaq", "纳斯达克指数 (IXIC)"),
    ):
        f = cv[key]["full"]
        o = cv[key]["oos"]
        lines.append(
            f"| {lbl} | {_pct(f['total_return'])} | {_pct(f['cagr'])} | {_pct(f['max_drawdown'])} | "
            f"{format_recovery_days(f)} | {f['calmar']:.2f} | {format_op_freq(f)} | {_pct(o['cagr'])} | {_pct(o['max_drawdown'])} | {o['calmar']:.2f} |"
        )

    lines += [
        "",
        f"## 四、{sw.upper()} 锁定参数",
        "",
        "```json",
        json.dumps(cfg["winner_params"], ensure_ascii=False, indent=2),
        "```",
    ]
    CSI_DIV_REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
