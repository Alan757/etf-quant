"""100,000 RMB 8-strategy live tail-session paper trading engine + pure SMTP email alerts.

Tracks 7 live trading accounts (100,000 RMB each) + 3 pure weighted composite curves vs 5 live benchmarks:
  1. m1_daily       - 日频冠军 (M1-SlopeR2+智能溢价替代)
  2. m4_weekly      - 周频冠军 (M4-自适应核卫, 仅周五或满5交易日调仓)
  3. s15_dividend   - 中证红利冠军 (S15, 映射场内 515180 中证红利ETF)
  4. ah_div20       - 原生高股息 Top4(双护盾: 静态20龙头 + 广度+24/18%急杀熔断)
  5. combo_m4_ah    - ⭐ 原生双核组合 50/50 (50% ②M4 + 50% ④原生高股息, 60/40再平衡)
  6. hs300_div20    - 沪深300高股息 Top4(Pro: 1/5月动态20池 + P1回撤刹车 + 22/16%急杀熔断)
  7. combo_m4_hs300 - 🚀 双核组合 Pro 50/50 (50% ②M4 + 50% ⑥沪深300高股息Pro, 60/40再平衡)
  8. combo_ultra    - 💎 双核 Ultra 中频错峰 50/50 (核周五+卫三五·6%防碎单·无长债: 50% m4_ultra_wf + 50% hs300_ultra, 60/40再平衡)

Benchmarks normalized to 100,000 RMB on Day 1:
  bench_513100 (纳指ETF 513100), bench_ixic (纳斯达克综指 IXIC),
  bench_510300 (沪深300ETF 510300), bench_515180 (中证红利ETF 515180),
  bench_513500 (标普500ETF 513500).
"""

from __future__ import annotations

import html
import json
import os
import smtplib
import subprocess
import threading
import time
from datetime import datetime, timedelta, timezone
from email.header import Header
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from typing import Any

import numpy as np
import pandas as pd

from etf_quant.ah_data_fetcher import AH_CACHE_DIR, ASSET_MAP
from etf_quant.all_weather import BEST_ALL_WEATHER_PATH, _build_weekly_mask, generate_all_weather_strategy
from etf_quant.config import (
    BJT,
    COMMISSION_RATE,
    CONFIG_DIR,
    CSI_DIV_ETF_CODE,
    ETF_MAP,
    ETF_UNIVERSE,
    INITIAL_PAPER_CAPITAL,
    LOT_SIZE,
    MIN_COMMISSION_RMB,
    PAPER_DIR,
    TRADABLE_CODES,
    ensure_dirs,
)
from etf_quant.csi_dividend import generate_csi_strategy, load_csi_dividend_dataset
from etf_quant.data_fetcher import (
    build_live_panel,
    fetch_nasdaq_index_history,
    fetch_realtime_quotes,
    validate_live_quotes,
)
from etf_quant.data_health import record_data_issue, reset_data_health, summarize_data_health
from etf_quant.io_utils import atomic_to_csv, atomic_write_json

# Legacy single-strategy paths kept exported for backward compatibility
STATE_PATH = PAPER_DIR / "portfolio_state.json"
EQUITY_PATH = PAPER_DIR / "equity_curve.csv"
TRADES_PATH = PAPER_DIR / "trades.csv"
SNAPSHOTS_PATH = PAPER_DIR / "daily_snapshots.csv"

# Active 7-account (+3 50/50 composites) 100,000 RMB live ledger paths
MULTI_STATE_PATH = PAPER_DIR / "multi_state.json"
MULTI_EQUITY_PATH = PAPER_DIR / "multi_equity_curve.csv"
MULTI_DECISIONS_PATH = PAPER_DIR / "multi_decisions.csv"
MULTI_TRADES_PATH = PAPER_DIR / "multi_trades.csv"

BEST_CSI_DIV_PATH = CONFIG_DIR / "best_csi_dividend.json"
STOCK_STAMP_DUTY_RATE = 0.0005    # A-share sell-side stamp duty (0.05%); ETFs are exempt
MAX_STOCK_LOT_COST_RMB = 30000.0  # Hard affordability ceiling: 1 lot > 30k RMB (e.g. 贵州茅台) never rounded up/filled
FLEX_ONE_LOT_MAX_RATIO = 1.45     # Allow rounding 0 -> 1 lot when lot_cost <= 1.45x target value (stops sell->rebuy churn)
M4_MICRO_REBAL_MIN_RMB = 2000.0   # Strategy 2 (M4) micro-rebalance floor (RMB) on same-ETF holds
M4_MICRO_REBAL_MIN_RATIO = 0.02   # Strategy 2 (M4) micro-rebalance band (2.0% of account equity)
M4_ULTRA_MICRO_REBAL_MIN_RMB = 2000.0   # Strategy 8 ETF leg micro-rebalance floor (RMB) on same-ETF holds
M4_ULTRA_MICRO_REBAL_MIN_RATIO = 0.06   # Strategy 8 ETF leg 6.0% damper (core-Fri + sat-WedFri, WRC dCalmar p=0.078)
HS300_MICRO_REBAL_MIN_RMB = 2000.0   # Strategy 6 (HS300-Pro) micro-rebalance floor (RMB) on kept stocks
HS300_MICRO_REBAL_MIN_RATIO = 0.10   # Strategy 6 (HS300-Pro) 10% drift deadband on kept stocks (ordinary rebalances)

STRATEGY_SPECS: list[tuple[str, str]] = [
    ("m1_daily", "日频冠军 M1"),
    ("m4_weekly", "周频冠军 M4"),
    ("s15_dividend", "红利冠军 S15"),
    ("ah_div20", "高股息 Top4(双护盾)"),
    ("hs300_div20", "沪深300高股息 Top4(Pro)"),
    ("m4_ultra_wf", "⑧-ETF腿 M4-Ultra中频错峰"),
    ("hs300_ultra", "⑧-股票腿 HS300-Ultra"),
]

# Pure weighted composite curves (NO separate holdings/trades/decisions)
COMBO_SPEC: tuple[str, str, str] = (
    "combo_m4_ah",
    "双核组合 50/50",
    "50% 周频冠军M4 + 50% 高股息Top4(双护盾)",
)
COMBO_V2_SPEC: tuple[str, str, str] = (
    "combo_m4_hs300",
    "双核组合 Pro 50/50",
    "50% 周频冠军M4 + 50% 沪深300高股息Top4(Pro)",
)
COMBO_ULTRA_SPEC: tuple[str, str, str] = (
    "combo_ultra",
    "双核 Ultra 中频错峰 50/50",
    "50% ⑧-ETF腿(核周五+卫三五·6%防碎单) + 50% ⑧-股票腿(HS300-Ultra)",
)
COMBO_REBAL_NEAR_BAND = 0.05   # Soft top-banner hint on existing emails when >= 55/45 (< 60/40); no subject change, no extra email
COMBO_REBAL_BAND = 0.10        # Alert when |w_m4 - 0.50| >= 10% (i.e. >= 60/40 or <= 40/60)
COMBO_REBAL_CLEAR_BAND = 0.08  # Clear hysteresis latch once ratio returns inside 58/42

BENCH_SPECS: list[tuple[str, str, str]] = [
    ("bench_513100", "sh513100", "纳指ETF (513100)"),
    ("bench_513500", "sh513500", "标普500ETF (513500)"),
    ("bench_510300", "sh510300", "沪深300ETF (510300)"),
    ("bench_515180", CSI_DIV_ETF_CODE, "中证红利ETF (515180)"),
]

BENCH_DISPLAY_ORDER: list[tuple[str, str, str]] = [
    ("bench_513100", "静态持有 纳指ETF(513100)", "100% 513100"),
    ("bench_ixic", "静态持有 纳斯达克综指(IXIC)", "指数基准"),
    ("bench_510300", "静态持有 沪深300ETF(510300)", "100% 510300"),
    ("bench_515180", "静态持有 中证红利ETF(515180)", "100% 515180"),
    ("bench_513500", "静态持有 标普500ETF(513500)", "100% 513500"),
]


def _is_etf_code(code: str) -> bool:
    c = str(code).strip().lower()
    return c in ETF_MAP or c == CSI_DIV_ETF_CODE


def _etf_name(code: str) -> str:
    if code == CSI_DIV_ETF_CODE:
        return "中证红利ETF"
    if code in ETF_MAP:
        return ETF_MAP[code].name
    if code in ASSET_MAP:
        return ASSET_MAP[code].name
    try:
        from etf_quant.hs300_div_fetcher import lookup_hs300_stock_name

        nm = lookup_hs300_stock_name(code)
        if nm:
            return nm
    except Exception:
        pass
    return code


def _ensure_pos_lots(pos: dict[str, Any], default_buy_date: str) -> list[dict[str, Any]]:
    lots = pos.get("lots")
    if isinstance(lots, list) and lots:
        return lots
    sh = int(pos.get("shares", 0))
    lots = [{"buy_date": default_buy_date, "shares": sh, "unpaid_dps": 0.0}] if sh > 0 else []
    pos["lots"] = lots
    return lots


def _calc_fifo_div_tax(
    pos: dict[str, Any],
    sell_sh: int,
    sell_date: str,
    default_buy_date: str = "2026-12-18",
) -> float:
    """Compute CSDC FIFO differential dividend tax on stock sell (<=30d:20%, 31-365d:10%, >365d:0%)."""
    lots = _ensure_pos_lots(pos, default_buy_date)
    if sell_sh <= 0 or not lots:
        return 0.0
    try:
        sell_dt = datetime.strptime(sell_date[:10], "%Y-%m-%d").date()
    except Exception:
        return 0.0
    to_sell = int(sell_sh)
    total_tax = 0.0
    new_lots: list[dict[str, Any]] = []
    for lot in lots:
        l_sh = int(lot.get("shares", 0))
        if l_sh <= 0:
            continue
        if to_sell <= 0:
            new_lots.append(lot)
            continue
        take = min(l_sh, to_sell)
        rem = l_sh - take
        to_sell -= take
        unpaid_dps = float(lot.get("unpaid_dps", 0.0) or 0.0)
        if unpaid_dps > 0.0:
            try:
                buy_dt = datetime.strptime(str(lot.get("buy_date", default_buy_date))[:10], "%Y-%m-%d").date()
                hold_days = (sell_dt - buy_dt).days
            except Exception:
                hold_days = 100
            rate = 0.20 if hold_days <= 30 else (0.10 if hold_days <= 365 else 0.00)
            total_tax += take * unpaid_dps * rate
        if rem > 0:
            new_lots.append({"buy_date": str(lot.get("buy_date", default_buy_date))[:10], "shares": rem, "unpaid_dps": unpaid_dps})
    pos["lots"] = new_lots
    return round(total_tax, 2)


def _credit_stock_dividends(
    acct: dict[str, Any],
    trade_date: str,
    prev_run_date: str,
    default_buy_date: str = "2026-12-18",
) -> list[str]:
    """Automatically credit cash dividends for held A-share stocks on ex-dividend dates & accrue FIFO unpaid DPS."""
    credited_keys: list[str] = acct.setdefault("credited_dividends", [])
    notes: list[str] = []
    for code, pos in list(acct.get("positions", {}).items()):
        shares = int(pos.get("shares", 0))
        if shares <= 0 or len(code) < 8 or _is_etf_code(code):
            continue
        div_path = AH_CACHE_DIR / f"div_{code[2:]}.csv"
        try:
            from etf_quant.hs300_div_fetcher import HS300_DIV_CACHE_DIR

            hs_div_path = HS300_DIV_CACHE_DIR / f"div_{code[2:]}.csv"
            if hs_div_path.exists() and hs_div_path.stat().st_size > 20:
                div_path = hs_div_path
        except Exception:
            pass
        if not div_path.exists():
            continue
        try:
            ddf = pd.read_csv(div_path)
            if ddf.empty or "ex_date" not in ddf.columns or "dps_rmb" not in ddf.columns:
                continue
            for _, row in ddf.iterrows():
                ex_dt = str(row["ex_date"])[:10]
                raw_dps = row["dps_rmb"]
                dps = float(raw_dps) if pd.notna(raw_dps) else 0.0
                if (not np.isfinite(dps)) or dps <= 0 or len(ex_dt) != 10:
                    continue
                in_win = (prev_run_date < ex_dt <= trade_date) if prev_run_date else (ex_dt == trade_date)
                dkey = f"{code}:{ex_dt}"
                if in_win and dkey not in credited_keys:
                    amt = round(shares * dps, 2)
                    acct["cash"] = round(float(acct["cash"]) + amt, 2)
                    for lot in _ensure_pos_lots(pos, default_buy_date):
                        lot["unpaid_dps"] = round(float(lot.get("unpaid_dps", 0.0) or 0.0) + dps, 6)
                    credited_keys.append(dkey)
                    notes.append(f"{_etf_name(code)}分红+{amt:.2f}元({ex_dt})")
        except Exception as exc:
            print(f"Warning: dividend credit check failed for {code}: {exc}")
    return notes


def _credit_etf_dividends(
    acct: dict[str, Any],
    trade_date: str,
    prev_run_date: str,
    etf_dfs: dict[str, pd.DataFrame | None],
) -> list[str]:
    """Automatically credit tax-free cash dividends for held ETFs on ex-dividend dates."""
    if not prev_run_date or not trade_date or prev_run_date >= trade_date:
        return []
    credited_keys: list[str] = acct.setdefault("credited_dividends", [])
    notes: list[str] = []
    for code, pos in list(acct.get("positions", {}).items()):
        shares = int(pos.get("shares", 0))
        if shares <= 0 or not _is_etf_code(code):
            continue
        df = etf_dfs.get(code)
        if df is None or df.empty or not all(col in df.columns for col in ("date", "raw_close", "close")):
            continue
        try:
            work = df[["date", "raw_close", "close"]].copy()
            work["date"] = work["date"].astype(str).str[:10]
            work = work.drop_duplicates(subset=["date"], keep="last").set_index("date")
            if prev_run_date not in work.index or trade_date not in work.index:
                continue
            prev_raw = float(work.loc[prev_run_date, "raw_close"])
            cur_raw = float(work.loc[trade_date, "raw_close"])
            prev_hfq = float(work.loc[prev_run_date, "close"])
            cur_hfq = float(work.loc[trade_date, "close"])
            if not all(np.isfinite(x) and x > 0.0 for x in (prev_raw, cur_raw, prev_hfq, cur_hfq)):
                continue
            hfq_ret = cur_hfq / prev_hfq - 1.0
            raw_ret = cur_raw / prev_raw - 1.0
            dps = prev_raw - cur_raw * (prev_hfq / cur_hfq)
            key = f"etf_div:{code}:{trade_date}"
            if 0.005 <= dps <= 0.15 * prev_raw and abs(hfq_ret - raw_ret) >= 0.003 and key not in credited_keys:
                amt = round(shares * dps, 2)
                acct["cash"] = round(float(acct["cash"]) + amt, 2)
                credited_keys.append(key)
                notes.append(f"{_etf_name(code)}现金分红+{amt:.2f}元(免税,{trade_date})")
        except Exception as exc:
            print(f"Warning: ETF dividend credit check failed for {code}: {exc}")
    return notes


def _calc_commission(amount: float) -> float:
    return round(max(amount * COMMISSION_RATE, MIN_COMMISSION_RMB), 2)


def _format_weight_dict(w: dict[str, float]) -> str:
    items = sorted(((c, float(v)) for c, v in w.items() if float(v) >= 0.01), key=lambda x: -x[1])
    parts = [f"{_etf_name(c)}({c[2:]}) {v*100:.0f}%" for c, v in items]
    cash = max(0.0, 1.0 - sum(v for _, v in items))
    if cash >= 0.01:
        parts.append(f"现金 {cash*100:.0f}%")
    return " + ".join(parts) if parts else "100% 现金"


def _format_actual_holdings(positions: dict[str, dict[str, Any]], cash: float, total_equity: float) -> str:
    if total_equity <= 0:
        return "100% 现金"
    items = sorted(
        ((c, float(p["shares"]) * float(p.get("last_price", p["avg_cost"]))) for c, p in positions.items()),
        key=lambda x: -x[1],
    )
    parts = [f"{_etf_name(c)}({c[2:]}) {mv/total_equity*100:.0f}%" for c, mv in items if mv > 1.0]
    if cash / total_equity >= 0.01 or not parts:
        parts.append(f"现金 {max(0.0, cash/total_equity*100):.0f}%")
    return " + ".join(parts)


def _format_actual_holdings_detail(positions: dict[str, dict[str, Any]], cash: float, total_equity: float) -> str:
    if total_equity <= 0:
        return f"现金 {cash:,.0f}元 (100%)"
    items = sorted(
        ((c, int(p["shares"]), float(p["shares"]) * float(p.get("last_price", p["avg_cost"]))) for c, p in positions.items()),
        key=lambda x: -x[2],
    )
    parts = [f"{_etf_name(c)}({c[2:]}) {sh:,}股 ({mv/total_equity*100:.1f}%)" for c, sh, mv in items if sh > 0]
    if cash >= 1.0 or not parts:
        parts.append(f"现金 {cash:,.2f}元 ({max(0.0, cash/total_equity*100):.1f}%)")
    return " + ".join(parts)


def _append_csv(
    path,
    rows: list[dict[str, Any]],
    columns: list[str],
    *,
    dedup_cols: list[str] | None = None,
    keep_last_dates: int | None = None,
    date_col: str = "date",
) -> None:
    if not rows:
        return
    new_df = pd.DataFrame(rows, columns=columns)
    if path.exists() and path.stat().st_size > 0:
        old_df = pd.read_csv(path)
        combined = pd.concat([old_df, new_df], ignore_index=True)
    else:
        combined = new_df
    if dedup_cols and all(c in combined.columns for c in dedup_cols):
        combined = combined.drop_duplicates(subset=dedup_cols, keep="last").reset_index(drop=True)
    if keep_last_dates and date_col in combined.columns:
        uniq = sorted(combined[date_col].astype(str).unique())
        if len(uniq) > keep_last_dates:
            keep = set(uniq[-keep_last_dates:])
            combined = combined[combined[date_col].astype(str).isin(keep)].reset_index(drop=True)
    atomic_to_csv(combined, path)


def _reset_multi_ledger() -> None:
    for p in (
        MULTI_STATE_PATH,
        MULTI_EQUITY_PATH,
        MULTI_DECISIONS_PATH,
        MULTI_TRADES_PATH,
        SNAPSHOTS_PATH,
    ):
        if p.exists():
            p.unlink()


def _init_account(capital: float = INITIAL_PAPER_CAPITAL) -> dict[str, Any]:
    return {
        "initial_capital": capital,
        "cash": round(capital, 2),
        "positions": {},  # code -> {"code", "name", "shares", "avg_cost", "last_price"}
        "peak_equity": round(capital, 2),
        "prev_equity": round(capital, 2),
        "last_regime": "CASH",
        "last_target_weights": {},
        "last_reason": "",
    }


def _load_or_init_multi_state() -> dict[str, Any]:
    if MULTI_STATE_PATH.exists():
        return json.loads(MULTI_STATE_PATH.read_text(encoding="utf-8"))
    state = {
        "initial_capital": INITIAL_PAPER_CAPITAL,
        "start_date": "",
        "last_run_date": "",
        "bench_state": {},  # bench_key -> {"base_px", "prev_val", "peak_val"}
        "accounts": {sid: _init_account(INITIAL_PAPER_CAPITAL) for sid, _ in STRATEGY_SPECS},
    }
    MULTI_STATE_PATH.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    return state


def _load_strategy_configs() -> tuple[dict[str, Any], dict[str, Any]]:
    aw_cfg = json.loads(BEST_ALL_WEATHER_PATH.read_text(encoding="utf-8"))
    csi_cfg = json.loads(BEST_CSI_DIV_PATH.read_text(encoding="utf-8"))
    return aw_cfg, csi_cfg


def _compute_live_s15_signal(
    live_date: str,
    quotes: dict[str, dict[str, Any]],
    csi_cfg: dict[str, Any],
) -> tuple[float, str, float, float, str]:
    """Compute strictly causal live S15 weight + diagnostics (PE-TTM, crowd_pct, note)."""
    df = load_csi_dividend_dataset(use_cache=True).copy()

    # Append a causal live tail row if today's trading date is newer than CSI index cache
    last_csi_date = str(df.index[-1])[:10]
    q_div = quotes.get(CSI_DIV_ETF_CODE)
    q_300 = quotes.get("sh510300")
    if live_date > last_csi_date and q_div and q_div["price"] > 0:
        prev_row = df.iloc[-1].copy()
        div_ret = (q_div["price"] / q_div["prev_close"] - 1.0) if q_div["prev_close"] > 0 else 0.0
        hs_ret = (q_300["price"] / q_300["prev_close"] - 1.0) if (q_300 and q_300["prev_close"] > 0) else 0.0
        new_row = prev_row.copy()
        new_row["tr_close"] = float(prev_row["tr_close"]) * (1.0 + div_ret)
        new_row["p_close"] = float(prev_row["p_close"]) * (1.0 + div_ret)
        open_ret = (q_div["open"] / q_div["prev_close"] - 1.0) if (q_div["prev_close"] > 0 and q_div["open"] > 0) else 0.0
        new_row["tr_open"] = float(prev_row["tr_close"]) * (1.0 + open_ret)
        new_row["tr_high"] = max(new_row["tr_open"], new_row["tr_close"])
        new_row["tr_low"] = min(new_row["tr_open"], new_row["tr_close"])
        new_row["hs300_close"] = float(prev_row["hs300_close"]) * (1.0 + hs_ret)
        df.loc[live_date] = new_row

        df["ret1"] = df["tr_close"].pct_change().fillna(0.0)
        df["ret20"] = df["tr_close"].pct_change(20).fillna(0.0)
        df["ret60"] = df["tr_close"].pct_change(60).fillna(0.0)
        df["ret20_300"] = df["hs300_close"].pct_change(20).fillna(0.0)
        df["ma20"] = df["tr_close"].rolling(20, min_periods=20).mean()
        df["ma60"] = df["tr_close"].rolling(60, min_periods=60).mean()
        df["ma60_300"] = df["hs300_close"].rolling(60, min_periods=60).mean()
        df["bias20"] = (df["tr_close"] / df["ma20"].clip(lower=1e-6) - 1.0).fillna(0.0)
        df["vol20"] = (df["ret1"].rolling(20, min_periods=10).std() * np.sqrt(252.0)).fillna(0.15)
        df["rel_300"] = np.log(df["tr_close"] / df["hs300_close"].clip(lower=1e-6))
        df["rel300_mom20"] = df["rel_300"].diff(20).fillna(0.0)
        # Preserve exact CSI-unit crowd/PE/div_yield on intraday live tail row
        df.loc[live_date, "crowd_pct"] = float(prev_row["crowd_pct"])
        df.loc[live_date, "pe_ttm"] = float(prev_row["pe_ttm"])
        df.loc[live_date, "pe_pct"] = float(prev_row["pe_pct"])
        df.loc[live_date, "div_yield"] = float(prev_row["div_yield"])

    s15_params = csi_cfg["winner_params"]
    w_s, r_s = generate_csi_strategy("s15", df, s15_params)
    wt = float(np.clip(w_s.iloc[-1], 0.0, 1.0))
    reg = str(r_s.iloc[-1])
    pe_ttm = float(df["pe_ttm"].iloc[-1])
    crowd_pct = float(df["crowd_pct"].iloc[-1])
    last_src_d = str(df.index[-1])[:10]
    note = f"S15目标={wt*100:.0f}% 515180 | PE-TTM={pe_ttm:.2f} | 拥挤分位={crowd_pct*100:.0f}% (基准日:{last_csi_date}, 实盘:{last_src_d})"
    return wt, reg, round(pe_ttm, 3), round(crowd_pct, 4), note


def _rebalance_account(
    acct: dict[str, Any],
    target_weights: dict[str, float],
    quotes: dict[str, dict[str, Any]],
    *,
    sid: str,
    sname: str,
    trade_date: str,
    time_bjt: str,
    reason: str,
    is_stock: bool = False,
    allow_trade: bool = True,
    greedy_fill: bool = False,
    default_buy_date: str = "2026-12-18",
    micro_rebal_min_rmb: float = 500.0,
    micro_rebal_ratio: float = 0.0,
    frozen_codes: set[str] | None = None,
) -> tuple[list[dict[str, Any]], float, float, dict[str, Any], list[str]]:
    """Execute realistic order-book rebalance (SELL at bid1 first, then BUY at ask1, 100-share lots)."""
    positions: dict[str, dict[str, Any]] = acct["positions"]
    cash = float(acct["cash"])

    # Mark positions to current live price and snapshot BEFORE state
    mv_pre = 0.0
    for code, pos in positions.items():
        q = quotes.get(code)
        px = float(q["price"]) if (q and q["price"] > 0) else float(pos.get("last_price", pos["avg_cost"]))
        pos["last_price"] = px
        mv_pre += int(pos["shares"]) * px
    equity_pre = round(cash + mv_pre, 2)
    before_snap = {
        "cash": round(cash, 2),
        "equity": equity_pre,
        "holding_short": _format_actual_holdings(positions, cash, equity_pre),
        "holding_detail": _format_actual_holdings_detail(positions, cash, equity_pre),
    }

    if not allow_trade:
        acct["cash"] = round(cash, 2)
        acct["positions"] = positions
        return [], equity_pre, round(mv_pre, 2), before_snap, []

    # Determine desired shares per code (exact 100-share lots)
    _frozen = set(frozen_codes or ())
    all_codes = sorted(set(positions.keys()) | {c for c, w in target_weights.items() if w >= 0.005})
    tot_tgt_w_all = sum(max(0.0, float(v)) for v in target_weights.values() if float(v) >= 0.005)
    desired_shares: dict[str, int] = {}
    for code in all_codes:
        if code in _frozen:
            desired_shares[code] = int(positions.get(code, {}).get("shares", 0))
            continue
        tw = max(0.0, float(target_weights.get(code, 0.0)))
        q = quotes.get(code)
        if not q or q["price"] <= 0 or tw < 0.005:
            desired_shares[code] = 0
            continue
        code_is_stock = bool(is_stock and not _is_etf_code(code))
        ref_px = float(q["ask1"]) if q.get("ask1", 0.0) > 0 else float(q["price"])
        cur_sh = int(positions.get(code, {}).get("shares", 0))
        target_val = equity_pre * tw
        lot_cost = ref_px * LOT_SIZE
        raw_lots = int(target_val // lot_cost)
        # Flexible 1-lot rounding for moderately high-priced stocks (e.g. 山西汾酒 1.5w/lot):
        # avoids skipping near-threshold buys AND stops sell->greedy-rebuy churn.
        # Hard ceiling blocks ultra-expensive stocks like 贵州茅台 (15.3w/lot > 30k).
        if (
            raw_lots == 0
            and code_is_stock
            and greedy_fill
            and tw >= 0.05
            and lot_cost <= MAX_STOCK_LOT_COST_RMB
            and lot_cost <= target_val * FLEX_ONE_LOT_MAX_RATIO
            and equity_pre > 0
            and (lot_cost / equity_pre) <= min(tw + 0.08, 0.35)
        ):
            raw_lots = 1
        tgt_sh = raw_lots * LOT_SIZE
        # Anti-churn: keep 1 existing extra greedy-filled lot when still near full equity
        # (prevents selling 1 lot only for greedy_fill to immediately buy it back with extra fees/tax).
        if (
            code_is_stock
            and greedy_fill
            and tgt_sh > 0
            and cur_sh == tgt_sh + LOT_SIZE
            and tot_tgt_w_all >= 0.90
            and equity_pre > 0
            and (cur_sh * ref_px / equity_pre) <= min(tw + 0.05, 0.40)
        ):
            tgt_sh = cur_sh
        # Micro-rebalance damper when staying in the same ETF/stock
        eff_micro_band = max(float(micro_rebal_min_rmb), equity_pre * float(micro_rebal_ratio))
        if cur_sh > 0 and tgt_sh > 0 and abs(tgt_sh - cur_sh) * ref_px < eff_micro_band:
            tgt_sh = cur_sh
        elif (
            cur_sh > 0
            and tgt_sh == 0
            and (code_is_stock or tw >= 0.005)
            and float(micro_rebal_ratio) > 0.0
            and abs(cur_sh * ref_px - target_val) < eff_micro_band
        ):
            tgt_sh = cur_sh
        desired_shares[code] = tgt_sh

    cur_shares_map = {c: int(positions.get(c, {}).get("shares", 0)) for c in all_codes}
    orig_desired = dict(desired_shares)
    greedy_added_codes: set[str] = set()

    # Pre-trade net target greedy_fill: fold leftover-cash integer lots into desired_shares
    # BEFORE executing SELL/BUY so SELL 200 + greedy BUY 100 nets cleanly to SELL 100
    # (and SELL 100 + BUY 100 cancels to 0 trades), preserving FIFO dividend-tax lots.
    has_planned_trades = any(abs(desired_shares[c] - cur_shares_map[c]) >= LOT_SIZE for c in all_codes)
    run_pre_greedy = bool(greedy_fill and allow_trade)
    if run_pre_greedy and float(micro_rebal_ratio) > 0.0 and not has_planned_trades and positions:
        eff_micro_band_g = max(float(micro_rebal_min_rmb), equity_pre * float(micro_rebal_ratio))
        if cash < eff_micro_band_g:
            run_pre_greedy = False
    if run_pre_greedy:
        est_cash = float(cash)
        for c in all_codes:
            cur_sh = cur_shares_map[c]
            tgt_sh = desired_shares[c]
            q = quotes.get(c)
            if not q or float(q.get("price", 0.0)) <= 0:
                continue
            if cur_sh - tgt_sh >= LOT_SIZE:
                dn_lim = float(q.get("down_limit", 0.0))
                if dn_lim > 0 and float(q["price"]) <= dn_lim * 1.001:
                    continue
                sell_sh = ((cur_sh - tgt_sh) // LOT_SIZE) * LOT_SIZE
                bid_px = float(q["bid1"]) if float(q.get("bid1", 0.0)) > 0 else float(q["price"])
                amt = round(sell_sh * bid_px, 2)
                c_is_stk = bool(is_stock and not _is_etf_code(c))
                fee = _calc_commission(amt) + (round(amt * STOCK_STAMP_DUTY_RATE, 2) if c_is_stk else 0.0)
                est_cash = round(est_cash + amt - fee, 2)
            elif tgt_sh - cur_sh >= LOT_SIZE:
                up_lim = float(q.get("up_limit", 0.0))
                if up_lim > 0 and float(q["price"]) >= up_lim * 0.999:
                    continue
                buy_sh = ((tgt_sh - cur_sh) // LOT_SIZE) * LOT_SIZE
                ask_px = float(q["ask1"]) if float(q.get("ask1", 0.0)) > 0 else float(q["price"])
                amt = round(buy_sh * ask_px, 2)
                est_cash = round(est_cash - amt - _calc_commission(amt), 2)
        if est_cash > 0.0:
            tot_tgt_w = sum(max(0.0, float(v)) for v in target_weights.values() if float(v) >= 0.005)
            cap_val = equity_pre * min(1.0, tot_tgt_w + 0.02)
            for _ in range(4):
                mv_tmp = sum(
                    int(desired_shares.get(c, 0))
                    * float(quotes.get(c, {}).get("price", positions.get(c, {}).get("last_price", 0.0)))
                    for c in all_codes
                )
                best_pre: tuple[float, str, float] | None = None
                for code, tw_raw in target_weights.items():
                    if code in _frozen:
                        continue
                    tw = max(0.0, float(tw_raw))
                    if tw < 0.005:
                        continue
                    q = quotes.get(code)
                    if not q or float(q.get("price", 0.0)) <= 0:
                        continue
                    up_lim = float(q.get("up_limit", 0.0))
                    if up_lim > 0 and float(q["price"]) >= up_lim * 0.999:
                        continue
                    exec_px = float(q["ask1"]) if float(q.get("ask1", 0.0)) > 0 else float(q["price"])
                    lot_cost = round(exec_px * LOT_SIZE, 2)
                    code_is_stock = bool(is_stock and not _is_etf_code(code))
                    if code_is_stock and lot_cost > MAX_STOCK_LOT_COST_RMB:
                        continue
                    plan_sh = int(desired_shares.get(code, 0))
                    cur_sh = int(cur_shares_map.get(code, 0))
                    if plan_sh < cur_sh:
                        bid_px = float(q["bid1"]) if float(q.get("bid1", 0.0)) > 0 else float(q["price"])
                        need_cash = round(bid_px * LOT_SIZE, 2)
                    else:
                        need_cash = round(lot_cost + _calc_commission(lot_cost), 2)
                    if est_cash < need_cash:
                        continue
                    if mv_tmp + lot_cost > cap_val + 0.25 * lot_cost:
                        continue
                    cur_w = (plan_sh * float(q["price"])) / equity_pre if equity_pre > 0 else 0.0
                    new_w = ((plan_sh + LOT_SIZE) * float(q["price"])) / equity_pre if equity_pre > 0 else 1.0
                    max_single_cap = 0.40 if code_is_stock else 1.00
                    if new_w > min(tw + 0.08, max_single_cap):
                        continue
                    deficit = tw - cur_w
                    if best_pre is None or deficit > best_pre[0]:
                        best_pre = (deficit, code, need_cash)
                if best_pre is None:
                    break
                _, b_code, b_need_cash = best_pre
                desired_shares[b_code] = int(desired_shares.get(b_code, 0)) + LOT_SIZE
                est_cash = round(est_cash - b_need_cash, 2)
                greedy_added_codes.add(b_code)

    executed: list[dict[str, Any]] = []
    skipped_limits: list[str] = []
    sold_codes: set[str] = set()

    # 1. Execute SELLs first so proceeds settle for BUYs
    for code in all_codes:
        cur_sh = int(positions.get(code, {}).get("shares", 0))
        tgt_sh = desired_shares[code]
        diff = cur_sh - tgt_sh
        if diff < LOT_SIZE:
            continue
        q = quotes.get(code)
        if not q or q["price"] <= 0:
            continue
        dn_lim = float(q.get("down_limit", 0.0))
        if dn_lim > 0 and float(q["price"]) <= dn_lim * 1.001:
            skipped_limits.append(f"跌停未卖出 {_etf_name(code)}({code[2:]}) {diff}股")
            continue
        exec_px = float(q["bid1"]) if float(q.get("bid1", 0.0)) > 0 else float(q["price"])
        sell_sh = (diff // LOT_SIZE) * LOT_SIZE
        if sell_sh <= 0:
            continue
        amount = round(sell_sh * exec_px, 2)
        comm = _calc_commission(amount)
        code_is_stock = bool(is_stock and not _is_etf_code(code))
        stamp = round(amount * STOCK_STAMP_DUTY_RATE, 2) if code_is_stock else 0.0
        div_tax = _calc_fifo_div_tax(positions[code], sell_sh, trade_date, default_buy_date) if code_is_stock else 0.0
        total_fee = round(comm + stamp + div_tax, 2)
        avg_cost = float(positions[code]["avg_cost"])
        realized_pnl = round((exec_px - avg_cost) * sell_sh - total_fee, 2)
        tr_reason = reason + (f" [补扣红利税{div_tax:.2f}元]" if div_tax > 0 else "")

        cash = round(cash + amount - total_fee, 2)
        rem_sh = cur_sh - sell_sh
        if rem_sh <= 0:
            positions.pop(code, None)
        else:
            positions[code]["shares"] = rem_sh
            positions[code]["last_price"] = float(q["price"])

        executed.append(
            {
                "date": trade_date,
                "timestamp_bjt": time_bjt,
                "strategy": sid,
                "strategy_name": sname,
                "action": "SELL",
                "code": code,
                "name": _etf_name(code),
                "shares": sell_sh,
                "exec_price": round(exec_px, 4),
                "amount": amount,
                "commission": total_fee,
                "realized_pnl": realized_pnl,
                "reason": tr_reason,
            }
        )
        sold_codes.add(code)

    # 2. Execute BUYs sorted by largest target deficit
    buy_list = []
    for code in all_codes:
        cur_sh = int(positions.get(code, {}).get("shares", 0))
        tgt_sh = desired_shares[code]
        if tgt_sh - cur_sh >= LOT_SIZE:
            buy_list.append((code, tgt_sh - cur_sh))
    buy_list.sort(key=lambda x: -x[1] * float(quotes[x[0]]["price"]))

    for code, need_sh in buy_list:
        q = quotes.get(code)
        if not q or q["price"] <= 0:
            continue
        up_lim = float(q.get("up_limit", 0.0))
        if up_lim > 0 and float(q["price"]) >= up_lim * 0.999:
            skipped_limits.append(f"涨停未买入 {_etf_name(code)}({code[2:]}) {need_sh}股")
            continue
        exec_px = float(q["ask1"]) if float(q.get("ask1", 0.0)) > 0 else float(q["price"])
        max_affordable_lots = int(max(0.0, cash - MIN_COMMISSION_RMB) // (exec_px * LOT_SIZE))
        buy_lots = min(need_sh // LOT_SIZE, max_affordable_lots)
        while buy_lots > 0:
            amt_try = round(buy_lots * LOT_SIZE * exec_px, 2)
            comm_try = _calc_commission(amt_try)
            if amt_try + comm_try <= cash + 1e-6:
                break
            buy_lots -= 1
        if buy_lots <= 0:
            continue
        buy_sh = buy_lots * LOT_SIZE
        amount = round(buy_sh * exec_px, 2)
        comm = _calc_commission(amount)
        cash = round(cash - amount - comm, 2)

        code_is_stock = bool(is_stock and not _is_etf_code(code))
        if code in positions:
            old_sh = int(positions[code]["shares"])
            old_cost = float(positions[code]["avg_cost"])
            new_sh = old_sh + buy_sh
            new_avg = (old_sh * old_cost + amount + comm) / new_sh
            positions[code]["shares"] = new_sh
            positions[code]["avg_cost"] = round(new_avg, 4)
            positions[code]["last_price"] = float(q["price"])
            if code_is_stock:
                lots = _ensure_pos_lots(positions[code], default_buy_date)
                if lots and lots[-1].get("buy_date") == trade_date and float(lots[-1].get("unpaid_dps", 0.0) or 0.0) == 0.0:
                    lots[-1]["shares"] = int(lots[-1]["shares"]) + buy_sh
                else:
                    lots.append({"buy_date": trade_date, "shares": buy_sh, "unpaid_dps": 0.0})
        else:
            positions[code] = {
                "code": code,
                "name": _etf_name(code),
                "shares": buy_sh,
                "avg_cost": round((amount + comm) / buy_sh, 4),
                "last_price": float(q["price"]),
            }
            if code_is_stock:
                positions[code]["lots"] = [{"buy_date": trade_date, "shares": buy_sh, "unpaid_dps": 0.0}]

        buy_reason = (
            reason + " [余钱凑整]"
            if (code in greedy_added_codes and orig_desired.get(code, 0) <= cur_shares_map.get(code, 0))
            else reason
        )
        executed.append(
            {
                "date": trade_date,
                "timestamp_bjt": time_bjt,
                "strategy": sid,
                "strategy_name": sname,
                "action": "BUY",
                "code": code,
                "name": _etf_name(code),
                "shares": buy_sh,
                "exec_price": round(exec_px, 4),
                "amount": amount,
                "commission": comm,
                "realized_pnl": 0.0,
                "reason": buy_reason,
            }
        )

    # 3. Post-execution fallback leftover-cash integer-lot fill (e.g., if a planned BUY hit up_limit)
    # Hard wash-trade guard: NEVER buy back any code that was sold in Step 1.
    run_greedy = bool(greedy_fill and allow_trade)
    if run_greedy and float(micro_rebal_ratio) > 0.0 and not executed and positions:
        eff_micro_band_g = max(float(micro_rebal_min_rmb), equity_pre * float(micro_rebal_ratio))
        if cash < eff_micro_band_g:
            run_greedy = False
    if run_greedy:
        tot_tgt_w = sum(max(0.0, float(v)) for v in target_weights.values() if float(v) >= 0.005)
        cap_val = equity_pre * min(1.0, tot_tgt_w + 0.02)
        for _ in range(4):
            mv_tmp = sum(
                int(p["shares"]) * float(quotes.get(c, {}).get("price", p.get("last_price", p["avg_cost"])))
                for c, p in positions.items()
            )
            best: tuple[float, str, float] | None = None
            for code, tw_raw in target_weights.items():
                if code in sold_codes or code in _frozen:
                    continue
                tw = max(0.0, float(tw_raw))
                if tw < 0.005:
                    continue
                q = quotes.get(code)
                if not q or float(q.get("price", 0.0)) <= 0:
                    continue
                up_lim = float(q.get("up_limit", 0.0))
                if up_lim > 0 and float(q["price"]) >= up_lim * 0.999:
                    continue
                exec_px = float(q["ask1"]) if float(q.get("ask1", 0.0)) > 0 else float(q["price"])
                lot_cost = round(exec_px * LOT_SIZE, 2)
                code_is_stock = bool(is_stock and not _is_etf_code(code))
                if code_is_stock and lot_cost > MAX_STOCK_LOT_COST_RMB:
                    continue
                comm_1 = _calc_commission(lot_cost)
                if cash < lot_cost + comm_1:
                    continue
                if mv_tmp + lot_cost > cap_val + 0.25 * lot_cost:
                    continue
                cur_sh = int(positions.get(code, {}).get("shares", 0))
                cur_w = (cur_sh * float(q["price"])) / equity_pre if equity_pre > 0 else 0.0
                new_w = ((cur_sh + LOT_SIZE) * float(q["price"])) / equity_pre if equity_pre > 0 else 1.0
                max_single_cap = 0.40 if code_is_stock else 1.00
                if new_w > min(tw + 0.08, max_single_cap):
                    continue
                deficit = tw - cur_w
                if best is None or deficit > best[0]:
                    best = (deficit, code, exec_px)
            if best is None:
                break
            _, code, exec_px = best
            q = quotes[code]
            code_is_stock = bool(is_stock and not _is_etf_code(code))
            buy_sh = LOT_SIZE
            amount = round(buy_sh * exec_px, 2)
            comm = _calc_commission(amount)
            cash = round(cash - amount - comm, 2)
            if code in positions:
                old_sh = int(positions[code]["shares"])
                old_cost = float(positions[code]["avg_cost"])
                new_sh = old_sh + buy_sh
                positions[code]["shares"] = new_sh
                positions[code]["avg_cost"] = round((old_sh * old_cost + amount + comm) / new_sh, 4)
                positions[code]["last_price"] = float(q["price"])
                if code_is_stock:
                    lots = _ensure_pos_lots(positions[code], default_buy_date)
                    if lots and lots[-1].get("buy_date") == trade_date and float(lots[-1].get("unpaid_dps", 0.0) or 0.0) == 0.0:
                        lots[-1]["shares"] = int(lots[-1]["shares"]) + buy_sh
                    else:
                        lots.append({"buy_date": trade_date, "shares": buy_sh, "unpaid_dps": 0.0})
            else:
                positions[code] = {
                    "code": code,
                    "name": _etf_name(code),
                    "shares": buy_sh,
                    "avg_cost": round((amount + comm) / buy_sh, 4),
                    "last_price": float(q["price"]),
                }
                if code_is_stock:
                    positions[code]["lots"] = [{"buy_date": trade_date, "shares": buy_sh, "unpaid_dps": 0.0}]
            # Merge into existing BUY record for the same code to keep trade log crisp
            merged = False
            for tr in executed:
                if tr["action"] == "BUY" and tr["code"] == code:
                    tot_sh = int(tr["shares"]) + buy_sh
                    tot_amt = round(float(tr["amount"]) + amount, 2)
                    tr["shares"] = tot_sh
                    tr["amount"] = tot_amt
                    tr["commission"] = round(float(tr["commission"]) + comm, 2)
                    tr["exec_price"] = round(tot_amt / tot_sh, 4)
                    merged = True
                    break
            if not merged:
                executed.append(
                    {
                        "date": trade_date,
                        "timestamp_bjt": time_bjt,
                        "strategy": sid,
                        "strategy_name": sname,
                        "action": "BUY",
                        "code": code,
                        "name": _etf_name(code),
                        "shares": buy_sh,
                        "exec_price": round(exec_px, 4),
                        "amount": amount,
                        "commission": comm,
                        "realized_pnl": 0.0,
                        "reason": reason + " [余钱凑整]",
                    }
                )

    mv_post = 0.0
    for code, pos in positions.items():
        q = quotes.get(code)
        px = float(q["price"]) if (q and q["price"] > 0) else float(pos["last_price"])
        pos["last_price"] = px
        mv_post += int(pos["shares"]) * px
    total_equity = round(cash + mv_post, 2)
    acct["cash"] = round(cash, 2)
    acct["positions"] = positions
    return executed, total_equity, round(mv_post, 2), before_snap, skipped_limits


def _fetch_latest_ixic_close() -> float:
    try:
        q_ix = fetch_nasdaq_index_history(start_date="2014-01-01", use_cache=True)
        return float(q_ix["close"].iloc[-1]) if not q_ix.empty else 0.0
    except Exception as exc:
        print(f"Warning: IXIC live refresh failed: {exc}")
        return 0.0


def _update_bench_metric(
    bench_state: dict[str, dict[str, float]],
    bkey: str,
    live_px: float,
) -> dict[str, float]:
    bs = bench_state.get(bkey)
    if not bs or bs.get("base_px", 0.0) <= 0:
        base_px = live_px if live_px > 0 else 1.0
        bs = {"base_px": base_px, "prev_val": INITIAL_PAPER_CAPITAL, "peak_val": INITIAL_PAPER_CAPITAL}
    base_px = float(bs["base_px"])
    prev_val = float(bs["prev_val"])
    val = round(INITIAL_PAPER_CAPITAL * (live_px / base_px), 2) if (live_px > 0 and base_px > 0) else prev_val
    peak = max(float(bs["peak_val"]), val)
    cum_ret = (val / INITIAL_PAPER_CAPITAL) - 1.0
    daily_ret = (val / prev_val - 1.0) if prev_val > 0 else 0.0
    dd = (val / peak - 1.0) if peak > 0 else 0.0
    bench_state[bkey] = {"base_px": base_px, "prev_val": val, "peak_val": round(peak, 2)}
    return {
        "equity": val,
        "cum_ret": round(cum_ret, 6),
        "daily_ret": round(daily_ret, 6),
        "dd": round(dd, 6),
    }


def run_multi_paper_trade(force: bool = False, reset: bool = False) -> dict[str, Any]:
    """Execute one idempotent daily 100,000 RMB live paper-trading cycle for all 8 strategies."""
    ensure_dirs()
    reset_data_health()
    if reset:
        _reset_multi_ledger()

    state = _load_or_init_multi_state()
    now_pre = datetime.now(BJT)
    today_pre = now_pre.strftime("%Y-%m-%d")
    if not force and not reset and state.get("last_run_date") == today_pre:
        return {
            "status": "SKIPPED_ALREADY_RECORDED",
            "trade_date": today_pre,
            "message": f"今日 ({today_pre}) 已完成模拟盘记账，预检快速跳过。",
        }
    aw_cfg, csi_cfg = _load_strategy_configs()

    # Collect held ETF codes upfront so quote fallback & validation protect all active positions
    etf_priority_codes: list[str] = []
    for sid_p in ("m1_daily", "m4_weekly", "s15_dividend", "m4_ultra_wf"):
        pos_p = (state["accounts"].get(sid_p) or {}).get("positions") or {}
        etf_priority_codes.extend(str(c) for c in pos_p.keys())
    etf_priority_codes = list(dict.fromkeys(etf_priority_codes))

    all_quote_codes = [e.code for e in ETF_UNIVERSE] + [CSI_DIV_ETF_CODE]
    quotes = fetch_realtime_quotes(all_quote_codes, priority_codes=etf_priority_codes)
    req_quote_codes = list(
        dict.fromkeys(
            ["sh510300", "sh513100", "sh513500", "sh518880", "sh511360", "sh515180"] + etf_priority_codes
        )
    )
    validate_live_quotes(quotes, required_codes=req_quote_codes)

    trade_date = quotes["sh510300"]["quote_date"]
    quote_source = quotes["sh510300"].get("source", "tencent")
    now_bjt = datetime.now(BJT)
    today_bjt = now_bjt.strftime("%Y-%m-%d")
    time_str = now_bjt.strftime("%Y-%m-%d %H:%M:%S")
    is_delayed = (now_bjt.hour > 15) or (now_bjt.hour == 15 and now_bjt.minute >= 0)

    if not force and trade_date != today_bjt:
        return {
            "status": "SKIPPED_NON_TRADING_DAY",
            "trade_date": trade_date,
            "message": f"非交易日跳过 (当前北京日期 {today_bjt}, 最新行情日期 {trade_date})",
        }

    if state.get("last_run_date") and trade_date <= state["last_run_date"]:
        return {
            "status": "SKIPPED_ALREADY_RECORDED",
            "trade_date": trade_date,
            "message": f"今日 ({trade_date}) 已完成模拟盘记账，幂等跳过。",
        }

    # Build live market panel covering the 14 universe ETFs (prioritize currently held ETFs)
    panel_quotes = {c: q for c, q in quotes.items() if c in ETF_MAP}
    panel = build_live_panel(panel_quotes, use_cache=True, priority_codes=etf_priority_codes)

    # Generate causal signals for the ETF strategies using ONE shared factor cache
    from etf_quant.all_weather import _prepare_factors as _aw_prepare_factors

    dw_cfg = aw_cfg["daily_winner"]
    ww_cfg = aw_cfg["weekly_winner"]
    aw_cache = _aw_prepare_factors(panel) if (isinstance(panel, dict) and "turnover" in panel) else None
    res_m1 = generate_all_weather_strategy(dw_cfg["family"], panel, dw_cfg["params"], cadence="daily", _cache=aw_cache)
    res_m4 = generate_all_weather_strategy(ww_cfg["family"], panel, ww_cfg["params"], cadence="weekly", _cache=aw_cache)

    def _row_to_w(series: pd.Series) -> dict[str, float]:
        return {c: round(float(series[c]), 4) for c in TRADABLE_CODES if float(series.get(c, 0.0)) >= 0.005}

    w_m1 = _row_to_w(res_m1.weights.iloc[-1])
    w_m4 = _row_to_w(res_m4.weights.iloc[-1])

    # Strategy 2 (M4 weekly): strict weekly-gate lock (trade only on init, Friday/5th-day, or target weight change)
    m4_acct = state["accounts"].setdefault("m4_weekly", _init_account(INITIAL_PAPER_CAPITAL))
    m4_prev_w = m4_acct.get("last_target_weights") or {}
    m4_is_weekly_day = bool(_build_weekly_mask(panel["close"].index)[-1])
    m4_target_changed = any(
        abs(float(w_m4.get(k, 0.0)) - float(m4_prev_w.get(k, 0.0))) > 1e-4
        for k in (set(w_m4) | set(m4_prev_w))
    )
    m4_allow_trade = (not m4_acct.get("positions")) or m4_is_weekly_day or m4_target_changed

    s15_wt, s15_reg, s15_pe, s15_crowd, s15_note = _compute_live_s15_signal(trade_date, quotes, csi_cfg)
    w_s15 = {CSI_DIV_ETF_CODE: round(s15_wt, 4)} if s15_wt >= 0.005 else {}

    prem_513100 = round(float(quotes.get("sh513100", {}).get("premium_pct", 0.0)), 2)
    prem_513500 = round(float(quotes.get("sh513500", {}).get("premium_pct", 0.0)), 2)
    prem_spread = round(prem_513100 - prem_513500, 2)

    # Fault-isolated 4th strategy: A-share High-Dividend 20-Leader Monthly (V5+Gator2-20d)
    prev_run_date = str(state.get("last_run_date", ""))
    ah_acct = state["accounts"].setdefault("ah_div20", _init_account(INITIAL_PAPER_CAPITAL))
    ah_result: dict[str, Any] | None = None
    all_exec_quotes: dict[str, dict[str, Any]] = dict(quotes)
    ah_allow_trade = False
    ah_shield_or_event = False
    w_ah: dict[str, float] = dict(ah_acct.get("last_target_weights") or {})
    ah_reg = str(ah_acct.get("last_regime", "HOLD"))
    ah_reason = str(ah_acct.get("last_reason", ""))
    try:
        from etf_quant.ah_signal_model import run_ah_signal_cycle  # lazy import to avoid circularity

        ah_result = run_ah_signal_cycle(
            force=force,
            send_email=False,
            priority_codes=list((ah_acct.get("positions") or {}).keys()),
        )
        ah_live = ah_result.get("live") or {}
        ah_events = ah_result.get("events") or {}
        ah_sigs = list(ah_live.get("signals") or [])
        for s in ah_sigs:
            px = float(s.get("price", 0.0))
            if px > 0:
                all_exec_quotes[s["code"]] = {
                    "price": px,
                    "bid1": px,
                    "ask1": px,
                    "up_limit": 0.0,
                    "down_limit": 0.0,
                }
        div_notes = _credit_stock_dividends(
            ah_acct,
            trade_date,
            prev_run_date,
            default_buy_date=(state.get("start_date") or "2026-12-18"),
        )
        ah_top = [s for s in ah_sigs if float(s.get("target_weight", 0.0)) >= 0.01]
        w_ah = {s["code"]: round(float(s["target_weight"]), 4) for s in ah_top}
        ev_list = list(ah_events.get("triggered") or [])
        is_rebal_day = str(ah_live.get("signal_date", "")) == str(ah_live.get("last_rebal_date", ""))
        breaker_hit = any("熔断" in x.get("event_type", "") or x.get("code") == "BREAKER" for x in ev_list)
        shield_hit = any("广度护盾" in x.get("event_type", "") or x.get("code") == "SHIELD" for x in ev_list)
        prev_ah_tgt_sum = sum(float(v) for v in (ah_acct.get("last_target_weights") or {}).values())
        cur_ah_tgt_sum = sum(float(v) for v in w_ah.values())
        ah_exp_shift = bool(ah_acct.get("positions")) and abs(cur_ah_tgt_sum - prev_ah_tgt_sum) >= 0.20
        ah_shield_or_event = bool(
            breaker_hit
            or shield_hit
            or ah_exp_shift
            or any(("超涨" in str(x.get("event_type", "")) or "排雷" in str(x.get("event_type", ""))) for x in ev_list)
        )
        ah_allow_trade = (not ah_acct.get("positions")) or bool(ev_list) or is_rebal_day or shield_hit or breaker_hit
        breaker_on = bool(ah_live.get("dvol_breaker_active", False))
        dvol_pct = float(ah_live.get("pool_dvol20_pct", 0.0))
        if any("排雷" in x.get("event_type", "") for x in ev_list):
            ah_reg = "TRAP"
        elif breaker_hit or breaker_on:
            ah_reg = "BREAKER"
        elif shield_hit:
            ah_reg = "SHIELD"
        elif any("超涨" in x.get("event_type", "") for x in ev_list):
            ah_reg = "TRIM"
        elif ev_list or is_rebal_day or not ah_acct.get("positions"):
            ah_reg = "REBAL"
        else:
            ah_reg = "HOLD"
        avg_dy = float(np.mean([s["dy_pct"] for s in ah_top])) if ah_top else 0.0
        cn10y = float((ah_live.get("macro") or {}).get("cn10y", 0.0))
        breadth_pct = float(ah_live.get("breadth_pct", 100.0))
        shield_on = bool(ah_live.get("shield_active", False))
        nxt_d = ah_live.get("days_to_next_rebal", "-")
        shield_txt = "🛡️护盾半仓" if shield_on else "满仓"
        breaker_txt = "🚨熔断清仓0%" if breaker_on else "波动正常"
        ah_reason = (
            f"V5+鳄鱼两精华[20d] Top{len(ah_top)}均息={avg_dy:.2f}% | "
            f"广度={breadth_pct:.0f}%({shield_txt}) | 池下行波动={dvol_pct:.2f}%({breaker_txt}) | "
            f"中债10Y={cn10y:.2f}% | 距下次月度调仓{nxt_d}天"
        )
        if div_notes:
            ah_reason += " | " + "、".join(div_notes)
    except Exception as ah_exc:
        print(f"Warning: AH monthly model failed (isolated): {ah_exc}")
        record_data_issue(
            "ERROR",
            "ah_model",
            "策略④ 原生高股息模型异常（已隔离）",
            f"异常: {str(ah_exc)[:200]}；已维持原仓位估值，不影响ETF策略",
            urgent=True,
        )
        ah_result = {"status": "ERROR", "error": str(ah_exc), "events": {"triggered": []}}
        ah_allow_trade = False
        ah_reason = f"高股息数据异常已隔离(维持原仓位估值): {str(ah_exc)[:80]}"

    # Fault-isolated 6th strategy: HS300 dynamic 20-stock high-dividend Top4 (Pro: P1+Q2 + 22/16% dvol breaker)
    hs_acct = state["accounts"].setdefault("hs300_div20", _init_account(INITIAL_PAPER_CAPITAL))
    hs_ultra_acct = state["accounts"].setdefault("hs300_ultra", _init_account(INITIAL_PAPER_CAPITAL))
    hs_priority_merged = list(
        dict.fromkeys(
            [str(c) for c in (hs_acct.get("positions") or {}).keys()]
            + [str(c) for c in (hs_ultra_acct.get("positions") or {}).keys() if not _is_etf_code(str(c))]
        )
    )
    hs300_result: dict[str, Any] | None = None
    hs_allow_trade = False
    hs_shield_or_event = False
    w_hs: dict[str, float] = dict(hs_acct.get("last_target_weights") or {})
    hs_reg = str(hs_acct.get("last_regime", "HOLD"))
    hs_reason = str(hs_acct.get("last_reason", ""))
    try:
        from etf_quant.hs300_div_model import run_hs300_div_cycle  # lazy import

        hs300_result = run_hs300_div_cycle(
            force=force,
            use_cache=True,
            dry_run=False,
            priority_codes=hs_priority_merged,
        )
        hs_live = hs300_result.get("live") or {}
        hs_events = hs300_result.get("events") or {}
        hs_sigs = list(hs_live.get("signals") or [])
        hs_quotes = hs300_result.get("live_quotes") or {}
        for s in hs_sigs:
            code_s = s["code"]
            px = float(s.get("price", 0.0))
            lq = hs_quotes.get(code_s) or {}
            bid1 = float(lq.get("bid1") or px)
            ask1 = float(lq.get("ask1") or px)
            if px > 0 and code_s not in all_exec_quotes:
                all_exec_quotes[code_s] = {
                    "price": px,
                    "bid1": bid1 if bid1 > 0 else px,
                    "ask1": ask1 if ask1 > 0 else px,
                    "up_limit": 0.0,
                    "down_limit": 0.0,
                }
            elif px > 0 and lq:
                all_exec_quotes[code_s]["bid1"] = bid1 if bid1 > 0 else all_exec_quotes[code_s]["bid1"]
                all_exec_quotes[code_s]["ask1"] = ask1 if ask1 > 0 else all_exec_quotes[code_s]["ask1"]
        hs_div_notes = _credit_stock_dividends(
            hs_acct,
            trade_date,
            prev_run_date,
            default_buy_date=(state.get("start_date") or "2026-12-18"),
        )
        hs_top = [s for s in hs_sigs if float(s.get("target_weight", 0.0)) >= 0.01]
        w_hs = {s["code"]: round(float(s["target_weight"]), 4) for s in hs_top}
        hs_ev_list = list(hs_events.get("triggered") or [])
        hs_is_rebal_day = str(hs_live.get("signal_date", "")) == str(hs_live.get("last_rebal_date", ""))
        hs_brk_hit = any(x.get("code") == "BREAKER" for x in hs_ev_list)
        hs_dd_hit = any(x.get("code") == "DD_BRAKE" for x in hs_ev_list)
        hs_reset_hit = any(x.get("code") == "POOL_RESET" for x in hs_ev_list)
        prev_hs_tgt_sum = sum(float(v) for v in (hs_acct.get("last_target_weights") or {}).values())
        cur_hs_tgt_sum = sum(float(v) for v in w_hs.values())
        hs_exp_shift = bool(hs_acct.get("positions")) and abs(cur_hs_tgt_sum - prev_hs_tgt_sum) >= 0.20
        hs_shield_or_event = bool(
            hs_brk_hit
            or hs_dd_hit
            or hs_exp_shift
            or any(("超涨" in str(x.get("event_type", "")) or "排雷" in str(x.get("event_type", ""))) for x in hs_ev_list)
        )
        hs_allow_trade = (not hs_acct.get("positions")) or bool(hs_ev_list) or hs_is_rebal_day or hs_brk_hit or hs_dd_hit or hs_reset_hit
        hs_brk_on = bool(hs_live.get("dvol_breaker_active", False))
        hs_dd_on = bool(hs_live.get("dd_brake_active", False))
        if any("排雷" in x.get("event_type", "") for x in hs_ev_list):
            hs_reg = "TRAP"
        elif hs_brk_hit or hs_brk_on:
            hs_reg = "BREAKER"
        elif hs_dd_hit or hs_dd_on:
            hs_reg = "BRAKE"
        elif hs_reset_hit:
            hs_reg = "RESET"
        elif any("超涨" in x.get("event_type", "") for x in hs_ev_list):
            hs_reg = "TRIM"
        elif hs_ev_list or hs_is_rebal_day or not hs_acct.get("positions"):
            hs_reg = "REBAL"
        else:
            hs_reg = "HOLD"
        hs_avg_dy = float(np.mean([s["dy_pct"] for s in hs_top])) if hs_top else 0.0
        hs_dd_pct = float(hs_live.get("dd_250_pct", 0.0))
        hs_dv_pct = float(hs_live.get("pool_dvol20_pct", 0.0))
        hs_ptag = str(hs_live.get("pool_reset_tag", "2026-05"))
        hs_nxt = hs_live.get("days_to_next_rebal", "-")
        hs_sh_txt = "🚨熔断0%" if hs_brk_on else ("🛡️P1半仓" if hs_dd_on else "满仓")
        hs_reason = (
            f"HS300-Pro[{hs_ptag}] Top{len(hs_top)}均息={hs_avg_dy:.2f}% | "
            f"250d回撤={hs_dd_pct:+.2f}% | 20d下行波动={hs_dv_pct:.2f}%({hs_sh_txt}) | 距下次调仓{hs_nxt}天"
        )
        if hs_div_notes:
            hs_reason += " | " + "、".join(hs_div_notes)
    except Exception as hs_exc:
        print(f"Warning: HS300-Pro model failed (isolated): {hs_exc}")
        record_data_issue(
            "ERROR",
            "hs300_model",
            "策略⑥ 沪深300高股息Pro模型异常（已隔离）",
            f"异常: {str(hs_exc)[:200]}；已维持原仓位估值，不影响其他策略",
            urgent=True,
        )
        hs300_result = {"status": "ERROR", "error": str(hs_exc), "events": {"triggered": []}}
        hs_allow_trade = False
        hs_reason = f"沪深300高股息Pro数据异常已隔离(维持原仓位估值): {str(hs_exc)[:80]}"

    # Fault-isolated 8th strategy: 💎 双核 Ultra 中频错峰 50/50 (核周五+卫三五 · 6%防碎单 · 无长债)
    m4u_acct = state["accounts"].setdefault("m4_ultra_wf", _init_account(INITIAL_PAPER_CAPITAL))
    hsu_acct = state["accounts"].setdefault("hs300_ultra", _init_account(INITIAL_PAPER_CAPITAL))
    w_m4u: dict[str, float] = dict(m4u_acct.get("last_target_weights") or {})
    m4u_reg = str(m4u_acct.get("last_regime", "HOLD"))
    m4u_reason = str(m4u_acct.get("last_reason", ""))
    m4u_allow_trade = False
    w_hsu: dict[str, float] = dict(hsu_acct.get("last_target_weights") or {})
    hsu_reg = str(hsu_acct.get("last_regime", "HOLD"))
    hsu_reason = str(hsu_acct.get("last_reason", ""))
    hsu_allow_trade = False
    hsu_shield_or_event = False
    s8_live_payload: dict[str, Any] = {}
    try:
        from etf_quant.strategy8_ultra import (
            derive_hs300_ultra_signal,
            generate_m4_ultra_wedfri_signal,
            save_strategy8_state,
        )

        m4u_res = generate_m4_ultra_wedfri_signal(panel, ww_cfg["params"])
        w_m4u = dict(m4u_res["weights"])
        m4u_reg = str(m4u_res["regime"])
        m4u_reason = str(m4u_res["reason"])
        m4u_prev_w = m4u_acct.get("last_target_weights") or {}
        m4u_target_changed = any(
            abs(float(w_m4u.get(k, 0.0)) - float(m4u_prev_w.get(k, 0.0))) > 1e-4
            for k in (set(w_m4u) | set(m4u_prev_w))
        )
        m4u_allow_trade = (not m4u_acct.get("positions")) or bool(m4u_res["is_decision_day"]) or m4u_target_changed

        hsu_div_notes = _credit_stock_dividends(
            hsu_acct,
            trade_date,
            prev_run_date,
            default_buy_date=(state.get("start_date") or trade_date),
        )
        hsu_res = derive_hs300_ultra_signal(
            hs300_result,
            hsu_acct.get("last_target_weights") or {},
            hs_allow_trade=hs_allow_trade,
            hs_shield_or_event=hs_shield_or_event,
        )
        w_hsu = dict(hsu_res["weights"])
        hsu_reg = str(hsu_res["regime"])
        hsu_reason = str(hsu_res["reason"])
        if hsu_div_notes:
            hsu_reason += " | " + "、".join(hsu_div_notes)
        hsu_allow_trade = bool(hsu_res["ok"]) and ((not hsu_acct.get("positions")) or bool(hsu_res["allow_trade"]))
        hsu_shield_or_event = bool(hsu_res["shield_or_event"])

        s8_live_payload = {
            "status": "EXECUTED",
            "signal_date": trade_date,
            "updated_at_bjt": time_str,
            "m4_ultra": {
                "weights": w_m4u,
                "w_wed": m4u_res["w_wed"],
                "w_fri": m4u_res["w_fri"],
                "is_decision_day": m4u_res["is_decision_day"],
                "is_wed_day": m4u_res["is_wed_day"],
                "is_fri_day": m4u_res["is_fri_day"],
                "regime": m4u_reg,
                "reason": m4u_reason,
                "wed_diag": m4u_res["wed_diag"],
                "fri_diag": m4u_res["fri_diag"],
            },
            "hs300_ultra": {
                "ok": hsu_res["ok"],
                "weights": w_hsu,
                "regime": hsu_reg,
                "reason": hsu_reason,
                "eq_scale": hsu_res["eq_scale"],
                "pool_reset_tag": hsu_res.get("pool_reset_tag", ""),
                "dd_250_pct": hsu_res.get("dd_250_pct", 0.0),
                "pool_dvol20_pct": hsu_res.get("pool_dvol20_pct", 0.0),
                "dd_brake_active": hsu_res.get("dd_brake_active", False),
                "dvol_breaker_active": hsu_res.get("dvol_breaker_active", False),
                "days_to_next_rebal": hsu_res.get("days_to_next_rebal", "-"),
                "exclude_star_chinext": hsu_res.get("exclude_star_chinext", False),
                "mainboard_fallback": hsu_res.get("mainboard_fallback") or {},
                "comparison": hsu_res.get("comparison") or [],
            },
        }
        save_strategy8_state(s8_live_payload)
    except Exception as s8_exc:
        print(f"Warning: Strategy 8 Ultra failed (isolated): {s8_exc}")
        record_data_issue(
            "ERROR",
            "strategy8_model",
            "策略⑧ 双核Ultra模型异常（已隔离）",
            f"异常: {str(s8_exc)[:200]}；已维持原仓位估值，不影响策略①–⑦",
            urgent=True,
        )
        s8_live_payload = {"status": "ERROR", "error": str(s8_exc)}
        m4u_allow_trade = False
        hsu_allow_trade = False
        m4u_reason = f"策略⑧异常已隔离: {str(s8_exc)[:80]}"
        hsu_reason = f"策略⑧异常已隔离: {str(s8_exc)[:80]}"

    targets: dict[str, tuple[dict[str, float], str, str]] = {
        "m1_daily": (w_m1, str(res_m1.regime.iloc[-1]), str(res_m1.reasons.iloc[-1])),
        "m4_weekly": (w_m4, str(res_m4.regime.iloc[-1]), str(res_m4.reasons.iloc[-1])),
        "s15_dividend": (w_s15, s15_reg, s15_note),
        "ah_div20": (w_ah, ah_reg, ah_reason),
        "hs300_div20": (w_hs, hs_reg, hs_reason),
        "m4_ultra_wf": (w_m4u, m4u_reg, m4u_reason),
        "hs300_ultra": (w_hsu, hsu_reg, hsu_reason),
    }

    if not state.get("start_date"):
        state["start_date"] = trade_date
    bench_state: dict[str, dict[str, float]] = state.setdefault("bench_state", {})

    # Execute rebalances across all 7 live accounts (4 ETF + 3 stock)
    all_trades: list[dict[str, Any]] = []
    decision_rows: list[dict[str, Any]] = []
    eq_row: dict[str, Any] = {"date": trade_date}
    summary_by_strat: dict[str, dict[str, Any]] = {}

    # Build per-ETF raw/hfq DataFrames once for automatic tax-free ETF cash dividend crediting
    etf_div_dfs: dict[str, pd.DataFrame | None] = {}
    if prev_run_date and prev_run_date < trade_date:
        panel_close = panel.get("close")
        panel_raw = panel.get("raw_close")
        if panel_close is not None and panel_raw is not None:
            for c_etf in etf_priority_codes:
                if c_etf in panel_close.columns and c_etf in panel_raw.columns:
                    etf_div_dfs[c_etf] = pd.DataFrame(
                        {
                            "date": panel_close.index.astype(str).str[:10],
                            "raw_close": panel_raw[c_etf].to_numpy(dtype=np.float64),
                            "close": panel_close[c_etf].to_numpy(dtype=np.float64),
                        }
                    )

    for sid, sname in STRATEGY_SPECS:
        acct = state["accounts"].setdefault(sid, _init_account(INITIAL_PAPER_CAPITAL))
        t_w, reg, reason = targets[sid]
        prev_eq = float(acct.get("prev_equity", INITIAL_PAPER_CAPITAL))

        is_stk = sid in ("ah_div20", "hs300_div20", "hs300_ultra")
        if not is_stk and etf_div_dfs:
            etf_div_notes = _credit_etf_dividends(acct, trade_date, prev_run_date, etf_div_dfs)
            if etf_div_notes:
                reason = f"{reason} | {'、'.join(etf_div_notes)}"
        allow_tr = (
            m4_allow_trade
            if sid == "m4_weekly"
            else (
                ah_allow_trade
                if sid == "ah_div20"
                else (
                    hs_allow_trade
                    if sid == "hs300_div20"
                    else (
                        m4u_allow_trade
                        if sid == "m4_ultra_wf"
                        else (hsu_allow_trade if sid == "hs300_ultra" else True)
                    )
                )
            )
        )
        if sid == "m4_ultra_wf":
            micro_rmb = M4_ULTRA_MICRO_REBAL_MIN_RMB
            micro_ratio = M4_ULTRA_MICRO_REBAL_MIN_RATIO
        elif sid in ("m1_daily", "m4_weekly", "s15_dividend"):
            micro_rmb = M4_MICRO_REBAL_MIN_RMB
            micro_ratio = M4_MICRO_REBAL_MIN_RATIO
        elif (
            (sid == "hs300_div20" and not hs_shield_or_event)
            or (sid == "ah_div20" and not ah_shield_or_event)
            or (sid == "hs300_ultra" and not hsu_shield_or_event)
        ):
            micro_rmb = HS300_MICRO_REBAL_MIN_RMB
            micro_ratio = HS300_MICRO_REBAL_MIN_RATIO
        else:
            micro_rmb = 500.0
            micro_ratio = 0.0
        trades, eq_now, mv_now, before_snap, skipped_limits = _rebalance_account(
            acct,
            t_w,
            all_exec_quotes,
            sid=sid,
            sname=sname,
            trade_date=trade_date,
            time_bjt=time_str,
            reason=reason,
            is_stock=is_stk,
            allow_trade=allow_tr,
            greedy_fill=is_stk,
            default_buy_date=(state.get("start_date") or "2026-12-18"),
            micro_rebal_min_rmb=micro_rmb,
            micro_rebal_ratio=micro_ratio,
        )
        all_trades.extend(trades)

        peak = max(float(acct.get("peak_equity", INITIAL_PAPER_CAPITAL)), eq_now)
        cum_ret = (eq_now / INITIAL_PAPER_CAPITAL) - 1.0
        daily_ret = (eq_now / prev_eq - 1.0) if prev_eq > 0 else 0.0
        dd = (eq_now / peak - 1.0) if peak > 0 else 0.0
        exp = (mv_now / eq_now) if eq_now > 0 else 0.0

        acct["peak_equity"] = round(peak, 2)
        acct["prev_equity"] = round(eq_now, 2)
        acct["last_regime"] = reg
        acct["last_target_weights"] = t_w
        acct["last_reason"] = reason

        eq_row[f"{sid}_equity"] = round(eq_now, 2)
        eq_row[f"{sid}_cum_ret"] = round(cum_ret, 6)
        eq_row[f"{sid}_daily_ret"] = round(daily_ret, 6)
        eq_row[f"{sid}_dd"] = round(dd, 6)
        eq_row[f"{sid}_exp"] = round(exp, 4)

        action_type = "REBALANCE" if trades else "HOLD"
        target_str = _format_weight_dict(t_w)
        after_str = _format_actual_holdings(acct["positions"], acct["cash"], eq_now)
        after_detail = _format_actual_holdings_detail(acct["positions"], acct["cash"], eq_now)

        decision_rows.append(
            {
                "date": trade_date,
                "strategy": sid,
                "strategy_name": sname,
                "action_type": action_type,
                "trade_count": len(trades),
                "regime": reg,
                "equity": round(eq_now, 2),
                "cum_ret": round(cum_ret, 6),
                "daily_ret": round(daily_ret, 6),
                "before_holding": before_snap["holding_short"],
                "target_holding": target_str,
                "actual_holding": after_str,
                "skipped_limits": "; ".join(skipped_limits),
                "prem_513100": prem_513100,
                "prem_513500": prem_513500,
                "prem_spread": prem_spread,
                "s15_pe": s15_pe if sid == "s15_dividend" else "",
                "s15_crowd": s15_crowd if sid == "s15_dividend" else "",
                "reason": reason,
            }
        )
        summary_by_strat[sid] = {
            "id": sid,
            "name": sname,
            "equity": round(eq_now, 2),
            "cum_ret": round(cum_ret, 6),
            "daily_ret": round(daily_ret, 6),
            "dd": round(dd, 6),
            "cash": acct["cash"],
            "exp": round(exp, 4),
            "regime": reg,
            "before_holding": before_snap["holding_short"],
            "before_detail": before_snap["holding_detail"],
            "target_holding": target_str,
            "actual_holding": after_str,
            "actual_detail": after_detail,
            "trades": trades,
            "trades_count": len(trades),
            "skipped_limits": skipped_limits,
            "reason": reason,
        }

    # Strategy #5: virtual-leg 60/40 (±10%) threshold-rebalanced composite (50% M4 + 50% AH Top4 Dual Shield)
    cs = state.setdefault("combo_state", {"prev_val": INITIAL_PAPER_CAPITAL, "peak_val": INITIAL_PAPER_CAPITAL})
    if "leg_m4" in cs and "leg_ah" in cs:
        leg_m4 = float(cs["leg_m4"]) * (1.0 + float(eq_row["m4_weekly_daily_ret"]))
        leg_ah = float(cs["leg_ah"]) * (1.0 + float(eq_row["ah_div20_daily_ret"]))
    else:
        leg_m4 = 0.5 * float(eq_row["m4_weekly_equity"])
        leg_ah = 0.5 * float(eq_row["ah_div20_equity"])
    prev_imb = bool(cs.get("imbalance_active", False))
    c_bal = compute_combo_balance(leg_m4, leg_ah, prev_active=prev_imb)
    if c_bal["imbalanced"]:
        tot_pre = leg_m4 + leg_ah
        xfer_cost = abs(leg_m4 - 0.5 * tot_pre) * 0.0015
        tot_after = tot_pre - xfer_cost
        leg_m4 = 0.5 * tot_after
        leg_ah = 0.5 * tot_after
        cs["last_rebal_date"] = trade_date
        cs["last_rebal_ratio"] = c_bal["ratio_str"]
        cs["rebal_count"] = int(cs.get("rebal_count", 0)) + 1
        cs["imbalance_active"] = False
        c_bal["rebalanced_today"] = True
        c_bal["urgent_send"] = True
    else:
        cs["imbalance_active"] = bool(c_bal["next_active"])
        c_bal["rebalanced_today"] = False
    cs["leg_m4"] = round(leg_m4, 2)
    cs["leg_ah"] = round(leg_ah, 2)
    combo_eq = round(leg_m4 + leg_ah, 2)
    c_prev = float(cs.get("prev_val", INITIAL_PAPER_CAPITAL))
    c_peak = max(float(cs.get("peak_val", INITIAL_PAPER_CAPITAL)), combo_eq)
    c_cum = (combo_eq / INITIAL_PAPER_CAPITAL) - 1.0
    c_daily = (combo_eq / c_prev - 1.0) if c_prev > 0 else 0.0
    c_dd = (combo_eq / c_peak - 1.0) if c_peak > 0 else 0.0
    cs["prev_val"] = combo_eq
    cs["peak_val"] = round(c_peak, 2)
    eq_row["combo_m4_ah_equity"] = combo_eq
    eq_row["combo_m4_ah_cum_ret"] = round(c_cum, 6)
    eq_row["combo_m4_ah_daily_ret"] = round(c_daily, 6)
    eq_row["combo_m4_ah_dd"] = round(c_dd, 6)
    combo_summary = {
        "id": COMBO_SPEC[0],
        "name": COMBO_SPEC[1],
        "formula": COMBO_SPEC[2],
        "equity": combo_eq,
        "cum_ret": round(c_cum, 6),
        "daily_ret": round(c_daily, 6),
        "dd": round(c_dd, 6),
        "balance": c_bal,
    }

    # Strategy #7: virtual-leg 60/40 (±10%) threshold-rebalanced composite (50% M4 + 50% HS300-Pro Top4)
    cv2 = state.setdefault("combo_v2_state", {"prev_val": INITIAL_PAPER_CAPITAL, "peak_val": INITIAL_PAPER_CAPITAL})
    if "leg_m4" in cv2 and "leg_hs300" in cv2:
        leg2_m4 = float(cv2["leg_m4"]) * (1.0 + float(eq_row["m4_weekly_daily_ret"]))
        leg2_hs = float(cv2["leg_hs300"]) * (1.0 + float(eq_row["hs300_div20_daily_ret"]))
    else:
        leg2_m4 = 0.5 * float(eq_row["m4_weekly_equity"])
        leg2_hs = 0.5 * float(eq_row["hs300_div20_equity"])
    prev_imb2 = bool(cv2.get("imbalance_active", False))
    c2_bal = compute_combo_balance(
        leg2_m4,
        leg2_hs,
        prev_active=prev_imb2,
        light_label="⑥ 沪深300高股息 Top4(Pro)",
    )
    if c2_bal["imbalanced"]:
        tot2_pre = leg2_m4 + leg2_hs
        xfer2_cost = abs(leg2_m4 - 0.5 * tot2_pre) * 0.0015
        tot2_after = tot2_pre - xfer2_cost
        leg2_m4 = 0.5 * tot2_after
        leg2_hs = 0.5 * tot2_after
        cv2["last_rebal_date"] = trade_date
        cv2["last_rebal_ratio"] = c2_bal["ratio_str"]
        cv2["rebal_count"] = int(cv2.get("rebal_count", 0)) + 1
        cv2["imbalance_active"] = False
        c2_bal["rebalanced_today"] = True
        c2_bal["urgent_send"] = True
    else:
        cv2["imbalance_active"] = bool(c2_bal["next_active"])
        c2_bal["rebalanced_today"] = False
    cv2["leg_m4"] = round(leg2_m4, 2)
    cv2["leg_hs300"] = round(leg2_hs, 2)
    combo2_eq = round(leg2_m4 + leg2_hs, 2)
    c2_prev = float(cv2.get("prev_val", INITIAL_PAPER_CAPITAL))
    c2_peak = max(float(cv2.get("peak_val", INITIAL_PAPER_CAPITAL)), combo2_eq)
    c2_cum = (combo2_eq / INITIAL_PAPER_CAPITAL) - 1.0
    c2_daily = (combo2_eq / c2_prev - 1.0) if c2_prev > 0 else 0.0
    c2_dd = (combo2_eq / c2_peak - 1.0) if c2_peak > 0 else 0.0
    cv2["prev_val"] = combo2_eq
    cv2["peak_val"] = round(c2_peak, 2)
    eq_row["combo_m4_hs300_equity"] = combo2_eq
    eq_row["combo_m4_hs300_cum_ret"] = round(c2_cum, 6)
    eq_row["combo_m4_hs300_daily_ret"] = round(c2_daily, 6)
    eq_row["combo_m4_hs300_dd"] = round(c2_dd, 6)
    combo_v2_summary = {
        "id": COMBO_V2_SPEC[0],
        "name": COMBO_V2_SPEC[1],
        "formula": COMBO_V2_SPEC[2],
        "equity": combo2_eq,
        "cum_ret": round(c2_cum, 6),
        "daily_ret": round(c2_daily, 6),
        "dd": round(c2_dd, 6),
        "balance": c2_bal,
    }

    # Strategy #8: virtual-leg 60/40 (±10%) threshold-rebalanced composite (50% M4-Ultra中频错峰 + 50% HS300-Ultra)
    cu = state.setdefault("combo_ultra_state", {"prev_val": INITIAL_PAPER_CAPITAL, "peak_val": INITIAL_PAPER_CAPITAL})
    if "leg_m4" in cu and "leg_hs300" in cu:
        legu_m4 = float(cu["leg_m4"]) * (1.0 + float(eq_row["m4_ultra_wf_daily_ret"]))
        legu_hs = float(cu["leg_hs300"]) * (1.0 + float(eq_row["hs300_ultra_daily_ret"]))
    else:
        legu_m4 = 0.5 * float(eq_row["m4_ultra_wf_equity"])
        legu_hs = 0.5 * float(eq_row["hs300_ultra_equity"])
        cu["start_date"] = trade_date
    prev_imbu = bool(cu.get("imbalance_active", False))
    cu_bal = compute_combo_balance(
        legu_m4,
        legu_hs,
        prev_active=prev_imbu,
        m4_label="⑧-ETF腿 M4-Ultra中频错峰",
        light_label="⑧-股票腿 HS300-Ultra",
    )
    if cu_bal["imbalanced"]:
        totu_pre = legu_m4 + legu_hs
        xferu_cost = abs(legu_m4 - 0.5 * totu_pre) * 0.0015
        totu_after = totu_pre - xferu_cost
        legu_m4 = 0.5 * totu_after
        legu_hs = 0.5 * totu_after
        cu["last_rebal_date"] = trade_date
        cu["last_rebal_ratio"] = cu_bal["ratio_str"]
        cu["rebal_count"] = int(cu.get("rebal_count", 0)) + 1
        cu["imbalance_active"] = False
        cu_bal["rebalanced_today"] = True
        cu_bal["urgent_send"] = True
    else:
        cu["imbalance_active"] = bool(cu_bal["next_active"])
        cu_bal["rebalanced_today"] = False
    cu["leg_m4"] = round(legu_m4, 2)
    cu["leg_hs300"] = round(legu_hs, 2)
    combou_eq = round(legu_m4 + legu_hs, 2)
    cu_prev = float(cu.get("prev_val", INITIAL_PAPER_CAPITAL))
    cu_peak = max(float(cu.get("peak_val", INITIAL_PAPER_CAPITAL)), combou_eq)
    cu_cum = (combou_eq / INITIAL_PAPER_CAPITAL) - 1.0
    cu_daily = (combou_eq / cu_prev - 1.0) if cu_prev > 0 else 0.0
    cu_dd = (combou_eq / cu_peak - 1.0) if cu_peak > 0 else 0.0
    cu["prev_val"] = combou_eq
    cu["peak_val"] = round(cu_peak, 2)
    eq_row["combo_ultra_equity"] = combou_eq
    eq_row["combo_ultra_cum_ret"] = round(cu_cum, 6)
    eq_row["combo_ultra_daily_ret"] = round(cu_daily, 6)
    eq_row["combo_ultra_dd"] = round(cu_dd, 6)
    combo_ultra_summary = {
        "id": COMBO_ULTRA_SPEC[0],
        "name": COMBO_ULTRA_SPEC[1],
        "formula": COMBO_ULTRA_SPEC[2],
        "equity": combou_eq,
        "cum_ret": round(cu_cum, 6),
        "daily_ret": round(cu_daily, 6),
        "dd": round(cu_dd, 6),
        "balance": cu_bal,
    }

    # Update normalized 100,000 RMB benchmarks (with full cum_ret / daily_ret / dd)
    bench_summary: dict[str, dict[str, float]] = {}
    for bkey, code, _ in BENCH_SPECS:
        px = float(quotes.get(code, {}).get("price", 0.0))
        bm = _update_bench_metric(bench_state, bkey, px)
        bench_summary[bkey] = bm
        eq_row[bkey] = bm["equity"]
        eq_row[f"{bkey}_cum_ret"] = bm["cum_ret"]
        eq_row[f"{bkey}_daily_ret"] = bm["daily_ret"]
        eq_row[f"{bkey}_dd"] = bm["dd"]

    ixic_px = _fetch_latest_ixic_close()
    ix_bm = _update_bench_metric(bench_state, "bench_ixic", ixic_px)
    bench_summary["bench_ixic"] = ix_bm
    eq_row["bench_ixic"] = ix_bm["equity"]
    eq_row["bench_ixic_cum_ret"] = ix_bm["cum_ret"]
    eq_row["bench_ixic_daily_ret"] = ix_bm["daily_ret"]
    eq_row["bench_ixic_dd"] = ix_bm["dd"]

    # Persist CSV ledgers atomically with deduplication & bounded snapshot retention
    _append_csv(MULTI_EQUITY_PATH, [eq_row], list(eq_row.keys()), dedup_cols=["date"])
    _append_csv(MULTI_DECISIONS_PATH, decision_rows, list(decision_rows[0].keys()), dedup_cols=["date", "strategy"])
    if all_trades:
        _append_csv(MULTI_TRADES_PATH, all_trades, list(all_trades[0].keys()))

    # Fault-isolated Strategy ⑦ Entry Recommendation Index (0–100)
    entry_index: dict[str, Any] | None = None
    try:
        from etf_quant.entry_index import update_and_evaluate_entry_index

        entry_index = update_and_evaluate_entry_index(
            trade_date=trade_date,
            eq_df=None,
            hs_live=(hs300_result or {}).get("live"),
            persist=True,
        )
    except Exception as ei_exc:
        print(f"Warning: Strategy 7 entry index update failed (isolated): {ei_exc}")

    # Save daily market snapshot
    snap_rows = []
    for code in all_quote_codes:
        q = quotes.get(code)
        if not q:
            continue
        snap_rows.append(
            {
                "date": trade_date,
                "code": code,
                "name": _etf_name(code),
                "price": q["price"],
                "prev_close": q["prev_close"],
                "bid1": q["bid1"],
                "ask1": q["ask1"],
                "turnover_wan": q["turnover_wan"],
                "premium_pct": round(q["premium_pct"], 2),
                "quote_ts": q["quote_ts"],
            }
        )
    if snap_rows:
        _append_csv(SNAPSHOTS_PATH, snap_rows, list(snap_rows[0].keys()), dedup_cols=["date", "code"], keep_last_dates=30)

    data_health = summarize_data_health()
    state["last_data_health"] = data_health
    state["last_run_date"] = trade_date
    state["updated_at_bjt"] = time_str
    state["last_quote_source"] = quote_source
    atomic_write_json(MULTI_STATE_PATH, state, indent=2, ensure_ascii=False)

    return {
        "status": "EXECUTED",
        "trade_date": trade_date,
        "time_bjt": time_str,
        "is_delayed": is_delayed,
        "quote_source": quote_source,
        "equity_row": eq_row,
        "executed_trades": all_trades,
        "summary_by_strat": summary_by_strat,
        "combo_summary": combo_summary,
        "combo_v2_summary": combo_v2_summary,
        "combo_ultra_summary": combo_ultra_summary,
        "strategy8_result": s8_live_payload,
        "bench_summary": bench_summary,
        "prem_513100": prem_513100,
        "prem_513500": prem_513500,
        "prem_spread": prem_spread,
        "ah_result": ah_result,
        "hs300_result": hs300_result,
        "entry_index": entry_index,
        "data_health": data_health,
        "state": state,
    }


def run_daily_paper_trade(force: bool = False, reset: bool = False) -> dict[str, Any]:
    """Entry point used by scripts/run_daily_paper.py."""
    return run_multi_paper_trade(force=force, reset=reset)


# =====================================================================
# Pure SMTP Email Notification Engine (Zero third-party dependencies)
# =====================================================================

def _fmt_pct_signed(v: float) -> str:
    return f"{v*100:+.2f}%"


def _pct_color(v: float) -> str:
    return "#dc2626" if v > 1e-6 else ("#16a34a" if v < -1e-6 else "#475569")


def get_human_commit_inactivity(today_str: str | None = None) -> dict[str, Any]:
    """Detect days since the latest non-bot human commit for GitHub's 60-day inactivity rule."""
    if today_str and len(str(today_str)) >= 10:
        try:
            today_dt = datetime.strptime(str(today_str)[:10], "%Y-%m-%d").date()
        except ValueError:
            today_dt = datetime.now(BJT).date()
    else:
        today_dt = datetime.now(BJT).date()

    last_human_date = ""
    try:
        proc = subprocess.run(
            ["git", "log", "-n", "120", "--format=%cs|%an"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=5,
            check=False,
        )
        if proc.returncode == 0:
            for ln in proc.stdout.splitlines():
                if "|" not in ln:
                    continue
                dt_s, author = ln.split("|", 1)
                a_low = author.strip().lower()
                if "github-actions[bot]" in a_low or "[bot]" in a_low:
                    continue
                if len(dt_s.strip()) == 10:
                    last_human_date = dt_s.strip()
                    break
    except Exception:
        last_human_date = ""

    if not last_human_date:
        return {
            "last_human_date": "未知",
            "days_since": -1,
            "days_left": -1,
            "warn": False,
            "urgent_send": False,
        }

    try:
        last_dt = datetime.strptime(last_human_date, "%Y-%m-%d").date()
        days_since = max(0, (today_dt - last_dt).days)
    except ValueError:
        return {
            "last_human_date": last_human_date,
            "days_since": -1,
            "days_left": -1,
            "warn": False,
            "urgent_send": False,
        }

    days_left = max(0, 60 - days_since)
    warn = days_since >= 50
    urgent_send = (days_since in (50, 55, 57, 58, 59)) or (days_since >= 60)
    return {
        "last_human_date": last_human_date,
        "days_since": days_since,
        "days_left": days_left,
        "warn": warn,
        "urgent_send": urgent_send,
    }


DEFAULT_CRON_PAT_EXPIRE_DATE = "2027-12-22"


def get_cron_pat_expiry(today_str: str | None = None) -> dict[str, Any]:
    """Detect days remaining until the cron-job.org GitHub Fine-grained PAT expires."""
    if today_str and len(str(today_str)) >= 10:
        try:
            today_dt = datetime.strptime(str(today_str)[:10], "%Y-%m-%d").date()
        except ValueError:
            today_dt = datetime.now(BJT).date()
    else:
        today_dt = datetime.now(BJT).date()

    expire_str = os.environ.get("CRON_PAT_EXPIRE_DATE", "").strip() or DEFAULT_CRON_PAT_EXPIRE_DATE
    try:
        expire_dt = datetime.strptime(expire_str, "%Y-%m-%d").date()
    except ValueError:
        return {
            "expire_date": expire_str or "未配置",
            "days_left": -9999,
            "valid": False,
            "warn": False,
            "urgent_send": False,
        }

    days_left = (expire_dt - today_dt).days
    warn = days_left <= 30
    urgent_send = (days_left in (30, 14, 7, 3, 2, 1, 0)) or (-7 <= days_left < 0)
    return {
        "expire_date": expire_str,
        "days_left": days_left,
        "valid": True,
        "warn": warn,
        "urgent_send": urgent_send,
    }


def compute_combo_balance(
    m4_equity: float,
    ah_equity: float,
    *,
    prev_active: bool = False,
    near_band: float = COMBO_REBAL_NEAR_BAND,
    band: float = COMBO_REBAL_BAND,
    clear_band: float = COMBO_REBAL_CLEAR_BAND,
    m4_label: str = "② 周频冠军 M4",
    light_label: str = "④ 高股息 Top4(双护盾)",
) -> dict[str, Any]:
    """Compute live M4 vs Dividend-leg ratio, 55/45 soft hint, and 60/40 (±10%) imbalance alert."""
    m4_val = max(0.0, float(m4_equity))
    ah_val = max(0.0, float(ah_equity))
    total = m4_val + ah_val
    if total <= 0:
        return {
            "w_m4": 0.5,
            "w_ah": 0.5,
            "w_m4_pct": 50.0,
            "w_ah_pct": 50.0,
            "drift_pct": 0.0,
            "near_imbalance": False,
            "imbalanced": False,
            "severe": False,
            "prev_active": bool(prev_active),
            "next_active": False,
            "urgent_send": False,
            "heavy_side": m4_label,
            "light_side": light_label,
            "transfer_pct": 0.0,
            "ratio_str": "50.0/50.0",
            "short_ratio": "50/50",
        }
    w_m4 = m4_val / total
    w_ah = 1.0 - w_m4
    drift = abs(w_m4 - 0.50)
    imbalanced = drift >= band
    near_imbalance = (not imbalanced) and (drift >= near_band)
    severe = drift >= 0.15
    next_active = True if imbalanced else (False if drift < clear_band else bool(prev_active))
    urgent_send = bool(imbalanced and (not prev_active))
    heavy_side = m4_label if w_m4 >= 0.50 else light_label
    light_side = light_label if w_m4 >= 0.50 else m4_label
    w_m4_pct = round(w_m4 * 100.0, 1)
    w_ah_pct = round(w_ah * 100.0, 1)
    m4_r = int(w_m4 * 100.0 + 0.5)
    return {
        "w_m4": round(w_m4, 6),
        "w_ah": round(w_ah, 6),
        "w_m4_pct": w_m4_pct,
        "w_ah_pct": w_ah_pct,
        "drift_pct": round(drift * 100.0, 1),
        "near_imbalance": near_imbalance,
        "imbalanced": imbalanced,
        "severe": severe,
        "prev_active": bool(prev_active),
        "next_active": next_active,
        "urgent_send": urgent_send,
        "heavy_side": heavy_side,
        "light_side": light_side,
        "transfer_pct": round(drift * 100.0, 1),
        "ratio_str": f"{w_m4_pct:.1f}/{w_ah_pct:.1f}",
        "short_ratio": f"{m4_r}/{100 - m4_r}",
    }


from etf_quant.email_builder import build_notification_email  # noqa: E402, F401

def send_smtp_email(subject: str, text_body: str, html_body: str) -> bool:
    """Send multipart/alternative email via SMTP SSL (465) or STARTTLS (587) with 3x retry."""
    host = os.environ.get("SMTP_HOST", "").strip()
    user = os.environ.get("SMTP_USER", "").strip()
    password = os.environ.get("SMTP_PASS", "").strip()
    to_raw = os.environ.get("SMTP_TO", "").strip()
    port_str = os.environ.get("SMTP_PORT", "465").strip() or "465"

    if not (host and user and password and to_raw):
        print("Info: SMTP not configured (missing SMTP_HOST/USER/PASS/TO); skipping email send.")
        return False

    port = int(port_str)
    recipients = [addr.strip() for addr in to_raw.split(",") if addr.strip()]
    if not recipients:
        return False

    msg = MIMEMultipart("alternative")
    msg["From"] = user
    msg["To"] = ", ".join(recipients)
    msg["Subject"] = Header(subject, "utf-8")
    msg.attach(MIMEText(text_body, "plain", "utf-8"))
    msg.attach(MIMEText(html_body, "html", "utf-8"))

    last_err: Exception | None = None
    for idx, wait_s in enumerate((2.0, 5.0, 10.0), start=1):
        try:
            if port == 465:
                with smtplib.SMTP_SSL(host, port, timeout=20) as srv:
                    srv.login(user, password)
                    srv.sendmail(user, recipients, msg.as_string())
            else:
                with smtplib.SMTP(host, port, timeout=20) as srv:
                    srv.ehlo()
                    srv.starttls()
                    srv.ehlo()
                    srv.login(user, password)
                    srv.sendmail(user, recipients, msg.as_string())
            print(f"Email sent successfully via {host}:{port} to {len(recipients)} recipient(s).")
            return True
        except Exception as exc:
            last_err = exc
            print(f"Warning: SMTP attempt {idx}/3 failed: {exc}")
            if idx < 3:
                time.sleep(wait_s)
    print(f"Error: SMTP delivery failed after 3 attempts: {last_err}")
    return False


def send_trade_notification(
    result: dict[str, Any],
    *,
    ah_result: dict[str, Any] | None = None,
    hs300_result: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Trigger unified 7-strategy SMTP email on ETF/stock trades, AH/HS300-Pro events, always mode, or Friday heartbeat."""
    status = result.get("status")
    if status != "EXECUTED":
        return {"sent": False, "reason": f"status={status}"}

    if ah_result is None:
        ah_result = result.get("ah_result")
    if hs300_result is None:
        hs300_result = result.get("hs300_result")

    notify_mode = os.environ.get("NOTIFY_MODE", "trades_only").strip().lower()
    notify_obs = os.environ.get("NOTIFY_OBSERVER_TRADES", "true").strip().lower() in ("1", "true", "yes")
    weekly_hb = os.environ.get("WEEKLY_HEARTBEAT", "true").strip().lower() in ("1", "true", "yes")
    trade_date = str(result.get("trade_date", ""))
    is_friday = False
    try:
        is_friday = datetime.strptime(trade_date, "%Y-%m-%d").weekday() == 4
    except Exception:
        pass

    _focus_ids = {"m4_ultra_wf", "hs300_ultra", "m4_weekly", "hs300_div20"}
    exec_trades = result.get("executed_trades", []) or []
    has_focus_trades = any(str(t.get("strategy", "")) in _focus_ids for t in exec_trades)
    has_trades = (len(exec_trades) > 0) if notify_obs else has_focus_trades
    ah_events = (ah_result or {}).get("events") or {}
    has_ah_events = bool(
        notify_obs
        and ah_result
        and ah_result.get("status") == "EXECUTED"
        and ah_events.get("should_email")
        and not ah_events.get("is_init", False)
    )
    hs_events = (hs300_result or {}).get("events") or {}
    has_hs_events = bool(
        hs300_result
        and hs300_result.get("status") == "EXECUTED"
        and hs_events.get("should_email")
        and not hs_events.get("is_init", False)
    )
    inactivity = get_human_commit_inactivity(trade_date or None)
    pat_expiry = get_cron_pat_expiry(trade_date or None)
    smap_now = result.get("summary_by_strat", {})
    combo_bal = (result.get("combo_summary") or {}).get("balance")
    if not combo_bal:
        combo_bal = compute_combo_balance(
            float(smap_now.get("m4_weekly", {}).get("equity", INITIAL_PAPER_CAPITAL)),
            float(smap_now.get("ah_div20", {}).get("equity", INITIAL_PAPER_CAPITAL)),
        )
    combo_v2_bal = (result.get("combo_v2_summary") or {}).get("balance")
    if not combo_v2_bal:
        combo_v2_bal = compute_combo_balance(
            float(smap_now.get("m4_weekly", {}).get("equity", INITIAL_PAPER_CAPITAL)),
            float(smap_now.get("hs300_div20", {}).get("equity", INITIAL_PAPER_CAPITAL)),
            light_label="⑥ 沪深300高股息 Top4(Pro)",
        )
    combo_ultra_bal = (result.get("combo_ultra_summary") or {}).get("balance")
    if not combo_ultra_bal:
        combo_ultra_bal = compute_combo_balance(
            float(smap_now.get("m4_ultra_wf", {}).get("equity", INITIAL_PAPER_CAPITAL)),
            float(smap_now.get("hs300_ultra", {}).get("equity", INITIAL_PAPER_CAPITAL)),
            m4_label="⑧-ETF腿 M4-Ultra中频错峰",
            light_label="⑧-股票腿 HS300-Ultra",
        )
    data_health = result.get("data_health") or {}
    has_data_alert = (
        bool(data_health.get("urgent_send"))
        or bool(ah_result and ah_result.get("status") == "ERROR")
        or bool(hs300_result and hs300_result.get("status") == "ERROR")
        or bool((result.get("strategy8_result") or {}).get("status") == "ERROR")
        or bool((hs300_result or {}).get("live", {}).get("reset_overdue"))
    )
    should_send = (
        has_trades
        or has_ah_events
        or has_hs_events
        or has_data_alert
        or (notify_mode == "always")
        or (weekly_hb and is_friday)
        or bool(inactivity.get("urgent_send"))
        or bool(pat_expiry.get("urgent_send"))
        or bool(combo_bal.get("urgent_send"))
        or bool(combo_v2_bal.get("urgent_send"))
        or bool(combo_ultra_bal.get("urgent_send"))
    )
    if not should_send:
        print(f"Info: No ETF trades or AH/HS300-Pro events on {trade_date} (NOTIFY_MODE={notify_mode}); email skipped.")
        return {"sent": False, "reason": "no_trades_or_ah_events"}

    subject, text_body, html_body = build_notification_email(
        result,
        is_delayed=bool(result.get("is_delayed", False)),
        is_heartbeat=(weekly_hb and is_friday),
        ah_result=ah_result,
        hs300_result=hs300_result,
        inactivity=inactivity,
        pat_expiry=pat_expiry,
        combo_balance=combo_bal,
        combo_v2_balance=combo_v2_bal,
        combo_ultra_balance=combo_ultra_bal,
        data_health=data_health,
    )
    ok = send_smtp_email(subject, text_body, html_body)
    return {"sent": ok, "subject": subject}


def send_error_alert(err_msg: str, context: str = "") -> bool:
    """Send urgent SMTP error alert if the daily runner encounters an unexpected failure."""
    today = datetime.now(BJT).strftime("%Y-%m-%d")
    now_str = datetime.now(BJT).strftime("%Y-%m-%d %H:%M:%S")
    subject = f"[❌ETF监控异常] {today} | 请检查 GitHub Actions 日志"
    text_body = f"时间: {now_str} BJT\n上下文: {context}\n\n异常详情:\n{err_msg[:3000]}"
    html_body = (
        f'<div style="font-family:Microsoft YaHei,sans-serif;padding:16px;background:#fef2f2;border:1px solid #dc2626;border-radius:8px;">'
        f'<h3 style="color:#991b1b;margin:0 0 8px 0;">{html.escape(subject)}</h3>'
        f'<div style="font-size:12px;color:#7f1d1d;margin-bottom:8px;">时间: {html.escape(now_str)} BJT | {html.escape(context)}</div>'
        f'<pre style="background:#ffffff;padding:10px;border:1px solid #fecaca;border-radius:4px;font-size:11px;overflow-x:auto;">{html.escape(err_msg[:3000])}</pre>'
        f"</div>"
    )
    return send_smtp_email(subject, text_body, html_body)


# Backward-compatible alias
send_push_notification = send_trade_notification
