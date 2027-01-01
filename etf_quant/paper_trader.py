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
    fetch_etf_history,
    fetch_nasdaq_index_history,
    fetch_realtime_quotes,
    validate_live_quotes,
)
from etf_quant.data_health import record_data_issue, reset_data_health, summarize_data_health

BJT = timezone(timedelta(hours=8))

# Legacy single-strategy paths kept exported for backward compatibility
STATE_PATH = PAPER_DIR / "portfolio_state.json"
EQUITY_PATH = PAPER_DIR / "equity_curve.csv"
TRADES_PATH = PAPER_DIR / "trades.csv"
SNAPSHOTS_PATH = PAPER_DIR / "daily_snapshots.csv"

# Active 3-strategy 100,000 RMB live ledger paths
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
            dps = prev_raw * (cur_hfq / prev_hfq) - cur_raw
            key = f"etf_div:{code}:{trade_date}"
            if dps >= 0.05 and abs(hfq_ret - raw_ret) >= 0.003 and key not in credited_keys:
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


def _append_csv(path, rows: list[dict[str, Any]], columns: list[str]) -> None:
    if not rows:
        return
    new_df = pd.DataFrame(rows, columns=columns)
    if path.exists() and path.stat().st_size > 0:
        old_df = pd.read_csv(path)
        combined = pd.concat([old_df, new_df], ignore_index=True)
    else:
        combined = new_df
    combined.to_csv(path, index=False, encoding="utf-8-sig")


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
        q_ix = fetch_nasdaq_index_history(start_date="2024-01-01", use_cache=False)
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
    """Execute one idempotent daily 100,000 RMB live paper-trading cycle for the 3 core strategies."""
    ensure_dirs()
    reset_data_health()
    if reset:
        _reset_multi_ledger()

    state = _load_or_init_multi_state()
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

    # Generate causal signals for the 3 core strategies
    dw_cfg = aw_cfg["daily_winner"]
    ww_cfg = aw_cfg["weekly_winner"]
    res_m1 = generate_all_weather_strategy(dw_cfg["family"], panel, dw_cfg["params"], cadence="daily")
    res_m4 = generate_all_weather_strategy(ww_cfg["family"], panel, ww_cfg["params"], cadence="weekly")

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

    for sid, sname in STRATEGY_SPECS:
        acct = state["accounts"].setdefault(sid, _init_account(INITIAL_PAPER_CAPITAL))
        t_w, reg, reason = targets[sid]
        prev_eq = float(acct.get("prev_equity", INITIAL_PAPER_CAPITAL))

        is_stk = sid in ("ah_div20", "hs300_div20", "hs300_ultra")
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

    # Persist CSV ledgers
    _append_csv(MULTI_EQUITY_PATH, [eq_row], list(eq_row.keys()))
    _append_csv(MULTI_DECISIONS_PATH, decision_rows, list(decision_rows[0].keys()))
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
        _append_csv(SNAPSHOTS_PATH, snap_rows, list(snap_rows[0].keys()))

    data_health = summarize_data_health()
    state["last_data_health"] = data_health
    state["last_run_date"] = trade_date
    state["updated_at_bjt"] = time_str
    state["last_quote_source"] = quote_source
    _tmp_state = MULTI_STATE_PATH.with_name(f".{MULTI_STATE_PATH.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    _tmp_state.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(_tmp_state, MULTI_STATE_PATH)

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


def build_notification_email(
    result: dict[str, Any],
    *,
    is_delayed: bool | None = None,
    is_heartbeat: bool = False,
    ah_result: dict[str, Any] | None = None,
    hs300_result: dict[str, Any] | None = None,
    inactivity: dict[str, Any] | None = None,
    pat_expiry: dict[str, Any] | None = None,
    combo_balance: dict[str, Any] | None = None,
    combo_v2_balance: dict[str, Any] | None = None,
    combo_ultra_balance: dict[str, Any] | None = None,
    data_health: dict[str, Any] | None = None,
) -> tuple[str, str, str]:
    """Build (subject, text_body, html_body) covering 8 strategies + 60/40 imbalance, 60-day inactivity & PAT expiry alerts."""
    trade_date = result.get("trade_date", "")
    inact = inactivity if inactivity is not None else get_human_commit_inactivity(trade_date or None)
    inact_warn = bool(inact.get("warn", False))
    inact_days = int(inact.get("days_since", -1))
    inact_left = int(inact.get("days_left", -1))
    inact_last = str(inact.get("last_human_date", "未知"))
    pat = pat_expiry if pat_expiry is not None else get_cron_pat_expiry(trade_date or None)
    pat_valid = bool(pat.get("valid", False))
    pat_warn = bool(pat.get("warn", False))
    pat_left = int(pat.get("days_left", -9999))
    pat_exp = str(pat.get("expire_date", "未配置"))
    time_bjt = result.get("time_bjt", datetime.now(BJT).strftime("%Y-%m-%d %H:%M:%S"))
    delayed = bool(result.get("is_delayed", False)) if is_delayed is None else bool(is_delayed)
    smap = result.get("summary_by_strat", {})
    combo_sum = result.get("combo_summary") or {}
    combo_v2_sum = result.get("combo_v2_summary") or {}
    combo_ultra_sum = result.get("combo_ultra_summary") or {}
    c_bal = combo_balance or combo_sum.get("balance")
    if not c_bal:
        c_bal = compute_combo_balance(
            float(smap.get("m4_weekly", {}).get("equity", INITIAL_PAPER_CAPITAL)),
            float(smap.get("ah_div20", {}).get("equity", INITIAL_PAPER_CAPITAL)),
        )
    c2_bal = combo_v2_balance or combo_v2_sum.get("balance")
    if not c2_bal:
        c2_bal = compute_combo_balance(
            float(smap.get("m4_weekly", {}).get("equity", INITIAL_PAPER_CAPITAL)),
            float(smap.get("hs300_div20", {}).get("equity", INITIAL_PAPER_CAPITAL)),
            light_label="⑥ 沪深300高股息 Top4(Pro)",
        )
    cu_bal = combo_ultra_balance or combo_ultra_sum.get("balance")
    if not cu_bal:
        cu_bal = compute_combo_balance(
            float(smap.get("m4_ultra_wf", {}).get("equity", INITIAL_PAPER_CAPITAL)),
            float(smap.get("hs300_ultra", {}).get("equity", INITIAL_PAPER_CAPITAL)),
            m4_label="⑧-ETF腿 M4-Ultra中频错峰",
            light_label="⑧-股票腿 HS300-Ultra",
        )
    imb_near = bool(c_bal.get("near_imbalance", False))
    imb_warn = bool(c_bal.get("imbalanced", False))
    imb_severe = bool(c_bal.get("severe", False))
    imb_w_m4 = float(c_bal.get("w_m4_pct", 50.0))
    imb_w_ah = float(c_bal.get("w_ah_pct", 50.0))
    imb_short = str(c_bal.get("short_ratio", "50/50"))
    imb2_near = bool(c2_bal.get("near_imbalance", False))
    imb2_warn = bool(c2_bal.get("imbalanced", False))
    imb2_severe = bool(c2_bal.get("severe", False))
    imb2_w_m4 = float(c2_bal.get("w_m4_pct", 50.0))
    imb2_w_hs = float(c2_bal.get("w_ah_pct", 50.0))
    imb2_short = str(c2_bal.get("short_ratio", "50/50"))
    imbu_near = bool(cu_bal.get("near_imbalance", False))
    imbu_warn = bool(cu_bal.get("imbalanced", False))
    imbu_severe = bool(cu_bal.get("severe", False))
    imbu_w_m4 = float(cu_bal.get("w_m4_pct", 50.0))
    imbu_w_hs = float(cu_bal.get("w_ah_pct", 50.0))
    imbu_short = str(cu_bal.get("short_ratio", "50/50"))
    bmap = result.get("bench_summary", {})
    all_trades = result.get("executed_trades", [])
    prem_nq = float(result.get("prem_513100", 0.0))
    prem_sp = float(result.get("prem_513500", 0.0))
    prem_diff = float(result.get("prem_spread", prem_nq - prem_sp))
    dash_url = os.environ.get("DASHBOARD_URL", "").strip() or "https://alan757.github.io/etf-quant/"
    quote_src = result.get("quote_source", "tencent")

    ah_status = (ah_result or {}).get("status", "")
    ah_live = (ah_result or {}).get("live") or {}
    ah_events = (ah_result or {}).get("events") or {}
    ah_triggered = list(ah_events.get("triggered") or [])
    ah_is_init = bool(ah_events.get("is_init", False))
    ah_has_real_action = bool(ah_triggered) and (not ah_is_init)
    ah_signals = list(ah_live.get("signals") or [])
    ah_top = [s for s in ah_signals if float(s.get("target_weight", 0.0)) >= 0.01]

    hs_res = hs300_result if hs300_result is not None else result.get("hs300_result")
    hs_status = (hs_res or {}).get("status", "")
    hs_live = (hs_res or {}).get("live") or {}
    hs_events = (hs_res or {}).get("events") or {}
    hs_triggered = list(hs_events.get("triggered") or [])
    hs_is_init = bool(hs_events.get("is_init", False))
    hs_has_real_action = bool(hs_triggered) and (not hs_is_init)
    hs_signals = list(hs_live.get("signals") or [])
    hs_top = [s for s in hs_signals if float(s.get("target_weight", 0.0)) >= 0.01]

    entry_idx = result.get("entry_index")
    if entry_idx is None:
        try:
            from etf_quant.entry_index import update_and_evaluate_entry_index

            entry_idx = update_and_evaluate_entry_index(
                trade_date=trade_date or None,
                hs_live=hs_live if hs_live else None,
                persist=False,
            )
        except Exception:
            entry_idx = None

    dh_raw = data_health if data_health is not None else (result.get("data_health") or {})
    dh_issues: list[dict[str, Any]] = [dict(x) for x in (dh_raw.get("issues") or [])]
    seen_comps = {str(x.get("component", "")) for x in dh_issues}
    if ah_status == "ERROR" and "ah_model" not in seen_comps:
        dh_issues.insert(
            0,
            {
                "severity": "ERROR",
                "component": "ah_model",
                "title": "策略④ 原生高股息模型异常（已隔离）",
                "detail": str((ah_result or {}).get("error", "未知异常"))[:200],
                "urgent": True,
                "count": 1,
            },
        )
    if hs_status == "ERROR" and "hs300_model" not in seen_comps:
        dh_issues.insert(
            0,
            {
                "severity": "ERROR",
                "component": "hs300_model",
                "title": "策略⑥ 沪深300高股息Pro模型异常（已隔离）",
                "detail": str((hs_res or {}).get("error", "未知异常"))[:200],
                "urgent": True,
                "count": 1,
            },
        )
    s8_res = result.get("strategy8_result") or {}
    s8_live: dict[str, Any] = {}
    if s8_res and s8_res.get("status") != "ERROR":
        if isinstance(s8_res.get("live"), dict):
            s8_live = s8_res["live"]
        elif "m4_ultra" in s8_res or "hs300_ultra" in s8_res:
            s8_live = s8_res
    if s8_res.get("status") == "ERROR" and "strategy8_model" not in seen_comps:
        dh_issues.insert(
            0,
            {
                "severity": "ERROR",
                "component": "strategy8_model",
                "title": "策略⑧ 双核Ultra模型异常（已隔离）",
                "detail": str(s8_res.get("error", "未知异常"))[:200],
                "urgent": True,
                "count": 1,
            },
        )
    if hs_live.get("reset_overdue") and "hs300_pool_reset" not in seen_comps:
        exp_tag = str(hs_live.get("expected_reset_tag") or "")
        dh_issues.insert(
            0,
            {
                "severity": "ERROR",
                "component": "hs300_pool_reset",
                "title": f"策略⑥ {exp_tag} 半年动态20池换血未完成",
                "detail": f"当前仍沿用旧池({hs_live.get('pool_reset_tag', '')})，旧持仓已安全保护；下个交易日自动重试，也可在 Actions 手动补跑。",
                "urgent": True,
                "count": 1,
            },
        )
    dh_urgent_issues = [x for x in dh_issues if x.get("urgent")]
    dh_warn_issues = [x for x in dh_issues if not x.get("urgent")]
    has_urgent_data_alert = bool(dh_urgent_issues)

    moved_sids = [sid for sid, _ in STRATEGY_SPECS if smap.get(sid, {}).get("trades_count", 0) > 0]
    focus_sids = ("m4_ultra_wf", "hs300_ultra", "m4_weekly", "hs300_div20")
    focus_moved_sids = [sid for sid in focus_sids if sid in moved_sids]
    other_moved_sids = [sid for sid in moved_sids if sid not in focus_sids]
    focus_trades_count = sum(int(smap.get(sid, {}).get("trades_count", 0)) for sid in focus_moved_sids)
    other_trades_count = sum(int(smap.get(sid, {}).get("trades_count", 0)) for sid in other_moved_sids)
    focus_has_action = bool(focus_moved_sids) or hs_has_real_action
    other_has_action = bool(other_moved_sids) or ah_has_real_action
    _subj_name = {
        "m4_ultra_wf": "⑧ETF",
        "hs300_ultra": "⑧股票",
        "m4_weekly": "②M4",
        "hs300_div20": "⑥HS300-Pro",
        "m1_daily": "①M1",
        "s15_dividend": "③S15",
        "ah_div20": "④高股息",
    }

    if focus_has_action:
        f_bits: list[str] = []
        if focus_moved_sids:
            f_names = "/".join(_subj_name.get(sid, smap[sid]["name"]) for sid in focus_moved_sids)
            f_bits.append(f"{f_names} {focus_trades_count}笔")
        if hs_has_real_action:
            hs_hl = "/".join(x["name"] for x in hs_triggered[:3])
            if "hs300_div20" in focus_moved_sids:
                f_bits.append(f"⑥{hs_hl}")
            else:
                f_bits.append(f"⑥HS300-Pro({hs_hl})")
        if other_has_action:
            if other_trades_count > 0:
                f_bits.append(f"观察池{other_trades_count}笔")
            elif ah_has_real_action:
                f_bits.append("④事件")
        if delayed:
            prefix = "[⚠️已过收盘·主力次日补单]"
        elif hs_has_real_action and not focus_moved_sids:
            if any(x.get("code") == "BREAKER" for x in hs_triggered):
                prefix = "[🚨主力·⑥急杀熔断]"
            elif any(x.get("code") == "POOL_RESET" for x in hs_triggered):
                prefix = "[🔄主力·⑥动态池换血]"
            elif any(x.get("code") == "DD_BRAKE" for x in hs_triggered):
                prefix = "[🛡️主力·⑥回撤刹车]"
            else:
                prefix = "[🔴主力调仓]"
        else:
            prefix = "[🔴主力调仓]"
        subject = f"{prefix} {trade_date} | {' + '.join(f_bits)}"
    elif other_has_action:
        o_bits: list[str] = []
        if other_moved_sids:
            o_names = "/".join(_subj_name.get(sid, smap[sid]["name"]) for sid in other_moved_sids)
            o_bits.append(f"{o_names} 共{other_trades_count}笔")
        if ah_has_real_action:
            ah_hl = "/".join(x["name"] for x in ah_triggered[:3])
            o_bits.append(f"④高股息({ah_hl})")
        prefix = "[⚠️已过收盘·仅观察池]" if delayed else "[观察池调仓·主力不动]"
        subject = f"{prefix} {trade_date} | {' + '.join(o_bits)}"
    elif is_heartbeat:
        c8_ret_str = _fmt_pct_signed(float(combo_ultra_sum["cum_ret"])) if combo_ultra_sum else ""
        c7_ret_str = _fmt_pct_signed(float(combo_v2_sum["cum_ret"])) if combo_v2_sum else ""
        subject = f"[八策略周报·主力不动] {trade_date} | ⑧中频Ultra {c8_ret_str} · ⑦Pro {c7_ret_str}".replace("  ", " ")
    elif inact_warn:
        subject = f"[⏰GitHub 60天续期提醒] {trade_date} | 距停用仅剩 {inact_left} 天，请登录提交一次"
    elif pat_warn:
        if pat_left > 0:
            subject = f"[🔑cron-job Token续期提醒] {trade_date} | 距到期仅剩 {pat_left} 天({pat_exp})，请更换 GitHub Token"
        else:
            subject = f"[🚨cron-job Token已过期] {trade_date} | 已于 {pat_exp} 到期，请立即更换 GitHub Token"
    elif imb_warn or imb2_warn or imbu_warn:
        bits = []
        if imbu_warn:
            bits.append(f"⑧双核Ultra中频错峰 {imbu_w_m4:.1f}/{imbu_w_hs:.1f}")
        if imb2_warn:
            bits.append(f"⑦双核Pro {imb2_w_m4:.1f}/{imb2_w_hs:.1f}")
        if imb_warn:
            bits.append(f"⑤原生双核 {imb_w_m4:.1f}/{imb_w_ah:.1f}")
        subject = f"[⚖️双核50/50仓位失衡提醒] {trade_date} | {' · '.join(bits)}（建议调回50/50）"
    elif has_urgent_data_alert:
        top_titles = " / ".join(str(x.get("title", "数据异常")) for x in dh_urgent_issues[:2])
        subject = f"[⚠️数据更新异常] {trade_date} | {top_titles}"
    else:
        subject = f"[八策略日报·主力不动] {trade_date} | 今日无调仓"

    if has_urgent_data_alert and not subject.startswith("[⚠️数据更新异常]"):
        subject += f" | ⚠️数据更新异常({len(dh_urgent_issues)}项)"

    if inact_warn and not subject.startswith("[⏰GitHub 60天续期提醒]"):
        subject += f" · ⚠️60天续期剩{inact_left}天"
    if pat_warn and not subject.startswith(("[🔑cron-job Token", "[🚨cron-job Token")):
        subject += f" · 🔑Token剩{pat_left}天" if pat_left > 0 else " · 🚨Token已过期"
    if (imbu_warn or imb2_warn or imb_warn) and not subject.startswith("[⚖️双核50/50仓位失衡提醒]"):
        _imb_tags: list[str] = []
        if imbu_warn:
            _imb_tags.append(f"⑧{imbu_short}")
        if imb2_warn:
            _imb_tags.append(f"⑦{imb2_short}")
        if imb_warn:
            _imb_tags.append(f"⑤{imb_short}")
        subject = f"[⚖️仓位失衡{'/'.join(_imb_tags)}] " + subject

    # Benchmark reference returns for excess-return columns
    nq_cum = float(bmap.get("bench_513100", {}).get("cum_ret", 0.0))
    hs_cum = float(bmap.get("bench_510300", {}).get("cum_ret", 0.0))

    # Plain-text version (improves deliverability & readable on watches/locked screens)
    t_lines = [
        subject,
        f"生成时间: {time_bjt} BJT | 行情源: {quote_src}",
        f"执行提示: {'已过15:00收盘，请于下一交易日 09:30 开盘集合竞价/开盘5分钟内执行，切勿盘中追高' if delayed else '盘中尾盘准时生成，请于 15:00 收盘前按限价单执行'}",
        f"QDII溢价: 513100={prem_nq:.2f}% | 513500={prem_sp:.2f}% (差={prem_diff:+.2f}%)",
    ]
    if dh_urgent_issues:
        t_lines.append(f"⚠️ 数据源更新异常预警（共 {len(dh_urgent_issues)} 项紧急异常，请检查网络或接口）:")
        for di in dh_urgent_issues:
            t_lines.append(f"  - [{di.get('severity','ERROR')}] {di.get('title','')}: {di.get('detail','')}")
    elif dh_warn_issues:
        t_lines.append(f"ℹ️ 数据源一般提示（共 {len(dh_warn_issues)} 项，不影响本次运行）:")
        for di in dh_warn_issues:
            t_lines.append(f"  - {di.get('title','')}: {di.get('detail','')}")
    if inact_warn:
        t_lines.append(
            f"⏰ GitHub 60天防停用续期提醒: 上次人工提交 {inact_last}（已过 {inact_days} 天，距自动停用仅剩 {inact_left} 天）。"
            "请花10秒打开 https://github.com/Alan757/etf-quant/edit/main/README.md 末尾增删一个空行/空格并点 Commit changes"
            "（仅点 Run workflow 可能无法重置60天计时；若已停用需先在 https://github.com/Alan757/etf-quant/actions/workflows/daily_paper.yml 点 Enable workflow）。"
        )
    if pat_warn:
        pat_state = f"距到期仅剩 {pat_left} 天" if pat_left > 0 else (f"今日到期" if pat_left == 0 else f"已过期 {abs(pat_left)} 天")
        t_lines.append(
            f"🔑 cron-job.org GitHub Token 续期提醒: 到期日 {pat_exp}（{pat_state}）。"
            "请打开 https://github.com/settings/personal-access-tokens/new 新建 Fine-grained Token（仅勾选 Alan757/etf-quant，Actions: Read and write），"
            "前往 https://console.cron-job.org/jobs 替换 Header 中的 Authorization: Bearer ...，"
            "并在 https://github.com/Alan757/etf-quant/settings/variables/actions 更新 CRON_PAT_EXPIRE_DATE。"
        )
    if imbu_warn:
        t_lines.append(
            f"⚖️ ⑧ 双核Ultra中频错峰 50/50 仓位失衡提醒: 当前实时配比 ⑧-ETF {imbu_w_m4:.1f}% / ⑧-股票 {imbu_w_hs:.1f}%（已偏离 60/40 边界）。"
            f"建议将超配的 {cu_bal['heavy_side']} 约 {cu_bal['transfer_pct']:.1f}% 总资金划转至 {cu_bal['light_side']}，恢复 50/50 平衡。"
        )
    elif imbu_near:
        t_lines.append(
            f"💡 ⑧ 双核Ultra中频错峰 50/50 配比接近 60/40（当前 ⑧-ETF {imbu_w_m4:.1f}% / ⑧-股票 {imbu_w_hs:.1f}%）：暂未触发硬再平衡，如有新资金可优先补弱腿（{cu_bal['light_side']}）。"
        )
    if imb2_warn:
        t_lines.append(
            f"⚖️ ⑦ 双核Pro 50/50 仓位失衡提醒: 当前实时配比 ② M4 {imb2_w_m4:.1f}% / ⑥ HS300-Pro {imb2_w_hs:.1f}%（已偏离 60/40 边界）。"
            f"建议将超配的 {c2_bal['heavy_side']} 约 {c2_bal['transfer_pct']:.1f}% 总资金划转至 {c2_bal['light_side']}，恢复 50/50 平衡。"
        )
    elif imb2_near:
        t_lines.append(
            f"💡 ⑦ 双核Pro 50/50 配比接近 60/40（当前 ② M4 {imb2_w_m4:.1f}% / ⑥ HS300-Pro {imb2_w_hs:.1f}%）：暂未触发硬再平衡，如有新资金可优先补弱腿（{c2_bal['light_side']}）。"
        )
    if imb_warn:
        t_lines.append(
            f"⚖️ 双核 50/50 仓位失衡提醒: 当前实时配比 ② M4 {imb_w_m4:.1f}% / ④ 高股息 {imb_w_ah:.1f}%（已偏离 60/40 边界）。"
            f"建议将超配的 {c_bal['heavy_side']} 约 {c_bal['transfer_pct']:.1f}% 总资金划转至 {c_bal['light_side']}（或用新增资金优先补仓 {c_bal['light_side']}），恢复 50/50 平衡。"
        )
    elif imb_near:
        t_lines.append(
            f"💡 双核 50/50 配比接近 60/40（当前 ② M4 {imb_w_m4:.1f}% / ④ 高股息 {imb_w_ah:.1f}%）：暂未触发硬再平衡，如有新资金可优先补弱腿（{c_bal['light_side']}）。"
        )
    if dash_url:
        t_lines.append(f"在线看板(含八策略白话详解与策略⑧专页): {dash_url}")
    def _append_trade_lines(lines: list[str], si: dict[str, Any]) -> None:
        lines.append(f"\n[{si['name']}]")
        lines.append(f"  调仓前: {si.get('before_detail', si.get('before_holding', '-'))}")
        for tr in si.get("trades", []):
            pnl_txt = f" | 已实现 {tr['realized_pnl']:+.2f}元" if tr["action"] == "SELL" else ""
            lines.append(
                f"  指令: {tr['action']} {tr['name']}({tr['code'][2:]}) {tr['shares']}股 @ {tr['exec_price']:.4f} "
                f"(金额 {tr['amount']:.2f}元, 1万参考 {tr['amount']/10:.0f}元, 费用 {tr['commission']:.2f}元{pnl_txt})"
            )
        for sk in si.get("skipped_limits", []):
            lines.append(f"  ⚠️ 涨跌停未成交: {sk}")
        lines.append(f"  调仓后: {si.get('actual_detail', si.get('actual_holding', '-'))}")
        lines.append(f"  原因: {si.get('reason', '-')}")

    t_lines.append("\n=== 一、主力组合专区（3秒速览）：💎⑧ 中频错峰 Ultra & 🚀⑦ 双核 Pro ===")
    if focus_has_action:
        t_timing = "⚠️已过15:00收盘，请于次日 09:30 开盘5分钟内补单" if delayed else "请于 15:00 收盘前按限价单执行"
        if focus_trades_count > 0:
            t_lines.append(f"🔴 主力今日需操作（共 {focus_trades_count} 笔）· {t_timing}")
        else:
            t_lines.append(f"🚨 主力⑥触发模型事件（{len(hs_triggered)} 项）· {t_timing}")
        for sid in focus_moved_sids:
            _append_trade_lines(t_lines, smap[sid])
        if hs_triggered:
            for ev in hs_triggered:
                pw = float(ev.get("prev_weight", 0.0))
                cw = float(ev.get("target_weight", 0.0))
                t_lines.append(
                    f"  * ⑥ {ev.get('name','')}({ev.get('symbol','')}) [{ev.get('sector','')}] {ev.get('event_type', ev.get('tier_cn',''))} "
                    f"| 权重: {pw*100:.1f}%→{cw*100:.1f}% | {ev.get('reason','')}"
                )
    else:
        t_days = f" · 距⑥调仓 {hs_live.get('days_to_next_rebal', 0)} 天" if hs_live else ""
        t_other = (
            f" ｜ 观察池另有 {other_trades_count} 笔变动（见分界线下方）"
            if other_trades_count > 0
            else (" ｜ ④观察池有事件（见分界线下方）" if ah_has_real_action else "")
        )
        t_delay = " · 定时略延迟，今日无主力指令无需补单" if delayed else ""
        t_lines.append(f"✅ 今日主力无需动手（⑧ 中频Ultra / ⑦ Pro 稳态持有 · ⑧配比 {imbu_w_m4:.0f}/{imbu_w_hs:.0f} · ⑦配比 {imb2_w_m4:.0f}/{imb2_w_hs:.0f}{t_days}{t_delay}）{t_other}")

    for sid in focus_sids:
        si = smap.get(sid)
        if not si:
            continue
        ex_nq = si["cum_ret"] - nq_cum
        t_lines.append(
            f"- {si['name']}: {si['equity']:,.2f}元 | 累计 {_fmt_pct_signed(si['cum_ret'])} | "
            f"今日 {_fmt_pct_signed(si['daily_ret'])} | 相对纳指 {_fmt_pct_signed(ex_nq)} | "
            f"回撤 {si['dd']*100:.2f}% | {si['actual_holding']}"
        )
    if combo_ultra_sum:
        ex_nq = float(combo_ultra_sum["cum_ret"]) - nq_cum
        imbu_tag = (
            f"失衡{imbu_short}"
            if imbu_warn
            else (f"接近60/40({imbu_short})" if imbu_near else f"配比{imbu_w_m4:.0f}/{imbu_w_hs:.0f}")
        )
        t_lines.append(
            f"- 💎⑧ {combo_ultra_sum['name']}: {combo_ultra_sum['equity']:,.2f}元 | 累计 {_fmt_pct_signed(combo_ultra_sum['cum_ret'])} | "
            f"今日 {_fmt_pct_signed(combo_ultra_sum['daily_ret'])} | 相对纳指 {_fmt_pct_signed(ex_nq)} | "
            f"回撤 {combo_ultra_sum['dd']*100:.2f}% | 双腿 {imbu_tag} ({combo_ultra_sum.get('formula', COMBO_ULTRA_SPEC[2])})"
        )
    if combo_v2_sum:
        ex_nq = float(combo_v2_sum["cum_ret"]) - nq_cum
        imb2_tag = (
            f"失衡{imb2_short}"
            if imb2_warn
            else (f"接近60/40({imb2_short})" if imb2_near else f"配比{imb2_w_m4:.0f}/{imb2_w_hs:.0f}")
        )
        t_lines.append(
            f"- 🚀⑦ {combo_v2_sum['name']}: {combo_v2_sum['equity']:,.2f}元 | 累计 {_fmt_pct_signed(combo_v2_sum['cum_ret'])} | "
            f"今日 {_fmt_pct_signed(combo_v2_sum['daily_ret'])} | 相对纳指 {_fmt_pct_signed(ex_nq)} | "
            f"回撤 {combo_v2_sum['dd']*100:.2f}% | 双腿 {imb2_tag} ({combo_v2_sum.get('formula', COMBO_V2_SPEC[2])})"
        )

    # Plain-text Entry Index block immediately under focus KPIs
    if entry_idx:
        ei_tier = entry_idx.get("tier") or {}
        ei_sub = entry_idx.get("sub_scores") or {}
        t_lines.append(
            f"\n[🧭 双核⑦/⑧通用推荐入市指数·持股体验：{entry_idx['score']:.1f}/100 ({ei_tier.get('short_label', '')} · 较5日前 {entry_idx.get('delta_5d', 0.0):+.1f})]"
        )
        t_lines.append(
            f"双副分：长期赔率分 {ei_sub.get('val_odds_score', 0.0):.0f} | 短期防坑分 {ei_sub.get('dd_safety_score', 0.0):.0f}"
        )
        if entry_idx.get("s8_history_summary"):
            t_lines.append(f"{entry_idx.get('s8_history_summary', '')}")
        if entry_idx.get("history_summary"):
            t_lines.append(f"🚀⑦ {entry_idx.get('history_summary', '')}")
        t_lines.append("18年回测显示偏热区持币等高分在1年/2年维度几乎全部跑输直接满仓。")

    def _fmt_w_brief(wm: dict[str, Any] | None) -> str:
        if not wm:
            return "-"
        items = sorted(
            ((str(k), float(v)) for k, v in wm.items() if float(v) >= 0.005),
            key=lambda x: x[1],
            reverse=True,
        )
        parts = [f"{_etf_name(c)}({c[2:]}) {v*100:.0f}%" for c, v in items]
        tot_w = sum(v for _, v in items)
        if tot_w < 0.99:
            parts.append(f"现金 {(1.0 - tot_w)*100:.0f}%")
        return " + ".join(parts) if parts else "100%现金"

    s8_m4u = (s8_live.get("m4_ultra") or {}) if isinstance(s8_live, dict) else {}
    s8_hsu = (s8_live.get("hs300_ultra") or {}) if isinstance(s8_live, dict) else {}
    s8_hsu_cmp = list(s8_hsu.get("comparison") or [])

    if smap.get("m4_ultra_wf"):
        t_lines.append(f"\n💎 ⑧-ETF 中频错峰当前持仓(核周五+卫三五·6%防碎单·短融511360防守): {smap['m4_ultra_wf'].get('actual_detail', smap['m4_ultra_wf'].get('actual_holding', '-'))}")
        if s8_m4u.get("weights"):
            t_lines.append(
                f"  周三/周五合并目标: 周三[{_fmt_w_brief(s8_m4u.get('w_wed'))}] · "
                f"周五[{_fmt_w_brief(s8_m4u.get('w_fri'))}] → 合并[{_fmt_w_brief(s8_m4u.get('weights'))}]"
            )
    if smap.get("hs300_ultra"):
        t_lines.append(f"💎 ⑧-股票 Ultra 当前持仓(Score/vol60·纯现金防守): {smap['hs300_ultra'].get('actual_detail', smap['hs300_ultra'].get('actual_holding', '-'))}")
        for r in s8_hsu_cmp:
            ws8 = float(r.get("w_s8", 0.0))
            ws6 = float(r.get("w_s6", 0.0))
            t_lines.append(
                f"  #{r.get('rank','-')} {r.get('name','')}({r.get('symbol','')}) [{r.get('sector','')}] "
                f"⑧ {ws8*100:.1f}% (vs⑥ {ws6*100:.1f}%) · 10万 {ws8*100000:,.0f} / 1万 {ws8*10000:,.0f} | "
                f"现价 {float(r.get('price',0.0)):.2f} | 股息 {float(r.get('dy_pct',0.0)):.2f}%"
            )

    if smap.get("m4_weekly"):
        t_lines.append(f"\n② M4 周频当前持仓: {smap['m4_weekly'].get('actual_detail', smap['m4_weekly'].get('actual_holding', '-'))}")

    # Plain-text HS300-Pro compact block inside Section 1
    t_lines.append("\n[⑥ 沪深300高股息 Top4(Pro · P1回撤刹车 + 22/16%熔断)]")
    if hs_status == "ERROR":
        t_lines.append(f"- ⚠️ 今日沪深300高股息Pro异常，已隔离不影响其他策略: {(hs_res or {}).get('error', '')}")
    elif hs_live:
        hs_avg_dy = float(np.mean([s["dy_pct"] for s in hs_top])) if hs_top else 0.0
        hs_board_txt = " | 🔒仅主板下单模式" if hs_live.get("exclude_star_chinext") else ""
        t_lines.append(
            f"动态池 {hs_live.get('pool_reset_tag','2026-05')} | "
            f"P1回撤 {float(hs_live.get('dd_250_pct',0.0)):+.2f}% ({'🛡️P1半仓' if hs_live.get('dd_brake_active') else '🟢满仓'}) | "
            f"急杀波动 {float(hs_live.get('pool_dvol20_pct',0.0)):.2f}% ({'🚨熔断0%' if hs_live.get('dvol_breaker_active') else '🟢正常'}) | "
            f"Top4均息 {hs_avg_dy:.2f}% | 距调仓 {hs_live.get('days_to_next_rebal',0)} 天{hs_board_txt}"
        )
        for s in hs_top:
            w = float(s["target_weight"])
            t_lines.append(f"  #{s['rank']} {s['name']}({s['symbol']}) [{s['sector']}] {w*100:.1f}% (1万 {w*10000:,.0f}) | 现价 {s['price']:.2f} | 股息 {s['dy_pct']:.2f}%")
        t_lines.append("  执行提示: 换股/风控变仓立即执行；仍在Top4的老持仓偏离目标<10%时不动(已同步至模拟盘)；小资金单只目标>=0.45手可凑1手，买不起则跳过并将零头补给其他持仓(单票<=40%)。")
        hs_fb = hs_live.get("mainboard_fallback") or {}
        if hs_fb.get("has_star_chinext_in_top4"):
            blk = "、".join(f"{b['name']}({b['symbol']}·{b['board']})" for b in (hs_fb.get("blocked_stocks") or []))
            t_lines.append(f"  ⚠️ 无双创板权限 · 纯主板替代 Top4 方案（当期含双创: {blk}）：")
            for a in (hs_fb.get("alt_top4") or []):
                aw = float(a["target_weight"])
                t_lines.append(f"    替代 #{a['rank']} {a['name']}({a['symbol']}) [{a['sector']}] {aw*100:.1f}% (10万 {aw*100000:,.0f} / 1万 {aw*10000:,.0f}) | 现价 {a['price']:.2f} | 股息 {a['dy_pct']:.2f}%")
            t_lines.append("  永久切换仅主板模式: https://github.com/Alan757/etf-quant/settings/variables/actions 新增 HS300_EXCLUDE_STAR_CHINEXT = true")

    t_lines.append("\n================ 以下为非主力观察池 & 完整数据明细（忙时可略过） ================")
    t_lines.append("\n=== 二、非主力观察池今日操作（① M1 / ③ S15 / ④ 原生高股息） ===")
    if other_moved_sids:
        for sid in other_moved_sids:
            _append_trade_lines(t_lines, smap[sid])
    if ah_status == "ERROR":
        t_lines.append(f"- ⚠️ 策略④ 原生高股息数据异常，已隔离不影响其他策略: {(ah_result or {}).get('error', '')}")
    elif ah_has_real_action:
        for ev in ah_triggered:
            pw = float(ev.get("prev_weight", 0.0))
            cw = float(ev.get("target_weight", 0.0))
            if ev.get("code") in ("SHIELD", "BREAKER"):
                t_lines.append(
                    f"  * ④ {ev['name']}({ev['symbol']}) [{ev['sector']}] {ev.get('event_type', ev['tier_cn'])} | "
                    f"目标权益仓位: {pw*100:.0f}%→{cw*100:.0f}% | {ev.get('reason', '')}"
                )
            else:
                t_lines.append(
                    f"  * ④ {ev['name']}({ev['symbol']}) [{ev['sector']}] {ev.get('event_type', ev['tier_cn'])} "
                    f"({pw*100:.1f}%→{cw*100:.1f}%) | 现价 {ev['price']:.2f} | 股息 {ev['dy_pct']:.2f}%(分位{ev.get('dy_pct_rank_3y_pct',50)}%)"
                )
    if (not other_moved_sids) and (not ah_has_real_action) and (ah_status != "ERROR"):
        t_lines.append("✅ 非主力观察池（① M1 / ③ S15 / ④ 原生高股息）今日均无买卖操作，最新持仓见下表。")

    t_lines.append("\n=== 三、八大策略 & 基准完整收益与当前持仓总表（同起点 100,000 元） ===")
    for sid in focus_sids:
        si = smap.get(sid)
        if not si:
            continue
        ex_nq = si["cum_ret"] - nq_cum
        ex_hs = si["cum_ret"] - hs_cum
        t_lines.append(
            f"- {si['name']}: {si['equity']:,.2f}元 | 累计 {_fmt_pct_signed(si['cum_ret'])} | "
            f"今日 {_fmt_pct_signed(si['daily_ret'])} | 相对纳指 {_fmt_pct_signed(ex_nq)} | "
            f"相对沪深300 {_fmt_pct_signed(ex_hs)} | 回撤 {si['dd']*100:.2f}% | {si['actual_holding']}"
        )
    if combo_ultra_sum:
        ex_nq = float(combo_ultra_sum["cum_ret"]) - nq_cum
        ex_hs = float(combo_ultra_sum["cum_ret"]) - hs_cum
        t_lines.append(
            f"- 💎⑧ {combo_ultra_sum['name']}: {combo_ultra_sum['equity']:,.2f}元 | 累计 {_fmt_pct_signed(combo_ultra_sum['cum_ret'])} | "
            f"今日 {_fmt_pct_signed(combo_ultra_sum['daily_ret'])} | 相对纳指 {_fmt_pct_signed(ex_nq)} | "
            f"相对沪深300 {_fmt_pct_signed(ex_hs)} | 回撤 {combo_ultra_sum['dd']*100:.2f}% | "
            f"加权合成: {combo_ultra_sum.get('formula', COMBO_ULTRA_SPEC[2])} (无独立持仓)"
        )
    if combo_v2_sum:
        ex_nq = float(combo_v2_sum["cum_ret"]) - nq_cum
        ex_hs = float(combo_v2_sum["cum_ret"]) - hs_cum
        t_lines.append(
            f"- 🚀 {combo_v2_sum['name']}: {combo_v2_sum['equity']:,.2f}元 | 累计 {_fmt_pct_signed(combo_v2_sum['cum_ret'])} | "
            f"今日 {_fmt_pct_signed(combo_v2_sum['daily_ret'])} | 相对纳指 {_fmt_pct_signed(ex_nq)} | "
            f"相对沪深300 {_fmt_pct_signed(ex_hs)} | 回撤 {combo_v2_sum['dd']*100:.2f}% | "
            f"加权合成: {combo_v2_sum.get('formula', COMBO_V2_SPEC[2])} (无独立持仓)"
        )
    for sid, _ in STRATEGY_SPECS:
        if sid in focus_sids:
            continue
        si = smap.get(sid)
        if not si:
            continue
        ex_nq = si["cum_ret"] - nq_cum
        ex_hs = si["cum_ret"] - hs_cum
        t_lines.append(
            f"- {si['name']}: {si['equity']:,.2f}元 | 累计 {_fmt_pct_signed(si['cum_ret'])} | "
            f"今日 {_fmt_pct_signed(si['daily_ret'])} | 相对纳指 {_fmt_pct_signed(ex_nq)} | "
            f"相对沪深300 {_fmt_pct_signed(ex_hs)} | 回撤 {si['dd']*100:.2f}% | {si['actual_holding']}"
        )
    if combo_sum:
        ex_nq = float(combo_sum["cum_ret"]) - nq_cum
        ex_hs = float(combo_sum["cum_ret"]) - hs_cum
        t_lines.append(
            f"- ⭐ {combo_sum['name']}: {combo_sum['equity']:,.2f}元 | 累计 {_fmt_pct_signed(combo_sum['cum_ret'])} | "
            f"今日 {_fmt_pct_signed(combo_sum['daily_ret'])} | 相对纳指 {_fmt_pct_signed(ex_nq)} | "
            f"相对沪深300 {_fmt_pct_signed(ex_hs)} | 回撤 {combo_sum['dd']*100:.2f}% | "
            f"加权合成: {combo_sum.get('formula', COMBO_SPEC[2])} (无独立持仓)"
        )
    for bkey, blabel, bhold in BENCH_DISPLAY_ORDER:
        bm = bmap.get(bkey)
        if not bm:
            continue
        ex_nq = bm["cum_ret"] - nq_cum if bkey != "bench_513100" else 0.0
        ex_hs = bm["cum_ret"] - hs_cum if bkey != "bench_510300" else 0.0
        t_lines.append(
            f"- {blabel}: {bm['equity']:,.2f}元 | 累计 {_fmt_pct_signed(bm['cum_ret'])} | "
            f"今日 {_fmt_pct_signed(bm['daily_ret'])} | 相对纳指 {_fmt_pct_signed(ex_nq)} | "
            f"相对沪深300 {_fmt_pct_signed(ex_hs)} | 回撤 {bm['dd']*100:.2f}% | {bhold}"
        )

    # Compact ④ status line (expand Top4 ONLY when ah_triggered)
    if ah_live:
        macro = ah_live.get("macro") or {}
        avg_dy = float(np.mean([s["dy_pct"] for s in ah_top])) if ah_top else 0.0
        b_pct = float(ah_live.get("breadth_pct", 100.0))
        b_cnt = int(ah_live.get("breadth_above_count", 20))
        sh_txt = "🛡️护盾半仓(50%)" if ah_live.get("shield_active") else "🟢满仓(100%)"
        dv_pct = float(ah_live.get("pool_dvol20_pct", 0.0))
        brk_txt = "🚨熔断(0%)" if ah_live.get("dvol_breaker_active") else "🟢正常"
        traps_t = [s["name"] for s in ah_signals if not s.get("fund_ok", True)]
        trap_str = f" | 排雷剔除: {'、'.join(traps_t)}" if traps_t else ""
        t_lines.append(
            f"\n④ 原生高股息风控状态：MA120广度 {b_pct:.0f}%({b_cnt}/20) {sh_txt} | "
            f"急杀波动 {dv_pct:.2f}% {brk_txt} | Top4均息 {avg_dy:.2f}% | "
            f"中债10Y {macro.get('cn10y', 0.0):.2f}% | 距调仓 {ah_live.get('days_to_next_rebal', 0)} 天{trap_str}"
        )
        if ah_triggered:
            t_lines.append("  ④ 当前 Top4 核心持仓明细:")
            for s in ah_top:
                w = float(s["target_weight"])
                t_lines.append(
                    f"    #{s['rank']} {s['name']}({s['symbol']}) [{s['sector']}] {w*100:.1f}% "
                    f"(10万 {w*100000:,.0f} / 1万 {w*10000:,.0f}) | 现价 {s['price']:.2f} | 股息 {s['dy_pct']:.2f}%"
                )
    text_body = "\n".join(t_lines)

    # HTML version (clean inline CSS for QQ / 163 / Gmail / Apple Mail)
    btn_html = ""
    if dash_url:
        d_base = dash_url.rstrip("/")
        btn_html = (
            f'<a href="{html.escape(d_base)}/#ultra8" style="display:inline-block;background:#0d9488;color:#ffffff;text-decoration:none;padding:6px 12px;border-radius:6px;font-size:11.5px;font-weight:700;white-space:nowrap;">⚖️ 双方案对比 ↗</a>'
            f'<a href="{html.escape(d_base)}/" style="display:inline-block;background:#2563eb;color:#ffffff;text-decoration:none;padding:6px 10px;border-radius:6px;font-size:11.5px;font-weight:700;margin-left:6px;white-space:nowrap;">📊 实盘看板</a>'
            f'<a href="{html.escape(d_base)}/#guide" style="display:inline-block;background:rgba(255,255,255,0.12);color:#e2e8f0;border:1px solid rgba(255,255,255,0.28);text-decoration:none;padding:5px 9px;border-radius:6px;font-size:11.5px;font-weight:600;margin-left:6px;white-space:nowrap;">📖 使用手册</a>'
        )

    # Compact 7-strategy Executive Summary Strip (2 clean rows, email-safe table layout)
    _scol = {
        "m1_daily": "#ef4444",
        "m4_weekly": "#0ea5e9",
        "s15_dividend": "#10b981",
        "ah_div20": "#f59e0b",
        "hs300_div20": "#06b6d4",
        "m4_ultra_wf": "#14b8a6",
        "hs300_ultra": "#0284c7",
    }
    _sshort = {
        "m1_daily": "① M1 日频",
        "m4_weekly": "② M4 周频",
        "s15_dividend": "③ S15 红利",
        "ah_div20": "④ 原生高股息",
        "hs300_div20": "⑥ HS300-Pro",
        "m4_ultra_wf": "⑧-ETF 中频错峰",
        "hs300_ultra": "⑧-股票 Ultra",
    }
    def _strat_cell(sid: str, width_pct: str = "25%", show_meta: bool = False) -> str:
        si = smap.get(sid)
        if not si:
            return f'<td style="width:{width_pct};padding:7px 6px;"></td>'
        col = _scol.get(sid, "#2563eb")
        tc = int(si.get("trades_count", 0))
        act_tag = f"调仓 {tc} 笔" if tc > 0 else (
            "双护盾切换" if (sid == "ah_div20" and ah_has_real_action)
            else ("Pro事件" if (sid == "hs300_div20" and hs_has_real_action) else "稳态持有")
        )
        act_bg = "#fef2f2" if tc > 0 else "#f1f5f9"
        act_fg = "#b91c1c" if tc > 0 else "#475569"
        meta_line = (
            f'<div style="font-size:10.5px;color:#64748b;margin-top:2px;">净值 {si["equity"]:,.0f} · 回撤 {si["dd"]*100:.2f}%</div>'
            if show_meta
            else ""
        )
        return (
            f'<td class="m-stack m-kpi-cell" style="width:{width_pct};padding:8px 8px;border:1px solid #e2e8f0;border-top:3px solid {col};background:#ffffff;vertical-align:top;border-radius:4px;">'
            f'<div style="font-size:11.5px;font-weight:700;color:#0f172a;white-space:nowrap;">'
            f'<span style="display:inline-block;width:7px;height:7px;border-radius:50%;background:{col};margin-right:4px;vertical-align:middle;"></span>{html.escape(_sshort.get(sid, si["name"]))}</div>'
            f'<div style="font-size:16px;font-weight:800;color:{_pct_color(si["cum_ret"])};margin-top:3px;">{_fmt_pct_signed(si["cum_ret"])}</div>'
            f'<div style="font-size:10.5px;color:#64748b;margin-top:1px;">今日 <span style="color:{_pct_color(si["daily_ret"])};font-weight:600;">{_fmt_pct_signed(si["daily_ret"])}</span></div>'
            f'{meta_line}'
            f'<div style="margin-top:5px;"><span style="display:inline-block;padding:1px 6px;border-radius:4px;background:{act_bg};color:{act_fg};font-size:10px;font-weight:600;">{act_tag}</span></div>'
            f'</td>'
        )

    focus_ultra_html = ""
    if combo_ultra_sum or smap.get("m4_ultra_wf") or smap.get("hs300_ultra"):
        u_cells = [_strat_cell("m4_ultra_wf", "33.3%", show_meta=True), _strat_cell("hs300_ultra", "33.3%", show_meta=True)]
        if combo_ultra_sum:
            imbu_bg = "#fef2f2" if imbu_severe else ("#fffbeb" if (imbu_warn or imbu_near) else "#ccfbf1")
            imbu_fg = "#b91c1c" if imbu_severe else ("#b45309" if (imbu_warn or imbu_near) else "#0f766e")
            imbu_txt = f"⚖️ 失衡 {imbu_short}" if imbu_warn else (f"💡 接近60/40 ({imbu_short})" if imbu_near else f"配比 {imbu_w_m4:.0f}/{imbu_w_hs:.0f}")
            u_cells.append(
                f'<td class="m-stack m-kpi-cell" style="width:33.4%;padding:8px 8px;border:1px solid #5eead4;border-top:3px solid #0d9488;background:#f0fdfa;vertical-align:top;border-radius:4px;">'
                f'<div style="font-size:11.5px;font-weight:700;color:#115e59;white-space:nowrap;">💎⑧ 双核Ultra中频错峰</div>'
                f'<div style="font-size:16px;font-weight:800;color:{_pct_color(combo_ultra_sum["cum_ret"])};margin-top:3px;">{_fmt_pct_signed(combo_ultra_sum["cum_ret"])}</div>'
                f'<div style="font-size:10.5px;color:#134e4a;margin-top:1px;">今日 <span style="color:{_pct_color(combo_ultra_sum["daily_ret"])};font-weight:600;">{_fmt_pct_signed(combo_ultra_sum["daily_ret"])}</span></div>'
                f'<div style="font-size:10.5px;color:#0f766e;margin-top:2px;">净值 {combo_ultra_sum["equity"]:,.0f} · 回撤 {combo_ultra_sum["dd"]*100:.2f}%</div>'
                f'<div style="margin-top:5px;"><span style="display:inline-block;padding:1px 6px;border-radius:4px;background:{imbu_bg};color:{imbu_fg};font-size:10px;font-weight:600;">{imbu_txt}</span></div>'
                f'</td>'
            )
        focus_ultra_html = (
            '<div style="font-size:12px;font-weight:700;color:#0f766e;margin:2px 0 4px 0;">💎 中频主力策略⑧：双核 Ultra 中频错峰 50/50（核周五+卫三五 · 6%防碎单 · 满额美金 + 评分/波动 · 纯短融/现金）</div>'
            '<table class="m-kpi-table" style="width:100%;border-collapse:separate;border-spacing:6px 0;margin:0 -6px 10px -6px;">'
            f'<tr>{"".join(u_cells)}</tr></table>'
        )
    focus_cells = [_strat_cell("m4_weekly", "33.3%", show_meta=True), _strat_cell("hs300_div20", "33.3%", show_meta=True)]
    if combo_v2_sum:
        imb2_pill_bg = "#fef2f2" if imb2_severe else ("#fffbeb" if (imb2_warn or imb2_near) else "#f3e8ff")
        imb2_pill_fg = "#b91c1c" if imb2_severe else ("#b45309" if (imb2_warn or imb2_near) else "#6b21a8")
        imb2_pill_txt = (
            f"⚖️ 失衡 {imb2_short}"
            if imb2_warn
            else (f"💡 接近60/40 ({imb2_short})" if imb2_near else f"配比 {imb2_w_m4:.0f}/{imb2_w_hs:.0f}")
        )
        focus_cells.append(
            f'<td class="m-stack m-kpi-cell" style="width:33.4%;padding:8px 8px;border:1px solid #d8b4fe;border-top:3px solid #a855f7;background:#faf5ff;vertical-align:top;border-radius:4px;">'
            f'<div style="font-size:11.5px;font-weight:700;color:#6b21a8;white-space:nowrap;">🚀⑦ 双核Pro 50/50</div>'
            f'<div style="font-size:16px;font-weight:800;color:{_pct_color(combo_v2_sum["cum_ret"])};margin-top:3px;">{_fmt_pct_signed(combo_v2_sum["cum_ret"])}</div>'
            f'<div style="font-size:10.5px;color:#581c87;margin-top:1px;">今日 <span style="color:{_pct_color(combo_v2_sum["daily_ret"])};font-weight:600;">{_fmt_pct_signed(combo_v2_sum["daily_ret"])}</span></div>'
            f'<div style="font-size:10.5px;color:#6b21a8;margin-top:2px;">净值 {combo_v2_sum["equity"]:,.0f} · 回撤 {combo_v2_sum["dd"]*100:.2f}%</div>'
            f'<div style="margin-top:5px;"><span style="display:inline-block;padding:1px 6px;border-radius:4px;background:{imb2_pill_bg};color:{imb2_pill_fg};font-size:10px;font-weight:600;">{imb2_pill_txt}</span></div>'
            f'</td>'
        )
    focus_strip_html = (
        '<div style="font-size:12px;font-weight:700;color:#6b21a8;margin:2px 0 4px 0;">🚀 低频主力策略⑦：双核 Pro 50/50（每周仅周五检查 1 次 · 50% ②周频M4 + 50% ⑥HS300-Pro · 纯现金无债）</div>'
        '<table class="m-kpi-table" style="width:100%;border-collapse:separate;border-spacing:6px 0;margin:0 -6px 10px -6px;">'
        f'<tr>{"".join(focus_cells)}</tr></table>'
    )

    entry_idx_html = ""
    if entry_idx:
        ei_tier = entry_idx.get("tier") or {}
        ei_col = str(ei_tier.get("color", "#0284c7"))
        ei_bg = str(ei_tier.get("bg_light", "#f0f9ff"))
        ei_emoji = str(ei_tier.get("emoji", "🧭"))
        ei_lbl = str(ei_tier.get("label", ei_tier.get("short_label", "")))
        ei_sub = entry_idx.get("sub_scores") or {}
        ei_delta = float(entry_idx.get("delta_5d", 0.0))
        ei_delta_txt = f"{ei_delta:+.1f}"
        ei_delta_col = "#16a34a" if ei_delta > 0.4 else ("#dc2626" if ei_delta < -0.4 else "#64748b")
        ei_tf = entry_idx.get("tier_stats_full") or {}
        ei_h250 = ei_tf.get("h250") or {}
        ei_h120 = ei_tf.get("h120") or {}
        ei_lt = ei_tf.get("lifetime") or {}
        ei_s8_tf = entry_idx.get("s8_tier_stats_full") or {}
        ei_s8_h250 = ei_s8_tf.get("h250") or {}
        ei_s8_lt = ei_s8_tf.get("lifetime") or {}
        ei_hist_strip = ""
        if ei_h250 and ei_lt:
            def _ei_metrics_row(tag_html: str, h250_d: dict[str, Any], lt_d: dict[str, Any]) -> str:
                p8_col_r = "#dc2626" if float(lt_d["p_loss_le8"]) >= 10 else ("#d97706" if float(lt_d["p_loss_le8"]) > 0 else "#16a34a")
                p_tr20_r = float(lt_d.get("p_trapped_20d", 0.0))
                tr_mean_r = float(lt_d.get("trapped20_rec_mean_td", lt_d.get("hit_rec_mean_td", 0.0)))
                tr_med_r = float(lt_d.get("trapped20_rec_med_td", lt_d.get("hit_rec_med_td", 0.0)))
                tr_col_r = "#dc2626" if p_tr20_r >= 55 else ("#d97706" if p_tr20_r >= 42 else ("#0284c7" if p_tr20_r >= 30 else "#16a34a"))
                return (
                    f'<div style="margin-top:3px;">{tag_html}'
                    f'<span style="display:inline-block;margin-right:8px;white-space:nowrap;">1年胜率 <b style="color:{ei_col};">{h250_d["win_rate"]:.1f}%</b></span>'
                    f'<span style="display:inline-block;margin-right:8px;white-space:nowrap;">1年均收益 <b>{h250_d["mean_ret"]:+.1f}%</b></span>'
                    f'<span style="display:inline-block;margin-right:8px;white-space:nowrap;">总体均浮亏 <b>{lt_d["mean_loss"]:.2f}%</b></span>'
                    f'<span style="display:inline-block;margin-right:8px;white-space:nowrap;">浮亏8%以上概率 <b style="color:{p8_col_r};">{lt_d["p_loss_le8"]:.1f}%</b></span>'
                    f'<span style="display:inline-block;margin-right:8px;white-space:nowrap;">被套概率 <b style="color:{tr_col_r};">{p_tr20_r:.1f}%</b>（连续20天不回本是被套）</span>'
                    f'<span style="display:inline-block;white-space:nowrap;">若被套回本平均 <b>{tr_mean_r:.0f}天</b>（中位 {tr_med_r:.0f}天）</span>'
                    f'</div>'
                )

            rows_dual = ""
            if ei_s8_h250 and ei_s8_lt:
                rows_dual += _ei_metrics_row(
                    '<span style="display:inline-block;min-width:90px;font-weight:700;color:#0f766e;">💎⑧ 中频Ultra</span> ',
                    ei_s8_h250,
                    ei_s8_lt,
                )
            rows_dual += _ei_metrics_row(
                '<span style="display:inline-block;min-width:68px;font-weight:700;color:#6d28d9;">🚀⑦ Pro</span> ',
                ei_h250,
                ei_lt,
            )
            hdr_dual = "当前档位18年满仓实测（一分双表 · ⑧ vs ⑦）：" if (ei_s8_h250 and ei_s8_lt) else "当前档位18年满仓实测："
            ei_hist_strip = (
                f'<div style="background:{ei_bg};border:1px solid {ei_col};border-radius:6px;padding:7px 10px;margin:8px 0;font-size:11.5px;color:#0f172a;line-height:1.75;">'
                f'<div style="margin-bottom:2px;"><b>{hdr_dual}</b></div>'
                f'{rows_dual}'
                f'</div>'
            )
        elif ei_h250 and ei_h120:
            ei_hist_strip = (
                f'<div style="background:{ei_bg};border:1px solid {ei_col};border-radius:6px;padding:7px 10px;margin:8px 0;font-size:11.5px;color:#0f172a;">'
                f'<b>当前档位18年满仓实测：</b>'
                f'1年胜率 <b style="color:{ei_col};">{ei_h250["win_rate"]:.1f}%</b> · '
                f'1年均收益 <b>{ei_h250["mean_ret"]:+.1f}%</b> · '
                f'前6月均浮亏 <b>{ei_h120["mean_dd"]:.2f}%</b> · '
                f'前6月跌超8%概率 <b>{ei_h120["p_dd_le8"]:.1f}%</b>'
                f'</div>'
            )
        entry_idx_html = (
            f'<div style="border:1px solid #cbd5e1;border-top:3px solid {ei_col};border-radius:8px;padding:11px 13px;margin-top:10px;margin-bottom:0;background:#ffffff;">'
            f'<table style="width:100%;border-collapse:collapse;"><tr>'
            f'<td class="m-stack" style="vertical-align:middle;">'
            f'<div style="font-size:13.5px;font-weight:700;color:#0f172a;line-height:1.45;">🧭 双核 ⑦/⑧ 通用推荐入市指数 · 持股体验 '
            f'<span style="display:inline-block;margin-left:4px;padding:2px 8px;border-radius:999px;background:{ei_col};color:#ffffff;font-size:11px;font-weight:700;vertical-align:middle;">{ei_emoji} {html.escape(ei_lbl)}</span></div>'
            f'<div style="font-size:11px;color:#64748b;margin-top:3px;">数据截至 {html.escape(str(entry_idx.get("as_of_date", "")))} · '
            f'长期赔率分 <b style="color:#0f172a;">{ei_sub.get("val_odds_score", 0.0):.0f}</b> · '
            f'短期防坑分 <b style="color:#0f172a;">{ei_sub.get("dd_safety_score", 0.0):.0f}</b> · '
            f'较5日前 <b style="color:{ei_delta_col};">{ei_delta_txt}</b></div>'
            f'</td>'
            f'<td class="m-stack m-ei-score" style="text-align:right;vertical-align:middle;white-space:nowrap;">'
            f'<span style="font-size:26px;font-weight:800;color:{ei_col};line-height:1;">{entry_idx["score"]:.1f}</span>'
            f'<span style="font-size:11px;color:#64748b;font-weight:600;"> /100</span>'
            f'</td></tr></table>'
            f'{ei_hist_strip}'
            f'<div style="font-size:10.5px;color:#64748b;margin-top:4px;line-height:1.45;">18年回测显示偏热区持币等高分在1年/2年维度几乎全部跑输直接满仓。</div>'
            f'</div>'
        )

    def _render_trade_card_html(si: dict[str, Any]) -> str:
        tr_rows = []
        tot_comm = 0.0
        tot_pnl = 0.0
        has_sell = False
        for tr in si.get("trades", []):
            act_col = "#dc2626" if tr["action"] == "BUY" else "#16a34a"
            act_lbl = "买入 BUY" if tr["action"] == "BUY" else "卖出 SELL"
            tot_comm += float(tr.get("commission", 0.0))
            if tr["action"] == "SELL":
                has_sell = True
                tot_pnl += float(tr.get("realized_pnl", 0.0))
            tr_rows.append(
                f"<tr>"
                f'<td style="padding:6px 8px;border:1px solid #e2e8f0;color:{act_col};font-weight:700;white-space:nowrap;">{act_lbl}</td>'
                f'<td style="padding:6px 8px;border:1px solid #e2e8f0;white-space:nowrap;">{html.escape(tr["name"])}({html.escape(tr["code"][2:])})</td>'
                f'<td style="padding:6px 8px;border:1px solid #e2e8f0;text-align:right;">{tr["shares"]:,}</td>'
                f'<td style="padding:6px 8px;border:1px solid #e2e8f0;text-align:right;">{tr["exec_price"]:.4f}</td>'
                f'<td style="padding:6px 8px;border:1px solid #e2e8f0;text-align:right;">{tr["amount"]:,.2f}</td>'
                f'<td style="padding:6px 8px;border:1px solid #e2e8f0;text-align:right;font-weight:700;background:#eff6ff;color:#1e3a8a;">{tr["amount"]/10:,.0f}</td>'
                f"</tr>"
            )
        skip_html = ""
        if si.get("skipped_limits"):
            skip_html = (
                '<div style="margin-top:6px;padding:6px 8px;background:#fffbeb;border:1px solid #fde68a;border-radius:4px;font-size:12px;color:#92400e;">'
                "⚠️ 涨跌停未成交：" + html.escape("；".join(si["skipped_limits"])) + "</div>"
            )
        pnl_meta = (
            f' ｜ 已实现盈亏 <span style="color:{_pct_color(tot_pnl)};font-weight:700;">{tot_pnl:+.2f}元</span>'
            if has_sell
            else ""
        )
        return f"""
        <div style="border:1px solid #cbd5e1;border-top:3px solid #2563eb;border-radius:8px;padding:10px 12px;margin-bottom:10px;background:#ffffff;">
          <div style="font-size:14px;font-weight:700;color:#0f172a;margin-bottom:6px;">
            {html.escape(si['name'])}
            <span style="font-size:11.5px;font-weight:400;color:#64748b;margin-left:8px;">当前净值 {si['equity']:,.2f}元 ({_fmt_pct_signed(si['cum_ret'])})</span>
          </div>
          <div style="font-size:12px;color:#334155;background:#f8fafc;padding:6px 9px;border-radius:4px;margin-bottom:6px;">
            <b>操作前仓位：</b>{html.escape(si.get('before_detail', si.get('before_holding', '-')))}
          </div>
          <div class="m-swipe-hint" style="display:none;font-size:10.5px;color:#64748b;margin:0 0 3px 0;">← 左右滑动查看完整列 →</div>
          <div style="overflow-x:auto;-webkit-overflow-scrolling:touch;">
            <table style="width:100%;border-collapse:collapse;font-size:11.5px;">
              <thead>
                <tr style="background:#1e293b;color:#ffffff;">
                  <th style="padding:5px 7px;text-align:left;">方向</th>
                  <th style="padding:5px 7px;text-align:left;">标的</th>
                  <th style="padding:5px 7px;text-align:right;">股数(10万)</th>
                  <th style="padding:5px 7px;text-align:right;">盘口价</th>
                  <th style="padding:5px 7px;text-align:right;">金额(10万)</th>
                  <th style="padding:5px 7px;text-align:right;background:#1d4ed8;">1万参考(元)</th>
                </tr>
              </thead>
              <tbody>{''.join(tr_rows)}</tbody>
            </table>
          </div>
          {skip_html}
          <div style="font-size:12px;color:#0f172a;background:#f0fdf4;padding:6px 9px;border-radius:4px;margin-top:6px;">
            <b>操作后仓位：</b>{html.escape(si.get('actual_detail', si.get('actual_holding', '-')))}
          </div>
          <div style="font-size:11px;color:#64748b;margin-top:5px;">
            <b>触发理由：</b>{html.escape(si.get('reason', '-'))} ｜ 佣金总计 {tot_comm:.2f}元{pnl_meta}
          </div>
        </div>"""

    hs_ev_cards_html = ""
    if hs_triggered:
        hs_ev_cards = []
        for ev in hs_triggered:
            bd = ev.get("color", "#0284c7")
            pw = float(ev.get("prev_weight", 0.0))
            cw = float(ev.get("target_weight", 0.0))
            hs_ev_cards.append(
                f'<div style="border:1px solid #e2e8f0;border-left:4px solid {bd};border-radius:6px;padding:8px 10px;margin-bottom:6px;background:#ffffff;font-size:12px;">'
                f'<div style="font-weight:700;color:#0f172a;">⑥ {html.escape(str(ev.get("name","")))}({html.escape(str(ev.get("symbol","")))}) · {html.escape(str(ev.get("sector","")))} '
                f'<span style="display:inline-block;margin-left:6px;padding:1px 6px;border-radius:4px;font-size:11px;color:#fff;background:{bd};">{html.escape(str(ev.get("event_type", ev.get("tier_cn",""))))}</span></div>'
                f'<div style="color:#334155;margin-top:3px;">权重: <b>{pw*100:.1f}% → {cw*100:.1f}%</b> · {html.escape(str(ev.get("reason","")))}</div>'
                f'</div>'
            )
        hs_ev_cards_html = "".join(hs_ev_cards)

    if focus_has_action:
        timing_hint = (
            "⚠️ 已过15:00收盘，请于次日 09:30 开盘5分钟内按限价单补单"
            if delayed
            else "请于 15:00 收盘前按卖一/买一限价单执行"
        )
        verdict_txt = (
            f"🔴 主力今日需操作（共 {focus_trades_count} 笔）· {timing_hint}"
            if focus_trades_count > 0
            else f"🚨 主力⑥触发模型事件（{len(hs_triggered)} 项）· {timing_hint}"
        )
        focus_verdict_html = (
            f'<div style="background:#fef2f2;border:1px solid #fca5a5;border-left:4px solid #dc2626;border-radius:6px;padding:8px 12px;margin-bottom:10px;font-size:12.5px;color:#991b1b;font-weight:700;">'
            f'{verdict_txt}</div>'
        )
        focus_trades_html = "".join(_render_trade_card_html(smap[sid]) for sid in focus_moved_sids) + hs_ev_cards_html
    else:
        days_str = f" · 距⑥调仓 {hs_live.get('days_to_next_rebal', 0)} 天" if hs_live else ""
        other_hint = (
            f' <span style="color:#475569;font-weight:400;">｜ 观察池另有 {other_trades_count} 笔变动（见分界线下方）</span>'
            if other_trades_count > 0
            else (' <span style="color:#475569;font-weight:400;">｜ ④观察池有事件（见分界线下方）</span>' if ah_has_real_action else "")
        )
        delay_hint = " · 定时略延迟，今日无主力指令无需补单" if delayed else ""
        focus_verdict_html = (
            f'<div style="background:#ecfdf5;border:1px solid #bbf7d0;border-left:4px solid #16a34a;border-radius:6px;padding:8px 12px;margin-bottom:10px;font-size:12.5px;color:#166534;">'
            f'<b>✅ 今日主力无需动手</b>（⑧ 中频Ultra / ⑦ Pro 稳态持有 · ⑧配比 {imbu_w_m4:.0f}/{imbu_w_hs:.0f} · ⑦配比 {imb2_w_m4:.0f}/{imb2_w_hs:.0f}{days_str}{delay_hint}）{other_hint}'
            f'</div>'
        )
        focus_trades_html = ""

    u8_pos_html = ""
    if smap.get("m4_ultra_wf") or smap.get("hs300_ultra"):
        u8_parts: list[str] = []
        if smap.get("m4_ultra_wf"):
            m4u_si = smap["m4_ultra_wf"]
            u8_wf_line = ""
            if s8_m4u.get("weights"):
                u8_wf_line = (
                    f'<div style="font-size:11px;color:#115e59;margin-top:3px;">'
                    f'周三轨道: {html.escape(_fmt_w_brief(s8_m4u.get("w_wed")))} · '
                    f'周五轨道: {html.escape(_fmt_w_brief(s8_m4u.get("w_fri")))} → '
                    f'合并目标: <b>{html.escape(_fmt_w_brief(s8_m4u.get("weights")))}</b></div>'
                )
            u8_parts.append(
                f'<div style="font-size:12px;color:#134e4a;">'
                f'<b>💎 ⑧-ETF腿当前持仓（核周五+卫三五中频错峰 · 6%防碎单 · 短融511360防守）：</b>'
                f'{html.escape(str(m4u_si.get("actual_detail", m4u_si.get("actual_holding", "-"))))}'
                f'{u8_wf_line}</div>'
            )
        if smap.get("hs300_ultra"):
            hsu_si = smap["hs300_ultra"]
            u8_parts.append(
                f'<div style="font-size:12px;color:#134e4a;margin-top:6px;">'
                f'<b>💎 ⑧-股票腿当前持仓（Score/vol60 · 纯现金防守）：</b>'
                f'{html.escape(str(hsu_si.get("actual_detail", hsu_si.get("actual_holding", "-"))))}'
                f'</div>'
            )
            if s8_hsu_cmp:
                u8_stk_rows = "".join(
                    f'<tr>'
                    f'<td style="padding:4px 7px;border:1px solid #99f6e4;font-weight:700;white-space:nowrap;">#{r.get("rank","-")} {html.escape(str(r.get("name","")))}({html.escape(str(r.get("symbol","")))}) <span style="font-weight:400;color:#475569;">{html.escape(str(r.get("sector","")))}</span></td>'
                    f'<td style="padding:4px 7px;border:1px solid #99f6e4;text-align:right;font-weight:700;white-space:nowrap;">{float(r.get("w_s8",0.0))*100:.1f}% <span style="font-weight:400;color:#64748b;">(vs {float(r.get("w_s6",0.0))*100:.1f}%)</span></td>'
                    f'<td style="padding:4px 7px;border:1px solid #99f6e4;text-align:right;white-space:nowrap;">{float(r.get("w_s8",0.0))*100000:,.0f} / {float(r.get("w_s8",0.0))*10000:,.0f}</td>'
                    f'<td style="padding:4px 7px;border:1px solid #99f6e4;text-align:right;">{float(r.get("price",0.0)):.2f}</td>'
                    f'<td style="padding:4px 7px;border:1px solid #99f6e4;text-align:right;">{float(r.get("dy_pct",0.0)):.2f}%</td>'
                    f'</tr>'
                    for r in s8_hsu_cmp
                )
                u8_parts.append(
                    f'<div class="m-swipe-hint" style="display:none;font-size:10.5px;color:#64748b;margin:4px 0 2px 0;">← 左右滑动查看完整列 →</div>'
                    f'<div style="overflow-x:auto;-webkit-overflow-scrolling:touch;margin-top:6px;">'
                    f'<table style="width:100%;border-collapse:collapse;font-size:11.5px;background:#ffffff;">'
                    f'<thead><tr style="background:#0f766e;color:#ffffff;">'
                    f'<th style="padding:4px 7px;text-align:left;">标的 &amp; 行业</th>'
                    f'<th style="padding:4px 7px;text-align:right;">⑧权重 (vs ⑥)</th>'
                    f'<th style="padding:4px 7px;text-align:right;">10万 / 1万参考</th>'
                    f'<th style="padding:4px 7px;text-align:right;">现价</th>'
                    f'<th style="padding:4px 7px;text-align:right;">股息</th>'
                    f'</tr></thead><tbody>{u8_stk_rows}</tbody></table></div>'
                )
        u8_pos_html = (
            f'<div style="background:#f0fdfa;border:1px solid #99f6e4;border-left:3px solid #0d9488;border-radius:6px;padding:8px 11px;margin-top:10px;margin-bottom:8px;">'
            f'{"".join(u8_parts)}</div>'
        )

    m4_pos_html = ""
    if smap.get("m4_weekly"):
        m4_si = smap["m4_weekly"]
        m4_pos_html = (
            f'<div style="background:#f0f9ff;border:1px solid #bae6fd;border-left:3px solid #0ea5e9;border-radius:6px;padding:7px 11px;margin-top:10px;margin-bottom:8px;font-size:12px;color:#0c4a6e;">'
            f'<b>🌐 ② M4 周频当前持仓（周频锁仓·2%防碎单）：</b>{html.escape(str(m4_si.get("actual_detail", m4_si.get("actual_holding", "-"))))}'
            f'</div>'
        )

    ah_ev_cards_html = ""
    if ah_has_real_action:
        ev_cards = []
        for ev in ah_triggered:
            bd = ev.get("color", "#2563eb")
            pw = float(ev.get("prev_weight", 0.0))
            cw = float(ev.get("target_weight", 0.0))
            if ev.get("code") in ("SHIELD", "BREAKER"):
                ev_bg = "#fef2f2" if ev.get("code") == "BREAKER" else "#f0f9ff"
                ev_cards.append(
                    f'<div style="border:1px solid #e2e8f0;border-left:4px solid {bd};border-radius:6px;padding:8px 10px;margin-bottom:6px;background:{ev_bg};font-size:12px;">'
                    f'<div style="font-weight:700;color:#0f172a;">④ {html.escape(ev["name"])}({html.escape(ev["symbol"])}) · {html.escape(ev["sector"])} '
                    f'<span style="display:inline-block;margin-left:6px;padding:1px 6px;border-radius:4px;font-size:11px;color:#fff;background:{bd};">{html.escape(ev.get("event_type", ev["tier_cn"]))}</span></div>'
                    f'<div style="color:#334155;margin-top:3px;">目标权益仓位: <b>{pw*100:.0f}% → {cw*100:.0f}%</b> · {html.escape(str(ev.get("reason", "")))}</div>'
                    f'</div>'
                )
            else:
                ev_cards.append(
                    f'<div style="border:1px solid #e2e8f0;border-left:4px solid {bd};border-radius:6px;padding:8px 10px;margin-bottom:6px;background:#ffffff;font-size:12px;">'
                    f'<div style="font-weight:700;color:#0f172a;">④ #{ev["rank"]} {html.escape(ev["name"])}({html.escape(ev["symbol"])}) · {html.escape(ev["sector"])} '
                    f'<span style="display:inline-block;margin-left:6px;padding:1px 6px;border-radius:4px;font-size:11px;color:#fff;background:{bd};">{html.escape(ev.get("event_type", ev["tier_cn"]))}</span></div>'
                    f'<div style="color:#334155;margin-top:3px;">权重变化: <b>{pw*100:.1f}% → {cw*100:.1f}%</b> · 现价 {ev["price"]:.2f} ({ev["chg_pct"]:+.2f}%) · 股息 {ev["dy_pct"]:.2f}%(3年分位{ev.get("dy_pct_rank_3y_pct",50)}%)</div>'
                    f'</div>'
                )
        ah_ev_cards_html = "".join(ev_cards)

    ah_err_html = ""
    if ah_status == "ERROR":
        ah_err_html = (
            '<div style="padding:8px 10px;background:#fffbeb;border:1px solid #fde68a;border-left:4px solid #d97706;border-radius:6px;font-size:12px;color:#92400e;margin-bottom:8px;">'
            f'⚠️ 策略④ 原生高股息数据异常，已做故障隔离不影响其他策略。详情: {html.escape(str((ah_result or {}).get("error", "")))[:200]}'
            '</div>'
        )

    other_body_parts = []
    if other_moved_sids:
        other_body_parts.append("".join(_render_trade_card_html(smap[sid]) for sid in other_moved_sids))
    if ah_ev_cards_html:
        other_body_parts.append(ah_ev_cards_html)
    if ah_err_html:
        other_body_parts.append(ah_err_html)
    other_trades_html = (
        "".join(other_body_parts)
        if other_body_parts
        else (
            '<div style="background:#f8fafc;border:1px solid #e2e8f0;border-left:3px solid #94a3b8;border-radius:6px;padding:7px 11px;margin-bottom:10px;font-size:12px;color:#475569;">'
            '✅ 非主力观察池（① M1 / ③ S15 / ④ 原生高股息）今日均无买卖操作，最新持仓见下表。'
            '</div>'
        )
    )
    other_badge = (
        f'<span style="display:inline-block;margin-left:8px;padding:2px 8px;border-radius:999px;background:#fef2f2;border:1px solid #fca5a5;color:#b91c1c;font-size:11px;font-weight:700;vertical-align:middle;">共 {other_trades_count} 笔变动</span>'
        if other_trades_count > 0
        else (
            '<span style="display:inline-block;margin-left:8px;padding:2px 8px;border-radius:999px;background:#fff7ed;border:1px solid #fdba74;color:#c2410c;font-size:11px;font-weight:700;vertical-align:middle;">④有模型事件</span>'
            if ah_has_real_action
            else '<span style="display:inline-block;margin-left:8px;padding:2px 8px;border-radius:999px;background:#f1f5f9;border:1px solid #cbd5e1;color:#475569;font-size:11px;font-weight:600;vertical-align:middle;">无买卖操作</span>'
        )
    )
    divider_html = (
        '<table style="width:100%;border-collapse:collapse;margin:18px 0 14px 0;"><tr>'
        '<td class="m-div-wing" style="border-bottom:1.5px dashed #cbd5e1;width:28%;"></td>'
        '<td class="m-div-text" style="padding:0 10px;text-align:center;font-size:11px;font-weight:700;color:#64748b;white-space:nowrap;letter-spacing:0.4px;">▼ 以下为非主力观察池 &amp; 完整数据明细（忙时可略过） ▼</td>'
        '<td class="m-div-wing" style="border-bottom:1.5px dashed #cbd5e1;width:28%;"></td>'
        '</tr></table>'
    )
    sec2_other_html = (
        f'<div style="font-size:14px;font-weight:700;color:#0f172a;margin:0 0 8px 0;">'
        f'二、非主力观察池今日操作（① M1 / ③ S15 / ④ 原生高股息）{other_badge}</div>'
        f'{other_trades_html}'
    )

    # Comparison table rows: focus trio (② / ⑥ / 🚀⑦) first, then ① / ③ / ④ / ⭐⑤, then benchmarks
    cmp_rows = []
    if combo_ultra_sum:
        ex_nq = float(combo_ultra_sum["cum_ret"]) - nq_cum
        ex_hs = float(combo_ultra_sum["cum_ret"]) - hs_cum
        cmp_rows.append(
            f'<tr style="background:#f0fdfa;">'
            f'<td style="padding:6px 8px;border:1px solid #5eead4;font-weight:700;color:#0f766e;white-space:nowrap;">💎⑧ {html.escape(combo_ultra_sum["name"])}</td>'
            f'<td style="padding:6px 8px;border:1px solid #5eead4;text-align:right;font-weight:700;font-variant-numeric:tabular-nums;white-space:nowrap;">{combo_ultra_sum["equity"]:,.2f}</td>'
            f'<td style="padding:6px 8px;border:1px solid #5eead4;text-align:right;font-weight:700;font-variant-numeric:tabular-nums;white-space:nowrap;color:{_pct_color(combo_ultra_sum["cum_ret"])};">{_fmt_pct_signed(combo_ultra_sum["cum_ret"])}</td>'
            f'<td style="padding:6px 8px;border:1px solid #5eead4;text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap;color:{_pct_color(combo_ultra_sum["daily_ret"])};">{_fmt_pct_signed(combo_ultra_sum["daily_ret"])}</td>'
            f'<td style="padding:6px 8px;border:1px solid #5eead4;text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap;color:{_pct_color(ex_nq)};">{_fmt_pct_signed(ex_nq)}</td>'
            f'<td style="padding:6px 8px;border:1px solid #5eead4;text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap;color:{_pct_color(ex_hs)};">{_fmt_pct_signed(ex_hs)}</td>'
            f'<td style="padding:6px 8px;border:1px solid #5eead4;text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap;color:#16a34a;">{combo_ultra_sum["dd"]*100:.2f}%</td>'
            f'<td style="padding:6px 8px;border:1px solid #5eead4;font-size:11.5px;color:#0f766e;">加权合成：<b>{html.escape(combo_ultra_sum.get("formula", COMBO_ULTRA_SPEC[2]))}</b>（无独立持仓）</td>'
            f"</tr>"
        )
    if combo_v2_sum:
        ex_nq = float(combo_v2_sum["cum_ret"]) - nq_cum
        ex_hs = float(combo_v2_sum["cum_ret"]) - hs_cum
        cmp_rows.append(
            f'<tr style="background:#faf5ff;">'
            f'<td style="padding:6px 8px;border:1px solid #d8b4fe;font-weight:700;color:#6b21a8;white-space:nowrap;">🚀⑦ {html.escape(combo_v2_sum["name"])}</td>'
            f'<td style="padding:6px 8px;border:1px solid #d8b4fe;text-align:right;font-weight:700;font-variant-numeric:tabular-nums;white-space:nowrap;">{combo_v2_sum["equity"]:,.2f}</td>'
            f'<td style="padding:6px 8px;border:1px solid #d8b4fe;text-align:right;font-weight:700;font-variant-numeric:tabular-nums;white-space:nowrap;color:{_pct_color(combo_v2_sum["cum_ret"])};">{_fmt_pct_signed(combo_v2_sum["cum_ret"])}</td>'
            f'<td style="padding:6px 8px;border:1px solid #d8b4fe;text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap;color:{_pct_color(combo_v2_sum["daily_ret"])};">{_fmt_pct_signed(combo_v2_sum["daily_ret"])}</td>'
            f'<td style="padding:6px 8px;border:1px solid #d8b4fe;text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap;color:{_pct_color(ex_nq)};">{_fmt_pct_signed(ex_nq)}</td>'
            f'<td style="padding:6px 8px;border:1px solid #d8b4fe;text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap;color:{_pct_color(ex_hs)};">{_fmt_pct_signed(ex_hs)}</td>'
            f'<td style="padding:6px 8px;border:1px solid #d8b4fe;text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap;color:#16a34a;">{combo_v2_sum["dd"]*100:.2f}%</td>'
            f'<td style="padding:6px 8px;border:1px solid #d8b4fe;font-size:11.5px;color:#6b21a8;">加权合成：<b>{html.escape(combo_v2_sum.get("formula", COMBO_V2_SPEC[2]))}</b>（无独立持仓）</td>'
            f"</tr>"
        )
    for sid in focus_sids:
        si = smap.get(sid)
        if not si:
            continue
        ex_nq = si["cum_ret"] - nq_cum
        ex_hs = si["cum_ret"] - hs_cum
        cmp_rows.append(
            f'<tr style="background:#f0f9ff;">'
            f'<td style="padding:6px 8px;border:1px solid #bae6fd;font-weight:700;color:#0c4a6e;white-space:nowrap;">{html.escape(si["name"])}</td>'
            f'<td style="padding:6px 8px;border:1px solid #bae6fd;text-align:right;font-weight:700;font-variant-numeric:tabular-nums;white-space:nowrap;">{si["equity"]:,.2f}</td>'
            f'<td style="padding:6px 8px;border:1px solid #bae6fd;text-align:right;font-weight:700;font-variant-numeric:tabular-nums;white-space:nowrap;color:{_pct_color(si["cum_ret"])};">{_fmt_pct_signed(si["cum_ret"])}</td>'
            f'<td style="padding:6px 8px;border:1px solid #bae6fd;text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap;color:{_pct_color(si["daily_ret"])};">{_fmt_pct_signed(si["daily_ret"])}</td>'
            f'<td style="padding:6px 8px;border:1px solid #bae6fd;text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap;color:{_pct_color(ex_nq)};">{_fmt_pct_signed(ex_nq)}</td>'
            f'<td style="padding:6px 8px;border:1px solid #bae6fd;text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap;color:{_pct_color(ex_hs)};">{_fmt_pct_signed(ex_hs)}</td>'
            f'<td style="padding:6px 8px;border:1px solid #bae6fd;text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap;color:#16a34a;">{si["dd"]*100:.2f}%</td>'
            f'<td style="padding:6px 8px;border:1px solid #bae6fd;font-size:11.5px;color:#0f172a;">{html.escape(si["actual_holding"])}</td>'
            f"</tr>"
        )
    for sid, _ in STRATEGY_SPECS:
        if sid in focus_sids:
            continue
        si = smap.get(sid)
        if not si:
            continue
        ex_nq = si["cum_ret"] - nq_cum
        ex_hs = si["cum_ret"] - hs_cum
        cmp_rows.append(
            f'<tr style="background:#f8fafc;">'
            f'<td style="padding:6px 8px;border:1px solid #e2e8f0;font-weight:700;color:#0f172a;white-space:nowrap;">{html.escape(si["name"])}</td>'
            f'<td style="padding:6px 8px;border:1px solid #e2e8f0;text-align:right;font-weight:700;font-variant-numeric:tabular-nums;white-space:nowrap;">{si["equity"]:,.2f}</td>'
            f'<td style="padding:6px 8px;border:1px solid #e2e8f0;text-align:right;font-weight:700;font-variant-numeric:tabular-nums;white-space:nowrap;color:{_pct_color(si["cum_ret"])};">{_fmt_pct_signed(si["cum_ret"])}</td>'
            f'<td style="padding:6px 8px;border:1px solid #e2e8f0;text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap;color:{_pct_color(si["daily_ret"])};">{_fmt_pct_signed(si["daily_ret"])}</td>'
            f'<td style="padding:6px 8px;border:1px solid #e2e8f0;text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap;color:{_pct_color(ex_nq)};">{_fmt_pct_signed(ex_nq)}</td>'
            f'<td style="padding:6px 8px;border:1px solid #e2e8f0;text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap;color:{_pct_color(ex_hs)};">{_fmt_pct_signed(ex_hs)}</td>'
            f'<td style="padding:6px 8px;border:1px solid #e2e8f0;text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap;color:#16a34a;">{si["dd"]*100:.2f}%</td>'
            f'<td style="padding:6px 8px;border:1px solid #e2e8f0;font-size:11.5px;color:#334155;">{html.escape(si["actual_holding"])}</td>'
            f"</tr>"
        )
    if combo_sum:
        ex_nq = float(combo_sum["cum_ret"]) - nq_cum
        ex_hs = float(combo_sum["cum_ret"]) - hs_cum
        cmp_rows.append(
            f'<tr style="background:#fdf2f8;">'
            f'<td style="padding:6px 8px;border:1px solid #fbcfe8;font-weight:700;color:#9d174d;white-space:nowrap;">⭐⑤ {html.escape(combo_sum["name"])}</td>'
            f'<td style="padding:6px 8px;border:1px solid #fbcfe8;text-align:right;font-weight:700;font-variant-numeric:tabular-nums;white-space:nowrap;">{combo_sum["equity"]:,.2f}</td>'
            f'<td style="padding:6px 8px;border:1px solid #fbcfe8;text-align:right;font-weight:700;font-variant-numeric:tabular-nums;white-space:nowrap;color:{_pct_color(combo_sum["cum_ret"])};">{_fmt_pct_signed(combo_sum["cum_ret"])}</td>'
            f'<td style="padding:6px 8px;border:1px solid #fbcfe8;text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap;color:{_pct_color(combo_sum["daily_ret"])};">{_fmt_pct_signed(combo_sum["daily_ret"])}</td>'
            f'<td style="padding:6px 8px;border:1px solid #fbcfe8;text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap;color:{_pct_color(ex_nq)};">{_fmt_pct_signed(ex_nq)}</td>'
            f'<td style="padding:6px 8px;border:1px solid #fbcfe8;text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap;color:{_pct_color(ex_hs)};">{_fmt_pct_signed(ex_hs)}</td>'
            f'<td style="padding:6px 8px;border:1px solid #fbcfe8;text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap;color:#16a34a;">{combo_sum["dd"]*100:.2f}%</td>'
            f'<td style="padding:6px 8px;border:1px solid #fbcfe8;font-size:11.5px;color:#9d174d;">加权合成：<b>{html.escape(combo_sum.get("formula", COMBO_SPEC[2]))}</b>（无独立持仓）</td>'
            f"</tr>"
        )
    cmp_rows.append(
        '<tr><td colspan="8" style="padding:4px 8px;background:#f1f5f9;border:1px solid #e2e8f0;font-size:10.5px;font-weight:700;color:#64748b;letter-spacing:0.3px;">'
        '同期静态持有基准对照（同起点 100,000 元）</td></tr>'
    )
    for bkey, blabel, bhold in BENCH_DISPLAY_ORDER:
        bm = bmap.get(bkey)
        if not bm:
            continue
        ex_nq_txt = "基准(0.00%)" if bkey == "bench_513100" else (_fmt_pct_signed(bm["cum_ret"] - nq_cum) if bkey == "bench_510300" else "-")
        ex_hs_txt = "基准(0.00%)" if bkey == "bench_510300" else (_fmt_pct_signed(bm["cum_ret"] - hs_cum) if bkey == "bench_513100" else "-")
        cmp_rows.append(
            f'<tr style="background:#ffffff;color:#475569;">'
            f'<td style="padding:6px 8px;border:1px solid #e2e8f0;white-space:nowrap;">{html.escape(blabel)}</td>'
            f'<td style="padding:6px 8px;border:1px solid #e2e8f0;text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap;">{bm["equity"]:,.2f}</td>'
            f'<td style="padding:6px 8px;border:1px solid #e2e8f0;text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap;color:{_pct_color(bm["cum_ret"])};">{_fmt_pct_signed(bm["cum_ret"])}</td>'
            f'<td style="padding:6px 8px;border:1px solid #e2e8f0;text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap;color:{_pct_color(bm["daily_ret"])};">{_fmt_pct_signed(bm["daily_ret"])}</td>'
            f'<td style="padding:6px 8px;border:1px solid #e2e8f0;text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap;">{ex_nq_txt}</td>'
            f'<td style="padding:6px 8px;border:1px solid #e2e8f0;text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap;">{ex_hs_txt}</td>'
            f'<td style="padding:6px 8px;border:1px solid #e2e8f0;text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap;">{bm["dd"]*100:.2f}%</td>'
            f'<td style="padding:6px 8px;border:1px solid #e2e8f0;font-size:11.5px;white-space:nowrap;">{html.escape(bhold)}</td>'
            f"</tr>"
        )

    # Compact ④ 原生高股息 status line (expand slim 5-col Top4 ONLY when ah_triggered)
    ah_section_html = ""
    if ah_live:
        macro = ah_live.get("macro") or {}
        avg_dy = float(np.mean([s["dy_pct"] for s in ah_top])) if ah_top else 0.0
        b_pct = float(ah_live.get("breadth_pct", 100.0))
        b_cnt = int(ah_live.get("breadth_above_count", 20))
        shield_on = bool(ah_live.get("shield_active", False))
        dv_pct = float(ah_live.get("pool_dvol20_pct", 0.0))
        brk_on = bool(ah_live.get("dvol_breaker_active", False))
        shield_pill = (
            '<span style="display:inline-block;padding:0px 5px;border-radius:4px;background:#0284c7;color:#fff;font-weight:700;font-size:10.5px;">🛡️护盾半仓</span>'
            if shield_on
            else '<span style="display:inline-block;padding:0px 5px;border-radius:4px;background:#059669;color:#fff;font-weight:700;font-size:10.5px;">🟢满仓</span>'
        )
        brk_pill = (
            '<span style="display:inline-block;padding:0px 5px;border-radius:4px;background:#dc2626;color:#fff;font-weight:700;font-size:10.5px;">🚨熔断0%</span>'
            if brk_on
            else '<span style="display:inline-block;padding:0px 5px;border-radius:4px;background:#059669;color:#fff;font-weight:700;font-size:10.5px;">🟢正常</span>'
        )
        traps = [s["name"] for s in ah_signals if not s.get("fund_ok", True)]
        hots = [s["name"] for s in ah_signals if s.get("overheated", False) and s.get("fund_ok", True)]
        note_bits = []
        if traps:
            note_bits.append("排雷剔除: " + "、".join(traps))
        if hots:
            note_bits.append("过热预警: " + "、".join(hots))
        note_inline = f' ｜ {" · ".join(note_bits)}' if note_bits else ""
        ah_expand_html = ""
        if ah_triggered and ah_top:
            ah_rows = []
            for s in ah_top:
                w = float(s["target_weight"])
                ah_rows.append(
                    f'<tr>'
                    f'<td style="padding:5px 7px;border:1px solid #e2e8f0;font-weight:700;white-space:nowrap;">#{s["rank"]} {html.escape(s["name"])}({html.escape(s["symbol"])}) <span style="font-weight:400;color:#64748b;">{html.escape(s["sector"])}</span></td>'
                    f'<td style="padding:5px 7px;border:1px solid #e2e8f0;text-align:right;font-weight:700;">{w*100:.1f}%</td>'
                    f'<td style="padding:5px 7px;border:1px solid #e2e8f0;text-align:right;">{w*100000:,.0f} / {w*10000:,.0f}</td>'
                    f'<td style="padding:5px 7px;border:1px solid #e2e8f0;text-align:right;">{s["price"]:.2f}</td>'
                    f'<td style="padding:5px 7px;border:1px solid #e2e8f0;text-align:right;">{s["dy_pct"]:.2f}% ({s.get("dy_pct_rank_3y_pct",50)}%)</td>'
                    f'</tr>'
                )
            ah_expand_html = (
                f'<div style="overflow-x:auto;-webkit-overflow-scrolling:touch;margin-top:6px;">'
                f'<table style="width:100%;border-collapse:collapse;font-size:11.5px;">'
                f'<thead><tr style="background:#334155;color:#ffffff;">'
                f'<th style="padding:5px 7px;text-align:left;">④ 标的 &amp; 行业</th>'
                f'<th style="padding:5px 7px;text-align:right;">权重</th>'
                f'<th style="padding:5px 7px;text-align:right;">10万 / 1万参考</th>'
                f'<th style="padding:5px 7px;text-align:right;">现价</th>'
                f'<th style="padding:5px 7px;text-align:right;">股息(3年分位)</th>'
                f'</tr></thead><tbody>{"".join(ah_rows)}</tbody></table></div>'
            )
        ah_section_html = (
            f'<div style="margin-top:8px;padding:7px 10px;background:#f8fafc;border:1px solid #e2e8f0;border-radius:6px;font-size:11.5px;color:#334155;line-height:1.55;">'
            f'<b>④ 原生高股息风控状态：</b>MA120广度 {b_pct:.0f}%({b_cnt}/20) {shield_pill} · '
            f'急杀波动 {dv_pct:.2f}% {brk_pill} · Top4均息 {avg_dy:.2f}% · '
            f'中债10Y {macro.get("cn10y", 0.0):.2f}% · 距调仓 {ah_live.get("days_to_next_rebal", 0)} 天{html.escape(note_inline)}'
            f'{ah_expand_html}</div>'
        )

    # HTML Section 1 inner block: 6th Strategy — HS300 Dynamic 20 High-Dividend Top4 (Pro), slim 5-col
    hs_inner_html = ""
    if hs_status == "ERROR":
        hs_inner_html = (
            '<div style="font-size:12.5px;font-weight:700;color:#0c4a6e;margin:10px 0 6px 0;">⑥ 沪深300高股息 Top4(Pro · P1回撤刹车 + 22/16%熔断)</div>'
            '<div style="padding:10px 12px;background:#fffbeb;border:1px solid #fde68a;border-left:4px solid #d97706;border-radius:6px;font-size:12px;color:#92400e;">'
            f'⚠️ 今日沪深300高股息Pro数据异常，已做故障隔离，不影响其他策略。详情: {html.escape(str((hs_res or {}).get("error", "")))[:200]}'
            '</div>'
        )
    elif hs_live:
        hs_avg_dy = float(np.mean([s["dy_pct"] for s in hs_top])) if hs_top else 0.0
        hs_dd = float(hs_live.get("dd_250_pct", 0.0))
        hs_dd_on = bool(hs_live.get("dd_brake_active", False))
        hs_dv = float(hs_live.get("pool_dvol20_pct", 0.0))
        hs_dv_on = bool(hs_live.get("dvol_breaker_active", False))
        hs_dd_pill = (
            '<span style="display:inline-block;padding:0px 5px;border-radius:4px;background:#0284c7;color:#fff;font-weight:700;font-size:10.5px;">🛡️P1半仓</span>'
            if hs_dd_on
            else '<span style="display:inline-block;padding:0px 5px;border-radius:4px;background:#059669;color:#fff;font-weight:700;font-size:10.5px;">🟢满仓</span>'
        )
        hs_dv_pill = (
            '<span style="display:inline-block;padding:0px 5px;border-radius:4px;background:#dc2626;color:#fff;font-weight:700;font-size:10.5px;">🚨熔断0%</span>'
            if hs_dv_on
            else '<span style="display:inline-block;padding:0px 5px;border-radius:4px;background:#059669;color:#fff;font-weight:700;font-size:10.5px;">🟢正常</span>'
        )
        hs_rows = []
        for s in hs_top:
            w = float(s["target_weight"])
            hs_rows.append(
                f'<tr>'
                f'<td style="padding:5px 7px;border:1px solid #e2e8f0;font-weight:700;white-space:nowrap;">#{s["rank"]} {html.escape(s["name"])}({html.escape(s["symbol"])}) <span style="font-weight:400;color:#64748b;">{html.escape(s["sector"])}</span></td>'
                f'<td style="padding:5px 7px;border:1px solid #e2e8f0;text-align:right;font-weight:700;">{w*100:.1f}%</td>'
                f'<td style="padding:5px 7px;border:1px solid #e2e8f0;text-align:right;">{w*100000:,.0f} / {w*10000:,.0f}</td>'
                f'<td style="padding:5px 7px;border:1px solid #e2e8f0;text-align:right;">{s["price"]:.2f}</td>'
                f'<td style="padding:5px 7px;border:1px solid #e2e8f0;text-align:right;">{s["dy_pct"]:.2f}% ({s.get("dy_pct_rank_3y_pct",50)}%)</td>'
                f'</tr>'
            )
        hs_board_pill = (
            ' · <span style="display:inline-block;padding:1px 6px;border-radius:4px;background:#475569;color:#fff;font-size:10.5px;font-weight:700;">🔒仅主板下单模式</span>'
            if hs_live.get("exclude_star_chinext")
            else ""
        )
        hs_fb = hs_live.get("mainboard_fallback") or {}
        hs_fb_html = ""
        if hs_fb.get("has_star_chinext_in_top4"):
            blk_s = "、".join(
                f"{html.escape(str(b['name']))}({html.escape(str(b['symbol']))}·{html.escape(str(b['board']))})"
                for b in (hs_fb.get("blocked_stocks") or [])
            )
            fb_rows = "".join(
                f'<tr>'
                f'<td style="padding:4px 7px;border:1px solid #fde68a;text-align:center;font-weight:700;">#{a["rank"]}</td>'
                f'<td style="padding:4px 7px;border:1px solid #fde68a;font-weight:700;white-space:nowrap;">{html.escape(str(a["name"]))}({html.escape(str(a["symbol"]))}) <span style="font-weight:400;color:#78350f;">{html.escape(str(a["sector"]))}</span></td>'
                f'<td style="padding:4px 7px;border:1px solid #fde68a;text-align:right;font-weight:700;">{float(a["target_weight"])*100:.1f}%</td>'
                f'<td style="padding:4px 7px;border:1px solid #fde68a;text-align:right;">{float(a["target_weight"])*100000:,.0f} / {float(a["target_weight"])*10000:,.0f}</td>'
                f'<td style="padding:4px 7px;border:1px solid #fde68a;text-align:right;">{a["price"]:.2f}</td>'
                f'<td style="padding:4px 7px;border:1px solid #fde68a;text-align:right;">{a["dy_pct"]:.2f}%</td>'
                f'</tr>'
                for a in (hs_fb.get("alt_top4") or [])
            )
            hs_fb_html = (
                f'<div style="margin-top:8px;padding:9px 11px;background:#fffbeb;border:1px solid #f59e0b;border-left:4px solid #d97706;border-radius:6px;font-size:11.5px;color:#78350f;">'
                f'<div style="font-weight:700;margin-bottom:4px;">⚠️ 无双创板权限 · 纯主板替代 Top4 方案</div>'
                f'<div style="margin-bottom:6px;">本期 Top4 选入了双创板股票：<b>{blk_s}</b>。若账户无创业板/科创板权限，可按下方顺延方案跟单（20股池打分标尺不变）；如需永久切换，前往 '
                f'<a href="https://github.com/Alan757/etf-quant/settings/variables/actions" style="color:#1d4ed8;font-weight:700;text-decoration:underline;">GitHub Variables</a> 新增 <code>HS300_EXCLUDE_STAR_CHINEXT = true</code>（或在 Run workflow 勾选临时仅主板）。</div>'
                f'<div style="overflow-x:auto;-webkit-overflow-scrolling:touch;">'
                f'<table style="width:100%;border-collapse:collapse;font-size:11.5px;background:#ffffff;">'
                f'<thead><tr style="background:#fef3c7;color:#92400e;">'
                f'<th style="padding:4px 7px;text-align:center;border:1px solid #fde68a;">排名</th>'
                f'<th style="padding:4px 7px;text-align:left;border:1px solid #fde68a;">纯主板替代标的</th>'
                f'<th style="padding:4px 7px;text-align:right;border:1px solid #fde68a;">权重</th>'
                f'<th style="padding:4px 7px;text-align:right;border:1px solid #fde68a;">10万/1万参考</th>'
                f'<th style="padding:4px 7px;text-align:right;border:1px solid #fde68a;">现价</th>'
                f'<th style="padding:4px 7px;text-align:right;border:1px solid #fde68a;">股息率</th>'
                f'</tr></thead><tbody>{fb_rows}</tbody></table></div>'
                f'</div>'
            )
        hs_inner_html = f"""
        <div style="font-size:12.5px;font-weight:700;color:#0c4a6e;margin:8px 0 4px 0;">⑥ 沪深300高股息 Top4(Pro){hs_board_pill}</div>
        <div style="font-size:11px;color:#334155;margin-bottom:6px;line-height:1.5;">
          动态池 <b>{html.escape(str(hs_live.get('pool_reset_tag','2026-05')))}</b> ·
          P1回撤 <b>{hs_dd:+.2f}%</b> {hs_dd_pill} ·
          急杀波动 <b>{hs_dv:.2f}%</b> {hs_dv_pill} ·
          Top4均息 <b>{hs_avg_dy:.2f}%</b> ·
          距调仓 <b>{hs_live.get('days_to_next_rebal', 0)}</b>天
        </div>
        <div class="m-swipe-hint" style="display:none;font-size:10.5px;color:#64748b;margin:0 0 3px 0;">← 左右滑动查看完整列 →</div>
        <div style="overflow-x:auto;-webkit-overflow-scrolling:touch;">
          <table style="width:100%;border-collapse:collapse;font-size:11.5px;">
            <thead>
              <tr style="background:#0c4a6e;color:#ffffff;">
                <th style="padding:5px 7px;text-align:left;">标的 &amp; 行业</th>
                <th style="padding:5px 7px;text-align:right;">权重</th>
                <th style="padding:5px 7px;text-align:right;">10万 / 1万参考</th>
                <th style="padding:5px 7px;text-align:right;">现价</th>
                <th style="padding:5px 7px;text-align:right;">股息(3年分位)</th>
              </tr>
            </thead>
            <tbody>{''.join(hs_rows)}</tbody>
          </table>
        </div>
        <div style="font-size:11px;color:#64748b;margin-top:5px;line-height:1.5;">执行提示：换股/风控变仓立即执行；仍在 Top4 的老持仓偏离目标 &lt;10% 时不动（已同步至模拟盘）；小资金单只目标 ≥0.45 手可凑 1 手，买不起则跳过并将零头补给其他持仓（单票 ≤40%）。</div>
        {hs_fb_html}"""

    link_style = "color:#1d4ed8;text-decoration:underline;font-weight:600;"
    inact_banner_html = ""
    if inact_warn:
        ia_bg = "#fef2f2" if inact_left <= 3 else "#fffbeb"
        ia_bd = "#dc2626" if inact_left <= 3 else "#d97706"
        ia_fg = "#991b1b" if inact_left <= 3 else "#92400e"
        inact_banner_html = (
            f'<div style="background:{ia_bg};border:1px solid {ia_bd};border-left:4px solid {ia_bd};'
            f'border-radius:6px;padding:9px 12px;font-size:12.5px;color:{ia_fg};margin-bottom:14px;">'
            f'<b>⏰ GitHub 60 天防停用续期提醒：</b>上次人工提交日期为 <b>{html.escape(inact_last)}</b>'
            f'（已过 <b>{inact_days}</b> 天，距自动停用仅剩 <b>{inact_left}</b> 天）。'
            f'请花 10 秒点此 <a href="https://github.com/Alan757/etf-quant/edit/main/README.md" target="_blank" rel="noopener noreferrer" style="{link_style}">直达编辑 README.md ↗</a>'
            f'（末尾增删一个空行/空格并点 <b>Commit changes</b>），即可可靠重置 60 天计时。'
            f'<span style="font-size:11.5px;display:block;margin-top:3px;">注：仅点 “Run workflow” 可能无法重置 60 天计时；若已被自动停用，需先在 <a href="https://github.com/Alan757/etf-quant/actions/workflows/daily_paper.yml" target="_blank" rel="noopener noreferrer" style="{link_style}">Actions 页面 ↗</a> 点 “Enable workflow”。</span>'
            f'</div>'
        )

    pat_banner_html = ""
    if pat_warn:
        pt_bg = "#fef2f2" if pat_left <= 7 else "#fffbeb"
        pt_bd = "#dc2626" if pat_left <= 7 else "#d97706"
        pt_fg = "#991b1b" if pat_left <= 7 else "#92400e"
        if pat_left > 0:
            pt_title = f"🔑 cron-job.org GitHub Token 续期提醒：</b>到期日 <b>{html.escape(pat_exp)}</b>（仅剩 <b>{pat_left}</b> 天）。"
        elif pat_left == 0:
            pt_title = f"🚨 cron-job.org GitHub Token 今日到期：</b>到期日 <b>{html.escape(pat_exp)}</b>，请立即更换。"
        else:
            pt_title = f"🚨 cron-job.org GitHub Token 已过期：</b>已于 <b>{html.escape(pat_exp)}</b> 到期（已过期 <b>{abs(pat_left)}</b> 天）。"
        pat_banner_html = (
            f'<div style="background:{pt_bg};border:1px solid {pt_bd};border-left:4px solid {pt_bd};'
            f'border-radius:6px;padding:9px 12px;font-size:12.5px;color:{pt_fg};margin-bottom:14px;">'
            f'<b>{pt_title}'
            f'请前往 <a href="https://github.com/settings/personal-access-tokens/new" target="_blank" rel="noopener noreferrer" style="{link_style}">新建 Fine-grained Token ↗</a>'
            f'（仅选 <code>Alan757/etf-quant</code>，<code>Actions: Read and write</code>），'
            f'并打开 <a href="https://console.cron-job.org/jobs" target="_blank" rel="noopener noreferrer" style="{link_style}">cron-job.org ↗</a> 替换 Header 中的 <code>Authorization: Bearer ...</code>。'
            f'<span style="font-size:11.5px;display:block;margin-top:3px;">换完后，前往 <a href="https://github.com/Alan757/etf-quant/settings/variables/actions" target="_blank" rel="noopener noreferrer" style="{link_style}">GitHub 仓库 Variables 页面 ↗</a> 更新 <code>CRON_PAT_EXPIRE_DATE</code>（格式 <code>YYYY-MM-DD</code>）即可重置提醒。</span>'
            f'</div>'
        )

    hb_inact_txt = (
        f"上次人工提交 {html.escape(inact_last)}（已过 {inact_days} 天，距 60 天停用还剩 {inact_left} 天）。"
        if inact_days >= 0
        else "提醒：GitHub Actions 若连续 60 天无人工仓库提交会自动暂停定时任务。"
    )
    if pat_valid:
        if pat_left > 0:
            hb_pat_txt = f" cron-job Token 到期日 {html.escape(pat_exp)}（还剩 {pat_left} 天）。"
        elif pat_left == 0:
            hb_pat_txt = f" cron-job Token 今日到期（{html.escape(pat_exp)}），请立即更换。"
        else:
            hb_pat_txt = f" cron-job Token 已过期 {abs(pat_left)} 天（{html.escape(pat_exp)}），请立即更换。"
    else:
        hb_pat_txt = ""
    combo_imb_banner_html = ""
    if imbu_warn:
        ibu_bg = "#fef2f2" if imbu_severe else "#fffbeb"
        ibu_bd = "#dc2626" if imbu_severe else "#d97706"
        ibu_fg = "#991b1b" if imbu_severe else "#92400e"
        combo_imb_banner_html += (
            f'<div style="background:{ibu_bg};border:1px solid {ibu_bd};border-left:4px solid {ibu_bd};'
            f'border-radius:6px;padding:9px 12px;font-size:12.5px;color:{ibu_fg};margin-bottom:14px;">'
            f'<b>⚖️ ⑧ 双核Ultra中频错峰 50/50 仓位失衡提醒（≥60/40）：</b>当前实时配比 '
            f'<b>⑧-ETF {imbu_w_m4:.1f}% / ⑧-股票 {imbu_w_hs:.1f}%</b>。'
            f'建议将超配的 <b>{html.escape(cu_bal["heavy_side"])}</b> 约 <b>{cu_bal["transfer_pct"]:.1f}%</b> 总资金划转至 '
            f'<b>{html.escape(cu_bal["light_side"])}</b>，恢复 50/50 平衡。'
            f'</div>'
        )
    elif imbu_near:
        combo_imb_banner_html += (
            f'<div style="background:#f0fdfa;border:1px solid #0d9488;border-left:4px solid #0d9488;'
            f'border-radius:6px;padding:9px 12px;font-size:12.5px;color:#115e59;margin-bottom:14px;">'
            f'<b>💡 ⑧ 双核Ultra中频错峰 50/50 接近 60/40（当前 ⑧-ETF {imbu_w_m4:.1f}% / ⑧-股票 {imbu_w_hs:.1f}%）：</b>'
            f'暂未超线；如有新资金可优先补弱腿（{html.escape(cu_bal["light_side"])}）。'
            f'</div>'
        )
    if imb2_warn:
        ib2_bg = "#fef2f2" if imb2_severe else "#fffbeb"
        ib2_bd = "#dc2626" if imb2_severe else "#d97706"
        ib2_fg = "#991b1b" if imb2_severe else "#92400e"
        combo_imb_banner_html += (
            f'<div style="background:{ib2_bg};border:1px solid {ib2_bd};border-left:4px solid {ib2_bd};'
            f'border-radius:6px;padding:9px 12px;font-size:12.5px;color:{ib2_fg};margin-bottom:14px;">'
            f'<b>⚖️ ⑦ 双核Pro 50/50 仓位失衡提醒（≥60/40）：</b>当前实时配比 '
            f'<b>② M4 {imb2_w_m4:.1f}% / ⑥ HS300-Pro {imb2_w_hs:.1f}%</b>。'
            f'建议将超配的 <b>{html.escape(c2_bal["heavy_side"])}</b> 约 <b>{c2_bal["transfer_pct"]:.1f}%</b> 总资金划转至 '
            f'<b>{html.escape(c2_bal["light_side"])}</b>，恢复 50/50 平衡。'
            f'</div>'
        )
    elif imb2_near:
        combo_imb_banner_html += (
            f'<div style="background:#faf5ff;border:1px solid #a855f7;border-left:4px solid #a855f7;'
            f'border-radius:6px;padding:9px 12px;font-size:12.5px;color:#581c87;margin-bottom:14px;">'
            f'<b>💡 ⑦ 双核Pro 50/50 接近 60/40（当前 ② M4 {imb2_w_m4:.1f}% / ⑥ HS300-Pro {imb2_w_hs:.1f}%）：</b>'
            f'暂未超线；如有新资金可优先补弱腿（{html.escape(c2_bal["light_side"])}）。'
            f'</div>'
        )

    if imb_warn:
        ib_bg = "#fef2f2" if imb_severe else "#fffbeb"
        ib_bd = "#dc2626" if imb_severe else "#d97706"
        ib_fg = "#991b1b" if imb_severe else "#92400e"
        ib_tag = "严重失衡(≥65/35)" if imb_severe else "已达失衡阈值(≥60/40)"
        combo_imb_banner_html += (
            f'<div style="background:{ib_bg};border:1px solid {ib_bd};border-left:4px solid {ib_bd};'
            f'border-radius:6px;padding:9px 12px;font-size:12.5px;color:{ib_fg};margin-bottom:14px;">'
            f'<b>⚖️ ⑤ 原生双核 50/50 仓位失衡提醒（{ib_tag}）：</b>当前模拟盘实时配比为 '
            f'<b>② 周频冠军 M4 {imb_w_m4:.1f}% / ④ 高股息 Top4(双护盾) {imb_w_ah:.1f}%</b>。'
            f'建议将超配的 <b>{html.escape(c_bal["heavy_side"])}</b> 约 <b>{c_bal["transfer_pct"]:.1f}%</b> 总资金划转至 '
            f'<b>{html.escape(c_bal["light_side"])}</b>（或用新增资金优先补仓 <b>{html.escape(c_bal["light_side"])}</b>），恢复 50/50 平衡。'
            f'<span style="font-size:11.5px;display:block;margin-top:3px;">回测依据（已扣严格FIFO红利税 · 含②周频锁仓2%防碎单）：12.5 年（2014–2026）⑤仅触发 2 次（+23.26% / -13.09% / 修复83天），⑦触发 3 次（+25.22% / -12.74% / 修复201天）；触发后模拟盘自动按 50/50 复位，避免重复刷屏。</span>'
            f'</div>'
        )
    elif imb_near:
        combo_imb_banner_html += (
            f'<div style="background:#fffbeb;border:1px solid #f59e0b;border-left:4px solid #f59e0b;'
            f'border-radius:6px;padding:9px 12px;font-size:12.5px;color:#92400e;margin-bottom:14px;">'
            f'<b>💡 ⑤ 原生双核 50/50 接近 60/40（当前 ② M4 {imb_w_m4:.1f}% / ④ 高股息 {imb_w_ah:.1f}%）：</b>'
            f'暂未超线、无需硬调仓；<b>如有新资金可优先补弱腿（{html.escape(c_bal["light_side"])}）</b>，零摩擦顺手拉回 50/50。'
            f'</div>'
        )

    hb_combou_status = (
        "⚠️已超60/40阈值"
        if imbu_warn
        else ("💡接近60/40，如有新资金可优先补弱腿" if imbu_near else "正常")
    )
    hb_combo_status = (
        "⚠️已超60/40阈值"
        if imb_warn
        else ("💡接近60/40，如有新资金可优先补弱腿" if imb_near else "正常")
    )
    hb_combo2_status = (
        "⚠️已超60/40阈值"
        if imb2_warn
        else ("💡接近60/40，如有新资金可优先补弱腿" if imb2_near else "正常")
    )
    hb_combo_txt = (
        f" ⑧双核Ultra中频错峰配比 ⑧-ETF {imbu_w_m4:.1f}% / ⑧-股票 {imbu_w_hs:.1f}%（{hb_combou_status}）；"
        f"⑤原生双核配比 M4 {imb_w_m4:.1f}% / 高股息④ {imb_w_ah:.1f}%（{hb_combo_status}）；"
        f"⑦双核Pro配比 M4 {imb2_w_m4:.1f}% / HS300-Pro⑥ {imb2_w_hs:.1f}%（{hb_combo2_status}）。"
    )
    hb_dh_txt = (
        f" 数据更新：⚠️ 存在 {len(dh_urgent_issues)} 项异常。"
        if dh_urgent_issues
        else (
            f" 数据更新：正常（{len(dh_warn_issues)} 项一般提示）。"
            if dh_warn_issues
            else " 数据更新：全部正常。"
        )
    )
    hb_note = (
        '<div style="margin-top:10px;font-size:11px;color:#64748b;">'
        f"💓 周五存活心跳：八策略系统运行正常。{hb_inact_txt}{hb_pat_txt}{hb_combo_txt}{hb_dh_txt}"
        "</div>"
        if is_heartbeat
        else ""
    )

    data_health_banner_html = ""
    if dh_urgent_issues:
        li_html = "".join(
            f'<li style="margin:3px 0;"><b>{html.escape(str(di.get("title", "")))}</b>：{html.escape(str(di.get("detail", "")))}</li>'
            for di in dh_urgent_issues
        )
        warn_extra_html = ""
        if dh_warn_issues:
            w_li = "".join(
                f'<li style="margin:2px 0;">{html.escape(str(di.get("title", "")))}：{html.escape(str(di.get("detail", "")))}</li>'
                for di in dh_warn_issues
            )
            warn_extra_html = f'<div style="margin-top:6px;font-size:11.5px;color:#7f1d1d;">另附一般提示（{len(dh_warn_issues)}项）：<ul style="margin:3px 0 0 18px;padding:0;">{w_li}</ul></div>'
        reset_alert_html = ""
        if any(str(di.get("component", "")) == "hs300_pool_reset" for di in dh_urgent_issues):
            reset_alert_html = (
                f'<div style="margin-top:6px;padding:6px 9px;background:#ffffff;border:1px solid #fca5a5;border-radius:4px;font-size:11.5px;color:#7f1d1d;">'
                f'<b>🔄 半年换血安全保护提示：</b>旧 20 股池已安全保护、不乱调仓；下个交易日将自动重试，也可点此 '
                f'<a href="https://github.com/Alan757/etf-quant/actions/workflows/daily_paper.yml" style="color:#1d4ed8;font-weight:700;text-decoration:underline;">前往 Actions 手动 Run workflow 补跑换血 ↗</a>。'
                f'</div>'
            )
        data_health_banner_html = (
            f'<div style="background:#fef2f2;border:1px solid #dc2626;border-left:4px solid #dc2626;'
            f'border-radius:6px;padding:10px 12px;font-size:12.5px;color:#991b1b;margin-bottom:14px;">'
            f'<b>⚠️ 数据源更新异常预警（共 {len(dh_urgent_issues)} 项紧急）：</b>'
            f'<ul style="margin:5px 0 0 18px;padding:0;line-height:1.45;">{li_html}</ul>'
            f'{reset_alert_html}'
            f'{warn_extra_html}'
            f'</div>'
        )
    elif dh_warn_issues:
        w_li = "".join(
            f'<li style="margin:2px 0;"><b>{html.escape(str(di.get("title", "")))}</b>：{html.escape(str(di.get("detail", "")))}</li>'
            for di in dh_warn_issues
        )
        data_health_banner_html = (
            f'<div style="background:#fffbeb;border:1px solid #f59e0b;border-left:4px solid #f59e0b;'
            f'border-radius:6px;padding:8px 12px;font-size:12px;color:#92400e;margin-bottom:14px;">'
            f'<b>ℹ️ 数据源更新提示（{len(dh_warn_issues)} 项非紧急，已自动回退缓存）：</b>'
            f'<ul style="margin:4px 0 0 18px;padding:0;line-height:1.4;">{w_li}</ul>'
            f'</div>'
        )

    focus_section_html = f"""
    <div class="m-focus-box" style="border:1.5px solid #5eead4;border-top:4px solid #0d9488;border-radius:10px;padding:13px 15px;margin-bottom:4px;background:#fcfefe;">
      <div style="font-size:15px;font-weight:800;color:#115e59;margin-bottom:8px;">
        一、主力组合专区（3秒速览）：💎⑧ 中频错峰 Ultra &amp; 🚀⑦ 双核 Pro
      </div>
      {focus_verdict_html}
      {focus_trades_html}
      {focus_ultra_html}
      {focus_strip_html}
      {entry_idx_html}
      {u8_pos_html}
      {m4_pos_html}
      {hs_inner_html}
    </div>"""

    html_body = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<meta name="x-apple-disable-message-reformatting" />
<meta name="format-detection" content="telephone=no, date=no, address=no, email=no" />
<title>{html.escape(subject)}</title>
<style type="text/css">
  body {{ -webkit-text-size-adjust:100%; -ms-text-size-adjust:100%; }}
  @media only screen and (max-width: 620px) {{
    .m-body {{ padding:6px !important; }}
    .m-pad {{ padding:10px !important; }}
    .m-focus-box {{ padding:10px !important; }}
    .m-hdr-cell {{ padding:12px 12px !important; }}
    .m-hdr-btns {{ text-align:left !important; padding:0 12px 12px 12px !important; }}
    .m-hdr-btns a {{ padding:7px 14px !important; font-size:12px !important; margin:4px 6px 0 0 !important; }}
    .m-stack {{ display:block !important; width:100% !important; box-sizing:border-box !important; }}
    .m-kpi-table {{ border-spacing:0 6px !important; margin:0 0 8px 0 !important; }}
    .m-kpi-cell {{ display:block !important; width:100% !important; box-sizing:border-box !important; margin-bottom:6px !important; }}
    .m-ei-score {{ text-align:left !important; padding-top:6px !important; }}
    .m-div-wing {{ display:none !important; }}
    .m-div-text {{ white-space:normal !important; padding:6px 4px !important; border-top:1px dashed #cbd5e1 !important; border-bottom:1px dashed #cbd5e1 !important; }}
    .m-swipe-hint {{ display:block !important; }}
  }}
</style>
</head>
<body class="m-body" style="margin:0;padding:16px;background:#f1f5f9;font-family:-apple-system,BlinkMacSystemFont,'Segoe UI','Microsoft YaHei',sans-serif;color:#0f172a;">
  <div style="max-width:780px;margin:0 auto;background:#ffffff;border-radius:12px;overflow:hidden;border:1px solid #cbd5e1;box-shadow:0 4px 16px rgba(15,23,42,0.06);">
    <table style="width:100%;border-collapse:collapse;background:#0f172a;color:#ffffff;">
      <tr>
        <td class="m-stack m-hdr-cell" style="padding:14px 18px;vertical-align:middle;">
          <div style="font-size:15.5px;font-weight:700;color:#f8fafc;line-height:1.35;">{html.escape(subject)}</div>
          <div style="font-size:11.5px;color:#94a3b8;margin-top:4px;line-height:1.45;">生成时间: {html.escape(time_bjt)} BJT · 行情源: {html.escape(quote_src)} · 513100溢价 {prem_nq:.2f}% vs 513500溢价 {prem_sp:.2f}% (差 {prem_diff:+.2f}%)</div>
        </td>
        <td class="m-stack m-hdr-btns" style="padding:14px 18px 14px 0;text-align:right;vertical-align:middle;white-space:nowrap;">{btn_html}</td>
      </tr>
    </table>
    <div class="m-pad" style="padding:16px 20px;">
    {data_health_banner_html}
    {combo_imb_banner_html}
    {inact_banner_html}
    {pat_banner_html}
    {focus_section_html}
    {divider_html}
    {sec2_other_html}

    <div style="font-size:14px;font-weight:700;color:#0f172a;margin:14px 0 6px 0;">三、八大策略 &amp; 基准完整收益与当前持仓总表（同起点 100,000 元）</div>
    <div class="m-swipe-hint" style="display:none;font-size:10.5px;color:#64748b;margin:0 0 3px 0;">← 左右滑动查看完整列 →</div>
    <div style="overflow-x:auto;-webkit-overflow-scrolling:touch;">
      <table style="width:100%;border-collapse:collapse;font-size:12px;">
        <thead>
          <tr style="background:#0f172a;color:#ffffff;">
            <th style="padding:7px 8px;text-align:left;white-space:nowrap;">策略 / 基准</th>
            <th style="padding:7px 8px;text-align:right;white-space:nowrap;">当前资产(元)</th>
            <th style="padding:7px 8px;text-align:right;white-space:nowrap;">累计收益</th>
            <th style="padding:7px 8px;text-align:right;white-space:nowrap;">当日</th>
            <th style="padding:7px 8px;text-align:right;white-space:nowrap;">超额纳指</th>
            <th style="padding:7px 8px;text-align:right;white-space:nowrap;">超额300</th>
            <th style="padding:7px 8px;text-align:right;white-space:nowrap;">回撤</th>
            <th style="padding:7px 8px;text-align:left;">当前持仓 / 合成说明</th>
          </tr>
        </thead>
        <tbody>{''.join(cmp_rows)}</tbody>
      </table>
    </div>
    {ah_section_html}
    {hb_note}
    <div style="margin-top:12px;padding-top:8px;border-top:1px solid #e2e8f0;font-size:11px;color:#94a3b8;">
      免责声明：本邮件由自动化模拟盘脚本生成，仅用于量化策略跟踪与复盘研究，不构成任何投资建议。网站内附「八策略白话详解」与两套 20 股完整排位表。
    </div>
    </div>
  </div>
</body>
</html>"""
    return subject, text_body, html_body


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
    weekly_hb = os.environ.get("WEEKLY_HEARTBEAT", "true").strip().lower() in ("1", "true", "yes")
    trade_date = str(result.get("trade_date", ""))
    is_friday = False
    try:
        is_friday = datetime.strptime(trade_date, "%Y-%m-%d").weekday() == 4
    except Exception:
        pass

    has_trades = len(result.get("executed_trades", [])) > 0
    ah_events = (ah_result or {}).get("events") or {}
    has_ah_events = bool(
        ah_result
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
