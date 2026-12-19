"""100,000 RMB multi-strategy realistic live tail-session paper trading engine.

Tracks 5 independent 100,000 RMB accounts daily against 5 live benchmarks:
  1. m1_daily     - 日频冠军 (M1-SlopeR2+智能溢价替代)
  2. m4_weekly    - 周频冠军 (M4-自适应核卫, 仅周五或满5交易日调仓)
  3. s15_dividend - 中证红利冠军 (S15, 映射场内 515180 中证红利ETF)
  4. blend_m4_s15 - 稳健组合 (60% 周频 M4 + 40% 中证红利 S15)
  5. v6_511360    - 激进弹性对照 (V6_511360)

Benchmarks normalized to 100,000 RMB on Day 1:
  bench_513100 (纳指ETF), bench_513500 (标普500ETF), bench_510300 (沪深300ETF),
  bench_515180 (中证红利ETF), bench_ixic (纳斯达克综指 IXIC).
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timedelta, timezone
from typing import Any

import numpy as np
import pandas as pd
import requests

from etf_quant.all_weather import BEST_ALL_WEATHER_PATH, generate_all_weather_strategy
from etf_quant.config import (
    BEST_STRATEGY_PATH,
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
    fetch_nasdaq_peer_quotes,
    fetch_realtime_quotes,
)
from etf_quant.strategies import run_strategy

BJT = timezone(timedelta(hours=8))

# Legacy single-strategy paths kept exported for backward compatibility
STATE_PATH = PAPER_DIR / "portfolio_state.json"
EQUITY_PATH = PAPER_DIR / "equity_curve.csv"
TRADES_PATH = PAPER_DIR / "trades.csv"
SNAPSHOTS_PATH = PAPER_DIR / "daily_snapshots.csv"
NASDAQ_PEERS_PATH = PAPER_DIR / "nasdaq_peers.json"

# New multi-strategy 100,000 RMB live ledger paths
MULTI_STATE_PATH = PAPER_DIR / "multi_state.json"
MULTI_EQUITY_PATH = PAPER_DIR / "multi_equity_curve.csv"
MULTI_DECISIONS_PATH = PAPER_DIR / "multi_decisions.csv"
MULTI_TRADES_PATH = PAPER_DIR / "multi_trades.csv"

BEST_CSI_DIV_PATH = CONFIG_DIR / "best_csi_dividend.json"

STRATEGY_SPECS: list[tuple[str, str]] = [
    ("m1_daily", "日频冠军 M1"),
    ("m4_weekly", "周频冠军 M4"),
    ("s15_dividend", "红利冠军 S15"),
    ("blend_m4_s15", "稳健组合 60%M4+40%S15"),
    ("v6_511360", "弹性对照 V6_511360"),
]

BENCH_SPECS: list[tuple[str, str]] = [
    ("bench_513100", "sh513100"),
    ("bench_513500", "sh513500"),
    ("bench_510300", "sh510300"),
    ("bench_515180", CSI_DIV_ETF_CODE),
]


def _etf_name(code: str) -> str:
    if code == CSI_DIV_ETF_CODE:
        return "中证红利ETF"
    if code in ETF_MAP:
        return ETF_MAP[code].name
    return code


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
        NASDAQ_PEERS_PATH,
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
        "bench_base": {},  # bench_key -> base price
        "accounts": {sid: _init_account(INITIAL_PAPER_CAPITAL) for sid, _ in STRATEGY_SPECS},
    }
    MULTI_STATE_PATH.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    return state


def _load_strategy_configs() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    aw_cfg = json.loads(BEST_ALL_WEATHER_PATH.read_text(encoding="utf-8"))
    v6_cfg = json.loads(BEST_STRATEGY_PATH.read_text(encoding="utf-8"))
    csi_cfg = json.loads(BEST_CSI_DIV_PATH.read_text(encoding="utf-8"))
    return aw_cfg, v6_cfg, csi_cfg


def _compute_live_s15_signal(
    live_date: str,
    quotes: dict[str, dict[str, Any]],
    csi_cfg: dict[str, Any],
) -> tuple[float, str, float, float, str]:
    """Compute strictly causal live S15 weight + diagnostics (PE-TTM, crowd_pct, note)."""
    try:
        df = load_csi_dividend_dataset(use_cache=True).copy()
    except Exception:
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
        new_row["tr_open"] = float(prev_row["tr_close"]) * (1.0 + ((q_div["open"] / q_div["prev_close"] - 1.0) if q_div["prev_close"] > 0 and q_div["open"] > 0 else 0.0))
        new_row["tr_high"] = max(new_row["tr_open"], new_row["tr_close"])
        new_row["tr_low"] = min(new_row["tr_open"], new_row["tr_close"])
        new_row["hs300_close"] = float(prev_row["hs300_close"]) * (1.0 + hs_ret)
        if q_div.get("turnover_rmb", 0.0) > 0:
            new_row["turnover"] = float(q_div["turnover_rmb"])
        if q_300 and q_300.get("turnover_rmb", 0.0) > 0:
            new_row["hs300_turnover"] = float(q_300["turnover_rmb"])
        df.loc[live_date] = new_row

        # Recompute causal rolling indicators on the extended tail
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
        # Only update crowd_ratio if units match; otherwise keep last CSI-exact crowd_pct to avoid unit distortion
        # (ETF turnover vs index turnover scale differs -> preserve last CSI-exact crowd_pct)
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
) -> tuple[list[dict[str, Any]], float, float]:
    """Execute realistic order-book rebalance (SELL at bid1 first, then BUY at ask1, 100-share lots)."""
    positions: dict[str, dict[str, Any]] = acct["positions"]
    cash = float(acct["cash"])

    # Mark positions to current live price first
    mv_pre = 0.0
    for code, pos in positions.items():
        q = quotes.get(code)
        px = float(q["price"]) if (q and q["price"] > 0) else float(pos.get("last_price", pos["avg_cost"]))
        pos["last_price"] = px
        mv_pre += int(pos["shares"]) * px
    equity_pre = cash + mv_pre

    # Determine desired shares per code (exact 100-share lots)
    all_codes = sorted(set(positions.keys()) | {c for c, w in target_weights.items() if w >= 0.005})
    desired_shares: dict[str, int] = {}
    for code in all_codes:
        tw = max(0.0, float(target_weights.get(code, 0.0)))
        q = quotes.get(code)
        if not q or q["price"] <= 0 or tw < 0.005:
            desired_shares[code] = 0
            continue
        ref_px = float(q["ask1"]) if q.get("ask1", 0.0) > 0 else float(q["price"])
        cur_sh = int(positions.get(code, {}).get("shares", 0))
        target_val = equity_pre * tw
        raw_lots = int(target_val // (ref_px * LOT_SIZE))
        tgt_sh = raw_lots * LOT_SIZE
        # Micro-rebalance damper when staying in the same ETF
        if cur_sh > 0 and tgt_sh > 0 and abs(tgt_sh - cur_sh) * ref_px < 500.0:
            tgt_sh = cur_sh
        desired_shares[code] = tgt_sh

    executed: list[dict[str, Any]] = []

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
        # Down-limit check: cannot sell if locked at limit down
        dn_lim = float(q.get("down_limit", 0.0))
        if dn_lim > 0 and float(q["price"]) <= dn_lim * 1.001:
            continue
        exec_px = float(q["bid1"]) if float(q.get("bid1", 0.0)) > 0 else float(q["price"])
        sell_sh = (diff // LOT_SIZE) * LOT_SIZE
        if sell_sh <= 0:
            continue
        amount = round(sell_sh * exec_px, 2)
        comm = _calc_commission(amount)
        avg_cost = float(positions[code]["avg_cost"])
        realized_pnl = round((exec_px - avg_cost) * sell_sh - comm, 2)

        cash = round(cash + amount - comm, 2)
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
                "commission": comm,
                "realized_pnl": realized_pnl,
                "reason": reason,
            }
        )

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
        # Up-limit check: cannot buy if locked at limit up
        up_lim = float(q.get("up_limit", 0.0))
        if up_lim > 0 and float(q["price"]) >= up_lim * 0.999:
            continue
        exec_px = float(q["ask1"]) if float(q.get("ask1", 0.0)) > 0 else float(q["price"])
        max_affordable_lots = int(max(0.0, cash - MIN_COMMISSION_RMB) // (exec_px * LOT_SIZE))
        buy_lots = min(need_sh // LOT_SIZE, max_affordable_lots)
        # Step down if commission pushes total over cash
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

        if code in positions:
            old_sh = int(positions[code]["shares"])
            old_cost = float(positions[code]["avg_cost"])
            new_sh = old_sh + buy_sh
            new_avg = (old_sh * old_cost + amount + comm) / new_sh
            positions[code]["shares"] = new_sh
            positions[code]["avg_cost"] = round(new_avg, 4)
            positions[code]["last_price"] = float(q["price"])
        else:
            positions[code] = {
                "code": code,
                "name": _etf_name(code),
                "shares": buy_sh,
                "avg_cost": round((amount + comm) / buy_sh, 4),
                "last_price": float(q["price"]),
            }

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
                "reason": reason,
            }
        )

    # Mark-to-market end-of-day equity
    mv_post = 0.0
    for code, pos in positions.items():
        q = quotes.get(code)
        px = float(q["price"]) if (q and q["price"] > 0) else float(pos["last_price"])
        pos["last_price"] = px
        mv_post += int(pos["shares"]) * px
    total_equity = round(cash + mv_post, 2)
    acct["cash"] = round(cash, 2)
    acct["positions"] = positions
    return executed, total_equity, round(mv_post, 2)


def _fetch_latest_ixic_close() -> float:
    """Fetch latest Nasdaq Composite close from Tencent (fallback to cache)."""
    try:
        q_ix = fetch_nasdaq_index_history(start_date="2024-01-01", use_cache=False)
        if not q_ix.empty:
            return float(q_ix["close"].iloc[-1])
    except Exception:
        pass
    q_ix = fetch_nasdaq_index_history(start_date="2024-01-01", use_cache=True)
    return float(q_ix["close"].iloc[-1]) if not q_ix.empty else 0.0


def run_multi_paper_trade(force: bool = False, reset: bool = False) -> dict[str, Any]:
    """Execute one idempotent daily 100,000 RMB live paper-trading cycle for all 5 accounts."""
    ensure_dirs()
    if reset:
        _reset_multi_ledger()

    state = _load_or_init_multi_state()
    aw_cfg, v6_cfg, csi_cfg = _load_strategy_configs()

    all_quote_codes = [e.code for e in ETF_UNIVERSE] + [CSI_DIV_ETF_CODE]
    quotes = fetch_realtime_quotes(all_quote_codes)
    if "sh510300" not in quotes or quotes["sh510300"]["price"] <= 0:
        raise RuntimeError("Failed to fetch live quote for sh510300; aborting paper trade.")

    trade_date = quotes["sh510300"]["quote_date"]
    now_bjt = datetime.now(BJT)
    today_bjt = now_bjt.strftime("%Y-%m-%d")
    time_str = now_bjt.strftime("%Y-%m-%d %H:%M:%S")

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

    # Build live market panel covering the 14 universe ETFs
    panel_quotes = {c: q for c, q in quotes.items() if c in ETF_MAP}
    panel = build_live_panel(panel_quotes, use_cache=True)

    # Generate causal signals for M1, M4, V6
    dw_cfg = aw_cfg["daily_winner"]
    ww_cfg = aw_cfg["weekly_winner"]
    res_m1 = generate_all_weather_strategy(dw_cfg["family"], panel, dw_cfg["params"], cadence="daily")
    res_m4 = generate_all_weather_strategy(ww_cfg["family"], panel, ww_cfg["params"], cadence="weekly")
    res_v6 = run_strategy(v6_cfg["winner_version"], panel, v6_cfg["winner_params"])

    def _row_to_w(series: pd.Series) -> dict[str, float]:
        return {c: round(float(series[c]), 4) for c in TRADABLE_CODES if float(series.get(c, 0.0)) >= 0.005}

    w_m1 = _row_to_w(res_m1.weights.iloc[-1])
    w_m4 = _row_to_w(res_m4.weights.iloc[-1])
    w_v6 = _row_to_w(res_v6.weights.iloc[-1])

    # S15 live causal signal mapped onto sh515180
    s15_wt, s15_reg, s15_pe, s15_crowd, s15_note = _compute_live_s15_signal(trade_date, quotes, csi_cfg)
    w_s15 = {CSI_DIV_ETF_CODE: round(s15_wt, 4)} if s15_wt >= 0.005 else {}

    # 60% Weekly M4 + 40% CSI Dividend S15 blend
    w_blend: dict[str, float] = {}
    for c, v in w_m4.items():
        w_blend[c] = round(w_blend.get(c, 0.0) + 0.60 * v, 4)
    for c, v in w_s15.items():
        w_blend[c] = round(w_blend.get(c, 0.0) + 0.40 * v, 4)

    # Premium telemetry
    prem_513100 = round(float(quotes.get("sh513100", {}).get("premium_pct", 0.0)), 2)
    prem_513500 = round(float(quotes.get("sh513500", {}).get("premium_pct", 0.0)), 2)
    prem_spread = round(prem_513100 - prem_513500, 2)

    targets: dict[str, tuple[dict[str, float], str, str]] = {
        "m1_daily": (w_m1, str(res_m1.regime.iloc[-1]), str(res_m1.reasons.iloc[-1])),
        "m4_weekly": (w_m4, str(res_m4.regime.iloc[-1]), str(res_m4.reasons.iloc[-1])),
        "s15_dividend": (w_s15, s15_reg, s15_note),
        "blend_m4_s15": (w_blend, "BLEND", f"60%M4({res_m4.regime.iloc[-1]}) + 40%S15({s15_wt*100:.0f}%)"),
        "v6_511360": (w_v6, str(res_v6.regime.iloc[-1]), str(res_v6.reasons.iloc[-1])),
    }

    # Initialize benchmark base prices on Day 1
    if not state.get("start_date"):
        state["start_date"] = trade_date
    bench_base: dict[str, float] = state.setdefault("bench_base", {})
    for bkey, code in BENCH_SPECS:
        px = float(quotes.get(code, {}).get("price", 0.0))
        if bkey not in bench_base or bench_base[bkey] <= 0:
            bench_base[bkey] = px if px > 0 else 1.0
    ixic_px = _fetch_latest_ixic_close()
    if "bench_ixic" not in bench_base or bench_base["bench_ixic"] <= 0:
        bench_base["bench_ixic"] = ixic_px if ixic_px > 0 else 1.0

    # Execute rebalances across all 5 accounts
    all_trades: list[dict[str, Any]] = []
    decision_rows: list[dict[str, Any]] = []
    eq_row: dict[str, Any] = {"date": trade_date}
    summary_by_strat: dict[str, dict[str, Any]] = {}

    for sid, sname in STRATEGY_SPECS:
        acct = state["accounts"].setdefault(sid, _init_account(INITIAL_PAPER_CAPITAL))
        t_w, reg, reason = targets[sid]
        prev_eq = float(acct.get("prev_equity", INITIAL_PAPER_CAPITAL))

        trades, eq_now, mv_now = _rebalance_account(
            acct,
            t_w,
            quotes,
            sid=sid,
            sname=sname,
            trade_date=trade_date,
            time_bjt=time_str,
            reason=reason,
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
        actual_str = _format_actual_holdings(acct["positions"], acct["cash"], eq_now)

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
                "target_holding": target_str,
                "actual_holding": actual_str,
                "prem_513100": prem_513100,
                "prem_513500": prem_513500,
                "prem_spread": prem_spread,
                "s15_pe": s15_pe if sid in ("s15_dividend", "blend_m4_s15") else "",
                "s15_crowd": s15_crowd if sid in ("s15_dividend", "blend_m4_s15") else "",
                "reason": reason,
            }
        )
        summary_by_strat[sid] = {
            "name": sname,
            "equity": round(eq_now, 2),
            "cum_ret": round(cum_ret, 6),
            "daily_ret": round(daily_ret, 6),
            "dd": round(dd, 6),
            "cash": acct["cash"],
            "exp": round(exp, 4),
            "regime": reg,
            "target_holding": target_str,
            "actual_holding": actual_str,
            "trades_count": len(trades),
        }

    # Record normalized 100,000 RMB benchmarks
    for bkey, code in BENCH_SPECS:
        px = float(quotes.get(code, {}).get("price", 0.0))
        base = float(bench_base.get(bkey, px or 1.0))
        eq_row[bkey] = round(INITIAL_PAPER_CAPITAL * (px / base), 2) if (px > 0 and base > 0) else INITIAL_PAPER_CAPITAL
    ixic_base = float(bench_base.get("bench_ixic", ixic_px or 1.0))
    eq_row["bench_ixic"] = round(INITIAL_PAPER_CAPITAL * (ixic_px / ixic_base), 2) if (ixic_px > 0 and ixic_base > 0) else INITIAL_PAPER_CAPITAL

    # Persist CSV ledgers
    _append_csv(MULTI_EQUITY_PATH, [eq_row], list(eq_row.keys()))
    _append_csv(MULTI_DECISIONS_PATH, decision_rows, list(decision_rows[0].keys()))
    if all_trades:
        _append_csv(MULTI_TRADES_PATH, all_trades, list(all_trades[0].keys()))

    # Save daily market snapshot (14 universe ETFs + 515180)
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

    # Save Nasdaq peer ETF live premiums (graceful fallback)
    try:
        peers = fetch_nasdaq_peer_quotes()
        if peers:
            NASDAQ_PEERS_PATH.write_text(
                json.dumps({"date": trade_date, "peers": peers}, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
    except Exception:
        pass

    state["last_run_date"] = trade_date
    state["updated_at_bjt"] = time_str
    MULTI_STATE_PATH.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")

    return {
        "status": "EXECUTED",
        "trade_date": trade_date,
        "time_bjt": time_str,
        "equity_row": eq_row,
        "executed_trades": all_trades,
        "summary_by_strat": summary_by_strat,
        "prem_513100": prem_513100,
        "prem_513500": prem_513500,
        "prem_spread": prem_spread,
        "state": state,
    }


def run_daily_paper_trade(force: bool = False, reset: bool = False) -> dict[str, Any]:
    """Entry point used by scripts/run_daily_paper.py."""
    return run_multi_paper_trade(force=force, reset=reset)


def send_push_notification(result: dict[str, Any]) -> None:
    """Send daily 5-strategy 100k paper trading digest if webhook/token env vars are set."""
    status = result.get("status")
    if status == "SKIPPED_NON_TRADING_DAY":
        return

    if status == "EXECUTED":
        d = result["trade_date"]
        smap = result.get("summary_by_strat", {})
        lines = [
            f"溢价监测: 513100={result.get('prem_513100', 0):.2f}% | 513500={result.get('prem_513500', 0):.2f}% (差={result.get('prem_spread', 0):+.2f}%)"
        ]
        for sid, sinfo in smap.items():
            lines.append(
                f"• {sinfo['name']}: {sinfo['equity']:.0f}元 ({sinfo['cum_ret']*100:+.2f}%) | 持仓: {sinfo['actual_holding']} | 调仓{sinfo['trades_count']}笔"
            )
        trades = result.get("executed_trades", [])
        if trades:
            lines.append("\n今日成交明细:")
            for t in trades[:15]:
                lines.append(
                    f"- [{t['strategy_name']}] {t['action']} {t['name']}({t['code'][2:]}) {t['shares']}股 @ {t['exec_price']}"
                )
        title = f"10万模拟盘日报 {d} | 共{len(trades)}笔调仓"
        body = "\n".join(lines)
    else:
        title = f"10万模拟盘心跳 {result.get('trade_date', '')}"
        body = result.get("message", "今日已完成记录。")

    feishu_url = os.environ.get("FEISHU_WEBHOOK", "").strip()
    if feishu_url:
        try:
            requests.post(
                feishu_url,
                json={"msg_type": "text", "content": {"text": f"[{title}]\n{body}"}},
                timeout=8,
            )
        except Exception as exc:
            print(f"Warning: Feishu push failed: {exc}")

    ding_url = os.environ.get("DINGTALK_WEBHOOK", "").strip()
    if ding_url:
        try:
            requests.post(
                ding_url,
                json={"msgtype": "text", "text": {"content": f"[{title}]\n{body}"}},
                timeout=8,
            )
        except Exception as exc:
            print(f"Warning: DingTalk push failed: {exc}")

    pushplus = os.environ.get("PUSHPLUS_TOKEN", "").strip()
    if pushplus:
        try:
            requests.post(
                "https://www.pushplus.plus/send",
                json={"token": pushplus, "title": title, "content": body.replace("\n", "<br/>")},
                timeout=8,
            )
        except Exception as exc:
            print(f"Warning: PushPlus push failed: {exc}")

    sckey = os.environ.get("SERVERCHAN_KEY", "").strip()
    if sckey:
        try:
            requests.post(
                f"https://sctapi.ftqq.com/{sckey}.send",
                data={"title": title, "desp": body},
                timeout=8,
            )
        except Exception as exc:
            print(f"Warning: ServerChan push failed: {exc}")
