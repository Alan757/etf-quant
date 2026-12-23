"""Generate zero-dependency self-contained HTML dashboard (docs/index.html) for 5-strategy (4 live accounts + 50/50 composite)."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from typing import Any

import pandas as pd

from etf_quant.ah_signal_model import AH_STATE_PATH, AH_VALIDATION_JSON_PATH
from etf_quant.config import (
    BACKTEST_RESULTS_PATH,
    BEST_STRATEGY_PATH,
    DOCS_DIR,
    ETF_UNIVERSE,
    INITIAL_PAPER_CAPITAL,
    REPORTS_DIR,
    ensure_dirs,
)
from etf_quant.data_fetcher import align_benchmark_nav, fetch_nasdaq_index_history
from etf_quant.paper_trader import (
    COMBO_SPEC,
    EQUITY_PATH,
    MULTI_DECISIONS_PATH,
    MULTI_EQUITY_PATH,
    MULTI_STATE_PATH,
    MULTI_TRADES_PATH,
    NASDAQ_PEERS_PATH,
    SNAPSHOTS_PATH,
    STATE_PATH,
    STRATEGY_SPECS,
    TRADES_PATH,
)

BJT = timezone(timedelta(hours=8))


def _safe_read_csv(path) -> pd.DataFrame:
    if path.exists() and path.stat().st_size > 0:
        return pd.read_csv(path)
    return pd.DataFrame()


def generate_dashboard() -> str:
    """Build self-contained interactive equity dashboard at docs/index.html."""
    ensure_dirs()

    best_cfg = (
        json.loads(BEST_STRATEGY_PATH.read_text(encoding="utf-8"))
        if BEST_STRATEGY_PATH.exists()
        else {}
    )
    bt_data = (
        json.loads(BACKTEST_RESULTS_PATH.read_text(encoding="utf-8"))
        if BACKTEST_RESULTS_PATH.exists()
        else {}
    )
    if bt_data and bt_data.get("dates"):
        nq_hist = fetch_nasdaq_index_history(start_date="2014-01-01", use_cache=True)
        bt_data["nasdaq_nav"] = align_benchmark_nav(nq_hist, bt_data["dates"])
    div_path = REPORTS_DIR / "csi_dividend_results.json"
    div_data = (
        json.loads(div_path.read_text(encoding="utf-8"))
        if div_path.exists()
        else {}
    )
    aw_path = REPORTS_DIR / "all_weather_results.json"
    aw_data = (
        json.loads(aw_path.read_text(encoding="utf-8"))
        if aw_path.exists()
        else {}
    )
    ah_state = (
        json.loads(AH_STATE_PATH.read_text(encoding="utf-8"))
        if AH_STATE_PATH.exists()
        else {}
    )
    ah_validation = (
        json.loads(AH_VALIDATION_JSON_PATH.read_text(encoding="utf-8"))
        if AH_VALIDATION_JSON_PATH.exists()
        else {}
    )
    state = (
        json.loads(STATE_PATH.read_text(encoding="utf-8"))
        if STATE_PATH.exists()
        else {
            "initial_capital": INITIAL_PAPER_CAPITAL,
            "cash": INITIAL_PAPER_CAPITAL,
            "positions": {},
            "last_run_date": "",
            "strategy_version": best_cfg.get("winner_version", "v1"),
        }
    )
    nasdaq_peers = (
        json.loads(NASDAQ_PEERS_PATH.read_text(encoding="utf-8"))
        if NASDAQ_PEERS_PATH.exists()
        else {"peers": []}
    )

    eq_df = _safe_read_csv(EQUITY_PATH)
    tr_df = _safe_read_csv(TRADES_PATH)
    sn_df = _safe_read_csv(SNAPSHOTS_PATH)

    latest_snaps: list[dict[str, Any]] = []
    if not sn_df.empty:
        last_d = str(sn_df["date"].iloc[-1])
        sub = sn_df[sn_df["date"] == last_d]
        latest_snaps = sub.to_dict(orient="records")

    paper_dates = eq_df["date"].astype(str).tolist() if not eq_df.empty else []
    paper_equity = eq_df["total_equity"].astype(float).tolist() if not eq_df.empty else []
    paper_bench = (
        (INITIAL_PAPER_CAPITAL * (1.0 + eq_df["csi300_cum_ret"].astype(float))).round(2).tolist()
        if not eq_df.empty
        else []
    )
    paper_dd = (eq_df["drawdown"].astype(float) * 100.0).round(2).tolist() if not eq_df.empty else []
    paper_regime = eq_df["regime"].astype(str).tolist() if not eq_df.empty else []

    latest_eq = (
        eq_df.iloc[-1].to_dict()
        if not eq_df.empty
        else {
            "date": "待启动",
            "total_equity": INITIAL_PAPER_CAPITAL,
            "cash": INITIAL_PAPER_CAPITAL,
            "market_value": 0.0,
            "daily_ret": 0.0,
            "cum_ret": 0.0,
            "drawdown": 0.0,
            "regime": "CASH",
            "target_exposure": 0.0,
            "signal_note": "等待首个交易日 14:45 记录",
            "nt_support_active": False,
        }
    )

    price_map = {r["code"]: float(r["price"]) for r in latest_snaps}
    for s in (ah_state.get("signals") or []):
        if float(s.get("price", 0.0)) > 0:
            price_map[s["code"]] = float(s["price"])
    holdings_rows = []
    for code, pos in state.get("positions", {}).items():
        shares = int(pos["shares"])
        avg_cost = float(pos["avg_cost"])
        curr_p = price_map.get(code, avg_cost)
        mv = shares * curr_p
        pnl = (curr_p - avg_cost) * shares
        pnl_pct = (curr_p / avg_cost - 1.0) * 100.0 if avg_cost > 0 else 0.0
        holdings_rows.append(
            {
                "code": code,
                "name": pos["name"],
                "shares": shares,
                "avg_cost": round(avg_cost, 4),
                "price": round(curr_p, 4),
                "market_value": round(mv, 2),
                "pnl": round(pnl, 2),
                "pnl_pct": round(pnl_pct, 2),
            }
        )

    recent_trades = (
        tr_df.iloc[::-1].head(50).to_dict(orient="records") if not tr_df.empty else []
    )

    # Load 100,000 RMB multi-strategy live paper trading ledgers
    m_state = (
        json.loads(MULTI_STATE_PATH.read_text(encoding="utf-8"))
        if MULTI_STATE_PATH.exists()
        else {"initial_capital": INITIAL_PAPER_CAPITAL, "start_date": "", "last_run_date": "", "accounts": {}}
    )
    m_eq_df = _safe_read_csv(MULTI_EQUITY_PATH)
    m_dec_df = _safe_read_csv(MULTI_DECISIONS_PATH)
    m_tr_df = _safe_read_csv(MULTI_TRADES_PATH)
    m_eq_records = m_eq_df.fillna(0).to_dict(orient="records") if not m_eq_df.empty else []
    m_dec_records = m_dec_df.fillna("").iloc[::-1].head(1000).to_dict(orient="records") if not m_dec_df.empty else []
    m_tr_records = m_tr_df.fillna("").iloc[::-1].head(1000).to_dict(orient="records") if not m_tr_df.empty else []

    m_accounts: dict[str, Any] = {}
    for sid, sname in STRATEGY_SPECS:
        acct = m_state.get("accounts", {}).get(sid, {})
        pos_list = []
        mv_total = 0.0
        for code, p in acct.get("positions", {}).items():
            sh = int(p["shares"])
            avg_c = float(p["avg_cost"])
            px = float(price_map.get(code, p.get("last_price", avg_c)))
            mv = sh * px
            mv_total += mv
            pnl = (px - avg_c) * sh
            pnl_pct = (px / avg_c - 1.0) * 100.0 if avg_c > 0 else 0.0
            pos_list.append({
                "code": code,
                "name": p["name"],
                "shares": sh,
                "avg_cost": round(avg_c, 4),
                "price": round(px, 4),
                "market_value": round(mv, 2),
                "pnl": round(pnl, 2),
                "pnl_pct": round(pnl_pct, 2),
            })
        cash_v = float(acct.get("cash", INITIAL_PAPER_CAPITAL))
        eq_v = round(cash_v + mv_total, 2)
        for row in pos_list:
            row["weight_pct"] = round(row["market_value"] / eq_v * 100.0, 2) if eq_v > 0 else 0.0
            row["ref_10k_rmb"] = round(row["market_value"] / 10.0, 2)
        m_accounts[sid] = {
            "id": sid,
            "name": sname,
            "cash": round(cash_v, 2),
            "equity": eq_v,
            "cum_ret": round(eq_v / INITIAL_PAPER_CAPITAL - 1.0, 6),
            "dd": round((eq_v / float(acct.get("peak_equity", eq_v)) - 1.0), 6) if float(acct.get("peak_equity", eq_v)) > 0 else 0.0,
            "regime": acct.get("last_regime", "CASH"),
            "reason": acct.get("last_reason", ""),
            "positions": pos_list,
        }

    payload = {
        "updated_at_bjt": datetime.now(BJT).strftime("%Y-%m-%d %H:%M:%S"),
        "winner_version": best_cfg.get("winner_version", "v1").upper(),
        "winner_reason": best_cfg.get("winner_reason", ""),
        "winner_params": best_cfg.get("winner_params", {}),
        "latest_eq": latest_eq,
        "paper": {
            "dates": paper_dates,
            "equity": paper_equity,
            "bench": paper_bench,
            "drawdown": paper_dd,
            "regime": paper_regime,
            "cash": float(state.get("cash", INITIAL_PAPER_CAPITAL)),
            "holdings": holdings_rows,
            "trades": recent_trades,
            "snapshots": latest_snaps,
            "nasdaq_peers": nasdaq_peers.get("peers", []),
        },
        "multi_paper": {
            "initial_capital": INITIAL_PAPER_CAPITAL,
            "start_date": m_state.get("start_date", ""),
            "last_run_date": m_state.get("last_run_date", ""),
            "strategies": [{"id": sid, "name": sname} for sid, sname in STRATEGY_SPECS],
            "combo_spec": {"id": COMBO_SPEC[0], "name": COMBO_SPEC[1], "formula": COMBO_SPEC[2]},
            "combo_state": m_state.get("combo_state") or {},
            "accounts": m_accounts,
            "equity_curve": m_eq_records,
            "decisions": m_dec_records,
            "trades": m_tr_records,
        },
        "backtest": bt_data,
        "csi_dividend": div_data,
        "all_weather": aw_data,
        "ah_monthly": {
            "state": ah_state,
            "validation": ah_validation,
        },
        "universe_meta": {e.code: {"name": e.name, "group": e.group} for e in ETF_UNIVERSE},
    }

    payload_json = json.dumps(payload, ensure_ascii=False)
    html = _HTML_TEMPLATE.replace("__DASHBOARD_DATA__", payload_json)
    out_path = DOCS_DIR / "index.html"
    out_path.write_text(html, encoding="utf-8")
    return str(out_path)


_HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>A股低频量化 · 五大策略实盘追踪与白话详解看板</title>
  <style>
    :root {
      --bg: #0b111e;
      --card: #131c2e;
      --card-2: #19243b;
      --border: #25324d;
      --text: #e6edf7;
      --muted: #8ea0bf;
      --green: #22c55e;
      --red: #ef4444;
      --amber: #f59e0b;
      --blue: #3b82f6;
      --cyan: #06b6d4;
      --purple: #a855f7;
    }
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body {
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Microsoft YaHei", sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.5;
      padding: 16px;
    }
    .container { max-width: 1200px; margin: 0 auto; }
    .header {
      display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center;
      gap: 12px; margin-bottom: 18px; padding-bottom: 14px; border-bottom: 1px solid var(--border);
    }
    .title { font-size: 1.35rem; font-weight: 700; letter-spacing: 0.3px; }
    .subtitle { color: var(--muted); font-size: 0.85rem; margin-top: 2px; }
    .badge {
      display: inline-block; padding: 4px 10px; border-radius: 999px; font-size: 0.8rem; font-weight: 600;
    }
    .badge-cash { background: rgba(142,160,191,0.16); color: #cbd5e1; border: 1px solid #475569; }
    .badge-bond { background: rgba(6,182,212,0.16); color: #67e8f9; border: 1px solid #06b6d4; }
    .badge-base { background: rgba(59,130,246,0.18); color: #93c5fd; border: 1px solid #3b82f6; }
    .badge-heavy { background: rgba(239,68,68,0.18); color: #fca5a5; border: 1px solid #ef4444; }
    .tabs { display: flex; gap: 8px; margin-bottom: 16px; flex-wrap: wrap; }
    .tab-btn {
      background: var(--card); color: var(--muted); border: 1px solid var(--border);
      padding: 8px 16px; border-radius: 8px; cursor: pointer; font-size: 0.9rem; font-weight: 600;
    }
    .tab-btn.active { background: var(--blue); color: #fff; border-color: var(--blue); }
    .kpi-grid {
      display: grid; grid-template-columns: repeat(auto-fit, minmax(195px, 1fr));
      gap: 12px; margin-bottom: 16px;
    }
    .card {
      background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 14px 16px;
      margin-bottom: 16px;
    }
    .kpi-label { font-size: 0.8rem; color: var(--muted); margin-bottom: 4px; }
    .kpi-val { font-size: 1.45rem; font-weight: 700; }
    .kpi-sub { font-size: 0.78rem; color: var(--muted); margin-top: 2px; }
    .pos { color: var(--red); }   /* A股红涨 */
    .neg { color: var(--green); } /* A股绿跌 */
    .good { color: #22c55e; font-weight: 600; }
    .warn { color: #f59e0b; font-weight: 600; }
    .card-head {
      display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center;
      gap: 8px; margin-bottom: 10px;
    }
    .card-title { font-size: 1rem; font-weight: 600; }
    .legend { display: flex; flex-wrap: wrap; gap: 12px; font-size: 0.79rem; color: var(--muted); }
    .legend-dot { display: inline-block; width: 10px; height: 10px; border-radius: 50%; margin-right: 4px; }
    .chart-wrap { position: relative; width: 100%; overflow: hidden; }
    svg { width: 100%; height: auto; display: block; touch-action: pan-y; }
    .tooltip {
      position: absolute; pointer-events: none; background: rgba(11,17,30,0.95);
      border: 1px solid var(--border); border-radius: 8px; padding: 8px 10px;
      font-size: 0.78rem; color: var(--text); display: none; z-index: 10; white-space: nowrap;
    }
    .table-wrap { overflow-x: auto; }
    .filter-bar { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
    .chk-pill { display: inline-flex; align-items: center; gap: 4px; font-size: 0.8rem; color: var(--muted); cursor: pointer; user-select: none; background: var(--card-2); border: 1px solid var(--border); border-radius: 6px; padding: 3px 8px; }
    .chk-pill input { accent-color: var(--accent); cursor: pointer; }
    .pager { display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 8px; margin-top: 10px; padding-top: 8px; border-top: 1px solid var(--border); font-size: 0.8rem; color: var(--muted); }
    .pager-btns { display: flex; align-items: center; gap: 6px; flex-wrap: wrap; }
    .pg-btn { background: var(--card-2); color: var(--text); border: 1px solid var(--border); border-radius: 6px; padding: 3px 10px; font-size: 0.78rem; cursor: pointer; transition: border-color .15s, color .15s; }
    .pg-btn:hover:not(:disabled) { border-color: var(--accent); color: #93c5fd; }
    .pg-btn:disabled { opacity: 0.38; cursor: not-allowed; }
    .win-tabs { display: flex; gap: 6px; flex-wrap: wrap; }
    .win-btn { background: var(--card-2); color: var(--muted); border: 1px solid var(--border); border-radius: 999px; padding: 4px 12px; font-size: 0.78rem; font-weight: 600; cursor: pointer; transition: all .15s; }
    .win-btn:hover { color: var(--text); border-color: var(--accent); }
    .win-btn.active { background: var(--accent); color: #ffffff; border-color: var(--accent); }
    tr.row-combo-hi td { background: rgba(245, 158, 11, 0.12); border-bottom-color: rgba(245, 158, 11, 0.35); }
    tr.row-combo-hi td:first-child { border-left: 3px solid #f59e0b; padding-left: 9px; color: #fde68a; }
    tr.row-combo-alt td { background: rgba(59, 130, 246, 0.11); border-bottom-color: rgba(59, 130, 246, 0.32); }
    tr.row-combo-alt td:first-child { border-left: 3px solid #3b82f6; padding-left: 9px; color: #bfdbfe; }
    .cmp-note { margin-top: 10px; padding: 9px 12px; background: var(--card-2); border: 1px solid var(--border); border-radius: 8px; font-size: 0.76rem; color: var(--muted); line-height: 1.55; }
    table { width: 100%; border-collapse: collapse; font-size: 0.84rem; }
    th, td { padding: 8px 10px; text-align: left; border-bottom: 1px solid var(--border); white-space: nowrap; }
    th { color: var(--muted); font-weight: 600; background: var(--card-2); }
    .num { text-align: right; font-variant-numeric: tabular-nums; }
    .signal-box {
      background: var(--card-2); border-left: 3px solid var(--blue); padding: 10px 12px;
      border-radius: 6px; font-size: 0.86rem; margin-bottom: 16px;
    }
    .small-btn {
      background: var(--card-2); color: var(--text); border: 1px solid var(--border);
      padding: 4px 10px; border-radius: 6px; font-size: 0.78rem; cursor: pointer;
    }
    .small-btn.active { border-color: var(--cyan); color: var(--cyan); }
    .hidden { display: none; }
    .empty-msg { color: var(--muted); font-size: 0.88rem; padding: 18px 0; text-align: center; }
    .two-col { display: grid; grid-template-columns: repeat(auto-fit, minmax(340px, 1fr)); gap: 16px; }
    .guide-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(460px, 1fr)); gap: 16px; margin-bottom: 16px; }
    .guide-card { background: var(--card); border: 1px solid var(--border); border-top: 3px solid var(--blue); border-radius: 12px; padding: 16px 18px; }
    .guide-card.g-m1 { border-top-color: #ef4444; }
    .guide-card.g-m4 { border-top-color: #0ea5e9; }
    .guide-card.g-s15 { border-top-color: #10b981; }
    .guide-card.g-ah { border-top-color: #f59e0b; }
    .guide-card.g-combo { border-top-color: #ec4899; grid-column: 1 / -1; }
    .picker-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 10px; margin-bottom: 16px; }
    .picker-box { background: var(--card); border: 1px solid var(--border); border-left: 3px solid var(--blue); border-radius: 10px; padding: 10px 13px; font-size: 0.82rem; }
    .picker-box.pk-combo { border-left-color: #ec4899; background: rgba(236,72,153,0.06); }
    .picker-box.pk-easy { border-left-color: #0ea5e9; }
    .picker-box.pk-div { border-left-color: #f59e0b; }
    .picker-lbl { font-size: 0.75rem; color: var(--muted); font-weight: 600; margin-bottom: 2px; }
    .picker-val { font-size: 0.94rem; font-weight: 700; color: var(--text); }
    .picker-sub { font-size: 0.76rem; color: #cbd5e1; margin-top: 2px; }
    .s-dot { display: inline-block; width: 8px; height: 8px; border-radius: 50%; margin-right: 6px; vertical-align: middle; }
    .grp-top td { border-top: 2px solid #334155; }
    .tag-inline { display: inline-block; padding: 1px 6px; border-radius: 4px; font-size: 0.69rem; font-weight: 700; margin-left: 4px; white-space: nowrap; }
    .tag-bull { background: rgba(34,197,94,0.18); color: #86efac; }
    .tag-mid { background: rgba(245,158,11,0.18); color: #fcd34d; }
    .tag-weak { background: rgba(148,163,184,0.2); color: #cbd5e1; }
    .tag-trap { background: rgba(220,38,38,0.24); color: #fca5a5; }
    .tag-hot { background: rgba(234,88,12,0.24); color: #fdba74; }
    .guide-title { font-size: 1.08rem; font-weight: 700; display: flex; justify-content: space-between; align-items: center; gap: 8px; flex-wrap: wrap; margin-bottom: 10px; }
    .guide-tag { font-size: 0.74rem; padding: 2px 8px; border-radius: 999px; background: var(--card-2); color: var(--muted); border: 1px solid var(--border); font-weight: 600; }
    .guide-sec { margin-top: 10px; font-size: 0.85rem; color: #dbe6f5; }
    .guide-sec-lbl { font-size: 0.78rem; font-weight: 700; color: #93c5fd; margin-bottom: 4px; letter-spacing: 0.2px; }
    .guide-plain { background: rgba(59,130,246,0.09); border-left: 3px solid var(--blue); padding: 8px 11px; border-radius: 6px; font-size: 0.86rem; line-height: 1.6; }
    .guide-list { margin: 4px 0 0 18px; padding: 0; font-size: 0.83rem; color: #cbd5e1; }
    .guide-list li { margin-bottom: 4px; }
    .guide-proscons { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; margin-top: 10px; }
    .guide-pc-box { background: var(--card-2); border: 1px solid var(--border); border-radius: 8px; padding: 8px 10px; font-size: 0.8rem; }
    .guide-pc-box.pro { border-left: 3px solid #22c55e; }
    .guide-pc-box.con { border-left: 3px solid #f59e0b; }
    .pill-sm { display: inline-block; padding: 2px 7px; border-radius: 999px; color: #fff; font-size: 0.73rem; font-weight: 700; white-space: nowrap; }
    @media (max-width: 720px) {
      body { padding: 10px; }
      .title { font-size: 1.12rem; }
      .tab-btn { padding: 6px 11px; font-size: 0.8rem; }
      .kpi-grid { grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 8px; }
      .guide-grid { grid-template-columns: 1fr; }
      .guide-card.g-combo { grid-column: auto; }
      .guide-proscons { grid-template-columns: 1fr; }
    }
  </style>
</head>
<body>
<div class="container">
  <div class="header">
    <div>
      <div class="title">A股低频量化 · 五大策略实盘追踪与白话详解看板</div>
      <div class="subtitle" id="sub-meta">加载中...</div>
    </div>
    <div id="regime-badge"></div>
  </div>

  <div class="tabs">
    <button class="tab-btn active" data-tab="paper" onclick="switchTab('paper', this)">📈 五策略实盘总览</button>
    <button class="tab-btn" data-tab="guide" onclick="switchTab('guide', this)">📖 五大策略白话详解</button>
    <button class="tab-btn" data-tab="ah" onclick="switchTab('ah', this)">🌏 高股息Top4(双护盾)</button>
    <button class="tab-btn" data-tab="backtest" onclick="switchTab('backtest', this)">🧪 V1–V7 多因子回测</button>
    <button class="tab-btn" data-tab="dividend" onclick="switchTab('dividend', this)">💎 中证红利 H00922</button>
    <button class="tab-btn" data-tab="allweather" onclick="switchTab('allweather', this)">🌐 全天候双频对比</button>
  </div>

  <!-- TAB 1: 100K MULTI-STRATEGY PAPER TRADING -->
  <div id="tab-paper">
    <div class="kpi-grid" id="paper-kpis"></div>
    <div class="signal-box" id="signal-box"></div>

    <div class="card">
      <div class="card-head">
        <div class="card-title">五大策略实盘收益曲线（同起点各 100,000 元 · 含⭐双核组合 50/50 vs 五大基准）</div>
        <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap;">
          <div class="legend" id="multi-legend"></div>
          <button class="small-btn active" id="mp-btn-bench" onclick="toggleMpBench()">显示/隐藏基准</button>
        </div>
      </div>
      <div class="chart-wrap" id="paper-chart-wrap">
        <div class="tooltip" id="paper-tip"></div>
        <svg id="paper-svg" viewBox="0 0 920 310"></svg>
      </div>
    </div>

    <div class="card">
      <div class="card-head">
        <div class="card-title">当前四个交易账户持仓明细 <span style="font-size:0.75rem;font-weight:400;color:var(--muted);">（策略⑤ 双核组合 50/50 为纯加权合成曲线，无独立持仓；附 1 万元等比参考）</span></div>
        <div>
          <label style="font-size:0.8rem;color:var(--muted);margin-right:6px;">筛选策略:</label>
          <select id="mp-hold-filter" onchange="renderMpHoldings()" style="background:var(--card-2);color:var(--text);border:1px solid var(--border);border-radius:6px;padding:3px 8px;font-size:0.82rem;">
            <option value="all">全部 4 个交易账户</option>
            <option value="m1_daily">日频冠军 M1</option>
            <option value="m4_weekly">周频冠军 M4</option>
            <option value="s15_dividend">红利冠军 S15</option>
            <option value="ah_div20">高股息 Top4(双护盾)</option>
          </select>
        </div>
      </div>
      <div class="table-wrap" id="holdings-table"></div>
    </div>

    <div class="card">
      <div class="card-head">
        <div class="card-title">每次操作记录（4 个交易账户买卖明细、成交价、佣金/印花税与已实现盈亏）</div>
        <div class="filter-bar">
          <select id="mp-trade-action" onchange="mpTradePage=1;renderMpTrades()" style="background:var(--card-2);color:var(--text);border:1px solid var(--border);border-radius:6px;padding:3px 8px;font-size:0.82rem;">
            <option value="all">全部买卖</option>
            <option value="BUY">仅买入</option>
            <option value="SELL">仅卖出</option>
          </select>
          <select id="mp-trade-filter" onchange="mpTradePage=1;renderMpTrades()" style="background:var(--card-2);color:var(--text);border:1px solid var(--border);border-radius:6px;padding:3px 8px;font-size:0.82rem;">
            <option value="all">全部 4 个交易账户</option>
            <option value="m1_daily">日频冠军 M1</option>
            <option value="m4_weekly">周频冠军 M4</option>
            <option value="s15_dividend">红利冠军 S15</option>
            <option value="ah_div20">高股息 Top4(双护盾)</option>
          </select>
          <select id="mp-trade-size" onchange="mpTradePage=1;renderMpTrades()" style="background:var(--card-2);color:var(--text);border:1px solid var(--border);border-radius:6px;padding:3px 8px;font-size:0.82rem;">
            <option value="10">10 条/页</option>
            <option value="20" selected>20 条/页</option>
            <option value="50">50 条/页</option>
          </select>
        </div>
      </div>
      <div class="table-wrap" id="trades-table"></div>
      <div class="pager" id="trades-pager"></div>
    </div>

    <div class="card">
      <div class="card-head">
        <div class="card-title">每日策略判定档案（目标仓位、实际仓位、溢价差与信号理由）</div>
        <div class="filter-bar">
          <label class="chk-pill"><input type="checkbox" id="mp-dec-rebal-only" onchange="mpDecPage=1;renderMpDecisions()"> 仅看调仓日</label>
          <select id="mp-dec-filter" onchange="mpDecPage=1;renderMpDecisions()" style="background:var(--card-2);color:var(--text);border:1px solid var(--border);border-radius:6px;padding:3px 8px;font-size:0.82rem;">
            <option value="all">全部 4 个交易账户</option>
            <option value="m1_daily">日频冠军 M1</option>
            <option value="m4_weekly">周频冠军 M4</option>
            <option value="s15_dividend">红利冠军 S15</option>
            <option value="ah_div20">高股息 Top4(双护盾)</option>
          </select>
          <select id="mp-dec-size" onchange="mpDecPage=1;renderMpDecisions()" style="background:var(--card-2);color:var(--text);border:1px solid var(--border);border-radius:6px;padding:3px 8px;font-size:0.82rem;">
            <option value="10">10 条/页</option>
            <option value="20" selected>20 条/页</option>
            <option value="50">50 条/页</option>
          </select>
        </div>
      </div>
      <div class="table-wrap" id="decisions-table"></div>
      <div class="pager" id="decisions-pager"></div>
    </div>

    <div class="card">
      <div class="card-head"><div class="card-title">主流纳指 ETF 实时溢价率比价（优先选溢价最低的替代品）</div></div>
      <div class="table-wrap" id="nasdaq-peers-table"></div>
    </div>

    <div class="card">
      <div class="card-head"><div class="card-title">全部监控 ETF 最新尾盘盘面快照（含买一 / 卖一 / 溢价率）</div></div>
      <div class="table-wrap" id="snapshots-table"></div>
    </div>
  </div>

  <!-- TAB 2: PLAIN-LANGUAGE & DETAILED 5-STRATEGY GUIDE -->
  <div id="tab-guide" class="hidden">
    <div class="signal-box" style="border-left-color:#ec4899;">
      <b>先用一句话看懂这五套策略的分工：</b>
      前 4 套配有<b>独立 100,000 元模拟盘（统一自 2026-12-18 同台起步）</b>——其中 ①–③ 是 <b>ETF 场内组合</b>（1 万起等比跟单），④ 是 <b>A 股高股息 Top4/Cap2 + 双护盾（MA120 慢熊半仓 + 20 股池下行波动急杀熔断）</b>（月度调仓 + 余钱贪心凑整，含卖出万 5 印花税、除息入账与中国结算 <b>FIFO 差异化红利税</b>）；
      第 5 套 <b>⭐ 双核组合 50/50</b> 是 <b>50% 周频冠军 M4 + 50% 高股息 Top4(双护盾)</b> 的纯加权合成收益曲线（<b>无独立持仓</b>，配合 <b>60/40 偏离自动再平衡</b>，将近 8 年税后回撤压到 <b>-11.2%</b>、12.5 年压到 <b>-13.7%</b>、19 年极端股灾压到 <b>-14.7%</b>）。
    </div>

    <div class="picker-grid">
      <div class="picker-box pk-combo">
        <div class="picker-lbl">🧭 3 秒对号入座 · 稳健低回撤主力</div>
        <div class="picker-val">⭐⑤ 双核组合 50/50</div>
        <div class="picker-sub">总资金对半跟 ② M4 + ④ 高股息Top4（低相关 r=0.26）</div>
      </div>
      <div class="picker-box pk-easy">
        <div class="picker-lbl">🧭 3 秒对号入座 · 1 万元极简入门</div>
        <div class="picker-val">② 周频 M4 / ③ 红利 S15</div>
        <div class="picker-sub">场内 ETF 门槛低、一周或数天看一次最省心</div>
      </div>
      <div class="picker-box pk-div">
        <div class="picker-lbl">🧭 3 秒对号入座 · 月度蓝筹收息</div>
        <div class="picker-val">④ 高股息 Top4(双护盾)</div>
        <div class="picker-sub">3 万–5 万+ 可跟单，贪心凑整、一月才轮换一次</div>
      </div>
    </div>

    <div class="card">
      <div class="card-head">
        <div class="card-title">一、一张表看懂五大策略（定位 / 频率 / 多周期历史表现 / 当前最新持仓）</div>
        <div class="legend" style="font-size:0.76rem;">各策略均已明确标注回测起止窗口，仅供参考，不代表未来收益</div>
      </div>
      <div class="table-wrap" id="guide-overview-table"></div>
    </div>

    <div class="card">
      <div class="card-head">
        <div class="card-title">一·附：核心三强 ② M4 / ④ 高股息(双护盾) / ⑤ 双核 50/50 vs 纳指 · 多周期完整指标对比</div>
        <div class="win-tabs">
          <button type="button" class="win-btn" id="cmp-btn-8y" onclick="setCoreCmpWin('8y')">近 8 年 (2019–2026)</button>
          <button type="button" class="win-btn active" id="cmp-btn-12y" onclick="setCoreCmpWin('12y')">12.5 年真实场内 (2014–2026)</button>
          <button type="button" class="win-btn" id="cmp-btn-19y" onclick="setCoreCmpWin('19y')">19 年超长压力 (2008–2026)</button>
        </div>
      </div>
      <div class="table-wrap" id="core-compare-table"></div>
      <div class="cmp-note" id="core-compare-note"></div>
    </div>

    <div class="guide-grid" id="guide-cards"></div>

    <div class="card">
      <div class="card-head"><div class="card-title">三、日常怎么跟单与看邮件（五策略协同使用手册）</div></div>
      <div class="two-col" style="font-size:0.84rem;color:#cbd5e1;">
        <div class="guide-pc-box pro">
          <div style="font-weight:700;color:#86efac;margin-bottom:5px;">📬 什么时候会给你发邮件？（统一 1 封，不刷屏）</div>
          <ul class="guide-list">
            <li><b>ETF 发生买卖调仓</b>（M1 / M4 / S15 任一有成交）：当天立即发信，含操作前后仓位与 10万 / 1万参考金额。</li>
            <li><b>高股息 Top4 触发风控或月度信号</b>（每 20 交易日月度换股、<b>MA120 广度护盾切换</b>、<b>20股池下行波动急杀熔断切换</b>、持仓<b>超涨减半</b>、或<b>基本面排雷清仓</b>）：当天立即发信。</li>
            <li><b>双核 50/50 仓位失衡预警（55/45 温和提示 + 60/40 硬预警）</b>：当 ② M4 与 ④ 高股息配比处于 <b>55/45～60/40</b> 区间时，随周五周报或调仓邮件在正文最顶部顺带提示「接近 60/40，如有新资金可优先补弱腿」（不改标题、不额外发信）；突破 <b>60/40（±10%）</b>时邮件标题头与顶部横幅自动告警并建议调回 50/50（12.5 年实测仅触发 2 次）。</li>
            <li><b>每周五存活心跳</b>：即使本周没任何交易，周五也会发一封周报确认系统正常运行、汇总五策略（含双核 50/50 合成曲线）最新收益。</li>
            <li><b>系统异常报警</b>：若脚本出现未预期报错，发送红色异常邮件提醒查看 GitHub Actions 日志。</li>
          </ul>
        </div>
        <div class="guide-pc-box con">
          <div style="font-weight:700;color:#fcd34d;margin-bottom:5px;">⏱️ 收到邮件怎么下单？延迟怎么办？</div>
          <ul class="guide-list">
            <li><b>绿色横幅（15:00 前收到）</b>：尾盘准时信号，15:00 收盘前按接近买一 / 卖一限价单挂单即可。</li>
            <li><b>红色横幅（15:00 后收到，GitHub 定时偶发延迟）</b>：不要急！下一交易日 <b>09:30 开盘集合竞价或开盘后 5 分钟内</b>补单，切勿盘中追高。</li>
            <li><b>资金门槛提醒</b>：3 套 ETF 策略 100 份门槛低（<b>1 万元即可等比跟单</b>）；第 4 套精简为 <b>Top4 + 余钱贪心凑整</b> 后 <b>3 万–5 万元即可完整跟单</b>（10 万更平滑），个股持股未满 1 年需按梯度缴纳红利税。</li>
            <li><b>多源容灾 + 故障隔离</b>：高股息策略已接入 <b>ChinaMoney / 新浪 / Yahoo / 东财 F10</b> 多级备用接口 + 缓存兜底，并与前 3 套 ETF 完全隔离。</li>
          </ul>
        </div>
      </div>
    </div>
  </div>

  <!-- TAB 3: AH / A-SHARE HIGH-DIVIDEND TOP4 + DUAL SHIELD -->
  <div id="tab-ah" class="hidden">
    <div class="kpi-grid" id="ah-kpis"></div>
    <div class="signal-box" id="ah-summary-box" style="border-left-color:#f59e0b;">加载中...</div>

    <div class="card">
      <div class="card-head">
        <div class="card-title">一、A股高股息 20 龙头完整排位表（Top4 / Buf7 / Cap2 + 双护盾（MA120 广度半仓 + 20股池急杀熔断） · 月度20交易日）</div>
        <a href="ah_signals.html" class="small-btn" style="text-decoration:none;">打开独立简版页面 ↗</a>
      </div>
      <div class="table-wrap" id="ah-signals-table"></div>
    </div>

    <div class="card">
      <div class="card-head"><div class="card-title">二、严格因果回测（2019–2026，5组起始日偏移平均 · 真实含息与保守 hfq 双口径透明度）</div></div>
      <div class="table-wrap" id="ah-perf-table"></div>
      <div id="ah-years-wrap" style="margin-top:14px;"></div>
      <div id="ah-offset-box" style="margin-top:10px;padding:8px 12px;background:var(--card-2);border-radius:6px;font-size:0.8rem;color:#cbd5e1;"></div>
    </div>

    <div class="two-col">
      <div class="card">
        <div class="card-head"><div class="card-title">三、消融 + ±20% 参数扰动 + 双倍成本(30bps)压力测试</div></div>
        <div class="table-wrap" id="ah-stress-table"></div>
      </div>
      <div class="card">
        <div class="card-head"><div class="card-title">四、留一行业（Leave-One-Sector-Out）泛化审计</div></div>
        <div class="table-wrap" id="ah-jk-table"></div>
      </div>
    </div>

    <div class="card">
      <div class="card-head"><div class="card-title">说明：为什么没有纳入港股（及客观局限提示）</div></div>
      <div style="font-size:0.83rem;color:#cbd5e1;line-height:1.65;">
        • 按前期实测与需求，本模型已聚焦<b>纯 A 股 7 大行业 20 只高股息龙头</b>（电力公用 / 银行 / 煤炭 / 油气 / 通信 / 交运收租 / 消费家电），剔除了中小盘纺服/中药里容易出现一次性特殊分红“高息陷阱”的标的。<br/>
        • <b>客观风险边界</b>：本策略为<b>高仓位 A 股权益策略</b>，极端熊市仍可能出现 -15%~-17% 左右回撤；历史 20 龙头池天然带有一定龙头幸存者红利，实盘预期建议参考“相对中证红利全收益指数 (H00922) 稳步创造 <b>+4%~+6% 年化超额</b>”，而非直接外推绝对回测年化。
      </div>
    </div>
  </div>

  <!-- TAB 4: BACKTEST -->
  <div id="tab-backtest" class="hidden">
    <div class="signal-box" id="winner-box"></div>

    <div class="card">
      <div class="card-head">
        <div class="card-title">2017–2026 多策略与安全底座净值对比（训练集 / 验证集 / 样本外OOS）</div>
        <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap;">
          <div class="legend">
            <span><i class="legend-dot" style="background:#3b82f6"></i>V1 经典</span>
            <span><i class="legend-dot" style="background:#22c55e"></i>V3 多因子</span>
            <span><i class="legend-dot" style="background:#f59e0b"></i>V4 RSRS</span>
            <span><i class="legend-dot" style="background:#ec4899"></i>V6-511880(银华日利)</span>
            <span><i class="legend-dot" style="background:#06b6d4"></i>V6-511360(短融)</span>
            <span><i class="legend-dot" style="background:#14b8a6"></i>V7-511360</span>
            <span><i class="legend-dot" style="background:#94a3b8"></i>沪深300</span>
            <span><i class="legend-dot" style="background:#8b5cf6"></i>纳斯达克(IXIC)</span>
          </div>
          <button class="small-btn active" id="btn-linear" onclick="setBtScale(false)">线性坐标</button>
          <button class="small-btn" id="btn-log" onclick="setBtScale(true)">对数坐标</button>
        </div>
      </div>
      <div class="chart-wrap" id="bt-chart-wrap">
        <div class="tooltip" id="bt-tip"></div>
        <svg id="bt-svg" viewBox="0 0 920 350"></svg>
      </div>
    </div>

    <div class="card">
      <div class="card-head">
        <div class="card-title">🧭 当前多资产最优策略历史持仓结构（含城投债与现金，总计100%）</div>
        <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap;">
          <div class="legend" id="v4-hold-legend"></div>
          <button class="small-btn active" id="v4-mode-macro" onclick="setV4HoldMode('macro')">月度大类堆叠</button>
          <button class="small-btn" id="v4-mode-lane" onclick="setV4HoldMode('lane')">分标的泳道图</button>
        </div>
      </div>
      <div class="chart-wrap" id="v4-hold-wrap">
        <div class="tooltip" id="v4-hold-tip"></div>
        <canvas id="v4-hold-canvas" style="width:100%;height:290px;display:block;touch-action:pan-y;"></canvas>
      </div>
    </div>

    <div class="card">
      <div class="card-head"><div class="card-title">📅 V4 按年度平均持仓与现金占比统计（2017–2026）</div></div>
      <div class="table-wrap" id="v4-yearly-table"></div>
    </div>

    <div class="card">
      <div class="card-head"><div class="card-title">V1–V5 竞技排行榜与样本外/次日开盘压力测试</div></div>
      <div class="table-wrap" id="bt-metrics-table"></div>
    </div>

    <div class="two-col">
      <div class="card">
        <div class="card-head"><div class="card-title">纳指 ETF (513100) 历年真实溢价率(%)</div></div>
        <div class="table-wrap" id="nasdaq-year-table"></div>
      </div>
      <div class="card">
        <div class="card-head"><div class="card-title">QDII 溢价风控阈值敏感性对比</div></div>
        <div class="table-wrap" id="qdii-sens-table"></div>
      </div>
    </div>

    <div class="card">
      <div class="card-head"><div class="card-title">当前锁定最优参数（configs/best_strategy.json）</div></div>
      <pre id="params-pre" style="font-size:0.82rem;color:#cbd5e1;overflow-x:auto;"></pre>
    </div>
  </div>

  <!-- TAB 3: CSI DIVIDEND 9-PARADIGM ARENA VS V4 -->
  <div id="tab-dividend" class="hidden">
    <div class="signal-box" id="div-summary-box">加载中...</div>

    <div class="card">
      <div class="card-head">
        <div class="card-title">2014–2026 中证红利全收益 (H00922) 最优策略 vs 静态持有 S0 vs 双基准</div>
        <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap;">
          <div class="legend" id="csi-nav-legend"></div>
          <button class="small-btn active" id="div-btn-linear" onclick="setDivScale(false)">线性坐标</button>
          <button class="small-btn" id="div-btn-log" onclick="setDivScale(true)">对数坐标</button>
        </div>
      </div>
      <div class="chart-wrap" id="div-chart-wrap">
        <div class="tooltip" id="div-tip"></div>
        <svg id="div-svg" viewBox="0 0 920 330"></svg>
      </div>
    </div>

    <div class="card">
      <div class="card-head">
        <div class="card-title">🧭 中证红利最优策略月度仓位结构（持有 H00922 vs 现金 Cash，总计100%）</div>
        <div class="legend" id="d4-hold-legend"></div>
      </div>
      <div class="chart-wrap" id="d4-hold-wrap">
        <div class="tooltip" id="d4-hold-tip"></div>
        <canvas id="d4-hold-canvas" style="width:100%;height:240px;display:block;touch-action:pan-y;"></canvas>
      </div>
    </div>

    <div class="card">
      <div class="card-head"><div class="card-title">📅 中证红利最优策略按年度仓位与现金占比统计（2014–2026）</div></div>
      <div class="table-wrap" id="d4-yearly-table"></div>
    </div>

    <div class="card">
      <div class="card-head"><div class="card-title">中证红利 16 大发散+高胜率策略（S0–S16）及基准 12.5年与 OOS 绩效榜</div></div>
      <div class="table-wrap" id="div-metrics-table"></div>
    </div>

    <div class="card">
      <div class="card-head"><div class="card-title">⚔️ 与多资产最优 V4 同区间公平对比（2017-06 ~ 2026-12）</div></div>
      <div class="table-wrap" id="csi-v4-table"></div>
    </div>

    <div class="card">
      <div class="card-head"><div class="card-title">中证红利最优策略锁定参数（configs/best_csi_dividend.json）</div></div>
      <pre id="div-params-pre" style="font-size:0.82rem;color:#cbd5e1;overflow-x:auto;"></pre>
    </div>
  </div>

  <!-- TAB 4: ALL-WEATHER DUAL-CADENCE ARENA -->
  <div id="tab-allweather" class="hidden">
    <div class="kpi-grid" id="aw-kpis"></div>
    <div class="signal-box" id="aw-summary-box">加载中...</div>

    <div class="card">
      <div class="card-head">
        <div class="card-title">🌐 全天候双频冠军净值曲线 vs V6_511360 / 纳指IXIC / 513100 / 沪深300（对数坐标）</div>
        <div class="legend" id="aw-nav-legend"></div>
      </div>
      <div class="chart-wrap">
        <svg id="aw-svg" viewBox="0 0 920 330"></svg>
      </div>
    </div>

    <div class="card">
      <div class="card-head"><div class="card-title">⚔️ 牛熊五阶段收益 / 回撤对比（熊市抗跌 + 牛市进攻 + 盲测OOS）</div></div>
      <div class="table-wrap" id="aw-regime-table"></div>
    </div>

    <div class="card">
      <div class="card-head"><div class="card-title">📅 日频尾盘赛道 (M1–M5) — 含 35% 延迟执行压力测试</div></div>
      <div class="table-wrap" id="aw-daily-table"></div>
    </div>

    <div class="card">
      <div class="card-head"><div class="card-title">🗓️ 周频赛道 (一周操作一次, M1–M5) — 含 35% 延迟执行压力测试</div></div>
      <div class="table-wrap" id="aw-weekly-table"></div>
    </div>

    <div class="card">
      <div class="card-head"><div class="card-title">双频冠军锁定参数（configs/best_all_weather.json）</div></div>
      <pre id="aw-params-pre" style="font-size:0.82rem;color:#cbd5e1;overflow-x:auto;"></pre>
    </div>
  </div>
</div>

<script>
const DATA = __DASHBOARD_DATA__;
let btLogScale = false;
let divLogScale = false;
let v4HoldMode = "macro";

function fmtPct(v, digits = 2) {
  if (v === null || v === undefined || isNaN(v)) return "-";
  const p = v * 100;
  return (p >= 0 ? "+" : "") + p.toFixed(digits) + "%";
}
function clsColor(v) { return v > 0 ? "pos" : (v < 0 ? "neg" : ""); }
function fmtRec(m) {
  if (!m || m.max_dd_recovery_days === undefined) return "-";
  const r = Number(m.max_dd_recovery_days);
  if (r === 0) return "0天";
  if (m.max_dd_recovered && r > 0) return r + "天";
  return `未收回(已${m.max_dd_elapsed_days || 0}天)`;
}
function fmtOpFreq(m) {
  if (!m || m.op_count === undefined) return "-";
  if (Number(m.op_count) <= 0) return "不操作";
  return Number(m.avg_days_per_op || 0).toFixed(1) + "天";
}

function switchTab(tab, btn) {
  document.querySelectorAll(".tab-btn").forEach(b => b.classList.remove("active"));
  const targetBtn = btn || document.querySelector(`.tab-btn[data-tab="${tab}"]`);
  if (targetBtn) targetBtn.classList.add("active");
  ["paper", "guide", "ah", "backtest", "dividend", "allweather"].forEach(t => {
    const el = document.getElementById("tab-" + t);
    if (el) el.classList.toggle("hidden", tab !== t);
  });
  if (tab === "guide") renderGuideSection();
  if (tab === "ah") renderAhSection();
  if (tab === "backtest") renderV4Holdings();
  if (tab === "dividend") renderD4Holdings();
  if (tab === "allweather") renderAllWeatherSection();
}

function setDivScale(isLog) {
  divLogScale = isLog;
  document.getElementById("div-btn-linear").classList.toggle("active", !isLog);
  document.getElementById("div-btn-log").classList.toggle("active", isLog);
  renderDividendChart();
}

function setBtScale(isLog) {
  btLogScale = isLog;
  document.getElementById("btn-linear").classList.toggle("active", !isLog);
  document.getElementById("btn-log").classList.toggle("active", isLog);
  renderBacktestChart();
}

function setV4HoldMode(mode) {
  v4HoldMode = mode;
  document.getElementById("v4-mode-macro").classList.toggle("active", mode === "macro");
  document.getElementById("v4-mode-lane").classList.toggle("active", mode === "lane");
  renderV4Holdings();
}

let showMpBench = true;
function toggleMpBench() {
  showMpBench = !showMpBench;
  document.getElementById("mp-btn-bench").classList.toggle("active", showMpBench);
  renderMpChart();
}

function renderHeaderAndKpis() {
  const mp = DATA.multi_paper;
  const ah = (DATA.ah_monthly && DATA.ah_monthly.state) ? DATA.ah_monthly.state : {};
  const ahSigs = ah.signals || [];
  const ahTop = ahSigs.filter(s => Number(s.target_weight || 0) >= 0.01);
  if (!mp || !mp.strategies) return;
  document.getElementById("sub-meta").textContent =
    `五大策略同台追踪 (4×10万元独立交易账户 + ⭐第5策略 50/50 合成曲线，统一自 ${mp.start_date || "待启动"} 起步) | 最新日期: ${mp.last_run_date || "待运行"} | 看板更新: ${DATA.updated_at_bjt} BJT`;
  document.getElementById("regime-badge").innerHTML = `<span class="badge badge-base">4账户实盘记账 + 双核50/50合成 · 统一 SMTP 邮件推送</span>`;

  const eqLast = (mp.equity_curve && mp.equity_curve.length > 0) ? mp.equity_curve[mp.equity_curve.length - 1] : null;
  const stratColors = {
    m1_daily: "#ef4444",
    m4_weekly: "#0ea5e9",
    s15_dividend: "#10b981",
    ah_div20: "#f59e0b",
  };
  const ahAvgDy = ahTop.length > 0 ? (ahTop.reduce((acc, x) => acc + Number(x.dy_pct || 0), 0) / ahTop.length) : 0;
  const bPct = ah.breadth_pct !== undefined ? `${Number(ah.breadth_pct).toFixed(0)}%` : "-";
  const shTxt = ah.dvol_breaker_active ? "🚨急杀熔断0%" : (ah.shield_active ? "🛡️护盾半仓" : "🟢满仓");
  const dvolTxt = ah.pool_dvol20_pct !== undefined ? `${Number(ah.pool_dvol20_pct).toFixed(1)}%` : "-";
  const kpis = mp.strategies.map(s => {
    const a = mp.accounts[s.id] || { equity: 100000, cum_ret: 0, dd: 0, cash: 100000, regime: "CASH", positions: [] };
    const dRet = eqLast ? Number(eqLast[s.id + "_daily_ret"] || 0) : 0;
    let topH = "";
    if (s.id === "ah_div20") {
      const cnt = (a.positions || []).length;
      const top3 = (a.positions || []).slice().sort((x, y) => y.weight_pct - x.weight_pct).slice(0, 3)
        .map(p => `${p.name} ${p.weight_pct.toFixed(0)}%`).join(" / ");
      topH = `持仓${cnt}只(${top3}${cnt > 3 ? "…" : ""})<br/>Top${ahTop.length}息 ${ahAvgDy.toFixed(2)}% · 广度 ${bPct} · 下行波动 ${dvolTxt}(${shTxt}) · 距调仓 ${ah.days_to_next_rebal ?? "-"}天`;
    } else {
      topH = "持仓: " + ((a.positions || []).map(p => `${p.name}(${p.code.slice(2)}) ${p.weight_pct.toFixed(0)}%`).join(" + ") || "100% 现金");
    }
    const sc = stratColors[s.id] || "#3b82f6";
    return {
      label: `<span class="s-dot" style="background:${sc}"></span>${s.name}`,
      val: `${Number(a.equity).toFixed(0)} 元`,
      sub: `累计 <span class="${clsColor(Number(a.cum_ret || 0))}">${fmtPct(a.cum_ret)}</span> | 今日 <span class="${clsColor(dRet)}">${fmtPct(dRet)}</span> | 回撤 ${(Number(a.dd)*100).toFixed(2)}%<br/>${topH}`,
      cls: clsColor(Number(a.cum_ret || 0)),
      accent: `border-top:3px solid ${sc};`,
    };
  });

  // 5th KPI card: Combo 50/50 pure weighted composite curve (no separate holdings)
  const cSpec = mp.combo_spec || { name: "双核组合 50/50", formula: "50% 周频冠军M4 + 50% 高股息Top4(双护盾)" };
  const cEq = eqLast ? Number(eqLast.combo_m4_ah_equity || 100000) : 100000;
  const cCum = eqLast ? Number(eqLast.combo_m4_ah_cum_ret || 0) : 0;
  const cDay = eqLast ? Number(eqLast.combo_m4_ah_daily_ret || 0) : 0;
  const cDd = eqLast ? Number(eqLast.combo_m4_ah_dd || 0) : 0;
  const cState = mp.combo_state || {};
  const m4Eq = Number(((mp.accounts || {}).m4_weekly || {}).equity || 100000);
  const ahEq = Number(((mp.accounts || {}).ah_div20 || {}).equity || 100000);
  const m4Leg = (cState.leg_m4 !== undefined) ? Number(cState.leg_m4) : 0.5 * m4Eq;
  const ahLeg = (cState.leg_ah !== undefined) ? Number(cState.leg_ah) : 0.5 * ahEq;
  const totEq = m4Leg + ahLeg;
  const wM4 = totEq > 0 ? (m4Leg / totEq * 100) : 50;
  const wAh = 100 - wM4;
  const isImb = Math.abs(wM4 - 50) >= 10;
  const isNearImb = !isImb && Math.abs(wM4 - 50) >= 5;
  const rebalToday = Boolean(eqLast && cState.last_rebal_date && cState.last_rebal_date === eqLast.date);
  const heavyName = wM4 >= 50 ? "②M4" : "④高股息";
  const lightName = wM4 >= 50 ? "④高股息" : "②M4";
  const driftPct = Math.abs(wM4 - 50).toFixed(1);
  const balTxt = rebalToday
    ? `<span style="color:#fbbf24;font-weight:700;">⚖️ 今日触发60/40再平衡 (${cState.last_rebal_ratio || ""} → 50/50)</span>`
    : (isImb
      ? `<span style="color:#fbbf24;font-weight:700;">⚖️ 仓位失衡 M4 ${wM4.toFixed(1)}% / 高股息 ${wAh.toFixed(1)}%（建议调回50/50）</span>`
      : (isNearImb
        ? `<span style="color:#fcd34d;font-weight:600;">💡 M4 ${wM4.toFixed(1)}% / 高股息 ${wAh.toFixed(1)}%（接近60/40，新资金优先补${lightName}）</span>`
        : `配比 M4 ${wM4.toFixed(1)}% / 高股息 ${wAh.toFixed(1)}% (🟢平衡 · 55/45提示·60/40预警)`));
  kpis.push({
    label: `⭐ ${cSpec.name}`,
    val: `${cEq.toFixed(0)} 元`,
    sub: `累计 <span class="${clsColor(cCum)}">${fmtPct(cCum)}</span> | 今日 <span class="${clsColor(cDay)}">${fmtPct(cDay)}</span> | 回撤 ${(cDd*100).toFixed(2)}%<br/>${balTxt}`,
    cls: clsColor(cCum),
    accent: (isImb || rebalToday)
      ? "border-top:3px solid #f59e0b;background:linear-gradient(180deg, rgba(245,158,11,0.12) 0%, var(--card) 55%);"
      : "border-top:3px solid #ec4899;background:linear-gradient(180deg, rgba(236,72,153,0.08) 0%, var(--card) 55%);",
  });

  document.getElementById("paper-kpis").innerHTML = kpis.map(k => `
    <div class="card" style="margin-bottom:0;${k.accent}">
      <div class="kpi-label">${k.label}</div>
      <div class="kpi-val ${k.cls}" style="font-size:1.2rem">${k.val}</div>
      <div class="kpi-sub">${k.sub}</div>
    </div>
  `).join("");

  if (eqLast) {
    const imbBanner = rebalToday
      ? `<span style="display:inline-block;margin-right:8px;padding:1px 6px;border-radius:4px;background:rgba(245,158,11,0.2);border:1px solid #f59e0b;color:#fcd34d;font-weight:700;">⚖️ 今日触发60/40再平衡 (${cState.last_rebal_ratio || ""} → 50/50)</span>`
      : (isImb
        ? `<span style="display:inline-block;margin-right:8px;padding:1px 6px;border-radius:4px;background:rgba(245,158,11,0.2);border:1px solid #f59e0b;color:#fcd34d;font-weight:700;">⚖️ 双核仓位失衡(${wM4.toFixed(1)}/${wAh.toFixed(1)})：建议将 ${heavyName} 约 ${driftPct}% 总资金移向 ${lightName}</span>`
        : (isNearImb
          ? `<span style="display:inline-block;margin-right:8px;padding:1px 6px;border-radius:4px;background:rgba(245,158,11,0.14);border:1px solid rgba(245,158,11,0.6);color:#fde68a;font-weight:600;">💡 双核接近60/40(${wM4.toFixed(1)}/${wAh.toFixed(1)})：如有新资金可优先补${lightName}</span>`
          : ""));
    document.getElementById("signal-box").innerHTML =
      imbBanner +
      `<b>基准对比 (${eqLast.date}, 初始100,000元):</b> ` +
      `纳指ETF 513100 = <b>${Number(eqLast.bench_513100||100000).toFixed(0)}</b> | ` +
      `标普500 513500 = <b>${Number(eqLast.bench_513500||100000).toFixed(0)}</b> | ` +
      `中证红利 515180 = <b>${Number(eqLast.bench_515180||100000).toFixed(0)}</b> | ` +
      `沪深300 = <b>${Number(eqLast.bench_510300||100000).toFixed(0)}</b> | ` +
      `纳指IXIC = <b>${Number(eqLast.bench_ixic||100000).toFixed(0)}</b>` +
      ` &nbsp;|&nbsp; <a href="javascript:void(0)" onclick="switchTab('guide')" style="color:#60a5fa;text-decoration:none;font-weight:600;">📖 看五大策略白话详解 →</a>` +
      ` &nbsp;|&nbsp; <a href="javascript:void(0)" onclick="switchTab('ah')" style="color:#fbbf24;text-decoration:none;font-weight:600;">🌏 看高股息Top4与双护盾 →</a>`;
  } else {
    document.getElementById("signal-box").innerHTML = `等待首个交易日 14:45 BJT 实盘数据记录。`;
  }
}

function drawSvgChart(svgEl, tipEl, wrapEl, cfg) {
  const { dates, series, regions, yFmt, height = 300 } = cfg;
  const W = 920, H = height, pad = { l: 64, r: 38, t: 18, b: 32 };
  svgEl.setAttribute("viewBox", `0 0 ${W} ${H}`);

  if (!dates || dates.length === 0) {
    svgEl.innerHTML = `<text x="${W/2}" y="${H/2}" fill="#8ea0bf" text-anchor="middle" font-size="14">暂无数据</text>`;
    return;
  }

  let allVals = [];
  series.forEach(s => s.values.forEach(v => { if (v !== null && !isNaN(v)) allVals.push(s.transform ? s.transform(v) : v); }));
  let minY = Math.min(...allVals);
  let maxY = Math.max(...allVals);
  if (Math.abs(maxY - minY) < 1e-6) { minY -= 0.05 * Math.abs(minY || 1); maxY += 0.05 * Math.abs(maxY || 1); }
  const marginY = (maxY - minY) * 0.08;
  minY -= marginY; maxY += marginY;

  const plotW = W - pad.l - pad.r;
  const plotH = H - pad.t - pad.b;
  const xAt = (i) => dates.length === 1 ? pad.l + plotW / 2 : pad.l + (i / (dates.length - 1)) * plotW;
  const yAt = (rawVal) => {
    const v = cfg.transform ? cfg.transform(rawVal) : rawVal;
    return pad.t + (1 - (v - minY) / (maxY - minY)) * plotH;
  };

  let html = "";
  if (regions) {
    regions.forEach(rg => {
      const i0 = dates.findIndex(d => d >= rg.start);
      let i1 = -1;
      for (let k = dates.length - 1; k >= 0; k--) { if (dates[k] <= rg.end) { i1 = k; break; } }
      if (i0 >= 0 && i1 >= i0) {
        const x0 = xAt(i0), x1 = xAt(i1);
        html += `<rect x="${x0}" y="${pad.t}" width="${Math.max(1, x1-x0)}" height="${plotH}" fill="${rg.color}" />`;
        html += `<text x="${(x0+x1)/2}" y="${pad.t+14}" fill="#8ea0bf" font-size="11" text-anchor="middle">${rg.label}</text>`;
      }
    });
  }

  for (let g = 0; g <= 4; g++) {
    const ty = pad.t + (g / 4) * plotH;
    const valNorm = maxY - (g / 4) * (maxY - minY);
    const dispVal = cfg.invTransform ? cfg.invTransform(valNorm) : valNorm;
    html += `<line x1="${pad.l}" y1="${ty}" x2="${W-pad.r}" y2="${ty}" stroke="#25324d" stroke-dasharray="3,3" />`;
    html += `<text x="${pad.l-8}" y="${ty+4}" fill="#8ea0bf" font-size="11" text-anchor="end">${yFmt(dispVal)}</text>`;
  }

  const xTicks = dates.length === 1 ? [0] : [0, Math.floor((dates.length-1)*0.33), Math.floor((dates.length-1)*0.66), dates.length-1];
  [...new Set(xTicks)].forEach(idx => {
    html += `<text x="${xAt(idx)}" y="${H-8}" fill="#8ea0bf" font-size="11" text-anchor="middle">${dates[idx]}</text>`;
  });

  series.forEach(s => {
    if (dates.length === 1) {
      html += `<circle cx="${xAt(0)}" cy="${yAt(s.values[0])}" r="5" fill="${s.color}" />`;
    } else {
      const pts = s.values.map((v, i) => `${xAt(i).toFixed(1)},${yAt(v).toFixed(1)}`).join(" ");
      const dashAttr = s.dash ? `stroke-dasharray="${s.dash}"` : "";
      html += `<polyline fill="none" stroke="${s.color}" stroke-width="${s.width || 2}" ${dashAttr} points="${pts}" />`;
    }
  });

  html += `<line id="${svgEl.id}-xhair" x1="0" y1="${pad.t}" x2="0" y2="${H-pad.b}" stroke="#64748b" stroke-dasharray="4,3" visibility="hidden" />`;
  svgEl.innerHTML = html;

  const xhair = document.getElementById(`${svgEl.id}-xhair`);
  const onMove = (clientX) => {
    const rect = svgEl.getBoundingClientRect();
    const relX = ((clientX - rect.left) / rect.width) * W;
    let idx = dates.length === 1 ? 0 : Math.round(((relX - pad.l) / plotW) * (dates.length - 1));
    idx = Math.max(0, Math.min(dates.length - 1, idx));
    const cx = xAt(idx);
    xhair.setAttribute("x1", cx); xhair.setAttribute("x2", cx); xhair.setAttribute("visibility", "visible");

    let rows = `<div><b>${dates[idx]}</b></div>`;
    series.forEach(s => {
      rows += `<div style="color:${s.color}">${s.name}: ${yFmt(s.values[idx])}</div>`;
    });
    if (cfg.extraTip) rows += cfg.extraTip(idx);
    tipEl.innerHTML = rows;
    tipEl.style.display = "block";
    const px = ((cx / W) * rect.width);
    tipEl.style.left = (px > rect.width * 0.65 ? Math.max(8, px - 190) : px + 12) + "px";
    tipEl.style.top = "14px";
  };

  svgEl.onmousemove = (e) => onMove(e.clientX);
  svgEl.ontouchmove = (e) => { if (e.touches[0]) onMove(e.touches[0].clientX); };
  svgEl.onmouseleave = () => { xhair.setAttribute("visibility", "hidden"); tipEl.style.display = "none"; };
}

function renderMpChart() {
  const mp = DATA.multi_paper;
  const rows = (mp && mp.equity_curve) ? mp.equity_curve : [];
  const dates = rows.map(r => r.date);
  const stratSeries = [
    { name: "日频 M1", color: "#ef4444", width: 2.2, values: rows.map(r => Number(r.m1_daily_equity)) },
    { name: "周频 M4", color: "#0ea5e9", width: 2.2, values: rows.map(r => Number(r.m4_weekly_equity)) },
    { name: "红利 S15", color: "#10b981", width: 2.1, values: rows.map(r => Number(r.s15_dividend_equity)) },
    { name: "高股息Top4(护盾)", color: "#f59e0b", width: 2.2, values: rows.map(r => Number(r.ah_div20_equity || 100000)) },
    { name: "⭐双核 50/50", color: "#ec4899", width: 2.8, values: rows.map(r => Number(r.combo_m4_ah_equity || 100000)) },
  ];
  const benchSeries = showMpBench ? [
    { name: "纳指ETF(513100)", color: "#8b5cf6", width: 1.6, dash: "3,2", values: rows.map(r => Number(r.bench_513100)) },
    { name: "标普500(513500)", color: "#3b82f6", width: 1.4, dash: "4,3", values: rows.map(r => Number(r.bench_513500)) },
    { name: "红利ETF(515180)", color: "#22c55e", width: 1.3, dash: "2,2", values: rows.map(r => Number(r.bench_515180)) },
    { name: "沪深300(510300)", color: "#94a3b8", width: 1.3, dash: "5,4", values: rows.map(r => Number(r.bench_510300)) },
    { name: "纳指IXIC", color: "#c084fc", width: 1.3, dash: "6,3", values: rows.map(r => Number(r.bench_ixic)) },
  ] : [];
  const allSeries = stratSeries.concat(benchSeries);
  document.getElementById("multi-legend").innerHTML = allSeries.map(s =>
    `<span><i class="legend-dot" style="background:${s.color}"></i>${s.name}</span>`
  ).join("");
  drawSvgChart(
    document.getElementById("paper-svg"),
    document.getElementById("paper-tip"),
    document.getElementById("paper-chart-wrap"),
    { dates, series: allSeries, yFmt: v => Number(v).toFixed(0), height: 310 }
  );
  // Show crisp point markers on early days (<= 5 trading days)
  if (dates.length >= 1 && dates.length <= 5) {
    const svg = document.getElementById("paper-svg");
    const note = document.createElementNS("http://www.w3.org/2000/svg", "text");
    note.setAttribute("x", "460"); note.setAttribute("y", "26");
    note.setAttribute("text-anchor", "middle"); note.setAttribute("fill", "#94a3b8"); note.setAttribute("font-size", "11");
    note.textContent = `已记录 ${dates.length} 个交易日（起点 100,000 元），后续每个交易日自动向右延伸`;
    svg.appendChild(note);
  }
}

function renderMpHoldings() {
  const mp = DATA.multi_paper;
  const filt = document.getElementById("mp-hold-filter").value;
  if (!mp || !mp.accounts) return;
  const sids = filt === "all" ? mp.strategies.map(s => s.id) : [filt];
  const sCol = { m1_daily: "#ef4444", m4_weekly: "#0ea5e9", s15_dividend: "#10b981", ah_div20: "#f59e0b" };
  let rows = [];
  sids.forEach((sid, gIdx) => {
    const a = mp.accounts[sid];
    if (!a) return;
    const dot = `<span class="s-dot" style="background:${sCol[sid] || '#3b82f6'}"></span>`;
    const gCls = gIdx > 0 ? "grp-top" : "";
    if (!a.positions || a.positions.length === 0) {
      rows.push(`<tr class="${gCls}"><td><b>${dot}${a.name}</b></td><td>CASH</td><td>纯现金</td><td class="num">-</td><td class="num">-</td><td class="num">-</td><td class="num">${a.cash.toFixed(2)}</td><td class="num">100.0%</td><td class="num">10000.00</td><td class="num">-</td></tr>`);
    } else {
      a.positions.forEach((h, pIdx) => {
        rows.push(`<tr class="${pIdx === 0 ? gCls : ''}">
          <td>${pIdx === 0 ? `<b>${dot}${a.name}</b>` : `<span style="color:var(--muted);padding-left:14px;">${a.name}</span>`}</td><td>${h.code}</td><td>${h.name}</td><td class="num">${h.shares}</td>
          <td class="num">${h.avg_cost.toFixed(4)}</td><td class="num">${h.price.toFixed(4)}</td>
          <td class="num">${h.market_value.toFixed(2)}</td><td class="num">${h.weight_pct.toFixed(1)}%</td>
          <td class="num">${h.ref_10k_rmb.toFixed(0)}</td>
          <td class="num ${clsColor(h.pnl)}">${h.pnl >= 0 ? "+" : ""}${h.pnl.toFixed(2)} (${h.pnl_pct >= 0 ? "+" : ""}${h.pnl_pct.toFixed(2)}%)</td>
        </tr>`);
      });
      if (a.cash >= 100) {
        const cw = a.equity > 0 ? a.cash / a.equity * 100 : 0;
        rows.push(`<tr style="color:var(--muted)"><td><span style="padding-left:14px;">${a.name}</span></td><td>CASH</td><td>可用现金</td><td class="num">-</td><td class="num">-</td><td class="num">-</td><td class="num">${a.cash.toFixed(2)}</td><td class="num">${cw.toFixed(1)}%</td><td class="num">${(a.cash/10).toFixed(0)}</td><td class="num">-</td></tr>`);
      }
    }
  });
  document.getElementById("holdings-table").innerHTML = `<table>
    <thead><tr><th>策略</th><th>代码</th><th>名称</th><th class="num">持有股数</th><th class="num">成本价</th><th class="num">现价</th><th class="num">市值(元)</th><th class="num">权重</th><th class="num">1万元参考(元)</th><th class="num">浮动盈亏</th></tr></thead>
    <tbody>${rows.join("")}</tbody></table>`;
}

let mpTradePage = 1;
let mpDecPage = 1;

function setMpTradePage(p) { mpTradePage = p; renderMpTrades(); }
function setMpDecPage(p) { mpDecPage = p; renderMpDecisions(); }

function renderPager(elId, totalItems, page, pageSize, setPageFnName) {
  const el = document.getElementById(elId);
  if (!el) return;
  if (totalItems <= 0) { el.innerHTML = ""; return; }
  const totalPages = Math.max(1, Math.ceil(totalItems / pageSize));
  const cur = Math.min(Math.max(1, page), totalPages);
  const start = (cur - 1) * pageSize;
  const end = Math.min(totalItems, start + pageSize);
  el.innerHTML = `
    <div>共 <b>${totalItems}</b> 条 · 第 ${start + 1}–${end} 条（第 <b>${cur}</b> / ${totalPages} 页）</div>
    <div class="pager-btns">
      <button type="button" class="pg-btn" ${cur <= 1 ? "disabled" : ""} onclick="${setPageFnName}(1)">首页</button>
      <button type="button" class="pg-btn" ${cur <= 1 ? "disabled" : ""} onclick="${setPageFnName}(${cur - 1})">上一页</button>
      <button type="button" class="pg-btn" ${cur >= totalPages ? "disabled" : ""} onclick="${setPageFnName}(${cur + 1})">下一页</button>
      <button type="button" class="pg-btn" ${cur >= totalPages ? "disabled" : ""} onclick="${setPageFnName}(${totalPages})">末页</button>
    </div>`;
}

function renderMpTrades() {
  const mp = DATA.multi_paper;
  const filt = document.getElementById("mp-trade-filter").value;
  const actFilt = (document.getElementById("mp-trade-action") || {}).value || "all";
  const pageSize = Number((document.getElementById("mp-trade-size") || {}).value || 20);
  const list = (mp && mp.trades ? mp.trades : []).filter(t =>
    (filt === "all" || t.strategy === filt) && (actFilt === "all" || t.action === actFilt)
  );
  if (list.length === 0) {
    document.getElementById("trades-table").innerHTML = `<div class="empty-msg">暂无成交记录</div>`;
    renderPager("trades-pager", 0, 1, pageSize, "setMpTradePage");
    return;
  }
  const totalPages = Math.max(1, Math.ceil(list.length / pageSize));
  if (mpTradePage > totalPages) mpTradePage = totalPages;
  if (mpTradePage < 1) mpTradePage = 1;
  const start = (mpTradePage - 1) * pageSize;
  const end = Math.min(list.length, start + pageSize);
  const pageList = list.slice(start, end);
  document.getElementById("trades-table").innerHTML = `<table>
    <thead><tr><th>日期</th><th>策略</th><th>方向</th><th>标的</th><th class="num">股数</th><th class="num">成交价</th><th class="num">金额(元)</th><th class="num">佣金</th><th class="num">已实现盈亏</th><th>原因</th></tr></thead>
    <tbody>${pageList.map(t => `<tr>
      <td>${t.date}</td><td><b>${t.strategy_name || t.strategy}</b></td>
      <td class="${t.action === 'BUY' ? 'pos' : 'neg'}"><b>${t.action}</b></td>
      <td>${t.name}(${String(t.code).slice(2)})</td><td class="num">${t.shares}</td>
      <td class="num">${Number(t.exec_price).toFixed(4)}</td><td class="num">${Number(t.amount).toFixed(2)}</td>
      <td class="num">${Number(t.commission).toFixed(2)}</td>
      <td class="num ${clsColor(Number(t.realized_pnl||0))}">${t.action === 'SELL' ? (Number(t.realized_pnl)>=0?"+":"") + Number(t.realized_pnl).toFixed(2) : "-"}</td>
      <td style="white-space:normal;min-width:180px;color:var(--muted)">${t.reason || ""}</td>
    </tr>`).join("")}</tbody></table>`;
  renderPager("trades-pager", list.length, mpTradePage, pageSize, "setMpTradePage");
}

function renderMpDecisions() {
  const mp = DATA.multi_paper;
  const filt = document.getElementById("mp-dec-filter").value;
  const rebalOnly = Boolean((document.getElementById("mp-dec-rebal-only") || {}).checked);
  const pageSize = Number((document.getElementById("mp-dec-size") || {}).value || 20);
  const list = (mp && mp.decisions ? mp.decisions : []).filter(d =>
    (filt === "all" || d.strategy === filt) && (!rebalOnly || d.action_type === "REBALANCE")
  );
  if (list.length === 0) {
    document.getElementById("decisions-table").innerHTML = `<div class="empty-msg">暂无符合条件的判定档案</div>`;
    renderPager("decisions-pager", 0, 1, pageSize, "setMpDecPage");
    return;
  }
  const totalPages = Math.max(1, Math.ceil(list.length / pageSize));
  if (mpDecPage > totalPages) mpDecPage = totalPages;
  if (mpDecPage < 1) mpDecPage = 1;
  const start = (mpDecPage - 1) * pageSize;
  const end = Math.min(list.length, start + pageSize);
  const pageList = list.slice(start, end);
  document.getElementById("decisions-table").innerHTML = `<table>
    <thead><tr><th>日期</th><th>策略</th><th>动作</th><th class="num">总资产</th><th class="num">累计</th><th>操作前仓位</th><th>操作后仓位</th><th class="num">513100/513500溢价差</th><th>信号说明</th></tr></thead>
    <tbody>${pageList.map(d => `<tr>
      <td>${d.date}</td><td><b>${d.strategy_name || d.strategy}</b></td>
      <td>${d.action_type === 'REBALANCE' ? '<span class="pos">调仓(' + d.trade_count + '笔)</span>' : '持有'}</td>
      <td class="num">${Number(d.equity).toFixed(0)}</td>
      <td class="num ${clsColor(Number(d.cum_ret))}">${fmtPct(Number(d.cum_ret))}</td>
      <td style="white-space:normal;min-width:130px;color:var(--muted)">${d.before_holding || "-"}</td>
      <td style="white-space:normal;min-width:130px">${d.actual_holding}</td>
      <td class="num">${Number(d.prem_513100).toFixed(1)}% / ${Number(d.prem_513500).toFixed(1)}% (${Number(d.prem_spread)>=0?"+":""}${Number(d.prem_spread).toFixed(1)}%)</td>
      <td style="white-space:normal;min-width:180px;color:var(--muted)">${d.reason || ""}</td>
    </tr>`).join("")}</tbody></table>`;
  renderPager("decisions-pager", list.length, mpDecPage, pageSize, "setMpDecPage");
}

function renderPaperSection() {
  renderMpChart();
  renderMpHoldings();
  renderMpTrades();
  renderMpDecisions();

  const p = DATA.paper;
  if (!p.nasdaq_peers || p.nasdaq_peers.length === 0) {
    document.getElementById("nasdaq-peers-table").innerHTML = `<div class="empty-msg">暂无纳指比价数据</div>`;
  } else {
    document.getElementById("nasdaq-peers-table").innerHTML = `<table>
      <thead><tr><th>代码</th><th>名称</th><th class="num">现价</th><th class="num">实时估值(IOPV)</th><th class="num">实时溢价率</th><th class="num">成交额(万)</th><th>建议</th></tr></thead>
      <tbody>${p.nasdaq_peers.map((q, idx) => {
        const isMin = idx === 0;
        const badge = Number(q.premium_pct) > 12.0 ? '<span class="pos">溢价过高(已限购)</span>' : (isMin ? '<span class="good">当前最低溢价</span>' : '可选');
        return `<tr>
          <td>${q.code}</td><td>${q.name}</td><td class="num">${Number(q.price).toFixed(3)}</td>
          <td class="num">${Number(q.iopv).toFixed(4)}</td>
          <td class="num ${isMin ? 'good' : 'warn'}">${Number(q.premium_pct).toFixed(2)}%</td>
          <td class="num">${Number(q.turnover_wan).toFixed(0)}</td>
          <td>${badge}</td>
        </tr>`;
      }).join("")}</tbody></table>`;
  }

  if (!p.snapshots || p.snapshots.length === 0) {
    document.getElementById("snapshots-table").innerHTML = `<div class="empty-msg">暂无行情快照</div>`;
  } else {
    document.getElementById("snapshots-table").innerHTML = `<table>
      <thead><tr><th>代码</th><th>名称</th><th class="num">现价</th><th class="num">买一 / 卖一</th><th class="num">成交额(万)</th><th class="num">溢价率</th></tr></thead>
      <tbody>${p.snapshots.map(s => `<tr>
        <td>${s.code}</td><td>${s.name}</td><td class="num">${Number(s.price).toFixed(3)}</td>
        <td class="num">${Number(s.bid1).toFixed(3)} / ${Number(s.ask1).toFixed(3)}</td>
        <td class="num">${Number(s.turnover_wan).toFixed(0)}</td>
        <td class="num">${Number(s.premium_pct).toFixed(2)}%</td>
      </tr>`).join("")}</tbody></table>`;
  }
}

function renderBacktestChart() {
  const bt = DATA.backtest;
  if (!bt || !bt.dates) return;
  const sp = bt.splits || {};
  const tr = btLogScale ? Math.log : null;
  const series = [
    { name: "V1 经典", color: "#3b82f6", width: 1.5, values: bt.v1_nav, transform: tr },
    { name: "V4 RSRS控仓", color: "#f59e0b", width: 1.6, values: bt.v4_nav, transform: tr },
    { name: "沪深300", color: "#94a3b8", width: 1.4, values: bt.bench_nav, transform: tr },
  ];
  if (bt.v6_511880_nav) series.push({ name: "V6-511880(银华日利)", color: "#ec4899", width: 2.3, values: bt.v6_511880_nav, transform: tr });
  if (bt.v6_511360_nav) series.push({ name: "V6-511360(短融ETF)", color: "#06b6d4", width: 2.3, values: bt.v6_511360_nav, transform: tr });
  if (bt.v7_511880_nav) series.push({ name: "V7-511880", color: "#a855f7", width: 1.6, values: bt.v7_511880_nav, transform: tr });
  if (bt.v7_511360_nav) series.push({ name: "V7-511360", color: "#14b8a6", width: 1.6, values: bt.v7_511360_nav, transform: tr });
  if (bt.nasdaq_nav && bt.nasdaq_nav.length === bt.dates.length) {
    series.push({ name: "纳斯达克(IXIC)", color: "#8b5cf6", width: 1.6, values: bt.nasdaq_nav, transform: tr });
  }
  if (bt.etf513100_nav) {
    series.push({ name: "纳指ETF(513100)", color: "#eab308", width: 1.3, values: bt.etf513100_nav, transform: tr });
  }
  drawSvgChart(
    document.getElementById("bt-svg"),
    document.getElementById("bt-tip"),
    document.getElementById("bt-chart-wrap"),
    {
      dates: bt.dates,
      series,
      transform: tr,
      invTransform: btLogScale ? Math.exp : null,
      regions: [
        { start: sp.train?.[0], end: sp.train?.[1], color: "rgba(59,130,246,0.05)", label: "训练集 Train" },
        { start: sp.val?.[0], end: sp.val?.[1], color: "rgba(245,158,11,0.06)", label: "验证集 Val" },
        { start: sp.oos?.[0], end: sp.oos?.[1], color: "rgba(34,197,94,0.08)", label: "样本外 OOS" },
      ],
      yFmt: (v) => Number(v).toFixed(2),
      extraTip: (i) => `<div>V5进攻仓位: ${(bt.v5_exp[i]*100).toFixed(0)}% | V3进攻仓位: ${(bt.v3_exp[i]*100).toFixed(0)}%</div>`,
      height: 350,
    }
  );
}

function renderBacktestSection() {
  const bt = DATA.backtest;
  document.getElementById("winner-box").innerHTML =
    `<b>最优策略评选 (${DATA.winner_version})：</b>${DATA.winner_reason}`;
  renderBacktestChart();

  if (bt && bt.strategies) {
    const names = {
      v1: "V1 经典量价趋势",
      v2: "V2 +国家队/机构放量",
      v3: "V3 多因子低换手",
      v4: "V4 RSRS+波动目标",
      v5: "V5 城投债旧底座(参考)",
      v6_511880: "V6-511880 (Slope·R²+银华日利)",
      v6_511360: "V6-511360 (Slope·R²+短融ETF)",
      v7_511880: "V7-511880 (解耦RSRS+银华日利)",
      v7_511360: "V7-511360 (解耦RSRS+短融ETF)",
    };
    const vers = ["v1", "v2", "v3", "v4", "v5", "v6_511880", "v6_511360", "v7_511880", "v7_511360"].filter(v => bt.strategies[v]);
    const rows = [];
    vers.forEach(ver => {
      const s = bt.strategies[ver];
      const tag = ver.toUpperCase() === DATA.winner_version ? " ⭐" : "";
      const gate = s.beats_nasdaq_ixic ? " ✅" : "";
      rows.push([names[ver] + " (全区间)" + tag + gate, s.metrics_close.full, s.metrics_next_open.oos]);
    });
    const bm = bt.benchmark_csi300;
    rows.push(["沪深300基准 (全区间)", bm.full, bm.oos]);
    if (bt.benchmark_nasdaq_ixic) rows.push(["纳斯达克指数 IXIC (全区间)", bt.benchmark_nasdaq_ixic.full, bt.benchmark_nasdaq_ixic.oos]);
    if (bt.benchmark_513100) rows.push(["静态纳指ETF 513100 (全区间)", bt.benchmark_513100.full, bt.benchmark_513100.oos]);

    const oosRows = vers.map(ver => [
      names[ver] + " (OOS样本外)",
      bt.strategies[ver].metrics_close.oos,
      bt.strategies[ver].metrics_next_open.oos,
    ]);
    if (bt.benchmark_nasdaq_ixic) oosRows.push(["纳斯达克指数 IXIC (OOS)", bt.benchmark_nasdaq_ixic.oos, bt.benchmark_nasdaq_ixic.oos]);

    const allRows = rows.concat(oosRows);
    document.getElementById("bt-metrics-table").innerHTML = `<table>
      <thead><tr><th>策略 / 区间</th><th class="num">累计收益</th><th class="num">年化收益</th><th class="num">最大回撤</th><th class="num">最大回撤修复</th><th class="num">夏普</th><th class="num">卡玛</th><th class="num">年换手</th><th class="num">平均操作间隔</th><th class="num">防守比</th><th class="num">OOS次日开盘年化</th></tr></thead>
      <tbody>${allRows.map(([lbl, m, mo]) => `<tr>
        <td>${lbl}</td>
        <td class="num ${clsColor(m.total_return)}">${fmtPct(m.total_return)}</td>
        <td class="num ${clsColor(m.cagr)}">${fmtPct(m.cagr)}</td>
        <td class="num neg">${(m.max_drawdown*100).toFixed(2)}%</td>
        <td class="num">${fmtRec(m)}</td>
        <td class="num">${m.sharpe.toFixed(2)}</td>
        <td class="num">${m.calmar.toFixed(2)}</td>
        <td class="num">${m.annual_turnover.toFixed(1)}x</td>
        <td class="num">${fmtOpFreq(m)}</td>
        <td class="num">${(m.cash_ratio*100).toFixed(1)}%</td>
        <td class="num ${clsColor(mo.cagr)}">${fmtPct(mo.cagr)}</td>
      </tr>`).join("")}</tbody></table>`;
  }

  if (bt && bt.nasdaq_prem_by_year) {
    document.getElementById("nasdaq-year-table").innerHTML = `<table>
      <thead><tr><th>年份</th><th class="num">均值</th><th class="num">中位数</th><th class="num">75分位</th><th class="num">最高</th></tr></thead>
      <tbody>${bt.nasdaq_prem_by_year.map(y => `<tr>
        <td>${y.year}</td><td class="num">${y.mean.toFixed(2)}%</td>
        <td class="num">${y.p50.toFixed(2)}%</td><td class="num">${y.p75.toFixed(2)}%</td>
        <td class="num warn">${y.max.toFixed(2)}%</td>
      </tr>`).join("")}</tbody></table>`;
  }

  if (bt && bt.qdii_sensitivity) {
    document.getElementById("qdii-sens-table").innerHTML = `<table>
      <thead><tr><th>风控模式</th><th class="num">全区间年化</th><th class="num">全区间回撤</th><th class="num">OOS年化</th><th class="num">OOS卡玛</th></tr></thead>
      <tbody>${bt.qdii_sensitivity.map(s => `<tr>
        <td>${s.label}</td>
        <td class="num ${clsColor(s.full.cagr)}">${fmtPct(s.full.cagr)}</td>
        <td class="num neg">${(s.full.max_drawdown*100).toFixed(2)}%</td>
        <td class="num ${clsColor(s.oos.cagr)}">${fmtPct(s.oos.cagr)}</td>
        <td class="num">${s.oos.calmar.toFixed(2)}</td>
      </tr>`).join("")}</tbody></table>`;
  }

  document.getElementById("params-pre").textContent = JSON.stringify(DATA.winner_params, null, 2);

  if (bt && bt.winner_yearly_alloc) {
    document.getElementById("v4-yearly-table").innerHTML = `<table>
      <thead><tr><th>年份</th><th class="num">交易日数</th><th class="num">现金(空仓)平均占比</th><th>主要持仓标的及年均仓位</th></tr></thead>
      <tbody>${bt.winner_yearly_alloc.map(y => {
        const hs = (y.top_holdings || []).map(h => `${h.name}(${h.avg_pct.toFixed(1)}%)`).join(" / ") || "-";
        return `<tr><td><b>${y.year}</b></td><td class="num">${y.days}</td><td class="num warn">${y.cash_pct.toFixed(1)}%</td><td>${hs}</td></tr>`;
      }).join("")}</tbody></table>`;
  }
}

const ASSET_COLORS = {
  CASH: "#94a3b8",
  sh518880: "#eab308",
  sh513100: "#6366f1",
  sh513500: "#3b82f6",
  sh513050: "#a855f7",
  sh510880: "#f97316",
  sh515180: "#10b981",
  sh512880: "#ef4444",
  sz159915: "#22c55e",
  sh512100: "#06b6d4",
  sh510500: "#14b8a6",
  sh510300: "#1d4ed8",
  sh511220: "#64748b",
  sh511880: "#0ea5e9",
  sh511360: "#0284c7",
};

function assetName(code) {
  if (code === "CASH") return "现金 Cash";
  if (code === "sh515180") return "中证红利ETF(515180)";
  const meta = (DATA.universe_meta || {})[code];
  return meta ? `${meta.name}(${code.slice(2)})` : code;
}

function drawStackedHoldingsCanvas(canvasEl, tipEl, legendEl, cfg) {
  const { dates, weightsDict, splits, hoverIdx = -1 } = cfg;
  if (!dates || !weightsDict || dates.length === 0) return;

  const codes = Object.keys(weightsDict).filter(c => c !== "CASH");
  codes.sort((a, b) => {
    const ma = weightsDict[a].reduce((s, v) => s + v, 0) / dates.length;
    const mb = weightsDict[b].reduce((s, v) => s + v, 0) / dates.length;
    return mb - ma;
  });
  if (weightsDict.CASH) codes.push("CASH");

  legendEl.innerHTML = codes.map(c => {
    const avg = (weightsDict[c].reduce((s, v) => s + v, 0) / dates.length) * 100;
    const col = ASSET_COLORS[c] || "#64748b";
    return `<span><i class="legend-dot" style="background:${col}"></i>${assetName(c)} ${avg.toFixed(1)}%</span>`;
  }).join("");

  const cssW = canvasEl.parentElement.clientWidth || 880;
  const cssH = parseInt(canvasEl.style.height, 10) || 250;
  const dpr = window.devicePixelRatio || 1;
  canvasEl.width = Math.floor(cssW * dpr);
  canvasEl.height = Math.floor(cssH * dpr);

  const ctx = canvasEl.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, cssW, cssH);

  const pad = { l: 46, r: 16, t: 12, b: 26 };
  const plotW = cssW - pad.l - pad.r;
  const plotH = cssH - pad.t - pad.b;
  const n = dates.length;

  for (let i = 0; i < n; i++) {
    const x0 = pad.l + (i / n) * plotW;
    const x1 = pad.l + ((i + 1) / n) * plotW;
    const bw = Math.max(1.0, x1 - x0 + 0.35);
    let cum = 0;
    for (const c of codes) {
      const w = weightsDict[c][i] || 0;
      if (w <= 0.0001) continue;
      const yTop = pad.t + (1 - Math.min(1, cum + w)) * plotH;
      const yBot = pad.t + (1 - cum) * plotH;
      ctx.fillStyle = ASSET_COLORS[c] || "#64748b";
      ctx.globalAlpha = c === "CASH" ? 0.55 : 0.92;
      ctx.fillRect(x0, yTop, bw, Math.max(0.5, yBot - yTop));
      cum += w;
    }
  }
  ctx.globalAlpha = 1.0;

  // Grid & axes
  ctx.strokeStyle = "rgba(255,255,255,0.16)";
  ctx.fillStyle = "#8ea0bf";
  ctx.font = "11px sans-serif";
  ctx.textAlign = "right";
  [0, 0.5, 1.0].forEach(p => {
    const y = pad.t + (1 - p) * plotH;
    ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(cssW - pad.r, y); ctx.stroke();
    ctx.fillText((p * 100).toFixed(0) + "%", pad.l - 6, y + 4);
  });

  ctx.textAlign = "center";
  [0, Math.floor((n - 1) * 0.33), Math.floor((n - 1) * 0.66), n - 1].forEach(idx => {
    const x = pad.l + ((idx + 0.5) / n) * plotW;
    ctx.fillText(dates[idx], x, cssH - 7);
  });

  // Split markers
  if (splits) {
    [["val", "Val"], ["oos", "OOS"]].forEach(([k, lbl]) => {
      const startD = splits[k]?.[0];
      if (!startD) return;
      const idx = dates.findIndex(d => d >= startD);
      if (idx > 0) {
        const sx = pad.l + (idx / n) * plotW;
        ctx.save();
        ctx.setLineDash([4, 3]);
        ctx.strokeStyle = "#ffffff";
        ctx.beginPath(); ctx.moveTo(sx, pad.t); ctx.lineTo(sx, pad.t + plotH); ctx.stroke();
        ctx.fillStyle = "#ffffff";
        ctx.textAlign = "left";
        ctx.fillText(" " + lbl, sx + 2, pad.t + 12);
        ctx.restore();
      }
    });
  }

  if (hoverIdx >= 0 && hoverIdx < n) {
    const hx = pad.l + ((hoverIdx + 0.5) / n) * plotW;
    ctx.strokeStyle = "#ffffff";
    ctx.lineWidth = 1.2;
    ctx.beginPath(); ctx.moveTo(hx, pad.t); ctx.lineTo(hx, pad.t + plotH); ctx.stroke();
  }

  const onMove = (clientX) => {
    const rect = canvasEl.getBoundingClientRect();
    const relX = clientX - rect.left;
    let idx = Math.floor(((relX - pad.l) / plotW) * n);
    idx = Math.max(0, Math.min(n - 1, idx));
    let html = `<div><b>${dates[idx]}</b></div>`;
    codes.forEach(c => {
      const v = (weightsDict[c][idx] || 0) * 100;
      if (v >= 0.5 || c === "CASH") {
        html += `<div style="color:${ASSET_COLORS[c] || '#e6edf7'}">${assetName(c)}: ${v.toFixed(1)}%</div>`;
      }
    });
    tipEl.innerHTML = html;
    tipEl.style.display = "block";
    tipEl.style.left = (relX > rect.width * 0.65 ? Math.max(8, relX - 185) : relX + 12) + "px";
    tipEl.style.top = "10px";
  };
  canvasEl.onmousemove = (e) => onMove(e.clientX);
  canvasEl.ontouchmove = (e) => { if (e.touches[0]) onMove(e.touches[0].clientX); };
  canvasEl.onmouseleave = () => { tipEl.style.display = "none"; };
}

const V4_MACRO_BUCKETS = [
  { name: "黄金避险", color: "#eab308", codes: ["sh518880"] },
  { name: "海外/中概", color: "#8b5cf6", codes: ["sh513100", "sh513500", "sh513050"] },
  { name: "A股红利", color: "#f97316", codes: ["sh510880"] },
  { name: "A股证券", color: "#ef4444", codes: ["sh512880"] },
  { name: "A股宽基/成长", color: "#2563eb", codes: ["sh510300", "sh510500", "sh512100", "sz159915"] },
  { name: "安全底座(货基/短融)", color: "#0ea5e9", codes: ["sh511880", "sh511360", "sh511220"] },
  { name: "现金 Cash", color: "#94a3b8", codes: ["CASH"] },
];

function aggregateMonthlyWeights(dates, weightsDict) {
  const months = [];
  const monthBuckets = {};
  const codes = Object.keys(weightsDict);
  for (let i = 0; i < dates.length; i++) {
    const ym = dates[i].slice(0, 7);
    if (!monthBuckets[ym]) {
      monthBuckets[ym] = { count: 0, sums: {} };
      codes.forEach(c => { monthBuckets[ym].sums[c] = 0; });
      months.push(ym);
    }
    monthBuckets[ym].count += 1;
    codes.forEach(c => { monthBuckets[ym].sums[c] += (weightsDict[c][i] || 0); });
  }
  const mWeights = {};
  codes.forEach(c => {
    mWeights[c] = months.map(ym => monthBuckets[ym].sums[c] / monthBuckets[ym].count);
  });
  return { months, mWeights };
}

function drawV4MacroMonthlyCanvas(canvasEl, tipEl, legendEl, bt) {
  const { months, mWeights } = aggregateMonthlyWeights(bt.dates, bt.winner_daily_weights);
  const allCodes = Object.keys(mWeights);
  const n = months.length;

  legendEl.innerHTML = V4_MACRO_BUCKETS.map(b => {
    const cols = b.codes.filter(c => bt.winner_daily_weights[c]);
    const avg = cols.reduce((acc, c) => acc + bt.winner_daily_weights[c].reduce((s, v) => s + v, 0) / bt.dates.length, 0) * 100;
    return `<span><i class="legend-dot" style="background:${b.color}"></i>${b.name} ${avg.toFixed(1)}%</span>`;
  }).join("");

  canvasEl.style.height = "280px";
  const cssW = canvasEl.parentElement.clientWidth || 880;
  const cssH = 280;
  const dpr = window.devicePixelRatio || 1;
  canvasEl.width = Math.floor(cssW * dpr);
  canvasEl.height = Math.floor(cssH * dpr);
  const ctx = canvasEl.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, cssW, cssH);

  const pad = { l: 46, r: 16, t: 14, b: 26 };
  const plotW = cssW - pad.l - pad.r;
  const plotH = cssH - pad.t - pad.b;

  for (let i = 0; i < n; i++) {
    const x0 = pad.l + (i / n) * plotW;
    const bw = Math.max(2.0, (plotW / n) - 1.0);
    let cum = 0;
    for (const b of V4_MACRO_BUCKETS) {
      const cols = b.codes.filter(c => mWeights[c]);
      const w = cols.reduce((s, c) => s + mWeights[c][i], 0);
      if (w <= 0.001) continue;
      const yTop = pad.t + (1 - Math.min(1, cum + w)) * plotH;
      const yBot = pad.t + (1 - cum) * plotH;
      ctx.fillStyle = b.color;
      ctx.globalAlpha = b.name === "现金 Cash" ? 0.52 : 0.94;
      ctx.fillRect(x0, yTop, bw, Math.max(0.8, yBot - yTop));
      cum += w;
    }
  }
  ctx.globalAlpha = 1.0;

  ctx.strokeStyle = "rgba(255,255,255,0.16)";
  ctx.fillStyle = "#8ea0bf";
  ctx.font = "11px sans-serif";
  ctx.textAlign = "right";
  [0, 0.5, 1.0].forEach(p => {
    const y = pad.t + (1 - p) * plotH;
    ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(cssW - pad.r, y); ctx.stroke();
    ctx.fillText((p * 100).toFixed(0) + "%", pad.l - 6, y + 4);
  });
  ctx.textAlign = "center";
  [0, Math.floor((n - 1) * 0.33), Math.floor((n - 1) * 0.66), n - 1].forEach(idx => {
    ctx.fillText(months[idx], pad.l + ((idx + 0.5) / n) * plotW, cssH - 7);
  });

  if (bt.splits) {
    [["val", "Val"], ["oos", "OOS"]].forEach(([k, lbl]) => {
      const startM = bt.splits[k]?.[0]?.slice(0, 7);
      const idx = months.findIndex(m => m >= startM);
      if (idx > 0) {
        const sx = pad.l + (idx / n) * plotW;
        ctx.save(); ctx.setLineDash([4, 3]); ctx.strokeStyle = "#ffffff";
        ctx.beginPath(); ctx.moveTo(sx, pad.t); ctx.lineTo(sx, pad.t + plotH); ctx.stroke();
        ctx.fillStyle = "#ffffff"; ctx.textAlign = "left";
        ctx.fillText(" " + lbl, sx + 2, pad.t + 12); ctx.restore();
      }
    });
  }

  const onMove = (clientX) => {
    const rect = canvasEl.getBoundingClientRect();
    const relX = clientX - rect.left;
    let idx = Math.floor(((relX - pad.l) / plotW) * n);
    idx = Math.max(0, Math.min(n - 1, idx));
    let html = `<div><b>${months[idx]} 月均持仓</b></div>`;
    const items = allCodes.map(c => ({ c, v: (mWeights[c][idx] || 0) * 100 }))
      .filter(x => x.v >= 1.0 || x.c === "CASH")
      .sort((a, b) => (a.c === "CASH" ? -1 : b.v - a.v));
    items.forEach(x => {
      html += `<div style="color:${ASSET_COLORS[x.c] || '#e6edf7'}">${assetName(x.c)}: ${x.v.toFixed(1)}%</div>`;
    });
    tipEl.innerHTML = html;
    tipEl.style.display = "block";
    tipEl.style.left = (relX > rect.width * 0.65 ? Math.max(8, relX - 195) : relX + 12) + "px";
    tipEl.style.top = "10px";
  };
  canvasEl.onmousemove = (e) => onMove(e.clientX);
  canvasEl.ontouchmove = (e) => { if (e.touches[0]) onMove(e.touches[0].clientX); };
  canvasEl.onmouseleave = () => { tipEl.style.display = "none"; };
}

function drawV4SwimlaneCanvas(canvasEl, tipEl, legendEl, bt) {
  const { months, mWeights } = aggregateMonthlyWeights(bt.dates, bt.winner_daily_weights);
  const etfCodes = Object.keys(mWeights).filter(c => c !== "CASH");
  etfCodes.sort((a, b) => {
    const ma = bt.winner_daily_weights[a].reduce((s, v) => s + v, 0);
    const mb = bt.winner_daily_weights[b].reduce((s, v) => s + v, 0);
    return mb - ma;
  });
  const laneCodes = ["CASH", ...etfCodes];
  const nLanes = laneCodes.length;
  const n = months.length;

  legendEl.innerHTML = `<span style="color:#cbd5e1">每行独立展示单个标的月均仓位高度 (0%~100%)，彻底解决多颜色叠压看不清的问题</span>`;

  const rowH = 30;
  const cssH = nLanes * rowH + 38;
  canvasEl.style.height = cssH + "px";
  const cssW = canvasEl.parentElement.clientWidth || 880;
  const dpr = window.devicePixelRatio || 1;
  canvasEl.width = Math.floor(cssW * dpr);
  canvasEl.height = Math.floor(cssH * dpr);
  const ctx = canvasEl.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, cssW, cssH);

  const pad = { l: 158, r: 16, t: 10, b: 26 };
  const plotW = cssW - pad.l - pad.r;

  for (let r = 0; r < nLanes; r++) {
    const code = laneCodes[r];
    const yTop = pad.t + r * rowH;
    const laneH = rowH - 5;
    ctx.fillStyle = r % 2 === 0 ? "rgba(255,255,255,0.03)" : "rgba(255,255,255,0.015)";
    ctx.fillRect(pad.l, yTop, plotW, laneH);

    const avg = (bt.winner_daily_weights[code].reduce((s, v) => s + v, 0) / bt.dates.length) * 100;
    ctx.fillStyle = code === "CASH" ? "#cbd5e1" : "#e6edf7";
    ctx.font = "11px sans-serif";
    ctx.textAlign = "right";
    ctx.fillText(`${assetName(code)} ${avg.toFixed(1)}%`, pad.l - 8, yTop + laneH - 7);

    const col = ASSET_COLORS[code] || "#3b82f6";
    for (let i = 0; i < n; i++) {
      const w = mWeights[code][i] || 0;
      if (w <= 0.002) continue;
      const x0 = pad.l + (i / n) * plotW;
      const bw = Math.max(2.0, (plotW / n) - 0.8);
      const bh = Math.max(1.5, w * laneH);
      ctx.fillStyle = col;
      ctx.globalAlpha = code === "CASH" ? 0.72 : 0.94;
      ctx.fillRect(x0, yTop + laneH - bh, bw, bh);
    }
  }
  ctx.globalAlpha = 1.0;

  ctx.fillStyle = "#8ea0bf";
  ctx.font = "11px sans-serif";
  ctx.textAlign = "center";
  [0, Math.floor((n - 1) * 0.33), Math.floor((n - 1) * 0.66), n - 1].forEach(idx => {
    ctx.fillText(months[idx], pad.l + ((idx + 0.5) / n) * plotW, cssH - 7);
  });

  if (bt.splits) {
    [["val", "Val"], ["oos", "OOS"]].forEach(([k, lbl]) => {
      const startM = bt.splits[k]?.[0]?.slice(0, 7);
      const idx = months.findIndex(m => m >= startM);
      if (idx > 0) {
        const sx = pad.l + (idx / n) * plotW;
        ctx.save(); ctx.setLineDash([4, 3]); ctx.strokeStyle = "rgba(255,255,255,0.75)";
        ctx.beginPath(); ctx.moveTo(sx, pad.t); ctx.lineTo(sx, cssH - pad.b); ctx.stroke();
        ctx.restore();
      }
    });
  }

  const onMove = (clientX) => {
    const rect = canvasEl.getBoundingClientRect();
    const relX = clientX - rect.left;
    let idx = Math.floor(((relX - pad.l) / plotW) * n);
    idx = Math.max(0, Math.min(n - 1, idx));
    let html = `<div><b>${months[idx]} 月均持仓</b></div>`;
    laneCodes.forEach(c => {
      const v = (mWeights[c][idx] || 0) * 100;
      if (v >= 1.0 || c === "CASH") {
        html += `<div style="color:${ASSET_COLORS[c] || '#e6edf7'}">${assetName(c)}: ${v.toFixed(1)}%</div>`;
      }
    });
    tipEl.innerHTML = html;
    tipEl.style.display = "block";
    tipEl.style.left = (relX > rect.width * 0.65 ? Math.max(8, relX - 195) : relX + 12) + "px";
    tipEl.style.top = "10px";
  };
  canvasEl.onmousemove = (e) => onMove(e.clientX);
  canvasEl.ontouchmove = (e) => { if (e.touches[0]) onMove(e.touches[0].clientX); };
  canvasEl.onmouseleave = () => { tipEl.style.display = "none"; };
}

function renderV4Holdings() {
  const bt = DATA.backtest;
  if (!bt || !bt.winner_daily_weights) return;
  const cEl = document.getElementById("v4-hold-canvas");
  const tEl = document.getElementById("v4-hold-tip");
  const lEl = document.getElementById("v4-hold-legend");
  if (v4HoldMode === "lane") {
    drawV4SwimlaneCanvas(cEl, tEl, lEl, bt);
  } else {
    drawV4MacroMonthlyCanvas(cEl, tEl, lEl, bt);
  }
}

function renderD4Holdings() {
  const cd = DATA.csi_dividend;
  if (!cd || !cd.s_best_weights) return;
  const { months, mWeights } = aggregateMonthlyWeights(cd.dates, cd.s_best_weights);
  const canvasEl = document.getElementById("d4-hold-canvas");
  const tipEl = document.getElementById("d4-hold-tip");
  const legendEl = document.getElementById("d4-hold-legend");

  const hAvg = (cd.s_best_weights.H00922.reduce((s, v) => s + v, 0) / cd.dates.length) * 100;
  const cAvg = (cd.s_best_weights.CASH.reduce((s, v) => s + v, 0) / cd.dates.length) * 100;
  legendEl.innerHTML =
    `<span><i class="legend-dot" style="background:#10b981"></i>持有中证红利 H00922 ${hAvg.toFixed(1)}%</span>` +
    `<span><i class="legend-dot" style="background:#94a3b8"></i>现金 Cash ${cAvg.toFixed(1)}%</span>`;

  canvasEl.style.height = "240px";
  const cssW = canvasEl.parentElement.clientWidth || 880;
  const cssH = 240;
  const dpr = window.devicePixelRatio || 1;
  canvasEl.width = Math.floor(cssW * dpr);
  canvasEl.height = Math.floor(cssH * dpr);
  const ctx = canvasEl.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, cssW, cssH);

  const pad = { l: 46, r: 16, t: 12, b: 26 };
  const plotW = cssW - pad.l - pad.r;
  const plotH = cssH - pad.t - pad.b;
  const n = months.length;

  for (let i = 0; i < n; i++) {
    const x0 = pad.l + (i / n) * plotW;
    const bw = Math.max(2.0, (plotW / n) - 0.8);
    const hw = mWeights.H00922[i] || 0;
    const cw = mWeights.CASH[i] || 0;
    if (hw > 0.001) {
      ctx.fillStyle = "#10b981";
      ctx.globalAlpha = 0.92;
      ctx.fillRect(x0, pad.t + (1 - hw) * plotH, bw, hw * plotH);
    }
    if (cw > 0.001) {
      ctx.fillStyle = "#94a3b8";
      ctx.globalAlpha = 0.55;
      ctx.fillRect(x0, pad.t, bw, cw * plotH);
    }
  }
  ctx.globalAlpha = 1.0;

  ctx.strokeStyle = "rgba(255,255,255,0.16)";
  ctx.fillStyle = "#8ea0bf";
  ctx.font = "11px sans-serif";
  ctx.textAlign = "right";
  [0, 0.5, 1.0].forEach(p => {
    const y = pad.t + (1 - p) * plotH;
    ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(cssW - pad.r, y); ctx.stroke();
    ctx.fillText((p * 100).toFixed(0) + "%", pad.l - 6, y + 4);
  });
  ctx.textAlign = "center";
  [0, Math.floor((n - 1) * 0.33), Math.floor((n - 1) * 0.66), n - 1].forEach(idx => {
    ctx.fillText(months[idx], pad.l + ((idx + 0.5) / n) * plotW, cssH - 7);
  });

  const onMove = (clientX) => {
    const rect = canvasEl.getBoundingClientRect();
    const relX = clientX - rect.left;
    let idx = Math.floor(((relX - pad.l) / plotW) * n);
    idx = Math.max(0, Math.min(n - 1, idx));
    tipEl.innerHTML =
      `<div><b>${months[idx]} 月均仓位</b></div>` +
      `<div style="color:#10b981">中证红利 H00922: ${(mWeights.H00922[idx]*100).toFixed(1)}%</div>` +
      `<div style="color:#cbd5e1">现金 Cash: ${(mWeights.CASH[idx]*100).toFixed(1)}%</div>`;
    tipEl.style.display = "block";
    tipEl.style.left = (relX > rect.width * 0.65 ? Math.max(8, relX - 185) : relX + 12) + "px";
    tipEl.style.top = "10px";
  };
  canvasEl.onmousemove = (e) => onMove(e.clientX);
  canvasEl.ontouchmove = (e) => { if (e.touches[0]) onMove(e.touches[0].clientX); };
  canvasEl.onmouseleave = () => { tipEl.style.display = "none"; };
}

function renderDividendChart() {
  const cd = DATA.csi_dividend;
  if (!cd || !cd.dates || cd.dates.length === 0) return;
  const sp = cd.splits || {};
  const tr = divLogScale ? Math.log : null;
  const sw = (cd.winner_version || "").toUpperCase();
  const ru = (cd.runner_up_version || "").toUpperCase();
  let legHtml =
    `<span><i class="legend-dot" style="background:#22c55e"></i>最优 ${sw}</span>` +
    `<span><i class="legend-dot" style="background:#3b82f6"></i>亚军 ${ru}</span>` +
    `<span><i class="legend-dot" style="background:#f59e0b"></i>静态持有 S0</span>`;
  const series = [
    { name: `中证红利最优 ${sw}`, color: "#22c55e", width: 2.3, values: cd.s_best_nav, transform: tr },
    { name: `亚军 ${ru}`, color: "#3b82f6", width: 1.7, values: cd.runner_up_nav, transform: tr },
    { name: "静态持有 S0", color: "#f59e0b", width: 1.6, values: cd.s0_nav, transform: tr },
  ];
  if (cd.hs300_nav && cd.hs300_nav.length === cd.dates.length) {
    legHtml += `<span><i class="legend-dot" style="background:#94a3b8"></i>沪深300</span>`;
    series.push({ name: "沪深300基准", color: "#94a3b8", width: 1.4, values: cd.hs300_nav, transform: tr });
  }
  if (cd.nasdaq_nav && cd.nasdaq_nav.length === cd.dates.length) {
    legHtml += `<span><i class="legend-dot" style="background:#8b5cf6"></i>纳斯达克(IXIC)</span>`;
    series.push({ name: "纳斯达克(IXIC)", color: "#8b5cf6", width: 1.6, values: cd.nasdaq_nav, transform: tr });
  }
  document.getElementById("csi-nav-legend").innerHTML = legHtml;
  drawSvgChart(
    document.getElementById("div-svg"),
    document.getElementById("div-tip"),
    document.getElementById("div-chart-wrap"),
    {
      dates: cd.dates,
      series,
      transform: tr,
      invTransform: divLogScale ? Math.exp : null,
      regions: [
        { start: sp.train?.[0], end: sp.train?.[1], color: "rgba(59,130,246,0.05)", label: "训练集 Train" },
        { start: sp.val?.[0], end: sp.val?.[1], color: "rgba(245,158,11,0.06)", label: "验证集 Val" },
        { start: sp.oos?.[0], end: sp.oos?.[1], color: "rgba(34,197,94,0.08)", label: "样本外 OOS" },
      ],
      yFmt: (v) => Number(v).toFixed(2),
      extraTip: (i) => `<div>${sw}仓位: ${(cd.s_best_weights.H00922[i]*100).toFixed(0)}% | PE分位: ${(cd.pe_pct[i]*100).toFixed(0)}% | 拥挤分位: ${(cd.crowd_pct[i]*100).toFixed(0)}%</div>`,
      height: 330,
    }
  );
}

function renderDividendSection() {
  const cd = DATA.csi_dividend;
  if (!cd || !cd.strategies) {
    document.getElementById("div-summary-box").textContent = "尚未生成中证红利研究数据，请运行 scripts/run_csi_dividend_research.py";
    return;
  }
  const sw = (cd.winner_version || "s15").toUpperCase();
  const maVer = (cd.multi_asset_winner_version || "v4").toUpperCase();
  const cv = cd.correlations_vs_v4 || {};
  document.getElementById("div-summary-box").innerHTML =
    `<b>中证红利全收益 (H00922) 16大策略最优胜出：${sw}</b> &nbsp;|&nbsp; ` +
    `${sw} 与多资产 ${maVer} 日收益相关性仅 <b>${(cv.s_best_vs_v4||0).toFixed(3)}</b>（全区间与OOS均严格超越静态 S0）。`;
  renderDividendChart();

  const names = {
    s0: "S0 静态持有全收益(基准)",
    s1: "S1 双均线趋势跟踪",
    s2: "S2 成交额占比拥挤度择时",
    s3: "S3 PE分位+股息率估值锚",
    s4: "S4 BIAS+RSI短期逆势控仓",
    s5: "S5 沪深300风格跷跷板",
    s6: "S6 分红日历季节性+趋势",
    s7: "S7 CTA波动目标+ATR止损",
    s8: "S8 正交多维融合+崩盘盾",
    s9: "S9 因果滚动岭回归(ML)",
    s10: "S10 估值锚+拥挤度双核共振",
    s11: "S11 估值天花板+因果6因子Ridge",
    s12: "S12 三核心单形集成(S2+S3+S9)",
    s13: "S13 平滑估值拥挤股息连续评分",
    s14: "S14 因果10因子Ridge+杠杆泡沫盾",
    s15: "S15 高持仓ML与拥挤度双核+PE护盾",
    s16: "S16 高持仓拥挤度+股息+PE护盾(零ML)",
  };
  const vers = Object.keys(names).filter(v => cd.strategies[v]);
  const rows = vers.map(ver => {
    const s = cd.strategies[ver];
    const tag = ver.toUpperCase() === sw ? " ⭐" : "";
    const gate = s.beats_s0 ? " ✅" : "";
    return [names[ver] + tag + gate, s.metrics_close.full, s.metrics_close.oos, s.metrics_next_open.oos];
  });
  if (cd.benchmarks_12y) {
    if (cd.benchmarks_12y.hs300) rows.push(["沪深300基准 (H00300)", cd.benchmarks_12y.hs300.full, cd.benchmarks_12y.hs300.oos, null]);
    if (cd.benchmarks_12y.nasdaq) rows.push(["纳斯达克指数 (IXIC)", cd.benchmarks_12y.nasdaq.full, cd.benchmarks_12y.nasdaq.oos, null]);
  }

  document.getElementById("div-metrics-table").innerHTML = `<table>
    <thead><tr><th>策略</th><th class="num">12.5年累计</th><th class="num">12.5年年化</th><th class="num">最大回撤</th><th class="num">回撤修复</th><th class="num">夏普</th><th class="num">卡玛</th><th class="num">年换手</th><th class="num">平均操作间隔</th><th class="num">OOS年化</th><th class="num">OOS回撤</th><th class="num">OOS修复</th><th class="num">OOS卡玛</th><th class="num">OOS次日开盘</th></tr></thead>
    <tbody>${rows.map(([lbl, f, o, oo]) => `<tr>
      <td>${lbl}</td>
      <td class="num ${clsColor(f.total_return)}">${fmtPct(f.total_return)}</td>
      <td class="num ${clsColor(f.cagr)}">${fmtPct(f.cagr)}</td>
      <td class="num neg">${(f.max_drawdown*100).toFixed(2)}%</td>
      <td class="num">${fmtRec(f)}</td>
      <td class="num">${f.sharpe.toFixed(2)}</td>
      <td class="num">${f.calmar.toFixed(2)}</td>
      <td class="num">${f.annual_turnover.toFixed(1)}x</td>
      <td class="num">${fmtOpFreq(f)}</td>
      <td class="num ${clsColor(o.cagr)}">${fmtPct(o.cagr)}</td>
      <td class="num neg">${(o.max_drawdown*100).toFixed(2)}%</td>
      <td class="num">${fmtRec(o)}</td>
      <td class="num">${o.calmar.toFixed(2)}</td>
      <td class="num ${oo ? clsColor(oo.cagr) : ''}">${oo ? fmtPct(oo.cagr) : '-'}</td>
    </tr>`).join("")}</tbody></table>`;

  if (cd.common_vs_v4) {
    const c = cd.common_vs_v4;
    const crows = [
      ["中证红利静态持有 S0", c.s0.full, c.s0.oos],
      [`中证红利最优 ${sw} ⭐`, c.s_best.full, c.s_best.oos],
      [`多资产最优 ${maVer}`, c.v4_close.full, c.v4_close.oos],
      [`混合组合 50% ${maVer} + 50% ${sw}`, c.blend_50_50.full, c.blend_50_50.oos],
    ];
    if (c.hs300) crows.push(["沪深300基准 (H00300)", c.hs300.full, c.hs300.oos]);
    if (c.nasdaq) crows.push(["纳斯达克指数 (IXIC)", c.nasdaq.full, c.nasdaq.oos]);
    document.getElementById("csi-v4-table").innerHTML = `<table>
      <thead><tr><th>策略 (2017-06~2026-12同区间)</th><th class="num">全区间累计</th><th class="num">全区间年化</th><th class="num">全区间回撤</th><th class="num">回撤修复</th><th class="num">全区间卡玛</th><th class="num">平均操作间隔</th><th class="num">OOS年化</th><th class="num">OOS回撤</th><th class="num">OOS卡玛</th></tr></thead>
      <tbody>${crows.map(([lbl, f, o]) => `<tr>
        <td>${lbl}</td>
        <td class="num ${clsColor(f.total_return)}">${fmtPct(f.total_return)}</td>
        <td class="num ${clsColor(f.cagr)}">${fmtPct(f.cagr)}</td>
        <td class="num neg">${(f.max_drawdown*100).toFixed(2)}%</td>
        <td class="num">${fmtRec(f)}</td>
        <td class="num">${f.calmar.toFixed(2)}</td>
        <td class="num">${fmtOpFreq(f)}</td>
        <td class="num ${clsColor(o.cagr)}">${fmtPct(o.cagr)}</td>
        <td class="num neg">${(o.max_drawdown*100).toFixed(2)}%</td>
        <td class="num">${o.calmar.toFixed(2)}</td>
      </tr>`).join("")}</tbody></table>`;
  }

  document.getElementById("div-params-pre").textContent = JSON.stringify(cd.winner_params, null, 2);

  if (cd.sbest_yearly_alloc) {
    document.getElementById("d4-yearly-table").innerHTML = `<table>
      <thead><tr><th>年份</th><th class="num">交易日数</th><th class="num">持有中证红利(H00922)</th><th class="num">现金(空仓)</th></tr></thead>
      <tbody>${cd.sbest_yearly_alloc.map(y => `<tr>
        <td><b>${y.year}</b></td><td class="num">${y.days}</td>
        <td class="num">${y.index_pct.toFixed(1)}%</td>
        <td class="num warn">${y.cash_pct.toFixed(1)}%</td>
      </tr>`).join("")}</tbody></table>`;
  }
}

window.addEventListener("resize", () => {
  if (!document.getElementById("tab-backtest").classList.contains("hidden")) renderV4Holdings();
  if (!document.getElementById("tab-dividend").classList.contains("hidden")) renderD4Holdings();
});

function renderAllWeatherSection() {
  const aw = DATA.all_weather;
  if (!aw || !aw.models) {
    document.getElementById("aw-summary-box").textContent = "尚未生成全天候双频研究数据（请运行 scripts/run_all_weather_research.py）。";
    return;
  }
  const dw = aw.models.daily[aw.winners.daily.family];
  const ww = aw.models.weekly[aw.winners.weekly.family];
  const ix = aw.benchmarks.ixic;
  const v6 = aw.baseline_v6_511360;

  document.getElementById("aw-kpis").innerHTML = [
    ["日频冠军全期年化 / 回撤", `${fmtPct(dw.full.cagr)} / ${(dw.full.max_drawdown*100).toFixed(1)}%`, `${dw.name} | OOS ${fmtPct(dw.oos.cagr)} | ${fmtOpFreq(dw.full)}`],
    ["周频冠军全期年化 / 回撤", `${fmtPct(ww.full.cagr)} / ${(ww.full.max_drawdown*100).toFixed(1)}%`, `${ww.name} | OOS ${fmtPct(ww.oos.cagr)} | ${fmtOpFreq(ww.full)}`],
    ["35%延迟 OOS(P50) 日/周", `${fmtPct(dw.delay_35.oos_cagr_p50)} / ${fmtPct(ww.delay_35.oos_cagr_p50)}`, `纳指IXIC OOS年化 ${fmtPct(ix.oos.cagr)}`],
    ["最新持仓 (" + aw.latest_date + ")", `${dw.passed_gate ? "✅" : "⚠️"}日频 / ${ww.passed_gate ? "✅" : "⚠️"}周频`, `底座: 短融ETF(511360)`],
  ].map(([lbl, val, sub]) => `<div class="card"><div class="kpi-label">${lbl}</div><div class="kpi-val" style="font-size:1.15rem">${val}</div><div class="kpi-sub">${sub}</div></div>`).join("");

  document.getElementById("aw-summary-box").innerHTML =
    `<b>日频冠军最新持仓 (${dw.name}):</b> ${dw.latest_holding}<br/>` +
    `<b>周频冠军最新持仓 (${ww.name}):</b> ${ww.latest_holding}<br/>` +
    `<span style="color:var(--muted)">防过拟合协议: 2017-06~2024-06 严格 3-Block 时序交叉验证 + 邻域高原平滑（零 OOS 窥视）。最大回撤修复与平均操作间隔仅作展示，不参与评分选优。</span>`;

  // SVG log-scale NAV chart
  const nc = aw.nav_chart;
  const svg = document.getElementById("aw-svg");
  const W = 920, H = 330, padL = 56, padR = 20, padT = 18, padB = 34;
  const plotW = W - padL - padR, plotH = H - padT - padB;
  const series = [
    ["日频冠军", nc.daily_winner, "#ef4444", 2.2, ""],
    ["周频冠军", nc.weekly_winner, "#38bdf8", 2.0, ""],
    ["V6_511360", nc.v6_511360 || [], "#f59e0b", 1.5, "6,4"],
    ["纳指IXIC", nc.ixic, "#a855f7", 1.6, "4,3"],
    ["513100", nc.nq_513100, "#22c55e", 1.2, "2,3"],
    ["沪深300", nc.hs300, "#94a3b8", 1.1, "5,4"],
  ].filter(s => s[1] && s[1].length > 1);
  let yMin = Infinity, yMax = -Infinity;
  series.forEach(s => s[1].forEach(v => { const lv = Math.log(Math.max(v, 0.1)); if (lv < yMin) yMin = lv; if (lv > yMax) yMax = lv; }));
  const n = nc.dates.length;
  const xPos = i => padL + (i / Math.max(1, n - 1)) * plotW;
  const yPos = v => padT + (1 - (Math.log(Math.max(v, 0.1)) - yMin) / Math.max(1e-6, yMax - yMin)) * plotH;
  let html = "";
  [0, 0.25, 0.5, 0.75, 1].forEach(t => {
    const lv = yMin + t * (yMax - yMin);
    const val = Math.exp(lv);
    const y = padT + (1 - t) * plotH;
    html += `<line x1="${padL}" y1="${y}" x2="${W-padR}" y2="${y}" stroke="#25324d" stroke-dasharray="3,3"/>`;
    html += `<text x="${padL-6}" y="${y+4}" text-anchor="end" fill="#8ea0bf" font-size="11">${val.toFixed(1)}</text>`;
  });
  const oosIdx = nc.dates.findIndex(d => d >= aw.splits.oos_start);
  if (oosIdx > 0) {
    const ox = xPos(oosIdx);
    html += `<line x1="${ox}" y1="${padT}" x2="${ox}" y2="${H-padB}" stroke="#94a3b8" stroke-dasharray="5,4"/>`;
    html += `<text x="${ox+4}" y="${padT+12}" fill="#cbd5e1" font-size="11">OOS盲测</text>`;
  }
  [0, 0.25, 0.5, 0.75, 1].forEach(t => {
    const idx = Math.min(n - 1, Math.round(t * (n - 1)));
    html += `<text x="${xPos(idx)}" y="${H-10}" text-anchor="middle" fill="#8ea0bf" font-size="11">${nc.dates[idx].slice(0,7)}</text>`;
  });
  series.forEach(([, arr, col, sw, dash]) => {
    const d = arr.map((v, i) => `${i===0?"M":"L"}${xPos(i).toFixed(1)},${yPos(v).toFixed(1)}`).join(" ");
    html += `<path d="${d}" fill="none" stroke="${col}" stroke-width="${sw}" ${dash ? `stroke-dasharray="${dash}"` : ""}/>`;
  });
  svg.innerHTML = html;
  document.getElementById("aw-nav-legend").innerHTML = series.map(([lbl, , col]) => `<span><i class="legend-dot" style="background:${col}"></i>${lbl}</span>`).join("");

  // 5-regime table
  const rKeys = ["r_2018_bear", "r_19_21_bull", "r_2022_bear", "r_23_24h1_val", "r_oos"];
  const fmtR = m => m ? `<span class="${clsColor(m.total_return)}">${fmtPct(m.total_return, 1)}</span> / <span class="neg">${(m.max_drawdown*100).toFixed(1)}%</span>` : "-";
  document.getElementById("aw-regime-table").innerHTML = `<table>
    <thead><tr><th>市场阶段</th><th class="num">日频冠军</th><th class="num">周频冠军</th><th class="num">V6_511360</th><th class="num">纳指IXIC</th><th class="num">纳指ETF(513100)</th></tr></thead>
    <tbody>${rKeys.map(k => `<tr>
      <td><b>${ix.regimes[k].label}</b></td>
      <td class="num">${fmtR(dw.regimes[k])}</td>
      <td class="num">${fmtR(ww.regimes[k])}</td>
      <td class="num">${v6 ? fmtR(v6.regimes[k]) : "-"}</td>
      <td class="num">${fmtR(ix.regimes[k])}</td>
      <td class="num">${fmtR(aw.benchmarks.nq_513100.regimes[k])}</td>
    </tr>`).join("")}</tbody></table>`;

  const renderAwTable = (elId, cad) => {
    const fams = ["m1", "m2", "m3", "m4", "m5"];
    const winFam = aw.winners[cad].family;
    document.getElementById(elId).innerHTML = `<table>
      <thead><tr><th>策略</th><th>过关</th><th class="num">CV分</th><th class="num">全期年化</th><th class="num">全期回撤</th><th class="num">夏普</th><th class="num">卡玛</th><th class="num">OOS年化</th><th class="num">OOS回撤</th><th class="num">35%延迟全期P50</th><th class="num">35%延迟OOS P50</th><th class="num">次日开盘OOS</th><th class="num">双倍滑点全期</th><th class="num">回撤修复(展示)</th><th class="num">平均操作间隔(展示)</th></tr></thead>
      <tbody>${fams.map(fk => {
        const m = aw.models[cad][fk];
        const star = fk === winFam ? " ⭐" : "";
        return `<tr>
          <td><b>${m.name}${star}</b></td>
          <td>${m.passed_gate ? '<span class="good">✅</span>' : '<span class="warn">❌</span>'}</td>
          <td class="num">${m.cv_score.toFixed(3)}</td>
          <td class="num ${clsColor(m.full.cagr)}">${fmtPct(m.full.cagr)}</td>
          <td class="num neg">${(m.full.max_drawdown*100).toFixed(2)}%</td>
          <td class="num">${m.full.sharpe.toFixed(2)}</td>
          <td class="num">${m.full.calmar.toFixed(2)}</td>
          <td class="num ${clsColor(m.oos.cagr)}">${fmtPct(m.oos.cagr)}</td>
          <td class="num neg">${(m.oos.max_drawdown*100).toFixed(2)}%</td>
          <td class="num">${fmtPct(m.delay_35.full_cagr_p50)}</td>
          <td class="num">${fmtPct(m.delay_35.oos_cagr_p50)}</td>
          <td class="num">${fmtPct(m.next_open_oos.cagr)}</td>
          <td class="num">${fmtPct(m.slippage_2x_full.cagr)}</td>
          <td class="num">${fmtRec(m.full)}</td>
          <td class="num">${fmtOpFreq(m.full)}</td>
        </tr>`;
      }).join("")}</tbody></table>`;
  };
  renderAwTable("aw-daily-table", "daily");
  renderAwTable("aw-weekly-table", "weekly");
  document.getElementById("aw-params-pre").textContent = JSON.stringify({ daily_winner: dw.params, weekly_winner: ww.params }, null, 2);
}

let coreCmpWin = "12y";

const CORE_CMP_DATA = {
  "8y": {
    label: "近 8 年统一同窗：2019-01-02 ~ 2026-12-21（1,933 个交易日 · 100% 真实场内 ETF + 真实个股）｜ ② 与 ④ 日收益相关性 r = 0.256",
    note: "<b>说明：</b>近 8 年未遇 2015 级 A 股系统性流动性崩盘，因此 ④ 的急杀熔断在 2019–2026 为 <b>0 误伤</b>；<b>④ 与 ⑤ 均已按中国结算严格 FIFO 差异化红利税（≤30天20% / 31–365天10% / &gt;365天0%，19年综合有效税率 10.01%）实扣税后收益</b>；⑤ 实盘按 60/40(±10%) 偏离再平衡（含 15bps 真实成本），近 8 年仅触发 2 次即达 <b>+24.39% / -11.23% / 卡玛 2.17</b>。修复天数指从最大回撤谷底重回前高所用交易日。<b>波动率</b>衡量日常颠簸；<b>夏普比率</b>=年化平均收益÷波动率；<b>卡玛比率</b>=CAGR÷|最大回撤|。",
    rows: [
      { cls: "", name: "② 周频冠军 M4", cagr: "+24.70%", mdd: "-13.95%", rec: "193 交易日", vol: "16.94%", sh: "1.39", cal: "1.77", freq: "6.7 交易日 (~10天)", ord: "2.83 笔", hold: "2.35 只" },
      { cls: "", name: "④ 高股息 Top4 (双护盾·含息税后)", cagr: "+22.69%", mdd: "-18.02%", rec: "82 交易日", vol: "18.08%", sh: "1.22", cal: "1.26", freq: "11.8 交易日 (~18天)", ord: "3.11 笔", hold: "3.41 只" },
      { cls: "row-combo-hi", name: "★ ⑤ 双核 50/50 (实盘 · 60/40再平衡·税后)", cagr: "+24.39%", mdd: "-11.23%", rec: "62 交易日", vol: "14.04%", sh: "1.62", cal: "2.17", freq: "4.5 交易日 (~7天)", ord: "3.10 笔", hold: "5.76 只" },
      { cls: "row-combo-alt", name: "★ ⑤ 双核 50/50 (每日再平衡参考·税后)", cagr: "+24.40%", mdd: "-11.96%", rec: "66 交易日", vol: "13.82%", sh: "1.65", cal: "2.04", freq: "同上 (+日再平衡)", ord: "3.10 笔", hold: "5.76 只" },
      { cls: "", name: "基准 · 纳指 ETF (513100)", cagr: "+23.22%", mdd: "-28.57%", rec: "106 交易日", vol: "24.10%", sh: "0.99", cal: "0.81", freq: "静态持有", ord: "—", hold: "1 只" },
      { cls: "", name: "基准 · 纳斯达克 IXIC (美元)", cagr: "+18.82%", mdd: "-36.40%", rec: "281 交易日", vol: "23.81%", sh: "0.84", cal: "0.52", freq: "静态持有", ord: "—", hold: "1 只" },
      { cls: "", name: "基准 · 沪深300指数", cagr: "+3.92%", mdd: "-45.60%", rec: "未收回(547天+)", vol: "18.98%", sh: "0.30", cal: "0.09", freq: "静态持有", ord: "—", hold: "1 只" },
    ],
  },
  "12y": {
    label: "12.5 年真实场内统一同窗：2014-07-01 ~ 2026-12-21（3,034 个交易日 · 覆盖 2015股灾 / 2016熔断 / 2018熊市 / 2020疫情 / 2022加息）",
    note: "<b>关键升级效果（已扣严格 FIFO 红利税与 15bps 成本）：</b>④ 双护盾税后 <b>+23.32% / -25.12%</b>（旧单护盾 -37.44%）；<b>⑤ 实盘按 60/40(±10%) 偏离再平衡仅需操作 2 次</b>，税后达 <b>+23.26% / -13.73% / 修复仅 69 交易日 / 卡玛 1.69</b>（系统已内置邮件头自动预警）。注：2014–2016 缺东财官方净值故 QDII 溢价默认 0%，2020-09 前短融空仓按 0% 保守计息；早期 ④ 蓝筹池存在一定幸存者偏差。",
    rows: [
      { cls: "", name: "② 周频冠军 M4 (原版不动)", cagr: "+22.33%", mdd: "-20.21%", rec: "229 交易日", vol: "16.39%", sh: "1.31", cal: "1.11", freq: "6.8 交易日 (~10天)", ord: "2.78 笔", hold: "2.30 只" },
      { cls: "", name: "④ 高股息 Top4 (双护盾·含息税后)", cagr: "+23.32%", mdd: "-25.12%", rec: "151 交易日", vol: "17.59%", sh: "1.28", cal: "0.93", freq: "11.6 交易日 (~18天)", ord: "3.06 笔", hold: "3.23 只" },
      { cls: "row-combo-hi", name: "★ ⑤ 双核 50/50 (实盘 · 60/40再平衡·税后)", cagr: "+23.26%", mdd: "-13.73%", rec: "69 交易日", vol: "13.65%", sh: "1.60", cal: "1.69", freq: "4.6 交易日 (~7天)", ord: "3.06 笔", hold: "5.53 只" },
      { cls: "row-combo-alt", name: "★ ⑤ 双核 50/50 (每日再平衡参考·税后)", cagr: "+23.46%", mdd: "-13.86%", rec: "69 交易日", vol: "13.60%", sh: "1.62", cal: "1.69", freq: "同上 (+日再平衡)", ord: "3.06 笔", hold: "5.53 只" },
      { cls: "", name: "基准 · 纳指 ETF (513100)", cagr: "+19.69%", mdd: "-28.57%", rec: "106 交易日", vol: "22.06%", sh: "0.93", cal: "0.69", freq: "静态持有", ord: "—", hold: "1 只" },
      { cls: "", name: "基准 · 纳斯达克 IXIC (美元)", cagr: "+15.40%", mdd: "-36.40%", rec: "281 交易日", vol: "21.38%", sh: "0.78", cal: "0.42", freq: "静态持有", ord: "—", hold: "1 只" },
      { cls: "", name: "基准 · 沪深300指数", cagr: "+5.21%", mdd: "-46.70%", rec: "1201 交易日", vol: "21.42%", sh: "0.34", cal: "0.11", freq: "静态持有", ord: "—", hold: "1 只" },
    ],
  },
  "19y": {
    label: "19 年超长全周期：2008-01-02 ~ 2026-12-21（4,610 个交易日 · 额外覆盖 2008 全球金融危机与 2011–2014 四年慢熊）",
    note: "<b>口径透明披露：</b>2014-07 ~ 2026-12 为 100% 真实场内 ETF + 个股；2008-01 ~ 2014-06 段中 ④ 为真实个股（已修复 23 次送转股除权，存在一定龙头幸存者偏差），② 用同期人民币折算的 <b>QQQ / SPY / GLD</b> 及沪深300/中证500/上证50/红利ETF 代理（空仓 0% 保守计息）。<b>④ 与 ⑤ 均已按中国结算严格 FIFO 差异化红利税实扣（有效税率 10.01%）；19 年 7 次熔断 7 战 7 胜、0 踏空误伤；⑤ 实盘 60/40 再平衡仅触发 2 次（+16.76% / -14.72% / 修复 118 天）。</b>",
    rows: [
      { cls: "", name: "② 周频冠军 M4 (原版不动)", cagr: "+16.80%", mdd: "-22.82%", rec: "134 交易日", vol: "16.29%", sh: "1.04", cal: "0.74", freq: "7.0 交易日 (~11天)", ord: "2.63 笔", hold: "2.16 只" },
      { cls: "", name: "④ 高股息 Top4 (双护盾·含息税后)", cagr: "+16.18%", mdd: "-25.12%", rec: "151 交易日", vol: "15.89%", sh: "1.02", cal: "0.64", freq: "11.0 交易日 (~17天)", ord: "2.88 笔", hold: "2.99 只" },
      { cls: "row-combo-hi", name: "★ ⑤ 双核 50/50 (实盘 · 60/40再平衡·税后)", cagr: "+16.76%", mdd: "-14.72%", rec: "118 交易日", vol: "12.97%", sh: "1.26", cal: "1.14", freq: "4.5 交易日 (~7天)", ord: "2.89 笔", hold: "5.16 只" },
      { cls: "row-combo-alt", name: "★ ⑤ 双核 50/50 (每日再平衡参考·税后)", cagr: "+17.03%", mdd: "-13.86%", rec: "69 交易日", vol: "12.90%", sh: "1.28", cal: "1.23", freq: "同上 (+日再平衡)", ord: "2.89 笔", hold: "5.16 只" },
      { cls: "", name: "基准 · 纳指 (QQQ人民币+513100)", cagr: "+15.64%", mdd: "-52.48%", rec: "500 交易日", vol: "22.98%", sh: "0.75", cal: "0.30", freq: "静态持有", ord: "—", hold: "1 只" },
      { cls: "", name: "基准 · 纳斯达克 IXIC (美元)", cagr: "+13.15%", mdd: "-51.39%", rec: "429 交易日", vol: "22.67%", sh: "0.66", cal: "0.26", freq: "静态持有", ord: "—", hold: "1 只" },
      { cls: "", name: "基准 · 沪深300指数", cagr: "-1.63%", mdd: "-71.60%", rec: "2987 交易日", vol: "24.42%", sh: "0.06", cal: "-0.02", freq: "静态持有", ord: "—", hold: "1 只" },
    ],
  },
};

function setCoreCmpWin(w) {
  coreCmpWin = w;
  ["8y", "12y", "19y"].forEach(k => {
    const b = document.getElementById("cmp-btn-" + k);
    if (b) b.classList.toggle("active", k === w);
  });
  renderCoreCmpTable();
}

function renderCoreCmpTable() {
  const el = document.getElementById("core-compare-table");
  const noteEl = document.getElementById("core-compare-note");
  if (!el || !noteEl) return;
  const cfg = CORE_CMP_DATA[coreCmpWin] || CORE_CMP_DATA["12y"];
  el.innerHTML = `<div style="font-size:0.78rem;color:#93c5fd;margin-bottom:8px;font-weight:600;">${cfg.label}</div>
    <table style="font-size:0.79rem;">
      <thead><tr>
        <th>策略 / 基准</th><th class="num">年化收益</th><th class="num">最大回撤</th><th class="num">回撤修复</th>
        <th class="num">年化波动</th><th class="num">夏普比率</th><th class="num">卡玛比率</th>
        <th class="num">平均调仓频率</th><th class="num">每次笔数</th><th class="num">平均持仓</th>
      </tr></thead>
      <tbody>${cfg.rows.map(r => `<tr class="${r.cls}">
        <td style="white-space:nowrap;"><b>${r.name}</b></td>
        <td class="num ${r.cagr.startsWith('-') ? 'neg' : 'pos'}"><b>${r.cagr}</b></td>
        <td class="num neg"><b>${r.mdd}</b></td>
        <td class="num">${r.rec}</td>
        <td class="num">${r.vol}</td>
        <td class="num"><b>${r.sh}</b></td>
        <td class="num"><b>${r.cal}</b></td>
        <td class="num">${r.freq}</td>
        <td class="num">${r.ord}</td>
        <td class="num">${r.hold}</td>
      </tr>`).join("")}</tbody></table>`;
  noteEl.innerHTML = cfg.note;
}

function renderGuideSection() {
  const mp = DATA.multi_paper || {};
  const accts = mp.accounts || {};
  const ah = (DATA.ah_monthly && DATA.ah_monthly.state) ? DATA.ah_monthly.state : {};
  const ahVal = (DATA.ah_monthly && DATA.ah_monthly.validation) ? DATA.ah_monthly.validation : {};
  const ahTop = (ah.signals || []).filter(s => Number(s.target_weight || 0) >= 0.01);
  const aw = DATA.all_weather || {};
  const dw = aw.models && aw.winners ? aw.models.daily[aw.winners.daily.family] : null;
  const ww = aw.models && aw.winners ? aw.models.weekly[aw.winners.weekly.family] : null;
  const cd = DATA.csi_dividend || {};
  const s15Full = (cd.strategies && cd.strategies.s15) ? cd.strategies.s15.metrics_close.full : null;
  const s15Oos = (cd.strategies && cd.strategies.s15) ? cd.strategies.s15.metrics_close.oos : null;
  const ahTrueFull = (ahVal.portfolio_true_tr && ahVal.portfolio_true_tr.full_strategy) ? ahVal.portfolio_true_tr.full_strategy : null;
  const ahTrueOos = (ahVal.portfolio_true_tr && ahVal.portfolio_true_tr.oos_strategy) ? ahVal.portfolio_true_tr.oos_strategy : null;
  const ahHfqFull = (ahVal.portfolio && ahVal.portfolio.full_strategy) ? ahVal.portfolio.full_strategy : null;

  const fmtHold = (sid) => {
    const a = accts[sid];
    if (!a || !a.positions || a.positions.length === 0) return "100% 现金";
    const parts = a.positions.map(p => `${p.name}(${p.code.slice(2)}) ${p.weight_pct.toFixed(0)}%`);
    const cashPct = a.equity > 0 ? Math.max(0, a.cash / a.equity * 100) : 0;
    if (cashPct >= 2) parts.push(`现金 ${cashPct.toFixed(0)}%`);
    return parts.join(" + ");
  };
  const ahHoldTxt = ahTop.length
    ? ahTop.map(s => `${s.name} ${(Number(s.target_weight)*100).toFixed(0)}%`).join(" + ")
    : "待初始化";

  const ovRows = [
    [
      "① 日频冠军 M1",
      "全球多资产动量进攻 + 溢价套利",
      "多只宽基/美股/黄金/短融 ETF",
      "每天尾盘检查（平均约4天动1次）",
      dw ? `[17–26] ${fmtPct(dw.full.cagr)} / ${(dw.full.max_drawdown*100).toFixed(1)}% (OOS ${fmtPct(dw.oos.cagr)})` : "+19.0% / -19.1%",
      "1万起（低门槛）",
      fmtHold("m1_daily"),
    ],
    [
      "② 周频冠军 M4",
      "省心核卫配置 + 平滑降波动（原版不动）",
      "同上（核心仓位 + 卫星轮动）",
      "每周检查1次（平均约6.8天动1次）",
      "8年 +24.7%/-14.0%<br/>12.5年 +22.3%/-20.2%<br/>19年 +16.8%/-22.8%",
      "1万起（低门槛）",
      fmtHold("m4_weekly"),
    ],
    [
      "③ 红利冠军 S15",
      "中证红利指数估值/拥挤度波段",
      "中证红利 ETF (515180) + 现金",
      "日频信号（平均约6天调1次）",
      s15Full ? `[13–26] ${fmtPct(s15Full.cagr)} / ${(s15Full.max_drawdown*100).toFixed(1)}% (OOS ${fmtPct(s15Oos.cagr)})` : "+14.2% / -21.1%",
      "1万起（极简单）",
      fmtHold("s15_dividend"),
    ],
    [
      "④ 高股息 Top4(双护盾)",
      "央国企 Top4 + MA120慢熊半仓 + 20股池下行波动急杀熔断",
      "A股 7 行业 20 龙头中选 Top4 (≤2只/行业)",
      "每20交易日(月度) + 双护盾/排雷/止盈",
      "8年 +22.7%/-18.0%<br/>12.5年 +23.3%/-25.1%<br/>19年 +16.2%/-25.1%<br/><span style='font-size:0.72rem;color:#94a3b8;'>(均已扣FIFO红利税)</span>",
      "3万–5万+（贪心凑整减少现金拖累）",
      ahHoldTxt + (ah.dvol_breaker_active ? " [🚨急杀熔断0%]" : (ah.shield_active ? " [🛡️广度护盾半仓]" : "")),
    ],
    [
      "⭐⑤ 双核组合 50/50",
      "跨资产低相关合成（进攻+防回撤主力）",
      "50% ②周频冠军M4 + 50% ④高股息Top4(双护盾)",
      "随 ②、④ 各自节奏同步合成",
      "8年 +24.4%/-11.2% (Sh 1.62)<br/>12.5年 +23.3%/-13.7% (Sh 1.60)<br/>19年 +16.8%/-14.7% (Sh 1.26)",
      "无独立持仓（按总资金对半分跟 ② 和 ④）",
      "纯加权合成曲线 · 无独立持仓",
    ],
  ];

  document.getElementById("guide-overview-table").innerHTML = `<table style="font-size:0.79rem;">
    <thead><tr><th>策略</th><th>核心定位</th><th>投资标的</th><th>调仓节奏</th><th>历史年化 / 最大回撤</th><th>建议资金</th><th>当前最新持仓</th></tr></thead>
    <tbody>${ovRows.map(r => `<tr>
      <td style="white-space:nowrap;"><b>${r[0]}</b></td>
      <td style="white-space:normal;min-width:110px;">${r[1]}</td>
      <td style="white-space:normal;min-width:120px;">${r[2]}</td>
      <td style="white-space:normal;min-width:115px;">${r[3]}</td>
      <td style="white-space:normal;min-width:130px;"><b>${r[4]}</b></td>
      <td style="white-space:normal;min-width:95px;">${r[5]}</td>
      <td style="white-space:normal;min-width:185px;font-size:0.76rem;color:#cbd5e1;">${r[6]}</td>
    </tr>`).join("")}</tbody></table>`;

  const cards = [
    {
      cls: "g-m1",
      title: "① 日频冠军 M1（M1-SlopeR2 + 智能溢价替代）",
      tag: "敏捷进攻 · 平均 4.1 天动 1 次",
      plain: "每天收盘前 15 分钟快速“扫一眼”市场：<b>哪个资产涨得又稳又顺，就重仓买哪个；如果全场都在跌，就立刻躲进短融 ETF（511360）像货币基金一样稳稳收息。</b>更聪明的一点是：当你看中的纳指 ETF 被炒出高溢价（买贵了）时，它会自动改买溢价更低的标普 500 或其他同类 ETF，不给高溢价当接盘侠。",
      rules: [
        "<b>看趋势强弱（Slope × R²）</b>：算近 20 天对数价格斜率乘以拟合度 R²，专门挑“稳步上涨、不乱抖”的标的；同时要求站稳 40 日均线且 RSRS 择时指标不发空头警报（买入阈值 -0.35 / 卖出阈值 -0.80）。",
        "<b>防换手抖动</b>：新标的必须比当前持仓分数高出至少 15%（switch_margin=0.15），且最短持有 3 天才允许切换。",
        "<b>智能溢价风控</b>：当纳指 ETF 相对标普 500 的溢价差超过 3%，或绝对溢价超过 14% 时，自动切换到更便宜的替代品。",
        "<b>波动率控仓</b>：目标年化波动率 14%（用下行波动率衡量，涨得猛不乱砍仓，跌得狠迅速降仓），多余资金放进短融 ETF（511360）防御。",
      ],
      pros: "牛市抓主升浪快、熊市反应极迅速、能长期跑赢静态持有纳指并显著降低回撤。",
      cons: "相对其他三套换手更高、交易次数更多，需要愿意在工作日尾盘配合跟单（但支持 35% 概率延到次日开盘补单，依然稳健）。",
    },
    {
      cls: "g-m4",
      title: "② 周频冠军 M4（自适应核卫：风控核 + M1 卫）",
      tag: "最省心主力 · 平均 6.8 天动 1 次",
      plain: "如果你不想每天盯着调仓，这就是最舒服的一套：<b>把钱分成“35% 长期核心底仓 + 65% 灵活机动仓”。</b>平时只每周五（或满 5 个交易日）看一次盘：顺风时核心仓和机动仓一起享受美股/黄金等大趋势；逆风时迅速收紧风险、切回短融 ETF 躺平。可以理解成“M1 的稳重版大哥”。",
      rules: [
        "<b>35% 核心仓 + 65% 卫星仓</b>：核心仓位负责拿住长期复利（避免频繁卖飞），卫星仓沿用 M1 的趋势平滑打分与智能溢价替代机制。",
        "<b>周频节奏</b>：只在每周五或距离上次评估满 5 个交易日时触发调仓检查，工作日其它时间静默持有。",
        "<b>更平滑的参数</b>：采用 30 日均线 + 目标年化波动率 18% + 同样的智能溢价替代规则（溢价差 >3% 或绝对溢价 >14% 自动绕道）。",
        "<b>安全底座</b>：进攻条件不成立时自动回退至短融 ETF（511360），几乎不白白浪费资金时间价值。",
      ],
      pros: "历史夏普比率和卡玛比率在 ETF 赛道最高，回撤（-16.0%）和修复天数（70天）远优于 M1，而且一周只看一次非常省心。",
      cons: "遇到周中突然暴跌时，要等到周五调仓日才动作，极端急跌那几天的瞬间反应比日频 M1 慢半拍。",
    },
    {
      cls: "g-s15",
      title: "③ 红利冠军 S15（高持仓 ML 与拥挤度双核 + PE 护盾）",
      tag: "红利指数波段 · 极简单只买 1 只 ETF",
      plain: "专门治“买红利总怕买在抱团高点站岗”的病。它<b>只操作 1 只标的——中证红利 ETF（515180）和现金</b>。平时大部分时间安心拿着吃股息；只有当全市场资金扎堆狂买红利（交易太拥挤）或者市盈率涨得偏贵时，才阶段性把仓位降下来避险，等大家降温、价格便宜了再接回来。",
      rules: [
        "<b>双核打分（各占 50%）</b>：① <b>拥挤度内核</b>（监控成交额/波动率拥挤分位，高位 >82% 减仓避险，低位 <30% 放心加仓）；② <b>正则化线性模型（Ridge）</b>结合过去 900 天量价与估值特征动态调仓。",
        "<b>PE 估值护盾</b>：当红利指数整体 PE-TTM 超过 10.5 倍时自动启动仓位保护，防止在高估值区域硬扛下跌。",
        "<b>实盘映射</b>：研究回测基于中证红利全收益指数（H00922，含分红再投资），实盘模拟盘对应流动性最好的场内中证红利 ETF（515180）。",
      ],
      pros: "标的极致简单（只有 1 只 ETF），与美股/纳指相关性低，能给整个组合提供很好的分散缓冲；长期大幅跑赢静态死拿中证红利指数。",
      cons: "本质仍是单市场 A 股红利策略，没有短融/美股替代选项；遇到 A 股系统性下跌时仍会有回撤（历史最大约 -21%）。",
    },
    {
      cls: "g-ah",
      title: "④ 高股息 Top4/Cap2 + 双护盾（MA120广度 + 20股池下行波动急杀熔断）",
      tag: "小资金友好 · 月度低频 + 慢熊/急杀双盾",
      plain: "相比上一版单护盾，这次专为防范 2008/2015 级流动性踩踏升级为<b>「双护盾」</b>：① <b>慢熊护盾</b>（站上半年线 &lt;35% → 权益减半至 50%）；② <b>急杀熔断</b>（20 只高股息龙头池自身 20 日下行波动率 &gt;24% → 立即清仓避险至 0%，回落至 &lt;18% 自动恢复，<b>零外部指数依赖、19 年 7 战 7 胜且近 8 年 0 误伤</b>）。",
      rules: [
        "<b>排雷硬门（公告日严格因果）</b>：股息率 ≥2.0% 且分红同比 >-40%；非银行要求 ROE >5%、OCF/净利 >0.5、净利同比 >-30%；银行要求 ROE >6%、净利同比 >-18%。",
        "<b>三支柱等权打分（1/3 + 1/3 + 1/3）</b>：① <b>价值安全垫</b>（股息-10Y国债利差 + ROE/PB + 自身 3 年股息分位）；② <b>质量与成长</b>（ROE + 1年分红增速）；③ <b>机构平滑趋势</b>（120日 Slope×R² + 均线健康度）。",
        "<b>双护盾风控</b>：① MA120 慢熊广度 &lt;35% → 权益缩至 50%；② 内生 20 股池 20日下行波动率 &gt;24% → 熔断至 0% 现金（回落 &lt;18% 解除）；超涨失光环（90日涨≥30%且3年分位≤20%）减半轮换。",
        "<b>真实整数手贪心凑整</b>：主分配后若仍有余钱，最多 4 轮优先补买 1 手最欠配的目标股，提升 3 万–10 万资金利用率。",
      ],
      pros: "已严格扣减中国结算 FIFO 红利税（≤30天20% / 31–365天10% / &gt;365天0%，综合有效税率 ~10.0%）：12.5年含息税后 <b>+23.32% / -25.12%</b>（夏普 1.28）；19年全周期 <b>+16.18% / -25.12%</b>。",
      cons: "① 20 龙头池早期存在一定幸存者偏差；② 熔断空仓时若遇极端 V 型急弹可能有轻微踏空；③ 实盘模拟盘已内置 FIFO 批次红利税自动补扣（不影响 2026-12-18 既有持仓）。",
    },
    {
      cls: "g-combo",
      title: "⭐⑤ 双核组合 50/50（50% 周频冠军 M4 原版 + 50% 高股息 Top4 双护盾）",
      tag: "纯加权合成曲线 · 无独立持仓",
      plain: "这是把仓库里最互补的两台“发动机”拼在一起的<b>王牌主力组合</b>：一半交给<b>② 周频冠军 M4</b>（主抓美股/黄金/全球趋势，自带跨市场风控），另一半交给<b>④ 高股息 Top4(双护盾)</b>（主抓 A 股央国企高息蓝筹，慢熊半仓、急杀清仓）。两者 12.5 年日收益相关性仅 <b>0.29</b>——19 年跨 6 轮股灾最大回撤锁死在 <b>-13.8% ~ -14.8%</b>。",
      rules: [
        "<b>合成公式（无独立账户/持仓/交易记录）</b>：每日权益 = <b>0.5 × ② 周频冠军 M4 净值 + 0.5 × ④ 高股息 Top4(双护盾) 净值</b>，统一自 2026-12-18 的 100,000 元起步。",
        "<b>三套周期全验证（60/40 实盘再平衡 · 已扣 15bps 成本与 FIFO 红利税）</b>：<b>近 8 年</b> +24.39% / -11.23% (Sh 1.62, Cal 2.17)；<b>12.5 年真实场内</b> +23.26% / -13.73% (Sh 1.60, Cal 1.69)；<b>19 年全周期</b> +16.76% / -14.72% (Sh 1.26, Cal 1.14)——三个周期均仅触发 <b>2 次</b>再平衡。",
        "<b>60/40 失衡自动预警（省心再平衡）</b>：偏离 60/40 才调回 50/50——触发后模拟盘自动扣除 15bps 成本并按 50/50 复位，邮件头与顶部横幅同步提醒。",
        "<b>怎么照着实盘做？</b>：按总资金大致<b>一半跟 ② M4（ETF）、一半跟 ④ 高股息 Top4（个股）</b>即可；平均约 <b>4.5–4.6 交易日（~7 天）动 1 次手、每次 ~3 笔单、平时持仓 ~5–6 只标的</b>。",
      ],
      pros: "② 跨市场逃险 + ④ 双护盾防踩踏，19 年横跨 2008/2015/2018/2020/2022 全部重大危机，回撤仅为纳指（-52.5%）的四分之一。",
      cons: "① 60/40 实盘再平衡与理论每日再平衡年化仅差 ~0.02%–0.27%（几乎无损耗）；② 2008–2014 段含指数代理与龙头幸存者偏差，实盘预期请留安全边际。",
    },
  ];

  document.getElementById("guide-cards").innerHTML = cards.map(c => `
    <div class="guide-card ${c.cls}">
      <div class="guide-title">
        <span>${c.title}</span>
        <span class="guide-tag">${c.tag}</span>
      </div>
      <div class="guide-sec">
        <div class="guide-sec-lbl">🗣️ 用人话讲（30 秒听懂）</div>
        <div class="guide-plain">${c.plain}</div>
      </div>
      <div class="guide-sec">
        <div class="guide-sec-lbl">⚙️ 具体操作规则与参数（透明可核查）</div>
        <ul class="guide-list">${c.rules.map(x => `<li>${x}</li>`).join("")}</ul>
      </div>
      <div class="guide-proscons">
        <div class="guide-pc-box pro"><b style="color:#86efac;">✅ 核心优势</b><div style="margin-top:3px;color:#cbd5e1;">${c.pros}</div></div>
        <div class="guide-pc-box con"><b style="color:#fcd34d;">⚠️ 诚实局限 / 注意事项</b><div style="margin-top:3px;color:#cbd5e1;">${c.cons}</div></div>
      </div>
    </div>
  `).join("");
  renderCoreCmpTable();
}

function renderAhSection() {
  const ah = (DATA.ah_monthly && DATA.ah_monthly.state) ? DATA.ah_monthly.state : {};
  const val = (DATA.ah_monthly && DATA.ah_monthly.validation) ? DATA.ah_monthly.validation : {};
  const sigs = ah.signals || [];
  const topH = sigs.filter(s => Number(s.target_weight || 0) >= 0.01);
  const macro = ah.macro || {};
  const cn10y = Number(macro.cn10y || 0);
  const avgDy = topH.length ? (topH.reduce((a, x) => a + Number(x.dy_pct || 0), 0) / topH.length) : 0;
  const nSec = new Set(topH.map(x => x.sector)).size;
  const bPct = Number(ah.breadth_pct ?? 100);
  const bCnt = Number(ah.breadth_above_count ?? 20);
  const shOn = Boolean(ah.shield_active);
  const dvPct = Number(ah.pool_dvol20_pct ?? 0);
  const brkOn = Boolean(ah.dvol_breaker_active);

  document.getElementById("ah-kpis").innerHTML = [
    [`10年期中国国债 (${macro.bond_date || "-"})`, `${cn10y.toFixed(2)}%`, "无风险利率锚（计算股债利差）"],
    [`当前 Top${topH.length} 平均股息率`, `${avgDy.toFixed(2)}%`, `相对国债利差 +${(avgDy - cn10y).toFixed(2)}% · 覆盖 ${nSec}/7 行业`],
    [`MA120 慢熊广度护盾 (<35%降半仓)`, `${bPct.toFixed(0)}% (${bCnt}/20)`, shOn ? "🛡️ 当前触发防御半仓(50%权益)" : "🟢 当前满仓进攻(100%权益)"],
    [`20股池下行波动熔断 (>24%清仓/<18%恢复)`, `${dvPct.toFixed(2)}%`, brkOn ? "🚨 当前触发急杀熔断(0%权益)" : "🟢 当前波动正常（无误伤）"],
    [`月度调仓倒计时 (20交易日)`, `距下次 ${ah.days_to_next_rebal ?? "-"} 天`, `上次调仓: ${ah.last_rebal_date || "-"}`],
  ].map(([l, v, s]) => `<div class="card" style="margin-bottom:0"><div class="kpi-label">${l}</div><div class="kpi-val" style="font-size:1.15rem">${v}</div><div class="kpi-sub">${s}</div></div>`).join("");

  document.getElementById("ah-summary-box").innerHTML =
    `<b>模型名称：</b>${ah.model_name || "V5 + 鳄鱼两精华 · Top4/Cap2 + 双护盾(广度+急杀熔断 · 20交易日)"} &nbsp;|&nbsp; ` +
    `<b>信号日期：</b>${ah.last_signal_date || "-"} &nbsp;|&nbsp; <b>更新时间：</b>${ah.updated_at_bjt || "-"} BJT<br/>` +
    `<span style="color:var(--muted)">核心组合: 1/3价值安全垫(含自身3年股息分位) + 1/3分红质量 + 1/3平滑趋势 | Top4/Buf7/Cap2 + 双护盾(MA120广度&lt;35%→50%半仓；20股池20日下行波动&gt;24%→0%清仓/&lt;18%恢复) + 超涨减半轮换。</span>`;

  if (!sigs.length) {
    document.getElementById("ah-signals-table").innerHTML = `<div class="empty-msg">尚未生成高股息20龙头实时信号（请运行 scripts/run_ah_signals.py）。</div>`;
  } else {
    document.getElementById("ah-signals-table").innerHTML = `<table style="font-size:0.78rem;">
      <thead><tr>
        <th style="padding:6px 6px;">#</th>
        <th style="padding:6px 6px;">标的 / 行业</th>
        <th class="num" style="padding:6px 6px;">现价</th>
        <th style="padding:6px 6px;">状态</th>
        <th class="num" style="padding:6px 6px;">权重</th>
        <th class="num" style="padding:6px 6px;">10万/1万</th>
        <th class="num" style="padding:6px 6px;">股息(分位)</th>
        <th class="num" style="padding:6px 6px;">90日</th>
        <th style="padding:6px 6px;text-align:center;">价/质/趋</th>
        <th style="padding:6px 6px;">拆解与排雷</th>
      </tr></thead>
      <tbody>${sigs.map(s => {
        const w = Number(s.target_weight || 0);
        const bg = w >= 0.01 ? "background:rgba(239,68,68,0.08);box-shadow:inset 3px 0 0 #ef4444;" : (!s.fund_ok ? "background:rgba(153,27,27,0.12);box-shadow:inset 3px 0 0 #991b1b;" : "");
        const rStr = String(s.reason || "");
        const tBadge = rStr.includes("双均线多头") ? '<span class="tag-inline tag-bull">多头</span>' : (rStr.includes("单均线震荡") ? '<span class="tag-inline tag-mid">震荡</span>' : '<span class="tag-inline tag-weak">弱势</span>');
        const flagBadges = (!s.fund_ok ? `<span class="tag-inline tag-trap">🚫${(s.fail_reasons || []).join("·") || "排雷"}</span>` : "") + (s.is_trimmed ? '<span class="tag-inline tag-hot">✂️超涨减半</span>' : (s.overheated && s.fund_ok ? '<span class="tag-inline tag-hot">⚠️过热不追</span>' : ""));
        const pbTxt = (s.pb !== null && s.pb !== undefined) ? `PB ${Number(s.pb).toFixed(2)}` : "PB -";
        const roeTxt = (s.roe !== null && s.roe !== undefined) ? `ROE ${Number(s.roe).toFixed(1)}%` : "ROE -";
        const line1 = `利差 ${Number(s.div_spread) >= 0 ? "+" : ""}${Number(s.div_spread).toFixed(2)}% · 分红同比 ${Number(s.dps_yoy_pct) >= 0 ? "+" : ""}${Number(s.dps_yoy_pct).toFixed(0)}% · ${pbTxt} · ${roeTxt}`;
        const line2 = `Slope×R² ${Number(s.slope_r2) >= 0 ? "+" : ""}${Number(s.slope_r2).toFixed(2)} · 波动 ${Number(s.vol60_pct).toFixed(1)}%${tBadge}${flagBadges}`;
        return `<tr style="${bg}">
          <td style="padding:6px 6px;"><b>${s.rank}</b></td>
          <td style="padding:6px 6px;white-space:normal;min-width:96px;"><b>${s.name}</b><br/><span style="color:var(--muted);font-size:0.71rem">${s.symbol}·${s.sector}</span></td>
          <td class="num" style="padding:6px 6px;">${Number(s.price).toFixed(2)}<br/><span class="${clsColor(s.chg_pct)}" style="font-size:0.71rem">${s.chg_pct >= 0 ? "+" : ""}${Number(s.chg_pct).toFixed(2)}%</span></td>
          <td style="padding:6px 6px;"><span class="pill-sm" style="background:${s.color || '#64748b'};">${s.tier_cn}</span></td>
          <td class="num" style="padding:6px 6px;"><b>${(w*100).toFixed(1)}%</b></td>
          <td class="num" style="padding:6px 6px;font-size:0.72rem;">${w >= 0.01 ? `${(w*100000).toFixed(0)}<br/><span style="color:var(--muted)">${(w*10000).toFixed(0)}</span>` : "-"}</td>
          <td class="num" style="padding:6px 6px;">${Number(s.dy_pct).toFixed(2)}%<br/><span style="color:var(--muted);font-size:0.71rem">分位${s.dy_pct_rank_3y_pct ?? 50}%</span></td>
          <td class="num ${clsColor(s.ret90_pct)}" style="padding:6px 6px;">${s.ret90_pct >= 0 ? "+" : ""}${Number(s.ret90_pct ?? 0).toFixed(1)}%</td>
          <td style="padding:6px 6px;text-align:center;font-size:0.73rem;">${s.p_value_pct}/${s.p_qual_pct}/${s.p_trend_pct}</td>
          <td style="padding:6px 6px;white-space:normal;min-width:225px;font-size:0.72rem;color:#cbd5e1;line-height:1.5;"><div>${line1}</div><div style="margin-top:2px;">${line2}</div></td>
        </tr>`;
      }).join("")}</tbody></table>`;
  }

  if (val && val.portfolio) {
    const p = val.portfolio;
    const pt = val.portfolio_true_tr || {};
    const csi = val.csi_dividend_bench || {};
    const segs = [["full", "全样本 2019–2026"], ["early", "前半段 2019–2022"], ["oos", "样本外 2023–2026"]];
    document.getElementById("ah-perf-table").innerHTML = `<table>
      <thead><tr><th>区间</th><th class="num">真实含息税后年化</th><th class="num">税后夏普</th><th class="num">税后回撤</th><th class="num">保守hfq年化</th><th class="num">20股hfq</th><th class="num">中证红利(H00922)</th><th class="num">hfq夏普</th><th class="num">hfq回撤</th></tr></thead>
      <tbody>${segs.map(([k, lbl]) => {
        const ms = p[k + "_strategy"], mb = p[k + "_buy_hold"], mc = csi[k] || {};
        const mts = pt[k + "_strategy"] || {};
        return `<tr>
          <td><b>${lbl}</b></td>
          <td class="num ${clsColor(mts.cagr)}"><b>${mts.cagr !== undefined ? fmtPct(mts.cagr) : "-"}</b></td>
          <td class="num"><b>${mts.sharpe !== undefined ? Number(mts.sharpe).toFixed(2) : "-"}</b></td>
          <td class="num neg"><b>${mts.max_dd !== undefined ? (mts.max_dd*100).toFixed(2) + "%" : "-"}</b></td>
          <td class="num ${clsColor(ms.cagr)}">${fmtPct(ms.cagr)}</td>
          <td class="num">${fmtPct(mb.cagr)}</td>
          <td class="num">${mc.cagr !== undefined ? fmtPct(mc.cagr) : "-"}</td>
          <td class="num">${Number(ms.sharpe).toFixed(2)}</td>
          <td class="num neg">${(ms.max_dd*100).toFixed(2)}%</td>
        </tr>`;
      }).join("")}</tbody></table>`;

    const yrs = (pt.years) ? pt.years : (p.years || {});
    const hfqYrs = p.years || {};
    const csiYrs = csi.years || {};
    const yKeys = Object.keys(yrs).sort();
    if (yKeys.length) {
      document.getElementById("ah-years-wrap").innerHTML = `<div style="font-size:0.84rem;font-weight:600;margin-bottom:6px;">分年度收益率对比（2019–2026，5 偏移均值）</div>
      <div class="table-wrap"><table><thead><tr><th>标的</th>${yKeys.map(y => `<th class="num">${y}</th>`).join("")}</tr></thead>
      <tbody>
        <tr><td><b>Top4+双护盾(真实含息·税后)</b></td>${yKeys.map(y => `<td class="num ${clsColor(yrs[y])}"><b>${fmtPct(yrs[y], 1)}</b></td>`).join("")}</tr>
        <tr><td>Top4+双护盾(保守hfq)</td>${yKeys.map(y => `<td class="num ${clsColor(hfqYrs[y])}">${hfqYrs[y] !== undefined ? fmtPct(hfqYrs[y], 1) : "-"}</td>`).join("")}</tr>
        <tr><td>中证红利(H00922)</td>${yKeys.map(y => `<td class="num ${clsColor(csiYrs[y])}">${csiYrs[y] !== undefined ? fmtPct(csiYrs[y], 1) : "-"}</td>`).join("")}</tr>
      </tbody></table></div>`;
    }

    const offs = val.rebal_offsets || [];
    document.getElementById("ah-offset-box").innerHTML =
      `<b>防日历运气测试（月度调仓起始日偏移 0/4/8/12/16 交易日）：</b>` +
      offs.map(x => `+${x.offset}日: 含息<b>${fmtPct(x.true_cagr ?? x.cagr)}</b> / hfq ${fmtPct(x.cagr)}`).join(" · ");

    document.getElementById("ah-stress-table").innerHTML = `<table>
      <thead><tr><th>压力场景</th><th class="num">真实含息</th><th class="num">含息回撤</th><th class="num">hfq年化</th><th class="num">换手</th><th class="num">23–26含息</th></tr></thead>
      <tbody>${(val.stress_tests || []).map(r => `<tr>
        <td>${r.scenario}</td>
        <td class="num ${clsColor(r.true_cagr ?? r.cagr)}"><b>${fmtPct(r.true_cagr ?? r.cagr)}</b></td>
        <td class="num neg">${((r.true_max_dd ?? r.max_dd)*100).toFixed(2)}%</td>
        <td class="num ${clsColor(r.cagr)}">${fmtPct(r.cagr)}</td>
        <td class="num">${Number(r.turnover_yr).toFixed(1)}x</td>
        <td class="num ${clsColor(r.true_oos_cagr ?? r.oos_cagr)}">${fmtPct(r.true_oos_cagr ?? r.oos_cagr)}</td>
      </tr>`).join("")}</tbody></table>`;

    document.getElementById("ah-jk-table").innerHTML = `<table>
      <thead><tr><th>剔除行业</th><th class="num">策略年化</th><th class="num">剩余等权</th><th class="num">策略夏普</th><th class="num">剩余夏普</th></tr></thead>
      <tbody>${(val.sector_jackknife || []).map(x => `<tr>
        <td>剔除 ${x.dropped_sector}</td>
        <td class="num ${clsColor(x.strat_cagr)}"><b>${fmtPct(x.strat_cagr)}</b></td>
        <td class="num">${fmtPct(x.bh_cagr)}</td>
        <td class="num">${Number(x.strat_sharpe).toFixed(2)}</td>
        <td class="num">${Number(x.bh_sharpe).toFixed(2)}</td>
      </tr>`).join("")}</tbody></table>`;
  }
}

renderHeaderAndKpis();
renderPaperSection();
renderGuideSection();
renderAhSection();
renderBacktestSection();
renderDividendSection();
renderAllWeatherSection();
(function() {
  const h = (location.hash || "").replace("#", "");
  if (["paper", "guide", "ah", "backtest", "dividend", "allweather"].includes(h)) {
    switchTab(h);
  }
})();
</script>
</body>
</html>
"""
