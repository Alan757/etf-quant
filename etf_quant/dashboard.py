"""Generate zero-dependency self-contained HTML dashboard (docs/index.html) for V1-V5 & 10k paper account."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from typing import Any

import pandas as pd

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
    m_dec_records = m_dec_df.fillna("").iloc[::-1].head(250).to_dict(orient="records") if not m_dec_df.empty else []
    m_tr_records = m_tr_df.fillna("").iloc[::-1].head(300).to_dict(orient="records") if not m_tr_df.empty else []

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
            "accounts": m_accounts,
            "equity_curve": m_eq_records,
            "decisions": m_dec_records,
            "trades": m_tr_records,
        },
        "backtest": bt_data,
        "csi_dividend": div_data,
        "all_weather": aw_data,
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
  <title>A股 ETF 尾盘低频量化 · V1-V5与1万元模拟盘看板</title>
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
  </style>
</head>
<body>
<div class="container">
  <div class="header">
    <div>
      <div class="title">A股 ETF 尾盘低频量化 · V1–V5竞技与1万元模拟盘看板</div>
      <div class="subtitle" id="sub-meta">加载中...</div>
    </div>
    <div id="regime-badge"></div>
  </div>

  <div class="tabs">
    <button class="tab-btn active" onclick="switchTab('paper', this)">📈 10万元多策略实盘追踪</button>
    <button class="tab-btn" onclick="switchTab('backtest', this)">🧪 V1–V7 多因子回测与纳指对比</button>
    <button class="tab-btn" onclick="switchTab('dividend', this)">💎 中证红利全收益 (H00922) 16大策略 vs 双基准</button>
    <button class="tab-btn" onclick="switchTab('allweather', this)">🌐 全天候双频: 周频 vs 日频</button>
  </div>

  <!-- TAB 1: 100K MULTI-STRATEGY PAPER TRADING -->
  <div id="tab-paper">
    <div class="kpi-grid" id="paper-kpis"></div>
    <div class="signal-box" id="signal-box"></div>

    <div class="card">
      <div class="card-head">
        <div class="card-title">多策略实盘收益曲线（初始各 100,000 元 vs 纳指ETF / 标普 / 沪深300 / 红利 / IXIC）</div>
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
        <div class="card-title">当前各策略持仓明细（含 1 万元实盘等比参考金额）</div>
        <div>
          <label style="font-size:0.8rem;color:var(--muted);margin-right:6px;">筛选策略:</label>
          <select id="mp-hold-filter" onchange="renderMpHoldings()" style="background:var(--card-2);color:var(--text);border:1px solid var(--border);border-radius:6px;padding:3px 8px;font-size:0.82rem;">
            <option value="all">全部 5 个策略</option>
            <option value="m1_daily">日频冠军 M1</option>
            <option value="m4_weekly">周频冠军 M4</option>
            <option value="s15_dividend">红利冠军 S15</option>
            <option value="blend_m4_s15">稳健组合 60%M4+40%S15</option>
            <option value="v6_511360">弹性对照 V6_511360</option>
          </select>
        </div>
      </div>
      <div class="table-wrap" id="holdings-table"></div>
    </div>

    <div class="card">
      <div class="card-head">
        <div class="card-title">每次操作记录（买卖明细、成交价、佣金与已实现盈亏）</div>
        <div>
          <select id="mp-trade-filter" onchange="renderMpTrades()" style="background:var(--card-2);color:var(--text);border:1px solid var(--border);border-radius:6px;padding:3px 8px;font-size:0.82rem;">
            <option value="all">全部策略</option>
            <option value="m1_daily">日频冠军 M1</option>
            <option value="m4_weekly">周频冠军 M4</option>
            <option value="s15_dividend">红利冠军 S15</option>
            <option value="blend_m4_s15">稳健组合 60%M4+40%S15</option>
            <option value="v6_511360">弹性对照 V6_511360</option>
          </select>
        </div>
      </div>
      <div class="table-wrap" id="trades-table"></div>
    </div>

    <div class="card">
      <div class="card-head">
        <div class="card-title">每日策略判定档案（目标仓位、实际仓位、溢价差与信号理由）</div>
        <div>
          <select id="mp-dec-filter" onchange="renderMpDecisions()" style="background:var(--card-2);color:var(--text);border:1px solid var(--border);border-radius:6px;padding:3px 8px;font-size:0.82rem;">
            <option value="all">全部策略</option>
            <option value="m1_daily">日频冠军 M1</option>
            <option value="m4_weekly">周频冠军 M4</option>
            <option value="s15_dividend">红利冠军 S15</option>
            <option value="blend_m4_s15">稳健组合 60%M4+40%S15</option>
            <option value="v6_511360">弹性对照 V6_511360</option>
          </select>
        </div>
      </div>
      <div class="table-wrap" id="decisions-table"></div>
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

  <!-- TAB 2: BACKTEST -->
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
  btn.classList.add("active");
  document.getElementById("tab-paper").classList.toggle("hidden", tab !== "paper");
  document.getElementById("tab-backtest").classList.toggle("hidden", tab !== "backtest");
  document.getElementById("tab-dividend").classList.toggle("hidden", tab !== "dividend");
  document.getElementById("tab-allweather").classList.toggle("hidden", tab !== "allweather");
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
  if (!mp || !mp.strategies) return;
  document.getElementById("sub-meta").textContent =
    `10万元五策略实盘模拟 | 启动: ${mp.start_date || "待启动"} | 最新日期: ${mp.last_run_date || "待运行"} | 看板更新: ${DATA.updated_at_bjt} BJT`;
  document.getElementById("regime-badge").innerHTML = `<span class="badge badge-base">GitHub 每日14:45自动记账 · 100,000元/策略</span>`;

  const kpis = mp.strategies.map(s => {
    const a = mp.accounts[s.id] || { equity: 100000, cum_ret: 0, dd: 0, cash: 100000, regime: "CASH", positions: [] };
    const topH = (a.positions || []).map(p => `${p.name}(${p.code.slice(2)}) ${p.weight_pct.toFixed(0)}%`).join(" + ") || "100% 现金";
    return {
      label: s.name,
      val: `${Number(a.equity).toFixed(0)} 元`,
      sub: `累计 ${fmtPct(a.cum_ret)} | 回撤 ${(Number(a.dd)*100).toFixed(2)}%<br/>持仓: ${topH}`,
      cls: clsColor(Number(a.cum_ret || 0)),
    };
  });
  document.getElementById("paper-kpis").innerHTML = kpis.map(k => `
    <div class="card" style="margin-bottom:0">
      <div class="kpi-label">${k.label}</div>
      <div class="kpi-val ${k.cls}" style="font-size:1.25rem">${k.val}</div>
      <div class="kpi-sub">${k.sub}</div>
    </div>
  `).join("");

  const eqLast = (mp.equity_curve && mp.equity_curve.length > 0) ? mp.equity_curve[mp.equity_curve.length - 1] : null;
  if (eqLast) {
    document.getElementById("signal-box").innerHTML =
      `<b>基准对比 (${eqLast.date}, 初始100,000元):</b> ` +
      `纳指ETF 513100 = <b>${Number(eqLast.bench_513100||100000).toFixed(0)}</b> | ` +
      `标普500 513500 = <b>${Number(eqLast.bench_513500||100000).toFixed(0)}</b> | ` +
      `中证红利 515180 = <b>${Number(eqLast.bench_515180||100000).toFixed(0)}</b> | ` +
      `沪深300 = <b>${Number(eqLast.bench_510300||100000).toFixed(0)}</b> | ` +
      `纳指IXIC = <b>${Number(eqLast.bench_ixic||100000).toFixed(0)}</b>`;
  } else {
    document.getElementById("signal-box").innerHTML = `等待首个交易日 14:45 BJT 实盘数据记录。`;
  }
}

function drawSvgChart(svgEl, tipEl, wrapEl, cfg) {
  const { dates, series, regions, yFmt, height = 300 } = cfg;
  const W = 920, H = height, pad = { l: 64, r: 22, t: 18, b: 32 };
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
      html += `<polyline fill="none" stroke="${s.color}" stroke-width="${s.width || 2}" points="${pts}" />`;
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
    { name: "日频 M1", color: "#ef4444", width: 2.3, values: rows.map(r => Number(r.m1_daily_equity)) },
    { name: "周频 M4", color: "#0ea5e9", width: 2.3, values: rows.map(r => Number(r.m4_weekly_equity)) },
    { name: "红利 S15", color: "#10b981", width: 2.1, values: rows.map(r => Number(r.s15_dividend_equity)) },
    { name: "60/40组合", color: "#f59e0b", width: 2.2, values: rows.map(r => Number(r.blend_m4_s15_equity)) },
    { name: "V6对照", color: "#ec4899", width: 1.6, dash: "5,3", values: rows.map(r => Number(r.v6_511360_equity)) },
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
  let rows = [];
  sids.forEach(sid => {
    const a = mp.accounts[sid];
    if (!a) return;
    if (!a.positions || a.positions.length === 0) {
      rows.push(`<tr><td><b>${a.name}</b></td><td>CASH</td><td>纯现金</td><td class="num">-</td><td class="num">-</td><td class="num">-</td><td class="num">${a.cash.toFixed(2)}</td><td class="num">100.0%</td><td class="num">10000.00</td><td class="num">-</td></tr>`);
    } else {
      a.positions.forEach(h => {
        rows.push(`<tr>
          <td><b>${a.name}</b></td><td>${h.code}</td><td>${h.name}</td><td class="num">${h.shares}</td>
          <td class="num">${h.avg_cost.toFixed(4)}</td><td class="num">${h.price.toFixed(4)}</td>
          <td class="num">${h.market_value.toFixed(2)}</td><td class="num">${h.weight_pct.toFixed(1)}%</td>
          <td class="num">${h.ref_10k_rmb.toFixed(0)}</td>
          <td class="num ${clsColor(h.pnl)}">${h.pnl >= 0 ? "+" : ""}${h.pnl.toFixed(2)} (${h.pnl_pct >= 0 ? "+" : ""}${h.pnl_pct.toFixed(2)}%)</td>
        </tr>`);
      });
      if (a.cash >= 100) {
        const cw = a.equity > 0 ? a.cash / a.equity * 100 : 0;
        rows.push(`<tr style="color:var(--muted)"><td>${a.name}</td><td>CASH</td><td>可用现金</td><td class="num">-</td><td class="num">-</td><td class="num">-</td><td class="num">${a.cash.toFixed(2)}</td><td class="num">${cw.toFixed(1)}%</td><td class="num">${(a.cash/10).toFixed(0)}</td><td class="num">-</td></tr>`);
      }
    }
  });
  document.getElementById("holdings-table").innerHTML = `<table>
    <thead><tr><th>策略</th><th>代码</th><th>名称</th><th class="num">持有股数</th><th class="num">成本价</th><th class="num">现价</th><th class="num">市值(元)</th><th class="num">权重</th><th class="num">1万元参考(元)</th><th class="num">浮动盈亏</th></tr></thead>
    <tbody>${rows.join("")}</tbody></table>`;
}

function renderMpTrades() {
  const mp = DATA.multi_paper;
  const filt = document.getElementById("mp-trade-filter").value;
  const list = (mp && mp.trades ? mp.trades : []).filter(t => filt === "all" || t.strategy === filt);
  if (list.length === 0) {
    document.getElementById("trades-table").innerHTML = `<div class="empty-msg">暂无成交记录</div>`;
    return;
  }
  document.getElementById("trades-table").innerHTML = `<table>
    <thead><tr><th>日期</th><th>策略</th><th>方向</th><th>标的</th><th class="num">股数</th><th class="num">成交价</th><th class="num">金额(元)</th><th class="num">佣金</th><th class="num">已实现盈亏</th><th>原因</th></tr></thead>
    <tbody>${list.map(t => `<tr>
      <td>${t.date}</td><td><b>${t.strategy_name || t.strategy}</b></td>
      <td class="${t.action === 'BUY' ? 'pos' : 'neg'}"><b>${t.action}</b></td>
      <td>${t.name}(${String(t.code).slice(2)})</td><td class="num">${t.shares}</td>
      <td class="num">${Number(t.exec_price).toFixed(4)}</td><td class="num">${Number(t.amount).toFixed(2)}</td>
      <td class="num">${Number(t.commission).toFixed(2)}</td>
      <td class="num ${clsColor(Number(t.realized_pnl||0))}">${t.action === 'SELL' ? (Number(t.realized_pnl)>=0?"+":"") + Number(t.realized_pnl).toFixed(2) : "-"}</td>
      <td style="white-space:normal;min-width:180px;color:var(--muted)">${t.reason || ""}</td>
    </tr>`).join("")}</tbody></table>`;
}

function renderMpDecisions() {
  const mp = DATA.multi_paper;
  const filt = document.getElementById("mp-dec-filter").value;
  const list = (mp && mp.decisions ? mp.decisions : []).filter(d => filt === "all" || d.strategy === filt);
  if (list.length === 0) {
    document.getElementById("decisions-table").innerHTML = `<div class="empty-msg">暂无判定档案</div>`;
    return;
  }
  document.getElementById("decisions-table").innerHTML = `<table>
    <thead><tr><th>日期</th><th>策略</th><th>动作</th><th class="num">总资产</th><th class="num">累计</th><th>目标仓位</th><th>实际仓位</th><th class="num">513100/513500溢价差</th><th>信号说明</th></tr></thead>
    <tbody>${list.map(d => `<tr>
      <td>${d.date}</td><td><b>${d.strategy_name || d.strategy}</b></td>
      <td>${d.action_type === 'REBALANCE' ? '<span class="pos">调仓(' + d.trade_count + '笔)</span>' : '持有'}</td>
      <td class="num">${Number(d.equity).toFixed(0)}</td>
      <td class="num ${clsColor(Number(d.cum_ret))}">${fmtPct(Number(d.cum_ret))}</td>
      <td>${d.target_holding}</td><td>${d.actual_holding}</td>
      <td class="num">${Number(d.prem_513100).toFixed(1)}% / ${Number(d.prem_513500).toFixed(1)}% (${Number(d.prem_spread)>=0?"+":""}${Number(d.prem_spread).toFixed(1)}%)</td>
      <td style="white-space:normal;min-width:200px;color:var(--muted)">${d.reason || ""}</td>
    </tr>`).join("")}</tbody></table>`;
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

renderHeaderAndKpis();
renderPaperSection();
renderBacktestSection();
renderDividendSection();
renderAllWeatherSection();
</script>
</body>
</html>
"""
