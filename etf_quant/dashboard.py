"""Generate zero-dependency self-contained HTML dashboard (docs/index.html) for 7-strategy (5 live accounts + 2x 50/50 composites)."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from typing import Any

import pandas as pd

from etf_quant.ah_signal_model import AH_STATE_PATH, AH_VALIDATION_JSON_PATH
from etf_quant.hs300_div_model import (
    HS300_HOLD_ATTRIBUTION,
    HS300_STATE_PATH,
    HS300_VERIFIED_STATS,
    HS300_VERIFIED_YEARS,
)
from etf_quant.entry_index import load_entry_index_public_ref, update_and_evaluate_entry_index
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
    COMBO_ULTRA_SPEC,
    COMBO_V2_SPEC,
    EQUITY_PATH,
    MULTI_DECISIONS_PATH,
    MULTI_EQUITY_PATH,
    MULTI_STATE_PATH,
    MULTI_TRADES_PATH,
    SNAPSHOTS_PATH,
    STATE_PATH,
    STRATEGY_SPECS,
    TRADES_PATH,
)
from etf_quant.strategy8_ultra import STRATEGY8_REPORT_PATH, load_strategy8_state

BJT = timezone(timedelta(hours=8))


def _safe_read_csv(path) -> pd.DataFrame:
    if path.exists() and path.stat().st_size > 0:
        return pd.read_csv(path)
    return pd.DataFrame()


def _calc_nav_uw_info(nav_vals: list[float], dates: list[str] | None = None, start_date: str | None = None) -> dict[str, Any] | None:
    """Compute peak-to-recovery (p2r), trough-to-recovery (t2r), and max underwater days from a NAV list."""
    if not nav_vals or len(nav_vals) < 10:
        return None
    if dates and len(dates) == len(nav_vals) and start_date:
        pairs = [(d, float(v)) for d, v in zip(dates, nav_vals) if str(d)[:10] >= start_date]
        if len(pairs) < 10:
            return None
        vals = [v for _, v in pairs]
    else:
        vals = [float(v) for v in nav_vals]
    n = len(vals)
    run_max = vals[0]
    run_max_i = 0
    mdd = 0.0
    pk_i = tr_i = 0
    for i in range(1, n):
        if vals[i] > run_max:
            run_max = vals[i]
            run_max_i = i
        dd = vals[i] / max(run_max, 1e-12) - 1.0
        if dd < mdd:
            mdd = dd
            pk_i = run_max_i
            tr_i = i
    pk_val = vals[pk_i]
    rec_i = None
    for i in range(tr_i, n):
        if vals[i] >= pk_val - 1e-12:
            rec_i = i
            break
    p2t = tr_i - pk_i
    t2r = (rec_i - tr_i) if rec_i is not None else -1
    p2r = (rec_i - pk_i) if rec_i is not None else -1
    # Full-period max underwater streak
    rm = vals[0]
    last_hi = 0
    max_uw = 0
    for i in range(1, n):
        if vals[i] >= rm - 1e-12:
            if i - last_hi > max_uw:
                max_uw = i - last_hi
            rm = vals[i]
            last_hi = i
    if n - 1 - last_hi > max_uw:
        max_uw = n - 1 - last_hi
    return {"p2t": p2t, "t2r": t2r, "p2r": p2r, "max_uw": max_uw, "recovered": rec_i is not None}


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
    hs300_state = (
        json.loads(HS300_STATE_PATH.read_text(encoding="utf-8"))
        if HS300_STATE_PATH.exists()
        else {}
    )
    struct_path = REPORTS_DIR / "strategy_structure_19y.json"
    structure_19y = (
        json.loads(struct_path.read_text(encoding="utf-8"))
        if struct_path.exists()
        else {}
    )
    entry_index_ref = load_entry_index_public_ref() or {}
    s8_live_state = load_strategy8_state() or {}
    s8_report_19y = (
        json.loads(STRATEGY8_REPORT_PATH.read_text(encoding="utf-8"))
        if STRATEGY8_REPORT_PATH.exists()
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
    for s in (hs300_state.get("signals") or []):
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
    if not m_eq_df.empty:
        # Preserve None (JSON null) for pre-launch Strategy 8 columns so charts never drop to 0
        s8_prefixes = ("m4_ultra_wf_", "hs300_ultra_", "combo_ultra_")
        m_eq_records = []
        for raw_r in m_eq_df.to_dict(orient="records"):
            clean_r: dict[str, Any] = {}
            for rk, rv in raw_r.items():
                is_na = rv is None or (isinstance(rv, float) and rv != rv)
                if str(rk).startswith(s8_prefixes):
                    clean_r[rk] = None if is_na else rv
                else:
                    clean_r[rk] = 0 if is_na else rv
            m_eq_records.append(clean_r)
    else:
        m_eq_records = []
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

    # Compute exact underwater-days (被套天数) lookup for Tab 4 (S15) and Tab 5 (M1/M4)
    div_uw: dict[str, Any] = {}
    if div_data and div_data.get("dates"):
        ddates = div_data["dates"]
        oos_st = ((div_data.get("splits") or {}).get("oos") or [None])[0]
        sw_key = str(div_data.get("winner_version") or "s15").lower()
        ru_key = str(div_data.get("runner_up_version") or "").lower()
        for nm, arr in [
            (sw_key, div_data.get("s_best_nav")),
            (ru_key, div_data.get("runner_up_nav")),
            ("s0", div_data.get("s0_nav")),
            ("hs300", div_data.get("hs300_nav")),
            ("nasdaq", div_data.get("nasdaq_nav")),
        ]:
            if nm and arr:
                div_uw[nm] = {
                    "full": _calc_nav_uw_info(arr, ddates),
                    "oos": _calc_nav_uw_info(arr, ddates, oos_st) if oos_st else None,
                }
        cdates = div_data.get("common_dates") or []
        for nm, arr in [
            ("s0", div_data.get("common_s0_nav")),
            ("s_best", div_data.get("common_s_best_nav")),
            ("v4_close", div_data.get("common_v4_nav")),
            ("blend_50_50", div_data.get("common_blend_nav")),
            ("hs300", div_data.get("common_hs300_nav")),
            ("nasdaq", div_data.get("common_nasdaq_nav")),
        ]:
            if arr:
                div_uw["common_" + nm] = _calc_nav_uw_info(arr, cdates)

    aw_uw: dict[str, Any] = {}
    if aw_data and (aw_data.get("nav_chart") or {}).get("dates"):
        nc = aw_data["nav_chart"]
        dw_fam = ((aw_data.get("winners") or {}).get("daily") or {}).get("family", "")
        ww_fam = ((aw_data.get("winners") or {}).get("weekly") or {}).get("family", "")
        if dw_fam and nc.get("daily_winner"):
            aw_uw["daily_" + dw_fam] = _calc_nav_uw_info(nc["daily_winner"], nc["dates"])
        if ww_fam and nc.get("weekly_winner"):
            aw_uw["weekly_" + ww_fam] = _calc_nav_uw_info(nc["weekly_winner"], nc["dates"])

    entry_index_live = None
    try:
        entry_index_live = update_and_evaluate_entry_index(
            trade_date=m_state.get("last_run_date") or None,
            eq_df=m_eq_df if not m_eq_df.empty else None,
            hs_live=hs300_state if hs300_state else None,
            persist=False,
        )
    except Exception:
        entry_index_live = None

    def _round_num_list(arr: Any, ndigits: int = 4) -> Any:
        if not isinstance(arr, list):
            return arr
        out = []
        for x in arr:
            if isinstance(x, float) and x == x and x not in (float("inf"), float("-inf")):
                out.append(round(x, ndigits))
            else:
                out.append(x)
        return out

    # Lossless payload slimming: drop dead research arrays unused by any JS chart/table
    div_slim: dict[str, Any] | None = None
    if isinstance(div_data, dict):
        drop_div_keys = {
            "common_dates",
            "common_hs300_nav",
            "common_nasdaq_nav",
            "common_v4_nav",
            "common_s_best_nav",
            "common_s0_nav",
            "common_blend_nav",
            "pe_ttm",
            "div_yield_pct",
        }
        div_slim = {k: v for k, v in div_data.items() if k not in drop_div_keys}
        for rk in ("s_best_nav", "s0_nav", "runner_up_nav", "hs300_nav", "nasdaq_nav", "pe_pct", "crowd_pct"):
            if rk in div_slim:
                div_slim[rk] = _round_num_list(div_slim[rk], 4)
        if isinstance(div_slim.get("s_best_weights"), dict):
            div_slim["s_best_weights"] = {
                wk: _round_num_list(wv, 4) for wk, wv in div_slim["s_best_weights"].items()
            }

    aw_slim: dict[str, Any] | None = None
    if isinstance(aw_data, dict):
        aw_slim = {k: v for k, v in aw_data.items() if k != "monthly_buckets"}
        if isinstance(aw_slim.get("nav_chart"), dict):
            nc_slim: dict[str, Any] = {}
            for nk, nv in aw_slim["nav_chart"].items():
                nc_slim[nk] = nv if nk == "dates" else _round_num_list(nv, 4)
            aw_slim["nav_chart"] = nc_slim

    hs300_state_slim = (
        {k: v for k, v in hs300_state.items() if k not in ("pool_index_history", "pool_ret_history")}
        if isinstance(hs300_state, dict)
        else hs300_state
    )
    ah_state_slim = (
        {k: v for k, v in ah_state.items() if k != "assets"}
        if isinstance(ah_state, dict)
        else ah_state
    )
    entry_index_ref_slim: dict[str, Any] | None = None
    if isinstance(entry_index_ref, dict):
        entry_index_ref_slim = dict(entry_index_ref)
        if entry_index_ref_slim.get("history_monthly_19y"):
            entry_index_ref_slim.pop("history_monthly_18y", None)
        if isinstance(entry_index_ref_slim.get("scorecard"), dict):
            sc_slim = {k: v for k, v in entry_index_ref_slim["scorecard"].items() if k != "offset_stability"}
            entry_index_ref_slim["scorecard"] = sc_slim

    payload = {
        "updated_at_bjt": datetime.now(BJT).strftime("%Y-%m-%d %H:%M:%S"),
        "paper": {
            "snapshots": latest_snaps,
        },
        "multi_paper": {
            "initial_capital": INITIAL_PAPER_CAPITAL,
            "start_date": m_state.get("start_date", ""),
            "last_run_date": m_state.get("last_run_date", ""),
            "strategies": [{"id": sid, "name": sname} for sid, sname in STRATEGY_SPECS],
            "combo_spec": {"id": COMBO_SPEC[0], "name": COMBO_SPEC[1], "formula": COMBO_SPEC[2]},
            "combo_state": m_state.get("combo_state") or {},
            "combo_v2_spec": {"id": COMBO_V2_SPEC[0], "name": COMBO_V2_SPEC[1], "formula": COMBO_V2_SPEC[2]},
            "combo_v2_state": m_state.get("combo_v2_state") or {},
            "combo_ultra_spec": {"id": COMBO_ULTRA_SPEC[0], "name": COMBO_ULTRA_SPEC[1], "formula": COMBO_ULTRA_SPEC[2]},
            "combo_ultra_state": m_state.get("combo_ultra_state") or {},
            "accounts": m_accounts,
            "equity_curve": m_eq_records,
            "decisions": m_dec_records,
            "trades": m_tr_records,
        },
        "csi_dividend": div_slim,
        "csi_dividend_uw": div_uw,
        "all_weather": aw_slim,
        "all_weather_uw": aw_uw,
        "ah_monthly": {
            "state": ah_state_slim,
            "validation": ah_validation,
        },
        "hs300_monthly": {
            "state": hs300_state_slim,
            "verified_stats": HS300_VERIFIED_STATS,
            "verified_years": HS300_VERIFIED_YEARS,
            "hold_attribution": HS300_HOLD_ATTRIBUTION,
        },
        "structure_19y": structure_19y,
        "entry_index": entry_index_live or {},
        "entry_index_ref": entry_index_ref_slim,
        "strategy8": {
            "live": s8_live_state,
            "report_19y": s8_report_19y,
        },
        "universe_meta": {
            **{e.code: {"name": e.name, "group": e.group} for e in ETF_UNIVERSE},
        },
    }

    payload_json = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    html = _HTML_TEMPLATE.replace("__DASHBOARD_DATA__", payload_json)
    out_path = DOCS_DIR / "index.html"
    out_path.write_text(html, encoding="utf-8")
    return str(out_path)


_HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>A股量化双方案实盘追踪看板 · 🚀⑦ 低频双核 vs 💎⑧ 中频错峰</title>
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
    .kpi-grid-2 {
      display: grid; grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 12px; margin-bottom: 12px;
    }
    .kpi-grid-4 {
      display: grid; grid-template-columns: repeat(4, minmax(0, 1fr));
      gap: 10px; margin-bottom: 14px;
    }
    .hero-compare-grid {
      display: grid; grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 12px; margin-bottom: 14px;
    }
    .hero-cmp-card {
      background: var(--card); border: 1px solid var(--border); border-radius: 12px;
      padding: 13px 15px; box-shadow: 0 4px 18px rgba(0,0,0,0.22);
    }
    .hero-cmp-card.s7 { border-top: 3px solid #a855f7; background: linear-gradient(180deg, rgba(168,85,247,0.10) 0%, var(--card) 60%); }
    .hero-cmp-card.s8 { border-top: 3px solid #14b8a6; background: linear-gradient(180deg, rgba(20,184,166,0.12) 0%, var(--card) 60%); }
    .sub-tabs {
      display: flex; gap: 6px; flex-wrap: wrap; margin-bottom: 14px;
      padding: 6px; background: var(--card); border: 1px solid var(--border); border-radius: 10px;
    }
    .sub-tab-btn {
      background: transparent; color: var(--muted); border: 1px solid transparent;
      padding: 6px 13px; border-radius: 7px; cursor: pointer; font-size: 0.84rem; font-weight: 600;
    }
    .sub-tab-btn:hover { color: var(--text); background: var(--card-2); }
    .sub-tab-btn.active { background: var(--card-2); color: #f8fafc; border-color: var(--blue); }
    .card {
      background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 14px 16px;
      margin-bottom: 16px; box-shadow: 0 4px 18px rgba(0, 0, 0, 0.22);
    }
    .kpi-label { font-size: 0.79rem; color: var(--muted); margin-bottom: 4px; display: flex; align-items: center; gap: 4px; }
    .kpi-val { font-size: 1.45rem; font-weight: 700; font-variant-numeric: tabular-nums; }
    .kpi-sub { font-size: 0.77rem; color: var(--muted); margin-top: 4px; line-height: 1.5; }
    .kpi-meta { display: flex; flex-wrap: wrap; gap: 3px 6px; margin-top: 4px; font-size: 0.73rem; color: #9fb0cc; }
    .kpi-chip { white-space: nowrap; }
    .drawer-card { padding: 0; overflow: hidden; }
    .drawer-card > summary {
      list-style: none; cursor: pointer; padding: 12px 16px; font-size: 0.9rem; font-weight: 600;
      color: #cbd5e1; display: flex; justify-content: space-between; align-items: center; user-select: none;
    }
    .drawer-card > summary::-webkit-details-marker { display: none; }
    .drawer-card > summary::after { content: "点击展开 ▾"; font-size: 0.76rem; font-weight: 500; color: var(--muted); }
    .drawer-card[open] > summary { border-bottom: 1px solid var(--border); background: var(--card-2); }
    .drawer-card[open] > summary::after { content: "点击收起 ▴"; }
    .drawer-body { padding: 14px 16px; }
    .bench-bar { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 8px 14px; }
    .bench-items { display: flex; flex-wrap: wrap; align-items: center; gap: 4px 12px; font-size: 0.81rem; }
    .bench-item { white-space: nowrap; color: #cbd5e1; font-variant-numeric: tabular-nums; }
    .bench-links { display: flex; gap: 8px; flex-wrap: wrap; }
    .bench-link {
      display: inline-block; padding: 3px 10px; border-radius: 6px; font-size: 0.77rem; font-weight: 600;
      text-decoration: none; border: 1px solid var(--border); background: rgba(15, 23, 42, 0.55); white-space: nowrap;
    }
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
    .table-wrap { overflow-x: auto; -webkit-overflow-scrolling: touch; }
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
    tr.row-combo-u8 td { background: rgba(20, 184, 166, 0.14); border-bottom-color: rgba(20, 184, 166, 0.40); }
    tr.row-combo-u8 td:first-child { border-left: 3px solid #14b8a6; padding-left: 9px; color: #5eead4; }
    .cmp-note { margin-top: 10px; padding: 9px 12px; background: var(--card-2); border: 1px solid var(--border); border-radius: 8px; font-size: 0.76rem; color: var(--muted); line-height: 1.55; }
    table { width: 100%; border-collapse: collapse; font-size: 0.84rem; }
    th, td { padding: 8px 10px; text-align: left; border-bottom: 1px solid var(--border); white-space: nowrap; }
    th { color: var(--muted); font-weight: 600; background: var(--card-2); }
    tbody tr:hover td { background: rgba(59, 130, 246, 0.06); }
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
    .guide-card.g-hs300 { border-top-color: #06b6d4; }
    .guide-card.g-combo { border-top-color: #ec4899; grid-column: 1 / -1; }
    .guide-card.g-combo2 { border-top-color: #a855f7; grid-column: 1 / -1; }
    .guide-card.g-ultra8 { border-top-color: #14b8a6; grid-column: 1 / -1; }
    .div-switch { display: flex; gap: 8px; flex-wrap: wrap; margin-bottom: 14px; }
    .div-sw-btn { background: var(--card); color: var(--muted); border: 1px solid var(--border); padding: 7px 14px; border-radius: 8px; cursor: pointer; font-size: 0.85rem; font-weight: 600; }
    .div-sw-btn.active { background: #0284c7; color: #fff; border-color: #0284c7; }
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
    @media (max-width: 960px) {
      .kpi-grid-4 { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    }
    @media (max-width: 720px) {
      body { padding: 10px; }
      .title { font-size: 1.12rem; }
      .tab-btn { padding: 6px 11px; font-size: 0.8rem; }
      .kpi-grid { grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 8px; }
      .kpi-grid-2, .kpi-grid-4, .hero-compare-grid { grid-template-columns: 1fr; }
      .guide-grid { grid-template-columns: 1fr; }
      .guide-card.g-combo { grid-column: auto; }
      .guide-proscons { grid-template-columns: 1fr; }
      .two-col { grid-template-columns: 1fr; }
      .card { padding: 12px; }
    }
  </style>
</head>
<body>
<div class="container">
  <div class="header">
    <div>
      <div class="title">A股量化双方案实盘追踪看板 · 🚀⑦ 低频双核 vs 💎⑧ 中频错峰</div>
      <div class="subtitle" id="sub-meta">加载中...</div>
    </div>
    <div id="regime-badge"></div>
  </div>

  <div class="tabs">
    <button class="tab-btn active" data-tab="paper" onclick="switchTab('paper', this)">📊 实盘追踪</button>
    <button class="tab-btn" data-tab="ultra8" onclick="switchTab('ultra8', this)">⚖️ 双方案对比 (⑦低频 vs ⑧中频)</button>
    <button class="tab-btn" data-tab="hs300" onclick="switchTab('hs300', this)">🧩 底层双腿透视</button>
    <button class="tab-btn" data-tab="guide" onclick="switchTab('guide', this)">📖 使用手册与风控</button>
    <button class="tab-btn" data-tab="archive" onclick="switchTab('archive', this)">🔭 观察池 ①③④⑤</button>
  </div>

  <!-- TAB 1: DUAL-FLAGSHIP LIVE PAPER TRADING -->
  <div id="tab-paper">
    <div id="paper-kpis">
      <div style="font-size:0.78rem;color:#94a3b8;font-weight:700;margin-bottom:6px;letter-spacing:0.3px;">🏆 主力双方案（50/50 合成曲线 · 同起点各 100,000 元）</div>
      <div class="kpi-grid-2" id="paper-kpis-main"></div>
      <div style="font-size:0.76rem;color:#94a3b8;font-weight:600;margin:2px 0 6px 0;">🧩 主力底层 4 个实盘交易账户（组成 ⑧ 与 ⑦）</div>
      <div class="kpi-grid-4" id="paper-kpis-legs"></div>
    </div>
    <details class="card drawer-card" id="paper-observer-kpis" style="margin-bottom:14px;">
      <summary>🔭 观察池账户（⭐⑤ 经典双核 + ① M1 / ③ S15 / ④ 静态20 · 正常追踪与邮件播报）</summary>
      <div class="drawer-body">
        <div class="kpi-grid-4" id="paper-kpis-obs" style="margin-bottom:0;"></div>
      </div>
    </details>
    <div class="signal-box" id="signal-box"></div>
    <div id="entry-idx-live-card"></div>
    <div id="entry-idx-live-drawer" class="card hidden" style="margin-top:-10px;border-top:1px dashed var(--border);border-top-left-radius:0;border-top-right-radius:0;">
      <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;margin-bottom:8px;">
        <div class="win-tabs">
          <button type="button" class="win-btn active" id="live-ei-btn-8y" onclick="setLiveEiWin('8y')">近 8 年 (2019–2026)</button>
          <button type="button" class="win-btn" id="live-ei-btn-12y" onclick="setLiveEiWin('12y')">12.5 年 (2014–2026)</button>
          <button type="button" class="win-btn" id="live-ei-btn-19y" onclick="setLiveEiWin('19y')">19 年 (2008–2026)</button>
        </div>
        <div style="display:flex;gap:10px;align-items:center;flex-wrap:wrap;font-size:0.73rem;color:var(--muted);">
          <span><i class="legend-dot" style="background:linear-gradient(90deg,#ef4444,#f59e0b,#38bdf8,#22c55e)"></i>评分主线</span>
          <span><span style="display:inline-block;width:14px;height:0;border-top:2px dashed #a78bfa;margin-right:4px;vertical-align:middle;"></span>策略⑦增长(虚线)</span>
          <button type="button" class="small-btn" onclick="switchTab('ultra8')">完整验真 ↗</button>
        </div>
      </div>
      <div id="live-ei-stats" style="display:flex;gap:12px;flex-wrap:wrap;font-size:0.75rem;color:#cbd5e1;margin-bottom:6px;"></div>
      <div class="chart-wrap" id="entry-idx-live-wrap" style="position:relative;">
        <svg id="entry-idx-live-svg" viewBox="0 0 920 245" style="width:100%;height:auto;display:block;"></svg>
        <div id="entry-idx-live-tip" class="tooltip hidden"></div>
      </div>
    </div>

    <div class="card">
      <div class="card-head">
        <div class="card-title">实盘净值走势对比（默认聚焦 💎⑧ 中频错峰 vs 🚀⑦ 低频双核 · 100,000 元同起点）</div>
        <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap;">
          <div class="win-tabs">
            <button type="button" class="win-btn active" id="mp-view-dual" onclick="setMpView('dual_main')">双主力 (⑧ vs ⑦)</button>
            <button type="button" class="win-btn" id="mp-view-u8legs" onclick="setMpView('u8_legs')">含双腿 (⑧ vs ⑦)</button>
            <button type="button" class="win-btn" id="mp-view-etf" onclick="setMpView('etf_leg')">ETF腿 (⑧ vs ②)</button>
            <button type="button" class="win-btn" id="mp-view-stock" onclick="setMpView('stock_leg')">股票腿 (⑧ vs ⑥)</button>
            <button type="button" class="win-btn" id="mp-view-all" onclick="setMpView('all')">全部8策略</button>
          </div>
          <button class="small-btn active" id="mp-btn-bench" onclick="toggleMpBench()">显示/隐藏基准</button>
        </div>
      </div>
      <div class="legend" id="multi-legend" style="margin-bottom:6px;font-size:0.76rem;"></div>
      <div class="chart-wrap" id="paper-chart-wrap">
        <div class="tooltip" id="paper-tip"></div>
        <svg id="paper-svg" viewBox="0 0 920 310"></svg>
      </div>
    </div>

    <div class="card">
      <div class="card-head">
        <div class="card-title">当前账户持仓明细 <span style="font-size:0.75rem;font-weight:400;color:var(--muted);">（默认显示 ⑦/⑧ 底层 4 账户；合成曲线无独立持仓；附 1 万元等比参考）</span></div>
        <div>
          <label style="font-size:0.8rem;color:var(--muted);margin-right:6px;">筛选策略:</label>
          <select id="mp-hold-filter" onchange="renderMpHoldings()" style="background:var(--card-2);color:var(--text);border:1px solid var(--border);border-radius:6px;padding:3px 8px;font-size:0.82rem;">
            <option value="dual_main" selected>🏆 主力双方案底层 4 账户 (⑧+⑦)</option>
            <option value="u8_both">💎 策略⑧ 中频错峰双腿 (ETF+股票)</option>
            <option value="s7_both">🚀 策略⑦ 低频双核双腿 (②+⑥)</option>
            <option value="m4_ultra_wf">💎 ⑧-ETF腿 M4-Ultra中频错峰</option>
            <option value="hs300_ultra">💎 ⑧-股票腿 HS300-Ultra</option>
            <option value="m4_weekly">② 周频冠军 M4</option>
            <option value="hs300_div20">⑥ 沪深300高股息 Top4(Pro)</option>
            <option value="obs_only">🔭 仅观察池账户 (①/③/④)</option>
            <option value="all">全部 7 个交易账户</option>
            <option value="m1_daily">① 日频冠军 M1</option>
            <option value="s15_dividend">③ 红利冠军 S15</option>
            <option value="ah_div20">④ 原生高股息 Top4(双护盾)</option>
          </select>
        </div>
      </div>
      <div class="table-wrap" id="holdings-table"></div>
    </div>

    <div class="card">
      <div class="card-head">
        <div class="card-title">操作记录（默认聚焦 ⑦/⑧ 底层 4 账户 · 含成交价、佣金/印花税与已实现盈亏）</div>
        <div class="filter-bar">
          <select id="mp-trade-action" onchange="mpTradePage=1;renderMpTrades()" style="background:var(--card-2);color:var(--text);border:1px solid var(--border);border-radius:6px;padding:3px 8px;font-size:0.82rem;">
            <option value="all">全部买卖</option>
            <option value="BUY">仅买入</option>
            <option value="SELL">仅卖出</option>
          </select>
          <select id="mp-trade-filter" onchange="mpTradePage=1;renderMpTrades()" style="background:var(--card-2);color:var(--text);border:1px solid var(--border);border-radius:6px;padding:3px 8px;font-size:0.82rem;">
            <option value="dual_main" selected>🏆 主力双方案底层 4 账户 (⑧+⑦)</option>
            <option value="u8_both">💎 策略⑧ 中频错峰双腿 (ETF+股票)</option>
            <option value="s7_both">🚀 策略⑦ 低频双核双腿 (②+⑥)</option>
            <option value="m4_ultra_wf">💎 ⑧-ETF腿 M4-Ultra中频错峰</option>
            <option value="hs300_ultra">💎 ⑧-股票腿 HS300-Ultra</option>
            <option value="m4_weekly">② 周频冠军 M4</option>
            <option value="hs300_div20">⑥ 沪深300高股息 Top4(Pro)</option>
            <option value="obs_only">🔭 仅观察池账户 (①/③/④)</option>
            <option value="all">全部 7 个交易账户</option>
            <option value="m1_daily">① 日频冠军 M1</option>
            <option value="s15_dividend">③ 红利冠军 S15</option>
            <option value="ah_div20">④ 原生高股息 Top4(双护盾)</option>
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
            <option value="dual_main" selected>🏆 主力双方案底层 4 账户 (⑧+⑦)</option>
            <option value="u8_both">💎 策略⑧ 中频错峰双腿 (ETF+股票)</option>
            <option value="s7_both">🚀 策略⑦ 低频双核双腿 (②+⑥)</option>
            <option value="m4_ultra_wf">💎 ⑧-ETF腿 M4-Ultra中频错峰</option>
            <option value="hs300_ultra">💎 ⑧-股票腿 HS300-Ultra</option>
            <option value="m4_weekly">② 周频冠军 M4</option>
            <option value="hs300_div20">⑥ 沪深300高股息 Top4(Pro)</option>
            <option value="obs_only">🔭 仅观察池账户 (①/③/④)</option>
            <option value="all">全部 7 个交易账户</option>
            <option value="m1_daily">① 日频冠军 M1</option>
            <option value="s15_dividend">③ 红利冠军 S15</option>
            <option value="ah_div20">④ 原生高股息 Top4(双护盾)</option>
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

    <details class="card drawer-card">
      <summary>📡 辅助行情：14 只监控 ETF 最新尾盘盘面快照</summary>
      <div class="drawer-body">
        <div style="font-size:0.86rem;font-weight:600;margin-bottom:8px;color:#e2e8f0;">全部监控 ETF 最新尾盘盘面快照（含买一 / 卖一 / 溢价率）</div>
        <div class="table-wrap" id="snapshots-table"></div>
      </div>
    </details>
  </div>

  <!-- TAB 2: DUAL-FLAGSHIP COMPARISON — LOW-FREQ ⑦ vs MID-FREQ ⑧ -->
  <div id="tab-ultra8" class="hidden">
    <div class="hero-compare-grid">
      <div class="hero-cmp-card s7">
        <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;margin-bottom:6px;">
          <div style="font-size:1.0rem;font-weight:700;color:#e9d5ff;">🚀⑦ 低频双核 Pro（最省心方案）</div>
          <span class="guide-tag" style="color:#d8b4fe;border-color:rgba(168,85,247,0.45);">每周仅周五看 1 次</span>
        </div>
        <div style="font-size:0.81rem;color:#cbd5e1;line-height:1.6;">
          • <b>构成</b>：50% ② 周频冠军 M4（2%防碎单） + 50% ⑥ HS300-Pro（纯现金无债）<br/>
          • <b>适合谁</b>：上班没空盯盘、追求极简操作、一周只看周五尾盘一次的投资者<br/>
          • <b>19年参考</b>：年化 <b>+19.10%</b> · 最大回撤 <b>-12.66%</b> · 夏普 <b>1.40</b> · 最长水下 <b>363 天</b>
        </div>
      </div>
      <div class="hero-cmp-card s8">
        <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;margin-bottom:6px;">
          <div style="font-size:1.0rem;font-weight:700;color:#99f6e4;">💎⑧ 中频错峰 Ultra（旗舰优选）</div>
          <span class="guide-tag" style="color:#5eead4;border-color:rgba(20,184,166,0.5);">周三 / 周五错峰看盘</span>
        </div>
        <div style="font-size:0.81rem;color:#cbd5e1;line-height:1.6;">
          • <b>构成</b>：50% ⑧-ETF腿（核周五+卫三五·6%防碎单+满额美金） + 50% ⑧-股票腿（Score/vol60）<br/>
          • <b>适合谁</b>：愿意周三多看一次盘，换取更浅回撤、更低深套率与更快解套体验的投资者<br/>
          • <b>19年参考</b>：年化 <b>+19.15%</b> · 最大回撤 <b>-11.50%</b> · 夏普 <b>1.44</b> · 最长水下 <b>282 天</b>
        </div>
      </div>
    </div>

    <div class="kpi-grid" id="u8-kpis"></div>
    <div class="signal-box" id="u8-summary-box" style="border-left-color:#14b8a6;">加载中...</div>

    <div class="card" style="border-top:3px solid #14b8a6;">
      <div class="card-head">
        <div class="card-title">🗣️ 大白话看懂：策略⑧ 和 策略⑦ 到底哪里不一样？</div>
        <span class="badge badge-bond" style="background:rgba(20,184,166,0.16);border:1px solid #14b8a6;color:#5eead4;">纯结构三核 · 核周五+卫三五 · 6%防碎单 · 无长债</span>
      </div>
      <div style="font-size:0.83rem;color:#cbd5e1;margin-bottom:10px;line-height:1.6;">
        <b>一句话总结：</b>策略⑧ <b>没有换股票池、没有新增国债标的、也没有调魔法参数</b>，只保留经 5 项双向消融与两轮反过拟合检验<b>真正有效</b>的 3 处结构升级——<b>买得更稳（核周五+卫三五中频错峰 + 6%防碎单）、防得更准（满额美金双核）、分得更聪明（评分+低波）</b>。
      </div>
      <div class="table-wrap">
        <table style="font-size:0.81rem;line-height:1.55;">
          <thead>
            <tr>
              <th style="min-width:125px;">变化点</th>
              <th style="min-width:155px;">原来策略⑦ 怎么做</th>
              <th style="min-width:175px;">现在策略⑧ 怎么做</th>
              <th style="min-width:220px;">大白话解释：为什么改 &amp; 实际体感</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td><b>① 看盘与下单节奏</b><br/><span style="font-size:0.72rem;color:#94a3b8;">ETF腿</span></td>
              <td>仅周五收盘前看一次，一次调满全仓</td>
              <td><b>35% 美金核心仅周五调 1 次；65% 卫星动量周三/周五错峰各动半仓 + 6%防碎单阻尼</b>（合并成一个持仓清单）</td>
              <td>慢趋势核心锁在周五减少无谓来回倒腾，卫星继续拆半避开单日大涨大跌，19年最长不创新高从 <b>354 天减到 282 天（少等 72 天）</b>；叠加 <b>6% 防碎单</b>，ETF 下单笔数从 <code>222.5 → 193.3</code> 笔/年（<b>再省 29.2 笔</b>），总换手降至 <code>34.3x</code>（低于⑦ <code>35.1x</code>）。</td>
            </tr>
            <tr>
              <td><b>② 美股与黄金底仓</b><br/><span style="font-size:0.72rem;color:#94a3b8;">ETF腿</span></td>
              <td>35% 压舱石单押美股（且旧双核实验曾因 25% 上限留 10% 死钱）</td>
              <td><b>美股和黄金谁更稳（波动小）谁多拿，两个一起打满 35% 底仓</b>；单个走强也能拿满 35%</td>
              <td>美股回调时有黄金顶着，19年 <b>≥8% 深套概率从 6.46% 压到 3.37%（降近一半）</b>，19年与 OOS <b>≥10% 极深套双双压到 0.42%</b>。</td>
            </tr>
            <tr>
              <td><b>③ 股票 Top 4 怎么分钱</b><br/><span style="font-size:0.72rem;color:#94a3b8;">股票腿</span></td>
              <td>选出的 4 只高股息股只按“谁波动小就买得多”</td>
              <td>改为<b>“综合评分高 + 波动小”一起决定权重</b>（选股池、前4名单、止损刹车、10%防碎单、纯现金防守全部不变）</td>
              <td>把更多仓位给质量更高、股息更稳的龙头，零额外操作也能在全周期稳步多赚一点。</td>
            </tr>
          </tbody>
        </table>
      </div>
      <div class="guide-pc-box con" style="margin-top:10px;font-size:0.8rem;line-height:1.6;">
        <div style="font-weight:700;color:#fcd34d;margin-bottom:4px;">⚠️ 上车前必须知晓的客观代价与消融取舍</div>
        <ul class="guide-list">
          <li><b>为什么已剔除 5 年国债(511010)？</b>：经 5 项双向消融检验，股票腿 511010 在近 9 年样本外几乎无效且略拖回撤，ETF 腿 511010 则引入久期波动与 <code>1.41 万/手</code> 单手门槛；<b>彻底去掉 511010 后，ETF 腿回归原版短融(511360)、股票腿回归纯现金</b>，近 8 年和样本外最大回撤反而更浅。</li>
          <li><b>核周五+卫三五中频错峰 + 6% 防碎单（反过拟合优选）</b>：ETF腿年均看盘 <code>103.6</code> 天、实际动仓 <code>71.3</code> 天（较旧 2×5d·5% 阻尼少 <code>29.2</code> 笔/年、<code>222.5 → 193.3</code> 笔；双边总换手 <code>35.1x → 34.3x</code>）；在累计 90 组试验下 <code>ΔCalmar WRC p=0.078</code>、<b>4/5 历史时代胜出</b>；已淘汰窄脊 <code>EvClk</code>、<code>VolGate</code> 与小资金买不全整手的 <code>2×20d</code>。</li>
          <li><b>全周期帕累托改进 + 25 路径抗运气核验</b>：剔除长债后，<code>8y / 12.5y / 19y / OOS</code> 四个核心窗口年化、回撤、夏普全面占优⑦，全周 25 路径与双倍滑点+T+1 压测全部胜出。</li>
          <li><b>500 轮防呆与容灾隔离</b>：内置 <b>0 同日反手卖买、0 负现金、0 账务偏差</b> 守卫，独立 <code>try/except</code> 隔离确保绝不影响其他策略。</li>
        </ul>
      </div>
    </div>

    <div class="card">
      <div class="card-head">
        <div class="card-title">⚖️ 关键数据正面对比：🚀⑦ 低频双核Pro vs 💎⑧ 中频错峰Ultra（差值 Δ 一目了然）</div>
        <span style="font-size:0.75rem;color:#94a3b8;">5 调仓相位中位数 · 同口径对决</span>
      </div>
      <div id="u8-freq-tradeoff-box" style="margin-bottom:12px;"></div>
      <div class="table-wrap" id="u8-vs7-delta-table"></div>
    </div>

    <div class="card">
      <div class="card-head">
        <div class="card-title">📈 实盘同起点净值对比（2026-12-18 起 · 100,000 元 · 支持单腿对比）</div>
        <div class="win-tabs">
          <button type="button" class="win-btn active" id="u8l-btn-all" onclick="setU8LiveMode('all')">组合 + 双腿</button>
          <button type="button" class="win-btn" id="u8l-btn-combo" onclick="setU8LiveMode('combo')">总组合 (⑧ vs ⑦)</button>
          <button type="button" class="win-btn" id="u8l-btn-etf" onclick="setU8LiveMode('etf')">ETF腿 (⑧ vs ②)</button>
          <button type="button" class="win-btn" id="u8l-btn-stock" onclick="setU8LiveMode('stock')">股票腿 (⑧ vs ⑥)</button>
        </div>
      </div>
      <div id="u8-live-delta-bar" style="display:flex;gap:10px;flex-wrap:wrap;margin-bottom:8px;font-size:0.78rem;color:#cbd5e1;"></div>
      <div class="legend" id="u8-live-legend" style="margin-bottom:6px;font-size:0.76rem;"></div>
      <div class="chart-wrap" id="u8-live-wrap" style="position:relative;">
        <div class="tooltip" id="u8-live-tip"></div>
        <svg id="u8-live-svg" viewBox="0 0 920 270"></svg>
      </div>
    </div>

    <div class="card">
      <div class="card-head">
        <div class="card-title">一、19年/12.5年/8年/IS/OOS 五周期核心指标对比（5 调仓相位中位数，含最差相位）</div>
        <div class="win-tabs">
          <button type="button" class="win-btn" id="u8-win-8y" onclick="setU8Win('8y')">近 8 年</button>
          <button type="button" class="win-btn" id="u8-win-12y" onclick="setU8Win('12.5y')">12.5 年</button>
          <button type="button" class="win-btn active" id="u8-win-19y" onclick="setU8Win('19y')">19 年全周期</button>
          <button type="button" class="win-btn" id="u8-win-is" onclick="setU8Win('IS')">样本内 IS</button>
          <button type="button" class="win-btn" id="u8-win-oos" onclick="setU8Win('OOS')">样本外 OOS</button>
        </div>
      </div>
      <div class="table-wrap" id="u8-metrics-table"></div>
      <div class="cmp-note" style="margin-top:8px;">
        口径说明：FIFO 红利税 + 15bps 股票成本 + 5bps ETF 成本 + ⑥ 闲钱 2.2% 基准计息；<b>已剔除 511010 长债</b>，ETF 腿防守用原版短融 <code>511360</code>，股票腿防守用纯现金。<code>[ ]</code> 内为 5 个调仓相位最差值。
      </div>
    </div>

    <div class="card">
      <div class="card-head">
        <div class="card-title">二、任意日买入持股体验对比（连续 &gt;20 交易日未回本计为被套）</div>
      </div>
      <div class="table-wrap" id="u8-exp-table"></div>
    </div>

    <div class="card">
      <div class="card-head">
        <div class="card-title">三、19 年回测净值与动态回撤曲线（💎⑧ 中频错峰 Ultra vs 🚀⑦ 双核 Pro · 月度序列）</div>
        <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap;">
          <div class="win-tabs">
            <button type="button" class="win-btn" id="u8c-btn-nav" onclick="setU8ChartMode('nav')">净值对比(对数)</button>
            <button type="button" class="win-btn active" id="u8c-btn-dd" onclick="setU8ChartMode('dd')">动态回撤(%)</button>
          </div>
          <div class="win-tabs">
            <button type="button" class="win-btn" id="u8c-win-8y" onclick="setU8ChartWin('8y')">8年</button>
            <button type="button" class="win-btn" id="u8c-win-12y" onclick="setU8ChartWin('12y')">12.5年</button>
            <button type="button" class="win-btn active" id="u8c-win-19y" onclick="setU8ChartWin('19y')">19年</button>
          </div>
        </div>
      </div>
      <div class="legend" style="margin-bottom:6px;font-size:0.76rem;">
        <span><i class="legend-dot" style="background:#14b8a6"></i>💎⑧ 双核 Ultra 中频错峰 (核周五+卫三五·6%阻尼)</span>
        <span><i class="legend-dot" style="background:#a855f7"></i>🚀⑦ 双核 Pro (现行基线)</span>
        <span style="color:#94a3b8;margin-left:auto;">月末净值采样 · 8年/12.5年切窗自动从起点重算</span>
      </div>
      <div class="chart-wrap" id="u8-chart-wrap" style="position:relative;">
        <div class="tooltip" id="u8-tip"></div>
        <svg id="u8-svg" viewBox="0 0 920 290"></svg>
      </div>
    </div>

    <div class="card">
      <div class="card-head" style="gap:10px;flex-wrap:wrap;">
        <div class="win-tabs" id="gviz-mode-tabs">
          <button type="button" class="win-btn active" id="gviz-tab-entry" onclick="setGuideViz('entry')">🧭 ⑦/⑧ 通用入市与持股体验</button>
          <button type="button" class="win-btn" id="gviz-tab-c7" onclick="setGuideViz('c7')">💎/🚀 ⑦/⑧ 持股结构演变</button>
          <button type="button" class="win-btn" id="gviz-tab-c7contrib" onclick="setGuideViz('c7contrib')">💰 ⑦/⑧ 资产收益贡献</button>
          <button type="button" class="win-btn" id="gviz-tab-m4" onclick="setGuideViz('m4')">🌐 ②/⑧-ETF 持股结构演变</button>
        </div>
        <div class="win-tabs">
          <button type="button" class="win-btn" id="st-btn-8y" onclick="setStructWin('8y')">近 8 年 (2019–2026)</button>
          <button type="button" class="win-btn" id="st-btn-12y" onclick="setStructWin('12y')">12.5 年 (2014–2026)</button>
          <button type="button" class="win-btn active" id="st-btn-19y" onclick="setStructWin('19y')">19 年 (2008–2026)</button>
        </div>
      </div>
      <div style="font-size:0.75rem;color:#94a3b8;margin-bottom:8px;">
        说明：以下 4 项 19 年透视曲线均支持一键切换 <b>💎⑧ 中频错峰 Ultra</b> 与 <b>🚀⑦ 双核 Pro</b>（入市评分共用最准的 ⑦ 通用温度计，下方分档成绩单与本卡 3 项结构/收益贡献图均可切换）。
      </div>

      <div id="gviz-panel-entry">
        <div id="entry-idx-kpi-strip" style="display:flex;gap:12px;flex-wrap:wrap;font-size:0.76rem;color:#cbd5e1;margin-bottom:8px;padding:6px 10px;background:var(--card-2);border:1px solid var(--border);border-radius:8px;"></div>
        <div class="legend" style="margin-bottom:6px;font-size:0.74rem;">
          <span><i class="legend-dot" style="background:linear-gradient(90deg,#ef4444,#f59e0b,#38bdf8,#22c55e)"></i>推荐入市与持股体验评分 0–100（右轴 · 分档变色）</span>
          <span><span style="display:inline-block;width:16px;height:0;border-top:2px dashed #a78bfa;margin-right:5px;vertical-align:middle;"></span>策略 ⑦ 增长曲线（左对数轴 · 起点归一1x）</span>
          <span><i class="legend-dot" style="background:rgba(34,197,94,0.6)"></i>70–100 黄金窗口</span>
          <span><i class="legend-dot" style="background:rgba(239,68,68,0.6)"></i>0–30 偏热区</span>
        </div>
        <div class="chart-wrap" id="entry-idx-wrap" style="position:relative;">
          <svg id="entry-idx-svg" viewBox="0 0 920 265" style="width:100%;height:auto;display:block;"></svg>
          <div id="entry-idx-tip" class="tooltip hidden"></div>
        </div>
        <div class="cmp-note" style="margin-top:8px;">
          <b>读图说明：</b>彩色主线为<b>双核 ⑦/⑧ 通用推荐入市指数</b>（0–100，红偏热 / 橙偏温 / 蓝舒适 / 绿黄金）；紫色虚线为策略 ⑦ 同期增长净值曲线（作为参考锚，每次切换窗口自动从 <b>1.00x</b> 起算）。19 年视图下 2008–2009 为滚动窗口预热期，虚线收益照常完整展示。
        </div>
      </div>

      <div id="gviz-panel-c7" class="hidden">
        <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;margin-bottom:6px;">
          <div id="struct-combo-title" style="font-size:0.82rem;font-weight:700;color:#5eead4;">💎⑧ 双核 Ultra 中频错峰 50/50 — 月度平均资产配置（合计 100%）</div>
          <div class="win-tabs">
            <button type="button" class="win-btn active" id="struct-strat-s8" onclick="setStructStrat('s8')">💎 ⑧ 中频错峰 Ultra</button>
            <button type="button" class="win-btn" id="struct-strat-s7" onclick="setStructStrat('s7')">🚀 ⑦ 双核 Pro</button>
          </div>
        </div>
        <div class="legend" id="struct-c7-legend" style="margin-bottom:6px;font-size:0.75rem;"></div>
        <div class="chart-wrap" id="struct-c7-wrap" style="position:relative;">
          <svg id="struct-c7-svg" viewBox="0 0 920 240" style="width:100%;height:auto;display:block;"></svg>
          <div id="struct-c7-tip" class="tooltip hidden"></div>
        </div>
        <div class="cmp-note" style="margin-top:8px;">
          <b>读图说明：</b>月度日均持仓权重堆叠面积图（悬停查看任意月份占比），合计严格 <b>100%</b>。2008–2014 段 ETF 腿含人民币折算 QQQ/SPY/GLD 代理，股票腿按历史沪深300成分股半年度滚动（纯现金无城投债/长债）。
        </div>
        <div style="margin-top:14px;padding-top:12px;border-top:1px solid var(--border);">
          <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;margin-bottom:8px;">
            <div id="struct-combo-contrib-title" style="font-size:0.82rem;font-weight:700;color:#e2e8f0;">💰 各资产对策略 ⑧ 总收益贡献（8 年 / 12.5 年 / 19 年 · 精确可加 · 负贡献显式展示）</div>
            <button type="button" class="small-btn" onclick="setGuideViz('c7contrib')">查看零轴柱状图与ETF明细 ↗</button>
          </div>
          <div class="table-wrap" id="struct-c7-contrib-table"></div>
          <div class="cmp-note" id="struct-c7-contrib-note" style="margin-top:6px;"></div>
        </div>
      </div>

      <div id="gviz-panel-c7contrib" class="hidden">
        <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;margin-bottom:8px;">
          <div id="c7c-panel-title" style="font-size:0.82rem;font-weight:700;color:#5eead4;">💎⑧ 双核 Ultra 中频错峰 50/50 — 各资产对总收益精确贡献（含负贡献与摩擦项）</div>
          <div style="display:flex;gap:8px;flex-wrap:wrap;align-items:center;">
            <div class="win-tabs">
              <button type="button" class="win-btn active" id="c7c-strat-s8" onclick="setStructStrat('s8')">💎 ⑧ 中频错峰 Ultra</button>
              <button type="button" class="win-btn" id="c7c-strat-s7" onclick="setStructStrat('s7')">🚀 ⑦ 双核 Pro</button>
            </div>
            <div class="win-tabs">
              <button type="button" class="win-btn active" id="c7c-mode-buckets" onclick="setC7ContribMode('buckets')">五大类资产（对应结构图）</button>
              <button type="button" class="win-btn" id="c7c-mode-details" onclick="setC7ContribMode('details')">穿透全部细项（含具体ETF/负贡献）</button>
            </div>
          </div>
        </div>
        <div id="c7-contrib-kpi" style="display:flex;gap:12px;flex-wrap:wrap;font-size:0.76rem;color:#cbd5e1;margin-bottom:8px;padding:6px 10px;background:var(--card-2);border:1px solid var(--border);border-radius:8px;"></div>
        <div class="legend" style="margin-bottom:6px;font-size:0.74rem;">
          <span><i class="legend-dot" style="background:#06b6d4"></i>右侧：正贡献（各资产主题色）</span>
          <span><i class="legend-dot" style="background:#22c55e"></i>0% 竖线左侧：负贡献（A股绿跌口径，如实展示不截断）</span>
          <span><span style="display:inline-block;width:12px;height:0;border-top:2px solid #cbd5e1;margin-right:5px;vertical-align:middle;"></span>悬停任意行查看均仓、复利倍数与收益效率</span>
        </div>
        <div class="chart-wrap" id="c7-contrib-wrap" style="position:relative;">
          <svg id="c7-contrib-svg" viewBox="0 0 920 260" style="width:100%;height:auto;display:block;"></svg>
          <div id="c7-contrib-tip" class="tooltip hidden"></div>
        </div>
        <div class="table-wrap" id="c7-contrib-table" style="margin-top:12px;"></div>
        <div class="cmp-note" id="c7-contrib-note" style="margin-top:8px;"></div>
      </div>

      <div id="gviz-panel-m4" class="hidden">
        <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;margin-bottom:6px;">
          <div id="struct-m4-title" style="font-size:0.82rem;font-weight:700;color:#5eead4;">💎 ⑧-ETF腿 M4-Ultra中频错峰（核周五+卫三五·6%防碎单）— 月度平均资产配置（合计 100%）</div>
          <div class="win-tabs">
            <button type="button" class="win-btn active" id="m4s-strat-s8" onclick="setStructStrat('s8')">💎 ⑧-ETF 中频错峰</button>
            <button type="button" class="win-btn" id="m4s-strat-s7" onclick="setStructStrat('s7')">🌐 ② 周频冠军 M4</button>
          </div>
        </div>
        <div class="legend" id="struct-m4-legend" style="margin-bottom:6px;font-size:0.75rem;"></div>
        <div class="chart-wrap" id="struct-m4-wrap" style="position:relative;">
          <svg id="struct-m4-svg" viewBox="0 0 920 240" style="width:100%;height:auto;display:block;"></svg>
          <div id="struct-m4-tip" class="tooltip hidden"></div>
        </div>
        <div class="cmp-note" style="margin-top:8px;">
          <b>读图说明：</b>月度日均持仓权重堆叠面积图（悬停查看任意月份占比），合计严格 <b>100%</b>。2008–2014 段含人民币折算 QQQ/SPY/GLD 代理。
        </div>
      </div>
    </div>

    <details class="card drawer-card">
      <summary>📊 二·附：双核 ⑦/⑧ 通用推荐入市指数 · 持股体验分档成绩单与防踏空实测</summary>
      <div class="drawer-body">
        <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;margin-bottom:10px;">
          <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">
            <span style="font-size:0.8rem;color:#94a3b8;">体验成绩单：</span>
            <div class="win-tabs">
              <button type="button" class="win-btn active" id="ei-strat-s8" onclick="setEntryIdxStrat('s8')">💎 ⑧ 中频错峰 Ultra</button>
              <button type="button" class="win-btn" id="ei-strat-s7" onclick="setEntryIdxStrat('s7')">🚀 ⑦ 双核 Pro</button>
            </div>
          </div>
          <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">
            <span style="font-size:0.8rem;color:#94a3b8;">验真区间：</span>
            <div class="win-tabs">
              <button type="button" class="win-btn active" id="ei-btn-full" onclick="setEntryIdxWin('full')">全周期 (2009–2026)</button>
              <button type="button" class="win-btn" id="ei-btn-early" onclick="setEntryIdxWin('early')">前半 (2009–2017)</button>
              <button type="button" class="win-btn" id="ei-btn-recent" onclick="setEntryIdxWin('recent')">后半样本外 (2018–2026)</button>
            </div>
          </div>
        </div>
        <div class="signal-box" id="entry-idx-guide-summary" style="border-left-color:#06b6d4;margin-bottom:12px;"></div>
        <div class="table-wrap" id="entry-idx-tiers-table"></div>
        <div style="font-size:0.84rem;font-weight:700;color:#e2e8f0;margin:14px 0 6px 0;">一把满仓直接进 vs 持币（2.2%现金）等高分再进 · 18年防踏空实测（低于30分时触发）</div>
        <div class="table-wrap" id="entry-idx-wait-table"></div>
        <div class="cmp-note" id="entry-idx-method-note" style="margin-top:10px;"></div>
      </div>
    </details>

    <details class="card drawer-card" id="u8-deep-verify-drawer">
      <summary>🔬 深度验证抽屉：操作频率实测 / 四大反过拟合压测 / 19 年逐年对账表</summary>
      <div class="drawer-body">
        <div class="two-col">
          <div class="card" style="margin-bottom:12px;">
            <div class="card-head"><div class="card-title">四、实盘操作频率对比（近 8 年 2019–2026 年均实测）</div></div>
            <div class="table-wrap" id="u8-ops-table"></div>
          </div>
          <div class="card" style="margin-bottom:12px;">
            <div class="card-head"><div class="card-title">五、四大反过拟合魔鬼压测（检验全面占优）</div></div>
            <div class="table-wrap" id="u8-stress-table"></div>
          </div>
        </div>
        <div class="card" style="margin-bottom:0;">
          <div class="card-head"><div class="card-title">六、19 年逐年收益与年内最大回撤对账（2008–2026 · 5 相位中位数）</div></div>
          <div class="table-wrap" id="u8-years-table"></div>
        </div>
      </div>
    </details>
  </div>

  <!-- TAB 3: UNDERLYING LEGS DEEP-DIVE (ETF MERGE + STOCK CMP + HS300 DYNAMIC 20) -->
  <div id="tab-hs300" class="hidden">
    <div style="font-size:0.8rem;color:#94a3b8;font-weight:700;margin-bottom:6px;">Part A · 双方案底层两腿实时信号透视（支撑 💎⑧ 中频错峰 &amp; 🚀⑦ 低频双核）</div>
    <div class="two-col">
      <div class="card">
        <div class="card-head">
          <div class="card-title">🌐 ⑧-ETF腿：周三/周五双轨信号合并透视</div>
        </div>
        <div class="table-wrap" id="u8-etf-merge-table"></div>
      </div>
      <div class="card">
        <div class="card-head">
          <div class="card-title">📊 ⑧-股票腿：Top 4 权重对比（⑥ 1/vol60 vs ⑧ Score/vol60）</div>
        </div>
        <div class="table-wrap" id="u8-stock-cmp-table"></div>
      </div>
    </div>

    <div style="font-size:0.8rem;color:#94a3b8;font-weight:700;margin:8px 0 6px 0;">Part B · 股票腿母池：沪深300高股息 Top20 动态池与 19 年税后验真（⑥ / ⑧-股票腿共用）</div>
    <div class="kpi-grid" id="hs300-kpis"></div>
    <div class="signal-box" id="hs300-summary-box" style="border-left-color:#06b6d4;">加载中...</div>
    <div id="hs300-board-fallback"></div>

    <div class="guide-card g-hs300" style="margin-bottom:16px;">
      <div class="guide-title">
        <span>🚀 用大白话看懂股票腿（沪深300动态20池 · 纯现金无债）</span>
        <span class="guide-tag">1/5月动态换血 · 1手≤3万过滤茅台 · 纯现金双盾</span>
      </div>
      <div class="guide-plain">
        股票腿把母池设为<b>实时沪深300（000300），每年 1 月和 5 月首个交易日自动“优胜劣汰”重选 20 只高息优等生</b>，再配上“平时满仓、慢熊半仓、急杀清仓”的纯现金双盾（不买任何城投债/债券 ETF）。策略⑥按 <code>1/vol60</code> 低波加权，策略⑧-股票腿升级为 <code>Score/vol60</code> 综合评分+低波联合加权。
      </div>
      <div class="two-col" style="margin-top:12px;">
        <div class="guide-pc-box pro">
          <div style="font-weight:700;color:#67e8f9;margin-bottom:5px;">⚙️ 核心规则与实盘细节</div>
          <ul class="guide-list">
            <li><b>1/5月动态换血（Top20）</b>：连续2年分红、股息率≥3%、派息率≤100%（银行豁免）、年化ROE健康、日均成交≥5000万、<b>单价≤300元（1手≤3万，自动排除贵州茅台等超高价股）</b>；按 1/3三年平均ROE + 1/3股息 + 1/3低波动选前20（缓冲前26、单行业≤4只）。</li>
            <li><b>月度轮换（20交易日）</b>：三柱等权（<b>修复年化ROE/PB口径</b>），持 <b>Top4</b>、老持仓留 <b>Top12</b> 降换手、单行业≤2只、<b>90日涨≥20%不追高新买</b>、单票上限35%。</li>
            <li><b>灵活整数手（不差一点就弃买）</b>：目标金额差一点够 1 手时（<code>1手 ≤ 1.45×目标金额</code> 且 <code>1手 ≤ 3万元</code>），自动灵活凑满 1 手（防卖了又买白交税费）；茅台等超高价股（1手&gt;3万）硬拦截。</li>
            <li><b>可选纯主板模式（GitHub 手动开关）</b>：默认不屏蔽双创板（19 年实测 Top4 从未买过 1 天）；若未来偶然选入且无权限，邮件与看板会自动给出纯主板替代 Top4，也可在 GitHub Variables 设置 <code>HS300_EXCLUDE_STAR_CHINEXT=true</code> 切换仅主板下单（不影响 20 股池打分标尺）。</li>
          </ul>
        </div>
        <div class="guide-pc-box con">
          <div style="font-weight:700;color:#fcd34d;margin-bottom:5px;">🛡️ 纯现金双盾 &amp; 客观边界</div>
          <ul class="guide-list">
            <li><b>P1 慢熊回撤刹车</b>：链式20股池指数较近250日高点回撤 <b>≤-12% → 50%权益（50%纯现金）</b>，收复至 <b>≥-6%</b> 恢复满仓。</li>
            <li><b>F2 急杀熔断</b>：20股池自身20日年化下行波动 <b>&gt;22% → 0%纯现金</b>，回落至 <b>&lt;16%</b> 恢复。</li>
            <li><b>诚实边界</b>：虽已过滤1手&gt;3万超高价股，但池内仍可能有宁德时代（~2万/手）/山西汾酒（~1.5万/手），建议 <b>5万–10万</b> 跟单更平滑；纯现金空仓遇 V 型急弹会有轻微踏空。</li>
          </ul>
        </div>
      </div>
    </div>

    <div class="card">
      <div class="card-head">
        <div class="card-title">一、沪深300高股息 Top20 动态池完整排位（Top4 / Buf12 / Cap2 / 90日≥20%不追高 / 纯现金双盾）</div>
      </div>
      <div class="table-wrap" id="hs300-signals-table"></div>
    </div>

    <div class="card">
      <div class="card-head"><div class="card-title">二、三周期严格税后验证（5 偏移中位数 · 严格 FIFO 红利税 + 15bps · 含修复天数 &amp; 被套天数）</div></div>
      <div class="table-wrap" id="hs300-perf-table"></div>
    </div>

    <div class="card">
      <div class="card-head"><div class="card-title">三、平均持股时间与历史收益拆解（波动价差 vs 税后红利 vs 纯现金 · 5 偏移中位数）</div></div>
      <div id="hs300-attrib-wrap"></div>
    </div>

    <div class="card">
      <div class="card-head"><div class="card-title">四、2019–2026 分年度收益对比（5 偏移中位数 · 税后含息）</div></div>
      <div class="table-wrap" id="hs300-years-table"></div>
    </div>
  </div>

  <!-- TAB 4: FOCUSED USER PLAYBOOK & RISK MANUAL (DUAL-FLAGSHIP) -->
  <div id="tab-guide" class="hidden">
    <div class="signal-box" style="border-left-color:#14b8a6;">
      <b>30 秒选型指南：</b>本系统正式聚焦<b>两大主力方案</b>——追求省心就跟 <b>🚀⑦ 低频双核 Pro</b>（每周仅周五看 1 次）；愿意周三多看一次盘换取更浅回撤与更快解套就跟 <b>💎⑧ 中频错峰 Ultra</b>（核周五+卫三五·6%防碎单·无长债）。其他单腿与观察策略 ①/③/④/⑤ 已收纳至「<a href="javascript:void(0)" onclick="switchTab('archive')" style="color:#93c5fd;font-weight:700;text-decoration:none;">🔭 观察池 ①③④⑤ ↗</a>」继续追踪。
    </div>

    <div class="hero-compare-grid">
      <div class="hero-cmp-card s7">
        <div class="picker-lbl">🧭 方案 A · 低频省心主力</div>
        <div class="picker-val" style="font-size:1.05rem;">🚀⑦ 双核 Pro 50/50</div>
        <div class="picker-sub" style="line-height:1.6;margin-top:4px;">50% ②周频M4 + 50% ⑥HS300-Pro（纯现金无债）<br/>每周仅周五尾盘检查 1 次 · 19年 +19.10% / -12.66% / 夏普 1.40</div>
      </div>
      <div class="hero-cmp-card s8">
        <div class="picker-lbl">🧭 方案 B · 中频旗舰优选</div>
        <div class="picker-val" style="font-size:1.05rem;">💎⑧ 双核 Ultra 中频错峰 50/50</div>
        <div class="picker-sub" style="line-height:1.6;margin-top:4px;">50% ⑧-ETF（核周五+卫三五·6%防碎单+满额美金） + 50% ⑧-股票（Score/vol60）<br/>周三/周五尾盘检查 · 19年 +19.15% / -11.50% / 夏普 1.44 / 最长水下 282天</div>
      </div>
    </div>

    <div class="card">
      <div class="card-head"><div class="card-title">一、日常怎么跟单与看邮件（双方案协同使用手册）</div></div>
      <div class="two-col" style="font-size:0.84rem;color:#cbd5e1;">
        <div class="guide-pc-box pro">
          <div style="font-weight:700;color:#86efac;margin-bottom:5px;">📬 什么时候会给你发邮件？（统一 1 封，不刷屏）</div>
          <ul class="guide-list">
            <li><b>主力双方案发生调仓</b>（💎⑧ 中频错峰双腿 / 🚀⑦ 低频双核双腿任一有成交）：当天立即发信，邮件正文<b>最上方优先展示 ⑧ 与 ⑦</b>，含操作前后仓位与 10万 / 1万参考金额。</li>
            <li><b>高股息 Top4 触发风控或月度信号</b>（每 20 交易日月度换股、<b>P1 回撤刹车 / MA120 广度护盾切换</b>、<b>下行波动急杀熔断</b>、持仓<b>超涨减半</b>、或<b>基本面排雷清仓</b>）：当天立即发信。</li>
            <li><b>双核 50/50 仓位失衡预警（55/45 温和提示 + 60/40 硬预警）</b>：处于 <b>55/45～60/40</b> 区间时在正文顶部顺带提示「如有新资金优先补弱腿」；突破 <b>60/40（±10%）</b> 时标题头与横幅自动告警建议调回 50/50。</li>
            <li><b>每周五存活心跳 &amp; 观察池播报</b>：即使无交易，周五也会汇总确认运行正常；观察池 ①/③/④/⑤ 统一排在邮件<b>虚线下方</b>，绝不干扰主力判断。</li>
            <li><b>系统异常报警</b>：若脚本出现未预期报错（含策略⑧ 独立隔离异常），发送红色异常邮件提醒检查 GitHub Actions 日志。</li>
          </ul>
        </div>
        <div class="guide-pc-box con">
          <div style="font-weight:700;color:#fcd34d;margin-bottom:5px;">⏱️ 收到邮件怎么下单？延迟与资金门槛怎么办？</div>
          <ul class="guide-list">
            <li><b>绿色横幅（15:00 前收到）</b>：尾盘准时信号，15:00 收盘前按接近买一 / 卖一限价单挂单即可。</li>
            <li><b>红色横幅（15:00 后收到，GitHub 定时偶发延迟）</b>：不要急！下一交易日 <b>09:30 开盘集合竞价或开盘后 5 分钟内</b>补单，切勿盘中追高。</li>
            <li><b>资金门槛提醒</b>：<b>ETF 腿（② / ⑧-ETF）1 万元起、无长债门槛</b>（已剔除 <code>511010</code>）；<b>股票腿（⑥ / ⑧-股票）建议 5 万–10 万推荐</b>（灵活整数手凑整，未满 1 年分红按中国结算 FIFO 梯度计税）。</li>
            <li><b>多源容灾 + 故障隔离</b>：高股息与策略⑧ 均接入多级备用接口 + 缓存兜底，独立 <code>try/except</code> 隔离确保单模块故障不影响全局。</li>
          </ul>
        </div>
      </div>
    </div>

    <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;margin:14px 0 8px 0;">
      <div style="font-size:0.9rem;font-weight:700;color:#e2e8f0;">二、主力双方案及其底层双腿核心规则卡（⑧ / ⑦ / ② / ⑥）</div>
      <a href="javascript:void(0)" onclick="switchTab('all8')" style="font-size:0.78rem;color:#93c5fd;text-decoration:none;">查看全部 8 策略历史存档与旧对比表 ↗</a>
    </div>
    <div class="guide-grid" id="guide-main-cards"></div>
  </div>

  <!-- TAB 5: OBSERVER ARCHIVE ① / ③ / ④ / ⑤ + ALL-8 HISTORY -->
  <div id="tab-archive" class="hidden">
    <div class="signal-box" style="border-left-color:#64748b;margin-bottom:12px;">
      <b>观察池说明：</b>这里收纳保留追踪的辅助/历史策略（<b>④ 原生静态20、①/② 全天候 M1/M4、③ 红利 S15</b> 及<b>全 8 策略历史存档对比表</b>）。后台每日数据抓取、模拟盘账本与邮件虚线以下汇总均正常维护。
    </div>
    <div class="sub-tabs" id="archive-sub-tabs">
      <button type="button" class="sub-tab-btn active" data-sub="ah" onclick="setArchiveSub('ah')">🌏 ④ 原生高股息 (静态20)</button>
      <button type="button" class="sub-tab-btn" data-sub="allweather" onclick="setArchiveSub('allweather')">🌐 ①/② 全天候 M1/M4</button>
      <button type="button" class="sub-tab-btn" data-sub="dividend" onclick="setArchiveSub('dividend')">💎 ③ 红利 S15</button>
      <button type="button" class="sub-tab-btn" data-sub="all8" onclick="setArchiveSub('all8')">📜 全8策略对比与卡片存档</button>
    </div>

    <!-- SUB-TAB: STRATEGY 4 — STATIC 20 HIGH-DIVIDEND TOP4 + DUAL SHIELD -->
    <div id="tab-ah">
      <div class="kpi-grid" id="ah-kpis"></div>
      <div class="signal-box" id="ah-summary-box" style="border-left-color:#f59e0b;">加载中...</div>

      <div class="card">
        <div class="card-head">
          <div class="card-title">一、A股高股息 20 龙头完整排位表（Top4 / Buf7 / Cap2 + 双护盾（MA120 广度半仓 + 20股池急杀熔断） · 月度20交易日）</div>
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

    <!-- SUB-TAB: ALL-WEATHER DUAL-CADENCE ARENA -->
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

    <!-- SUB-TAB: CSI DIVIDEND 9-PARADIGM ARENA VS V4 -->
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

    <!-- SUB-TAB: ALL-8 LEGACY OVERVIEW, CORE COMPARE & 8 STRATEGY CARDS -->
    <div id="tab-all8" class="hidden">
      <div class="card">
        <div class="card-head">
          <div class="card-title">一、一张表看懂八大策略（历史全集存档 · 定位 / 频率 / 多周期表现 / 最新持仓）</div>
          <div class="legend" style="font-size:0.76rem;">各策略均已明确标注回测起止窗口，仅供参考，不代表未来收益</div>
        </div>
        <div class="table-wrap" id="guide-overview-table"></div>
      </div>

      <div class="card">
        <div class="card-head">
          <div class="card-title">一·附：核心策略 ② / ④ / ⑥ / ⭐⑤ / 🚀⑦ / 💎⑧ vs 纳指 · 多周期完整对比（含修复天数 &amp; 被套天数）</div>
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
    </div>
  </div>
</div>

<script>
const DATA = __DASHBOARD_DATA__;
let divLogScale = false;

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
function fmtUw(uw) {
  if (!uw) return "-";
  const p2r = Number(uw.p2r);
  const mx = Number(uw.max_uw || 0);
  if (uw.recovered && p2r >= 0) {
    return mx > p2r ? `${p2r}天 (最长${mx}天)` : `${p2r}天`;
  }
  return `未解套(最长${mx}天+)`;
}
let curArchiveSub = "ah";
function setArchiveSub(sub) {
  const valid = ["ah", "allweather", "dividend", "all8"];
  const s = valid.includes(sub) ? sub : "ah";
  curArchiveSub = s;
  document.querySelectorAll("#archive-sub-tabs .sub-tab-btn").forEach(b => {
    b.classList.toggle("active", b.getAttribute("data-sub") === s);
  });
  valid.forEach(k => {
    const el = document.getElementById("tab-" + k);
    if (el) el.classList.toggle("hidden", k !== s);
  });
  if (s === "ah") renderAhSection();
  if (s === "dividend") { renderDividendChart(); renderD4Holdings(); }
  if (s === "allweather") renderAllWeatherSection();
  if (s === "all8") { renderGuideSection(); renderCoreCmpTable(); }
}
function normalizeTabRoute(raw) {
  const h = String(raw || "").replace(/^#/, "").trim().toLowerCase();
  if (["ah", "allweather", "dividend", "all8"].includes(h)) return { tab: "archive", sub: h };
  if (h === "archive") return { tab: "archive", sub: curArchiveSub || "ah" };
  if (h === "compare") return { tab: "ultra8", sub: null };
  if (h === "legs") return { tab: "hs300", sub: null };
  if (h === "manual") return { tab: "guide", sub: null };
  if (["paper", "ultra8", "hs300", "guide"].includes(h)) return { tab: h, sub: null };
  return { tab: "paper", sub: null };
}
function switchTab(tab, btn) {
  const route = normalizeTabRoute(tab);
  const topTab = route.tab;
  document.querySelectorAll(".tab-btn").forEach(b => b.classList.remove("active"));
  const targetBtn = btn || document.querySelector(`.tab-btn[data-tab="${topTab}"]`);
  if (targetBtn) targetBtn.classList.add("active");
  ["paper", "ultra8", "hs300", "guide", "archive"].forEach(t => {
    const el = document.getElementById("tab-" + t);
    if (el) el.classList.toggle("hidden", topTab !== t);
  });
  if (topTab === "paper") { renderMpChart(); if (liveEiChartOpen) renderLiveEiChart(); }
  if (topTab === "ultra8") {
    renderUltra8Section();
    renderStructCharts();
    renderEntryIdxSection();
    if (guideViz === "entry") setGuideViz("entry");
    else if (guideViz === "c7contrib") renderCombo7Contrib();
  }
  if (topTab === "hs300") { renderUltra8LegsTables(); renderHs300Section(); }
  if (topTab === "guide") renderGuideSection();
  if (topTab === "archive") setArchiveSub(route.sub || curArchiveSub || "ah");
}

function setDivScale(isLog) {
  divLogScale = isLog;
  document.getElementById("div-btn-linear").classList.toggle("active", !isLog);
  document.getElementById("div-btn-log").classList.toggle("active", isLog);
  renderDividendChart();
}

let showMpBench = true;
let mpChartView = "dual_main";
function setMpView(v) {
  mpChartView = v;
  [["dual_main","mp-view-dual"],["u8_legs","mp-view-u8legs"],["etf_leg","mp-view-etf"],["stock_leg","mp-view-stock"],["all","mp-view-all"]].forEach(([k, id]) => {
    const b = document.getElementById(id);
    if (b) b.classList.toggle("active", k === v);
  });
  showMpBench = (v === "dual_main" || v === "all");
  const bb = document.getElementById("mp-btn-bench");
  if (bb) bb.classList.toggle("active", showMpBench);
  renderMpChart();
}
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
    `统一自 ${mp.start_date || "待启动"} 起步 · 主力双方案 🚀⑦低频 vs 💎⑧中频（各 100,000 元 · 观察池 ①③④⑤ 同步追踪）· 更新 ${DATA.updated_at_bjt} BJT`;
  document.getElementById("regime-badge").innerHTML = `<span class="badge badge-bond">🟢 最新交易日 ${mp.last_run_date || "待运行"}</span>`;

  const eqLast = (mp.equity_curve && mp.equity_curve.length > 0) ? mp.equity_curve[mp.equity_curve.length - 1] : null;
  const stratColors = {
    m1_daily: "#ef4444",
    m4_weekly: "#0ea5e9",
    s15_dividend: "#10b981",
    ah_div20: "#f59e0b",
    hs300_div20: "#06b6d4",
    m4_ultra_wf: "#14b8a6",
    hs300_ultra: "#0284c7",
  };
  const hs = (DATA.hs300_monthly && DATA.hs300_monthly.state) ? DATA.hs300_monthly.state : {};
  const hsSigs = hs.signals || [];
  const hsTop = hsSigs.filter(s => Number(s.target_weight || 0) >= 0.01);
  const hsAvgDy = hsTop.length > 0 ? (hsTop.reduce((acc, x) => acc + Number(x.dy_pct || 0), 0) / hsTop.length) : 0;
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
      topH = `持仓${cnt}只（${top3}${cnt > 3 ? "…" : ""}）<div class="kpi-meta"><span class="kpi-chip">息率 ${ahAvgDy.toFixed(2)}%</span><span class="kpi-chip">广度 ${bPct}</span><span class="kpi-chip">下行波动 ${dvolTxt}</span><span class="kpi-chip">${shTxt}</span><span class="kpi-chip">距调仓 ${ah.days_to_next_rebal ?? "-"}天</span></div>`;
    } else if (s.id === "hs300_div20") {
      const cnt = (a.positions || []).length;
      const top3 = (a.positions || []).slice().sort((x, y) => y.weight_pct - x.weight_pct).slice(0, 3)
        .map(p => `${p.name} ${p.weight_pct.toFixed(0)}%`).join(" / ");
      const hsSh = hs.dvol_breaker_active ? "🚨熔断0%" : (hs.dd_brake_active ? "🛡️P1半仓" : "🟢满仓");
      const hsDd = hs.dd_250_pct !== undefined ? `${Number(hs.dd_250_pct).toFixed(1)}%` : "-";
      const hsDv = hs.pool_dvol20_pct !== undefined ? `${Number(hs.pool_dvol20_pct).toFixed(1)}%` : "-";
      topH = `持仓${cnt}只（${top3}${cnt > 3 ? "…" : ""}）<div class="kpi-meta"><span class="kpi-chip">池${hs.pool_reset_tag || "2026-05"}</span><span class="kpi-chip">息率 ${hsAvgDy.toFixed(2)}%</span><span class="kpi-chip">250d回撤 ${hsDd}</span><span class="kpi-chip">下行波动 ${hsDv}</span><span class="kpi-chip">${hsSh}</span></div>`;
    } else if (s.id === "hs300_ultra") {
      const cnt = (a.positions || []).length;
      const top3 = (a.positions || []).slice().sort((x, y) => y.weight_pct - x.weight_pct).slice(0, 3)
        .map(p => `${p.name} ${p.weight_pct.toFixed(0)}%`).join(" / ");
      const s8u = ((DATA.strategy8 || {}).live || {}).hs300_ultra || {};
      topH = cnt > 0
        ? `持仓${cnt}只（${top3}${cnt > 3 ? "…" : ""}）<div class="kpi-meta"><span class="kpi-chip">Score/vol60</span><span class="kpi-chip">纯现金防守</span><span class="kpi-chip">池${s8u.pool_reset_tag || "-"}</span></div>`
        : `待首个交易日建仓 (Score/vol60 · 纯现金防守)`;
    } else if (s.id === "m4_ultra_wf") {
      const posL = (a.positions || []).map(p => `${p.name}(${p.code.slice(2)}) ${p.weight_pct.toFixed(0)}%`).join(" + ");
      topH = posL ? ("持仓: " + posL) : "待首个交易日建仓 (核周五+卫三五 + 满额美金核)";
    } else {
      topH = "持仓: " + ((a.positions || []).map(p => `${p.name}(${p.code.slice(2)}) ${p.weight_pct.toFixed(0)}%`).join(" + ") || "100% 现金");
    }
    const sc = stratColors[s.id] || "#3b82f6";
    return {
      sid: s.id,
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
      ? `<span style="color:#fbbf24;font-weight:700;">⚖️ 仓位失衡 ${wM4.toFixed(1)}% / ${wAh.toFixed(1)}%（建议调回50/50）</span>`
      : (isNearImb
        ? `<span style="color:#fcd34d;font-weight:600;">💡 M4 ${wM4.toFixed(1)}% / 高股息 ${wAh.toFixed(1)}%（新资金优先补${lightName}）</span>`
        : `<div class="kpi-meta"><span class="kpi-chip">M4 ${wM4.toFixed(1)}% / 股息 ${wAh.toFixed(1)}%</span><span class="kpi-chip">🟢平衡</span><span class="kpi-chip">55/45提示 · 60/40预警</span></div>`));
  kpis.push({
    sid: "combo_m4_ah",
    label: `⭐⑤ ${cSpec.name}`,
    val: `${cEq.toFixed(0)} 元`,
    sub: `累计 <span class="${clsColor(cCum)}">${fmtPct(cCum)}</span> | 今日 <span class="${clsColor(cDay)}">${fmtPct(cDay)}</span> | 回撤 ${(cDd*100).toFixed(2)}%<br/>${balTxt}`,
    cls: clsColor(cCum),
    accent: (isImb || rebalToday)
      ? "border-top:3px solid #f59e0b;background:linear-gradient(180deg, rgba(245,158,11,0.12) 0%, var(--card) 55%);"
      : "border-top:3px solid #ec4899;background:linear-gradient(180deg, rgba(236,72,153,0.08) 0%, var(--card) 55%);",
  });

  // 7th KPI card: Combo Pro 50/50 (50% M4 + 50% HS300-Pro)
  const c2Spec = mp.combo_v2_spec || { name: "双核组合 Pro 50/50", formula: "50% 周频冠军M4 + 50% 沪深300高股息Top4(Pro)" };
  const c2Eq = eqLast ? Number(eqLast.combo_m4_hs300_equity || 100000) : 100000;
  const c2Cum = eqLast ? Number(eqLast.combo_m4_hs300_cum_ret || 0) : 0;
  const c2Day = eqLast ? Number(eqLast.combo_m4_hs300_daily_ret || 0) : 0;
  const c2Dd = eqLast ? Number(eqLast.combo_m4_hs300_dd || 0) : 0;
  const c2State = mp.combo_v2_state || {};
  const hsEq = Number(((mp.accounts || {}).hs300_div20 || {}).equity || 100000);
  const m4Leg2 = (c2State.leg_m4 !== undefined) ? Number(c2State.leg_m4) : 0.5 * m4Eq;
  const hsLeg2 = (c2State.leg_hs300 !== undefined) ? Number(c2State.leg_hs300) : 0.5 * hsEq;
  const tot2 = m4Leg2 + hsLeg2;
  const wM42 = tot2 > 0 ? (m4Leg2 / tot2 * 100) : 50;
  const wHs2 = 100 - wM42;
  const isImb2 = Math.abs(wM42 - 50) >= 10;
  const isNear2 = !isImb2 && Math.abs(wM42 - 50) >= 5;
  const rebal2Today = Boolean(eqLast && c2State.last_rebal_date && c2State.last_rebal_date === eqLast.date);
  const heavy2 = wM42 >= 50 ? "②M4" : "⑥HS300-Pro";
  const light2 = wM42 >= 50 ? "⑥HS300-Pro" : "②M4";
  const bal2Txt = rebal2Today
    ? `<span style="color:#c084fc;font-weight:700;">⚖️ 今日触发60/40再平衡</span>`
    : (isImb2
      ? `<span style="color:#fbbf24;font-weight:700;">⚖️ 仓位失衡 ${wM42.toFixed(1)}% / ${wHs2.toFixed(1)}%</span>`
      : (isNear2
        ? `<span style="color:#d8b4fe;font-weight:600;">💡 M4 ${wM42.toFixed(1)}% / Pro ${wHs2.toFixed(1)}%（新钱补${light2}）</span>`
        : `<div class="kpi-meta"><span class="kpi-chip">M4 ${wM42.toFixed(1)}% / Pro ${wHs2.toFixed(1)}%</span><span class="kpi-chip">🟢平衡</span><span class="kpi-chip">纯现金无债</span></div>`));
  kpis.push({
    sid: "combo_m4_hs300",
    label: `🚀⑦ ${c2Spec.name}`,
    val: `${c2Eq.toFixed(0)} 元`,
    sub: `累计 <span class="${clsColor(c2Cum)}">${fmtPct(c2Cum)}</span> | 今日 <span class="${clsColor(c2Day)}">${fmtPct(c2Day)}</span> | 回撤 ${(c2Dd*100).toFixed(2)}%<br/>${bal2Txt}`,
    cls: clsColor(c2Cum),
    accent: "border-top:3px solid #a855f7;background:linear-gradient(180deg, rgba(168,85,247,0.10) 0%, var(--card) 55%);",
  });

  // 8th KPI card (Flagship!): Combo Ultra 中频错峰 50/50
  const cuSpec = mp.combo_ultra_spec || { name: "双核 Ultra 中频错峰 50/50" };
  const cuStarted = Boolean(eqLast && eqLast.combo_ultra_equity !== null && eqLast.combo_ultra_equity !== undefined && Number(eqLast.combo_ultra_equity) > 0);
  const cuEq = cuStarted ? Number(eqLast.combo_ultra_equity) : 100000;
  const cuCum = cuStarted ? Number(eqLast.combo_ultra_cum_ret || 0) : 0;
  const cuDay = cuStarted ? Number(eqLast.combo_ultra_daily_ret || 0) : 0;
  const cuDd = cuStarted ? Number(eqLast.combo_ultra_dd || 0) : 0;
  const cuState = mp.combo_ultra_state || {};
  const m4uEq = Number(((mp.accounts || {}).m4_ultra_wf || {}).equity || 100000);
  const hsuEq = Number(((mp.accounts || {}).hs300_ultra || {}).equity || 100000);
  const cuLegM = (cuState.leg_m4 !== undefined) ? Number(cuState.leg_m4) : 0.5 * m4uEq;
  const cuLegH = (cuState.leg_hs300 !== undefined) ? Number(cuState.leg_hs300) : 0.5 * hsuEq;
  const cuTot = cuLegM + cuLegH;
  const wU = cuTot > 0 ? (cuLegM / cuTot * 100) : 50;
  const isImbU = cuStarted && Math.abs(wU - 50) >= 10;
  const isNearU = cuStarted && !isImbU && Math.abs(wU - 50) >= 5;
  const lightU = wU >= 50 ? "⑧-股票腿" : "⑧-ETF腿";
  const cuSub = cuStarted
    ? `累计 <span class="${clsColor(cuCum)}">${fmtPct(cuCum)}</span> | 今日 <span class="${clsColor(cuDay)}">${fmtPct(cuDay)}</span> | 回撤 ${(cuDd*100).toFixed(2)}%<br/><div class="kpi-meta"><span class="kpi-chip">ETF ${wU.toFixed(1)}% / 股 ${(100-wU).toFixed(1)}%</span><span class="kpi-chip">核周五+卫三五·6%防碎单</span><span class="kpi-chip">无长债纯三核</span></div>`
    : `19y回测 <b>+19.15% / -11.50% / UW282d</b><br/><div class="kpi-meta"><span class="kpi-chip">待下个交易日建仓</span><a href="javascript:void(0)" onclick="switchTab('ultra8')" style="color:#5eead4;font-weight:700;text-decoration:none;">详情页 ↗</a></div>`;
  kpis.unshift({
    sid: "combo_ultra",
    label: `💎⑧ ${cuSpec.name}`,
    val: cuStarted ? `${cuEq.toFixed(0)} 元` : `100,000 元 (待启)`,
    sub: cuSub,
    cls: cuStarted ? clsColor(cuCum) : "",
    accent: "border-top:3px solid #14b8a6;background:linear-gradient(180deg, rgba(20,184,166,0.14) 0%, var(--card) 58%);",
  });

  const renderKpiCards = (list, bigVal = false) => list.map(k => `
    <div class="card" style="margin-bottom:0;${k.accent}">
      <div class="kpi-label">${k.label}</div>
      <div class="kpi-val ${k.cls}" style="font-size:${bigVal ? '1.38rem' : '1.12rem'}">${k.val}</div>
      <div class="kpi-sub">${k.sub}</div>
    </div>
  `).join("");
  const pickBySid = (order) => order.map(id => kpis.find(x => x.sid === id)).filter(Boolean);
  const mainEl = document.getElementById("paper-kpis-main");
  const legsEl = document.getElementById("paper-kpis-legs");
  const obsEl = document.getElementById("paper-kpis-obs");
  if (mainEl) mainEl.innerHTML = renderKpiCards(pickBySid(["combo_ultra", "combo_m4_hs300"]), true);
  if (legsEl) legsEl.innerHTML = renderKpiCards(pickBySid(["m4_ultra_wf", "hs300_ultra", "m4_weekly", "hs300_div20"]), false);
  if (obsEl) obsEl.innerHTML = renderKpiCards(pickBySid(["combo_m4_ah", "m1_daily", "s15_dividend", "ah_div20"]), false);

  if (eqLast) {
    const imbBanner = rebalToday
      ? `<span style="display:inline-block;margin-right:8px;padding:1px 6px;border-radius:4px;background:rgba(245,158,11,0.2);border:1px solid #f59e0b;color:#fcd34d;font-weight:700;">⚖️ 今日触发60/40再平衡 (${cState.last_rebal_ratio || ""} → 50/50)</span>`
      : (isImb
        ? `<span style="display:inline-block;margin-right:8px;padding:1px 6px;border-radius:4px;background:rgba(245,158,11,0.2);border:1px solid #f59e0b;color:#fcd34d;font-weight:700;">⚖️ 双核仓位失衡(${wM4.toFixed(1)}/${wAh.toFixed(1)})：建议将 ${heavyName} 约 ${driftPct}% 总资金移向 ${lightName}</span>`
        : (isNearImb
          ? `<span style="display:inline-block;margin-right:8px;padding:1px 6px;border-radius:4px;background:rgba(245,158,11,0.14);border:1px solid rgba(245,158,11,0.6);color:#fde68a;font-weight:600;">💡 双核接近60/40(${wM4.toFixed(1)}/${wAh.toFixed(1)})：如有新资金可优先补${lightName}</span>`
          : ""));
    const imbuBanner = isImbU
      ? `<span style="display:inline-block;margin-right:8px;padding:1px 6px;border-radius:4px;background:rgba(20,184,166,0.22);border:1px solid #14b8a6;color:#99f6e4;font-weight:700;">⚖️ ⑧双核Ultra中频错峰失衡(${wU.toFixed(1)}/${(100-wU).toFixed(1)})：移向 ${lightU}</span>`
      : (isNearU
        ? `<span style="display:inline-block;margin-right:8px;padding:1px 6px;border-radius:4px;background:rgba(20,184,166,0.14);border:1px solid rgba(20,184,166,0.65);color:#99f6e4;font-weight:600;">💡 ⑧双核Ultra中频错峰接近60/40(${wU.toFixed(1)}/${(100-wU).toFixed(1)})：新资金优先补${lightU}</span>`
        : "");
    const imb2Banner = isImb2
      ? `<span style="display:inline-block;margin-right:8px;padding:1px 6px;border-radius:4px;background:rgba(168,85,247,0.2);border:1px solid #a855f7;color:#e9d5ff;font-weight:700;">⚖️ ⑦双核Pro失衡(${wM42.toFixed(1)}/${wHs2.toFixed(1)})：移向 ${light2}</span>`
      : (isNear2
        ? `<span style="display:inline-block;margin-right:8px;padding:1px 6px;border-radius:4px;background:rgba(168,85,247,0.14);border:1px solid rgba(168,85,247,0.6);color:#e9d5ff;font-weight:600;">💡 ⑦双核Pro接近60/40(${wM42.toFixed(1)}/${wHs2.toFixed(1)})：新资金优先补${light2}</span>`
        : "");
    document.getElementById("signal-box").innerHTML =
      ((imbuBanner || imb2Banner || imbBanner) ? `<div style="margin-bottom:6px;">${imbuBanner}${imb2Banner}${imbBanner}</div>` : "") +
      `<div class="bench-bar">` +
      `<div class="bench-items">` +
      `<span style="font-weight:700;color:#e2e8f0;white-space:nowrap;">基准对比 (${eqLast.date}, 10万起点):</span>` +
      `<span class="bench-item">纳指ETF <b>${Number(eqLast.bench_513100||100000).toFixed(0)}</b></span>` +
      `<span class="bench-item">标普500 <b>${Number(eqLast.bench_513500||100000).toFixed(0)}</b></span>` +
      `<span class="bench-item">中证红利 <b>${Number(eqLast.bench_515180||100000).toFixed(0)}</b></span>` +
      `<span class="bench-item">沪深300 <b>${Number(eqLast.bench_510300||100000).toFixed(0)}</b></span>` +
      `<span class="bench-item">纳指IXIC <b>${Number(eqLast.bench_ixic||100000).toFixed(0)}</b></span>` +
      `</div>` +
      `<div class="bench-links">` +
      `<a href="javascript:void(0)" onclick="switchTab('ultra8')" class="bench-link" style="color:#5eead4;font-weight:700;">⚖️ 双方案对比 →</a>` +
      `<a href="javascript:void(0)" onclick="switchTab('hs300')" class="bench-link" style="color:#67e8f9;">🧩 底层双腿 →</a>` +
      `<a href="javascript:void(0)" onclick="switchTab('guide')" class="bench-link" style="color:#60a5fa;">📖 使用手册 →</a>` +
      `<a href="javascript:void(0)" onclick="switchTab('archive')" class="bench-link" style="color:#cbd5e1;">🔭 观察池①③④⑤ →</a>` +
      `</div></div>`;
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
    const validIdx = [];
    for (let i = 0; i < dates.length; i++) {
      const rv = s.values[i];
      if (rv !== null && rv !== undefined && Number.isFinite(Number(rv))) validIdx.push(i);
    }
    if (validIdx.length === 0) return;
    if (validIdx.length === 1) {
      const i0 = validIdx[0];
      html += `<circle cx="${xAt(i0).toFixed(1)}" cy="${yAt(Number(s.values[i0])).toFixed(1)}" r="4.5" fill="${s.color}" />`;
    } else {
      const dashAttr = s.dash ? `stroke-dasharray="${s.dash}"` : "";
      let seg = [];
      for (let i = 0; i < dates.length; i++) {
        const rv = s.values[i];
        if (rv !== null && rv !== undefined && Number.isFinite(Number(rv))) {
          seg.push(`${xAt(i).toFixed(1)},${yAt(Number(rv)).toFixed(1)}`);
        } else if (seg.length > 0) {
          if (seg.length > 1) html += `<polyline fill="none" stroke="${s.color}" stroke-width="${s.width || 2}" ${dashAttr} points="${seg.join(" ")}" />`;
          seg = [];
        }
      }
      if (seg.length > 1) {
        html += `<polyline fill="none" stroke="${s.color}" stroke-width="${s.width || 2}" ${dashAttr} points="${seg.join(" ")}" />`;
      }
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
    const tipY = (s) => {
      const rv = s.values[idx];
      if (rv === null || rv === undefined) return Infinity;
      const nv = Number(rv);
      if (!Number.isFinite(nv)) return Infinity;
      const py = yAt(nv);
      return Number.isFinite(py) ? py : Infinity;
    };
    const orderedSeries = cfg.sortTip === false
      ? series
      : series.slice().sort((a, b) => tipY(a) - tipY(b));
    orderedSeries.forEach(s => {
      const rv = s.values[idx];
      const disp = (rv === null || rv === undefined || !Number.isFinite(Number(rv))) ? "待启" : yFmt(Number(rv));
      rows += `<div style="color:${s.color}">${s.name}: ${disp}</div>`;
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
  const numOrNull = (v) => (v !== null && v !== undefined && Number(v) > 0) ? Number(v) : null;
  let stratSeries = [];
  if (mpChartView === "dual_main") {
    stratSeries = [
      { name: "💎⑧ 双核Ultra中频", color: "#14b8a6", width: 3.0, values: rows.map(r => numOrNull(r.combo_ultra_equity)) },
      { name: "🚀⑦ 双核Pro低频", color: "#a855f7", width: 2.7, values: rows.map(r => Number(r.combo_m4_hs300_equity || 100000)) },
    ];
  } else if (mpChartView === "u8_legs") {
    stratSeries = [
      { name: "💎⑧ 双核Ultra中频", color: "#14b8a6", width: 2.8, values: rows.map(r => numOrNull(r.combo_ultra_equity)) },
      { name: "⑧-ETF 中频错峰", color: "#0ea5e9", width: 2.2, values: rows.map(r => numOrNull(r.m4_ultra_wf_equity)) },
      { name: "⑧-股票 Ultra", color: "#22c55e", width: 2.2, values: rows.map(r => numOrNull(r.hs300_ultra_equity)) },
      { name: "🚀⑦ 双核Pro", color: "#a855f7", width: 2.2, dash: "5,3", values: rows.map(r => Number(r.combo_m4_hs300_equity || 100000)) },
      { name: "② 周频 M4", color: "#38bdf8", width: 1.8, dash: "4,3", values: rows.map(r => Number(r.m4_weekly_equity)) },
      { name: "⑥ HS300-Pro", color: "#f59e0b", width: 1.8, dash: "4,3", values: rows.map(r => Number(r.hs300_div20_equity || 100000)) },
    ];
  } else if (mpChartView === "etf_leg") {
    stratSeries = [
      { name: "⑧-ETF腿 M4-Ultra中频错峰", color: "#14b8a6", width: 2.8, values: rows.map(r => numOrNull(r.m4_ultra_wf_equity)) },
      { name: "② 周频冠军 M4", color: "#0ea5e9", width: 2.3, dash: "5,3", values: rows.map(r => Number(r.m4_weekly_equity)) },
    ];
  } else if (mpChartView === "stock_leg") {
    stratSeries = [
      { name: "⑧-股票腿 HS300-Ultra", color: "#0284c7", width: 2.8, values: rows.map(r => numOrNull(r.hs300_ultra_equity)) },
      { name: "⑥ HS300-Pro", color: "#f59e0b", width: 2.3, dash: "5,3", values: rows.map(r => Number(r.hs300_div20_equity || 100000)) },
    ];
  } else {
    stratSeries = [
      { name: "① 日频 M1", color: "#ef4444", width: 2.0, values: rows.map(r => Number(r.m1_daily_equity)) },
      { name: "② 周频 M4", color: "#0ea5e9", width: 2.1, values: rows.map(r => Number(r.m4_weekly_equity)) },
      { name: "③ 红利 S15", color: "#10b981", width: 2.0, values: rows.map(r => Number(r.s15_dividend_equity)) },
      { name: "④ 原生高股息", color: "#f59e0b", width: 2.0, values: rows.map(r => Number(r.ah_div20_equity || 100000)) },
      { name: "⭐⑤ 双核50/50", color: "#ec4899", width: 2.5, values: rows.map(r => Number(r.combo_m4_ah_equity || 100000)) },
      { name: "⑥ HS300-Pro", color: "#06b6d4", width: 2.1, values: rows.map(r => Number(r.hs300_div20_equity || 100000)) },
      { name: "🚀⑦ 双核Pro50/50", color: "#a855f7", width: 2.7, values: rows.map(r => Number(r.combo_m4_hs300_equity || 100000)) },
      { name: "💎⑧ 双核Ultra中频错峰", color: "#14b8a6", width: 2.9, values: rows.map(r => numOrNull(r.combo_ultra_equity)) },
    ];
  }
  const benchSeries = showMpBench ? (mpChartView === "dual_main" ? [
    { name: "纳指ETF(513100)", color: "#8b5cf6", width: 1.7, dash: "4,3", values: rows.map(r => Number(r.bench_513100)) },
    { name: "沪深300(510300)", color: "#94a3b8", width: 1.6, dash: "5,4", values: rows.map(r => Number(r.bench_510300)) },
  ] : [
    { name: "纳指ETF(513100)", color: "#8b5cf6", width: 1.6, dash: "3,2", values: rows.map(r => Number(r.bench_513100)) },
    { name: "标普500(513500)", color: "#3b82f6", width: 1.4, dash: "4,3", values: rows.map(r => Number(r.bench_513500)) },
    { name: "红利ETF(515180)", color: "#22c55e", width: 1.3, dash: "2,2", values: rows.map(r => Number(r.bench_515180)) },
    { name: "沪深300(510300)", color: "#94a3b8", width: 1.3, dash: "5,4", values: rows.map(r => Number(r.bench_510300)) },
    { name: "纳指IXIC", color: "#c084fc", width: 1.3, dash: "6,3", values: rows.map(r => Number(r.bench_ixic)) },
  ]) : [];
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

function matchMpAccountFilter(sid, filt) {
  if (filt === "all") return true;
  if (filt === "dual_main") return ["m4_ultra_wf", "hs300_ultra", "m4_weekly", "hs300_div20"].includes(sid);
  if (filt === "u8_both") return ["m4_ultra_wf", "hs300_ultra"].includes(sid);
  if (filt === "s7_both") return ["m4_weekly", "hs300_div20"].includes(sid);
  if (filt === "obs_only") return ["m1_daily", "s15_dividend", "ah_div20"].includes(sid);
  return sid === filt;
}

function renderMpHoldings() {
  const mp = DATA.multi_paper;
  const filt = document.getElementById("mp-hold-filter").value;
  if (!mp || !mp.accounts) return;
  const order = ["m4_ultra_wf", "hs300_ultra", "m4_weekly", "hs300_div20", "m1_daily", "s15_dividend", "ah_div20"];
  const avail = mp.strategies.map(s => s.id);
  const sids = order.filter(id => avail.includes(id)).concat(avail.filter(id => !order.includes(id))).filter(sid => matchMpAccountFilter(sid, filt));
  const sCol = { m1_daily: "#ef4444", m4_weekly: "#0ea5e9", s15_dividend: "#10b981", ah_div20: "#f59e0b", hs300_div20: "#06b6d4", m4_ultra_wf: "#14b8a6", hs300_ultra: "#0284c7" };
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
  const matchFilt = (sid) => matchMpAccountFilter(sid, filt);
  const list = (mp && mp.trades ? mp.trades : []).filter(t =>
    matchFilt(t.strategy) && (actFilt === "all" || t.action === actFilt)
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
  const matchFilt = (sid) => matchMpAccountFilter(sid, filt);
  const list = (mp && mp.decisions ? mp.decisions : []).filter(d =>
    matchFilt(d.strategy) && (!rebalOnly || d.action_type === "REBALANCE")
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
    return [names[ver] + tag + gate, s.metrics_close.full, s.metrics_close.oos, s.metrics_next_open.oos, ver];
  });
  if (cd.benchmarks_12y) {
    if (cd.benchmarks_12y.hs300) rows.push(["沪深300基准 (H00300)", cd.benchmarks_12y.hs300.full, cd.benchmarks_12y.hs300.oos, null, "hs300"]);
    if (cd.benchmarks_12y.nasdaq) rows.push(["纳斯达克指数 (IXIC)", cd.benchmarks_12y.nasdaq.full, cd.benchmarks_12y.nasdaq.oos, null, "nasdaq"]);
  }

  const duw = DATA.csi_dividend_uw || {};
  document.getElementById("div-metrics-table").innerHTML = `<table>
    <thead><tr><th>策略</th><th class="num">12.5年累计</th><th class="num">12.5年年化</th><th class="num">最大回撤</th><th class="num">回撤修复</th><th class="num">被套天数</th><th class="num">夏普</th><th class="num">卡玛</th><th class="num">年换手</th><th class="num">平均操作间隔</th><th class="num">OOS年化</th><th class="num">OOS回撤</th><th class="num">OOS修复</th><th class="num">OOS被套</th><th class="num">OOS卡玛</th><th class="num">OOS次日开盘</th></tr></thead>
    <tbody>${rows.map(([lbl, f, o, oo, uKey]) => {
      const uf = (duw[uKey] || {}).full;
      const uo = (duw[uKey] || {}).oos;
      return `<tr>
      <td>${lbl}</td>
      <td class="num ${clsColor(f.total_return)}">${fmtPct(f.total_return)}</td>
      <td class="num ${clsColor(f.cagr)}">${fmtPct(f.cagr)}</td>
      <td class="num neg">${(f.max_drawdown*100).toFixed(2)}%</td>
      <td class="num">${fmtRec(f)}</td>
      <td class="num">${fmtUw(uf)}</td>
      <td class="num">${f.sharpe.toFixed(2)}</td>
      <td class="num">${f.calmar.toFixed(2)}</td>
      <td class="num">${f.annual_turnover.toFixed(1)}x</td>
      <td class="num">${fmtOpFreq(f)}</td>
      <td class="num ${clsColor(o.cagr)}">${fmtPct(o.cagr)}</td>
      <td class="num neg">${(o.max_drawdown*100).toFixed(2)}%</td>
      <td class="num">${fmtRec(o)}</td>
      <td class="num">${fmtUw(uo)}</td>
      <td class="num">${o.calmar.toFixed(2)}</td>
      <td class="num ${oo ? clsColor(oo.cagr) : ''}">${oo ? fmtPct(oo.cagr) : '-'}</td>
    </tr>`;
    }).join("")}</tbody></table>`;

  if (cd.common_vs_v4) {
    const c = cd.common_vs_v4;
    const crows = [
      ["中证红利静态持有 S0", c.s0.full, c.s0.oos, "common_s0"],
      [`中证红利最优 ${sw} ⭐`, c.s_best.full, c.s_best.oos, "common_s_best"],
      [`多资产最优 ${maVer}`, c.v4_close.full, c.v4_close.oos, "common_v4_close"],
      [`混合组合 50% ${maVer} + 50% ${sw}`, c.blend_50_50.full, c.blend_50_50.oos, "common_blend_50_50"],
    ];
    if (c.hs300) crows.push(["沪深300基准 (H00300)", c.hs300.full, c.hs300.oos, "common_hs300"]);
    if (c.nasdaq) crows.push(["纳斯达克指数 (IXIC)", c.nasdaq.full, c.nasdaq.oos, "common_nasdaq"]);
    document.getElementById("csi-v4-table").innerHTML = `<table>
      <thead><tr><th>策略 (2017-06~2026-12同区间)</th><th class="num">全区间累计</th><th class="num">全区间年化</th><th class="num">全区间回撤</th><th class="num">回撤修复</th><th class="num">被套天数</th><th class="num">全区间卡玛</th><th class="num">平均操作间隔</th><th class="num">OOS年化</th><th class="num">OOS回撤</th><th class="num">OOS卡玛</th></tr></thead>
      <tbody>${crows.map(([lbl, f, o, uKey]) => `<tr>
        <td>${lbl}</td>
        <td class="num ${clsColor(f.total_return)}">${fmtPct(f.total_return)}</td>
        <td class="num ${clsColor(f.cagr)}">${fmtPct(f.cagr)}</td>
        <td class="num neg">${(f.max_drawdown*100).toFixed(2)}%</td>
        <td class="num">${fmtRec(f)}</td>
        <td class="num">${fmtUw(duw[uKey])}</td>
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

  const awUw = DATA.all_weather_uw || {};
  const renderAwTable = (elId, cad) => {
    const fams = ["m1", "m2", "m3", "m4", "m5"];
    const winFam = aw.winners[cad].family;
    document.getElementById(elId).innerHTML = `<table>
      <thead><tr><th>策略</th><th>过关</th><th class="num">CV分</th><th class="num">全期年化</th><th class="num">全期回撤</th><th class="num">夏普</th><th class="num">卡玛</th><th class="num">OOS年化</th><th class="num">OOS回撤</th><th class="num">35%延迟全期P50</th><th class="num">35%延迟OOS P50</th><th class="num">次日开盘OOS</th><th class="num">双倍滑点全期</th><th class="num">回撤修复</th><th class="num">被套天数</th><th class="num">平均操作间隔(展示)</th></tr></thead>
      <tbody>${fams.map(fk => {
        const m = aw.models[cad][fk];
        const star = fk === winFam ? " ⭐" : "";
        const uwObj = awUw[cad + "_" + fk];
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
          <td class="num">${fmtUw(uwObj)}</td>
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
    label: "近 8 年统一同窗：2019-01-02 ~ 2026-12-21（100% 真实场内 ETF + 真实个股 · 严格FIFO红利税 + 15bps · ②已启用周频锁仓2%防碎单）",
    note: "<b>指标口径说明：</b><b>回撤修复</b> = 最大回撤<b>谷底→收复前高</b>交易日数；<b>被套天数</b> = 最大回撤<b>前高→收复前高完整被套</b>交易日数（下跌+修复=总被套，括号内为全周期最长水下天数，均取 5 偏移单一代表中位序列）。<b>⑥/⑦/💎⑧ 均为纯现金/短融风控（无长债 511010）</b>。<b>💎⑧</b> 采用 2007-07 预热 5 偏移中位数 + <b>核周五+卫三五 · 6% ETF防碎单</b>；同口径 ⑧ vs ⑦ 差值对账见顶部「💎 策略⑧ 中频错峰(Ultra)」专页。夏普比率 = 年化平均收益÷波动率；卡玛比率 = CAGR÷|最大回撤|。",
    rows: [
      { cls: "", name: "② 周频冠军 M4 (周频锁仓·2%防碎单)", cagr: "+24.70%", mdd: "-13.98%", rec: "193天", uw: "236天 (最长342天)", vol: "17.00%", sh: "1.38", cal: "1.77", freq: "6.6天 (~10自然日)", ord: "2.82 笔", hold: "2.35 只" },
      { cls: "", name: "④ 原生高股息 Top4 (双护盾·税后)", cagr: "+23.84%", mdd: "-18.66%", rec: "82天", uw: "258天 (最长302天)", vol: "18.62%", sh: "1.24", cal: "1.34", freq: "11.3天 (~17自然日)", ord: "3.47 笔", hold: "3.40 只" },
      { cls: "", name: "⑥ 沪深300高股息 Top4 (Pro·税后)", cagr: "+25.78%", mdd: "-18.30%", rec: "127天", uw: "235天", vol: "18.58%", sh: "1.32", cal: "1.27", freq: "13.8天 (~21自然日)", ord: "3.86 笔", hold: "3.97 只" },
      { cls: "row-combo-alt", name: "⭐⑤ 原生双核 50/50 (60/40再平衡)", cagr: "+24.40%", mdd: "-10.49%", rec: "52天", uw: "96天 (最长236天)", vol: "14.00%", sh: "1.60", cal: "2.28", freq: "60/40 再平衡 3次", ord: "—", hold: "约 5.8 只" },
      { cls: "row-combo-hi", name: "🚀⑦ 双核 Pro 50/50 (60/40再平衡)", cagr: "+25.25%", mdd: "-11.48%", rec: "102天", uw: "111天 (最长136天)", vol: "14.13%", sh: "1.66", cal: "2.19", freq: "60/40 再平衡 2次", ord: "—", hold: "约 6.3 只" },
      { cls: "row-combo-u8", name: "💎⑧ 双核 Ultra 中频错峰 50/50 (核周五+卫三五·6%防碎单)", cagr: "+26.23%", mdd: "-10.83%", rec: "70天", uw: "112天 (最长134天)", vol: "13.92%", sh: "1.75", cal: "2.31", freq: "60/40 再平衡 2次 (核周五卫三五)", ord: "—", hold: "约 7.0 只" },
      { cls: "", name: "基准 · 纳指 ETF (513100)", cagr: "+23.25%", mdd: "-28.57%", rec: "106天", uw: "130天 (最长379天)", vol: "24.11%", sh: "0.99", cal: "0.81", freq: "静态持有", ord: "—", hold: "1 只" },
      { cls: "", name: "基准 · 纳斯达克 IXIC (美元)", cagr: "+18.83%", mdd: "-36.40%", rec: "281天", uw: "551天", vol: "23.81%", sh: "0.84", cal: "0.52", freq: "静态持有", ord: "—", hold: "1 只" },
      { cls: "", name: "基准 · 沪深300指数", cagr: "+3.92%", mdd: "-45.60%", rec: "未收回", uw: "未解套 (最长1418天+)", vol: "18.99%", sh: "0.30", cal: "0.09", freq: "静态持有", ord: "—", hold: "1 只" },
    ],
  },
  "12y": {
    label: "12.5 年真实场内统一同窗：2014-07-01 ~ 2026-12-21（覆盖 2015股灾 / 2016熔断 / 2018熊市 / 2020疫情 / 2022加息）",
    note: "<b>升级亮点（均扣严格 FIFO 红利税 + 15bps · ②已启用周频锁仓2%防碎单）：</b>⑥ 单独把最大回撤从 ④ 的 -23.12% 压到 <b>-18.30%</b>、被套天数从 651 天砍到 <b>235 天</b>（最长水下 441 天）；<b>🚀⑦ 双核Pro 50/50</b> 达 <b>+25.22% / -12.74% / 被套 261 天（最长 363 天）/ 卡玛 1.93</b>；<b>💎⑧ 双核 Ultra 中频错峰（核周五+卫三五·6%防碎单·无长债）</b>进一步达 <b>+25.65% / -11.74% / 修复 115 天 / 最长水下 276 天 / 夏普 1.73 / 卡玛 2.14</b>（注：💎⑧ 采用 2007-07 预热 5 偏移中位数口径；同口径 ⑧ vs ⑦ 差值见「💎 策略⑧」专页）。",
    rows: [
      { cls: "", name: "② 周频冠军 M4 (周频锁仓·2%防碎单)", cagr: "+22.32%", mdd: "-20.25%", rec: "229天", uw: "373天", vol: "16.44%", sh: "1.31", cal: "1.10", freq: "6.8天 (~10自然日)", ord: "2.77 笔", hold: "2.30 只" },
      { cls: "", name: "④ 原生高股息 Top4 (双护盾·税后)", cagr: "+24.10%", mdd: "-23.12%", rec: "137天", uw: "651天", vol: "17.92%", sh: "1.29", cal: "1.06", freq: "11.1天 (~17自然日)", ord: "3.40 笔", hold: "3.22 只" },
      { cls: "", name: "⑥ 沪深300高股息 Top4 (Pro·税后)", cagr: "+26.62%", mdd: "-18.30%", rec: "127天", uw: "235天 (最长441天)", vol: "17.72%", sh: "1.40", cal: "1.33", freq: "14.2天 (~21自然日)", ord: "3.88 笔", hold: "3.72 只" },
      { cls: "row-combo-alt", name: "⭐⑤ 原生双核 50/50 (60/40再平衡)", cagr: "+23.26%", mdd: "-13.09%", rec: "83天", uw: "280天", vol: "13.63%", sh: "1.60", cal: "1.86", freq: "60/40 再平衡 2次", ord: "—", hold: "约 5.5 只" },
      { cls: "row-combo-hi", name: "🚀⑦ 双核 Pro 50/50 (60/40再平衡)", cagr: "+25.22%", mdd: "-12.74%", rec: "201天", uw: "261天 (最长363天)", vol: "13.78%", sh: "1.69", cal: "1.93", freq: "60/40 再平衡 3次", ord: "—", hold: "约 6.0 只" },
      { cls: "row-combo-u8", name: "💎⑧ 双核 Ultra 中频错峰 50/50 (核周五+卫三五·6%防碎单)", cagr: "+25.65%", mdd: "-11.74%", rec: "115天", uw: "137天 (最长276天)", vol: "13.60%", sh: "1.73", cal: "2.14", freq: "60/40 再平衡 3次 (核周五卫三五)", ord: "—", hold: "约 6.8 只" },
      { cls: "", name: "基准 · 纳指 ETF (513100)", cagr: "+20.85%", mdd: "-28.57%", rec: "106天", uw: "130天 (最长379天)", vol: "23.16%", sh: "0.93", cal: "0.73", freq: "静态持有", ord: "—", hold: "1 只" },
      { cls: "", name: "基准 · 纳斯达克 IXIC (美元)", cagr: "+15.41%", mdd: "-36.40%", rec: "281天", uw: "551天", vol: "21.38%", sh: "0.78", cal: "0.42", freq: "静态持有", ord: "—", hold: "1 只" },
      { cls: "", name: "基准 · 沪深300指数", cagr: "+5.21%", mdd: "-46.70%", rec: "1201天", uw: "1360天 (最长1418天+)", vol: "21.42%", sh: "0.34", cal: "0.11", freq: "静态持有", ord: "—", hold: "1 只" },
    ],
  },
  "19y": {
    label: "19 年超长全周期：2008-01-02 ~ 2026-12-21（额外覆盖 2008 全球金融危机与 2011–2014 四年慢熊）",
    note: "<b>口径透明披露（②已启用周频锁仓2%防碎单）：</b>2014-07 ~ 2026-12 为 100% 真实场内 ETF + 个股；2008-01 ~ 2014-06 段 ② 用人民币折算 QQQ/SPY/GLD 与宽基代理，⑥ 动态母池按历史沪深300名单半年度滚动，④ 为静态 20 龙头池。<b>🚀⑦ 双核Pro</b> 19 年最大回撤 <b>-12.66%</b>（最长水下 <b>363 天</b>），年化 <b>+19.10%</b>、夏普 <b>1.40</b>；<b>💎⑧ 双核 Ultra 中频错峰（核周五+卫三五·6%防碎单·无长债）</b>达 <b>+19.15% / -11.50% / 最长水下 282 天 / 夏普 1.44 / 卡玛 1.58</b>（注：💎⑧ 采用 2007-07 预热 5 偏移中位数口径；同口径 ⑧ vs ⑦ 差值见「💎 策略⑧」专页，同口径下 ⑧ 19y 年化领先 ⑦ +0.68%、回撤浅 0.50% 且水下少等 72 天）。",
    rows: [
      { cls: "", name: "② 周频冠军 M4 (周频锁仓·2%防碎单)", cagr: "+16.83%", mdd: "-22.68%", rec: "129天", uw: "334天 (最长373天)", vol: "16.34%", sh: "1.03", cal: "0.74", freq: "6.9天 (~10自然日)", ord: "2.63 笔", hold: "2.16 只" },
      { cls: "", name: "④ 原生高股息 Top4 (双护盾·税后)", cagr: "+17.37%", mdd: "-23.83%", rec: "136天", uw: "650天", vol: "16.26%", sh: "1.04", cal: "0.72", freq: "10.5天 (~16自然日)", ord: "3.25 笔", hold: "3.00 只" },
      { cls: "", name: "⑥ 沪深300高股息 Top4 (Pro·税后)", cagr: "+19.32%", mdd: "-20.66%", rec: "150天", uw: "503天", vol: "15.46%", sh: "1.18", cal: "0.94", freq: "13.8天 (~21自然日)", ord: "3.53 笔", hold: "3.29 只" },
      { cls: "row-combo-alt", name: "⭐⑤ 原生双核 50/50 (60/40再平衡)", cagr: "+16.97%", mdd: "-12.69%", rec: "117天", uw: "330天 (最长344天)", vol: "12.90%", sh: "1.28", cal: "1.25", freq: "60/40 再平衡 1次", ord: "—", hold: "约 5.2 只" },
      { cls: "row-combo-hi", name: "🚀⑦ 双核 Pro 50/50 (60/40再平衡)", cagr: "+19.10%", mdd: "-12.66%", rec: "91天", uw: "102天 (最长363天)", vol: "12.93%", sh: "1.40", cal: "1.48", freq: "60/40 再平衡 5次", ord: "—", hold: "约 5.5 只" },
      { cls: "row-combo-u8", name: "💎⑧ 双核 Ultra 中频错峰 50/50 (核周五+卫三五·6%防碎单)", cagr: "+19.15%", mdd: "-11.50%", rec: "147天", uw: "250天 (最长282天)", vol: "12.45%", sh: "1.44", cal: "1.58", freq: "60/40 再平衡 5次 (核周五卫三五)", ord: "—", hold: "约 6.5 只" },
      { cls: "", name: "基准 · 纳指 (QQQ人民币+513100)", cagr: "+15.64%", mdd: "-52.48%", rec: "500天", uw: "715天", vol: "22.98%", sh: "0.75", cal: "0.30", freq: "静态持有", ord: "—", hold: "1 只" },
      { cls: "", name: "基准 · 纳斯达克 IXIC (美元)", cagr: "+13.15%", mdd: "-51.39%", rec: "429天", uw: "715天", vol: "22.67%", sh: "0.66", cal: "0.26", freq: "静态持有", ord: "—", hold: "1 只" },
      { cls: "", name: "基准 · 沪深300指数", cagr: "-1.63%", mdd: "-71.60%", rec: "2987天", uw: "3183天", vol: "24.42%", sh: "0.06", cal: "-0.02", freq: "静态持有", ord: "—", hold: "1 只" },
    ],
  },
};

let structWin = "19y";
let structStrat = "s8";
let guideViz = "entry";
let c7ContribMode = "buckets";
function setStructStrat(s) {
  structStrat = s;
  [["s8", "struct-strat-s8"], ["s7", "struct-strat-s7"],
   ["s8", "c7c-strat-s8"], ["s7", "c7c-strat-s7"],
   ["s8", "m4s-strat-s8"], ["s7", "m4s-strat-s7"]].forEach(([k, id]) => {
    const b = document.getElementById(id);
    if (b) b.classList.toggle("active", k === s);
  });
  renderStructCharts();
}
function setC7ContribMode(m) {
  c7ContribMode = m;
  ["buckets", "details"].forEach(k => {
    const b = document.getElementById("c7c-mode-" + k);
    if (b) b.classList.toggle("active", k === m);
  });
  renderCombo7Contrib();
}
function setGuideViz(v) {
  guideViz = v;
  ["entry", "c7", "c7contrib", "m4"].forEach(k => {
    const b = document.getElementById("gviz-tab-" + k);
    const p = document.getElementById("gviz-panel-" + k);
    if (b) b.classList.toggle("active", k === v);
    if (p) p.classList.toggle("hidden", k !== v);
  });
  if (v === "entry") {
    const ref = DATA.entry_index_ref || {};
    const ei = DATA.entry_index || {};
    drawEntryIdxChart(
      document.getElementById("entry-idx-svg"),
      document.getElementById("entry-idx-tip"),
      document.getElementById("entry-idx-wrap"),
      ref.history_monthly_19y || ref.history_monthly_18y,
      ei.score,
      structWin,
      document.getElementById("entry-idx-kpi-strip")
    );
  } else if (v === "c7contrib") {
    renderCombo7Contrib();
  } else {
    renderStructCharts();
  }
}
function setStructWin(w) {
  structWin = w;
  ["19y", "12y", "8y"].forEach(k => {
    const b = document.getElementById("st-btn-" + k);
    if (b) b.classList.toggle("active", k === w);
  });
  renderStructCharts();
  const ref = DATA.entry_index_ref || {};
  const ei = DATA.entry_index || {};
  drawEntryIdxChart(
    document.getElementById("entry-idx-svg"),
    document.getElementById("entry-idx-tip"),
    document.getElementById("entry-idx-wrap"),
    ref.history_monthly_19y || ref.history_monthly_18y,
    ei.score,
    structWin,
    document.getElementById("entry-idx-kpi-strip")
  );
}

function drawStackedAreaSvg(svgEl, tipEl, wrapEl, dates, layers, avgMap) {
  if (!svgEl || !dates || !dates.length) return;
  const W = 920, H = 230, padL = 44, padR = 16, padT = 16, padB = 28;
  const pW = W - padL - padR, pH = H - padT - padB;
  const n = dates.length;
  const xAt = i => padL + (n <= 1 ? 0 : (i / (n - 1)) * pW);
  const yAt = v => padT + (1 - v / 100) * pH;

  let parts = [];
  // Grid lines
  [0, 25, 50, 75, 100].forEach(g => {
    const yy = yAt(g);
    parts.push(`<line x1="${padL}" y1="${yy.toFixed(1)}" x2="${W - padR}" y2="${yy.toFixed(1)}" stroke="#334155" stroke-width="0.7" stroke-dasharray="${g === 0 || g === 100 ? '' : '3,3'}"/>`);
    parts.push(`<text x="${padL - 6}" y="${(yy + 3.5).toFixed(1)}" text-anchor="end" fill="#94a3b8" font-size="10">${g}%</text>`);
  });

  // Compute stacked bands
  const cumPrev = new Array(n).fill(0);
  layers.forEach(ly => {
    const vals = ly.values || [];
    const cumCur = cumPrev.map((p, i) => Math.min(100, p + Math.max(0, Number(vals[i] || 0))));
    let dPath = "";
    for (let i = 0; i < n; i++) dPath += (i === 0 ? "M" : "L") + xAt(i).toFixed(1) + "," + yAt(cumCur[i]).toFixed(1);
    for (let i = n - 1; i >= 0; i--) dPath += "L" + xAt(i).toFixed(1) + "," + yAt(cumPrev[i]).toFixed(1);
    dPath += "Z";
    parts.push(`<path d="${dPath}" fill="${ly.color}" fill-opacity="0.86"/>`);
    for (let i = 0; i < n; i++) cumPrev[i] = cumCur[i];
  });

  // X-axis labels (~8-10 evenly spaced)
  const step = Math.max(1, Math.round(n / 9));
  for (let i = 0; i < n; i += step) {
    const xx = xAt(i);
    parts.push(`<text x="${xx.toFixed(1)}" y="${H - 8}" text-anchor="middle" fill="#94a3b8" font-size="10">${dates[i]}</text>`);
  }
  if ((n - 1) % step > step * 0.45) {
    parts.push(`<text x="${xAt(n - 1).toFixed(1)}" y="${H - 8}" text-anchor="end" fill="#94a3b8" font-size="10">${dates[n - 1]}</text>`);
  }

  // Hover guide line & overlay
  parts.push(`<line id="${svgEl.id}-hx" x1="0" y1="${padT}" x2="0" y2="${H - padB}" stroke="#f8fafc" stroke-width="1" stroke-dasharray="3,2" visibility="hidden"/>`);
  parts.push(`<rect x="${padL}" y="${padT}" width="${pW}" height="${pH}" fill="transparent" style="cursor:crosshair;"/>`);
  svgEl.innerHTML = parts.join("");

  const hx = svgEl.querySelector(`#${svgEl.id}-hx`);
  svgEl.onmousemove = (ev) => {
    const rect = svgEl.getBoundingClientRect();
    const mx = ((ev.clientX - rect.left) / Math.max(rect.width, 1)) * W;
    const idx = Math.min(n - 1, Math.max(0, Math.round(((mx - padL) / pW) * (n - 1))));
    const xx = xAt(idx);
    if (hx) { hx.setAttribute("x1", xx.toFixed(1)); hx.setAttribute("x2", xx.toFixed(1)); hx.setAttribute("visibility", "visible"); }
    if (tipEl && wrapEl) {
      const rows = layers.slice().reverse().map(ly =>
        `<div style="display:flex;justify-content:space-between;gap:12px;font-size:11px;">` +
        `<span><i style="display:inline-block;width:8px;height:8px;background:${ly.color};border-radius:2px;margin-right:5px;"></i>${ly.label}</span>` +
        `<b>${Number((ly.values || [])[idx] || 0).toFixed(1)}%</b></div>`
      ).join("");
      tipEl.innerHTML = `<div style="font-weight:700;margin-bottom:3px;color:#e2e8f0;">${dates[idx]}</div>${rows}`;
      tipEl.classList.remove("hidden");
      const wr = wrapEl.getBoundingClientRect();
      let left = ev.clientX - wr.left + 12;
      if (left + 185 > wr.width) left = Math.max(4, ev.clientX - wr.left - 190);
      tipEl.style.left = left + "px";
      tipEl.style.top = "12px";
    }
  };
  svgEl.onmouseleave = () => {
    if (hx) hx.setAttribute("visibility", "hidden");
    if (tipEl) tipEl.classList.add("hidden");
  };
}

function renderStructCharts() {
  const st = DATA.structure_19y || {};
  const startYm = structWin === "8y" ? "2019-01" : (structWin === "12y" ? "2014-07" : "2008-01");
  const avgKey = structWin === "8y" ? "avg_8y" : (structWin === "12y" ? "avg_12y" : "avg_19y");

  const isS8 = (structStrat === "s8") && Boolean(st.combo8_19y);
  const isS8M4 = (structStrat === "s8") && Boolean(st.m4_ultra_19y);

  const m4 = isS8M4 ? st.m4_ultra_19y : st.m4_19y;
  const m4TitleEl = document.getElementById("struct-m4-title");
  if (m4TitleEl) {
    m4TitleEl.style.color = isS8M4 ? "#5eead4" : "#93c5fd";
    m4TitleEl.textContent = isS8M4
      ? "💎 ⑧-ETF腿 M4-Ultra中频错峰（核周五+卫三五·6%防碎单·满额美金核）— 月度平均资产配置（合计 100%）"
      : "② 周频冠军 M4（周频锁仓 · 2%防碎单）— 月度平均资产配置（合计 100%）";
  }
  if (m4 && m4.dates) {
    const idxs = [];
    m4.dates.forEach((d, i) => { if (d >= startYm) idxs.push(i); });
    const dates = idxs.map(i => m4.dates[i]);
    const avg = m4[avgKey] || m4.avg_19y || {};
    const layers = [
      { key: "us", label: "美股 ETF (513100/513500)", color: "#3b82f6", values: idxs.map(i => m4.series.us[i]) },
      { key: "gold", label: "黄金 ETF (518880)", color: "#eab308", values: idxs.map(i => m4.series.gold[i]) },
      { key: "a_eq", label: "A股宽基/成长/券商", color: "#ef4444", values: idxs.map(i => m4.series.a_eq[i]) },
      { key: "a_div_hk", label: "红利/中概 ETF", color: "#f97316", values: idxs.map(i => m4.series.a_div_hk[i]) },
      { key: "cash_def", label: "短融/纯现金防守", color: "#64748b", values: idxs.map(i => m4.series.cash_def[i]) },
    ];
    const legEl = document.getElementById("struct-m4-legend");
    if (legEl) {
      legEl.innerHTML = layers.map(ly => `<span><i class="legend-dot" style="background:${ly.color}"></i>${ly.label} <b>${Number(avg[ly.key] || 0).toFixed(1)}%</b></span>`).join("");
    }
    drawStackedAreaSvg(document.getElementById("struct-m4-svg"), document.getElementById("struct-m4-tip"), document.getElementById("struct-m4-wrap"), dates, layers, avg);
  }

  const c7 = isS8 ? st.combo8_19y : st.combo7_19y;
  const cTitleEl = document.getElementById("struct-combo-title");
  if (cTitleEl) {
    cTitleEl.style.color = isS8 ? "#5eead4" : "#d8b4fe";
    cTitleEl.textContent = isS8
      ? "💎⑧ 双核 Ultra 中频错峰 50/50（穿透到底层：⑧-ETF中频错峰 + ⑧-股票HS300-Ultra）— 月度平均资产配置（合计 100%）"
      : "🚀⑦ 双核 Pro 50/50（穿透到底层：② M4 + ⑥ 沪深300高股息Pro）— 月度平均资产配置（合计 100%）";
  }
  const cSubTitleEl = document.getElementById("struct-combo-contrib-title");
  if (cSubTitleEl) {
    cSubTitleEl.textContent = isS8
      ? "💰 各资产对策略 ⑧ 总收益贡献（8 年 / 12.5 年 / 19 年 · 精确可加 · 负贡献显式展示）"
      : "💰 各资产对策略 ⑦ 总收益贡献（8 年 / 12.5 年 / 19 年 · 精确可加 · 负贡献显式展示）";
  }
  if (c7 && c7.dates) {
    const idxs = [];
    c7.dates.forEach((d, i) => { if (d >= startYm) idxs.push(i); });
    const dates = idxs.map(i => c7.dates[i]);
    const avg = c7[avgKey] || c7.avg_19y || {};
    const layers = isS8 ? [
      { key: "hs300_div", label: "⑧-股票腿 沪深300高股息", color: "#06b6d4", values: idxs.map(i => c7.series.hs300_div[i]) },
      { key: "us", label: "美股 ETF (来自⑧-ETF)", color: "#3b82f6", values: idxs.map(i => c7.series.us[i]) },
      { key: "gold", label: "黄金 ETF (来自⑧-ETF)", color: "#eab308", values: idxs.map(i => c7.series.gold[i]) },
      { key: "a_etf", label: "A股/中概 ETF (来自⑧-ETF)", color: "#ef4444", values: idxs.map(i => c7.series.a_etf[i]) },
      { key: "cash_def", label: "纯现金&短融防守", color: "#64748b", values: idxs.map(i => c7.series.cash_def[i]) },
    ] : [
      { key: "hs300_div", label: "⑥ 沪深300高股息个股", color: "#06b6d4", values: idxs.map(i => c7.series.hs300_div[i]) },
      { key: "us", label: "美股 ETF (来自②)", color: "#3b82f6", values: idxs.map(i => c7.series.us[i]) },
      { key: "gold", label: "黄金 ETF (来自②)", color: "#eab308", values: idxs.map(i => c7.series.gold[i]) },
      { key: "a_etf", label: "A股/中概 ETF (来自②)", color: "#ef4444", values: idxs.map(i => c7.series.a_etf[i]) },
      { key: "cash_def", label: "纯现金&短融防守", color: "#64748b", values: idxs.map(i => c7.series.cash_def[i]) },
    ];
    const legEl = document.getElementById("struct-c7-legend");
    if (legEl) {
      legEl.innerHTML = layers.map(ly => `<span><i class="legend-dot" style="background:${ly.color}"></i>${ly.label} <b>${Number(avg[ly.key] || 0).toFixed(1)}%</b></span>`).join("");
    }
    drawStackedAreaSvg(document.getElementById("struct-c7-svg"), document.getElementById("struct-c7-tip"), document.getElementById("struct-c7-wrap"), dates, layers, avg);
  }
  renderCombo7Contrib();
}

function drawCombo7ContribChart(svgEl, tipEl, wrapEl, hData, items) {
  if (!svgEl || !items || !items.length) return;
  const W = 920;
  const rowH = items.length <= 7 ? 32 : 25;
  const padL = 212, padR = 128, padT = 18, padB = 28;
  const pW = W - padL - padR;
  const pH = items.length * rowH;
  const H = padT + pH + padB;
  svgEl.setAttribute("viewBox", `0 0 ${W} ${H}`);

  const vals = items.map(x => Number(x.cagr_contrib || 0));
  const rawMin = Math.min(0, ...vals);
  const rawMax = Math.max(0.5, ...vals);
  const span = Math.max(rawMax - rawMin, 1.0);
  // Guarantee clear breathing room left of 0% whenever any negative contribution exists
  const minV = rawMin < 0 ? Math.min(rawMin * 1.35, rawMin - span * 0.08, -0.5) : 0;
  const maxV = rawMax * 1.12;
  const xAt = v => padL + ((v - minV) / Math.max(maxV - minV, 1e-9)) * pW;
  const x0 = xAt(0);

  let parts = [];
  // Build clean x ticks including 0%
  const stepCand = [0.25, 0.5, 1, 2, 2.5, 3, 5];
  const tickStep = stepCand.find(s => (maxV - minV) / s <= 8) || 5;
  const tStart = Math.ceil(minV / tickStep) * tickStep;
  const ticks = new Set([0]);
  for (let tv = tStart; tv <= maxV + 1e-9; tv += tickStep) ticks.add(Math.round(tv * 100) / 100);
  Array.from(ticks).sort((a, b) => a - b).forEach(tv => {
    const xx = xAt(tv);
    const isZero = Math.abs(tv) < 1e-9;
    parts.push(`<line x1="${xx.toFixed(1)}" y1="${padT}" x2="${xx.toFixed(1)}" y2="${padT + pH}" stroke="${isZero ? '#cbd5e1' : '#334155'}" stroke-width="${isZero ? '1.4' : '0.7'}" ${isZero ? '' : 'stroke-dasharray="3,3"'}/>`);
    const tLbl = isZero ? "0%" : `${tv > 0 ? '+' : ''}${tv % 1 === 0 ? tv.toFixed(0) : tv.toFixed(1)}%`;
    parts.push(`<text x="${xx.toFixed(1)}" y="${H - 8}" text-anchor="middle" fill="${isZero ? '#e2e8f0' : '#94a3b8'}" font-size="10" font-weight="${isZero ? '700' : '400'}">${tLbl}</text>`);
  });

  // Render rows
  items.forEach((it, idx) => {
    const rawV = Number(it.cagr_contrib || 0);
    const v = Math.abs(rawV) < 0.0005 ? 0 : rawV;
    const rawSh = Number(it.share_pct || 0);
    const sh = Math.abs(rawSh) < 0.05 ? 0 : rawSh;
    const yc = padT + idx * rowH + rowH / 2;
    const barH = Math.max(12, rowH - 10);
    const yb = yc - barH / 2;
    const xv = xAt(v);
    const isNeg = v < 0;
    const barColor = isNeg ? "#22c55e" : (it.color || "#3b82f6");
    const bx = Math.min(x0, xv);
    const bw = Math.max(isNeg || Math.abs(v) > 0.0005 ? 3 : 0, Math.abs(xv - x0));

    parts.push(`<rect class="c7c-hover-row" data-idx="${idx}" x="0" y="${(padT + idx * rowH).toFixed(1)}" width="${W}" height="${rowH}" fill="transparent" style="cursor:pointer;"/>`);
    parts.push(`<circle cx="${padL - 12}" cy="${yc.toFixed(1)}" r="3.6" fill="${isNeg ? '#22c55e' : (it.color || '#64748b')}"/>`);
    parts.push(`<text x="${padL - 20}" y="${(yc + 3.8).toFixed(1)}" text-anchor="end" fill="${isNeg ? '#86efac' : '#e2e8f0'}" font-size="${items.length <= 7 ? '11.5' : '10.6'}">${it.label}</text>`);
    if (bw > 0) {
      parts.push(`<rect x="${bx.toFixed(1)}" y="${yb.toFixed(1)}" width="${bw.toFixed(1)}" height="${barH.toFixed(1)}" rx="3" fill="${barColor}" fill-opacity="${isNeg ? '0.92' : '0.88'}" pointer-events="none"/>`);
    }
    const valStr = `${v >= 0 ? '+' : ''}${v.toFixed(2)}% (${sh >= 0 ? '+' : ''}${sh.toFixed(1)}%)`;
    if (isNeg) {
      const tx = Math.max(padL + 4, bx - 5);
      const anchor = (bx - padL > 96) ? "end" : "start";
      const labelX = anchor === "end" ? bx - 5 : x0 + 6;
      parts.push(`<text x="${labelX.toFixed(1)}" y="${(yc + 3.5).toFixed(1)}" text-anchor="${anchor}" fill="#4ade80" font-size="10.2" font-weight="600" pointer-events="none">${valStr}</text>`);
    } else {
      parts.push(`<text x="${(bx + bw + 6).toFixed(1)}" y="${(yc + 3.5).toFixed(1)}" text-anchor="start" fill="${Math.abs(v) < 0.005 ? '#94a3b8' : '#f1f5f9'}" font-size="10.2" font-weight="600" pointer-events="none">${valStr}</text>`);
    }
  });

  svgEl.innerHTML = parts.join("");

  svgEl.querySelectorAll(".c7c-hover-row").forEach(el => {
    const idx = Number(el.getAttribute("data-idx"));
    const it = items[idx];
    el.onmouseenter = () => { el.setAttribute("fill", "rgba(148,163,184,0.12)"); };
    el.onmouseleave = () => {
      el.setAttribute("fill", "transparent");
      if (tipEl) tipEl.classList.add("hidden");
    };
    el.onmousemove = (ev) => {
      if (!tipEl || !wrapEl) return;
      const rawV = Number(it.cagr_contrib || 0);
      const v = Math.abs(rawV) < 0.0005 ? 0 : rawV;
      const w = Number(it.avg_w_pct || 0);
      const rawSh = Number(it.share_pct || 0);
      const sh = Math.abs(rawSh) < 0.05 ? 0 : rawSh;
      const mf = Number(it.mult_factor || 1);
      const eff = w >= 0.5 ? `${((v / w) * 100 >= 0 ? '+' : '') + ((v / w) * 100).toFixed(1)}% /年均满仓` : (it.weight_note || "摩擦/无独立占用资金");
      const vCls = v < 0 ? "color:#4ade80" : (v > 0 ? "color:#f87171" : "color:#cbd5e1");
      tipEl.innerHTML =
        `<div style="font-weight:700;color:#f8fafc;margin-bottom:4px;">${it.label}</div>` +
        `<div style="display:flex;justify-content:space-between;gap:14px;font-size:11px;"><span style="color:#94a3b8;">平均仓位占比</span><b>${it.weight_note && w < 0.01 ? it.weight_note : w.toFixed(1) + '%'}</b></div>` +
        `<div style="display:flex;justify-content:space-between;gap:14px;font-size:11px;"><span style="color:#94a3b8;">年化收益贡献</span><b style="${vCls}">${v >= 0 ? '+' : ''}${v.toFixed(2)}%</b></div>` +
        `<div style="display:flex;justify-content:space-between;gap:14px;font-size:11px;"><span style="color:#94a3b8;">占总收益比重</span><b style="${vCls}">${sh >= 0 ? '+' : ''}${sh.toFixed(1)}%</b></div>` +
        `<div style="display:flex;justify-content:space-between;gap:14px;font-size:11px;"><span style="color:#94a3b8;">复利贡献倍数</span><b>×${mf.toFixed(2)}</b></div>` +
        `<div style="display:flex;justify-content:space-between;gap:14px;font-size:11px;"><span style="color:#94a3b8;">资金使用效率</span><b>${eff}</b></div>`;
      tipEl.classList.remove("hidden");
      const wr = wrapEl.getBoundingClientRect();
      let left = ev.clientX - wr.left + 14;
      if (left + 230 > wr.width) left = Math.max(6, ev.clientX - wr.left - 235);
      let top = ev.clientY - wr.top - 12;
      if (top + 115 > wr.height) top = Math.max(6, wr.height - 120);
      tipEl.style.left = left + "px";
      tipEl.style.top = top + "px";
    };
  });
}

function buildCombo7ContribTableHtml(rc, mode, activeWinKey, isS8 = false) {
  const hz = (rc && rc.horizons) ? rc.horizons : {};
  const keys = ["8y", "12.5y", "19y"].filter(k => hz[k]);
  if (!keys.length) return `<div class="empty-msg">暂无收益贡献数据</div>`;
  const winMap = { "8y": "8y", "12y": "12.5y", "19y": "19y" };
  const hiKey = winMap[activeWinKey] || "19y";
  const listKey = mode === "details" ? "details" : "buckets";
  const hiBg = isS8 ? "rgba(20,184,166,0.08)" : "rgba(168,85,247,0.07)";
  const hiHdrBg = isS8 ? "rgba(20,184,166,0.16)" : "rgba(168,85,247,0.16)";
  const hiHdrCol = isS8 ? "#99f6e4" : "#e9d5ff";
  const totLabel = isS8 ? "💎 策略 ⑧ 合计（精确对账）" : "🚀 策略 ⑦ 合计（精确对账）";
  const shareNote = isS8 ? "共用⑧" : "共用⑥";

  // Collect ordered row union across all 3 horizons
  const rowOrder = [];
  const rowMeta = {};
  keys.forEach(k => {
    (hz[k][listKey] || []).forEach(it => {
      if (!rowMeta[it.key]) {
        rowOrder.push(it.key);
        rowMeta[it.key] = { label: it.label, color: it.color, weight_note: it.weight_note || "" };
      }
    });
  });

  const fmtCell = (it, isHi) => {
    const bgStyle = isHi ? `background:${hiBg};` : "";
    if (!it) return `<td class="num" style="color:var(--muted);${bgStyle}">—</td>`;
    const rawV = Number(it.cagr_contrib || 0);
    const v = Math.abs(rawV) < 0.0005 ? 0 : rawV;
    const rawSh = Number(it.share_pct || 0);
    const sh = Math.abs(rawSh) < 0.05 ? 0 : rawSh;
    const w = Number(it.avg_w_pct || 0);
    const cls = v < 0 ? "neg" : (v > 0 ? "pos" : "");
    const wTxt = (it.weight_note && w < 0.01) ? shareNote : `${w.toFixed(1)}%`;
    return `<td class="num" style="line-height:1.35;${bgStyle}">` +
      `<span class="${cls}"><b>${v >= 0 ? '+' : ''}${v.toFixed(2)}%</b></span> ` +
      `<span class="${cls}" style="font-size:0.73rem;">(${sh >= 0 ? '+' : ''}${sh.toFixed(1)}%)</span>` +
      `<div style="font-size:0.7rem;color:#94a3b8;">均仓 ${wTxt} · ×${Number(it.mult_factor || 1).toFixed(2)}</div>` +
      `</td>`;
  };

  const thCols = keys.map(k => {
    const hi = k === hiKey ? `style="background:${hiHdrBg};color:${hiHdrCol};"` : "";
    return `<th class="num" ${hi}>${hz[k].label || k}<div style="font-size:0.68rem;font-weight:400;color:#94a3b8;">年化贡献 (占比)</div></th>`;
  }).join("");

  const bodyRows = rowOrder.map(rk => {
    const rm = rowMeta[rk];
    const itemsByK = keys.map(k => (hz[k][listKey] || []).find(x => x.key === rk));
    const hasNeg = itemsByK.some(it => it && Number(it.cagr_contrib || 0) < -0.0005);
    const dotCol = hasNeg && rk !== "combo_rebal" && itemsByK.every(it => !it || Number(it.cagr_contrib || 0) <= 0.0005) ? "#22c55e" : rm.color;
    const tds = keys.map((k, idx) => fmtCell(itemsByK[idx], k === hiKey)).join("");
    return `<tr><td><i class="legend-dot" style="background:${dotCol};vertical-align:middle;"></i>${rm.label}${hasNeg ? ' <span style="font-size:0.68rem;color:#4ade80;border:1px solid rgba(34,197,94,0.35);border-radius:4px;padding:0 4px;margin-left:3px;">含负</span>' : ''}</td>${tds}</tr>`;
  }).join("");

  const totTds = keys.map(k => {
    const h = hz[k];
    const hi = k === hiKey ? `style="background:${hiHdrBg};"` : "";
    return `<td class="num" ${hi}><span class="pos"><b>${Number(h.cagr_pct).toFixed(2)}%</b></span> <span style="font-size:0.73rem;color:#e2e8f0;">(100.0%)</span><div style="font-size:0.7rem;color:#cbd5e1;">累计 ×${Number(h.total_mult).toFixed(2)} · 再平衡 ${h.rebs} 次</div></td>`;
  }).join("");

  return `<table style="font-size:0.78rem;">` +
    `<thead><tr><th>${mode === "details" ? "细项资产（含ETF与红利/摩擦拆分）" : "资产类别（对应上方持股结构）"}</th>${thCols}</tr></thead>` +
    `<tbody>${bodyRows}<tr style="border-top:2px solid #475569;background:rgba(15,23,42,0.55);"><td><b>${totLabel}</b></td>${totTds}</tr></tbody>` +
    `</table>`;
}

function renderCombo7Contrib() {
  const st = DATA.structure_19y || {};
  const isS8 = (structStrat === "s8") && Boolean(st.combo8_return_contrib && st.combo8_return_contrib.horizons);
  const rc = isS8 ? st.combo8_return_contrib : st.combo7_return_contrib;
  if (!rc || !rc.horizons) return;
  const winMap = { "8y": "8y", "12y": "12.5y", "19y": "19y" };
  const hk = winMap[structWin] || "19y";
  const hData = rc.horizons[hk] || rc.horizons["19y"];
  const items = c7ContribMode === "details" ? (hData.details || []) : (hData.buckets || []);

  const panelTitleEl = document.getElementById("c7c-panel-title");
  if (panelTitleEl) {
    panelTitleEl.style.color = isS8 ? "#5eead4" : "#d8b4fe";
    panelTitleEl.textContent = isS8
      ? "💎⑧ 双核 Ultra 中频错峰 50/50 — 各资产对总收益精确贡献（含负贡献与摩擦项）"
      : "🚀⑦ 双核 Pro 50/50 — 各资产对总收益精确贡献（含负贡献与摩擦项）";
  }

  // Compact 5-bucket table directly under holding structure chart
  const subTbl = document.getElementById("struct-c7-contrib-table");
  if (subTbl) subTbl.innerHTML = buildCombo7ContribTableHtml(rc, "buckets", structWin, isS8);
  const subNote = document.getElementById("struct-c7-contrib-note");
  const fullNote = document.getElementById("c7-contrib-note");
  const sTag = isS8 ? "策略 ⑧" : "策略 ⑦";
  const noteTxt = `<b>归因说明：</b>${rc.method || "Carino 对数精确归因"}。各行「年化贡献」严格相加 = ${sTag} 总年化，「占比」严格相加 = <b>100.0%</b>，各「复利倍数 ×」相乘 ≈ 策略累计净值倍数；负贡献按 <b>A股红涨绿跌</b> 口径如实标绿展示（不截断、不隐藏）。「短融/货币」在部分窗口小幅负贡献主要来自换手交易费（5bps），「红利与价差」共用同一股票仓位（总仓位合计严格 100.0%）。`;
  if (subNote) subNote.innerHTML = noteTxt;
  if (fullNote) fullNote.innerHTML = noteTxt;

  // Parallel tab KPI strip + diverging zero-axis SVG + synced table
  const kpiEl = document.getElementById("c7-contrib-kpi");
  if (kpiEl) {
    const posCnt = items.filter(x => Number(x.cagr_contrib || 0) > 0.0005).length;
    const negItems = items.filter(x => Number(x.cagr_contrib || 0) < -0.0005);
    const negSum = negItems.reduce((a, x) => a + Number(x.cagr_contrib || 0), 0);
    const topPos = items.slice().sort((a, b) => Number(b.cagr_contrib) - Number(a.cagr_contrib))[0];
    kpiEl.innerHTML =
      `<span><b>当前窗口：</b>${hData.label}</span>` +
      `<span><b>总年化：</b><b class="pos">${Number(hData.cagr_pct) >= 0 ? '+' : ''}${Number(hData.cagr_pct).toFixed(2)}%</b>（×${Number(hData.total_mult).toFixed(2)}）</span>` +
      `<span><b>头号引擎：</b>${topPos ? `${topPos.label} <b class="pos">+${Number(topPos.cagr_contrib).toFixed(2)}%</b>` : '—'}</span>` +
      `<span><b>正/负项：</b>${posCnt} 正 / <b class="${negItems.length ? 'neg' : ''}">${negItems.length} 负</b>${negItems.length ? `（合计 <b class="neg">${negSum.toFixed(2)}%</b>）` : ''}</span>` +
      `<span><b>60/40再平衡：</b>${hData.rebs} 次</span>`;
  }

  drawCombo7ContribChart(
    document.getElementById("c7-contrib-svg"),
    document.getElementById("c7-contrib-tip"),
    document.getElementById("c7-contrib-wrap"),
    hData,
    items
  );
  const fullTbl = document.getElementById("c7-contrib-table");
  if (fullTbl) fullTbl.innerHTML = buildCombo7ContribTableHtml(rc, c7ContribMode, structWin, isS8);
}

function setCoreCmpWin(w) {
  coreCmpWin = w;
  ["8y", "12y", "19y"].forEach(k => {
    const b = document.getElementById("cmp-btn-" + k);
    if (b) b.classList.toggle("active", k === w);
  });
  renderCoreCmpTable();
  renderStructCharts();
}

function renderCoreCmpTable() {
  const el = document.getElementById("core-compare-table");
  const noteEl = document.getElementById("core-compare-note");
  if (!el || !noteEl) return;
  const cfg = CORE_CMP_DATA[coreCmpWin] || CORE_CMP_DATA["12y"];
  el.innerHTML = `<div style="font-size:0.78rem;color:#93c5fd;margin-bottom:8px;font-weight:600;">${cfg.label}</div>
    <table style="font-size:0.78rem;">
      <thead><tr>
        <th>策略 / 基准</th><th class="num">年化收益</th><th class="num">最大回撤</th><th class="num">回撤修复</th><th class="num">被套天数</th>
        <th class="num">年化波动</th><th class="num">夏普比率</th><th class="num">卡玛比率</th>
        <th class="num">平均调仓频率</th><th class="num">每次笔数</th><th class="num">平均持仓</th>
      </tr></thead>
      <tbody>${cfg.rows.map(r => `<tr class="${r.cls}">
        <td style="white-space:nowrap;"><b>${r.name}</b></td>
        <td class="num ${r.cagr.startsWith('-') ? 'neg' : 'pos'}"><b>${r.cagr}</b></td>
        <td class="num neg"><b>${r.mdd}</b></td>
        <td class="num">${r.rec}</td>
        <td class="num"><b>${r.uw}</b></td>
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

  const hs = (DATA.hs300_monthly && DATA.hs300_monthly.state) ? DATA.hs300_monthly.state : {};
  const hsTop = (hs.signals || []).filter(s => Number(s.target_weight || 0) >= 0.01);
  const hsHoldTxt = hsTop.length
    ? hsTop.map(s => `${s.name} ${(Number(s.target_weight)*100).toFixed(0)}%`).join(" + ")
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
      "省心核卫配置（周频锁仓 · 2%防碎单）",
      "同上（核心仓位 + 卫星轮动）",
      "仅周五/满5日/权重变动日（平均约6.8天动1次）",
      "<span style='white-space:nowrap;'>8年 +24.7%/-14.0%</span><br/><span style='white-space:nowrap;'>12.5年 +22.3%/-20.3%</span><br/><span style='white-space:nowrap;'>19年 +16.8%/-22.7%</span>",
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
      "④ 原生高股息 Top4(双护盾)",
      "静态 20 龙头 + MA120 慢熊半仓 + 24%/18% 急杀熔断",
      "A股 7 行业静态 20 龙头选 Top4 (≤2只/行业)",
      "每20交易日(月度) + 双护盾/排雷/止盈",
      "<span style='white-space:nowrap;'>8年 +23.8%/-18.7%</span><br/><span style='white-space:nowrap;'>12.5年 +24.1%/-23.1%</span><br/><span style='white-space:nowrap;'>19年 +17.4%/-23.8%</span><br/><span style='font-size:0.72rem;color:#94a3b8;white-space:nowrap;'>(均已扣FIFO红利税)</span>",
      "3万–5万+（贪心凑整减少现金拖累）",
      ahHoldTxt + (ah.dvol_breaker_active ? " [🚨急杀熔断0%]" : (ah.shield_active ? " [🛡️广度护盾半仓]" : "")),
    ],
    [
      "⭐⑤ 原生双核 50/50",
      "跨资产低相关合成（经典稳健主力）",
      "50% ②周频M4 + 50% ④原生高股息",
      "随 ②、④ 同步合成（60/40再平衡）",
      "<span style='white-space:nowrap;'>8年 +24.4%/-10.5% (Sh 1.60)</span><br/><span style='white-space:nowrap;'>12.5年 +23.3%/-13.1% (Sh 1.60)</span><br/><span style='white-space:nowrap;'>19年 +17.0%/-12.7% (Sh 1.28)</span>",
      "无独立持仓（对半跟 ② + ④）",
      "纯加权合成曲线 · 无独立持仓",
    ],
    [
      "⑥ 沪深300高股息 Top4(Pro)",
      "1/5月动态20池 + P1回撤刹车(-12/-6%) + 22/16%熔断",
      "实时沪深300动态Top20选Top4 (纯现金无债)",
      "每20交易日 + 1/5月换血 + 双纯现金盾",
      "<span style='white-space:nowrap;'>8年 +25.8%/-18.3%</span><br/><span style='white-space:nowrap;'>12.5年 +26.6%/-18.3%</span><br/><span style='white-space:nowrap;'>19年 +19.3%/-20.7%</span><br/><span style='font-size:0.72rem;color:#94a3b8;white-space:nowrap;'>(均已扣FIFO红利税)</span>",
      "5万–10万推荐（贪心凑整）",
      hsHoldTxt + (hs.dvol_breaker_active ? " [🚨熔断0%]" : (hs.dd_brake_active ? " [🛡️P1半仓]" : "")),
    ],
    [
      "🚀⑦ 双核 Pro 50/50",
      "升级版跨资产合成（19年回撤更小/被套更短）",
      "50% ②周频M4 + 50% ⑥沪深300高股息Pro",
      "随 ②、⑥ 同步合成（60/40再平衡）",
      "<span style='white-space:nowrap;'>8年 +25.3%/-11.5% (Sh 1.66)</span><br/><span style='white-space:nowrap;'>12.5年 +25.2%/-12.7% (Sh 1.69)</span><br/><span style='white-space:nowrap;'>19年 +19.1%/-12.7% (Sh 1.40)</span>",
      "无独立持仓（对半跟 ② + ⑥）",
      "纯加权合成曲线 · 无独立持仓",
    ],
    [
      "💎⑧ 双核 Ultra 中频错峰 50/50",
      "最新主力旗舰（纯结构三核无长债 · 核周五+卫三五 + 6%防碎单 + 满额美金 + Score/vol60）",
      "50% ⑧-ETF腿(M4-Ultra中频错峰) + 50% ⑧-股票腿(HS300-Ultra)",
      "ETF腿核心仅周五调、卫星周三五错峰(6%防碎单·换手34.3x)；股票腿随⑥月频纯现金防守",
      "<span style='white-space:nowrap;'>8年 +26.2%/-10.8% (Sh 1.75)</span><br/><span style='white-space:nowrap;'>12.5年 +25.7%/-11.7% (Sh 1.73)</span><br/><span style='white-space:nowrap;'>19年 +19.2%/-11.5% (Sh 1.44)</span>",
      "无独立持仓（ETF腿1万起 · 无长债门槛）",
      `<a href="javascript:void(0)" onclick="switchTab('ultra8')" style="color:#5eead4;font-weight:700;text-decoration:none;">💎 查看大白话对比与19年专页 ↗</a>`,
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
        "<b>周频锁仓 + 2% 防碎单</b>：只在<b>首次建仓、周五/满 5 交易日、或目标权重发生变动</b>时才允许下单，周一~周四严格静默持有；同标的续持变动不足 <b>max(2,000元, 总资产2%)</b> 不折腾，彻底根治几百元机械碎单（19年每年省下 ~40 次无用操作，收益微增）。",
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
      title: "⭐⑤ 双核组合 50/50（50% 周频冠军 M4 + 50% 高股息 Top4 双护盾）",
      tag: "纯加权合成曲线 · 无独立持仓",
      plain: "这是把仓库里两台经典“发动机”拼在一起的<b>经典原生双核组合（静态20龙头池）</b>：一半交给<b>② 周频冠军 M4</b>（主抓美股/黄金/全球趋势，已启用周频锁仓2%防碎单），另一半交给<b>④ 高股息 Top4(双护盾)</b>（主抓 A 股央国企高息蓝筹，慢熊半仓、急杀清仓）。两者长期日收益相关性仅 <b>0.27</b>——19 年跨 6 轮股灾最大回撤锁死在 <b>-12.7%</b>。",
      rules: [
        "<b>合成公式（无独立账户/持仓/交易记录）</b>：每日权益 = <b>0.5 × ② 周频冠军 M4 净值 + 0.5 × ④ 高股息 Top4(双护盾) 净值</b>，统一自 2026-12-18 的 100,000 元起步。",
        "<b>三套周期全验证（60/40 实盘再平衡 · 含②周频锁仓2%防碎单 + FIFO 红利税）</b>：<b>近 8 年</b> +24.40% / -10.49% (Sh 1.60, Cal 2.28, 再平衡3次)；<b>12.5 年真实场内</b> +23.26% / -13.09% (Sh 1.60, Cal 1.86, 再平衡2次)；<b>19 年全周期</b> +16.97% / -12.69% (Sh 1.28, Cal 1.25, 再平衡1次)。",
        "<b>60/40 失衡自动预警（省心再平衡）</b>：偏离 60/40 才调回 50/50——触发后模拟盘自动扣除 15bps 成本并按 50/50 复位，邮件头与顶部横幅同步提醒。",
        "<b>怎么照着实盘做？</b>：按总资金大致<b>一半跟 ② M4（ETF）、一半跟 ④ 高股息 Top4（个股）</b>即可；平均约 <b>4.5–4.6 交易日（~7 天）动 1 次手、每次 ~3 笔单、平时持仓 ~5–6 只标的</b>。",
      ],
      pros: "② 跨市场逃险 + ④ 双护盾防踩踏，19 年横跨 2008/2015/2018/2020/2022 全部重大危机，回撤仅为纳指（-52.5%）的四分之一。",
      cons: "① 60/40 实盘再平衡与理论每日再平衡年化仅差 ~0.02%–0.27%（几乎无损耗）；② 2008–2014 段含指数代理与龙头幸存者偏差，实盘预期请留安全边际。",
    },
    {
      cls: "g-hs300",
      title: "⑥ 沪深300高股息 Top4(Pro · 动态20池 + P1回撤刹车 + 22/16%熔断)",
      tag: "纯现金无债 · 1/5月动态换血",
      plain: "为了解决静态 20 龙头池长期的幸存者偏差与衰退风险，⑥ 把母池换成<b>实时沪深300 (000300)</b>，每年 <b>1 月和 5 月首个交易日</b>按“年化ROE修复 + 派息率≤100% + 股息≥3% + 2年连续分红 + 低波动”重选动态 Top20；再配<b>纯现金双盾</b>（不买任何城投债或债券 ETF）。",
      rules: [
        "<b>母池动态换血（1/5月首日）</b>：实盘沪深300 → 过滤流动性/2年分红/派息率≤100%/年化ROE → 按 1/3三年平均ROE + 1/3股息率 + 1/3低波动选 <b>Top20</b>（缓冲Top26、单行业≤4只）。",
        "<b>月度选股（20交易日）</b>：三支柱等权（<b>ROE/PB采用年化ROE修复</b>），Top4 / 缓冲Top12 / 单行业≤2只 / <b>90日涨≥20%不新买追高</b> / 1/vol60加权（上限35%）。",
        "<b>纯现金双盾（基于链式 20 股池指数）</b>：① <b>P1 回撤刹车</b>：250日回撤 ≤-12% → 50%权益（50%现金），≥-6% 恢复满仓；② <b>F2 急杀熔断</b>：20日下行波动 >22% → 0%现金，<16% 解除。",
      ],
      pros: "19 年税后 <b>+19.32% / -20.66% / 被套 503 天</b>（vs ④ 650 天）；12.5 年税后 <b>+26.62% / -18.30% / 被套 235 天</b>（vs ④ 651 天）；且 1/5 月自动换血无静态池衰退死角。",
      cons: "① 部分消费/白酒标的股价较高（如山西汾酒 1 手约 1.5 万），建议 <b>5 万–10 万</b>资金跟单更平滑；② 纯现金空仓期若遇 V 型急弹会有轻微踏空；③ 2008–2014 段历史成分滚动仍带少量财务可得性边界。",
    },
    {
      cls: "g-combo2",
      title: "🚀⑦ 双核组合 Pro 50/50（50% 周频冠军 M4 + 50% 沪深300高股息 Top4 Pro）",
      tag: "纯加权合成曲线 · 无独立持仓",
      plain: "把 ② 周频冠军 M4（已启用周频锁仓2%防碎单）与 ⑥ 沪深300动态20 (Pro) 按 <b>50/50 起步 + 60/40 (±10%) 偏离再平衡</b> 合成：19 年跨 2008/2015/2018/2020/2022 全部危机，最大回撤仅 <b>-12.66%</b>、年化 <b>+19.10%</b>、夏普 <b>1.40</b>、卡玛 <b>1.48</b>。",
      rules: [
        "<b>合成公式</b>：每日由虚拟双腿按 <b>50% ② M4 + 50% ⑥ HS300-Pro</b> 滚动；偏离 55/45 在邮件顶部温和提示，偏离 ≥60/40 自动按 15bps 成本复位并预警。",
        "<b>三周期验证（60/40 实盘再平衡·税后）</b>：<b>近 8 年</b> +25.25% / -11.48% (修复102天 / 被套111天)；<b>12.5 年</b> +25.22% / -12.74% (修复201天 / 被套261天)；<b>19 年</b> +19.10% / -12.66% (修复91天 / 被套102天，最长水下363天 / 夏普1.40 / 卡玛1.48)。",
      ],
      pros: "三个周期收益、夏普、卡玛全面压制原生双核 ⑤，19 年年化提升 <b>+2.13%</b>、夏普由 1.28 升至 <b>1.40</b>。",
      cons: "实盘需要分别跟 ② ETF 与 ⑥ 高股息个股（建议总资金 10 万+ 起配，其中 5 万+ 配 ⑥ 更贴合整数手权重）。",
    },
    {
      cls: "g-ultra8",
      title: "💎⑧ 双核 Ultra 中频错峰 50/50（最新主力旗舰 · 核周五+卫三五 · 6%防碎单）",
      tag: "纯加权合成曲线 · 无511010长债",
      plain: `在 <b>🚀⑦ 双核 Pro</b> 基础上，<b>不换股票池、不新增国债标的、不调魔法参数</b>，只保留经 5 项双向消融与两轮反过拟合检验真正有效的结构升级：<b>核周五+卫三五中频错峰（6%防碎单） + 满额 35% 美股+黄金反波动核心 + 股票腿 Score/vol60</b>。ETF 腿防守用短融 <code>511360</code>/现金，股票腿防守用纯现金（零 <code>511010</code> 久期风险与 1.41 万单手门槛）。<a href="javascript:void(0)" onclick="switchTab('ultra8')" style="color:#5eead4;font-weight:700;text-decoration:none;">打开 💎 策略⑧ 专页查看大白话对比与 19 年曲线 ↗</a>`,
      rules: [
        "<b>① ETF腿核周五+卫三五中频错峰 + 6%防碎单</b>：35% 美金核心锁周五减少无谓来回倒腾，65% 卫星周三/五错峰；19年最长不创新高从 <b>354天 → 282天（少等72天）</b>，ETF 下单再省 <code>29.2</code> 笔/年（<code>222.5 → 193.3</code>），总换手 <code>34.3x</code>（低于⑦ <code>35.1x</code>），<code>ΔCalmar WRC p=0.078</code>。",
        "<b>② 满额 35% 美股+黄金反波动核心</b>：谁波动小谁多拿，两者一起打满 35% 底仓（单强也能拿满 35%），19年 <b>≥8% 深套率由 6.46% 压至 3.37%</b>，19年与 OOS ≥10% 极深套双双压至 <b>0.42%</b>。",
        "<b>③ 股票腿 Score/vol60 分钱</b>：选股池、Top4 名单、双纯现金盾、10% 防碎单全部与 ⑥ 一致，仅在 4 只股票间改为“综合评分高 + 波动小”联合加权。",
        "<b>三周期验真（2007-07 预热 · 5 相位中位数）</b>：<b>近 8 年</b> +26.23% / -10.83% (Sh 1.75)；<b>12.5 年</b> +25.65% / -11.74% (Sh 1.73 / UW 276天)；<b>19 年</b> +19.15% / -11.50% (Sh 1.44 / UW 282天)。",
      ],
      pros: "经 5 项双向消融去 <code>511010</code> 与两轮反过拟合核验（淘汰 <code>1×3d</code>、<code>AltWF</code>、<code>EvClk</code>、<code>VolGate</code> 及小资金买不全的 <code>2×20d</code>），<code>8y / 12.5y / 19y / OOS</code> 四窗口与双倍滑点+T+1 压测全面稳压 ⑦（<code>4/5</code> 时代 ≥ ⑦）。",
      cons: "ETF 腿需每周三、周五尾盘各看盘 1 次（核心仅周五动，卫星周三五错峰；周一/二/四严格锁仓不动）。若偏好每周只看周五一次，可直接跟 ⑦。",
    },
  ];

  const renderCardHtml = (c) => `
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
  `;
  const allCardsEl = document.getElementById("guide-cards");
  if (allCardsEl) allCardsEl.innerHTML = cards.map(renderCardHtml).join("");
  const mainCardsEl = document.getElementById("guide-main-cards");
  if (mainCardsEl) {
    const mainOrder = ["g-ultra8", "g-combo2", "g-m4", "g-hs300"];
    const mainList = mainOrder.map(k => cards.find(c => c.cls === k)).filter(Boolean);
    mainCardsEl.innerHTML = mainList.map(renderCardHtml).join("");
  }
  renderCoreCmpTable();
  renderStructCharts();
}

function fmtOpFreq(m) {
  if (!m || m.op_count === undefined) return "-";
  if (Number(m.op_count) <= 0) return "不操作";
  return Number(m.avg_days_per_op || 0).toFixed(1) + "天";
}

function renderHs300Section() {
  const hm = DATA.hs300_monthly || {};
  const hs = hm.state || {};
  const vs = hm.verified_stats || {};
  const sigs = hs.signals || [];
  const topH = sigs.filter(s => Number(s.target_weight || 0) >= 0.01);
  const macro = hs.macro || {};
  const cn10y = Number(macro.cn10y || 0);
  const avgDy = topH.length ? (topH.reduce((a, x) => a + Number(x.dy_pct || 0), 0) / topH.length) : 0;
  const nSec = new Set(topH.map(x => x.sector)).size;
  const ddPct = Number(hs.dd_250_pct ?? 0);
  const ddOn = Boolean(hs.dd_brake_active);
  const dvPct = Number(hs.pool_dvol20_pct ?? 0);
  const dvOn = Boolean(hs.dvol_breaker_active);

  document.getElementById("hs300-kpis").innerHTML = [
    [`10Y 中国国债 (${macro.bond_date || "-"})`, `${cn10y.toFixed(2)}%`, `动态池期次 ${hs.pool_reset_tag || "2026-05"}`],
    [`Top${topH.length} 平均股息率`, `${avgDy.toFixed(2)}%`, `利差 +${(avgDy - cn10y).toFixed(2)}% · 覆盖 ${nSec} 行业`],
    [`P1 250日回撤刹车 (-12/-6%)`, `${ddPct >= 0 ? "+" : ""}${ddPct.toFixed(2)}%`, ddOn ? "🛡️ 半仓刹车 (50%权益)" : "🟢 正常满仓"],
    [`F2 急杀熔断 (>22%/<16%)`, `${dvPct.toFixed(2)}%`, dvOn ? "🚨 急杀熔断 (0%现金)" : "🟢 波动正常（纯现金）"],
    [`月度调仓倒计时 (20交易日)`, `距下次 ${hs.days_to_next_rebal ?? "-"} 天`, `上次 ${hs.last_rebal_date || "-"} · 下次换血 ${hs.next_reset_hint || "2027-01"}`],
  ].map(([l, v, s]) => `<div class="card" style="margin-bottom:0"><div class="kpi-label" style="white-space:nowrap;">${l}</div><div class="kpi-val" style="font-size:1.15rem">${v}</div><div class="kpi-sub" style="white-space:nowrap;">${s}</div></div>`).join("");

  const boardPill = hs.exclude_star_chinext ? ` &nbsp;|&nbsp; <span class="pill-sm" style="background:#475569;">🔒 仅主板下单模式</span>` : "";
  document.getElementById("hs300-summary-box").innerHTML =
    `<b>模型名称：</b>${hs.model_name || "HS300-Pro · Top4/Buf12/Cap2 + P1回撤刹车 + 22/16%急杀熔断 (20交易日)"} &nbsp;|&nbsp; ` +
    `<b>信号日期：</b>${hs.last_signal_date || "-"} &nbsp;|&nbsp; <b>更新时间：</b>${hs.updated_at_bjt || "-"} BJT${boardPill}<br/>` +
    `<span style="color:var(--muted)">每年 1/5 月首日从实时沪深300滚动选出 Top20；月度 20 交易日轮换 Top4（缓冲 Top12、单行业≤2、90日≥20%不追高、年化 ROE/PB 修复）；双纯现金盾（无城投债）。</span>`;

  const fbEl = document.getElementById("hs300-board-fallback");
  const fb = hs.mainboard_fallback || {};
  if (fbEl) {
    if (fb.has_star_chinext_in_top4 && (fb.alt_top4 || []).length) {
      const blk = (fb.blocked_stocks || []).map(b => `${b.name}(${b.symbol}·${b.board})`).join("、");
      fbEl.innerHTML = `<div class="card" style="border-left:4px solid #f59e0b;background:rgba(245,158,11,0.08);margin-bottom:14px;">
        <div style="font-weight:700;color:#fcd34d;margin-bottom:6px;">⚠️ 无双创板权限 · 纯主板替代 Top4 方案</div>
        <div style="font-size:0.8rem;color:#e2e8f0;margin-bottom:8px;">本期 Top4 含双创板股票：<b>${blk}</b>。若无权限，可按下方顺延方案跟单（20股池打分标尺不变）；如需永久切换，在 GitHub Variables 设置 <code>HS300_EXCLUDE_STAR_CHINEXT=true</code>。</div>
        <div class="table-wrap"><table style="font-size:0.78rem;"><thead><tr><th>排名</th><th>替代标的 / 行业</th><th class="num">权重</th><th class="num">10万/1万</th><th class="num">现价</th><th class="num">股息率</th></tr></thead>
        <tbody>${fb.alt_top4.map(a => `<tr><td><b>#${a.rank}</b></td><td><b>${a.name}</b>(${a.symbol}) · ${a.sector}</td><td class="num"><b>${(Number(a.target_weight)*100).toFixed(1)}%</b></td><td class="num">${(Number(a.target_weight)*100000).toFixed(0)} / ${(Number(a.target_weight)*10000).toFixed(0)}</td><td class="num">${Number(a.price).toFixed(2)}</td><td class="num">${Number(a.dy_pct).toFixed(2)}%</td></tr>`).join("")}</tbody></table></div>
      </div>`;
    } else {
      fbEl.innerHTML = "";
    }
  }

  if (!sigs.length) {
    document.getElementById("hs300-signals-table").innerHTML = `<div class="empty-msg">尚未生成沪深300高股息Pro信号。</div>`;
  } else {
    document.getElementById("hs300-signals-table").innerHTML = `<table style="font-size:0.78rem;">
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
        <th style="padding:6px 6px;">年化指标与排雷</th>
      </tr></thead>
      <tbody>${sigs.map(s => {
        const w = Number(s.target_weight || 0);
        const bg = w >= 0.01 ? "background:rgba(6,182,212,0.10);box-shadow:inset 3px 0 0 #06b6d4;" : (!s.fund_ok ? "background:rgba(153,27,27,0.12);box-shadow:inset 3px 0 0 #991b1b;" : "");
        const pbTxt = (s.pb !== null && s.pb !== undefined) ? `PB ${Number(s.pb).toFixed(2)}` : "PB -";
        const roeTxt = (s.roe_ann !== null && s.roe_ann !== undefined) ? `年化ROE ${Number(s.roe_ann).toFixed(1)}%` : "年化ROE -";
        const poTxt = (s.payout_pct !== null && s.payout_pct !== undefined) ? `派息率 ${Number(s.payout_pct).toFixed(0)}%` : "银行豁免";
        const badges = (!s.fund_ok ? `<span class="tag-inline tag-trap">🚫${(s.fail_reasons || []).join("·") || "排雷"}</span>` : "")
          + (s.no_chase_blocked ? '<span class="tag-inline tag-hot">⏳90日≥20%不追</span>' : (s.overheated && s.fund_ok ? '<span class="tag-inline tag-hot">⚠️过热不追</span>' : ""));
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
          <td style="padding:6px 6px;white-space:normal;min-width:225px;font-size:0.72rem;color:#cbd5e1;line-height:1.5;"><div>${pbTxt} · ${roeTxt} · ${poTxt}</div><div>波动 ${Number(s.vol60_pct).toFixed(1)}% · 斜率R² ${Number(s.slope_r2)>=0?"+":""}${Number(s.slope_r2).toFixed(2)}${badges}</div></td>
        </tr>`;
      }).join("")}</tbody></table>`;
  }

  const pKeys = ["8y", "12.5y", "19y"].filter(k => vs[k]);
  if (pKeys.length) {
    document.getElementById("hs300-perf-table").innerHTML = `<table style="font-size:0.79rem;">
      <thead><tr><th>周期</th><th class="num">⑥年化</th><th class="num">⑥回撤</th><th class="num">⑥回撤修复</th><th class="num">⑥被套天数</th><th class="num">⑥夏普/卡玛</th><th class="num">⑦双核Pro年化</th><th class="num">⑦回撤</th><th class="num">⑦回撤修复</th><th class="num">⑦被套天数</th><th class="num">⑦夏普/卡玛</th></tr></thead>
      <tbody>${pKeys.map(k => {
        const it = vs[k];
        const s6 = it.solo, c7 = it.combo7;
        const uw6 = s6.uw > s6.p2r ? `${s6.p2r}天 (最长${s6.uw}天)` : `${s6.p2r}天`;
        const uw7 = c7.uw > c7.p2r ? `${c7.p2r}天 (最长${c7.uw}天)` : `${c7.p2r}天`;
        return `<tr>
          <td><b>${it.label}</b></td>
          <td class="num pos"><b>${s6.cagr}</b></td><td class="num neg">${s6.mdd}</td>
          <td class="num">${s6.t2r}天</td><td class="num"><b>${uw6}</b></td>
          <td class="num">${s6.sharpe} / ${s6.calmar}</td>
          <td class="num pos"><b>${c7.cagr}</b></td><td class="num neg">${c7.mdd}</td>
          <td class="num">${c7.t2r}天</td><td class="num"><b>${uw7}</b></td>
          <td class="num"><b>${c7.sharpe} / ${c7.calmar}</b></td>
        </tr>`;
      }).join("")}</tbody></table>`;
  }

  const haMap = hm.hold_attribution || {};
  const haEl = document.getElementById("hs300-attrib-wrap");
  if (haEl && haMap["8y"]) {
    const h8 = haMap["8y"].holding, h12 = haMap["12.5y"].holding, h19 = haMap["19y"].holding;
    const kpiStrip = [
      ["近 8 年平均持股时间", `${h8.avg_hold_td.toFixed(1)} 交易日 (~${h8.avg_hold_months.toFixed(1)}月)`, `中位 ${h8.median_hold_td}天 · ≥1年免税 ${h8.pct_over_1y.toFixed(1)}%`],
      ["12.5 年平均持股时间", `${h12.avg_hold_td.toFixed(1)} 交易日 (~${h12.avg_hold_months.toFixed(1)}月)`, `中位 ${h12.median_hold_td}天 · ≥1年免税 ${h12.pct_over_1y.toFixed(1)}%`],
      ["19 年平均持股时间", `${h19.avg_hold_td.toFixed(1)} 交易日 (~${h19.avg_hold_months.toFixed(1)}月)`, `最长单段 ${h19.max_hold_td}天 · ≥1年免税 ${h19.pct_over_1y.toFixed(1)}%`],
    ].map(([l, v, s]) => `<div class="card" style="margin-bottom:0;background:var(--card-2);"><div class="kpi-label">${l}</div><div class="kpi-val" style="font-size:1.08rem;">${v}</div><div class="kpi-sub">${s}</div></div>`).join("");
    const rows = ["8y", "12.5y", "19y"].filter(k => haMap[k]).map(k => {
      const it = haMap[k], h = it.holding, a = it.attribution;
      const bar = `<div style="display:flex;height:14px;width:180px;border-radius:4px;overflow:hidden;background:#334155;margin:0 auto;">`
        + `<div style="width:${a.share_price_pct}%;background:#38bdf8;" title="股价波动 ${a.share_price_pct}%"></div>`
        + `<div style="width:${a.share_div_pct}%;background:#f59e0b;" title="税后红利 ${a.share_div_pct}%"></div>`
        + `<div style="width:${a.share_cash_pct}%;background:#64748b;" title="纯现金息 ${a.share_cash_pct}%"></div></div>`;
      return `<tr>
        <td><b>${it.label}</b></td>
        <td class="num"><b>${h.avg_hold_td.toFixed(1)}天 (~${h.avg_hold_months.toFixed(1)}月)</b></td>
        <td class="num">${h.median_hold_td}天 / ${h.max_hold_td}天</td>
        <td class="num">${h.pct_over_1y.toFixed(1)}%</td>
        <td style="text-align:center;">${bar}</td>
        <td class="num"><b style="color:#38bdf8;">${a.share_price_pct.toFixed(1)}%</b> (${a.price_net_cagr>=0?"+":""}${a.price_net_cagr.toFixed(2)}%)</td>
        <td class="num"><b style="color:#fbbf24;">${a.share_div_pct.toFixed(1)}%</b> (${a.div_net_cagr>=0?"+":""}${a.div_net_cagr.toFixed(2)}%)</td>
        <td class="num">${a.share_cash_pct.toFixed(1)}% (+${a.cash_cagr.toFixed(2)}%)</td>
        <td class="num">${a.stock_only_price_pct.toFixed(1)}% / ${a.stock_only_div_pct.toFixed(1)}%</td>
      </tr>`;
    }).join("");
    haEl.innerHTML = `<div class="kpi-grid" style="grid-template-columns:repeat(3,1fr);margin-bottom:12px;">${kpiStrip}</div>
      <div class="table-wrap"><table style="font-size:0.78rem;">
        <thead><tr><th>周期</th><th class="num">平均持股时间</th><th class="num">中位 / 最长</th><th class="num">≥1年免税段</th><th style="text-align:center;">收益来源构成</th><th class="num">股价波动(净)</th><th class="num">税后红利</th><th class="num">纯现金息</th><th class="num">纯股票 波动/红利</th></tr></thead>
        <tbody>${rows}</tbody>
      </table></div>
      <div class="cmp-note" style="margin-top:8px;"><b>拆解说明：</b><span style="color:#38bdf8;">■ 蓝色 = 股价波动价差（已扣 15bps 交易成本）</span> · <span style="color:#fbbf24;">■ 橙色 = 税后现金红利（已扣 FIFO 差异化红利税，年化税负仅 0.22%–0.31%）</span> · <span style="color:#94a3b8;">■ 灰色 = 防守空仓期纯现金 2.2% 计息</span>。三项按 Carino 对数连接严格相加 = 100.0%。</div>`;
  }

  const vy = hm.verified_years || {};
  const ySolo = vy.solo || {};
  const yCombo = vy.combo7 || {};
  const csiYrs = (((DATA.ah_monthly || {}).validation || {}).csi_dividend_bench || {}).years || {};
  const yKeys = Object.keys(ySolo).sort();
  const yEl = document.getElementById("hs300-years-table");
  if (yEl && yKeys.length) {
    yEl.innerHTML = `<table style="font-size:0.79rem;">
      <thead><tr><th>策略 / 基准</th>${yKeys.map(y => `<th class="num">${y}</th>`).join("")}</tr></thead>
      <tbody>
        <tr><td><b>⑥ 沪深300高股息 Top4(Pro)</b></td>${yKeys.map(y => `<td class="num ${clsColor(ySolo[y])}"><b>${ySolo[y]>=0?"+":""}${Number(ySolo[y]).toFixed(1)}%</b></td>`).join("")}</tr>
        <tr><td><b>🚀⑦ 双核 Pro 50/50 (60/40)</b></td>${yKeys.map(y => `<td class="num ${clsColor(yCombo[y])}"><b>${yCombo[y]>=0?"+":""}${Number(yCombo[y]).toFixed(1)}%</b></td>`).join("")}</tr>
        <tr><td>中证红利全收益 (H00922)</td>${yKeys.map(y => {
          const v = csiYrs[y];
          return v !== undefined ? `<td class="num ${clsColor(v)}">${(v*100)>=0?"+":""}${(v*100).toFixed(1)}%</td>` : `<td class="num">-</td>`;
        }).join("")}</tr>
      </tbody></table>`;
  }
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
    [`10Y 中国国债 (${macro.bond_date || "-"})`, `${cn10y.toFixed(2)}%`, "无风险利率锚（计算股债利差）"],
    [`Top${topH.length} 平均股息率`, `${avgDy.toFixed(2)}%`, `利差 +${(avgDy - cn10y).toFixed(2)}% · 覆盖 ${nSec}/7 行业`],
    [`MA120 慢熊护盾 (<35%半仓)`, `${bPct.toFixed(0)}% (${bCnt}/20)`, shOn ? "🛡️ 防御半仓 (50%权益)" : "🟢 满仓进攻 (100%权益)"],
    [`急杀熔断 (>24%清仓/<18%恢复)`, `${dvPct.toFixed(2)}%`, brkOn ? "🚨 急杀熔断 (0%权益)" : "🟢 波动正常（无误伤）"],
    [`月度调仓倒计时 (20交易日)`, `距下次 ${ah.days_to_next_rebal ?? "-"} 天`, `上次调仓 ${ah.last_rebal_date || "-"}`],
  ].map(([l, v, s]) => `<div class="card" style="margin-bottom:0"><div class="kpi-label" style="white-space:nowrap;">${l}</div><div class="kpi-val" style="font-size:1.18rem">${v}</div><div class="kpi-sub" style="white-space:nowrap;">${s}</div></div>`).join("");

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

let liveEiChartOpen = false;
let liveEiWin = "8y";
function toggleLiveEiChart() {
  liveEiChartOpen = !liveEiChartOpen;
  const dr = document.getElementById("entry-idx-live-drawer");
  if (dr) dr.classList.toggle("hidden", !liveEiChartOpen);
  renderEntryIdxLiveCard();
}
function setLiveEiWin(w) {
  liveEiWin = w;
  ["8y", "12y", "19y"].forEach(k => {
    const b = document.getElementById("live-ei-btn-" + k);
    if (b) b.classList.toggle("active", k === w);
  });
  renderLiveEiChart();
}
function renderLiveEiChart() {
  const ref = DATA.entry_index_ref || {};
  const ei = DATA.entry_index || {};
  drawEntryIdxChart(
    document.getElementById("entry-idx-live-svg"),
    document.getElementById("entry-idx-live-tip"),
    document.getElementById("entry-idx-live-wrap"),
    ref.history_monthly_19y || ref.history_monthly_18y,
    ei.score,
    liveEiWin,
    document.getElementById("live-ei-stats")
  );
}

let entryIdxWin = "full";
let entryIdxStrat = "s8";
function setEntryIdxWin(w) {
  entryIdxWin = w;
  ["full", "early", "recent"].forEach(k => {
    const b = document.getElementById("ei-btn-" + k);
    if (b) b.classList.toggle("active", k === w);
  });
  renderEntryIdxSection();
}
function setEntryIdxStrat(s) {
  entryIdxStrat = s;
  [["s8", "ei-strat-s8"], ["s7", "ei-strat-s7"]].forEach(([k, id]) => {
    const b = document.getElementById(id);
    if (b) b.classList.toggle("active", k === s);
  });
  renderEntryIdxSection();
}

function renderEntryIdxLiveCard() {
  const el = document.getElementById("entry-idx-live-card");
  if (!el) return;
  const ei = DATA.entry_index || {};
  if (ei.score === undefined || ei.score === null) { el.innerHTML = ""; return; }
  const tier = ei.tier || {};
  const col = tier.color || "#0284c7";
  const sub = ei.sub_scores || {};
  const sc = Number(ei.score);
  const posPct = Math.max(0, Math.min(100, sc));
  const d5 = Number(ei.delta_5d || 0);
  const d5Col = d5 > 0.4 ? "#86efac" : (d5 < -0.4 ? "#fca5a5" : "#cbd5e1");
  const tf = ei.tier_stats_full || {};
  const h250 = tf.h250 || {};
  const h120 = tf.h120 || {};
  const lt = tf.lifetime || null;

  const pillarHtml = (ei.pillars || []).map(p => {
    const ps = Number(p.score || 0);
    const pcol = ps >= 70 ? "#22c55e" : (ps >= 50 ? "#38bdf8" : (ps >= 30 ? "#f59e0b" : "#ef4444"));
    return `<div style="background:var(--card-2);border:1px solid var(--border);border-radius:8px;padding:8px 10px;">
      <div style="display:flex;justify-content:space-between;align-items:center;font-size:0.78rem;margin-bottom:4px;">
        <span style="color:#e2e8f0;font-weight:600;">${p.short_name} <span style="color:var(--muted);font-weight:400;">(${Number(p.weight_pct).toFixed(0)}%)</span></span>
        <span style="color:${pcol};font-weight:700;">${ps.toFixed(1)}分</span>
      </div>
      <div style="height:6px;background:#1e293b;border-radius:999px;overflow:hidden;margin-bottom:5px;">
        <div style="width:${Math.max(2, Math.min(100, ps))}%;height:100%;background:${pcol};border-radius:999px;"></div>
      </div>
      <div style="display:flex;justify-content:space-between;font-size:0.72rem;color:var(--muted);gap:6px;flex-wrap:wrap;">
        <span>读数 ${p.raw_str}</span>
        <span style="color:#cbd5e1;">${p.plain_note || ""}</span>
      </div>
    </div>`;
  }).join("");

  const s8tf = ei.s8_tier_stats_full || {};
  const s8h250 = s8tf.h250 || {};
  const s8lt = s8tf.lifetime || null;
  const _fmtMiniRow = (tagHtml, h250Obj, ltObj) => {
    const p8c = Number(ltObj.p_loss_le8) >= 10 ? "#ef4444" : (Number(ltObj.p_loss_le8) > 0 ? "#f59e0b" : "#22c55e");
    const trc = Number(ltObj.p_trapped_20d) >= 55 ? "#ef4444" : (Number(ltObj.p_trapped_20d) >= 42 ? "#f59e0b" : (Number(ltObj.p_trapped_20d) >= 30 ? "#38bdf8" : "#22c55e"));
    return `<div style="display:flex;gap:12px;flex-wrap:wrap;align-items:baseline;">
      ${tagHtml}
      <span>1年胜率 <b style="color:${col};">${Number(h250Obj.win_rate).toFixed(1)}%</b></span>
      <span>1年均收益 <b class="pos">${Number(h250Obj.mean_ret) >= 0 ? "+" : ""}${Number(h250Obj.mean_ret).toFixed(1)}%</b></span>
      <span>总体均浮亏 <b class="neg">${Number(ltObj.mean_loss).toFixed(2)}%</b></span>
      <span>浮亏8%以上概率 <b style="color:${p8c};">${Number(ltObj.p_loss_le8).toFixed(1)}%</b></span>
      <span>被套概率 <b style="color:${trc};">${Number(ltObj.p_trapped_20d).toFixed(1)}%</b><span style="color:var(--muted);">（连续20天不回本是被套）</span></span>
      <span>若被套回本平均 <b style="color:#f8fafc;">${Number(ltObj.trapped20_rec_mean_td ?? ltObj.hit_rec_mean_td).toFixed(0)}天</b>（中位 ${Number(ltObj.trapped20_rec_med_td ?? ltObj.hit_rec_med_td).toFixed(0)}天）</span>
    </div>`;
  };
  const histMini = (h250.win_rate !== undefined && lt)
    ? `<div style="display:flex;flex-direction:column;gap:5px;font-size:0.78rem;margin-top:8px;padding:8px 10px;background:rgba(15,23,42,0.55);border-radius:6px;border:1px solid var(--border);">
        <div style="font-size:0.73rem;color:#94a3b8;font-weight:600;">当前档位 18 年满仓实测（一分双表 · ⑧ vs ⑦）：</div>
        ${(s8h250.win_rate !== undefined && s8lt) ? _fmtMiniRow('<span style="display:inline-block;min-width:96px;color:#5eead4;font-weight:700;">💎⑧ 中频Ultra</span>', s8h250, s8lt) : ""}
        ${_fmtMiniRow('<span style="display:inline-block;min-width:74px;color:#c4b5fd;font-weight:700;">🚀⑦ Pro</span>', h250, lt)}
      </div>`
    : ((h250.win_rate !== undefined && h120.mean_dd !== undefined)
      ? `<div style="display:flex;gap:14px;flex-wrap:wrap;font-size:0.78rem;margin-top:8px;padding:7px 10px;background:rgba(15,23,42,0.55);border-radius:6px;border:1px solid var(--border);">
          <span>当前档位18年满仓实测：</span>
          <span>1年胜率 <b style="color:${col};">${Number(h250.win_rate).toFixed(1)}%</b></span>
          <span>1年均收益 <b class="pos">${Number(h250.mean_ret) >= 0 ? "+" : ""}${Number(h250.mean_ret).toFixed(1)}%</b></span>
          <span>前6月均浮亏 <b class="neg">${Number(h120.mean_dd).toFixed(2)}%</b></span>
          <span>跌超8%概率 <b>${Number(h120.p_dd_le8).toFixed(1)}%</b></span>
        </div>`
      : "");

  el.innerHTML = `<div class="card" style="border-top:3px solid ${col};">
    <div style="display:flex;justify-content:space-between;align-items:flex-start;gap:14px;flex-wrap:wrap;">
      <div style="flex:1;min-width:240px;">
        <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">
          <span style="font-size:0.98rem;font-weight:700;color:#f8fafc;">🧭 双核 ⑦/⑧ 通用推荐入市指数 · 持股体验</span>
          <span class="pill-sm" style="background:${col};">${tier.emoji || ""} ${tier.label || tier.short_label || ""}</span>
        </div>
        <div style="font-size:0.76rem;color:var(--muted);margin-top:4px;">
          数据截至 ${ei.as_of_date || "-"} · 长期赔率分 <b style="color:#e2e8f0;">${Number(sub.val_odds_score || 0).toFixed(0)}</b> · 短期防坑分 <b style="color:#e2e8f0;">${Number(sub.dd_safety_score || 0).toFixed(0)}</b> · 较5日前 <b style="color:${d5Col};">${d5 >= 0 ? "+" : ""}${d5.toFixed(1)}</b>
        </div>
      </div>
      <div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap;">
        <div style="text-align:right;">
          <span style="font-size:1.85rem;font-weight:800;color:${col};line-height:1;">${sc.toFixed(1)}</span>
          <span style="font-size:0.78rem;color:var(--muted);font-weight:600;"> /100</span>
        </div>
        <button type="button" class="small-btn" onclick="toggleLiveEiChart()">${liveEiChartOpen ? "收起历史曲线 ▲" : "📈 历史评分曲线 ▼"}</button>
      </div>
    </div>
    <div style="position:relative;height:10px;border-radius:999px;margin:12px 0 6px 0;background:linear-gradient(90deg,#dc2626 0%,#dc2626 30%,#d97706 30%,#d97706 50%,#0284c7 50%,#0284c7 70%,#16a34a 70%,#16a34a 100%);">
      <div style="position:absolute;left:${posPct}%;top:-4px;transform:translateX(-50%);width:4px;height:18px;background:#ffffff;border-radius:2px;box-shadow:0 0 6px rgba(0,0,0,0.85);"></div>
    </div>
    <div style="display:flex;justify-content:space-between;font-size:0.68rem;color:var(--muted);margin-bottom:10px;">
      <span>0 偏热</span><span>30 中性偏温</span><span>50 舒适区</span><span>70 黄金窗口</span><span>100</span>
    </div>
    <div style="background:rgba(56,189,248,0.08);border-left:3px solid ${col};border-radius:6px;padding:8px 11px;font-size:0.82rem;color:#e2e8f0;line-height:1.6;">
      <b>满仓建议：</b>${ei.advice || ""}<br/>
      <span style="color:#cbd5e1;">${ei.reason_summary || ""}</span>
    </div>
    ${histMini}
    <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:8px;margin-top:10px;">${pillarHtml}</div>
    <div style="font-size:0.73rem;color:var(--muted);margin-top:8px;line-height:1.5;">${ei.method_oneliner || ""}</div>
  </div>`;
  if (liveEiChartOpen) renderLiveEiChart();
}

function drawEntryIdxChart(svgEl, tipEl, wrapEl, hm, latestScore, winKey = "19y", statsEl = null) {
  if (!svgEl || !hm || !hm.dates || !hm.dates.length) return;
  const startYm = winKey === "8y" ? "2019-01" : (winKey === "12y" ? "2014-07" : "2008-01");
  const idxs = [];
  hm.dates.forEach((d, i) => { if (d >= startYm) idxs.push(i); });
  if (!idxs.length) return;

  const dates = idxs.map(i => hm.dates[i]);
  const scores = idxs.map(i => {
    const v = hm.score[i];
    return (v === null || v === undefined || isNaN(Number(v))) ? null : Number(v);
  });
  const navRaw = idxs.map(i => Math.max(Number(hm.nav7[i] || 1), 1e-6));
  const dds = idxs.map(i => (hm.dd250_pct && hm.dd250_pct[i] !== undefined) ? Number(hm.dd250_pct[i]) : null);
  const baseNav = navRaw[0];
  const navMult = navRaw.map(v => v / baseNav);
  const n = dates.length;

  // Dynamic window KPI strip
  if (statsEl) {
    const validSc = scores.filter(v => v !== null);
    const avgSc = validSc.length ? (validSc.reduce((a, b) => a + b, 0) / validSc.length) : 0;
    const goldPct = validSc.length ? (validSc.filter(v => v >= 70).length / validSc.length * 100) : 0;
    const hotPct = validSc.length ? (validSc.filter(v => v < 30).length / validSc.length * 100) : 0;
    const endMult = navMult[n - 1];
    const endGain = (endMult - 1) * 100;
    const lblWin = winKey === "8y" ? "近 8 年" : (winKey === "12y" ? "近 12.5 年" : "近 19 年");
    statsEl.innerHTML =
      `<span><b>${lblWin}</b> (${dates[0]} → ${dates[n - 1]})</span>` +
      `<span>区间均分 <b style="color:#38bdf8;">${avgSc.toFixed(1)}</b></span>` +
      `<span>黄金窗口(≥70) <b style="color:#4ade80;">${goldPct.toFixed(1)}%</b></span>` +
      `<span>偏热警示(&lt;30) <b style="color:#f87171;">${hotPct.toFixed(1)}%</b></span>` +
      `<span>策略⑦同期增长 <b style="color:#c4b5fd;">${endMult.toFixed(2)}x (${endGain >= 0 ? "+" : ""}${endGain.toFixed(0)}%)</b></span>`;
  }

  const uid = (svgEl.id || "ei").replace(/[^a-zA-Z0-9_-]/g, "");
  const W = 920, H = svgEl.viewBox && svgEl.viewBox.baseVal && svgEl.viewBox.baseVal.height ? svgEl.viewBox.baseVal.height : 265;
  const padL = 50, padR = 54, padT = 18, padB = 28;
  const cw = W - padL - padR, ch = H - padT - padB;
  const xAt = i => padL + (n <= 1 ? 0 : (i / (n - 1)) * cw);
  const logM = navMult.map(v => Math.log(Math.max(v, 1e-6)));
  const minL = Math.min(...logM), maxL = Math.max(...logM);
  const padLRange = Math.max((maxL - minL) * 0.08, 0.08);
  const loL = minL - padLRange * 0.4, hiL = maxL + padLRange;
  const yNav = lv => padT + ch - ((lv - loL) / Math.max(hiL - loL, 1e-6)) * ch;
  const ySc = sv => padT + ch - (Math.max(0, Math.min(100, sv)) / 100.0) * ch;

  let parts = [];
  parts.push(`<defs>
    <linearGradient id="${uid}-scgrad" gradientUnits="userSpaceOnUse" x1="0" y1="${padT}" x2="0" y2="${padT + ch}">
      <stop offset="0%" stop-color="#22c55e"/>
      <stop offset="30%" stop-color="#22c55e"/>
      <stop offset="30.1%" stop-color="#38bdf8"/>
      <stop offset="50%" stop-color="#38bdf8"/>
      <stop offset="50.1%" stop-color="#f59e0b"/>
      <stop offset="70%" stop-color="#f59e0b"/>
      <stop offset="70.1%" stop-color="#ef4444"/>
      <stop offset="100%" stop-color="#ef4444"/>
    </linearGradient>
    <linearGradient id="${uid}-navarea" gradientUnits="userSpaceOnUse" x1="0" y1="${padT}" x2="0" y2="${padT + ch}">
      <stop offset="0%" stop-color="#a78bfa" stop-opacity="0.16"/>
      <stop offset="100%" stop-color="#a78bfa" stop-opacity="0.01"/>
    </linearGradient>
  </defs>`);

  // Horizontal score zone bands
  parts.push(`<rect x="${padL}" y="${ySc(100).toFixed(1)}" width="${cw}" height="${(ySc(70) - ySc(100)).toFixed(1)}" fill="rgba(34,197,94,0.085)"/>`);
  parts.push(`<rect x="${padL}" y="${ySc(30).toFixed(1)}" width="${cw}" height="${(ySc(0) - ySc(30)).toFixed(1)}" fill="rgba(239,68,68,0.085)"/>`);

  // Warmup shading for leading nulls (19y view: 2008-01..2009-12)
  let firstValid = scores.findIndex(v => v !== null);
  if (firstValid > 0) {
    const wx = xAt(firstValid);
    parts.push(`<rect x="${padL}" y="${padT}" width="${(wx - padL).toFixed(1)}" height="${ch}" fill="rgba(148,163,184,0.08)"/>`);
    parts.push(`<text x="${((padL + wx) / 2).toFixed(1)}" y="${(padT + 14).toFixed(1)}" fill="#94a3b8" font-size="9.5" text-anchor="middle">指标预热期</text>`);
  }

  // Right score axis gridlines & labels
  [0, 30, 50, 70, 100].forEach(gv => {
    const yy = ySc(gv);
    const isBand = (gv === 30 || gv === 70);
    const scCol = gv === 70 ? "rgba(34,197,94,0.48)" : (gv === 30 ? "rgba(239,68,68,0.48)" : "#233046");
    parts.push(`<line x1="${padL}" y1="${yy.toFixed(1)}" x2="${W - padR}" y2="${yy.toFixed(1)}" stroke="${scCol}" stroke-dasharray="${isBand ? "4,4" : "2,3"}" stroke-width="${isBand ? "1.0" : "0.8"}"/>`);
    const txtLbl = gv === 70 ? "70 黄金" : (gv === 30 ? "30 偏热" : String(gv));
    const txtCol = gv === 70 ? "#4ade80" : (gv === 30 ? "#f87171" : "#7dd3fc");
    parts.push(`<text x="${W - padR + 5}" y="${(yy + 3.5).toFixed(1)}" fill="${txtCol}" font-size="9.5">${txtLbl}</text>`);
  });

  // Left NAV log ticks (rebased to 1x at window start)
  const candTicks = [0.8, 1, 1.5, 2, 3, 5, 8, 10, 15, 20, 30];
  candTicks.forEach(tv => {
    const lv = Math.log(tv);
    if (lv >= loL && lv <= hiL) {
      parts.push(`<text x="${padL - 6}" y="${(yNav(lv) + 3.5).toFixed(1)}" fill="#c4b5fd" font-size="9.5" text-anchor="end">${tv === 1 ? "1x" : (tv >= 10 ? tv + "x" : tv.toFixed(tv % 1 === 0 ? 0 : 1) + "x")}</text>`);
    }
  });

  // X axis labels
  const step = Math.max(1, Math.round(n / 9));
  for (let i = 0; i < n; i += step) {
    parts.push(`<text x="${xAt(i).toFixed(1)}" y="${H - 8}" fill="#94a3b8" font-size="10" text-anchor="middle">${dates[i]}</text>`);
  }
  if ((n - 1) % step > step * 0.45) {
    parts.push(`<text x="${xAt(n - 1).toFixed(1)}" y="${H - 8}" fill="#94a3b8" font-size="10" text-anchor="end">${dates[n - 1]}</text>`);
  }

  // Background Strategy ⑦ Growth Curve (soft translucent fill + dashed line)
  const navPts = logM.map((lv, i) => `${xAt(i).toFixed(1)},${yNav(lv).toFixed(1)}`);
  const areaD = `M${xAt(0).toFixed(1)},${(padT + ch).toFixed(1)} L${navPts.join(" L")} L${xAt(n - 1).toFixed(1)},${(padT + ch).toFixed(1)} Z`;
  parts.push(`<path d="${areaD}" fill="url(#${uid}-navarea)"/>`);
  parts.push(`<polyline fill="none" stroke="#a78bfa" stroke-opacity="0.72" stroke-width="1.65" stroke-dasharray="5,4" points="${navPts.join(" ")}"/>`);

  // Foreground Entry Score Curve (soft glow + zone-colored gradient line)
  const scSegs = [];
  for (let i = 0; i < n; i++) {
    if (scores[i] !== null) scSegs.push(`${xAt(i).toFixed(1)},${ySc(scores[i]).toFixed(1)}`);
  }
  if (scSegs.length > 1) {
    parts.push(`<polyline fill="none" stroke="url(#${uid}-scgrad)" stroke-width="5.2" stroke-opacity="0.16" stroke-linejoin="round" stroke-linecap="round" points="${scSegs.join(" ")}"/>`);
    parts.push(`<polyline fill="none" stroke="url(#${uid}-scgrad)" stroke-width="2.1" stroke-linejoin="round" stroke-linecap="round" points="${scSegs.join(" ")}"/>`);
  }

  // Live endpoint dot
  const endSc = (latestScore !== undefined && latestScore !== null) ? Number(latestScore) : scores[n - 1];
  if (endSc !== null && !isNaN(endSc)) {
    const endCol = endSc >= 70 ? "#22c55e" : (endSc >= 50 ? "#38bdf8" : (endSc >= 30 ? "#f59e0b" : "#ef4444"));
    const lx = xAt(n - 1), ly = ySc(endSc);
    parts.push(`<circle cx="${lx.toFixed(1)}" cy="${ly.toFixed(1)}" r="8" fill="${endCol}" fill-opacity="0.24"/>`);
    parts.push(`<circle cx="${lx.toFixed(1)}" cy="${ly.toFixed(1)}" r="4.2" fill="${endCol}" stroke="#0f172a" stroke-width="1.6"/>`);
  }

  // Interactive hover markers
  parts.push(`<line id="${uid}-hx" x1="0" y1="${padT}" x2="0" y2="${padT + ch}" stroke="#e2e8f0" stroke-width="1" stroke-dasharray="3,3" stroke-opacity="0.7" visibility="hidden"/>`);
  parts.push(`<circle id="${uid}-dn" cx="0" cy="0" r="3.5" fill="#a78bfa" stroke="#0f172a" stroke-width="1.2" visibility="hidden"/>`);
  parts.push(`<circle id="${uid}-ds" cx="0" cy="0" r="4.5" fill="#38bdf8" stroke="#0f172a" stroke-width="1.4" visibility="hidden"/>`);
  parts.push(`<rect x="${padL}" y="${padT}" width="${cw}" height="${ch}" fill="transparent" style="cursor:crosshair;"/>`);
  svgEl.innerHTML = parts.join("");

  const hx = svgEl.querySelector(`#${uid}-hx`);
  const dn = svgEl.querySelector(`#${uid}-dn`);
  const ds = svgEl.querySelector(`#${uid}-ds`);
  svgEl.onmousemove = (e) => {
    const rect = svgEl.getBoundingClientRect();
    const sx = (e.clientX - rect.left) * (W / Math.max(rect.width, 1));
    const idx = Math.max(0, Math.min(n - 1, Math.round(((sx - padL) / cw) * (n - 1))));
    const px = xAt(idx);
    const sv = scores[idx];
    const pyN = yNav(logM[idx]);
    if (hx) { hx.setAttribute("x1", px.toFixed(1)); hx.setAttribute("x2", px.toFixed(1)); hx.setAttribute("visibility", "visible"); }
    if (dn) { dn.setAttribute("cx", px.toFixed(1)); dn.setAttribute("cy", pyN.toFixed(1)); dn.setAttribute("visibility", "visible"); }
    if (ds) {
      if (sv !== null) {
        const dc = sv >= 70 ? "#22c55e" : (sv >= 50 ? "#38bdf8" : (sv >= 30 ? "#f59e0b" : "#ef4444"));
        ds.setAttribute("cx", px.toFixed(1)); ds.setAttribute("cy", ySc(sv).toFixed(1)); ds.setAttribute("fill", dc); ds.setAttribute("visibility", "visible");
      } else {
        ds.setAttribute("visibility", "hidden");
      }
    }
    if (tipEl && wrapEl) {
      const mVal = navMult[idx];
      const gainPct = (mVal - 1) * 100;
      const scHtml = sv !== null
        ? (() => {
            const c = sv >= 70 ? "#4ade80" : (sv >= 50 ? "#38bdf8" : (sv >= 30 ? "#fbbf24" : "#f87171"));
            const tg = sv >= 70 ? "黄金窗口" : (sv >= 50 ? "舒适区" : (sv >= 30 ? "中性偏温" : "偏热区"));
            return `<div>入市评分：<b style="color:${c};">${sv.toFixed(1)} 分</b> <span style="color:${c};font-size:10px;">(${tg})</span></div>`;
          })()
        : `<div>入市评分：<span style="color:#94a3b8;">预热中</span></div>`;
      const ddTxt = dds[idx] !== null ? `${dds[idx].toFixed(2)}%` : "-";
      tipEl.innerHTML = `<div style="font-weight:700;color:#e2e8f0;margin-bottom:3px;">${dates[idx]}</div>` +
        scHtml +
        `<div>策略⑦累计：<b style="color:#c4b5fd;">${mVal.toFixed(2)}x (${gainPct >= 0 ? "+" : ""}${gainPct.toFixed(1)}%)</b></div>` +
        `<div>250日回撤：<b>${ddTxt}</b></div>`;
      tipEl.classList.remove("hidden");
      const tw = tipEl.offsetWidth || 175;
      const wRect = wrapEl.getBoundingClientRect();
      let left = e.clientX - wRect.left + 14;
      if (left + tw > wRect.width - 8) left = e.clientX - wRect.left - tw - 14;
      tipEl.style.left = Math.max(4, left) + "px";
      tipEl.style.top = Math.max(4, Math.min(wRect.height - 90, e.clientY - wRect.top - 18)) + "px";
    }
  };
  svgEl.onmouseleave = () => {
    if (hx) hx.setAttribute("visibility", "hidden");
    if (dn) dn.setAttribute("visibility", "hidden");
    if (ds) ds.setAttribute("visibility", "hidden");
    if (tipEl) tipEl.classList.add("hidden");
  };
}

function renderEntryIdxSection() {
  const ref = DATA.entry_index_ref || {};
  const ei = DATA.entry_index || {};
  const sumEl = document.getElementById("entry-idx-guide-summary");
  const tiersEl = document.getElementById("entry-idx-tiers-table");
  const waitEl = document.getElementById("entry-idx-wait-table");
  const noteEl = document.getElementById("entry-idx-method-note");
  if (!ref.scorecard || !tiersEl) return;

  const sc = ref.scorecard || {};
  const ic = sc.ic_summary || {};
  const abl = sc.ablation_vs_ew || {};
  const s8ic = sc.s8_ic_summary || {};
  const curScTxt = (ei.score !== undefined) ? `当前最新读数 <b>${Number(ei.score).toFixed(1)} 分（${(ei.tier || {}).short_label || ""}）</b>。` : "";
  const s8IcTxt = (s8ic.corr_s7_s8 !== undefined)
    ? `实测 <b>⑦ 与 ⑧ 自建温度计相关性高达 ${Number(s8ic.corr_s7_s8).toFixed(3)}</b>，且即使用来预测 ⑧，统一使用 ⑦ 温度计在近 8 年样本外仍更准（1年收益 IC <b>+${Number(s8ic.s7_on_s8_oos_r250).toFixed(3)}</b> vs 纯⑧ +${Number(s8ic.s8_on_s8_oos_r250).toFixed(3)}；浅浮亏 IC <b>+${Number(s8ic.s7_on_s8_oos_loss).toFixed(3)}</b> vs +${Number(s8ic.s8_on_s8_oos_loss).toFixed(3)}），因此采用<b>「一分双表」</b>共用同一分数、并排看 ⑧ 与 ⑦ 体验。`
    : "";
  if (sumEl) {
    sumEl.innerHTML = `<b>30 秒看懂指数怎么算、怎么用：</b>` +
      `本指数按 <b>「50% ⑥母池股息利差 + 25% ②年线降温 + 25% ⑦整体年线降温」</b>（双锚混合：50% 经济固定锚 + 50% 5 年平滑正态 Z 分布 + EMA(3) 防抖）合成 0–100 分；相比旧版纯 5 年滚动（W9），<b>全 18 年综合 IC 从 ${Number(abl.ew_full_comp || 0).toFixed(3)} 提升到 ${Number(abl.win_full_comp || 0).toFixed(3)}、样本外 2018–2026 综合 IC 从 ${Number(abl.ew_oos_comp || 0).toFixed(3)} 提升到 ${Number(abl.win_oos_comp || 0).toFixed(3)}</b>，换档频率仅 <b>${abl.win_crossings_per_yr || 9.1} 次/年</b>。` +
      `${s8IcTxt}${curScTxt}<br/><b>用法只有一条：</b>无论几分都按策略 ⑦/⑧ 直接满仓跟进（现金跟随策略风控），高分（≥70）是加仓/大额建仓的黄金窗口，低分（&lt;30）只用来提示“前半年多扛点波动（且同分下 ⑧ 的 ≥8% 深跌概率远低于 ⑦）”。`;
  }

  drawEntryIdxChart(
    document.getElementById("entry-idx-svg"),
    document.getElementById("entry-idx-tip"),
    document.getElementById("entry-idx-wrap"),
    ref.history_monthly_19y || ref.history_monthly_18y,
    ei.score,
    structWin,
    document.getElementById("entry-idx-kpi-strip")
  );

  const useS8 = (entryIdxStrat === "s8") && Array.isArray(sc["s8_" + entryIdxWin]) && sc["s8_" + entryIdxWin].length > 0;
  const rows = useS8 ? sc["s8_" + entryIdxWin] : (sc[entryIdxWin] || sc.full || []);
  const stratTitle = useS8 ? "💎 ⑧ 中频错峰 Ultra" : "🚀 ⑦ 双核 Pro";
  const winLbl = entryIdxWin === "early" ? "2009–2017 前半段" : (entryIdxWin === "recent" ? "2018–2025 后半样本外" : "2009–2025 全周期 (5偏移中位数)");
  const tierColors = { hot: "#ef4444", neutral_low: "#f59e0b", neutral_high: "#38bdf8", gold: "#22c55e" };
  const uncond = useS8
    ? ((sc.s8_unconditional_lifetime || {})[entryIdxWin] || null)
    : ((sc.unconditional_lifetime || {})[entryIdxWin] || null);
  const uncondRowHtml = uncond ? `<tr style="border-top:2px solid #475569;background:rgba(15,23,42,0.5);color:#cbd5e1;">
      <td style="white-space:nowrap;"><b>全样本（无择时）</b></td>
      <td class="num">100.0%</td>
      <td class="num neg">${Number(uncond.mean_loss).toFixed(2)}% / ${Number(uncond.med_loss).toFixed(2)}%</td>
      <td class="num neg">${Number(uncond.p10_loss).toFixed(2)}% / ${Number(uncond.worst_loss).toFixed(2)}%</td>
      <td class="num">${Number(uncond.p_zero_loss).toFixed(1)}% / ${Number(uncond.p_loss_le5).toFixed(1)}% / ${Number(uncond.p_loss_le8).toFixed(1)}%</td>
      <td class="num"><b>${Number(uncond.rec_med_td).toFixed(0)}</b> / ${Number(uncond.rec_mean_td).toFixed(1)} / ${Number(uncond.rec_p90_td).toFixed(0)}天</td>
      <td class="num"><b>${Number(uncond.p_trapped_20d).toFixed(1)}%</b></td>
      <td class="num"><b>${Number(uncond.trapped20_rec_mean_td).toFixed(0)}</b> / ${Number(uncond.trapped20_rec_med_td).toFixed(0)}天</td>
      <td class="num ${Number(uncond.ret250_mean) >= 0 ? "pos" : "neg"}">${Number(uncond.ret250_mean) >= 0 ? "+" : ""}${Number(uncond.ret250_mean).toFixed(2)}% (${Number(uncond.ret250_win).toFixed(1)}%)</td>
    </tr>` : "";
  tiersEl.innerHTML = `<div style="font-size:0.78rem;color:${useS8 ? "#5eead4" : "#93c5fd"};margin-bottom:6px;font-weight:600;">${stratTitle} · ${winLbl} · 一把满仓进场后的真实持股体验（统一 ⑦ 温度计分档 · 总体最大浮亏 · 被套概率[连续20天不回本] · 单次回本天数）</div>
    <table style="font-size:0.78rem;">
      <thead><tr>
        <th>分数档位</th><th class="num">占比</th>
        <th class="num">总体最大浮亏 (均 / 中位)</th><th class="num">P10最差10% / 最惨</th><th class="num">0浮亏 / 破5% / 破8%</th>
        <th class="num">单次最长水下 (全样本中位 / 均 / P90)</th><th class="num">被套概率 (连续20天不回本)</th><th class="num">若被套单次回本 (均 / 中位)</th>
        <th class="num">1y 均值 (胜率)</th>
      </tr></thead>
      <tbody>${rows.map(r => {
        const c = tierColors[r.id] || "#e2e8f0";
        const isCur = ei.tier && ei.tier.id === r.id;
        const rlt = r.lifetime;
        if (rlt) {
          return `<tr${isCur ? ' style="background:rgba(56,189,248,0.10);"' : ""}>
            <td style="white-space:nowrap;"><b style="color:${c};">${r.zone}</b>${isCur ? ' <span class="tag-inline tag-mid">当前</span>' : ""}</td>
            <td class="num">${Number(r.share_pct).toFixed(1)}%</td>
            <td class="num neg"><b>${Number(rlt.mean_loss).toFixed(2)}%</b> / ${Number(rlt.med_loss).toFixed(2)}%</td>
            <td class="num neg">${Number(rlt.p10_loss).toFixed(2)}% / ${Number(rlt.worst_loss).toFixed(2)}%</td>
            <td class="num">${Number(rlt.p_zero_loss).toFixed(1)}% / ${Number(rlt.p_loss_le5).toFixed(1)}% / <b>${Number(rlt.p_loss_le8).toFixed(1)}%</b></td>
            <td class="num"><b>${Number(rlt.rec_med_td).toFixed(0)}</b> / ${Number(rlt.rec_mean_td).toFixed(1)} / ${Number(rlt.rec_p90_td).toFixed(0)}天</td>
            <td class="num"><b>${Number(rlt.p_trapped_20d).toFixed(1)}%</b></td>
            <td class="num"><b>${Number(rlt.trapped20_rec_mean_td).toFixed(0)}</b> / ${Number(rlt.trapped20_rec_med_td).toFixed(0)}天</td>
            <td class="num ${r.h250.mean_ret >= 0 ? "pos" : "neg"}"><b>${r.h250.mean_ret >= 0 ? "+" : ""}${r.h250.mean_ret.toFixed(2)}% (${r.h250.win_rate.toFixed(1)}%)</b></td>
          </tr>`;
        }
        return `<tr${isCur ? ' style="background:rgba(56,189,248,0.10);"' : ""}>
          <td style="white-space:nowrap;"><b style="color:${c};">${r.zone}</b>${isCur ? ' <span class="tag-inline tag-mid">当前</span>' : ""}</td>
          <td class="num">${Number(r.share_pct).toFixed(1)}%</td>
          <td class="num neg"><b>${r.h120.mean_dd.toFixed(2)}%</b></td>
          <td class="num neg">${r.h120.p10_dd.toFixed(2)}%</td>
          <td class="num">${r.h120.p_dd_le8.toFixed(1)}%</td>
          <td class="num">—</td>
          <td class="num">—</td>
          <td class="num">—</td>
          <td class="num ${r.h250.mean_ret >= 0 ? "pos" : "neg"}"><b>${r.h250.mean_ret >= 0 ? "+" : ""}${r.h250.mean_ret.toFixed(2)}% (${r.h250.win_rate.toFixed(1)}%)</b></td>
        </tr>`;
      }).join("")}${uncondRowHtml}</tbody></table>`;

  const wobj = ref.wait_vs_immediate || {};
  const wrows = wobj.rows || [];
  if (waitEl && wrows.length) {
    waitEl.innerHTML = `<table style="font-size:0.78rem;">
      <thead><tr>
        <th>等待规则（&lt;${wobj.low_cutoff || 30}分时）</th><th class="num">样本数</th><th class="num">均等天数</th><th class="num">超时强追(踏空)</th>
        <th class="num">6m 财富差</th><th class="num">1y 财富差 (胜率)</th><th class="num">2y 财富差 (胜率)</th><th class="num">前6月浮亏改善</th>
      </tr></thead>
      <tbody>${wrows.map(w => `<tr>
        <td><b>等 ≥${Number(w.target_thresh).toFixed(0)} 分（最长${w.max_wait_td}天）</b></td>
        <td class="num">${w.n_episodes}</td>
        <td class="num">${w.avg_wait_td}天</td>
        <td class="num neg">${w.pct_hit_max_wait.toFixed(1)}%</td>
        <td class="num ${w.h120_mean_diff_pp >= 0 ? "pos" : "neg"}">${w.h120_mean_diff_pp >= 0 ? "+" : ""}${w.h120_mean_diff_pp.toFixed(2)}pp</td>
        <td class="num ${w.h250_mean_diff_pp >= 0 ? "pos" : "neg"}"><b>${w.h250_mean_diff_pp >= 0 ? "+" : ""}${w.h250_mean_diff_pp.toFixed(2)}pp (${w.h250_wait_win_pct.toFixed(1)}%)</b></td>
        <td class="num ${w.h500_mean_diff_pp >= 0 ? "pos" : "neg"}">${w.h500_mean_diff_pp >= 0 ? "+" : ""}${w.h500_mean_diff_pp.toFixed(2)}pp (${w.h500_wait_win_pct.toFixed(1)}%)</td>
        <td class="num pos">+${w.avg_dd120_improve_pp.toFixed(2)}pp</td>
      </tr>`).join("")}</tbody></table>`;
  }

  if (noteEl) {
    const m5 = ic.med5_full || {};
    const m5r = ic.med5_recent || {};
    const wLast = wrows.length ? wrows[wrows.length - 1] : null;
    const waitTail = wLast
      ? `注：偏热区(&lt;${wobj.low_cutoff || 30}分)若硬等≥${Number(wLast.target_thresh).toFixed(0)}分（最长${wLast.max_wait_td}天），均等 <b>${Number(wLast.avg_wait_td).toFixed(1)} 天</b>，<b>${Number(wLast.pct_hit_max_wait).toFixed(1)}%</b> 超时强追，6m / 1y / 2y 平均财富差全部跑输直接满仓（<b>${Number(wLast.h120_mean_diff_pp).toFixed(2)}pp / ${Number(wLast.h250_mean_diff_pp).toFixed(2)}pp / ${Number(wLast.h500_mean_diff_pp).toFixed(2)}pp</b>）。`
      : "";
    noteEl.innerHTML = `<b>统计与口径说明：</b><b>总体最大浮亏</b> = 入场后一直持有到底相对入场本金出现过的最深浮亏（未破本金记 0.00%）；<b>单次最长水下（全样本）</b> = 入场后单次连续低于入场本金的最长交易日数（未破本金记 0 天）；<b>被套概率（连续20天不回本是被套）</b> = 入场后出现过连续超过 20 个交易日低于本金的占比；<b>若被套单次回本</b> = 对这些出现过连续超 20 天水下的样本，取其单次最长连续水下区间的回本天数（中间一旦回本即断开，不算同一段）。后验截止 <b>2025-12-21</b> 确保至少 1 年观察期。5 偏移全周期中位 IC：6m=<b>${m5.r120 >= 0 ? "+" : ""}${Number(m5.r120 || 0).toFixed(3)}</b> / 1y=<b>${m5.r250 >= 0 ? "+" : ""}${Number(m5.r250 || 0).toFixed(3)}</b> / 少浮亏=<b>${m5.dd120 >= 0 ? "+" : ""}${Number(m5.dd120 || 0).toFixed(3)}</b>；后半样本外(2018–2026)：6m=<b>+${Number(m5r.r120 || 0).toFixed(3)}</b> / 1y=<b>+${Number(m5r.r250 || 0).toFixed(3)}</b> / 少浮亏=<b>+${Number(m5r.dd120 || 0).toFixed(3)}</b>。${waitTail}`;
  }
}

let u8Win = "19y";
let u8ChartMode = "dd";
let u8ChartWin = "19y";
let u8LiveMode = "all";

function setU8LiveMode(m) {
  u8LiveMode = m;
  [["all","u8l-btn-all"],["combo","u8l-btn-combo"],["etf","u8l-btn-etf"],["stock","u8l-btn-stock"]].forEach(([k, id]) => {
    const b = document.getElementById(id);
    if (b) b.classList.toggle("active", k === m);
  });
  renderU8LiveChart();
}

function renderU8LiveChart() {
  const mp = DATA.multi_paper || {};
  const rows = mp.equity_curve || [];
  const svg = document.getElementById("u8-live-svg");
  const tip = document.getElementById("u8-live-tip");
  const wrap = document.getElementById("u8-live-wrap");
  const leg = document.getElementById("u8-live-legend");
  const bar = document.getElementById("u8-live-delta-bar");
  if (!svg || rows.length === 0) return;

  const last = rows[rows.length - 1];
  const nVal = (v) => (v !== null && v !== undefined && Number(v) > 0) ? Number(v) : null;
  if (bar && last && nVal(last.combo_ultra_equity) !== null) {
    const mkChip = (lbl, v8, v7) => {
      const d = Number(v8) - Number(v7);
      const cls = d >= 0 ? "pos" : "neg";
      const r8 = (Number(v8) / 100000 - 1) * 100;
      const r7 = (Number(v7) / 100000 - 1) * 100;
      return `<span class="kpi-chip" style="font-size:0.75rem;padding:4px 9px;"><b>${lbl}</b>：⑧ <b>${r8>=0?'+':''}${r8.toFixed(2)}%</b> vs 基准 <b>${r7>=0?'+':''}${r7.toFixed(2)}%</b>（差 <b class="${cls}">${d>=0?'+':''}${d.toFixed(0)}元</b>）</span>`;
    };
    bar.innerHTML = [
      mkChip("总组合 ⑧ vs ⑦", last.combo_ultra_equity, last.combo_m4_hs300_equity),
      mkChip("ETF腿 ⑧ vs ②", last.m4_ultra_wf_equity, last.m4_weekly_equity),
      mkChip("股票腿 ⑧ vs ⑥", last.hs300_ultra_equity, last.hs300_div20_equity),
    ].join("");
  }

  let series = [];
  if (u8LiveMode === "combo") {
    series = [
      { name: "💎⑧ 双核Ultra中频", color: "#14b8a6", width: 2.8, values: rows.map(r => nVal(r.combo_ultra_equity)) },
      { name: "🚀⑦ 双核Pro", color: "#a855f7", width: 2.3, dash: "5,3", values: rows.map(r => Number(r.combo_m4_hs300_equity || 100000)) },
    ];
  } else if (u8LiveMode === "etf") {
    series = [
      { name: "⑧-ETF腿 M4-Ultra中频错峰", color: "#14b8a6", width: 2.8, values: rows.map(r => nVal(r.m4_ultra_wf_equity)) },
      { name: "② 周频冠军 M4", color: "#0ea5e9", width: 2.3, dash: "5,3", values: rows.map(r => Number(r.m4_weekly_equity)) },
    ];
  } else if (u8LiveMode === "stock") {
    series = [
      { name: "⑧-股票腿 HS300-Ultra", color: "#0284c7", width: 2.8, values: rows.map(r => nVal(r.hs300_ultra_equity)) },
      { name: "⑥ HS300-Pro", color: "#f59e0b", width: 2.3, dash: "5,3", values: rows.map(r => Number(r.hs300_div20_equity || 100000)) },
    ];
  } else {
    series = [
      { name: "💎⑧ 双核Ultra中频", color: "#14b8a6", width: 2.8, values: rows.map(r => nVal(r.combo_ultra_equity)) },
      { name: "⑧-ETF 中频错峰", color: "#0ea5e9", width: 2.2, values: rows.map(r => nVal(r.m4_ultra_wf_equity)) },
      { name: "⑧-股票 Ultra", color: "#22c55e", width: 2.2, values: rows.map(r => nVal(r.hs300_ultra_equity)) },
      { name: "🚀⑦ 双核Pro", color: "#a855f7", width: 2.1, dash: "5,3", values: rows.map(r => Number(r.combo_m4_hs300_equity || 100000)) },
      { name: "② 周频 M4", color: "#38bdf8", width: 1.7, dash: "4,3", values: rows.map(r => Number(r.m4_weekly_equity)) },
      { name: "⑥ HS300-Pro", color: "#f59e0b", width: 1.7, dash: "4,3", values: rows.map(r => Number(r.hs300_div20_equity || 100000)) },
    ];
  }
  if (leg) {
    leg.innerHTML = series.map(s => `<span><i class="legend-dot" style="background:${s.color}"></i>${s.name}</span>`).join("");
  }
  drawSvgChart(svg, tip, wrap, {
    dates: rows.map(r => r.date),
    series,
    yFmt: v => Number(v).toFixed(0),
    height: 270,
  });
}

function setU8Win(w) {
  u8Win = w;
  [["8y","8y"],["12.5y","12y"],["19y","19y"],["IS","is"],["OOS","oos"]].forEach(([k, id]) => {
    const b = document.getElementById("u8-win-" + id);
    if (b) b.classList.toggle("active", k === w);
  });
  renderU8MetricsTable();
}
function setU8ChartMode(m) {
  u8ChartMode = m;
  const bn = document.getElementById("u8c-btn-nav");
  const bd = document.getElementById("u8c-btn-dd");
  if (bn) bn.classList.toggle("active", m === "nav");
  if (bd) bd.classList.toggle("active", m === "dd");
  renderU8Chart();
}
function setU8ChartWin(w) {
  u8ChartWin = w;
  ["8y","12y","19y"].forEach(k => {
    const b = document.getElementById("u8c-win-" + k);
    if (b) b.classList.toggle("active", k === w);
  });
  renderU8Chart();
}

function fmtWMapHtml(wm) {
  if (!wm || Object.keys(wm).length === 0) return "<span style='color:#94a3b8'>待生成</span>";
  const entries = Object.entries(wm).sort((a, b) => Number(b[1]) - Number(a[1]));
  const parts = entries.map(([c, v]) => `${assetName(c)} <b>${(Number(v)*100).toFixed(1)}%</b>`);
  const s = entries.reduce((acc, x) => acc + Number(x[1]), 0);
  if (s < 0.99) parts.push(`现金 <b>${((1 - s)*100).toFixed(1)}%</b>`);
  return parts.join(" + ");
}

function renderU8MetricsTable() {
  const rep = ((DATA.strategy8 || {}).report_19y) || {};
  const met = rep.metrics || {};
  const el = document.getElementById("u8-metrics-table");
  if (!el || !met.combo8_wf) return;
  const rows = [
    ["💎⑧ 双核 Ultra 中频错峰 (核周五+卫三五 · 6%阻尼 · 主力)", met.combo8_wf[u8Win], "background:rgba(20,184,166,0.12);font-weight:700;"],
    ["⭐ ⑧-标准版 (仅周五 · 无错峰对照)", met.combo8_std[u8Win], "background:rgba(56,189,248,0.06);"],
    ["🚀⑦ 双核 Pro (现行基线 · 00_BASE)", met.combo7[u8Win], ""],
    ["⑧-ETF腿 M4-Ultra中频错峰 (单腿)", met.m4_ultra_wf[u8Win], "color:#cbd5e1;"],
    ["② M4_V2 (单腿对照)", met.m4_base[u8Win], "color:#94a3b8;"],
    ["⑧-股票腿 HS300-Ultra (单腿)", met.hs300_ultra[u8Win], "color:#cbd5e1;"],
    ["⑥ HS300-Pro (单腿对照)", met.hs300_base[u8Win], "color:#94a3b8;"],
  ];
  const fmtB = (v, suffix = "") => (v !== undefined && v !== null) ? `${v}${suffix}` : "—";
  el.innerHTML = `<table><thead><tr>
    <th>策略 / 对照（${u8Win}）</th><th class="num">年化收益</th><th class="num">最大回撤 [最差相位]</th>
    <th class="num">底部修复</th><th class="num">峰值回本</th><th class="num">最长水下 [最差]</th>
    <th class="num">波动率</th><th class="num">夏普</th><th class="num">卡玛</th>
  </tr></thead><tbody>${rows.map(([nm, m, st]) => {
    if (!m) return "";
    const wm = m.worst_mdd !== undefined ? ` <span style="font-size:0.74rem;color:#94a3b8;">[${Number(m.worst_mdd).toFixed(2)}%]</span>` : "";
    const wu = m.worst_uw !== undefined ? ` <span style="font-size:0.74rem;color:#94a3b8;">[${m.worst_uw}天]</span>` : "";
    return `<tr style="${st}"><td>${nm}</td>
      <td class="num pos">${Number(m.cagr) >= 0 ? "+" : ""}${Number(m.cagr).toFixed(2)}%</td>
      <td class="num neg">${Number(m.mdd).toFixed(2)}%${wm}</td>
      <td class="num">${fmtB(m.t2r, "天")}</td>
      <td class="num">${fmtB(m.p2r, "天")}</td>
      <td class="num"><b>${fmtB(m.max_uw, "天")}</b>${wu}</td>
      <td class="num">${Number(m.vol).toFixed(2)}%</td>
      <td class="num"><b>${Number(m.sharpe).toFixed(2)}</b></td>
      <td class="num">${Number(m.calmar).toFixed(2)}</td>
    </tr>`;
  }).join("")}</tbody></table>`;
}

function renderU8Chart() {
  const rep = ((DATA.strategy8 || {}).report_19y) || {};
  const mc = rep.monthly_19y || {};
  const svg = document.getElementById("u8-svg");
  const tip = document.getElementById("u8-tip");
  const wrap = document.getElementById("u8-chart-wrap");
  if (!svg || !mc.dates || mc.dates.length === 0) return;
  const startCut = u8ChartWin === "8y" ? "2019-01" : (u8ChartWin === "12y" ? "2014-07" : "2008-01");
  const idxs = [];
  for (let i = 0; i < mc.dates.length; i++) if (mc.dates[i] >= startCut) idxs.push(i);
  if (idxs.length < 2) return;
  const dSub = idxs.map(i => mc.dates[i]);
  if (u8ChartMode === "nav") {
    const b7 = mc.c7_nav[idxs[0]] || 1;
    const b8 = mc.c8_nav[idxs[0]] || 1;
    const s = [
      { name: "💎⑧ 中频错峰Ultra", color: "#14b8a6", width: 2.5, values: idxs.map(i => mc.c8_nav[i] / b8) },
      { name: "🚀⑦ 双核Pro", color: "#a855f7", width: 2.0, dash: "4,3", values: idxs.map(i => mc.c7_nav[i] / b7) },
    ];
    drawSvgChart(svg, tip, wrap, {
      dates: dSub, series: s, height: 290,
      transform: v => Math.log(Math.max(v, 0.01)),
      invTransform: lv => Math.exp(lv),
      yFmt: v => Number(v).toFixed(2) + "x",
    });
  } else {
    let d8 = [], d7 = [];
    if (u8ChartWin === "19y") {
      d8 = idxs.map(i => mc.c8_dd[i]);
      d7 = idxs.map(i => mc.c7_dd[i]);
    } else {
      let pk8 = -Infinity, pk7 = -Infinity;
      d8 = idxs.map(i => { const v = mc.c8_nav[i]; pk8 = Math.max(pk8, v); return Number(((v / pk8 - 1) * 100).toFixed(2)); });
      d7 = idxs.map(i => { const v = mc.c7_nav[i]; pk7 = Math.max(pk7, v); return Number(((v / pk7 - 1) * 100).toFixed(2)); });
    }
    const s = [
      { name: "💎⑧ 中频错峰Ultra", color: "#14b8a6", width: 2.3, values: d8 },
      { name: "🚀⑦ 双核Pro", color: "#a855f7", width: 1.8, dash: "4,3", values: d7 },
    ];
    drawSvgChart(svg, tip, wrap, {
      dates: dSub, series: s, height: 290,
      yFmt: v => Number(v).toFixed(2) + "%",
    });
  }
}

function renderUltra8LegsTables() {
  const s8Live = ((DATA.strategy8 || {}).live) || {};
  const m4u = s8Live.m4_ultra || {};
  const hsu = s8Live.hs300_ultra || {};
  const etfTbl = document.getElementById("u8-etf-merge-table");
  if (etfTbl) {
    if (m4u.weights) {
      etfTbl.innerHTML = `<table><thead><tr><th>轨道</th><th>目标权重</th></tr></thead><tbody>
        <tr><td><b>周三子模型 (50%)</b></td><td>${fmtWMapHtml(m4u.w_wed)}</td></tr>
        <tr><td><b>周五子模型 (50%)</b></td><td>${fmtWMapHtml(m4u.w_fri)}</td></tr>
        <tr style="background:rgba(20,184,166,0.12);"><td><b>合并目标 (单账户)</b></td><td>${fmtWMapHtml(m4u.weights)}</td></tr>
      </tbody></table>`;
    } else {
      etfTbl.innerHTML = `<div class="empty-msg">待下个交易日生成周三/周五合并信号。平时仅需在<b>周三、周五收盘前</b>关注此表，周一/二/四锁仓不动。</div>`;
    }
  }

  const stkTbl = document.getElementById("u8-stock-cmp-table");
  if (stkTbl) {
    const cmp = hsu.comparison || [];
    if (cmp.length > 0) {
      stkTbl.innerHTML = `<table><thead><tr><th>排名 / 标的</th><th class="num">评分</th><th class="num">波动60d</th><th class="num">⑥ 1/vol60</th><th class="num">⑧ Score/vol60</th><th class="num">变化</th></tr></thead><tbody>` +
        cmp.map(r => `<tr>
          <td>#${r.rank} <b>${r.name}</b>(${r.symbol}) · ${r.sector}</td>
          <td class="num">${Number(r.pool_score).toFixed(3)}</td>
          <td class="num">${Number(r.vol60_pct).toFixed(1)}%</td>
          <td class="num">${(Number(r.w_s6)*100).toFixed(1)}%</td>
          <td class="num"><b>${(Number(r.w_s8)*100).toFixed(1)}%</b></td>
          <td class="num ${r.delta_pct > 0 ? 'pos' : (r.delta_pct < 0 ? 'neg' : '')}">${r.delta_pct >= 0 ? '+' : ''}${Number(r.delta_pct).toFixed(1)}%</td>
        </tr>`).join("") + `</tbody></table>`;
    } else {
      stkTbl.innerHTML = `<div class="empty-msg">待首个交易日生成 Top 4 权重对比（复用策略⑥选股结果，零额外请求）。</div>`;
    }
  }
}

function renderUltra8Section() {
  const mp = DATA.multi_paper || {};
  const accts = mp.accounts || {};
  const s8Live = ((DATA.strategy8 || {}).live) || {};
  const rep = ((DATA.strategy8 || {}).report_19y) || {};
  const eqRows = mp.equity_curve || [];
  const eqLast = eqRows.length ? eqRows[eqRows.length - 1] : null;
  const cuState = mp.combo_ultra_state || {};
  const started = Boolean(eqLast && eqLast.combo_ultra_equity !== null && eqLast.combo_ultra_equity !== undefined && Number(eqLast.combo_ultra_equity) > 0);
  const m4u = s8Live.m4_ultra || {};
  const hsu = s8Live.hs300_ultra || {};
  const aM4 = accts.m4_ultra_wf || { equity: 100000, cum_ret: 0, dd: 0, positions: [] };
  const aHs = accts.hs300_ultra || { equity: 100000, cum_ret: 0, dd: 0, positions: [] };

  const cuEq = started ? Number(eqLast.combo_ultra_equity) : 100000;
  const cuCum = started ? Number(eqLast.combo_ultra_cum_ret || 0) : 0;
  const cuDd = started ? Number(eqLast.combo_ultra_dd || 0) : 0;
  const legM = cuState.leg_m4 !== undefined ? Number(cuState.leg_m4) : 50000;
  const legH = cuState.leg_hs300 !== undefined ? Number(cuState.leg_hs300) : 50000;
  const wM = (legM + legH) > 0 ? (legM / (legM + legH) * 100) : 50;

  const kpiEl = document.getElementById("u8-kpis");
  if (kpiEl) {
    kpiEl.innerHTML = [
      { l: "💎⑧ 双核 Ultra 中频错峰 50/50", v: started ? `${cuEq.toFixed(0)} 元` : "100,000 元 (待启)", s: started ? `累计 ${fmtPct(cuCum)} · 回撤 ${(cuDd*100).toFixed(2)}%` : "19y +19.15% / -11.50% / 最长水下282天", c: started ? clsColor(cuCum) : "", bd: "#14b8a6" },
      { l: "⑧-ETF腿 M4-Ultra中频错峰", v: `${Number(aM4.equity).toFixed(0)} 元`, s: started ? `累计 ${fmtPct(aM4.cum_ret)} · 持仓 ${(aM4.positions||[]).length} 只` : "待下个交易日建仓（核周五+卫三五 · 6%防碎单）", c: started ? clsColor(aM4.cum_ret) : "", bd: "#0ea5e9" },
      { l: "⑧-股票腿 HS300-Ultra", v: `${Number(aHs.equity).toFixed(0)} 元`, s: started ? `累计 ${fmtPct(aHs.cum_ret)} · 持仓 ${(aHs.positions||[]).length} 只` : "待下个交易日建仓（Score/vol60 · 纯现金）", c: started ? clsColor(aHs.cum_ret) : "", bd: "#0284c7" },
      { l: "🛡️ 防守与门槛 (经消融去长债)", v: "短融511360 / 纯现金", s: "零长债久期风险 · 无1.41万单手门槛", c: "pos", bd: "#0d9488" },
      { l: "双腿实时配比 (60/40再平衡)", v: `${wM.toFixed(1)} / ${(100-wM).toFixed(1)}`, s: Math.abs(wM - 50) >= 10 ? "⚖️ 触发60/40预警" : (Math.abs(wM - 50) >= 5 ? "💡 接近60/40" : "🟢 处于舒适平衡区"), c: "", bd: "#a855f7" },
    ].map(k => `<div class="card" style="margin-bottom:0;border-top:3px solid ${k.bd};"><div class="kpi-label">${k.l}</div><div class="kpi-val ${k.c}" style="font-size:1.15rem">${k.v}</div><div class="kpi-sub">${k.s}</div></div>`).join("");
  }

  const sumEl = document.getElementById("u8-summary-box");
  if (sumEl) {
    sumEl.innerHTML = s8Live.signal_date
      ? `<b>最新信号日 ${s8Live.signal_date}</b> · ETF腿：${m4u.reason || "-"}<br/>股票腿：${hsu.reason || "-"}`
      : `<b>尚未经历首个交易日运行（预计下个交易日尾盘 14:44 BJT 自动建仓启动，各腿 100,000 元独立账本）</b>。下方全部回测数据均为严格因果 19 年验真结果（<code>reports/strategy8_ultra_19y.json</code>）。`;
  }

  const ftEl = document.getElementById("u8-freq-tradeoff-box");
  const vs7El = document.getElementById("u8-vs7-delta-table");
  const metAll = rep.metrics || {};
  const heAll = rep.holding_exp || {};
  const opsAll = rep.ops_8y || {};
  if (ftEl && metAll.combo7 && metAll.combo8_std && metAll.combo8_wf && heAll.combo7 && heAll.combo8_std && heAll.combo8_wf && opsAll.etf_leg && opsAll.stock_leg) {
    const m7 = metAll.combo7, ms = metAll.combo8_std, m8 = metAll.combo8_wf;
    const h7 = heAll.combo7["19y"], hs = heAll.combo8_std["19y"], h8 = heAll.combo8_wf["19y"];
    const e7 = opsAll.etf_leg.s7, es = opsAll.etf_leg.s8_std, e8 = opsAll.etf_leg.s8_wf;
    const sk7 = opsAll.stock_leg.s7, sk8 = opsAll.stock_leg.s8;
    const ds = (v, unit = "%", digits = 2) => `${v >= 0 ? "+" : ""}${Number(v).toFixed(digits)}${unit}`;
    ftEl.innerHTML = `<div style="padding:10px 12px;border-radius:10px;background:rgba(20,184,166,0.06);border:1px solid rgba(20,184,166,0.28);">
      <div style="font-size:0.84rem;font-weight:700;color:#5eead4;margin-bottom:8px;">⚡ 一眼看懂：多出的操作频率，到底换回了多少相对 ⑦ 的增额？（全部动态取自回测 JSON）</div>
      <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:10px;font-size:0.78rem;line-height:1.6;">
        <div style="background:rgba(15,23,42,0.55);border:1px solid var(--border);border-radius:8px;padding:9px 11px;">
          <div style="font-weight:700;color:#fcd34d;margin-bottom:4px;">⏱️ 付出的频率代价（⑧ 相对 ⑦）</div>
          <div>• ETF腿看盘：<b>${e7.check_days} → ${e8.check_days} 天/年</b>（${ds(e8.check_days - e7.check_days, "天", 1)}，多看周三）</div>
          <div>• ETF腿动仓：<b>${e7.trade_days} → ${e8.trade_days} 天/年</b>（${ds(e8.trade_days - e7.trade_days, "天", 1)}，<b>${(e8.trade_days / e7.trade_days).toFixed(2)}x</b>）</div>
          <div>• ETF年成交：<b>${e7.orders_yr} → ${e8.orders_yr} 笔/年</b>（${ds(e8.orders_yr - e7.orders_yr, "笔", 1)}，<b>${(e8.orders_yr / e7.orders_yr).toFixed(2)}x</b>）</div>
          <div>• 股票腿动仓：${sk7.trade_days} → ${sk8.trade_days} 天/年（几乎不变）</div>
          <div>• 双边总换手：<b>${e7.turnover_x}x → ${e8.turnover_x}x</b>（<span class="pos"><b>${ds(e8.turnover_x - e7.turnover_x, "x", 1)}，拆半不乱炒</b></span>）</div>
        </div>
        <div style="background:rgba(15,23,42,0.55);border:1px solid var(--border);border-radius:8px;padding:9px 11px;">
          <div style="font-weight:700;color:#86efac;margin-bottom:4px;">📈 换回的相对 ⑦ 总增额（全部 3 项升级）</div>
          <div>• 年化增额：19y <b class="pos">${ds(m8["19y"].cagr - m7["19y"].cagr, "%/年")}</b> · 8y <b class="pos">${ds(m8["8y"].cagr - m7["8y"].cagr, "%/年")}</b> · 12.5y <b class="pos">${ds(m8["12.5y"].cagr - m7["12.5y"].cagr, "%/年")}</b> · OOS <b class="pos">${ds(m8.OOS.cagr - m7.OOS.cagr, "%/年")}</b></div>
          <div>• 回撤改善：19y 浅 <b class="pos">${ds(m8["19y"].mdd - m7["19y"].mdd)}</b>（最差 <b class="pos">${ds(m8["19y"].worst_mdd - m7["19y"].worst_mdd)}</b>）· OOS 浅 <b class="pos">${ds(m8.OOS.mdd - m7.OOS.mdd)}</b></div>
          <div>• 最长水下：19y <b>${m7["19y"].max_uw} → ${m8["19y"].max_uw} 天</b>（<span class="pos"><b>少熬 ${m7["19y"].max_uw - m8["19y"].max_uw} 天</b></span>）</div>
          <div>• 深度浮亏：19y ≥8% <b>${h7.loss_gt8}% → ${h8.loss_gt8}%</b>（<span class="pos">${ds(h8.loss_gt8 - h7.loss_gt8)}</span>）· ≥10% <b>${h7.loss_gt10}% → ${h8.loss_gt10}%</b></div>
          <div>• 被套回本：若被套均回本 <b>${h7.trap_rec} → ${h8.trap_rec} 天</b>（<span class="pos">快 ${(h7.trap_rec - h8.trap_rec).toFixed(1)} 天</span>）</div>
        </div>
        <div style="background:rgba(15,23,42,0.55);border:1px solid var(--border);border-radius:8px;padding:9px 11px;">
          <div style="font-weight:700;color:#93c5fd;margin-bottom:4px;">🔬 拆账：纯「中频错峰」单独值多少？（⑧中频 vs ⑧仅周五）</div>
          <div style="color:#cbd5e1;">① 零增频（美金双核+评分/波动，仅周五）已赚到：19y ${ds(ms["19y"].cagr - m7["19y"].cagr, "%/年")} · 8y ${ds(ms["8y"].cagr - m7["8y"].cagr, "%/年")} · OOS ${ds(ms.OOS.cagr - m7.OOS.cagr, "%/年")} · ≥8% ${ds(hs.loss_gt8 - h7.loss_gt8)}，但最长水下 <b>${ms["19y"].max_uw} 天未降</b>。</div>
          <div style="margin-top:4px;">② <b>额外多看周三</b>（动仓 ${ds(e8.trade_days - es.trade_days, "天/年", 1)}、成交 ${ds(e8.orders_yr - es.orders_yr, "笔/年", 1)}、换手 <span class="pos">${ds(e8.turnover_x - es.turnover_x, "x", 1)}</span>）单独换回：</div>
          <div>• 19y 年化 <b class="pos">${ds(m8["19y"].cagr - ms["19y"].cagr, "%/年")}</b> · 12.5y <b class="pos">${ds(m8["12.5y"].cagr - ms["12.5y"].cagr, "%/年")}</b></div>
          <div>• 19y 最长水下 <b class="pos">猛砍 ${ms["19y"].max_uw - m8["19y"].max_uw} 天</b>（${ms["19y"].max_uw} → ${m8["19y"].max_uw}天）· 最差回撤浅 <b class="pos">${ds(m8["19y"].worst_mdd - ms["19y"].worst_mdd)}</b></div>
          <div>• OOS 回撤浅 <b class="pos">${ds(m8.OOS.mdd - ms.OOS.mdd)}</b> · ≥8%再降 <b class="pos">${ds(h8.loss_gt8 - hs.loss_gt8)}</b> · ≥10%腰斩（${hs.loss_gt10}%→${h8.loss_gt10}%）· 快回本 ${(hs.trap_rec - h8.trap_rec).toFixed(1)} 天</div>
        </div>
      </div>
    </div>`;
  }
  if (vs7El && metAll.combo7 && metAll.combo8_wf && heAll.combo7 && heAll.combo8_wf && opsAll.etf_leg) {
    const m7 = metAll.combo7, m8 = metAll.combo8_wf;
    const h7 = heAll.combo7["19y"], h8 = heAll.combo8_wf["19y"];
    const e7 = opsAll.etf_leg.s7, e8 = opsAll.etf_leg.s8_wf;
    const dSign = (v, unit = "%", digits = 2) => `${v >= 0 ? "+" : ""}${Number(v).toFixed(digits)}${unit}`;
    const vRows = [
      ["19年年化收益", `+${m7["19y"].cagr.toFixed(2)}%`, `+${m8["19y"].cagr.toFixed(2)}%`, dSign(m8["19y"].cagr - m7["19y"].cagr, "%/年"), "pos", "长跑每年多赚一点，复利滚雪球"],
      ["19年最大回撤 [最差相位]", `${m7["19y"].mdd.toFixed(2)}% [${m7["19y"].worst_mdd.toFixed(2)}%]`, `${m8["19y"].mdd.toFixed(2)}% [${m8["19y"].worst_mdd.toFixed(2)}%]`, `少跌 ${dSign(m8["19y"].mdd - m7["19y"].mdd)} [${dSign(m8["19y"].worst_mdd - m7["19y"].worst_mdd)}]`, "pos", "不管哪天入场，最惨跌幅都明显更浅"],
      ["19年最长水下（不创新高）", `${m7["19y"].max_uw}天`, `${m8["19y"].max_uw}天`, `少等 ${m7["19y"].max_uw - m8["19y"].max_uw} 天`, "pos", "解套快近 3 个月，拿得更住"],
      ["19年夏普 / 卡玛比率", `${m7["19y"].sharpe.toFixed(2)} / ${m7["19y"].calmar.toFixed(2)}`, `${m8["19y"].sharpe.toFixed(2)} / ${m8["19y"].calmar.toFixed(2)}`, `${dSign(m8["19y"].sharpe - m7["19y"].sharpe, "")} / ${dSign(m8["19y"].calmar - m7["19y"].calmar, "")}`, "pos", "每承受一份波动和回撤，赚得更多"],
      ["近8年 (2019–2026) 年化 / 回撤 / 夏普", `+${m7["8y"].cagr.toFixed(2)}% / ${m7["8y"].mdd.toFixed(2)}% / ${m7["8y"].sharpe.toFixed(2)}`, `+${m8["8y"].cagr.toFixed(2)}% / ${m8["8y"].mdd.toFixed(2)}% / ${m8["8y"].sharpe.toFixed(2)}`, `年化 ${dSign(m8["8y"].cagr - m7["8y"].cagr)} · 少跌 ${dSign(m8["8y"].mdd - m7["8y"].mdd)}`, "pos", "去掉长债后近8年年化/回撤/夏普三项全赢"],
      ["近12.5年 年化 / 回撤 / 最长水下", `+${m7["12.5y"].cagr.toFixed(2)}% / ${m7["12.5y"].mdd.toFixed(2)}% / ${m7["12.5y"].max_uw}天`, `+${m8["12.5y"].cagr.toFixed(2)}% / ${m8["12.5y"].mdd.toFixed(2)}% / ${m8["12.5y"].max_uw}天`, `少跌 ${dSign(m8["12.5y"].mdd - m7["12.5y"].mdd)} · 少等 ${m7["12.5y"].max_uw - m8["12.5y"].max_uw} 天`, "pos", `A股几轮牛熊里少跌超1个点、修复快${m7["12.5y"].t2r - m8["12.5y"].t2r}天（总被套快${m7["12.5y"].p2r - m8["12.5y"].p2r}天）且少熬${m7["12.5y"].max_uw - m8["12.5y"].max_uw}天`],
      ["样本外 OOS (2018–2026) 年化 / 回撤 / 夏普", `+${m7.OOS.cagr.toFixed(2)}% / ${m7.OOS.mdd.toFixed(2)}% / ${m7.OOS.sharpe.toFixed(2)}`, `+${m8.OOS.cagr.toFixed(2)}% / ${m8.OOS.mdd.toFixed(2)}% / ${m8.OOS.sharpe.toFixed(2)}`, `年化 ${dSign(m8.OOS.cagr - m7.OOS.cagr)} · 少跌 ${dSign(m8.OOS.mdd - m7.OOS.mdd)}`, "pos", "未调参的后半段样本外全面胜出"],
      ["19年任意日买入 1年胜率", `${h7.win_1y}%`, `${h8.win_1y}%`, dSign(h8.win_1y - h7.win_1y, "%", 1), "pos", "闭眼任意一天买满1年，赚钱概率更高"],
      ["19年平均最大浮亏", `${h7.mean_loss}%`, `${h8.mean_loss}%`, `浮亏浅 ${dSign(h8.mean_loss - h7.mean_loss)}`, "pos", "平常拿在手里的账面浮亏更温和"],
      ["19年 ≥8% 深套率 / ≥10% 极深套率", `${h7.loss_gt8}% / ${h7.loss_gt10}%`, `${h8.loss_gt8}% / ${h8.loss_gt10}%`, `≥8%降 ${dSign(h8.loss_gt8 - h7.loss_gt8)}`, "pos", "大亏超8%的概率直接砍掉近一半"],
      ["19年被套率(&gt;20天) / 若被套均回本", `${h7.trap_pct}% / ${h7.trap_rec}天`, `${h8.trap_pct}% / ${h8.trap_rec}天`, `少套 ${dSign(h8.trap_pct - h7.trap_pct, "%", 1)} · 快回本 ${(h7.trap_rec - h8.trap_rec).toFixed(1)}天`, "pos", "更不容易被套，套住了也更快爬出来"],
      ["ETF腿 看盘 / 动仓 / 笔数 / 换手", `${e7.check_days}天 / ${e7.trade_days}天 / ${e7.orders_yr}笔 / ${e7.turnover_x}x`, `${e8.check_days}天 / ${e8.trade_days}天 / ${e8.orders_yr}笔 / ${e8.turnover_x}x`, `多${(e8.orders_yr - e7.orders_yr).toFixed(1)}笔/年 · 换手${dSign(e8.turnover_x - e7.turnover_x, "x", 1)}`, "pos", "唯一代价是周三多看一次盘、拆半多下些单，佣金还略降"],
    ];
    vs7El.innerHTML = `<table style="font-size:0.8rem;"><thead><tr><th>关键指标</th><th class="num">🚀⑦ 双核Pro</th><th class="num">💎⑧ 中频错峰Ultra</th><th class="num">差值 Δ (⑧ vs ⑦)</th><th>一句话白话解读</th></tr></thead><tbody>` +
      vRows.map(([k, s7v, s8v, dv, dc, note]) => `<tr>
        <td><b>${k}</b></td>
        <td class="num" style="color:#cbd5e1;">${s7v}</td>
        <td class="num"><b>${s8v}</b></td>
        <td class="num ${dc}"><b>${dv}</b></td>
        <td style="font-size:0.76rem;color:#cbd5e1;">${note}</td>
      </tr>`).join("") + `</tbody></table>`;
  }

  renderUltra8LegsTables();

  renderU8LiveChart();
  renderU8MetricsTable();

  const expEl = document.getElementById("u8-exp-table");
  const he = rep.holding_exp || {};
  if (expEl && he.combo8_wf) {
    const er = [
      ["19年 (2008–2025)", "🚀⑦ 双核Pro (基线)", he.combo7["19y"], ""],
      ["19年 (2008–2025)", "⭐ ⑧-标准版 (仅周五)", he.combo8_std["19y"], ""],
      ["19年 (2008–2025)", "💎⑧ 中频错峰Ultra (主力)", he.combo8_wf["19y"], "background:rgba(20,184,166,0.12);font-weight:700;"],
      ["近9年 OOS (2018–2025)", "🚀⑦ 双核Pro (基线)", he.combo7.oos, ""],
      ["近9年 OOS (2018–2025)", "⭐ ⑧-标准版 (仅周五)", he.combo8_std.oos, ""],
      ["近9年 OOS (2018–2025)", "💎⑧ 中频错峰Ultra (主力)", he.combo8_wf.oos, "background:rgba(20,184,166,0.12);font-weight:700;"],
    ];
    expEl.innerHTML = `<table><thead><tr><th>窗口</th><th>方案</th><th class="num">1Y胜率</th><th class="num">均1Y收益</th><th class="num">均最大浮亏</th><th class="num">P10最差10%</th><th class="num">≥8%深套率</th><th class="num">≥10%极深套</th><th class="num">被套率(&gt;20d)</th><th class="num">若被套均回本</th></tr></thead><tbody>` +
      er.map(([w, nm, x, st]) => `<tr style="${st}"><td>${w}</td><td>${nm}</td><td class="num pos">${x.win_1y}%</td><td class="num">${x.mean_1y>=0?'+':''}${x.mean_1y}%</td><td class="num neg">${x.mean_loss}%</td><td class="num neg">${x.p10_loss}%</td><td class="num"><b>${x.loss_gt8}%</b></td><td class="num">${x.loss_gt10}%</td><td class="num">${x.trap_pct}%</td><td class="num"><b>${x.trap_rec}天</b></td></tr>`).join("") +
      `</tbody></table>`;
  }

  renderU8Chart();

  const opsEl = document.getElementById("u8-ops-table");
  const ops = rep.ops_8y || {};
  if (opsEl && ops.etf_leg) {
    const e = ops.etf_leg, sk = ops.stock_leg;
    opsEl.innerHTML = `<table><thead><tr><th>腿别 / 指标</th><th class="num">现行⑦</th><th class="num">⑧-标准(周五)</th><th class="num">💎⑧-中频错峰(6%阻)</th></tr></thead><tbody>
      <tr><td>ETF腿 需看盘天数/年</td><td class="num">${e.s7.check_days}天</td><td class="num">${e.s8_std.check_days}天</td><td class="num"><b>${e.s8_wf.check_days}天</b></td></tr>
      <tr><td>ETF腿 实际动仓天数/年</td><td class="num">${e.s7.trade_days}天</td><td class="num">${e.s8_std.trade_days}天</td><td class="num"><b>${e.s8_wf.trade_days}天</b></td></tr>
      <tr><td>ETF腿 平均调仓间隔</td><td class="num">${e.s7.avg_gap_td}交易日</td><td class="num">${e.s8_std.avg_gap_td}交易日</td><td class="num">${e.s8_wf.avg_gap_td}交易日</td></tr>
      <tr><td>ETF腿 年成交笔数</td><td class="num">${e.s7.orders_yr}笔</td><td class="num">${e.s8_std.orders_yr}笔</td><td class="num">${e.s8_wf.orders_yr}笔</td></tr>
      <tr style="background:rgba(20,184,166,0.09);"><td><b>ETF腿 双边总换手/年</b></td><td class="num">${e.s7.turnover_x}x</td><td class="num">${e.s8_std.turnover_x}x</td><td class="num"><b>${e.s8_wf.turnover_x}x (几乎不变!)</b></td></tr>
      <tr><td>股票腿 实际动仓天数/年</td><td class="num">${sk.s7.trade_days}天</td><td class="num">${sk.s8.trade_days}天</td><td class="num">${sk.s8.trade_days}天</td></tr>
      <tr><td>股票腿 选股池 / 防守</td><td class="num">HS300动态20 / 纯现金</td><td class="num">同⑥完全一致</td><td class="num">同⑥完全一致 (零新增标的)</td></tr>
    </tbody></table>`;
  }

  const stEl = document.getElementById("u8-stress-table");
  const sts = rep.stress_tests || [];
  if (stEl && sts.length) {
    stEl.innerHTML = `<table style="font-size:0.78rem;"><thead><tr><th>压测场景</th><th class="num">对照 / 旧版 19y (年化/MDD/Sh)</th><th class="num">💎⑧ 中频错峰 19y (年化/MDD/Sh)</th><th class="num">💎⑧ 中频错峰 OOS</th></tr></thead><tbody>` +
      sts.map(s => `<tr><td><b>${s.name}</b><div style="font-size:0.7rem;color:#94a3b8;">${s.note}</div></td><td class="num">${s.s7_19y}</td><td class="num pos"><b>${s.s8_19y}</b></td><td class="num">${s.s8_oos}</td></tr>`).join("") +
      `</tbody></table>`;
  }

  const yrEl = document.getElementById("u8-years-table");
  const an = rep.annual_19y || {};
  if (yrEl && an.combo8_wf) {
    const yrs = Object.keys(an.combo8_wf).sort();
    yrEl.innerHTML = `<table><thead><tr><th>年份</th><th class="num">🚀⑦ 收益 (年内MDD)</th><th class="num">💎⑧ 中频错峰收益 (年内MDD)</th><th class="num">收益差 (⑧−⑦)</th><th class="num">回撤改善</th></tr></thead><tbody>` +
      yrs.map(y => {
        const a7 = an.combo7[y], a8 = an.combo8_wf[y];
        const dr = a8.ret - a7.ret, dm = a8.mdd - a7.mdd;
        return `<tr><td><b>${y}</b></td>
          <td class="num ${clsColor(a7.ret)}">${a7.ret>=0?'+':''}${a7.ret.toFixed(2)}% <span style="color:#94a3b8;">(${a7.mdd.toFixed(2)}%)</span></td>
          <td class="num ${clsColor(a8.ret)}"><b>${a8.ret>=0?'+':''}${a8.ret.toFixed(2)}%</b> <span style="color:#94a3b8;">(${a8.mdd.toFixed(2)}%)</span></td>
          <td class="num ${dr>0.05?'pos':(dr<-0.05?'neg':'')}">${dr>=0?'+':''}${dr.toFixed(2)}%</td>
          <td class="num ${dm>0.05?'pos':(dm<-0.05?'neg':'')}">${dm>=0?'+':''}${dm.toFixed(2)}%</td>
        </tr>`;
      }).join("") + `</tbody></table>`;
  }
}

renderHeaderAndKpis();
renderEntryIdxLiveCard();
renderPaperSection();
renderUltra8Section();
renderUltra8LegsTables();
renderGuideSection();
renderEntryIdxSection();
renderAhSection();
renderHs300Section();
renderDividendSection();
renderAllWeatherSection();
(function() {
  const applyHash = () => {
    const h = (location.hash || "").replace("#", "");
    if (h) switchTab(h);
  };
  applyHash();
  window.addEventListener("hashchange", applyHash);
})();
</script>
</body>
</html>
"""
