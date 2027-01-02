"""Selective 16:17 / 20:43 BJT post-close & evening data-cache self-healing check (zero ledger mutations).

Fast-exit gate on normal days (~<1s, 0 HTTP calls, 0 commits, 0 emails):
  1. Non-trading day or afternoon run not recorded yet -> [SKIP_NON_TRADING_DAY]
  2. All checks pass (compare against _expected_latest_hist_date, NOT today_bjt!):
       - multi_state.json -> last_data_health.ok is True (or already evening_healed)
       - hs300_div_state.json -> reset_overdue is not True
       - Core caches fresh (ETF_UNIVERSE, us_IXIC w/ 3d holiday tol, AH20, HS300 20)
       - Not within 5 days before Jan/May semi-annual reset with stale constituents
     -> [HEALTHY_SKIP]

When triggered:
  - Backfills ONLY stale/missing/warned caches (holdings-first, 3-source failover).
  - Never modifies any trading ledger, positions, cash, or equity curves.
  - Updates ONLY multi_state.json -> last_data_health with evening_healed metadata.
  - Sends a concise SMTP receipt email (only when repair actually ran).
"""

from __future__ import annotations

import argparse
import html
import json
import os
import sys
import threading
import time
import traceback
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import etf_quant.ah_data_fetcher as ahf
import etf_quant.config as cfg
import etf_quant.data_fetcher as dfet
import etf_quant.data_health as dh
import etf_quant.hs300_div_fetcher as hsf
import etf_quant.hs300_div_model as hsm
from etf_quant.io_utils import atomic_write_json
from etf_quant.paper_trader import MULTI_STATE_PATH, send_error_alert, send_smtp_email

BJT = cfg.BJT


def _csv_last_date(path: Path) -> str:
    if not (path.exists() and path.stat().st_size > 20):
        return ""
    try:
        df = pd.read_csv(path, usecols=["date"])
        if df.empty:
            return ""
        return str(df["date"].iloc[-1])[:10]
    except Exception:
        return ""


def _constituents_age_days(today_dt: date) -> int:
    p = hsf.HS300_CONSTITUENTS_PATH
    if not p.exists():
        return 9999
    try:
        obj = json.loads(p.read_text(encoding="utf-8"))
        d_s = str(obj.get("updated_date") or "")[:10]
        if len(d_s) != 10:
            return 9999
        return (today_dt - datetime.strptime(d_s, "%Y-%m-%d").date()).days
    except Exception:
        return 9999


def _is_near_semi_annual_reset(today_dt: date, lookahead_days: int = 5) -> bool:
    for delta in range(0, lookahead_days + 1):
        d = today_dt + timedelta(days=delta)
        if d.month in (1, 5) and d.day <= 7:
            return True
    return False


def _collect_priority_codes(state: dict[str, Any]) -> dict[str, list[str]]:
    accts = state.get("accounts") or {}
    etf_prio: list[str] = []
    for sid in ("m1_daily", "m4_weekly", "s15_dividend", "m4_ultra_wf"):
        pos = (accts.get(sid) or {}).get("positions") or {}
        etf_prio.extend(str(c) for c in pos.keys())
    hs_ultra_pos = (accts.get("hs300_ultra") or {}).get("positions") or {}
    ah_prio = [str(c) for c in ((accts.get("ah_div20") or {}).get("positions") or {}).keys()]
    hs_prio = [str(c) for c in ((accts.get("hs300_div20") or {}).get("positions") or {}).keys()]
    hs_prio.extend(str(c) for c in hs_ultra_pos.keys())
    return {
        "etf": list(dict.fromkeys(etf_prio)),
        "ah": list(dict.fromkeys(ah_prio)),
        "hs": list(dict.fromkeys(hs_prio)),
    }


def inspect_evening_triggers(
    *,
    now_bjt: datetime | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Pure local disk inspection returning skip status and exact stale/warned targets."""
    now = now_bjt or datetime.now(BJT)
    today_dt = now.date()
    today_s = today_dt.strftime("%Y-%m-%d")
    yesterday_s = (today_dt - timedelta(days=1)).strftime("%Y-%m-%d")
    expected_hist = dfet._expected_latest_hist_date(now)

    if not MULTI_STATE_PATH.exists():
        return {"action": "SKIP_NO_STATE", "today_bjt": today_s, "expected_hist": expected_hist, "reasons": []}

    state = json.loads(MULTI_STATE_PATH.read_text(encoding="utf-8"))
    last_run_date = str(state.get("last_run_date") or "")[:10]
    is_delayed_overnight = (now.hour < 9) and (last_run_date == yesterday_s)
    if (not force) and (last_run_date != today_s) and (not is_delayed_overnight):
        return {
            "action": "SKIP_NON_TRADING_DAY",
            "today_bjt": today_s,
            "last_run_date": last_run_date,
            "expected_hist": expected_hist,
            "reasons": [f"last_run_date={last_run_date or 'none'} != today={today_s}"],
        }

    if is_delayed_overnight:
        eff_date_s = last_run_date
        eff_dt = datetime.strptime(eff_date_s, "%Y-%m-%d").date()
        expected_hist = dfet._expected_latest_hist_date(
            datetime(eff_dt.year, eff_dt.month, eff_dt.day, 21, 30, tzinfo=BJT)
        )
    else:
        eff_date_s = today_s
        eff_dt = today_dt

    # Post-holiday guard: prefer actual previous trading date recorded in multi_equity_curve.csv
    eq_hist_path = MULTI_STATE_PATH.parent / "multi_equity_curve.csv"
    if eq_hist_path.exists() and eq_hist_path.stat().st_size > 20:
        try:
            _eq_d = pd.read_csv(eq_hist_path, usecols=["date"])
            _uniq_d = sorted(d for d in _eq_d["date"].astype(str).str[:10].unique() if d < eff_date_s)
            if _uniq_d:
                expected_hist = _uniq_d[-1]
        except Exception:
            pass

    prev_health = state.get("last_data_health") or {}
    health_unhealthy = (
        (prev_health.get("ok") is False or int(prev_health.get("warn_count", 0) or 0) > 0)
        and (not bool(prev_health.get("evening_healed", False)))
    )
    issue_comps = {str(it.get("component") or "") for it in (prev_health.get("issues") or [])}

    reset_overdue = False
    if hsm.HS300_STATE_PATH.exists():
        try:
            hs_st = json.loads(hsm.HS300_STATE_PATH.read_text(encoding="utf-8"))
            reset_overdue = bool(hs_st.get("reset_overdue", False))
        except Exception:
            reset_overdue = False

    stale_etfs: list[str] = []
    for sp in cfg.ETF_UNIVERSE:
        ld = _csv_last_date(cfg.DATA_CACHE_DIR / f"{sp.code}.csv")
        if (not ld) or ld < expected_hist:
            stale_etfs.append(sp.code)

    ixic_last = _csv_last_date(cfg.DATA_CACHE_DIR / "us_IXIC.csv")
    ixic_stale = (not ixic_last) or dh.is_date_stale(ixic_last, expected_hist, max_lag_days=3)

    stale_csi_codes: list[str] = []
    for csi_code in ("H00922", "000922", "H00300"):
        ld = _csv_last_date(cfg.DATA_CACHE_DIR / f"csi_{csi_code}.csv")
        if (not ld) or ld < expected_hist:
            stale_csi_codes.append(csi_code)

    bond_last = _csv_last_date(ahf.AH_CACHE_DIR / "bond_yields.csv")
    bond_stale = (not bond_last) or dh.is_date_stale(bond_last, expected_hist, max_lag_days=3)

    stale_ah_kline: list[str] = []
    for sp in ahf.A_DIV_UNIVERSE:
        ld = _csv_last_date(ahf.AH_CACHE_DIR / f"kline_{sp.code}.csv")
        if (not ld) or ld < expected_hist:
            stale_ah_kline.append(sp.code)

    pool_specs, _, _ = hsf.load_active_pool_specs()
    stale_hs_kline: list[str] = []
    for sp in pool_specs:
        ld = _csv_last_date(hsf.HS300_DIV_CACHE_DIR / f"kline_{sp.code}.csv")
        if (not ld) or ld < expected_hist:
            stale_hs_kline.append(sp.code)

    cons_age = _constituents_age_days(eff_dt)
    reset_eve_const = _is_near_semi_annual_reset(eff_dt, lookahead_days=5) and cons_age > 14

    reasons: list[str] = []
    if health_unhealthy:
        reasons.append(f"白天数据健康异常({prev_health.get('summary_line') or 'ok=False'})")
    if reset_overdue:
        reasons.append("策略⑥ 半年换血逾期未完成(reset_overdue=True)")
    if stale_etfs:
        reasons.append(f"ETF缓存滞后({len(stale_etfs)}只)")
    if ixic_stale:
        reasons.append(f"us_IXIC滞后({ixic_last or '缺失'})")
    if stale_csi_codes:
        reasons.append(f"中证指数滞后({','.join(stale_csi_codes)})")
    if bond_stale:
        reasons.append(f"中债10Y滞后({bond_last or '缺失'})")
    if stale_ah_kline:
        reasons.append(f"策略④日K滞后({len(stale_ah_kline)}只)")
    if stale_hs_kline:
        reasons.append(f"策略⑥日K滞后({len(stale_hs_kline)}只)")
    if reset_eve_const:
        reasons.append(f"临近半年换血且成分股名单已{cons_age}天未更新")

    if force and not reasons:
        reasons.append("手动强制执行(--force)")

    if not reasons:
        return {
            "action": "HEALTHY_SKIP",
            "today_bjt": eff_date_s,
            "expected_hist": expected_hist,
            "reasons": [],
            "issue_comps": [],
            "stale_etfs": [],
            "ixic_stale": False,
            "stale_csi_codes": [],
            "bond_stale": False,
            "stale_ah_kline": [],
            "stale_hs_kline": [],
            "reset_overdue": False,
            "refresh_constituents": False,
        }

    refresh_const = reset_eve_const or reset_overdue or ("hs300_constituents" in issue_comps)
    return {
        "action": "BACKFILL",
        "today_bjt": eff_date_s,
        "expected_hist": expected_hist,
        "reasons": reasons,
        "issue_comps": sorted(issue_comps),
        "stale_etfs": stale_etfs,
        "ixic_stale": ixic_stale,
        "stale_csi_codes": stale_csi_codes,
        "bond_stale": bond_stale,
        "stale_ah_kline": stale_ah_kline,
        "stale_hs_kline": stale_hs_kline,
        "reset_overdue": reset_overdue,
        "refresh_constituents": refresh_const,
    }


def _build_receipt_email(
    today_s: str,
    plan: dict[str, Any],
    actions_done: list[str],
    health: dict[str, Any],
    now_hhmm: str = "",
) -> tuple[str, str, str]:
    ok_all = (
        bool(health.get("ok"))
        and int(health.get("warn_count", 0) or 0) == 0
        and (not bool(plan.get("reset_overdue")))
    )
    if ok_all:
        subject = f"[✅夜间数据自愈完成] {today_s} · 数据已全部补齐"
        badge_bg, badge_txt = "#16a34a", "已全部自愈恢复正常"
    else:
        subject = f"[⚠️夜间补齐仍有残留] {today_s} · 请留意"
        badge_bg, badge_txt = "#d97706", "已尽力补齐，仍有残留事项"

    reasons_txt = "；".join(plan.get("reasons") or [])
    done_lines = "\n".join(f"  - {x}" for x in actions_done) or "  - 核查完成（无新增落盘）"
    issue_lines = "\n".join(
        f"  - [{it.get('severity')}] {it.get('title')}: {it.get('detail')}"
        for it in (health.get("issues") or [])
    )
    when_lbl = f"{today_s} {now_hhmm} BJT" if now_hhmm else today_s
    text_body = (
        f"晚间数据自愈回执 ({when_lbl})\n"
        f"状态: {badge_txt}\n"
        f"触发原因: {reasons_txt}\n"
        f"执行动作:\n{done_lines}\n"
        + (f"残留提示:\n{issue_lines}\n" if issue_lines else "残留提示: 无\n")
        + "说明: 本次任务仅补齐 data/cache 缓存与更新数据健康状态，未修改任何交易账本或持仓。\n"
    )

    done_li = "".join(f"<li>{html.escape(x)}</li>" for x in actions_done) or "<li>核查完成（无新增落盘）</li>"
    issue_li = "".join(
        f"<li><b>[{html.escape(str(it.get('severity')))}]</b> {html.escape(str(it.get('title')))}: {html.escape(str(it.get('detail')))}</li>"
        for it in (health.get("issues") or [])
    )
    html_body = (
        f"<div style='font-family:-apple-system,Segoe UI,Microsoft YaHei,sans-serif;max-width:680px;color:#0f172a;'>"
        f"<h2 style='margin:0 0 8px 0;'>晚间数据自愈回执 · {html.escape(today_s)}</h2>"
        f"<div style='display:inline-block;padding:4px 10px;border-radius:999px;background:{badge_bg};color:#fff;font-size:12px;font-weight:700;'>{html.escape(badge_txt)}</div>"
        f"<p style='font-size:13px;color:#334155;'><b>触发原因：</b>{html.escape(reasons_txt)}</p>"
        f"<h3 style='font-size:14px;margin:12px 0 4px;'>执行动作</h3><ul style='font-size:13px;margin:0;padding-left:20px;'>{done_li}</ul>"
        + (f"<h3 style='font-size:14px;margin:12px 0 4px;color:#b45309;'>残留提示</h3><ul style='font-size:13px;margin:0;padding-left:20px;'>{issue_li}</ul>" if issue_li else "<p style='font-size:13px;color:#15803d;margin-top:12px;'><b>残留提示：</b>无（全部数据源健康）</p>")
        + "<p style='font-size:12px;color:#64748b;margin-top:14px;'>说明：仅补齐本地行情缓存与健康标记，未改动任何交易账本、持仓或资金曲线。</p></div>"
    )
    return subject, text_body, html_body


def run_evening_backfill(
    *,
    dry_run: bool = False,
    force: bool = False,
    send_email: bool = True,
    now_bjt: datetime | None = None,
    time_budget_sec: float = 360.0,
) -> dict[str, Any]:
    now = now_bjt or datetime.now(BJT)
    plan = inspect_evening_triggers(now_bjt=now, force=force)
    action = plan["action"]

    if action in ("SKIP_NO_STATE", "SKIP_NON_TRADING_DAY"):
        print(f"[{action}] {', '.join(plan.get('reasons') or [])} -> 零请求退出。")
        return {"status": action, "plan": plan, "email_sent": False}

    if action == "HEALTHY_SKIP":
        print(f"[HEALTHY_SKIP] 今日数据健康且无滞后缓存 (expected_hist={plan['expected_hist']})，零动作退出。")
        return {"status": "HEALTHY_SKIP", "plan": plan, "email_sent": False}

    print(f"[BACKFILL_TRIGGERED] 原因: {'；'.join(plan['reasons'])}")
    if dry_run:
        print(json.dumps(plan, ensure_ascii=False, indent=2))
        return {"status": "DRY_RUN", "plan": plan, "email_sent": False}

    state = json.loads(MULTI_STATE_PATH.read_text(encoding="utf-8"))
    prio = _collect_priority_codes(state)
    issue_comps = set(plan.get("issue_comps") or [])

    dh.reset_data_health()
    dfet.reset_etf_circuit_breakers()
    ahf.reset_circuit_breakers()
    hsf.reset_hs300_circuit_breakers()

    t0 = time.monotonic()
    budget_hit = [False]

    def _budget_ok() -> bool:
        if (time.monotonic() - t0) < time_budget_sec:
            return True
        if not budget_hit[0]:
            budget_hit[0] = True
            dh.record_data_issue(
                "WARN",
                "evening_budget",
                "夜间补齐触达时间预算",
                "已提前结束剩余低优先级项并保存已补齐缓存",
                urgent=False,
            )
        return False

    actions_done: list[str] = []

    # 1. Stale ETFs (held first)
    etf_targets = list(plan.get("stale_etfs") or [])
    if etf_targets and _budget_ok():
        etf_prio = set(prio["etf"])
        etf_targets.sort(key=lambda c: 0 if c in etf_prio else 1)
        ok_n = 0
        for code in etf_targets:
            if not _budget_ok():
                break
            try:
                df = dfet.fetch_etf_history(code, use_cache=True, is_held=(code in etf_prio))
                if not df.empty and str(df["date"].iloc[-1])[:10] >= plan["expected_hist"]:
                    ok_n += 1
            except Exception as exc:
                dh.record_data_issue("WARN", "etf_kline", "ETF 夜间补齐失败", f"{code}: {str(exc)[:100]}", item_key=code)
        actions_done.append(f"ETF日K补齐: {ok_n}/{len(etf_targets)}只")

    # 1b. ETF official NAV history (only when daytime warned etf_nav)
    if "etf_nav" in issue_comps and _budget_ok():
        nav_codes = sorted(set(cfg.QDII_CODES + cfg.NT_PROXY_CODES))
        ok_n = 0
        for code in nav_codes:
            if not _budget_ok():
                break
            try:
                sym = cfg.ETF_MAP[code].symbol
                ndf = dfet.fetch_fund_nav_history(sym, use_cache=True)
                if not ndf.empty and str(ndf["date"].iloc[-1])[:10] >= plan["expected_hist"]:
                    ok_n += 1
            except Exception as exc:
                dh.record_data_issue("WARN", "etf_nav", "ETF 净值夜间补齐失败", f"{code}: {str(exc)[:100]}", item_key=code)
        actions_done.append(f"ETF净值补齐: {ok_n}/{len(nav_codes)}只")

    # 2. us.IXIC
    if (plan.get("ixic_stale") or ("us_ixic" in issue_comps)) and _budget_ok():
        try:
            ix = dfet.fetch_nasdaq_index_history(use_cache=True)
            ld = str(ix["date"].iloc[-1])[:10] if not ix.empty else "空"
            actions_done.append(f"us.IXIC 校验/补齐完成 (最新 {ld})")
        except Exception as exc:
            dh.record_data_issue("WARN", "us_ixic", "us.IXIC 夜间补齐失败", str(exc)[:120])
            actions_done.append(f"us.IXIC 补齐失败: {str(exc)[:60]}")

    # 2b. CSI indices (H00922 / 000922 / H00300)
    csi_targets = list(plan.get("stale_csi_codes") or [])
    if ("csi_index" in issue_comps) and not csi_targets:
        csi_targets = ["H00922", "000922", "H00300"]
    if csi_targets and _budget_ok():
        from etf_quant.csi_dividend import _fetch_csi_index

        ok_n = 0
        for cc in csi_targets:
            if not _budget_ok():
                break
            try:
                cdf = _fetch_csi_index(cc, use_cache=True)
                if not cdf.empty and str(cdf["date"].iloc[-1])[:10] >= plan["expected_hist"]:
                    ok_n += 1
            except Exception as exc:
                dh.record_data_issue("WARN", "csi_index", "中证指数夜间补齐失败", f"{cc}: {str(exc)[:100]}", item_key=cc)
        actions_done.append(f"中证指数补齐: {ok_n}/{len(csi_targets)}个")

    # 2c. China 10Y bond yields
    if (plan.get("bond_stale") or ("bond_yields" in issue_comps)) and _budget_ok():
        try:
            bdf = ahf.fetch_bond_yields(use_cache=True)
            ld = str(bdf["date"].iloc[-1])[:10] if not bdf.empty else "空"
            actions_done.append(f"中债10Y收益率补齐完成 (最新 {ld})")
        except Exception as exc:
            dh.record_data_issue("WARN", "bond_yields", "10年期国债收益率夜间补齐失败", str(exc)[:120])
            actions_done.append(f"中债10Y补齐失败: {str(exc)[:60]}")

    # 3. Strategy 4 AH20 klines (held first) + warned div/fin
    ah_targets = list(plan.get("stale_ah_kline") or [])
    if ah_targets and _budget_ok():
        ah_prio = set(prio["ah"])
        ah_targets.sort(key=lambda c: 0 if c in ah_prio else 1)
        ok_n = 0
        for code in ah_targets:
            if not _budget_ok():
                break
            try:
                df = ahf.fetch_stock_kline(code, use_cache=True, is_held=(code in ah_prio))
                if not df.empty and str(df["date"].iloc[-1])[:10] >= plan["expected_hist"]:
                    ok_n += 1
            except Exception as exc:
                dh.record_data_issue("WARN", "ah_kline", "策略④ 个股日K线更新失败", f"{code}: {str(exc)[:100]}", item_key=code)
        actions_done.append(f"策略④日K补齐: {ok_n}/{len(ah_targets)}只")

    if ("ah_div" in issue_comps or "ah_fin" in issue_comps) and _budget_ok():
        ah_prio = set(prio["ah"])
        ordered_ah = sorted(ahf.A_DIV_UNIVERSE, key=lambda sp: 0 if sp.code in ah_prio else 1)
        for sp in ordered_ah:
            if not _budget_ok():
                break
            held_flag = sp.code in ah_prio
            if "ah_div" in issue_comps:
                ahf.fetch_a_dividends(sp.symbol, use_cache=True, is_held=held_flag)
            if "ah_fin" in issue_comps and _budget_ok():
                ahf.fetch_a_financials(sp.symbol, use_cache=True, is_held=held_flag)
        actions_done.append("策略④分红/财报校验补齐")

    # 4. Strategy 6 HS300 active 20 klines (held first) + warned div/fin
    pool_specs, _, _ = hsf.load_active_pool_specs()
    hs_targets = list(plan.get("stale_hs_kline") or [])
    if hs_targets and _budget_ok():
        hs_prio = set(prio["hs"])
        hs_targets.sort(key=lambda c: 0 if c in hs_prio else 1)
        ok_n = 0
        for code in hs_targets:
            if not _budget_ok():
                break
            try:
                df = hsf.fetch_hs300_kline(code, use_cache=True, is_held=(code in hs_prio))
                if not df.empty and str(df["date"].iloc[-1])[:10] >= plan["expected_hist"]:
                    ok_n += 1
            except Exception as exc:
                dh.record_data_issue("WARN", "hs300_kline", "策略⑥ 个股日K线更新失败", f"{code}: {str(exc)[:100]}", item_key=code)
        actions_done.append(f"策略⑥日K补齐: {ok_n}/{len(hs_targets)}只")

    if ("hs300_div" in issue_comps or "hs300_fin" in issue_comps) and _budget_ok():
        hs_prio = set(prio["hs"])
        ordered_hs = sorted(pool_specs, key=lambda sp: 0 if sp.code in hs_prio else 1)
        for sp in ordered_hs:
            if not _budget_ok():
                break
            bkt = hsf._stable_stagger_bucket(sp.symbol)
            held_flag = sp.code in hs_prio
            if "hs300_div" in issue_comps:
                hsf.fetch_hs300_dividends(sp.symbol, use_cache=True, stagger_bucket=bkt, is_held=held_flag)
            if "hs300_fin" in issue_comps and _budget_ok():
                hsf.fetch_hs300_financials(sp.symbol, use_cache=True, stagger_bucket=bkt, is_held=held_flag)
        actions_done.append("策略⑥分红/财报校验补齐")

    # 5. Constituents JSON only (keep repo << 25 MB)
    if plan.get("refresh_constituents") and _budget_ok():
        cons = hsf.fetch_hs300_constituents(use_cache=False)
        actions_done.append(f"沪深300成分股名单刷新: {len(cons)}只")

    if budget_hit[0]:
        actions_done.append(f"触达时间预算上限({time_budget_sec:.0f}s)，提前收尾")

    # 6. Note reset_overdue (actual pool reset waits for next 14:40 trading day so orders align with live close)
    if plan.get("reset_overdue"):
        dh.record_data_issue(
            "ERROR",
            "hs300_pool_reset",
            "策略⑥ 半年动态20池换血仍待完成",
            "已刷新成分股名单，实际换血将在下个交易日白天自动重试",
            urgent=True,
        )
        actions_done.append("半年换血仍待下个交易日白天重试（已预警）")

    health = dh.summarize_data_health()
    healed_ts = now.strftime("%Y-%m-%d %H:%M:%S")
    health_record = {
        **health,
        "evening_healed": (
            bool(health.get("ok"))
            and int(health.get("warn_count", 0) or 0) == 0
            and (not bool(plan.get("reset_overdue")))
        ),
        "healed_at_bjt": healed_ts,
        "healed_summary": "；".join(actions_done),
    }

    # ONLY update last_data_health; NEVER mutate accounts/positions/cash/trades/equity
    state["last_data_health"] = health_record
    atomic_write_json(MULTI_STATE_PATH, state, indent=2, ensure_ascii=False)

    email_sent = False
    if send_email:
        subj, text_b, html_b = _build_receipt_email(
            plan["today_bjt"],
            plan,
            actions_done,
            health_record,
            now_hhmm=now.strftime("%H:%M"),
        )
        email_sent = bool(send_smtp_email(subj, text_b, html_b))
        print(f"[EVENING_EMAIL] sent={email_sent} | subject={subj}")

    print(f"[BACKFILL_DONE] ok={health_record['ok']} | evening_healed={health_record['evening_healed']} | actions={health_record['healed_summary']}")
    return {
        "status": "BACKFILLED",
        "plan": plan,
        "actions_done": actions_done,
        "health": health_record,
        "email_sent": email_sent,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Selective 16:17 / 20:43 BJT cache backfill (zero ledger mutation).")
    parser.add_argument("--dry-run", action="store_true", help="Inspect triggers only without network or writes.")
    parser.add_argument("--force", action="store_true", help="Run inspection/backfill even if already healthy.")
    parser.add_argument("--no-email", action="store_true", help="Skip sending SMTP receipt email.")
    args = parser.parse_args()
    try:
        run_evening_backfill(dry_run=args.dry_run, force=args.force, send_email=(not args.no_email))
    except Exception:
        tb = traceback.format_exc()
        print(tb, file=sys.stderr)
        send_error_alert(tb, context="scripts/evening_backfill.py")
        raise


if __name__ == "__main__":
    main()
