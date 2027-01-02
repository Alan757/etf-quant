"""Compact responsive SMTP email builder for the 8-strategy dual-flagship system."""

from __future__ import annotations

import html
import os
from datetime import datetime
from typing import Any

import numpy as np

from etf_quant.config import BJT, INITIAL_PAPER_CAPITAL


def _fmt_pct_signed(v: float) -> str:
    return f"{v*100:+.2f}%"


def _pct_color(v: float) -> str:
    return "#dc2626" if v > 0 else ("#16a34a" if v < 0 else "#475569")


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
    from etf_quant.paper_trader import (
        BENCH_DISPLAY_ORDER,
        BENCH_SPECS,
        COMBO_SPEC,
        COMBO_ULTRA_SPEC,
        COMBO_V2_SPEC,
        STRATEGY_SPECS,
        _etf_name,
        compute_combo_balance,
        get_cron_pat_expiry,
        get_human_commit_inactivity,
    )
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
    _gh_repo = os.environ.get("GITHUB_REPOSITORY", "Alan757/etf-quant").strip() or "Alan757/etf-quant"
    _repo_url = f"https://github.com/{_gh_repo}"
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
            f"请花10秒打开 {_repo_url}/edit/main/README.md 末尾增删一个空行/空格并点 Commit changes"
            f"（仅点 Run workflow 可能无法重置60天计时；若已停用需先在 {_repo_url}/actions/workflows/daily_paper.yml 点 Enable workflow）。"
        )
    if pat_warn:
        pat_state = f"距到期仅剩 {pat_left} 天" if pat_left > 0 else (f"今日到期" if pat_left == 0 else f"已过期 {abs(pat_left)} 天")
        t_lines.append(
            f"🔑 cron-job.org GitHub Token 续期提醒: 到期日 {pat_exp}（{pat_state}）。"
            "请打开 https://github.com/settings/personal-access-tokens/new 新建 Fine-grained Token（仅勾选 Alan757/etf-quant，Actions: Read and write），"
            "前往 https://console.cron-job.org/jobs 替换 Header 中的 Authorization: Bearer ...，"
            f"并在 {_repo_url}/settings/variables/actions 更新 CRON_PAT_EXPIRE_DATE。"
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
        t_lines.append("  执行提示: 换股/风控变仓立即执行；仍在Top4的老持仓偏离目标<10%时不动(已同步至模拟盘)；小资金单只目标>=0.69手(1手<=1.45×目标金额)可凑1手，买不起则跳过并将零头补给其他持仓(单票<=40%)。")
        hs_fb = hs_live.get("mainboard_fallback") or {}
        if hs_fb.get("has_star_chinext_in_top4"):
            blk = "、".join(f"{b['name']}({b['symbol']}·{b['board']})" for b in (hs_fb.get("blocked_stocks") or []))
            t_lines.append(f"  ⚠️ 无双创板权限 · 纯主板替代 Top4 方案（当期含双创: {blk}）：")
            for a in (hs_fb.get("alt_top4") or []):
                aw = float(a["target_weight"])
                t_lines.append(f"    替代 #{a['rank']} {a['name']}({a['symbol']}) [{a['sector']}] {aw*100:.1f}% (10万 {aw*100000:,.0f} / 1万 {aw*10000:,.0f}) | 现价 {a['price']:.2f} | 股息 {a['dy_pct']:.2f}%")
            t_lines.append(f"  永久切换仅主板模式: {_repo_url}/settings/variables/actions 新增 HS300_EXCLUDE_STAR_CHINEXT = true")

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
                f'<td class="tnw" style="color:{act_col};font-weight:700;">{act_lbl}</td>'
                f'<td class="tnw">{html.escape(tr["name"])}({html.escape(tr["code"][2:])})</td>'
                f'<td class="tr">{tr["shares"]:,}</td>'
                f'<td class="tr">{tr["exec_price"]:.4f}</td>'
                f'<td class="tr">{tr["amount"]:,.2f}</td>'
                f'<td class="tref">{tr["amount"]/10:,.0f}</td>'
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
            f'<td class="trn" style="color:{_pct_color(si["daily_ret"])};">{_fmt_pct_signed(si["daily_ret"])}</td>'
            f'<td class="trn" style="color:{_pct_color(ex_nq)};">{_fmt_pct_signed(ex_nq)}</td>'
            f'<td class="trn" style="color:{_pct_color(ex_hs)};">{_fmt_pct_signed(ex_hs)}</td>'
            f'<td class="trn" style="color:#16a34a;">{si["dd"]*100:.2f}%</td>'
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
            f'<td class="tnw">{html.escape(blabel)}</td>'
            f'<td class="trn">{bm["equity"]:,.2f}</td>'
            f'<td class="trn" style="color:{_pct_color(bm["cum_ret"])};">{_fmt_pct_signed(bm["cum_ret"])}</td>'
            f'<td class="trn" style="color:{_pct_color(bm["daily_ret"])};">{_fmt_pct_signed(bm["daily_ret"])}</td>'
            f'<td class="trn">{ex_nq_txt}</td>'
            f'<td class="trn">{ex_hs_txt}</td>'
            f'<td class="trn">{bm["dd"]*100:.2f}%</td>'
            f'<td class="tcs">{html.escape(bhold)}</td>'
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
                    f'<td class="trb">{w*100:.1f}%</td>'
                    f'<td class="tr">{w*100000:,.0f} / {w*10000:,.0f}</td>'
                    f'<td class="tr">{s["price"]:.2f}</td>'
                    f'<td class="tr">{s["dy_pct"]:.2f}% ({s.get("dy_pct_rank_3y_pct",50)}%)</td>'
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
                f'<td class="trb">{w*100:.1f}%</td>'
                f'<td class="tr">{w*100000:,.0f} / {w*10000:,.0f}</td>'
                f'<td class="tr">{s["price"]:.2f}</td>'
                f'<td class="tr">{s["dy_pct"]:.2f}% ({s.get("dy_pct_rank_3y_pct",50)}%)</td>'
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
                f'<a href="{_repo_url}/settings/variables/actions" style="color:#1d4ed8;font-weight:700;text-decoration:underline;">GitHub Variables</a> 新增 <code>HS300_EXCLUDE_STAR_CHINEXT = true</code>（或在 Run workflow 勾选临时仅主板）。</div>'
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
        <div style="font-size:11px;color:#64748b;margin-top:5px;line-height:1.5;">执行提示：换股/风控变仓立即执行；仍在 Top4 的老持仓偏离目标 &lt;10% 时不动（已同步至模拟盘）；小资金单只目标 ≥0.69 手（1手≤1.45×目标金额）可凑 1 手，买不起则跳过并将零头补给其他持仓（单票 ≤40%）。</div>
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
            f'请花 10 秒点此 <a href="{_repo_url}/edit/main/README.md" target="_blank" rel="noopener noreferrer" style="{link_style}">直达编辑 README.md ↗</a>'
            f'（末尾增删一个空行/空格并点 <b>Commit changes</b>），即可可靠重置 60 天计时。'
            f'<span style="font-size:11.5px;display:block;margin-top:3px;">注：仅点 “Run workflow” 可能无法重置 60 天计时；若已被自动停用，需先在 <a href="{_repo_url}/actions/workflows/daily_paper.yml" target="_blank" rel="noopener noreferrer" style="{link_style}">Actions 页面 ↗</a> 点 “Enable workflow”。</span>'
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
            f'<span style="font-size:11.5px;display:block;margin-top:3px;">换完后，前往 <a href="{_repo_url}/settings/variables/actions" target="_blank" rel="noopener noreferrer" style="{link_style}">GitHub 仓库 Variables 页面 ↗</a> 更新 <code>CRON_PAT_EXPIRE_DATE</code>（格式 <code>YYYY-MM-DD</code>）即可重置提醒。</span>'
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
                f'<a href="{_repo_url}/actions/workflows/daily_paper.yml" style="color:#1d4ed8;font-weight:700;text-decoration:underline;">前往 Actions 手动 Run workflow 补跑换血 ↗</a>。'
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
  .tc {{ padding:5px 7px; border:1px solid #e2e8f0; }}
  .tr {{ padding:5px 7px; border:1px solid #e2e8f0; text-align:right; }}
  .trb {{ padding:5px 7px; border:1px solid #e2e8f0; text-align:right; font-weight:700; }}
  .tnw {{ padding:5px 7px; border:1px solid #e2e8f0; white-space:nowrap; }}
  .tref {{ padding:5px 7px; border:1px solid #e2e8f0; text-align:right; font-weight:700; background:#eff6ff; color:#1e3a8a; }}
  .th {{ padding:5px 7px; border:1px solid #cbd5e1; text-align:left; }}
  .thr {{ padding:5px 7px; border:1px solid #cbd5e1; text-align:right; }}
  .trn {{ padding:5px 7px; border:1px solid #e2e8f0; text-align:right; font-variant-numeric:tabular-nums; white-space:nowrap; }}
  .tcs {{ padding:5px 7px; border:1px solid #e2e8f0; font-size:11.5px; white-space:nowrap; }}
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
