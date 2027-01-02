"""Daily 14:44 BJT 8-strategy dual-flagship (7x100k + 3x 50/50 combos) live runner with unified SMTP alerts."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from etf_quant.ah_signal_model import AH_STATE_PATH
from etf_quant.config import BJT
from etf_quant.dashboard import generate_dashboard
from etf_quant.data_fetcher import fetch_realtime_quotes
from etf_quant.hs300_div_model import HS300_STATE_PATH, MODEL_DISPLAY_NAME as HS300_MODEL_NAME
from etf_quant.io_utils import atomic_write_json
from etf_quant.paper_trader import (
    BENCH_SPECS,
    COMBO_SPEC,
    COMBO_ULTRA_SPEC,
    COMBO_V2_SPEC,
    MULTI_DECISIONS_PATH,
    MULTI_EQUITY_PATH,
    MULTI_STATE_PATH,
    MULTI_TRADES_PATH,
    STRATEGY_SPECS,
    build_notification_email,
    compute_combo_balance,
    run_daily_paper_trade,
    send_error_alert,
    send_smtp_email,
    send_trade_notification,
)


def _is_today_trading_day() -> tuple[bool, str]:
    """Fast check before waiting: non-trading days/holidays return quote_date != today_bjt."""
    today_bjt = datetime.now(BJT).strftime("%Y-%m-%d")
    try:
        q = fetch_realtime_quotes(["sh510300"])
        qd = str(q.get("sh510300", {}).get("quote_date", ""))
        return (qd == today_bjt), qd
    except Exception as exc:
        # Don't bail early on transient early probe failure; main run will handle retries/fallback
        print(f"Warning: Holiday pre-check probe failed ({exc}); proceeding to wait loop.")
        return True, today_bjt


def _wait_until_bjt(target_hhmm: str) -> None:
    """Sleep in short intervals until target Beijing time HH:MM on the current day."""
    hh, mm = map(int, target_hhmm.split(":"))
    now = datetime.now(BJT)
    target_dt = now.replace(hour=hh, minute=mm, second=0, microsecond=0)
    if now >= target_dt:
        return
    wait_sec = (target_dt - now).total_seconds()
    if wait_sec > 3600:
        print(f"Wait duration {wait_sec:.0f}s exceeds 1h; running immediately.")
        return
    print(f"Started early at {now.strftime('%H:%M:%S')} BJT; waiting until {target_hhmm}:00 BJT ({wait_sec:.0f}s)...")
    while True:
        now = datetime.now(BJT)
        rem = (target_dt - now).total_seconds()
        if rem <= 0:
            break
        time.sleep(min(15.0, rem))


def _build_replay_result_for_test() -> dict:
    """Reconstruct latest persisted trading day into a notification payload (read-only)."""
    state = json.loads(MULTI_STATE_PATH.read_text(encoding="utf-8"))
    dec_df = pd.read_csv(MULTI_DECISIONS_PATH).fillna("")
    tr_df = pd.read_csv(MULTI_TRADES_PATH).fillna("") if MULTI_TRADES_PATH.exists() else pd.DataFrame()
    eq_df = pd.read_csv(MULTI_EQUITY_PATH).fillna(0)
    last_date = str(dec_df["date"].iloc[-1])
    d_sub = dec_df[dec_df["date"] == last_date]
    t_sub = tr_df[tr_df["date"] == last_date] if not tr_df.empty else pd.DataFrame()
    eq_last = eq_df.iloc[-1].to_dict()

    smap = {}
    all_trades = []
    for sid, sname in STRATEGY_SPECS:
        row_df = d_sub[d_sub["strategy"] == sid]
        if row_df.empty:
            continue
        r = row_df.iloc[-1].to_dict()
        ts = t_sub[t_sub["strategy"] == sid].to_dict(orient="records") if not t_sub.empty else []
        all_trades.extend(ts)
        smap[sid] = {
            "id": sid,
            "name": sname,
            "equity": float(r["equity"]),
            "cum_ret": float(r["cum_ret"]),
            "daily_ret": float(r.get("daily_ret", 0.0) or 0.0),
            "dd": float(eq_last.get(f"{sid}_dd", 0.0) or 0.0),
            "regime": str(r["regime"]),
            "before_holding": str(r.get("before_holding", "100% 现金")),
            "before_detail": str(r.get("before_holding", "100% 现金")),
            "target_holding": str(r["target_holding"]),
            "actual_holding": str(r["actual_holding"]),
            "actual_detail": str(r["actual_holding"]),
            "trades": ts,
            "trades_count": len(ts),
            "skipped_limits": [s.strip() for s in str(r.get("skipped_limits", "")).split(";") if s.strip()],
            "reason": str(r["reason"]),
        }

    bmap = {}
    for bkey, _, _ in BENCH_SPECS + [("bench_ixic", "", "")]:
        bmap[bkey] = {
            "equity": float(eq_last.get(bkey, 100000.0)),
            "cum_ret": float(eq_last.get(f"{bkey}_cum_ret", 0.0)),
            "daily_ret": float(eq_last.get(f"{bkey}_daily_ret", 0.0)),
            "dd": float(eq_last.get(f"{bkey}_dd", 0.0)),
        }

    combo_summary = {
        "id": COMBO_SPEC[0],
        "name": COMBO_SPEC[1],
        "formula": COMBO_SPEC[2],
        "equity": float(eq_last.get("combo_m4_ah_equity", 100000.0) or 100000.0),
        "cum_ret": float(eq_last.get("combo_m4_ah_cum_ret", 0.0) or 0.0),
        "daily_ret": float(eq_last.get("combo_m4_ah_daily_ret", 0.0) or 0.0),
        "dd": float(eq_last.get("combo_m4_ah_dd", 0.0) or 0.0),
    }
    combo_v2_summary = {
        "id": COMBO_V2_SPEC[0],
        "name": COMBO_V2_SPEC[1],
        "formula": COMBO_V2_SPEC[2],
        "equity": float(eq_last.get("combo_m4_hs300_equity", 100000.0) or 100000.0),
        "cum_ret": float(eq_last.get("combo_m4_hs300_cum_ret", 0.0) or 0.0),
        "daily_ret": float(eq_last.get("combo_m4_hs300_daily_ret", 0.0) or 0.0),
        "dd": float(eq_last.get("combo_m4_hs300_dd", 0.0) or 0.0),
    }
    combo_ultra_summary = {
        "id": COMBO_ULTRA_SPEC[0],
        "name": COMBO_ULTRA_SPEC[1],
        "formula": COMBO_ULTRA_SPEC[2],
        "equity": float(eq_last.get("combo_ultra_equity", 100000.0) or 100000.0),
        "cum_ret": float(eq_last.get("combo_ultra_cum_ret", 0.0) or 0.0),
        "daily_ret": float(eq_last.get("combo_ultra_daily_ret", 0.0) or 0.0),
        "dd": float(eq_last.get("combo_ultra_dd", 0.0) or 0.0),
    }

    hs_replay = _load_hs300_replay_for_test()
    entry_idx_replay = None
    try:
        from etf_quant.entry_index import update_and_evaluate_entry_index

        entry_idx_replay = update_and_evaluate_entry_index(
            trade_date=last_date,
            eq_df=eq_df,
            hs_live=(hs_replay or {}).get("live"),
            persist=False,
        )
    except Exception as exc:
        print(f"Warning: failed to load Strategy 7 entry index replay: {exc}")

    s8_replay = None
    try:
        from etf_quant.strategy8_ultra import load_strategy8_state

        s8_st = load_strategy8_state()
        if s8_st:
            s8_replay = {
                "status": str(s8_st.get("status", "EXECUTED")),
                "signal_date": str(s8_st.get("signal_date", last_date)),
                "live": {
                    "m4_ultra": s8_st.get("m4_ultra") or {},
                    "hs300_ultra": s8_st.get("hs300_ultra") or {},
                },
            }
    except Exception as exc:
        print(f"Warning: failed to load Strategy 8 replay state: {exc}")

    # Inject virtual-leg combo balances so --test-email mirrors actual 50/50 drift
    c5_st = state.get("combo_state") or {}
    if c5_st:
        combo_summary["balance"] = compute_combo_balance(float(c5_st.get("leg_m4", 50000.0)), float(c5_st.get("leg_ah", 50000.0)))
    c7_st = state.get("combo_v2_state") or {}
    if c7_st:
        combo_v2_summary["balance"] = compute_combo_balance(float(c7_st.get("leg_m4", 50000.0)), float(c7_st.get("leg_hs300", 50000.0)), light_label="⑥ 沪深300高股息 Top4(Pro)")
    c8_st = state.get("combo_ultra_state") or {}
    if c8_st:
        combo_ultra_summary["balance"] = compute_combo_balance(
            float(c8_st.get("leg_m4", 50000.0)),
            float(c8_st.get("leg_hs300", 50000.0)),
            m4_label="⑧-ETF腿 M4-Ultra中频错峰",
            light_label="⑧-股票腿 HS300-Ultra",
        )

    return {
        "status": "EXECUTED",
        "trade_date": last_date,
        "time_bjt": state.get("updated_at_bjt", datetime.now(BJT).strftime("%Y-%m-%d %H:%M:%S")),
        "is_delayed": False,
        "quote_source": state.get("last_quote_source", "tencent"),
        "executed_trades": all_trades,
        "summary_by_strat": smap,
        "combo_summary": combo_summary,
        "combo_v2_summary": combo_v2_summary,
        "combo_ultra_summary": combo_ultra_summary,
        "strategy8_result": s8_replay,
        "bench_summary": bmap,
        "prem_513100": float(d_sub["prem_513100"].iloc[0]),
        "prem_513500": float(d_sub["prem_513500"].iloc[0]),
        "prem_spread": float(d_sub["prem_spread"].iloc[0]),
        "entry_index": entry_idx_replay,
        "data_health": state.get("last_data_health")
        or {
            "ok": True,
            "urgent_send": False,
            "urgent_count": 0,
            "warn_count": 0,
            "issues": [],
            "summary_line": "全部数据源更新正常",
        },
    }


def _load_ah_replay_for_test() -> dict | None:
    """Read-only loader of latest persisted AH monthly state for --test-email preview."""
    if not AH_STATE_PATH.exists():
        return None
    try:
        st = json.loads(AH_STATE_PATH.read_text(encoding="utf-8"))
        sigs = st.get("signals") or []
        top_holds = [s for s in sigs if float(s.get("target_weight", 0.0)) >= 0.01]
        return {
            "status": "EXECUTED",
            "signal_date": st.get("last_signal_date", ""),
            "live": {
                "model_name": st.get("model_name", "V5 + 鳄鱼两精华 · Top4/Cap2 + 双护盾(广度+急杀熔断 · 20交易日)"),
                "signal_date": st.get("last_signal_date", ""),
                "generated_at_bjt": st.get("updated_at_bjt", ""),
                "last_rebal_date": st.get("last_rebal_date", ""),
                "days_to_next_rebal": st.get("days_to_next_rebal", 0),
                "breadth_pct": st.get("breadth_pct", 100.0),
                "breadth_above_count": st.get("breadth_above_count", 20),
                "shield_active": bool(st.get("shield_active", False)),
                "pool_dvol20_pct": float(st.get("pool_dvol20_pct", 0.0)),
                "dvol_breaker_active": bool(st.get("dvol_breaker_active", False)),
                "target_equity_exposure": float(st.get("target_equity_exposure", 1.0)),
                "exclude_star_chinext": bool(st.get("exclude_star_chinext", False)),
                "mainboard_fallback": st.get("mainboard_fallback") or {"has_star_chinext_in_top4": False, "blocked_stocks": [], "alt_top4": []},
                "macro": st.get("macro") or {},
                "signals": sigs,
            },
            "events": {
                "is_init": False,
                "should_email": False,
                "triggered": [],
                "top4": top_holds,
                "top6": top_holds,
            },
        }
    except Exception as exc:
        print(f"Warning: failed to load AH replay state: {exc}")
        return None


def _load_hs300_replay_for_test() -> dict | None:
    """Read-only loader of latest persisted HS300-Pro state for --test-email preview."""
    if not HS300_STATE_PATH.exists():
        return None
    try:
        st = json.loads(HS300_STATE_PATH.read_text(encoding="utf-8"))
        sigs = st.get("signals") or []
        top_holds = [s for s in sigs if float(s.get("target_weight", 0.0)) >= 0.01]
        return {
            "status": "EXECUTED",
            "signal_date": st.get("last_signal_date", ""),
            "live": {
                "model_name": st.get("model_name", HS300_MODEL_NAME),
                "signal_date": st.get("last_signal_date", ""),
                "generated_at_bjt": st.get("updated_at_bjt", ""),
                "pool_reset_tag": st.get("pool_reset_tag", "2026-05"),
                "last_rebal_date": st.get("last_rebal_date", ""),
                "days_to_next_rebal": st.get("days_to_next_rebal", 0),
                "dd_250_pct": float(st.get("dd_250_pct", 0.0)),
                "dd_brake_active": bool(st.get("dd_brake_active", False)),
                "pool_dvol20_pct": float(st.get("pool_dvol20_pct", 0.0)),
                "dvol_breaker_active": bool(st.get("dvol_breaker_active", False)),
                "target_equity_exposure": float(st.get("target_equity_exposure", 1.0)),
                "exclude_star_chinext": bool(st.get("exclude_star_chinext", False)),
                "mainboard_fallback": st.get("mainboard_fallback") or {"has_star_chinext_in_top4": False, "blocked_stocks": [], "alt_top4": []},
                "macro": st.get("macro") or {},
                "signals": sigs,
            },
            "events": {
                "is_init": False,
                "should_email": False,
                "triggered": [],
                "top4": top_holds,
            },
        }
    except Exception as exc:
        print(f"Warning: failed to load HS300-Pro replay state: {exc}")
        return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Run daily 8-strategy dual-flagship (7x100k + 3x 50/50 combos) tail-session paper trading.")
    parser.add_argument("--wait-until", type=str, default="", help="Beijing time HH:MM (e.g. 14:45) to wait for.")
    parser.add_argument("--force", action="store_true", help="Force execution even if today != quote date.")
    parser.add_argument("--reset", action="store_true", help="Reset ledgers to 100,000 RMB/strategy before running.")
    parser.add_argument("--test-email", action="store_true", help="Build test email from latest ledger without modifying records.")
    parser.add_argument("--simulate-delayed", action="store_true", help="With --test-email, preview the post-15:00 delayed banner.")
    parser.add_argument("--preview-html", type=str, default="", help="Optional path to save rendered email HTML preview.")
    parser.add_argument("--defer-email", type=str, default="", help="Save rendered notification email JSON here instead of sending immediately (for push-before-email workflows).")
    parser.add_argument("--send-deferred-email", type=str, default="", help="Send a previously deferred email JSON saved by --defer-email.")
    parser.add_argument("--exclude-star-chinext", action="store_true", help="Strategy 6 mainboard-only mode (skip ChiNext/STAR 300/301/688/689 at Top4 layer).")
    args = parser.parse_args()

    if args.exclude_star_chinext:
        os.environ["HS300_EXCLUDE_STAR_CHINEXT"] = "true"

    if args.send_deferred_email:
        dp = Path(args.send_deferred_email)
        if not dp.exists():
            print(f"[DEFERRED_EMAIL] No pending email file at {dp}; skipping.")
            return
        payload = json.loads(dp.read_text(encoding="utf-8"))
        if not payload.get("should_send"):
            print(f"[DEFERRED_EMAIL] Skipped (reason={payload.get('reason', 'none')}).")
            return
        ok = send_smtp_email(payload["subject"], payload["text_body"], payload["html_body"])
        print(f"[DEFERRED_EMAIL] sent={ok} | subject={payload['subject']}")
        return

    if args.test_email:
        replay = _build_replay_result_for_test()
        ah_replay = _load_ah_replay_for_test()
        hs_replay = _load_hs300_replay_for_test()
        subject, text_b, html_b = build_notification_email(
            replay,
            is_delayed=args.simulate_delayed,
            is_heartbeat=True,
            ah_result=ah_replay,
            hs300_result=hs_replay,
            combo_balance=(replay.get("combo_summary") or {}).get("balance"),
            combo_v2_balance=(replay.get("combo_v2_summary") or {}).get("balance"),
            combo_ultra_balance=(replay.get("combo_ultra_summary") or {}).get("balance"),
        )
        print(f"TEST SUBJECT: {subject}")
        if args.preview_html:
            p = Path(args.preview_html)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(html_b, encoding="utf-8")
            print(f"Saved email HTML preview: {p} ({p.stat().st_size} bytes)")
        sent = send_smtp_email(subject, text_b, html_b)
        print(f"SMTP sent: {sent}")
        return

    try:
        # Unconditional pre-network fast-exit when today's ledger is already recorded (protects 14:52/15:24 fallback crons)
        if not args.force and not args.reset:
            today_bjt = datetime.now(BJT).strftime("%Y-%m-%d")
            if MULTI_STATE_PATH.exists():
                try:
                    st_chk = json.loads(MULTI_STATE_PATH.read_text(encoding="utf-8"))
                    if st_chk.get("last_run_date") == today_bjt:
                        print(f"[SKIPPED_ALREADY_RECORDED] 今日 ({today_bjt}) 已完成模拟盘记账，预检快速退出（零网络请求）。")
                        if args.defer_email:
                            atomic_write_json(Path(args.defer_email), {"should_send": False, "reason": "already_recorded"})
                        return
                except Exception:
                    pass
            if args.wait_until:
                is_td, qd = _is_today_trading_day()
                if not is_td:
                    print(f"[SKIPPED_NON_TRADING_DAY] 法定节假日/非交易日快速退出 (北京日期={today_bjt}, 最新行情={qd})")
                    return
                _wait_until_bjt(args.wait_until)

        res = run_daily_paper_trade(force=args.force, reset=args.reset)
        status = res["status"]
        print(f"[{status}] {res.get('message', '')}")

        if status == "EXECUTED":
            print(
                f"Date={res['trade_date']} | Source={res.get('quote_source')} | Delayed={res.get('is_delayed')} | "
                f"Prem513100={res['prem_513100']:.2f}% | Prem513500={res['prem_513500']:.2f}% "
                f"(spread={res['prem_spread']:+.2f}%) | TotalTrades={len(res['executed_trades'])}"
            )
            for sid, sinfo in res["summary_by_strat"].items():
                print(
                    f"  [{sid:12s}] {sinfo['name']}: Equity={sinfo['equity']:10.2f} "
                    f"({sinfo['cum_ret']*100:+6.2f}%) | Before={sinfo['before_holding']} -> After={sinfo['actual_holding']} | Trades={sinfo['trades_count']}"
                )
            for t in res["executed_trades"]:
                print(
                    f"    -> [{t['strategy']}] {t['action']} {t['name']}({t['code']}) "
                    f"{t['shares']}股 @ {t['exec_price']:.4f} (金额={t['amount']:.2f}, 佣金={t['commission']:.2f}, 已实现={t['realized_pnl']:+.2f})"
                )
            eq = res["equity_row"]
            print(
                "  Benchmarks (100k base): "
                f"513100={eq['bench_513100']:.2f} | IXIC={eq['bench_ixic']:.2f} | "
                f"510300={eq['bench_510300']:.2f} | 515180={eq['bench_515180']:.2f} | 513500={eq['bench_513500']:.2f}"
            )

        ah_res = res.get("ah_result")
        if ah_res:
            print(
                f"[AH:{ah_res['status']}] date={ah_res.get('signal_date', '')} | "
                f"triggered={ah_res.get('triggered_count', 0)}"
            )
        hs_res = res.get("hs300_result")
        if hs_res:
            print(
                f"[HS300-Pro:{hs_res['status']}] date={hs_res.get('signal_date', '')} | "
                f"triggered={hs_res.get('triggered_count', 0)}"
            )
        dh = res.get("data_health")
        if dh:
            print(
                f"[DATA_HEALTH] ok={dh.get('ok')} | urgent={dh.get('urgent_count', 0)} | "
                f"warn={dh.get('warn_count', 0)} | {dh.get('summary_line', '')}"
            )

        if status == "EXECUTED":
            dash_path = generate_dashboard(entry_index=res.get("entry_index"))
            print(f"Dashboard updated: {dash_path}")

            if args.defer_email:
                captured_mail: dict[str, str] = {}
                import unittest.mock as _mock
                with _mock.patch("etf_quant.paper_trader.send_smtp_email", side_effect=lambda s, t, h: (captured_mail.update(subject=s, text_body=t, html_body=h) or True)):
                    notify_res = send_trade_notification(res, ah_result=ah_res, hs300_result=hs_res)
                if captured_mail:
                    atomic_write_json(
                        Path(args.defer_email),
                        {"should_send": True, **captured_mail},
                    )
                    print(f"[DEFERRED_EMAIL] Saved pending email to {args.defer_email} (subject={captured_mail['subject']})")
                else:
                    atomic_write_json(
                        Path(args.defer_email),
                        {"should_send": False, "reason": notify_res.get("reason", "skipped")},
                    )
                    print(f"[DEFERRED_EMAIL] No email needed ({notify_res.get('reason')}).")
            else:
                notify_res = send_trade_notification(res, ah_result=ah_res, hs300_result=hs_res)
                print(f"Notification status: {notify_res}")
    except Exception:
        tb = traceback.format_exc()
        print(tb, file=sys.stderr)
        send_error_alert(tb, context="scripts/run_daily_paper.py")
        raise


if __name__ == "__main__":
    main()
