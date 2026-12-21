"""Standalone runner for A-share High-Dividend 20-Leader Monthly Model (V5 + 鳄鱼两精华 · 20交易日).

Usage:
  python scripts/run_ah_signals.py                  # Daily run (idempotent; emails ONLY on rotation, overheated trim, or trap)
  python scripts/run_ah_signals.py --validate       # Refresh 5-layer anti-overfitting validation report too
  python scripts/run_ah_signals.py --test-email     # Send standalone SMTP test email without touching state
  python scripts/run_ah_signals.py --dry-run        # Evaluate & render local preview without sending email or writing state
"""

from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from etf_quant.ah_signal_model import (
    AH_STATE_PATH,
    AH_VALIDATION_JSON_PATH,
    build_ah_signal_email,
    detect_signal_events,
    evaluate_live_ah_signals,
    generate_ah_signals_html,
    run_ah_signal_cycle,
    run_validation_suite,
)
from etf_quant.paper_trader import send_error_alert


def _print_summary(live: dict) -> None:
    macro = live["macro"]
    print(
        f"Date={live['signal_date']} | CN10Y={macro['cn10y']:.2f}% | "
        f"Last Rebal={live['last_rebal_date']} (next monthly in {live['days_to_next_rebal']} trading days)"
    )
    print("  --- A股高股息 20 龙头排位 (V5+鳄鱼两精华 · 月度20日 · Top6/缓冲Top9/单行业≤2只) ---")
    for s in live["signals"]:
        print(
            f"  #{s['rank']:2d} {s['name']:6s}({s['symbol']}) [{s['sector']:4s}] "
            f"px={s['price']:6.2f} ({s['chg_pct']:+5.2f}%) | {s['tier_cn']:12s} | "
            f"Wt={s['target_weight']*100:4.1f}% | DY={s['dy_pct']:.2f}%(分位{s.get('dy_pct_rank_3y_pct',50):2d}%) | "
            f"90d={s.get('ret90_pct',0.0):+5.1f}% | Score={s['pool_score']:.3f} ({s['p_value_pct']:2d}/{s['p_qual_pct']:2d}/{s['p_trend_pct']:2d})"
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run refined anti-overfitting A-share High-Dividend 20-Leader selection model (V5)."
    )
    parser.add_argument("--force", action="store_true", help="Re-evaluate and update state even if signal_date unchanged.")
    parser.add_argument("--force-email", action="store_true", help="Send separate email even if no new signal transitioned.")
    parser.add_argument("--test-email", action="store_true", help="Send standalone test email without modifying state.")
    parser.add_argument("--dry-run", action="store_true", help="Evaluate locally without modifying state or sending SMTP email.")
    parser.add_argument("--validate", action="store_true", help="Re-run full 5-layer anti-overfitting validation.")
    parser.add_argument("--no-cache", action="store_true", help="Force refresh remote market data caches.")
    parser.add_argument("--preview-html", type=str, default="", help="Optional path to save rendered signal email HTML preview.")
    args = parser.parse_args()

    try:
        if args.dry_run:
            prev_state = json.loads(AH_STATE_PATH.read_text(encoding="utf-8")) if AH_STATE_PATH.exists() else None
            live = evaluate_live_ah_signals(use_cache=not args.no_cache)
            val = run_validation_suite(use_cache=True) if (args.validate or not AH_VALIDATION_JSON_PATH.exists()) else None
            dash = generate_ah_signals_html(live, validation=val)
            events = detect_signal_events(live, prev_state)
            subject, _, html_b = build_ah_signal_email(live, events, is_test=True)
            if args.preview_html:
                p = Path(args.preview_html)
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(html_b, encoding="utf-8")
                print(f"Saved email preview: {p} ({p.stat().st_size} bytes)")
            print(f"[DRY_RUN] would_email={events['should_email']} | triggered={len(events['triggered'])}")
            print(f"Preview Subject: {subject}")
            print(f"Dashboard HTML: {dash}")
            _print_summary(live)
            return

        res = run_ah_signal_cycle(
            force=args.force,
            force_email=args.force_email,
            test_email=args.test_email,
            preview_html=args.preview_html,
            run_validation=args.validate,
            use_cache=not args.no_cache,
        )
        print(
            f"[{res['status']}] date={res['signal_date']} | "
            f"email_sent={res.get('email_sent')} | dashboard={res.get('dashboard')}"
        )
        if res.get("subject"):
            print(f"Email Subject: {res['subject']}")
        _print_summary(res["live"])
    except Exception:
        tb = traceback.format_exc()
        print(tb, file=sys.stderr)
        if not args.dry_run:
            send_error_alert(tb, context="scripts/run_ah_signals.py")
        raise


if __name__ == "__main__":
    main()
