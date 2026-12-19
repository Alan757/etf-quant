"""Daily 14:45 BJT 100,000 RMB multi-strategy paper-trading runner & dashboard updater."""

from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from etf_quant.dashboard import generate_dashboard
from etf_quant.paper_trader import run_daily_paper_trade, send_push_notification

BJT = timezone(timedelta(hours=8))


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


def main() -> None:
    parser = argparse.ArgumentParser(description="Run daily 100,000 RMB multi-strategy tail-session ETF paper trading.")
    parser.add_argument(
        "--wait-until",
        type=str,
        default="",
        help="Optional Beijing time HH:MM (e.g. 14:45) to wait for before fetching live quotes.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force execution even if today's date != quote date (for testing/backfill).",
    )
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Reset multi-strategy paper trading ledgers to 100,000 RMB each before running today's trade.",
    )
    args = parser.parse_args()

    if args.wait_until:
        _wait_until_bjt(args.wait_until)

    res = run_daily_paper_trade(force=args.force, reset=args.reset)
    status = res["status"]
    print(f"[{status}] {res.get('message', '')}")

    if status == "EXECUTED":
        print(
            f"Date={res['trade_date']} | Prem513100={res['prem_513100']:.2f}% | "
            f"Prem513500={res['prem_513500']:.2f}% (spread={res['prem_spread']:+.2f}%) | "
            f"TotalTrades={len(res['executed_trades'])}"
        )
        for sid, sinfo in res["summary_by_strat"].items():
            print(
                f"  [{sid:12s}] {sinfo['name']}: Equity={sinfo['equity']:10.2f} "
                f"({sinfo['cum_ret']*100:+6.2f}%) | Cash={sinfo['cash']:9.2f} | "
                f"Hold={sinfo['actual_holding']} | Trades={sinfo['trades_count']}"
            )
        if res["executed_trades"]:
            print("  Trades:")
            for t in res["executed_trades"]:
                print(
                    f"    -> [{t['strategy']}] {t['action']} {t['name']}({t['code']}) "
                    f"{t['shares']}股 @ {t['exec_price']:.4f} (金额={t['amount']:.2f}, 佣金={t['commission']:.2f}, 已实现={t['realized_pnl']:+.2f})"
                )
        eq = res["equity_row"]
        print(
            "  Benchmarks (100k base): "
            f"513100={eq['bench_513100']:.2f} | 513500={eq['bench_513500']:.2f} | "
            f"510300={eq['bench_510300']:.2f} | 515180={eq['bench_515180']:.2f} | IXIC={eq['bench_ixic']:.2f}"
        )

    dash_path = generate_dashboard()
    print(f"Dashboard updated: {dash_path}")
    send_push_notification(res)


if __name__ == "__main__":
    main()
