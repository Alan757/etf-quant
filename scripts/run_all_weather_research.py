"""Runner script for Dual-Cadence All-Weather Multi-Factor Research Suite."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from etf_quant.all_weather import run_all_weather_research
from etf_quant.charts import plot_all_weather_comparison, plot_all_weather_winner_timelines
from etf_quant.dashboard import generate_dashboard


def main() -> None:
    print("[1/3] Running dual-cadence (daily & weekly) all-weather M1-M5 research...")
    res = run_all_weather_research(force_refresh=False)
    dw = res["winners"]["daily"]
    ww = res["winners"]["weekly"]
    print(f"  -> Daily winner:  {dw['name']} (passed_gate={dw['passed_gate']})")
    print(f"  -> Weekly winner: {ww['name']} (passed_gate={ww['passed_gate']})")

    print("[2/3] Generating 4-panel arena chart & dedicated winner timeline charts...")
    chart_path = plot_all_weather_comparison()
    print(f"  -> Saved {chart_path} ({chart_path.stat().st_size} bytes)")
    daily_tl, weekly_tl = plot_all_weather_winner_timelines()
    print(f"  -> Saved {daily_tl} ({daily_tl.stat().st_size} bytes)")
    print(f"  -> Saved {weekly_tl} ({weekly_tl.stat().st_size} bytes)")

    print("[3/3] Rebuilding self-contained offline dashboard (docs/index.html)...")
    dash_path = generate_dashboard()
    print(f"  -> Saved {dash_path}")


if __name__ == "__main__":
    main()
