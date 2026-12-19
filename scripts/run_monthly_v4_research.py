"""Train monthly random-month-end V4 strategy, compare vs daily V4, and plot comparison chart."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from etf_quant.charts import plot_v4_monthly_comparison
from etf_quant.monthly_v4 import train_and_compare_monthly_v4


def main() -> None:
    print("1/2 Training monthly V4M (5 month-end offsets on Train+Val) and running 100-path MC...")
    cfg = train_and_compare_monthly_v4(n_mc_paths=100)
    print("    Best Monthly V4M Params:", cfg["best_v4m_params"])

    dc_f = cfg["daily_v4"]["close"]["full"]
    dc_o = cfg["daily_v4"]["close"]["oos"]
    pm_f = cfg["v4m_pure_mc"]["close"]["full"]
    pm_o = cfg["v4m_pure_mc"]["close"]["oos"]
    gm_f = cfg["v4m_guard_mc"]["close"]["full"]
    gm_o = cfg["v4m_guard_mc"]["close"]["oos"]
    om_f = cfg["old_v4_monthly_mc"]["close"]["full"]
    om_o = cfg["old_v4_monthly_mc"]["close"]["oos"]

    print(
        f"    [Daily V4 ] FULL: CAGR={dc_f['cagr']*100:5.2f}% DD={dc_f['max_drawdown']*100:6.2f}% Calmar={dc_f['calmar']:4.2f} Trades={int(dc_f['trade_days'])} | "
        f"OOS: CAGR={dc_o['cagr']*100:5.2f}% DD={dc_o['max_drawdown']*100:6.2f}% Calmar={dc_o['calmar']:4.2f}"
    )
    print(
        f"    [V4M-Pure ] FULL(P50): CAGR={pm_f['cagr_p50']*100:5.2f}% (P10={pm_f['cagr_p10']*100:4.2f}..P90={pm_f['cagr_p90']*100:4.2f}%) "
        f"DD={pm_f['max_dd_p50']*100:6.2f}% Calmar={pm_f['calmar_p50']:4.2f} Trades={pm_f['trade_days_mean']:.0f} | "
        f"OOS(P50): CAGR={pm_o['cagr_p50']*100:5.2f}% DD={pm_o['max_dd_p50']*100:6.2f}% Calmar={pm_o['calmar_p50']:4.2f}"
    )
    print(
        f"    [V4M-Guard] FULL(P50): CAGR={gm_f['cagr_p50']*100:5.2f}% DD={gm_f['max_dd_p50']*100:6.2f}% Calmar={gm_f['calmar_p50']:4.2f} Trades={gm_f['trade_days_mean']:.0f} | "
        f"OOS(P50): CAGR={gm_o['cagr_p50']*100:5.2f}% DD={gm_o['max_dd_p50']*100:6.2f}% Calmar={gm_o['calmar_p50']:4.2f}"
    )
    print(
        f"    [OldV4-Mth] FULL(P50): CAGR={om_f['cagr_p50']*100:5.2f}% DD={om_f['max_dd_p50']*100:6.2f}% Calmar={om_f['calmar_p50']:4.2f} | "
        f"OOS(P50): CAGR={om_o['cagr_p50']*100:5.2f}% DD={om_o['max_dd_p50']*100:6.2f}% Calmar={om_o['calmar_p50']:4.2f}"
    )

    print("2/2 Generating reports/v4_monthly_comparison.png...")
    p = plot_v4_monthly_comparison()
    print(f"    Saved: {p} ({p.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
