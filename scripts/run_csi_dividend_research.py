"""Run 13-paradigm CSI Dividend Total Return (H00922) divergent+fusion research, charts, and dashboard update."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from etf_quant.charts import (
    plot_csi_dividend_arena,
    plot_v4_holdings_timeline,
    plot_v4_monthly_comparison,
)
from etf_quant.csi_dividend import run_csi_dividend_research
from etf_quant.dashboard import generate_dashboard


def main() -> None:
    print("1/3 Running S0-S16 CSI Dividend (H00922) arena + Beat-S0 gate + HS300/Nasdaq benchmarks...")
    cfg = run_csi_dividend_research()
    sw = cfg["winner_version"]
    ma_ver = str(cfg.get("multi_asset_winner_version", "v4")).upper()
    print(f"    Winner: {sw.upper()} | Corr({sw.upper()}, {ma_ver})={cfg['correlations_vs_v4']['s_best_vs_v4']:.3f}")
    print("    Beats Static S0:", cfg.get("beats_s0"))
    print("    Params:", cfg["winner_params"])
    for ver in tuple(f"s{i}" for i in range(17)):
        f = cfg["strategies"][ver]["metrics_close"]["full"]
        o = cfg["strategies"][ver]["metrics_close"]["oos"]
        gate = "PASS" if cfg["strategies"][ver].get("beats_s0") else "----"
        print(
            f"    [{ver.upper():>3} {gate}] 12.5Y: CAGR={f['cagr']*100:5.2f}% DD={f['max_drawdown']*100:6.2f}% "
            f"Calmar={f['calmar']:4.2f} Sharpe={f['sharpe']:4.2f} TO={f['annual_turnover']:4.1f}x | "
            f"OOS: CAGR={o['cagr']*100:5.2f}% DD={o['max_drawdown']*100:6.2f}% Calmar={o['calmar']:4.2f}"
        )

    print("2/3 Rendering charts with HS300 + Nasdaq (IXIC) benchmarks...")
    for fn in (plot_csi_dividend_arena, plot_v4_holdings_timeline):
        p_png = fn()
        print(f"    Saved: {p_png} ({p_png.stat().st_size} bytes)")

    print("3/3 Updating docs/index.html...")
    out = generate_dashboard()
    print(f"    Dashboard updated: {out}")


if __name__ == "__main__":
    main()
