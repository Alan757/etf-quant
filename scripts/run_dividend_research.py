"""Run dedicated {515180, 510880} dividend-pair research, compare vs V4, and refresh dashboard."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from etf_quant.charts import generate_all_holding_charts
from etf_quant.dashboard import generate_dashboard
from etf_quant.dividend_pair import run_dividend_pair_research


def main() -> None:
    print("1/2 Running dedicated {sh515180, sh510880} strategy arena (D0-D5) vs V4...")
    cfg = run_dividend_pair_research()

    dw = cfg["winner_version"]
    print(f"    Dividend Pair Winner: {dw.upper()} | Corr(515180,510880)={cfg['correlations']['sh515180_vs_sh510880']:.3f} | Corr({dw.upper()},V4)={cfg['correlations']['d_best_vs_v4']:.3f}")
    for ver in ("d0", "d1", "d2", "d3", "d4", "d5"):
        mc = cfg["strategies"][ver]["metrics_close"]
        f, o = mc["full"], mc["oos"]
        print(
            f"    [{ver.upper()}] FULL: CAGR={f['cagr']*100:5.2f}% DD={f['max_drawdown']*100:6.2f}% Calmar={f['calmar']:4.2f} TO={f['annual_turnover']:4.1f}x | "
            f"OOS: CAGR={o['cagr']*100:5.2f}% DD={o['max_drawdown']*100:6.2f}% Calmar={o['calmar']:4.2f}"
        )
    v4f, v4o = cfg["v4_common"]["close"]["full"], cfg["v4_common"]["close"]["oos"]
    blf, blo = cfg["blend_50_50"]["close"]["full"], cfg["blend_50_50"]["close"]["oos"]
    print(
        f"    [V4  ] FULL: CAGR={v4f['cagr']*100:5.2f}% DD={v4f['max_drawdown']*100:6.2f}% Calmar={v4f['calmar']:4.2f} | "
        f"OOS: CAGR={v4o['cagr']*100:5.2f}% DD={v4o['max_drawdown']*100:6.2f}% Calmar={v4o['calmar']:4.2f}"
    )
    print(
        f"    [50/50 Blend] FULL: CAGR={blf['cagr']*100:5.2f}% DD={blf['max_drawdown']*100:6.2f}% Calmar={blf['calmar']:4.2f} | "
        f"OOS: CAGR={blo['cagr']*100:5.2f}% DD={blo['max_drawdown']*100:6.2f}% Calmar={blo['calmar']:4.2f}"
    )

    print("2/3 Generating high-res holdings timeline PNGs...")
    p_v4, p_d4 = generate_all_holding_charts()
    print(f"    PNGs saved: {p_v4}, {p_d4}")

    print("3/3 Refreshing docs/index.html...")
    out = generate_dashboard()
    print(f"    Dashboard updated: {out}")


if __name__ == "__main__":
    main()
