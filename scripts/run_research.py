"""Run full historical data sync, V1-V5 5-strategy arena training/OOS evaluation, and export."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from etf_quant.data_fetcher import load_market_panel
from etf_quant.optimizer import optimize_and_export


def main() -> None:
    print("1/3 Loading and aligning 12-ETF historical panel (2017-present)...")
    panel = load_market_panel(use_cache=True, refresh_tail=False)
    print(
        f"    Loaded {panel['close'].shape[1]} ETFs across {panel['close'].shape[0]} trading days "
        f"({panel['close'].index[0]} -> {panel['close'].index[-1]})."
    )

    print("2/3 Running V1-V7 safe-base (511880 vs 511360) independent grid training & Beat-Nasdaq-IXIC gate...")
    cfg = optimize_and_export(panel)

    print("3/3 Research complete!")
    print(f"    Winner: {cfg['winner_version'].upper()}")
    print(f"    Reason: {cfg['winner_reason']}")
    print("    Arena Scores:", cfg["family_scores"])
    print("    Beats Nasdaq IXIC:", cfg.get("beats_nasdaq_ixic"))
    for ver in ("v1", "v2", "v3", "v4", "v5", "v6_511880", "v6_511360", "v7_511880", "v7_511360"):
        mc = cfg["strategies"][ver]["metrics_close"]
        f, c20, o = mc["full"], mc["common_2020"], mc["oos"]
        gate = "PASS" if cfg["strategies"][ver].get("beats_nasdaq_ixic") else "----"
        print(
            f"    [{ver.upper():9s} {gate}] FULL:{f['cagr']*100:5.2f}%/{f['max_drawdown']*100:6.2f}% Ca={f['calmar']:4.2f} | "
            f"2020+:{c20['cagr']*100:5.2f}%/{c20['max_drawdown']*100:6.2f}% Ca={c20['calmar']:4.2f} | "
            f"OOS:{o['cagr']*100:5.2f}%/{o['max_drawdown']*100:6.2f}% Ca={o['calmar']:4.2f} Sh={o['sharpe']:.2f}"
        )


if __name__ == "__main__":
    main()
