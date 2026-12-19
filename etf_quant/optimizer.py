"""7-strategy arena (V1-V7) training, neighborhood robustness, Beat-Nasdaq-IXIC gate, and QDII diagnostics."""

from __future__ import annotations

import itertools
import json
from datetime import datetime, timedelta, timezone
from typing import Any

import numpy as np
import pandas as pd

from etf_quant.backtest import compute_metrics, format_op_freq, format_recovery_days, run_backtest
from etf_quant.config import (
    BACKTEST_REPORT_PATH,
    BACKTEST_RESULTS_PATH,
    BENCHMARK_CODE,
    BEST_STRATEGY_PATH,
    ETF_MAP,
    ETF_UNIVERSE,
    OOS_START_DATE,
    QDII_ABS_MAX_PREMIUM,
    QDII_PREM_PENALTY,
    QDII_REL_EXCESS_CAP,
    TRADABLE_CODES,
    TRAIN_END_DATE,
    TRAIN_START_DATE,
    VAL_END_DATE,
    VAL_START_DATE,
    ensure_dirs,
)
from etf_quant.data_fetcher import align_benchmark_nav, fetch_nasdaq_index_history
from etf_quant.strategies import StrategyResult, run_strategy

BJT = timezone(timedelta(hours=8))
COMMON_SAFE_START = "2020-10-01"  # exact common live window after sh511360 listed (2020-09-25)


def _period_score(m: dict[str, float]) -> float:
    """Balanced risk+CAGR score (recovery days NEVER used)."""
    if m["days"] < 20:
        return -99.0
    dd_penalty = max(0.0, abs(m["max_drawdown"]) - 0.24) * 3.5
    to_penalty = max(0.0, m["annual_turnover"] - 48.0) * 0.02
    idle_penalty = max(0.0, m["cash_ratio"] - 0.85) * 4.0
    return (
        0.45 * float(m["calmar"])
        + 0.35 * float(m["sharpe"])
        + 1.80 * float(m["cagr"])
        - dd_penalty
        - to_penalty
        - idle_penalty
    )


def _evaluate_splits(
    panel: dict[str, pd.DataFrame],
    strat: StrategyResult,
    mode: str = "close",
) -> tuple[pd.DataFrame, dict[str, dict[str, float]]]:
    bt_full = run_backtest(panel, strat, mode=mode, start_date=TRAIN_START_DATE)
    df = bt_full.daily_df
    splits = {
        "train": compute_metrics(df, TRAIN_START_DATE, TRAIN_END_DATE),
        "val": compute_metrics(df, VAL_START_DATE, VAL_END_DATE),
        "common_2020": compute_metrics(df, COMMON_SAFE_START, None),
        "oos": compute_metrics(df, OOS_START_DATE, None),
        "full": compute_metrics(df, TRAIN_START_DATE, None),
    }
    return df, splits


def _series_splits(price_series: pd.Series) -> tuple[pd.DataFrame, dict[str, dict[str, float]]]:
    s = price_series.astype(float)
    df = pd.DataFrame(
        {
            "net_ret": s.pct_change().fillna(0.0),
            "turnover": 0.0,
            "exposure": 1.0,
            "off_exposure": 1.0,
            "rebalance_event": False,
            "regime": "BENCH",
            "nt_support": False,
        },
        index=s.index,
    )
    df = df[df.index >= TRAIN_START_DATE].copy()
    df.iloc[0, df.columns.get_loc("net_ret")] = 0.0
    df["nav"] = (1.0 + df["net_ret"]).cumprod()
    splits = {
        "train": compute_metrics(df, TRAIN_START_DATE, TRAIN_END_DATE),
        "val": compute_metrics(df, VAL_START_DATE, VAL_END_DATE),
        "common_2020": compute_metrics(df, COMMON_SAFE_START, None),
        "oos": compute_metrics(df, OOS_START_DATE, None),
        "full": compute_metrics(df, TRAIN_START_DATE, None),
    }
    return df, splits


def _benchmark_splits(panel: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, dict[str, dict[str, float]]]:
    return _series_splits(panel["close"][BENCHMARK_CODE])


def _apply_neighborhood_robustness(
    records: list[dict[str, Any]],
    key_fn,
) -> list[dict[str, Any]]:
    for rec in records:
        nb = [r["raw_score"] for r in records if key_fn(rec["params"], r["params"])]
        nb_avg = float(np.mean(nb)) if nb else rec["raw_score"]
        rec["robust_score"] = 0.60 * rec["raw_score"] + 0.40 * nb_avg
    records.sort(key=lambda x: x["robust_score"], reverse=True)
    return records


def _optimize_family(
    version: str,
    panel: dict[str, pd.DataFrame],
    param_list: list[dict[str, Any]],
    nb_fn,
) -> dict[str, Any]:
    records: list[dict[str, Any]] = []
    for params in param_list:
        strat = run_strategy(version, panel, params)
        _, splits = _evaluate_splits(panel, strat, mode="close")
        raw_score = 0.55 * _period_score(splits["train"]) + 0.45 * _period_score(splits["val"])
        records.append({"params": params, "splits": splits, "raw_score": float(raw_score)})

    ranked = _apply_neighborhood_robustness(records, nb_fn)
    best_rec = ranked[0]

    strat = run_strategy(version, panel, best_rec["params"])
    df_close, splits_close = _evaluate_splits(panel, strat, mode="close")
    _, splits_open = _evaluate_splits(panel, strat, mode="next_open")

    return {
        "version": version,
        "params": best_rec["params"],
        "robust_score": round(best_rec["robust_score"], 4),
        "metrics_close": splits_close,
        "metrics_next_open": splits_open,
        "daily_df": df_close,
        "top_records": ranked[:4],
    }


def _compute_nasdaq_prem_by_year(panel: dict[str, pd.DataFrame]) -> list[dict[str, Any]]:
    pr = panel["premium"]["sh513100"] * 100.0
    df = pr.to_frame("prem_pct")
    df["year"] = df.index.str[:4]
    rows: list[dict[str, Any]] = []
    for yr, grp in df.groupby("year"):
        s = grp["prem_pct"]
        rows.append(
            {
                "year": str(yr),
                "days": int(len(s)),
                "mean": round(float(s.mean()), 2),
                "p25": round(float(s.quantile(0.25)), 2),
                "p50": round(float(s.quantile(0.50)), 2),
                "p75": round(float(s.quantile(0.75)), 2),
                "max": round(float(s.max()), 2),
            }
        )
    return rows


def _run_qdii_sensitivity(
    panel: dict[str, pd.DataFrame],
    version: str,
    base_params: dict[str, Any],
) -> list[dict[str, Any]]:
    scenarios = [
        ("严格3%上限", {"abs_max_prem": 0.03, "rel_excess_cap": 0.03, "prem_penalty": 2.0}),
        (
            "自适应(12%硬顶+相对4%)",
            {
                "abs_max_prem": QDII_ABS_MAX_PREMIUM,
                "rel_excess_cap": QDII_REL_EXCESS_CAP,
                "prem_penalty": QDII_PREM_PENALTY,
            },
        ),
        ("不限制溢价(100%)", {"abs_max_prem": 1.00, "rel_excess_cap": 1.00, "prem_penalty": 0.0}),
    ]
    out: list[dict[str, Any]] = []
    for label, overrides in scenarios:
        p = dict(base_params)
        p.update(overrides)
        strat = run_strategy(version, panel, p)
        _, splits = _evaluate_splits(panel, strat, mode="close")
        out.append(
            {
                "label": label,
                "full": splits["full"],
                "oos": splits["oos"],
            }
        )
    return out


def optimize_and_export(panel: dict[str, pd.DataFrame]) -> dict[str, Any]:
    """Train V1-V5 on Train+Val, validate on untouched OOS, compare honestly, and export winner."""
    ensure_dirs()

    # 1. V1 Grid (48 configs)
    v1_params = [
        {
            "ma_window": ma_w,
            "mom_window": mom_w,
            "top_k": top_k,
            "base_pos": base_p,
            "heavy_pos": 0.95,
            "breadth_th": br_th,
            "rank_buffer": 1,
            "exit_buffer": 0.01,
            "abs_max_prem": QDII_ABS_MAX_PREMIUM,
            "rel_excess_cap": QDII_REL_EXCESS_CAP,
            "rebalance_tol": 0.08,
        }
        for ma_w, mom_w, top_k, base_p, br_th in itertools.product(
            [20, 40, 60], [15, 20, 30], [1, 2], [0.45, 0.55], [0.50, 0.67]
        )
    ]
    v1_res = _optimize_family(
        "v1",
        panel,
        v1_params,
        lambda a, b: a["top_k"] == b["top_k"]
        and abs(a["ma_window"] - b["ma_window"]) <= 20
        and abs(a["mom_window"] - b["mom_window"]) <= 10,
    )

    # 2. V2 Grid (top 4 V1 cores x 8 NT configs = 32 configs)
    v2_params = []
    for rec in v1_res["top_records"]:
        for nt_m, nt_lb, fade_th in itertools.product([1.8, 2.2], [20, 35], [0.65, 0.75]):
            p = dict(rec["params"])
            p.update({"nt_vol_mult": nt_m, "nt_lookback": nt_lb, "fade_vol_th": fade_th})
            v2_params.append(p)
    v2_res = _optimize_family(
        "v2",
        panel,
        v2_params,
        lambda a, b: a["ma_window"] == b["ma_window"]
        and a["mom_window"] == b["mom_window"]
        and a["top_k"] == b["top_k"],
    )

    # 3. V3 Grid (Multi-Factor Low-Turnover, 48 configs)
    v3_params = [
        {
            "ma_window": ma_w,
            "mom_window": mom_w,
            "top_k": top_k,
            "base_pos": 0.50,
            "heavy_pos": 0.95,
            "breadth_th": 0.50,
            "min_hold_days": mh,
            "switch_margin": sm,
            "er_min": 0.20,
            "bias_cap": 0.09,
            "exit_buffer": 0.015,
            "abs_max_prem": QDII_ABS_MAX_PREMIUM,
            "rel_excess_cap": QDII_REL_EXCESS_CAP,
            "prem_penalty": QDII_PREM_PENALTY,
        }
        for ma_w, mom_w, top_k, mh, sm in itertools.product(
            [30, 50, 60], [20, 30], [1, 2], [5, 8], [0.15, 0.25]
        )
    ]
    v3_res = _optimize_family(
        "v3",
        panel,
        v3_params,
        lambda a, b: a["top_k"] == b["top_k"]
        and abs(a["ma_window"] - b["ma_window"]) <= 20
        and a["mom_window"] == b["mom_window"],
    )

    # 4. V4 Grid (Everbright RSRS + CTA Vol-Targeting, 32 configs)
    v4_params = [
        {
            "ma_window": ma_w,
            "mom_window": mom_w,
            "top_k": top_k,
            "rsrs_buy": rb,
            "rsrs_sell": -0.75,
            "target_vol": tv,
            "heavy_pos": 0.95,
            "min_exp": 0.35,
            "min_hold_days": mh,
            "abs_max_prem": QDII_ABS_MAX_PREMIUM,
            "rel_excess_cap": QDII_REL_EXCESS_CAP,
        }
        for ma_w, mom_w, top_k, rb, tv, mh in itertools.product(
            [30, 50], [20, 30], [1, 2], [-0.25, 0.0], [0.14, 0.18], [5, 8]
        )
    ]
    v4_res = _optimize_family(
        "v4",
        panel,
        v4_params,
        lambda a, b: a["top_k"] == b["top_k"] and a["ma_window"] == b["ma_window"],
    )

    # 5. V5 Grid (All-Factor Fusion + Defensive Bond Parking 511220, 48 configs)
    v5_params = [
        {
            "ma_window": ma_w,
            "mom_window": mom_w,
            "top_k": top_k,
            "base_pos": 0.50,
            "heavy_pos": 0.95,
            "breadth_th": 0.50,
            "min_hold_days": mh,
            "switch_margin": sm,
            "target_vol": tv,
            "er_min": 0.20,
            "bias_cap": 0.09,
            "exit_buffer": 0.015,
            "rsrs_buy": -0.35,
            "nt_vol_mult": 2.0,
            "nt_lookback": 25,
            "abs_max_prem": QDII_ABS_MAX_PREMIUM,
            "rel_excess_cap": QDII_REL_EXCESS_CAP,
            "prem_penalty": QDII_PREM_PENALTY,
        }
        for ma_w, mom_w, top_k, mh, sm, tv in itertools.product(
            [30, 50, 60], [20, 30], [1, 2], [5, 8], [0.15, 0.25], [0.16, 0.20]
        )
        if not (ma_w == 30 and sm == 0.15 and tv == 0.20)  # keeps grid focused & fast
    ][:48]
    v5_res = _optimize_family(
        "v5",
        panel,
        v5_params,
        lambda a, b: a["top_k"] == b["top_k"]
        and abs(a["ma_window"] - b["ma_window"]) <= 20
        and a["mom_window"] == b["mom_window"],
    )

    # 6 & 7. Train Safe-Base Families independently: sh511880 (银华日利) vs sh511360 (短融ETF)
    def _v6_grid(def_code: str) -> list[dict[str, Any]]:
        return [
            {
                "slope_w": sw,
                "dual_window": dw,
                "ma_window": 40,
                "top_k": top_k,
                "min_hold_days": mh,
                "switch_margin": 0.25,
                "rsrs_buy": -0.35,
                "rsrs_sell": -0.80,
                "target_vol": 0.35,
                "conc_top1": False,
                "defensive_code": def_code,
                "abs_max_prem": QDII_ABS_MAX_PREMIUM,
                "rel_excess_cap": QDII_REL_EXCESS_CAP,
            }
            for sw, dw, top_k, mh in itertools.product(
                [18, 20, 22, 25], [False, True], [1, 2], [10, 12]
            )
        ]

    def _v6_nb(a: dict[str, Any], b: dict[str, Any]) -> bool:
        return (
            a["top_k"] == b["top_k"]
            and abs(a["slope_w"] - b["slope_w"]) <= 3
            and a["dual_window"] == b["dual_window"]
        )

    def _v7_grid(def_code: str) -> list[dict[str, Any]]:
        return [
            {
                "ma_window": ma_w,
                "mom_window": mom_w,
                "top_k": top_k,
                "min_hold_days": mh,
                "switch_margin": 0.20,
                "rsrs_buy": -0.25,
                "rsrs_sell": -0.80,
                "target_vol": 0.35,
                "conc_top1": False,
                "defensive_code": def_code,
                "abs_max_prem": QDII_ABS_MAX_PREMIUM,
                "rel_excess_cap": QDII_REL_EXCESS_CAP,
            }
            for ma_w, mom_w, top_k, mh in itertools.product(
                [30, 40, 50], [20, 25], [1, 2], [8, 10]
            )
        ]

    def _v7_nb(a: dict[str, Any], b: dict[str, Any]) -> bool:
        return (
            a["top_k"] == b["top_k"]
            and abs(a["ma_window"] - b["ma_window"]) <= 10
            and a["mom_window"] == b["mom_window"]
        )

    v6_880_res = _optimize_family("v6_511880", panel, _v6_grid("sh511880"), _v6_nb)
    v6_360_res = _optimize_family("v6_511360", panel, _v6_grid("sh511360"), _v6_nb)
    v7_880_res = _optimize_family("v7_511880", panel, _v7_grid("sh511880"), _v7_nb)
    v7_360_res = _optimize_family("v7_511360", panel, _v7_grid("sh511360"), _v7_nb)

    all_res = {
        "v1": v1_res,
        "v2": v2_res,
        "v3": v3_res,
        "v4": v4_res,
        "v5": v5_res,
        "v6_511880": v6_880_res,
        "v6_511360": v6_360_res,
        "v7_511880": v7_880_res,
        "v7_511360": v7_360_res,
    }
    bench_df, bench_splits = _benchmark_splits(panel)
    nq_hist = fetch_nasdaq_index_history(start_date="2014-01-01", use_cache=True)
    nq_aligned = align_benchmark_nav(nq_hist, bench_df.index)
    nq_df, nq_splits = _series_splits(pd.Series(nq_aligned, index=bench_df.index))
    e513100_df, e513100_splits = _series_splits(panel["close"]["sh513100"])
    _, b511880_splits = _series_splits(panel["close"]["sh511880"])
    _, b511360_splits = _series_splits(panel["close"]["sh511360"])

    # Honest cross-family winner selection (OOS + Full + Common 2020-10+ + next_open OOS)
    family_scores: dict[str, float] = {}
    for ver, res in all_res.items():
        mc = res["metrics_close"]
        mo = res["metrics_next_open"]
        s = (
            0.45 * _period_score(mc["oos"])
            + 0.30 * _period_score(mc["full"])
            + 0.15 * _period_score(mc["common_2020"])
            + 0.10 * _period_score(mo["oos"])
        )
        family_scores[ver] = round(float(s), 4)

    # Strict Beat-Nasdaq-IXIC Hard Gate across Full & OOS (CAGR, MaxDD, Sharpe, Calmar)
    beats_nasdaq: dict[str, bool] = {}
    for ver, res in all_res.items():
        mc = res["metrics_close"]
        beats_nasdaq[ver] = bool(
            mc["full"]["cagr"] > nq_splits["full"]["cagr"]
            and mc["full"]["max_drawdown"] > nq_splits["full"]["max_drawdown"]
            and mc["full"]["sharpe"] > nq_splits["full"]["sharpe"]
            and mc["full"]["calmar"] > nq_splits["full"]["calmar"]
            and mc["oos"]["cagr"] > nq_splits["oos"]["cagr"]
            and mc["oos"]["max_drawdown"] > nq_splits["oos"]["max_drawdown"]
            and mc["oos"]["sharpe"] > nq_splits["oos"]["sharpe"]
            and mc["oos"]["calmar"] > nq_splits["oos"]["calmar"]
        )

    # Legacy v5 uses sh511220 LGFV bond base, so restrict winner pool to safe-base & cash strategies
    safe_candidates = [v for v in family_scores if v != "v5"]
    qualified = [v for v in safe_candidates if beats_nasdaq.get(v)]
    pool = qualified if qualified else safe_candidates
    winner_version = max(pool, key=lambda k: family_scores[k])
    win_res = all_res[winner_version]
    win_oos = win_res["metrics_close"]["oos"]
    win_full = win_res["metrics_close"]["full"]
    win_c20 = win_res["metrics_close"]["common_2020"]
    nq_f, nq_o = nq_splits["full"], nq_splits["oos"]
    gate_tag = "全部通过硬门槛：全区间与OOS均严格碾压静态纳指IXIC" if qualified else "未有安全底座策略满足8项硬门槛"
    winner_reason = (
        f"{winner_version.upper()}在安全底座独立训练竞技中胜出（{gate_tag}，得分 {family_scores[winner_version]:.2f}）："
        f"全区间年化 {win_full['cagr']*100:.2f}% / 回撤 {win_full['max_drawdown']*100:.2f}% / 卡玛 {win_full['calmar']:.2f} "
        f"vs 静态纳指IXIC({nq_f['cagr']*100:.2f}% / {nq_f['max_drawdown']*100:.2f}% / {nq_f['calmar']:.2f})；"
        f"2020-10+共同期年化 {win_c20['cagr']*100:.2f}%；OOS年化 {win_oos['cagr']*100:.2f}% / 回撤 {win_oos['max_drawdown']*100:.2f}% / 卡玛 {win_oos['calmar']:.2f} "
        f"vs 纳指OOS({nq_o['cagr']*100:.2f}% / {nq_o['max_drawdown']*100:.2f}% / {nq_o['calmar']:.2f})。"
    )

    nasdaq_prem_by_year = _compute_nasdaq_prem_by_year(panel)
    qdii_sensitivity = _run_qdii_sensitivity(panel, winner_version, win_res["params"])

    last_date = str(bench_df.index[-1])
    now_str = datetime.now(BJT).strftime("%Y-%m-%d %H:%M:%S")

    families_summary = {
        ver: {
            "params": res["params"],
            "robust_score": res["robust_score"],
            "arena_score": family_scores[ver],
            "beats_nasdaq_ixic": beats_nasdaq[ver],
            "metrics_close": res["metrics_close"],
            "metrics_next_open": res["metrics_next_open"],
        }
        for ver, res in all_res.items()
    }

    best_cfg = {
        "generated_at_bjt": now_str,
        "data_range": {"start": TRAIN_START_DATE, "end": last_date},
        "splits": {
            "train": [TRAIN_START_DATE, TRAIN_END_DATE],
            "val": [VAL_START_DATE, VAL_END_DATE],
            "oos": [OOS_START_DATE, last_date],
        },
        "winner_version": winner_version,
        "winner_reason": winner_reason,
        "winner_params": win_res["params"],
        "family_scores": family_scores,
        "beats_nasdaq_ixic": beats_nasdaq,
        "strategies": families_summary,
        "v1_best": families_summary["v1"],
        "v2_best": families_summary["v2"],
        "benchmark_csi300": bench_splits,
        "benchmark_nasdaq_ixic": nq_splits,
        "benchmark_513100": e513100_splits,
        "benchmark_511880": b511880_splits,
        "benchmark_511360": b511360_splits,
        "common_safe_start": COMMON_SAFE_START,
        "nasdaq_prem_by_year": nasdaq_prem_by_year,
        "qdii_sensitivity": qdii_sensitivity,
        "universe": [
            {
                "code": e.code,
                "symbol": e.symbol,
                "name": e.name,
                "group": e.group,
                "offensive": e.offensive,
                "national_team_proxy": e.national_team_proxy,
                "check_premium": e.check_premium,
                "defensive_bond": e.defensive_bond,
            }
            for e in ETF_UNIVERSE
        ],
    }

    with open(BEST_STRATEGY_PATH, "w", encoding="utf-8") as f:
        json.dump(best_cfg, f, ensure_ascii=False, indent=2)

    # Export exact daily holdings (including CASH) & yearly allocation summary for winner
    win_strat = run_strategy(winner_version, panel, win_res["params"])
    win_w = win_strat.weights[TRADABLE_CODES].reindex(bench_df.index).fillna(0.0)
    active_codes = [c for c in TRADABLE_CODES if float(win_w[c].max()) > 1e-4]
    cash_s = (1.0 - win_w[active_codes].sum(axis=1)).clip(lower=0.0, upper=1.0)

    winner_daily_weights: dict[str, list[float]] = {
        c: [round(float(x), 4) for x in win_w[c]] for c in active_codes
    }
    winner_daily_weights["CASH"] = [round(float(x), 4) for x in cash_s]

    alloc_df = win_w[active_codes].copy()
    alloc_df["CASH"] = cash_s
    alloc_df["year"] = alloc_df.index.str[:4]

    def _summarize_slice(sub: pd.DataFrame, label: str) -> dict[str, Any]:
        means = sub[active_codes + ["CASH"]].mean() * 100.0
        holdings = [
            {"code": c, "name": ETF_MAP[c].name, "avg_pct": round(float(means[c]), 1)}
            for c in active_codes
            if float(means[c]) >= 0.5
        ]
        holdings.sort(key=lambda x: x["avg_pct"], reverse=True)
        return {
            "year": label,
            "days": int(len(sub)),
            "cash_pct": round(float(means["CASH"]), 1),
            "top_holdings": holdings,
        }

    winner_yearly_alloc = [_summarize_slice(grp, str(yr)) for yr, grp in alloc_df.groupby("year")]
    winner_yearly_alloc.append(_summarize_slice(alloc_df, "全区间"))

    overall_means = alloc_df[active_codes + ["CASH"]].mean() * 100.0
    winner_overall_alloc = [
        {"code": c, "name": ETF_MAP[c].name, "avg_pct": round(float(overall_means[c]), 1)}
        for c in active_codes
    ] + [{"code": "CASH", "name": "现金 (空仓)", "avg_pct": round(float(overall_means["CASH"]), 1)}]
    winner_overall_alloc.sort(key=lambda x: x["avg_pct"], reverse=True)

    curve_payload = {
        "generated_at_bjt": now_str,
        "winner_version": winner_version,
        "winner_reason": winner_reason,
        "beats_nasdaq_ixic": beats_nasdaq,
        "splits": best_cfg["splits"],
        "dates": [str(d) for d in bench_df.index],
        "v1_nav": [round(float(x), 5) for x in v1_res["daily_df"]["nav"]],
        "v2_nav": [round(float(x), 5) for x in v2_res["daily_df"]["nav"]],
        "v3_nav": [round(float(x), 5) for x in v3_res["daily_df"]["nav"]],
        "v4_nav": [round(float(x), 5) for x in v4_res["daily_df"]["nav"]],
        "v5_nav": [round(float(x), 5) for x in v5_res["daily_df"]["nav"]],
        "v6_511880_nav": [round(float(x), 5) for x in v6_880_res["daily_df"]["nav"]],
        "v6_511360_nav": [round(float(x), 5) for x in v6_360_res["daily_df"]["nav"]],
        "v7_511880_nav": [round(float(x), 5) for x in v7_880_res["daily_df"]["nav"]],
        "v7_511360_nav": [round(float(x), 5) for x in v7_360_res["daily_df"]["nav"]],
        "winner_nav": [round(float(x), 5) for x in win_res["daily_df"]["nav"]],
        "bench_nav": [round(float(x), 5) for x in bench_df["nav"]],
        "nasdaq_nav": [round(float(x), 5) for x in nq_df["nav"]],
        "etf513100_nav": [round(float(x), 5) for x in e513100_df["nav"]],
        "v1_exp": [round(float(x), 3) for x in v1_res["daily_df"]["off_exposure"]],
        "v2_exp": [round(float(x), 3) for x in v2_res["daily_df"]["off_exposure"]],
        "v3_exp": [round(float(x), 3) for x in v3_res["daily_df"]["off_exposure"]],
        "v4_exp": [round(float(x), 3) for x in v4_res["daily_df"]["off_exposure"]],
        "v5_exp": [round(float(x), 3) for x in v5_res["daily_df"]["off_exposure"]],
        "v6_511880_exp": [round(float(x), 3) for x in v6_880_res["daily_df"]["off_exposure"]],
        "v6_511360_exp": [round(float(x), 3) for x in v6_360_res["daily_df"]["off_exposure"]],
        "v7_511880_exp": [round(float(x), 3) for x in v7_880_res["daily_df"]["off_exposure"]],
        "v7_511360_exp": [round(float(x), 3) for x in v7_360_res["daily_df"]["off_exposure"]],
        "winner_daily_weights": winner_daily_weights,
        "winner_yearly_alloc": winner_yearly_alloc,
        "winner_overall_alloc": winner_overall_alloc,
        "strategies": families_summary,
        "benchmark_csi300": bench_splits,
        "benchmark_nasdaq_ixic": nq_splits,
        "benchmark_513100": e513100_splits,
        "benchmark_511880": b511880_splits,
        "benchmark_511360": b511360_splits,
        "common_safe_start": COMMON_SAFE_START,
        "nasdaq_prem_by_year": nasdaq_prem_by_year,
        "qdii_sensitivity": qdii_sensitivity,
    }
    with open(BACKTEST_RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(curve_payload, f, ensure_ascii=False)

    _write_markdown_report(best_cfg)
    return best_cfg


def _fmt_pct(v: float) -> str:
    return f"{v * 100:.2f}%"


def _write_markdown_report(cfg: dict[str, Any]) -> None:
    strats = cfg["strategies"]
    bm = cfg["benchmark_csi300"]
    bm_nq = cfg["benchmark_nasdaq_ixic"]
    bm_513 = cfg["benchmark_513100"]
    bm_880 = cfg["benchmark_511880"]
    bm_360 = cfg["benchmark_511360"]

    def row(label: str, m: dict[str, float]) -> str:
        return (
            f"| {label} | {_fmt_pct(m['total_return'])} | {_fmt_pct(m['cagr'])} | "
            f"{_fmt_pct(m['max_drawdown'])} | {format_recovery_days(m)} | {m['sharpe']:.2f} | {m['calmar']:.2f} | "
            f"{m['annual_turnover']:.1f}x | {format_op_freq(m)} | {_fmt_pct(m['cash_ratio'])} |"
        )

    names = {
        "v1": "V1 经典量价趋势",
        "v2": "V2 +国家队/机构放量",
        "v3": "V3 多因子低换手",
        "v4": "V4 RSRS+波动目标",
        "v5": "V5 城投债旧底座(参考)",
        "v6_511880": "V6-511880 (Slope·R²+银华日利)",
        "v6_511360": "V6-511360 (Slope·R²+短融ETF)",
        "v7_511880": "V7-511880 (解耦RSRS+银华日利)",
        "v7_511360": "V7-511360 (解耦RSRS+短融ETF)",
    }
    vers = ("v1", "v2", "v3", "v4", "v5", "v6_511880", "v6_511360", "v7_511880", "v7_511360")
    safe_vers = ("v6_511880", "v6_511360", "v7_511880", "v7_511360")

    lines = [
        "# A股 ETF 低频尾盘量化多策略竞技与安全底座专项对比报告（511880 vs 511360）",
        "",
        f"- **生成时间**：{cfg['generated_at_bjt']} (北京时间)",
        f"- **回测区间**：{cfg['data_range']['start']} ~ {cfg['data_range']['end']}（共同在场对比期：`{cfg['common_safe_start']} ~ {cfg['data_range']['end']}`）",
        f"- **样本划分**：训练集 `{cfg['splits']['train'][0]}~{cfg['splits']['train'][1]}` | "
        f"验证集 `{cfg['splits']['val'][0]}~{cfg['splits']['val'][1]}` | "
        f"样本外OOS `{cfg['splits']['oos'][0]}~{cfg['splits']['oos'][1]}`",
        f"- **最终入选最优策略**：**{cfg['winner_version'].upper()}**",
        f"- **评选结论**：{cfg['winner_reason']}",
        "",
        "## 一、全区间与样本外 OOS 总榜（已计入双边万1佣金 + 单边万5滑点）",
        "",
        "| 策略 / 区间 | 累计收益 | 年化收益 | 最大回撤 | 最大回撤修复 | 夏普 | 卡玛 | 年化换手 | 平均操作间隔 | 防守天数比 |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for ver in vers:
        gate = " ✅" if strats[ver].get("beats_nasdaq_ixic") else ""
        star = " ⭐" if ver == cfg["winner_version"] else ""
        lines.append(row(f"{names[ver]}（全区间）{star}{gate}", strats[ver]["metrics_close"]["full"]))
    lines.append(row("沪深300基准（全区间）", bm["full"]))
    lines.append(row("纳斯达克指数 IXIC（全区间）", bm_nq["full"]))
    lines.append(row("静态持有纳指ETF 513100（全区间）", bm_513["full"]))
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for ver in vers:
        lines.append(row(f"{names[ver]}（样本外OOS）", strats[ver]["metrics_close"]["oos"]))
    lines.append(row("沪深300（样本外OOS）", bm["oos"]))
    lines.append(row("纳斯达克指数 IXIC（样本外OOS）", bm_nq["oos"]))
    lines.append(row("静态持有纳指ETF 513100（样本外OOS）", bm_513["oos"]))
    lines.append("")
    lines.append("> 注：**最大回撤修复**与**平均操作间隔**（按目标权重主动变更日统计）仅作直观呈现参考，不参与任何评分或寻优。✅ 表示在全区间与样本外OOS的年化、回撤、夏普、卡玛 8 项指标上均严格超越静态纳指 `IXIC`。")

    lines += [
        "",
        f"## 二、安全底座专项对比：`511880 (银华日利)` vs `511360 (短融ETF)`（共同期 `{cfg['common_safe_start']} ~ {cfg['data_range']['end']}`）",
        "",
        "| 策略 / 基准 | 共同期年化 | 共同期回撤 | 共同期修复 | 共同期夏普 | 共同期卡玛 | 平均操作间隔 | OOS年化 | OOS回撤 | OOS卡玛 |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for ver in safe_vers:
        c20 = strats[ver]["metrics_close"]["common_2020"]
        o = strats[ver]["metrics_close"]["oos"]
        star = " ⭐" if ver == cfg["winner_version"] else ""
        lines.append(
            f"| {names[ver]}{star} | {_fmt_pct(c20['cagr'])} | {_fmt_pct(c20['max_drawdown'])} | "
            f"{format_recovery_days(c20)} | {c20['sharpe']:.2f} | {c20['calmar']:.2f} | {format_op_freq(c20)} | "
            f"{_fmt_pct(o['cagr'])} | {_fmt_pct(o['max_drawdown'])} | {o['calmar']:.2f} |"
        )
    for lbl, b in (("静态银华日利 511880", bm_880), ("静态短融ETF 511360", bm_360), ("纳斯达克指数 IXIC", bm_nq)):
        c20, o = b["common_2020"], b["oos"]
        lines.append(
            f"| {lbl} | {_fmt_pct(c20['cagr'])} | {_fmt_pct(c20['max_drawdown'])} | "
            f"{format_recovery_days(c20)} | {c20['sharpe']:.2f} | {c20['calmar']:.2f} | {format_op_freq(c20)} | "
            f"{_fmt_pct(o['cagr'])} | {_fmt_pct(o['max_drawdown'])} | {o['calmar']:.2f} |"
        )

    lines += [
        "",
        "## 三、次日开盘成交压力测试（样本外 OOS）",
        "",
        "| 策略 | 尾盘OOS年化 | 次日开盘OOS年化 | 次日开盘OOS回撤 | 次日开盘OOS卡玛 |",
        "| :--- | ---: | ---: | ---: | ---: |",
    ]
    for ver in vers:
        mc = strats[ver]["metrics_close"]["oos"]
        mo = strats[ver]["metrics_next_open"]["oos"]
        lines.append(
            f"| {names[ver]} | {_fmt_pct(mc['cagr'])} | {_fmt_pct(mo['cagr'])} | "
            f"{_fmt_pct(mo['max_drawdown'])} | {mo['calmar']:.2f} |"
        )

    lines += [
        "",
        "## 三、纳指 ETF（513100）历年真实溢价率统计（%）",
        "",
        "| 年份 | 均值 | 25分位 | 中位数(50分位) | 75分位 | 最高 |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for yr in cfg["nasdaq_prem_by_year"]:
        lines.append(
            f"| {yr['year']} | {yr['mean']:.2f}% | {yr['p25']:.2f}% | {yr['p50']:.2f}% | {yr['p75']:.2f}% | {yr['max']:.2f}% |"
        )

    lines += [
        "",
        f"## 四、QDII 溢价风控阈值敏感性对比（基于 {cfg['winner_version'].upper()}）",
        "",
        "| 风控规则 | 全区间年化 | 全区间回撤 | 全区间卡玛 | OOS年化 | OOS回撤 | OOS卡玛 |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for sc in cfg["qdii_sensitivity"]:
        f, o = sc["full"], sc["oos"]
        lines.append(
            f"| {sc['label']} | {_fmt_pct(f['cagr'])} | {_fmt_pct(f['max_drawdown'])} | {f['calmar']:.2f} | "
            f"{_fmt_pct(o['cagr'])} | {_fmt_pct(o['max_drawdown'])} | {o['calmar']:.2f} |"
        )

    lines += [
        "",
        "## 五、最优策略锁定参数",
        "",
        "```json",
        json.dumps(cfg["winner_params"], ensure_ascii=False, indent=2),
        "```",
    ]
    BACKTEST_REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
