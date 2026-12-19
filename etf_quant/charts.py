"""Generate high-resolution static PNG holdings-timeline charts (including Cash) in reports/."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from etf_quant.config import BACKTEST_RESULTS_PATH, ETF_MAP, REPORTS_DIR, ensure_dirs
from etf_quant.data_fetcher import align_benchmark_nav, fetch_nasdaq_index_history

# Consistent, high-contrast color map shared across PNGs and HTML dashboard
ASSET_COLORS: dict[str, str] = {
    "CASH": "#cbd5e1",
    "sh518880": "#eab308",  # 黄金ETF
    "sh513100": "#6366f1",  # 纳指ETF
    "sh513500": "#3b82f6",  # 标普500ETF
    "sh513050": "#a855f7",  # 中概互联网ETF
    "sh510880": "#f97316",  # 红利ETF / 上证红利
    "sh515180": "#10b981",  # 中证红利ETF
    "sh512880": "#ef4444",  # 证券ETF
    "sz159915": "#22c55e",  # 创业板ETF
    "sh512100": "#06b6d4",  # 中证1000ETF
    "sh510500": "#14b8a6",  # 中证500ETF
    "sh510300": "#1d4ed8",  # 沪深300ETF
    "sh511220": "#64748b",  # 城投债ETF
    "sh511880": "#0ea5e9",  # 银华日利ETF
    "sh511360": "#0284c7",  # 短融ETF
}


def _configure_cjk_font() -> None:
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "PingFang SC", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False


def _asset_label(code: str, avg_pct: float) -> str:
    if code == "CASH":
        return f"现金 Cash ({avg_pct:.1f}%)"
    name = ETF_MAP[code].name if code in ETF_MAP else ("中证红利ETF" if code == "sh515180" else code)
    return f"{name} {code[2:]} ({avg_pct:.1f}%)"


def _draw_stacked_alloc(
    ax: plt.Axes,
    dt_index: pd.DatetimeIndex,
    weights_dict: dict[str, list[float]],
    ordered_codes: list[str],
    splits: dict[str, list[str]],
) -> None:
    """Plot crisp 100% stacked daily allocation with Cash on top."""
    cum = np.zeros(len(dt_index), dtype=np.float64)
    for code in ordered_codes:
        arr = np.asarray(weights_dict[code], dtype=np.float64) * 100.0
        nxt = np.clip(cum + arr, 0.0, 100.0)
        avg_pct = float(np.mean(arr))
        color = ASSET_COLORS.get(code, "#94a3b8")
        ax.fill_between(
            dt_index,
            cum,
            nxt,
            step="post",
            color=color,
            alpha=0.92 if code != "CASH" else 0.78,
            linewidth=0.0,
            label=_asset_label(code, avg_pct),
        )
        cum = nxt

    for key, lbl in (("val", "验证集 Val"), ("oos", "样本外 OOS")):
        if key in splits and splits[key]:
            dt = pd.to_datetime(splits[key][0])
            ax.axvline(dt, color="#1e293b", linestyle="--", linewidth=1.1, alpha=0.85)

    ax.set_ylim(0, 100)
    ax.set_ylabel("仓位结构 (%)", fontsize=10, fontweight="bold")
    ax.grid(axis="y", linestyle=":", alpha=0.45)


MACRO_BUCKETS: list[tuple[str, str, list[str]]] = [
    ("黄金避险", "#eab308", ["sh518880"]),
    ("海外/中概", "#8b5cf6", ["sh513100", "sh513500", "sh513050"]),
    ("A股红利", "#f97316", ["sh510880"]),
    ("A股证券", "#ef4444", ["sh512880"]),
    ("A股宽基/成长", "#2563eb", ["sh510300", "sh510500", "sh512100", "sz159915"]),
    ("安全底座(货基/短融)", "#0ea5e9", ["sh511880", "sh511360", "sh511220"]),
    ("现金 Cash", "#cbd5e1", ["CASH"]),
]


def _lane_color(code: str) -> str:
    if code == "CASH":
        return "#64748b"
    return ASSET_COLORS.get(code, "#2563eb")


def plot_v4_holdings_timeline() -> Path:
    """Render reports/v4_holdings_timeline.png with 3 clear panels:
    1) V4 vs CSI 300 NAV
    2) Monthly 100% Macro-Bucket Stacked Bar Chart (5 Buckets + Cash)
    3) 11-Row Individual ETF & Cash Swimlane Chart (per-row bar height = weight%)
    """
    ensure_dirs()
    _configure_cjk_font()

    data = json.loads(BACKTEST_RESULTS_PATH.read_text(encoding="utf-8"))
    dates = pd.to_datetime(data["dates"])
    w_dict: dict[str, list[float]] = data["winner_daily_weights"]
    splits = data["splits"]

    w_df = pd.DataFrame(w_dict, index=dates)
    m_df = w_df.resample("MS").mean()  # Monthly mean weights (exact sum = 1.0)
    m_x = mdates.date2num(m_df.index + pd.Timedelta(days=14))

    etf_codes = [c for c in w_dict.keys() if c != "CASH"]
    etf_codes.sort(key=lambda c: float(w_df[c].mean()), reverse=True)
    lane_codes = ["CASH"] + etf_codes

    fig, (ax1, ax2, ax3) = plt.subplots(
        3,
        1,
        figsize=(16, 12.2),
        sharex=True,
        gridspec_kw={"height_ratios": [0.95, 1.05, 1.75]},
    )
    fig.patch.set_facecolor("#ffffff")

    # Panel 1: NAV
    w_ver = str(data.get("winner_version", "v4")).lower()
    win_nav = np.asarray(data.get("winner_nav", data.get(f"{w_ver}_nav", data["v4_nav"])), dtype=np.float64)
    bm_nav = np.asarray(data["bench_nav"], dtype=np.float64)
    nasdaq_nav = np.asarray(
        data["nasdaq_nav"] if "nasdaq_nav" in data else align_benchmark_nav(fetch_nasdaq_index_history(), pd.Index(data["dates"])),
        dtype=np.float64,
    )
    e513_nav = np.asarray(data["etf513100_nav"], dtype=np.float64) if "etf513100_nav" in data else None

    ax1.plot(dates, win_nav, color="#2563eb", linewidth=2.2, label=f"多资产最优 {w_ver.upper()} (全面跑赢纳指)")
    if e513_nav is not None:
        ax1.plot(dates, e513_nav, color="#f59e0b", linewidth=1.4, linestyle=":", label="静态纳指ETF (513100)")
    ax1.plot(dates, nasdaq_nav, color="#8b5cf6", linewidth=1.5, linestyle="-.", label="纳斯达克指数 (IXIC)")
    ax1.plot(dates, bm_nav, color="#94a3b8", linewidth=1.3, linestyle="--", label="沪深300基准")
    top_y1 = float(max(np.max(win_nav), np.max(nasdaq_nav))) * 0.96
    for key, lbl in (("val", "验证集 Val"), ("oos", "样本外 OOS")):
        if key in splits and splits[key]:
            dt = pd.to_datetime(splits[key][0])
            ax1.axvline(dt, color="#1e293b", linestyle="--", linewidth=1.1, alpha=0.8)
            ax1.text(dt, top_y1, f" {lbl}", fontsize=9.5, color="#1e293b", va="top")

    ax1.set_title(
        f"多资产最优策略 {w_ver.upper()}：净值 vs 纳指/513100/沪深300、月度大类与分标的泳道图（2017–2026）",
        fontsize=13.5,
        fontweight="bold",
        pad=10,
    )
    ax1.set_ylabel("累计净值", fontsize=10, fontweight="bold")
    ax1.legend(loc="upper left", frameon=True, fontsize=9.2, ncol=2)
    ax1.grid(True, linestyle=":", alpha=0.5)

    # Panel 2: Monthly 100% Macro-Bucket Stacked Bars
    bottom = np.zeros(len(m_df), dtype=np.float64)
    for b_name, b_col, b_codes in MACRO_BUCKETS:
        cols_in = [c for c in b_codes if c in m_df.columns]
        vals = m_df[cols_in].sum(axis=1).to_numpy() * 100.0 if cols_in else np.zeros(len(m_df))
        avg_full = float(w_df[cols_in].sum(axis=1).mean() * 100.0) if cols_in else 0.0
        edge = "#94a3b8" if b_name == "现金 Cash" else "#ffffff"
        ax2.bar(
            m_x,
            vals,
            bottom=bottom,
            width=24.0,
            color=b_col,
            edgecolor=edge,
            linewidth=0.35,
            label=f"{b_name} ({avg_full:.1f}%)",
        )
        bottom += vals

    for key in ("val", "oos"):
        if key in splits and splits[key]:
            ax2.axvline(pd.to_datetime(splits[key][0]), color="#1e293b", linestyle="--", linewidth=1.1, alpha=0.85)
    ax2.set_ylim(0, 100)
    ax2.set_ylabel("月均大类仓位 (%)", fontsize=10, fontweight="bold")
    ax2.grid(axis="y", linestyle=":", alpha=0.45)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.04), ncol=7, frameon=True, fontsize=8.8)

    # Panel 3: 11-Row Labeled Swimlane Timeline
    n_lanes = len(lane_codes)
    y_labels: list[str] = []
    y_ticks: list[int] = []
    for idx, code in enumerate(lane_codes):
        y_pos = n_lanes - 1 - idx
        y_ticks.append(y_pos)
        avg_pct = float(w_df[code].mean() * 100.0)
        y_labels.append(_asset_label(code, avg_pct))

        # Subtle lane background track
        ax3.axhspan(y_pos - 0.38, y_pos + 0.38, color="#f1f5f9" if idx % 2 == 0 else "#f8fafc", zorder=0)
        ax3.axhline(y_pos - 0.38, color="#cbd5e1", linewidth=0.5, zorder=1)

        vals = m_df[code].to_numpy() * 0.76
        ax3.bar(
            m_x,
            vals,
            bottom=y_pos - 0.38,
            width=25.0,
            color=_lane_color(code),
            alpha=0.88 if code == "CASH" else 0.94,
            linewidth=0.0,
            zorder=2,
        )

    for key in ("val", "oos"):
        if key in splits and splits[key]:
            ax3.axvline(pd.to_datetime(splits[key][0]), color="#1e293b", linestyle="--", linewidth=1.1, alpha=0.85, zorder=3)

    ax3.set_yticks(y_ticks)
    ax3.set_yticklabels(y_labels, fontsize=9.5, fontweight="bold")
    ax3.set_ylim(-0.55, n_lanes - 0.45)
    ax3.set_ylabel("分标的持仓泳道\n(柱高=仓位0~100%)", fontsize=10, fontweight="bold")
    ax3.xaxis.set_major_locator(mdates.YearLocator())
    ax3.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax3.set_xlim(dates[0] - pd.Timedelta(days=10), dates[-1] + pd.Timedelta(days=15))

    plt.tight_layout()
    plt.subplots_adjust(hspace=0.16)
    out_path = REPORTS_DIR / "v4_holdings_timeline.png"
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    alt_path = REPORTS_DIR / "multi_asset_winner_timeline.png"
    fig.savefig(alt_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_d4_holdings_timeline() -> Path:
    """Render reports/d4_holdings_timeline.png showing D4 NAV + daily 515180/510880/Cash allocation."""
    ensure_dirs()
    _configure_cjk_font()

    div_path = REPORTS_DIR / "dividend_pair_results.json"
    data = json.loads(div_path.read_text(encoding="utf-8"))
    dates = pd.to_datetime(data["dates"])
    w_dict: dict[str, list[float]] = data["d_best_daily_weights"]
    splits = data["splits"]
    dw = data.get("winner_version", "d4").upper()

    ordered = ["sh515180", "sh510880", "CASH"]

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(15, 8.2), sharex=True, gridspec_kw={"height_ratios": [1.05, 1.35]}
    )
    fig.patch.set_facecolor("#ffffff")

    d_nav = np.asarray(data["d_best_nav"], dtype=np.float64)
    d0_nav = np.asarray(data["d0_nav"], dtype=np.float64)
    v4_nav = np.asarray(data["v4_nav"], dtype=np.float64)
    ax1.plot(dates, d_nav, color="#10b981", linewidth=2.1, label=f"双红利最优 {dw} (RSI+BIAS逆势)")
    ax1.plot(dates, d0_nav, color="#f59e0b", linewidth=1.5, linestyle="--", label="双红利静态 50/50 基准 (D0)")
    ax1.plot(dates, v4_nav, color="#2563eb", linewidth=1.6, alpha=0.85, label="多资产最优 V4 (同区间对比)")

    for key, lbl in (("val", "验证集 Val"), ("oos", "样本外 OOS")):
        if key in splits and splits[key]:
            dt = pd.to_datetime(splits[key][0])
            ax1.axvline(dt, color="#1e293b", linestyle="--", linewidth=1.1, alpha=0.8)
            ax1.text(dt, float(np.max(v4_nav)) * 0.96, f" {lbl}", fontsize=9, color="#1e293b", va="top")

    ax1.set_title(f"双红利最优策略 {dw} (515180+510880)：历史净值与每日持仓结构（含现金，2020–2026）", fontsize=13, fontweight="bold", pad=10)
    ax1.set_ylabel("累计净值", fontsize=10, fontweight="bold")
    ax1.legend(loc="upper left", frameon=True, fontsize=9.5)
    ax1.grid(True, linestyle=":", alpha=0.5)

    _draw_stacked_alloc(ax2, dates, w_dict, ordered, splits)
    ax2.xaxis.set_major_locator(mdates.YearLocator())
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax2.set_xlim(dates[0], dates[-1])
    ax2.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.10),
        ncol=3,
        frameon=True,
        fontsize=9.5,
    )

    plt.tight_layout()
    out_path = REPORTS_DIR / "d4_holdings_timeline.png"
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_v4_monthly_comparison() -> Path:
    """Render reports/v4_monthly_comparison.png showing daily V4 vs 100-path random-month-end V4M."""
    ensure_dirs()
    _configure_cjk_font()

    res_path = REPORTS_DIR / "v4_monthly_results.json"
    data = json.loads(res_path.read_text(encoding="utf-8"))
    dates = pd.to_datetime(data["dates"])
    splits = data["splits"]

    fig = plt.figure(figsize=(15.5, 9.6))
    fig.patch.set_facecolor("#ffffff")
    gs = fig.add_gridspec(2, 2, height_ratios=[1.35, 1.0], hspace=0.28, wspace=0.20)

    ax_top = fig.add_subplot(gs[0, :])
    v4_nav = np.asarray(data["daily_v4_nav"], dtype=np.float64)
    p10 = np.asarray(data["v4m_pure_p10"], dtype=np.float64)
    p50 = np.asarray(data["v4m_pure_p50"], dtype=np.float64)
    p90 = np.asarray(data["v4m_pure_p90"], dtype=np.float64)
    g50 = np.asarray(data["v4m_guard_p50"], dtype=np.float64)
    o50 = np.asarray(data["old_v4_monthly_p50"], dtype=np.float64)
    bm = np.asarray(data["csi300_nav"], dtype=np.float64)
    nasdaq_nav = np.asarray(
        align_benchmark_nav(fetch_nasdaq_index_history(), pd.Index(data["dates"])),
        dtype=np.float64,
    )

    ax_top.fill_between(dates, p10, p90, color="#10b981", alpha=0.18, label="V4M-Pure 100条随机月末路径 P10~P90 区间")
    ax_top.plot(dates, p50, color="#10b981", linewidth=2.2, label="新训练 V4M-Pure (纯月末随机1天·中位数)")
    ax_top.plot(dates, g50, color="#f59e0b", linewidth=1.8, label="新训练 V4M-Guard (月末+极端破位止损·中位数)")
    ax_top.plot(dates, o50, color="#a855f7", linewidth=1.4, linestyle=":", label="原V4参数直接改月末(未重训对照)")
    ax_top.plot(dates, v4_nav, color="#2563eb", linewidth=2.2, label="当前日频最优 V4 (每日尾盘跟踪)")
    ax_top.plot(dates, bm, color="#94a3b8", linewidth=1.3, linestyle="--", label="沪深300基准")
    ax_top.plot(dates, nasdaq_nav, color="#8b5cf6", linewidth=1.5, linestyle="-.", label="纳斯达克指数 (IXIC)")

    top_y_m = float(max(np.max(v4_nav), np.max(nasdaq_nav))) * 0.96
    for key, lbl in (("val", "验证集 Val"), ("oos", "样本外 OOS")):
        if key in splits and splits[key]:
            dt = pd.to_datetime(splits[key][0])
            ax_top.axvline(dt, color="#1e293b", linestyle="--", linewidth=1.1, alpha=0.8)
            ax_top.text(dt, top_y_m, f" {lbl}", fontsize=9.5, color="#1e293b", va="top")

    ax_top.set_title("多资产 V4：月末随机一天调仓（100次蒙特卡洛模拟）vs 每日尾盘调仓（2017–2026）", fontsize=13.5, fontweight="bold", pad=10)
    ax_top.set_ylabel("累计净值", fontsize=10, fontweight="bold")
    ax_top.xaxis.set_major_locator(mdates.YearLocator())
    ax_top.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax_top.legend(loc="upper left", frameon=True, fontsize=8.8, ncol=2)
    ax_top.grid(True, linestyle=":", alpha=0.5)

    # Bottom left & right: Full CAGR & OOS CAGR histograms across 100 random month-end paths
    summary = data["summary"]
    daily_full_cagr = float(summary["daily_v4"]["close"]["full"]["cagr"]) * 100.0
    daily_oos_cagr = float(summary["daily_v4"]["close"]["oos"]["cagr"]) * 100.0

    nq_full_cagr = ((nasdaq_nav[-1] / nasdaq_nav[0]) ** (252.0 / len(nasdaq_nav)) - 1.0) * 100.0
    oos_start = splits["oos"][0] if splits.get("oos") else data["dates"][0]
    oos_idx = int(np.searchsorted(np.asarray(data["dates"]), oos_start))
    oos_sub = nasdaq_nav[oos_idx:]
    nq_oos_cagr = ((oos_sub[-1] / oos_sub[0]) ** (252.0 / max(len(oos_sub), 1)) - 1.0) * 100.0

    for ax, vals_raw, ref_val, nq_val, title_txt in (
        (
            fig.add_subplot(gs[1, 0]),
            data["v4m_pure_full_cagrs"],
            daily_full_cagr,
            nq_full_cagr,
            "全区间 (2017–2026) 100条随机月末年化分布 (%)",
        ),
        (
            fig.add_subplot(gs[1, 1]),
            data["v4m_pure_oos_cagrs"],
            daily_oos_cagr,
            nq_oos_cagr,
            "样本外 OOS (2024.7–2026) 100条随机月末年化分布 (%)",
        ),
    ):
        vals = np.asarray(vals_raw, dtype=np.float64) * 100.0
        ax.hist(vals, bins=14, color="#10b981", alpha=0.72, edgecolor="#065f46")
        med = float(np.median(vals))
        p10_v = float(np.quantile(vals, 0.10))
        p90_v = float(np.quantile(vals, 0.90))
        ax.axvline(med, color="#065f46", linewidth=2.0, linestyle="-", label=f"V4M中位数: {med:.2f}% (P10~P90: {p10_v:.1f}~{p90_v:.1f}%)")
        ax.axvline(ref_val, color="#2563eb", linewidth=2.0, linestyle="--", label=f"日频V4基准: {ref_val:.2f}%")
        ax.axvline(nq_val, color="#8b5cf6", linewidth=1.8, linestyle="-.", label=f"纳斯达克(IXIC): {nq_val:.2f}%")
        ax.set_title(title_txt, fontsize=11, fontweight="bold")
        ax.set_xlabel("年化收益率 (%)", fontsize=9.5)
        ax.set_ylabel("路径数量", fontsize=9.5)
        ax.legend(loc="upper left", fontsize=8.8, frameon=True)
        ax.grid(axis="y", linestyle=":", alpha=0.45)

    out_path = REPORTS_DIR / "v4_monthly_comparison.png"
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_csi_dividend_arena() -> Path:
    """Render reports/csi_dividend_arena.png (3 panels: NAV, Monthly Index+Cash, PE/Crowding)."""
    ensure_dirs()
    _configure_cjk_font()

    res_path = REPORTS_DIR / "csi_dividend_results.json"
    data = json.loads(res_path.read_text(encoding="utf-8"))
    dates = pd.to_datetime(data["dates"])
    splits = data["splits"]
    sw = data["winner_version"].upper()
    ru = data["runner_up_version"].upper()

    fig, (ax1, ax2, ax3) = plt.subplots(
        3,
        1,
        figsize=(16, 11.2),
        sharex=True,
        gridspec_kw={"height_ratios": [1.15, 0.95, 0.95]},
    )
    fig.patch.set_facecolor("#ffffff")

    sbest_nav = np.asarray(data["s_best_nav"], dtype=np.float64)
    ru_nav = np.asarray(data["runner_up_nav"], dtype=np.float64)
    s0_nav = np.asarray(data["s0_nav"], dtype=np.float64)
    hs300_nav = np.asarray(data["hs300_nav"], dtype=np.float64) if "hs300_nav" in data else None
    nasdaq_nav = (
        np.asarray(data["nasdaq_nav"], dtype=np.float64)
        if "nasdaq_nav" in data
        else np.asarray(align_benchmark_nav(fetch_nasdaq_index_history(), pd.Index(data["dates"])), dtype=np.float64)
    )

    ax1.plot(dates, sbest_nav, color="#10b981", linewidth=2.2, label=f"中证红利最优 {sw} (12.5年全收益)")
    ax1.plot(dates, ru_nav, color="#3b82f6", linewidth=1.6, alpha=0.85, label=f"亚军策略 {ru}")
    ax1.plot(dates, s0_nav, color="#f59e0b", linewidth=1.6, linestyle="--", label="静态持有中证红利全收益 S0")
    if hs300_nav is not None:
        ax1.plot(dates, hs300_nav, color="#94a3b8", linewidth=1.4, linestyle="--", label="沪深300基准 (H00300)")
    ax1.plot(dates, nasdaq_nav, color="#8b5cf6", linewidth=1.6, linestyle="-.", label="纳斯达克指数 (IXIC)")

    top_y_div = float(max(np.max(sbest_nav), np.max(nasdaq_nav))) * 0.96
    for key, lbl in (("val", "验证集 Val"), ("oos", "样本外 OOS")):
        if key in splits and splits[key]:
            dt = pd.to_datetime(splits[key][0])
            ax1.axvline(dt, color="#1e293b", linestyle="--", linewidth=1.1, alpha=0.8)
            ax1.text(dt, top_y_div, f" {lbl}", fontsize=9.5, color="#1e293b", va="top")

    ax1.set_title(
        f"中证红利全收益指数 (H00922) 发散+融合研究：净值 vs 双基准、月度仓位(含现金)与信号（2014–2026）",
        fontsize=13.5,
        fontweight="bold",
        pad=10,
    )
    ax1.set_ylabel("累计净值", fontsize=10, fontweight="bold")
    ax1.legend(loc="upper left", frameon=True, fontsize=9.2, ncol=2)
    ax1.grid(True, linestyle=":", alpha=0.5)

    # Panel 2: Monthly 100% Stacked (H00922 vs Cash)
    w_df = pd.DataFrame(data["s_best_weights"], index=dates)
    m_df = w_df.resample("MS").mean()
    m_x = mdates.date2num(m_df.index + pd.Timedelta(days=14))
    h_vals = m_df["H00922"].to_numpy() * 100.0
    c_vals = m_df["CASH"].to_numpy() * 100.0
    h_avg = float(w_df["H00922"].mean() * 100.0)
    c_avg = float(w_df["CASH"].mean() * 100.0)

    ax2.bar(m_x, h_vals, width=24.0, color="#10b981", edgecolor="#ffffff", linewidth=0.35, label=f"持有中证红利 H00922 ({h_avg:.1f}%)")
    ax2.bar(m_x, c_vals, bottom=h_vals, width=24.0, color="#cbd5e1", edgecolor="#94a3b8", linewidth=0.35, label=f"现金 Cash ({c_avg:.1f}%)")
    for key in ("val", "oos"):
        if key in splits and splits[key]:
            ax2.axvline(pd.to_datetime(splits[key][0]), color="#1e293b", linestyle="--", linewidth=1.1, alpha=0.85)
    ax2.set_ylim(0, 100)
    ax2.set_ylabel("月均仓位 (%)", fontsize=10, fontweight="bold")
    ax2.legend(loc="upper right", frameon=True, fontsize=9.2, ncol=2)
    ax2.grid(axis="y", linestyle=":", alpha=0.45)

    # Panel 3: PE-TTM percentile & Crowding percentile + Cash defense background shading
    pe_pct = np.asarray(data["pe_pct"], dtype=np.float64) * 100.0
    cr_pct = np.asarray(data["crowd_pct"], dtype=np.float64) * 100.0
    is_def = w_df["H00922"].to_numpy() < 0.50
    ax3.fill_between(dates, 0, 100, where=is_def, color="#cbd5e1", alpha=0.45, label="减仓/空仓防御区间 (仓位<50%)")
    ax3.plot(dates, pe_pct, color="#2563eb", linewidth=1.4, label="PE-TTM 3年滚动分位 (%)")
    ax3.plot(dates, cr_pct, color="#f97316", linewidth=1.2, alpha=0.85, label="成交额占比拥挤度分位 (%)")
    ax3.axhline(85, color="#ef4444", linestyle=":", linewidth=1.0, alpha=0.8)
    for key in ("val", "oos"):
        if key in splits and splits[key]:
            ax3.axvline(pd.to_datetime(splits[key][0]), color="#1e293b", linestyle="--", linewidth=1.1, alpha=0.85)

    ax3.set_ylim(0, 100)
    ax3.set_ylabel("历史分位 (%)", fontsize=10, fontweight="bold")
    ax3.xaxis.set_major_locator(mdates.YearLocator())
    ax3.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax3.set_xlim(dates[0], dates[-1])
    ax3.legend(loc="upper left", frameon=True, fontsize=9, ncol=3)
    ax3.grid(axis="y", linestyle=":", alpha=0.45)

    plt.tight_layout()
    plt.subplots_adjust(hspace=0.14)
    out_path = REPORTS_DIR / "csi_dividend_arena.png"
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out_path


def generate_all_holding_charts() -> tuple[Path, Path]:
    """Generate both V4 and D4 PNG holdings timelines."""
    p1 = plot_v4_holdings_timeline()
    p2 = plot_d4_holdings_timeline()
    return p1, p2


def plot_all_weather_comparison() -> Path:
    """Plot 4-panel Dual-Cadence All-Weather Arena chart (reports/all_weather_arena.png)."""
    _configure_cjk_font()
    res_path = REPORTS_DIR / "all_weather_results.json"
    data = json.loads(res_path.read_text(encoding="utf-8"))

    nc = data["nav_chart"]
    dates = pd.to_datetime(nc["dates"])
    dw_name = data["winners"]["daily"]["name"]
    ww_name = data["winners"]["weekly"]["name"]
    dw_fam = data["winners"]["daily"]["family"]
    ww_fam = data["winners"]["weekly"]["family"]
    dw_m = data["models"]["daily"][dw_fam]
    ww_m = data["models"]["weekly"][ww_fam]
    v6_m = data.get("baseline_v6_511360", {})
    ix_reg = data["benchmarks"]["ixic"]["regimes"]
    nq_reg = data["benchmarks"]["nq_513100"]["regimes"]

    fig = plt.figure(figsize=(15.5, 11.5), dpi=180)
    gs = fig.add_gridspec(3, 2, height_ratios=[2.1, 1.45, 1.35], hspace=0.32, wspace=0.16)

    # Panel 1 (top full width): Log-scale NAV curves
    ax1 = fig.add_subplot(gs[0, :])
    ax1.plot(dates, nc["daily_winner"], color="#ef4444", linewidth=2.2, label=f"日频冠军: {dw_name} (全期 {dw_m['full']['cagr']*100:.1f}% / OOS {dw_m['oos']['cagr']*100:.1f}%)")
    ax1.plot(dates, nc["weekly_winner"], color="#0ea5e9", linewidth=2.0, label=f"周频冠军: {ww_name} (全期 {ww_m['full']['cagr']*100:.1f}% / OOS {ww_m['oos']['cagr']*100:.1f}%)")
    if nc.get("v6_511360"):
        ax1.plot(dates, nc["v6_511360"], color="#f59e0b", linewidth=1.6, linestyle="--", alpha=0.9, label=f"上版 V6_511360 (全期 {v6_m['full']['cagr']*100:.1f}%)")
    ax1.plot(dates, nc["ixic"], color="#8b5cf6", linewidth=1.7, linestyle="-.", label=f"纳斯达克综指 IXIC (全期 {data['benchmarks']['ixic']['full']['cagr']*100:.1f}%)")
    ax1.plot(dates, nc["nq_513100"], color="#10b981", linewidth=1.3, linestyle=":", alpha=0.85, label="纳指ETF 513100 (含真实溢价)")
    ax1.plot(dates, nc["hs300"], color="#94a3b8", linewidth=1.2, linestyle="--", alpha=0.75, label="沪深300ETF 510300")
    ax1.set_yscale("log")
    oos_dt = pd.to_datetime(data["splits"]["oos_start"])
    ax1.axvline(oos_dt, color="#1e293b", linestyle="--", linewidth=1.2, alpha=0.85)
    y_top = float(max(max(nc["daily_winner"]), max(nc["weekly_winner"]), max(nc["ixic"]))) * 0.92
    ax1.text(oos_dt, y_top, "  盲测 OOS (2024-07起)", fontsize=9.5, color="#1e293b", va="top", fontweight="bold")
    ax1.set_title("全天候双频多资产策略竞技场：对数净值 vs V6_511360 / 纳指IXIC / 513100 / 沪深300 (2017–2026)", fontsize=13.5, fontweight="bold", pad=10)
    ax1.set_ylabel("累计净值 (对数刻度)", fontsize=10, fontweight="bold")
    ax1.legend(loc="upper left", frameon=True, fontsize=8.8, ncol=2)
    ax1.grid(True, which="both", linestyle=":", alpha=0.45)

    # Panel 2 (middle full width): 5-regime bull/bear total return grouped bars
    ax2 = fig.add_subplot(gs[1, :])
    reg_keys = ["r_2018_bear", "r_19_21_bull", "r_2022_bear", "r_23_24h1_val", "r_oos"]
    reg_labels = [ix_reg[k]["label"] for k in reg_keys]
    x = np.arange(len(reg_keys))
    w = 0.165
    series_list = [
        ("日频冠军", [dw_m["regimes"][k]["total_return"] * 100 for k in reg_keys], "#ef4444"),
        ("周频冠军", [ww_m["regimes"][k]["total_return"] * 100 for k in reg_keys], "#0ea5e9"),
        ("V6_511360", [v6_m["regimes"][k]["total_return"] * 100 for k in reg_keys] if v6_m else [0] * 5, "#f59e0b"),
        ("纳指IXIC", [ix_reg[k]["total_return"] * 100 for k in reg_keys], "#8b5cf6"),
        ("纳指ETF513100", [nq_reg[k]["total_return"] * 100 for k in reg_keys], "#10b981"),
    ]
    for idx, (lbl, vals, col) in enumerate(series_list):
        bars = ax2.bar(x + (idx - 2) * w, vals, width=w, color=col, alpha=0.9, label=lbl, edgecolor="#ffffff", linewidth=0.4)
        for b, v in zip(bars, vals):
            va = "bottom" if v >= 0 else "top"
            off = 1.5 if v >= 0 else -1.5
            ax2.text(b.get_x() + b.get_width() / 2, v + off, f"{v:+.0f}%", ha="center", va=va, fontsize=6.5, color="#1e293b", fontweight="bold")
    ax2.axhline(0, color="#334155", linewidth=0.9)
    ax2.set_xticks(x)
    ax2.set_xticklabels(reg_labels, fontsize=10, fontweight="bold")
    ax2.set_ylabel("区间累计收益 (%)", fontsize=10, fontweight="bold")
    ax2.set_title("牛熊五阶段表现对比：熊市抗跌 (2018 / 2022) + 牛市进攻 (2019–21) + 盲测 OOS (2024H2–26)", fontsize=12, fontweight="bold", pad=8)
    ax2.legend(loc="upper left", frameon=True, fontsize=8.8, ncol=5)
    ax2.grid(axis="y", linestyle=":", alpha=0.45)

    # Panel 3 & 4 (bottom left/right): Monthly macro holdings stack for Daily & Weekly winners
    def _plot_stack(ax: plt.Axes, rows: list[dict[str, Any]], title: str) -> None:
        if not rows:
            ax.set_title(title)
            return
        m_dt = pd.to_datetime([r["month"] + "-15" for r in rows])
        m_x = mdates.date2num(m_dt)
        cats = [
            ("us", "美股QDII (513100/513500)", "#8b5cf6"),
            ("gold", "黄金ETF (518880)", "#f59e0b"),
            ("a_div", "红利ETF (510880)", "#10b981"),
            ("a_other", "A股宽基/成长/中概", "#3b82f6"),
            ("bond", "短融ETF (511360)", "#06b6d4"),
            ("cash", "现金 (Cash)", "#cbd5e1"),
        ]
        bottom = np.zeros(len(rows), dtype=np.float64)
        for key, lbl, col in cats:
            vals = np.array([r[key] * 100.0 for r in rows], dtype=np.float64)
            ax.bar(m_x, vals, bottom=bottom, width=25.0, color=col, edgecolor="#ffffff", linewidth=0.2, label=lbl)
            bottom += vals
        ax.axvline(oos_dt, color="#1e293b", linestyle="--", linewidth=1.0, alpha=0.85)
        ax.set_ylim(0, 100)
        ax.set_ylabel("月均仓位 (%)", fontsize=9.5, fontweight="bold")
        ax.set_title(title, fontsize=11, fontweight="bold", pad=6)
        ax.xaxis.set_major_locator(mdates.YearLocator(2))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        ax.grid(axis="y", linestyle=":", alpha=0.4)

    ax3 = fig.add_subplot(gs[2, 0])
    ax4 = fig.add_subplot(gs[2, 1])
    _plot_stack(ax3, data["monthly_buckets"]["daily_winner"], f"日频冠军 ({dw_name}) 月度仓位结构 (含短融与现金)")
    _plot_stack(ax4, data["monthly_buckets"]["weekly_winner"], f"周频冠军 ({ww_name}) 月度仓位结构 (含短融与现金)")
    handles, labels = ax3.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=6, frameon=True, fontsize=8.5, bbox_to_anchor=(0.5, 0.005))

    fig.subplots_adjust(bottom=0.075, top=0.935)
    out_path = REPORTS_DIR / "all_weather_arena.png"
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_all_weather_winner_timelines() -> tuple[Path, Path]:
    """Generate dedicated 3-panel NAV + macro stack + swimlane PNGs for Daily (M1) & Weekly (M4) champions."""
    from etf_quant.all_weather import BEST_ALL_WEATHER_PATH, generate_all_weather_strategy
    from etf_quant.backtest import format_op_freq, run_backtest
    from etf_quant.config import OOS_START_DATE, TRAIN_START_DATE, VAL_START_DATE
    from etf_quant.data_fetcher import load_market_panel

    ensure_dirs()
    _configure_cjk_font()

    best_cfg = json.loads(BEST_ALL_WEATHER_PATH.read_text(encoding="utf-8"))
    panel = load_market_panel(use_cache=True, refresh_tail=False)
    ixic_df = fetch_nasdaq_index_history(start_date="2014-01-01", use_cache=True)

    tracks = (
        ("daily_winner", "日频冠军", "daily_winner_m1_timeline.png", "#ef4444"),
        ("weekly_winner", "周频冠军", "weekly_winner_m4_timeline.png", "#0ea5e9"),
    )
    splits = {
        "val": [VAL_START_DATE],
        "oos": [OOS_START_DATE],
    }
    outputs: list[Path] = []

    for cfg_key, track_label, filename, line_color in tracks:
        entry = best_cfg[cfg_key]
        strat = generate_all_weather_strategy(
            entry["family"], panel, entry["params"], cadence=entry["cadence"]
        )
        bt = run_backtest(panel, strat, mode="close", start_date=TRAIN_START_DATE)
        str_idx = bt.daily_df.index
        dates = pd.to_datetime(str_idx)

        raw_w = strat.weights.loc[str_idx]
        keep_cols = [c for c in raw_w.columns if float(raw_w[c].max()) > 1e-4]
        w_df = raw_w[keep_cols].copy()
        w_df.index = dates
        w_df["CASH"] = np.clip(1.0 - w_df.sum(axis=1), 0.0, 1.0)

        m_df = w_df.resample("MS").mean()
        m_x = mdates.date2num(m_df.index + pd.Timedelta(days=14))

        etf_codes = sorted(keep_cols, key=lambda c: float(w_df[c].mean()), reverse=True)
        lane_codes = ["CASH"] + etf_codes

        win_nav = bt.daily_df["nav"].to_numpy(dtype=np.float64)
        ixic_nav = np.asarray(align_benchmark_nav(ixic_df, str_idx), dtype=np.float64)
        e513_s = panel["close"]["sh513100"].reindex(str_idx).ffill().bfill()
        e513_nav = (e513_s / float(e513_s.iloc[0])).to_numpy(dtype=np.float64)
        bm_s = panel["close"]["sh510300"].reindex(str_idx).ffill().bfill()
        bm_nav = (bm_s / float(bm_s.iloc[0])).to_numpy(dtype=np.float64)

        full_m = entry["full"]
        oos_m = entry["oos"]
        delay_m = entry["delay_35"]
        op_txt = format_op_freq(full_m)

        fig, (ax1, ax2, ax3) = plt.subplots(
            3,
            1,
            figsize=(16, 12.2),
            dpi=180,
            sharex=True,
            gridspec_kw={"height_ratios": [0.95, 1.05, 1.75]},
        )
        fig.patch.set_facecolor("#ffffff")

        # Panel 1: NAV vs benchmarks
        ax1.plot(
            dates,
            win_nav,
            color=line_color,
            linewidth=2.2,
            label=f"{track_label} {entry['name']} (全期 {full_m['cagr']*100:.2f}% / OOS {oos_m['cagr']*100:.2f}%)",
        )
        ax1.plot(dates, e513_nav, color="#f59e0b", linewidth=1.4, linestyle=":", label="静态纳指ETF (513100)")
        ax1.plot(dates, ixic_nav, color="#8b5cf6", linewidth=1.5, linestyle="-.", label="纳斯达克指数 (IXIC)")
        ax1.plot(dates, bm_nav, color="#94a3b8", linewidth=1.3, linestyle="--", label="沪深300ETF (510300)")

        top_y1 = float(max(np.max(win_nav), np.max(ixic_nav), np.max(e513_nav))) * 0.96
        for key, lbl in (("val", "验证集 Val"), ("oos", "样本外 OOS")):
            dt = pd.to_datetime(splits[key][0])
            ax1.axvline(dt, color="#1e293b", linestyle="--", linewidth=1.1, alpha=0.8)
            ax1.text(dt, top_y1, f" {lbl}", fontsize=9.5, color="#1e293b", va="top")

        title_l1 = (
            f"{track_label} · {entry['name']} — 全期年化 {full_m['cagr']*100:.2f}% / 回撤 {full_m['max_drawdown']*100:.2f}% "
            f"| OOS {oos_m['cagr']*100:.2f}% / 回撤 {oos_m['max_drawdown']*100:.2f}%"
        )
        title_l2 = (
            f"35%延迟OOS(P50): {delay_m['oos_cagr_p50']*100:.2f}% | 平均操作间隔(展示): {op_txt} "
            f"| 最新持仓 ({entry['latest_date']}): {entry['latest_holding']}"
        )
        ax1.set_title(f"{title_l1}\n{title_l2}", fontsize=12.6, fontweight="bold", pad=10)
        ax1.set_ylabel("累计净值", fontsize=10, fontweight="bold")
        ax1.legend(loc="upper left", frameon=True, fontsize=9.0, ncol=2)
        ax1.grid(True, linestyle=":", alpha=0.5)

        # Panel 2: Monthly 100% Macro-Bucket Stacked Bars
        bottom = np.zeros(len(m_df), dtype=np.float64)
        for b_name, b_col, b_codes in MACRO_BUCKETS:
            cols_in = [c for c in b_codes if c in m_df.columns]
            vals = m_df[cols_in].sum(axis=1).to_numpy() * 100.0 if cols_in else np.zeros(len(m_df))
            avg_full = float(w_df[cols_in].sum(axis=1).mean() * 100.0) if cols_in else 0.0
            edge = "#94a3b8" if b_name == "现金 Cash" else "#ffffff"
            ax2.bar(
                m_x,
                vals,
                bottom=bottom,
                width=24.0,
                color=b_col,
                edgecolor=edge,
                linewidth=0.35,
                label=f"{b_name} ({avg_full:.1f}%)",
            )
            bottom += vals

        for key in ("val", "oos"):
            ax2.axvline(pd.to_datetime(splits[key][0]), color="#1e293b", linestyle="--", linewidth=1.1, alpha=0.85)
        ax2.set_ylim(0, 100)
        ax2.set_ylabel("月均大类仓位 (%)", fontsize=10, fontweight="bold")
        ax2.grid(axis="y", linestyle=":", alpha=0.45)
        ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.05), ncol=7, frameon=True, fontsize=8.6)

        # Panel 3: Per-Asset Labeled Swimlane Timeline
        n_lanes = len(lane_codes)
        y_labels: list[str] = []
        y_ticks: list[int] = []
        for idx, code in enumerate(lane_codes):
            y_pos = n_lanes - 1 - idx
            y_ticks.append(y_pos)
            avg_pct = float(w_df[code].mean() * 100.0)
            y_labels.append(_asset_label(code, avg_pct))

            ax3.axhspan(y_pos - 0.38, y_pos + 0.38, color="#f1f5f9" if idx % 2 == 0 else "#f8fafc", zorder=0)
            ax3.axhline(y_pos - 0.38, color="#cbd5e1", linewidth=0.5, zorder=1)

            vals = m_df[code].to_numpy() * 0.76
            ax3.bar(
                m_x,
                vals,
                bottom=y_pos - 0.38,
                width=25.0,
                color=_lane_color(code),
                alpha=0.88 if code == "CASH" else 0.94,
                linewidth=0.0,
                zorder=2,
            )

        for key in ("val", "oos"):
            ax3.axvline(pd.to_datetime(splits[key][0]), color="#1e293b", linestyle="--", linewidth=1.1, alpha=0.85, zorder=3)

        ax3.set_yticks(y_ticks)
        ax3.set_yticklabels(y_labels, fontsize=9.5, fontweight="bold")
        ax3.set_ylim(-0.55, n_lanes - 0.45)
        ax3.set_ylabel("分标的持仓泳道\n(柱高=仓位0~100%)", fontsize=10, fontweight="bold")
        ax3.xaxis.set_major_locator(mdates.YearLocator())
        ax3.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
        ax3.set_xlim(dates[0] - pd.Timedelta(days=10), dates[-1] + pd.Timedelta(days=15))

        plt.tight_layout()
        plt.subplots_adjust(hspace=0.20)
        out_path = REPORTS_DIR / filename
        fig.savefig(out_path, dpi=180, bbox_inches="tight")
        plt.close(fig)
        outputs.append(out_path)

    return outputs[0], outputs[1]


if __name__ == "__main__":
    p1, p2 = generate_all_holding_charts()
    print(f"Generated: {p1} ({p1.stat().st_size} bytes)")
    print(f"Generated: {p2} ({p2.stat().st_size} bytes)")
