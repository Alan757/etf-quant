"""Live production calculator for Strategy ⑦ (Dual-Core Pro) Entry Recommendation Index (0–100).

Formula: V2_DualAnchor_Val50_ema3 (strictly causal, orthogonal 3 pillars, dual-anchor 50% fixed economic/mean
anchor + 50% 5y=1260d smooth Normal Z-CDF + EMA(3)):
  - 50% ⑥ 母池股息利差 (dy_pct - cn10y, mid=+1.5%, scale=1.5%)   -> 长期赔率分 (val_odds_score)
  - 25% ② 250日均线降温 (-(nav_m4/MA250-1), mid=-8%, scale=10%)  \\
  - 25% ⑦ 整体250日均线降温 (-(nav7/MA250-1), mid=-7%, scale=8%)  -> 双腿均值 = 短期防坑分 (dd_safety_score)
  Total score = EMA(3) of (0.50 * p_val + 0.25 * p_m4 + 0.25 * p_c7)

Chain-links daily live equity returns from paper_trading/multi_equity_curve.csv onto the frozen
seed_daily baseline (reports/combo7_entry_index.json), and stores live pool_ds_med history idempotently
in paper_trading/combo7_entry_history.json.
"""

from __future__ import annotations

import json
import math
from typing import Any

import numpy as np
import pandas as pd

from etf_quant.config import PAPER_DIR, REPORTS_DIR
from etf_quant.io_utils import atomic_write_json

ENTRY_BASELINE_PATH = REPORTS_DIR / "combo7_entry_index.json"
ENTRY_LIVE_HISTORY_PATH = PAPER_DIR / "combo7_entry_history.json"
MAX_LIVE_TAIL_DAYS = 1500


def _norm_cdf_vec(z: np.ndarray) -> np.ndarray:
    """Standard Normal CDF using math.erf (zero scipy runtime dependency in production)."""
    sqrt2 = math.sqrt(2.0)
    out = np.full(len(z), np.nan, dtype=np.float64)
    for i, v in enumerate(z):
        if np.isfinite(v):
            out[i] = 0.5 * (1.0 + math.erf(float(v) / sqrt2))
    return out


def _fixed_cdf_series(s: pd.Series, mid: float, scale: float, clip: float = 3.0) -> pd.Series:
    """Strictly causal fixed economic/mean anchor mapped to [0, 100] via Normal CDF."""
    z = ((s - float(mid)) / float(scale)).clip(-clip, clip).to_numpy(dtype=np.float64)
    return pd.Series(_norm_cdf_vec(z) * 100.0, index=s.index)


def _transform_series(
    s: pd.Series,
    kind: str,
    window: int = 1260,
    min_periods: int = 252,
    *,
    anchor_mid: float | None = None,
    anchor_scale: float | None = None,
    anchor_weight: float = 0.5,
) -> pd.Series:
    """Strictly causal rolling transform mapped to [0, 100]."""
    if kind == "z_cdf":
        mu = s.rolling(window, min_periods=min_periods).mean()
        sd = s.rolling(window, min_periods=min_periods).std(ddof=1).replace(0.0, np.nan)
        z = ((s - mu) / sd).clip(-3.0, 3.0).to_numpy(dtype=np.float64)
        return pd.Series(_norm_cdf_vec(z) * 100.0, index=s.index)
    if kind == "dual_anchor":
        roll_s = _transform_series(s, "z_cdf", window, min_periods)
        if anchor_mid is not None and anchor_scale is not None and float(anchor_scale) > 0.0:
            aw = float(np.clip(anchor_weight, 0.0, 1.0))
            fix_s = _fixed_cdf_series(s, float(anchor_mid), float(anchor_scale))
            out = (1.0 - aw) * roll_s + aw * fix_s
            return out.where(roll_s.notna(), np.nan)
        return roll_s
    if kind == "pct":
        arr = s.to_numpy(dtype=np.float64)
        out = np.full(len(arr), np.nan, dtype=np.float64)
        for i in range(len(arr)):
            v = arr[i]
            if not np.isfinite(v):
                continue
            lo = max(0, i + 1 - window)
            win = arr[lo : i + 1]
            win = win[np.isfinite(win)]
            if len(win) < min_periods:
                continue
            out[i] = float(np.mean(win <= v) * 100.0)
        return pd.Series(out, index=s.index)
    if kind == "hybrid":
        return 0.5 * _transform_series(s, "pct", window, min_periods) + 0.5 * _transform_series(s, "z_cdf", window, min_periods)
    raise ValueError(f"Unsupported transform kind: {kind}")


def load_entry_index_baseline() -> dict[str, Any] | None:
    if not ENTRY_BASELINE_PATH.exists():
        return None
    try:
        return json.loads(ENTRY_BASELINE_PATH.read_text(encoding="utf-8"))
    except Exception:
        return None


def load_entry_index_public_ref() -> dict[str, Any] | None:
    """Return baseline metadata for web embedding WITHOUT the bulky raw seed_daily array."""
    base = load_entry_index_baseline()
    if not base:
        return None
    return {k: v for k, v in base.items() if k != "seed_daily"}


def _load_hs300_state_fallback() -> dict[str, Any] | None:
    try:
        from etf_quant.hs300_div_model import HS300_STATE_PATH

        p = HS300_STATE_PATH
    except Exception:
        p = PAPER_DIR / "hs300_div_state.json"
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


def _extract_live_pool_ds_med(hs_live: dict[str, Any] | None, fallback: float) -> tuple[float, float | None, float | None]:
    """Extract active-pool median (div_spread, dy_pct, cn10y) from HS300-Pro live state/result."""
    if not hs_live:
        return float(fallback), None, None
    sigs = hs_live.get("signals") or []
    macro = hs_live.get("macro") or {}
    cn10y = macro.get("cn10y")
    cn10y_f = float(cn10y) if cn10y is not None and np.isfinite(float(cn10y)) else None

    dys = [
        float(s["dy_pct"])
        for s in sigs
        if s.get("dy_pct") is not None and np.isfinite(float(s["dy_pct"]))
    ]
    dy_med = float(np.median(dys)) if dys else None

    ds_vals = [
        float(s["div_spread"])
        for s in sigs
        if s.get("div_spread") is not None and np.isfinite(float(s["div_spread"]))
    ]
    if ds_vals:
        return round(float(np.median(ds_vals)), 3), (round(dy_med, 2) if dy_med is not None else None), cn10y_f
    if dy_med is not None and cn10y_f is not None:
        return round(dy_med - cn10y_f, 3), round(dy_med, 2), cn10y_f
    return float(fallback), (round(dy_med, 2) if dy_med is not None else None), cn10y_f


def _resolve_tier(score: float, tier_defs: list[dict[str, Any]]) -> dict[str, Any]:
    for t in tier_defs:
        lo = float(t["min"])
        hi = float(t["max"])
        if hi >= 100.0:
            if lo <= score <= hi + 1e-6:
                return dict(t)
        elif lo <= score < hi:
            return dict(t)
    return dict(tier_defs[-1]) if tier_defs else {}


def _load_live_tail() -> dict[str, float]:
    if not ENTRY_LIVE_HISTORY_PATH.exists():
        return {}
    try:
        raw = json.loads(ENTRY_LIVE_HISTORY_PATH.read_text(encoding="utf-8"))
        items = raw.get("pool_ds_med_by_date") or {}
        out: dict[str, float] = {}
        for k, v in items.items():
            try:
                fv = float(v)
                if np.isfinite(fv):
                    out[str(k)[:10]] = round(fv, 3)
            except Exception:
                continue
        return out
    except Exception:
        return {}


def _save_live_tail(tail_map: dict[str, float], last_date: str) -> None:
    keys = sorted(tail_map.keys())[-MAX_LIVE_TAIL_DAYS:]
    trimmed = {k: round(float(tail_map[k]), 3) for k in keys}
    payload = {
        "updated_date": last_date,
        "pool_ds_med_by_date": trimmed,
    }
    atomic_write_json(ENTRY_LIVE_HISTORY_PATH, payload, indent=2, ensure_ascii=False)


def _pillar_plain_note(kind: str, score: float) -> str:
    if kind == "pool_ds":
        if score >= 70:
            return "估值偏便宜·安全垫厚"
        if score >= 45:
            return "估值中性·股息合理"
        if score >= 30:
            return "估值略温·安全垫偏薄"
        return "估值偏贵·利差收窄"
    if kind == "c7_dd12":
        if score >= 65:
            return "折价明显"
        if score >= 30:
            return "小幅回撤"
        return "贴近前高"
    # MA250 coolness pillars
    if score >= 70:
        return "明显降温·不追高"
    if score >= 45:
        return "位置中性·节奏健康"
    if score >= 30:
        return "小幅偏热"
    return "短期偏热·防回调"


def _build_plain_explanations(
    score_r: float,
    delta_5d: float,
    tier: dict[str, Any],
    pillars_out: list[dict[str, Any]],
    tier_stats_full: dict[str, Any],
    tier_stats_recent: dict[str, Any],
    sub_odds: float,
    sub_safety: float,
) -> tuple[str, str, str]:
    """Generate crisp, human-readable Chinese explanations (why today / history / rule)."""
    if pillars_out:
        best_p = max(pillars_out, key=lambda x: x["score"])
        worst_p = min(pillars_out, key=lambda x: x["score"])
        trend_txt = (
            f"较5日前回升 {delta_5d:+.1f} 分"
            if delta_5d >= 1.5
            else (f"较5日前回落 {delta_5d:+.1f} 分" if delta_5d <= -1.5 else "较5日前基本持平")
        )
        if best_p["id"] == worst_p["id"]:
            reason = f"今日处于{tier.get('short_label', '')}（{score_r:.1f}分，{trend_txt}），各分项读数接近。"
        else:
            reason = (
                f"为什么是 {score_r:.1f} 分（{trend_txt}）："
                f"主要加分项是「{best_p['short_name']}」{best_p['raw_str']}（{best_p['score']:.0f}分，{best_p['plain_note']}）；"
                f"主要制约项是「{worst_p['short_name']}」{worst_p['raw_str']}（{worst_p['score']:.0f}分，{worst_p['plain_note']}）。"
                f"拆开看：长期赔率分 {sub_odds:.0f}、短期防坑分 {sub_safety:.0f}。"
            )
    else:
        reason = f"今日得分 {score_r:.1f}（{tier.get('short_label', '')}）。"

    h250 = tier_stats_full.get("h250") or {}
    h120 = tier_stats_full.get("h120") or {}
    lt = tier_stats_full.get("lifetime") or {}
    r250 = tier_stats_recent.get("h250") or {}
    if h250 and lt:
        recent_tail = f"，近8年该档1年胜率 {r250['win_rate']:.0f}%" if r250.get("win_rate") is not None else ""
        tr_mean = float(lt.get("trapped20_rec_mean_td", lt.get("hit_rec_mean_td", 0.0)))
        tr_med = float(lt.get("trapped20_rec_med_td", lt.get("hit_rec_med_td", 0.0)))
        p_tr20 = float(lt.get("p_trapped_20d", 0.0))
        hist = (
            f"18年同档位一把满仓实测：持有1年胜率 {h250['win_rate']:.1f}%（平均 {h250['mean_ret']:+.1f}%{recent_tail}），"
            f"总体均浮亏 {lt['mean_loss']:.2f}%，浮亏8%以上概率 {lt['p_loss_le8']:.1f}%，"
            f"被套概率 {p_tr20:.1f}%（连续20天不回本是被套），若被套回本平均 {tr_mean:.0f} 天（中位 {tr_med:.0f} 天）。"
        )
    elif h250 and h120:
        recent_tail = f"，近8年该档1年胜率 {r250['win_rate']:.0f}%" if r250.get("win_rate") is not None else ""
        hist = (
            f"18年同档位一把满仓实测：持有1年胜率 {h250['win_rate']:.1f}%（平均 {h250['mean_ret']:+.1f}%{recent_tail}），"
            f"前半年平均最大浮亏 {h120['mean_dd']:.2f}%，跌超8%概率 {h120['p_dd_le8']:.1f}%。"
        )
    else:
        hist = ""

    method = (
        "说明：0–100分采用「双核⑦/⑧通用温度计」（复用⑦双锚混合配方：⑥股息利差50%+②年线降温25%+⑦整体年线降温25%，EMA3），"
        "经18年与近8年OOS实测其预测力同时优于纯⑧打分，一分双表同时对应 ⑧中频Ultra 与 ⑦Pro 持股体验成绩单。"
        "按满仓原则直接跟策略⑦/⑧，现金完全跟随策略自身风控；18年回测显示偏热区持币等高分在1年/2年维度几乎全部跑输直接满仓。"
    )
    return reason, hist, method


def update_and_evaluate_entry_index(
    trade_date: str | None = None,
    eq_df: pd.DataFrame | None = None,
    hs_live: dict[str, Any] | None = None,
    *,
    persist: bool = False,
) -> dict[str, Any] | None:
    """Compute live Strategy ⑦ Entry Recommendation Index seamlessly chained onto frozen seed_daily."""
    base = load_entry_index_baseline()
    if not base:
        return None
    seed = base.get("seed_daily") or {}
    s_dates = [str(d)[:10] for d in (seed.get("dates") or [])]
    s_n7 = [float(v) for v in (seed.get("nav7") or [])]
    s_m4 = [float(v) for v in (seed.get("nav_m4") or [])]
    s_n6 = [float(v) for v in (seed.get("nav6") or [])]
    s_ds = [float(v) for v in (seed.get("pool_ds_med") or [])]
    if not s_dates or len(s_dates) != len(s_n7) or len(s_dates) != len(s_m4) or len(s_dates) != len(s_ds):
        return None
    if len(s_n6) != len(s_dates):
        s_n6 = list(s_n7)

    seed_last_d = s_dates[-1]
    if eq_df is None:
        eq_path = PAPER_DIR / "multi_equity_curve.csv"
        eq_df = pd.read_csv(eq_path) if (eq_path.exists() and eq_path.stat().st_size > 0) else pd.DataFrame()

    if hs_live is None:
        hs_live = _load_hs300_state_fallback()

    tail_ds_map = _load_live_tail()
    last_ds_val = float(s_ds[-1])
    live_ds_val, live_dy_med, live_cn10y = _extract_live_pool_ds_med(hs_live, last_ds_val)
    hs_sig_date = str((hs_live or {}).get("signal_date") or (hs_live or {}).get("last_signal_date") or "")[:10]
    target_ds_date = str(trade_date or hs_sig_date or "")[:10]

    # Chain-link live equity returns strictly after seed_last_d
    dates_out = list(s_dates)
    n7_out = list(s_n7)
    m4_out = list(s_m4)
    n6_out = list(s_n6)
    ds_out = list(s_ds)
    new_dates_added: list[str] = []

    if not eq_df.empty and "date" in eq_df.columns and "combo_m4_hs300_equity" in eq_df.columns and "m4_weekly_equity" in eq_df.columns:
        edf = eq_df.copy()
        edf["_d"] = edf["date"].astype(str).str[:10]
        edf = edf.drop_duplicates(subset=["_d"], keep="last").sort_values("_d")
        if trade_date:
            edf = edf[edf["_d"] <= str(trade_date)[:10]]

        has_n6_col = "hs300_div20_equity" in edf.columns
        eq_c7_map = {str(r["_d"]): float(r["combo_m4_hs300_equity"]) for _, r in edf.iterrows() if float(r["combo_m4_hs300_equity"]) > 0}
        eq_m4_map = {str(r["_d"]): float(r["m4_weekly_equity"]) for _, r in edf.iterrows() if float(r["m4_weekly_equity"]) > 0}
        eq_n6_map = {str(r["_d"]): float(r["hs300_div20_equity"]) for _, r in edf.iterrows() if has_n6_col and float(r["hs300_div20_equity"]) > 0}

        live_dates = sorted(d for d in eq_c7_map.keys() if d > seed_last_d)
        prev_d_c7 = seed_last_d if seed_last_d in eq_c7_map else None
        prev_d_m4 = seed_last_d if seed_last_d in eq_m4_map else None
        prev_d_n6 = seed_last_d if seed_last_d in eq_n6_map else None
        last_known_ds = last_ds_val

        min_tail_d = min(tail_ds_map.keys()) if (len(tail_ds_map) >= MAX_LIVE_TAIL_DAYS) else ""
        for d in live_dates:
            n7_out.append(n7_out[-1] * (eq_c7_map[d] / eq_c7_map[prev_d_c7]) if (prev_d_c7 and eq_c7_map.get(prev_d_c7, 0.0) > 0) else n7_out[-1])
            prev_d_c7 = d
            m4_out.append(m4_out[-1] * (eq_m4_map[d] / eq_m4_map[prev_d_m4]) if (prev_d_m4 and eq_m4_map.get(prev_d_m4, 0.0) > 0) else m4_out[-1])
            prev_d_m4 = d
            n6_out.append(n6_out[-1] * (eq_n6_map[d] / eq_n6_map[prev_d_n6]) if (prev_d_n6 and eq_n6_map.get(prev_d_n6, 0.0) > 0 and d in eq_n6_map) else n6_out[-1])
            if d in eq_n6_map:
                prev_d_n6 = d

            if d == target_ds_date and hs_live is not None:
                cur_ds = live_ds_val
                tail_ds_map[d] = round(cur_ds, 3)
                new_dates_added.append(d)
            elif d in tail_ds_map:
                cur_ds = float(tail_ds_map[d])
            elif d == hs_sig_date and hs_live is not None:
                cur_ds = live_ds_val
                tail_ds_map[d] = round(cur_ds, 3)
                new_dates_added.append(d)
            elif min_tail_d and d < min_tail_d:
                # Date was already rotated past MAX_LIVE_TAIL_DAYS; do not re-append constant s_ds[-1]
                cur_ds = last_known_ds
            else:
                cur_ds = last_known_ds
                tail_ds_map[d] = round(cur_ds, 3)
                new_dates_added.append(d)
            last_known_ds = cur_ds
            ds_out.append(cur_ds)
            dates_out.append(d)

    if persist and new_dates_added:
        _save_live_tail(tail_ds_map, dates_out[-1])

    # Build full series for exact transform & EMA(span) parity
    idx_s = pd.Index(dates_out)
    s_n7 = pd.Series(n7_out, index=idx_s, dtype=np.float64)
    s_m4 = pd.Series(m4_out, index=idx_s, dtype=np.float64)
    s_n6 = pd.Series(n6_out, index=idx_s, dtype=np.float64)
    s_ds = pd.Series(ds_out, index=idx_s, dtype=np.float64)

    ext250_7 = s_n7 / s_n7.rolling(250, min_periods=60).mean() - 1.0
    ext250_m4 = s_m4 / s_m4.rolling(250, min_periods=60).mean() - 1.0
    ext250_6 = s_n6 / s_n6.rolling(250, min_periods=60).mean() - 1.0
    dd250_7 = s_n7 / s_n7.rolling(250, min_periods=20).max() - 1.0

    win_d = int(base.get("window_days", 1260))
    min_p = int(base.get("min_periods", 252))
    tf_kind = str(base.get("transform", "z_cdf"))
    ema_span = int(base.get("ema_span", 3))

    pillars_cfg = list(base.get("pillars") or [])
    anchor_by_bk: dict[str, tuple[float | None, float | None, float]] = {}
    for pdef in pillars_cfg:
        bk = str(pdef.get("block_key", ""))
        am = pdef.get("anchor_mid")
        asc = pdef.get("anchor_scale")
        aw = pdef.get("anchor_weight", 0.5)
        anchor_by_bk[bk] = (
            float(am) if am is not None else None,
            float(asc) if asc is not None else None,
            float(aw) if aw is not None else 0.5,
        )

    def _tf(series: pd.Series, bk: str) -> pd.Series:
        am, asc, aw = anchor_by_bk.get(bk, (None, None, 0.5))
        return _transform_series(
            series,
            tf_kind,
            win_d,
            min_p,
            anchor_mid=am,
            anchor_scale=asc,
            anchor_weight=aw,
        )

    tblocks = {
        "B1_val": _tf(s_ds, "B1_val"),
        "B2_m4": _tf(-ext250_m4, "B2_m4"),
        "B3_d6": _tf(-ext250_6, "B3_d6"),
        "B4_c7": _tf(-ext250_7, "B4_c7"),
        "B5_dd": ((-dd250_7) / 0.12).clip(0.0, 1.0) * 100.0,
    }
    raw_map = {
        "B1_val": float(s_ds.iloc[-1]),
        "B2_m4": float(ext250_m4.iloc[-1] * 100.0),
        "B3_d6": float(ext250_6.iloc[-1] * 100.0),
        "B4_c7": float(ext250_7.iloc[-1] * 100.0),
        "B5_dd": float(dd250_7.iloc[-1] * 100.0),
    }

    tot_w = sum(float(p["weight"]) for p in pillars_cfg) or 1.0
    comp_series = None
    for pdef in pillars_cfg:
        bk = str(pdef.get("block_key", "B1_val"))
        term = tblocks[bk] * (float(pdef["weight"]) / tot_w)
        comp_series = term if comp_series is None else (comp_series + term)
    if comp_series is None or comp_series.dropna().empty:
        return None
    if ema_span > 1:
        comp_series = comp_series.ewm(span=ema_span, adjust=False, min_periods=1).mean()

    cur_sc = float(comp_series.iloc[-1])
    prev5_sc = float(comp_series.iloc[-6]) if len(comp_series) >= 6 else float(comp_series.iloc[0])
    raw_today = float(sum(float(tblocks[str(p["block_key"])].iloc[-1]) * (float(p["weight"]) / tot_w) for p in pillars_cfg))
    if not np.isfinite(cur_sc):
        return None

    score_r = round(cur_sc, 1)
    delta_5d = round(cur_sc - prev5_sc, 1) if np.isfinite(prev5_sc) else 0.0

    # Format weighted pillar objects with plain-language notes
    pillars_out: list[dict[str, Any]] = []
    odds_vals, safety_vals = [], []
    for pdef in pillars_cfg:
        bk = str(pdef["block_key"])
        kind = str(pdef.get("kind", ""))
        pval = float(tblocks[bk].iloc[-1]) if np.isfinite(tblocks[bk].iloc[-1]) else 50.0
        raw_v = raw_map[bk]
        if kind == "pool_ds":
            extra_s = f" · 股息中位{live_dy_med:.2f}%" if (live_dy_med is not None and len(new_dates_added) > 0 and dates_out[-1] == hs_sig_date) else ""
            raw_str = f"{raw_v:+.2f}%{extra_s}"
            detail = "⑥20股池股息率中位减10年国债收益率；越高越便宜"
            odds_vals.append(pval)
        elif kind == "m4_ext250":
            raw_str = f"{raw_v:+.2f}%"
            detail = "策略②较自身250日均线乖离；越低动量腿越冷静"
            safety_vals.append(pval)
        elif kind == "d6_ext250":
            raw_str = f"{raw_v:+.2f}%"
            detail = "策略⑥较自身250日均线乖离；越低高股息腿越冷静"
            safety_vals.append(pval)
        elif kind == "c7_ext250":
            raw_str = f"{raw_v:+.2f}%"
            detail = "策略⑦较自身250日均线乖离；越低代表越不追高"
            safety_vals.append(pval)
        else:
            raw_str = f"{raw_v:+.2f}%"
            detail = "策略⑦较近250日高点回撤；跌得越多折价越厚"
            safety_vals.append(pval)
        pillars_out.append({
            "id": pdef["id"],
            "block_key": bk,
            "name": pdef["name"],
            "short_name": pdef["short_name"],
            "weight_pct": round(float(pdef["weight"]) / tot_w * 100.0, 0),
            "raw_str": raw_str,
            "score": round(pval, 1),
            "plain_note": _pillar_plain_note(kind, pval),
            "detail": detail,
        })

    sub_odds = round(float(np.mean(odds_vals)), 1) if odds_vals else score_r
    sub_safety = round(float(np.mean(safety_vals)), 1) if safety_vals else score_r

    tier_defs = list(base.get("tier_defs") or [])
    tier = _resolve_tier(score_r, tier_defs)
    tid = tier.get("id", "")
    sc_obj = base.get("scorecard") or {}
    sc_full_map = {r["id"]: r for r in (sc_obj.get("full") or [])}
    sc_recent_map = {r["id"]: r for r in (sc_obj.get("recent") or [])}
    s8_full_map = {r["id"]: r for r in (sc_obj.get("s8_full") or [])}
    s8_recent_map = {r["id"]: r for r in (sc_obj.get("s8_recent") or [])}
    tier_stats_full = sc_full_map.get(tid) or {}
    tier_stats_recent = sc_recent_map.get(tid) or {}
    s8_tier_stats_full = s8_full_map.get(tid) or {}
    s8_tier_stats_recent = s8_recent_map.get(tid) or {}

    reason_summary, history_summary, method_oneliner = _build_plain_explanations(
        score_r, delta_5d, tier, pillars_out, tier_stats_full, tier_stats_recent, sub_odds, sub_safety
    )
    s8_history_summary = ""
    s8_h250 = s8_tier_stats_full.get("h250") or {}
    s8_lt = s8_tier_stats_full.get("lifetime") or {}
    s8_r250 = s8_tier_stats_recent.get("h250") or {}
    if s8_h250 and s8_lt:
        s8_recent_tail = f"，近8年该档1年胜率 {s8_r250['win_rate']:.0f}%" if s8_r250.get("win_rate") is not None else ""
        s8_tr_mean = float(s8_lt.get("trapped20_rec_mean_td", s8_lt.get("hit_rec_mean_td", 0.0)))
        s8_tr_med = float(s8_lt.get("trapped20_rec_med_td", s8_lt.get("hit_rec_med_td", 0.0)))
        s8_p_tr20 = float(s8_lt.get("p_trapped_20d", 0.0))
        s8_history_summary = (
            f"💎⑧中频Ultra 同档18年满仓实测：持有1年胜率 {s8_h250['win_rate']:.1f}%（平均 {s8_h250['mean_ret']:+.1f}%{s8_recent_tail}），"
            f"总体均浮亏 {s8_lt['mean_loss']:.2f}%，浮亏8%以上概率 {s8_lt['p_loss_le8']:.1f}%，"
            f"被套概率 {s8_p_tr20:.1f}%（连续20天不回本是被套），若被套回本平均 {s8_tr_mean:.0f} 天（中位 {s8_tr_med:.0f} 天）。"
        )

    return {
        "as_of_date": dates_out[-1],
        "formula_id": str(base.get("formula_id", "")),
        "formula_name": str(base.get("formula_name", "")),
        "formula_desc": str(base.get("formula_desc", "")),
        "transform": tf_kind,
        "ema_span": ema_span,
        "window_days": win_d,
        "score": score_r,
        "raw_today_score": round(raw_today, 1),
        "prev_5d_score": round(prev5_sc, 1) if np.isfinite(prev5_sc) else None,
        "delta_5d": delta_5d,
        "sub_scores": {
            "val_odds_label": "长期赔率分",
            "val_odds_score": sub_odds,
            "dd_safety_label": "短期防坑分",
            "dd_safety_score": sub_safety,
        },
        "dd250_7_pct": round(raw_map["B5_dd"], 2),
        "pool_ds_med": round(raw_map["B1_val"], 3),
        "pool_dy_med": live_dy_med,
        "cn10y": live_cn10y,
        "tier": tier,
        "tier_stats_full": tier_stats_full,
        "tier_stats_recent": tier_stats_recent,
        "s8_tier_stats_full": s8_tier_stats_full,
        "s8_tier_stats_recent": s8_tier_stats_recent,
        "pillars": pillars_out,
        "advice": str(tier.get("action_hint", "")),
        "reason_summary": reason_summary,
        "history_summary": history_summary,
        "s8_history_summary": s8_history_summary,
        "method_oneliner": method_oneliner,
        "live_tail_days": len(new_dates_added),
    }
