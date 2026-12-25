"""Thread-safe data-update health tracker with anti-spam 2-tier escalation."""

from __future__ import annotations

import threading
from datetime import datetime
from typing import Any

_LOCK = threading.Lock()
_RAW_ISSUES: list[dict[str, Any]] = []

BATCH_COMPONENTS: dict[str, str] = {
    "ah_kline": "策略④ 个股日K线更新失败",
    "ah_div": "策略④ 个股分红记录更新失败",
    "ah_fin": "策略④ 个股财报更新失败",
    "hs300_kline": "策略⑥ 个股日K线更新失败",
    "hs300_div": "策略⑥ 个股分红记录更新失败",
    "hs300_fin": "策略⑥ 个股财报更新失败",
}

BATCH_URGENT_THRESHOLD = 3


def reset_data_health() -> None:
    """Clear all recorded data-update issues for a fresh run."""
    with _LOCK:
        _RAW_ISSUES.clear()


def clear_data_issue(component: str, item_key: str | None = None) -> bool:
    """Remove recorded issue(s) for (component, item_key) after successful recovery."""
    comp_s = str(component)
    key_s = None if item_key is None else str(item_key)
    with _LOCK:
        before = len(_RAW_ISSUES)
        _RAW_ISSUES[:] = [
            it
            for it in _RAW_ISSUES
            if not (it["component"] == comp_s and (key_s is None or it["item_key"] == key_s))
        ]
        return len(_RAW_ISSUES) < before


def list_failed_item_keys(component: str) -> list[str]:
    """Return deduplicated item_keys currently recorded under component (preserving order)."""
    comp_s = str(component)
    with _LOCK:
        keys = [it["item_key"] for it in _RAW_ISSUES if it["component"] == comp_s and it["item_key"]]
    return list(dict.fromkeys(keys))


def is_date_stale(last_date_str: str, expected_date_str: str, max_lag_days: int = 3) -> bool:
    """Return True when last_date_str lags expected_date_str by more than max_lag_days calendar days."""
    s_last = str(last_date_str or "")[:10]
    s_exp = str(expected_date_str or "")[:10]
    if len(s_last) != 10:
        return True
    if len(s_exp) != 10:
        return False
    try:
        d_last = datetime.strptime(s_last, "%Y-%m-%d").date()
        d_exp = datetime.strptime(s_exp, "%Y-%m-%d").date()
        return (d_exp - d_last).days > max_lag_days
    except ValueError:
        return True


def record_data_issue(
    severity: str,
    component: str,
    title: str,
    detail: str,
    *,
    urgent: bool = False,
    item_key: str | None = None,
) -> None:
    """Record a data-update warning/error, deduplicating by (component, item_key) when provided."""
    sev = "ERROR" if str(severity).upper() == "ERROR" else "WARN"
    urg = bool(urgent)
    entry = {
        "severity": sev,
        "component": str(component),
        "title": str(title),
        "detail": str(detail),
        "urgent": urg,
        "item_key": str(item_key) if item_key is not None else "",
    }
    with _LOCK:
        if item_key is not None:
            key_s = str(item_key)
            for idx, old in enumerate(_RAW_ISSUES):
                if old["component"] == entry["component"] and old["item_key"] == key_s:
                    merged_urg = bool(old["urgent"] or urg)
                    merged_sev = "ERROR" if (old["severity"] == "ERROR" or sev == "ERROR" or merged_urg) else "WARN"
                    _RAW_ISSUES[idx] = {
                        **entry,
                        "severity": merged_sev,
                        "urgent": merged_urg,
                    }
                    return
        _RAW_ISSUES.append(entry)


def _format_sample_keys(keys: list[str], limit: int = 6) -> str:
    uniq = [k for k in dict.fromkeys(k for k in keys if k)]
    if not uniq:
        return ""
    if len(uniq) <= limit:
        return ", ".join(uniq)
    return f"{', '.join(uniq[:limit])} 等共{len(uniq)}只"


def summarize_data_health() -> dict[str, Any]:
    """Group and summarize all recorded issues with batch anti-spam escalation."""
    with _LOCK:
        raw = [dict(x) for x in _RAW_ISSUES]

    if not raw:
        return {
            "ok": True,
            "urgent_send": False,
            "urgent_count": 0,
            "warn_count": 0,
            "issues": [],
            "summary_line": "全部数据源更新正常",
        }

    grouped: dict[str, list[dict[str, Any]]] = {}
    for it in raw:
        grouped.setdefault(it["component"], []).append(it)

    summarized: list[dict[str, Any]] = []
    for comp, items in grouped.items():
        if comp in BATCH_COMPONENTS:
            count = len(items)
            sample = _format_sample_keys([x["item_key"] or x["title"] for x in items])
            any_urg = any(x["urgent"] for x in items)
            is_urg = any_urg or (count >= BATCH_URGENT_THRESHOLD)
            sev = "ERROR" if (is_urg or any(x["severity"] == "ERROR" for x in items)) else "WARN"
            base_title = BATCH_COMPONENTS[comp]
            if count == 1 and any_urg and items[0].get("title"):
                title = str(items[0]["title"])
            elif any_urg and any("持仓" in str(x.get("title", "")) for x in items):
                title = f"🚨{base_title}（含主力持仓，共{count}只）"
            else:
                title = f"{base_title}({count}只)" if count > 1 else base_title
            first_detail = items[0]["detail"]
            if count == 1:
                detail = first_detail
            else:
                detail = f"影响标的: {sample}；已回退本地旧缓存（示例: {first_detail[:120]}）"
            summarized.append(
                {
                    "severity": sev,
                    "component": comp,
                    "title": title,
                    "detail": detail,
                    "urgent": is_urg,
                    "count": count,
                }
            )
            continue

        if len(items) == 1:
            one = items[0]
            summarized.append(
                {
                    "severity": one["severity"],
                    "component": comp,
                    "title": one["title"],
                    "detail": one["detail"],
                    "urgent": bool(one["urgent"]),
                    "count": 1,
                }
            )
        else:
            is_urg = any(x["urgent"] for x in items)
            sev = "ERROR" if (is_urg or any(x["severity"] == "ERROR" for x in items)) else "WARN"
            sample = _format_sample_keys([x["item_key"] or x["title"] for x in items])
            # Pick the highest-severity item title as base
            primary = next((x for x in items if x["urgent"]), items[0])
            title = f"{primary['title']}（共{len(items)}项）" if len(items) > 1 else primary["title"]
            detail = f"涉及: {sample}；{primary['detail'][:160]}"
            summarized.append(
                {
                    "severity": sev,
                    "component": comp,
                    "title": title,
                    "detail": detail,
                    "urgent": is_urg,
                    "count": len(items),
                }
            )

    # Sort urgent first, then ERROR before WARN, then component name
    summarized.sort(key=lambda x: (0 if x["urgent"] else 1, 0 if x["severity"] == "ERROR" else 1, x["component"]))
    urgent_list = [x for x in summarized if x["urgent"]]
    warn_list = [x for x in summarized if not x["urgent"]]

    if urgent_list:
        sline = f"存在 {len(urgent_list)} 项紧急异常" + (f"、{len(warn_list)} 项一般提示" if warn_list else "")
    elif warn_list:
        sline = f"无紧急异常（{len(warn_list)} 项一般提示）"
    else:
        sline = "全部数据源更新正常"

    return {
        "ok": len(urgent_list) == 0,
        "urgent_send": len(urgent_list) > 0,
        "urgent_count": len(urgent_list),
        "warn_count": len(warn_list),
        "issues": summarized,
        "summary_line": sline,
    }
