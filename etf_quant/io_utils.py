"""Shared thread-safe atomic I/O helpers and per-host circuit breaker."""

from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from typing import Any

import pandas as pd

_ATOMIC_REPLACE_LOCK = threading.Lock()


def atomic_replace(tmp_path: Path, dst_path: Path, *, retries: int = 3) -> None:
    """Replace dst_path with tmp_path atomically, retrying transient Windows file locks."""
    with _ATOMIC_REPLACE_LOCK:
        for attempt in range(retries):
            try:
                os.replace(tmp_path, dst_path)
                return
            except PermissionError:
                if attempt == retries - 1:
                    raise
                time.sleep(0.02 * (attempt + 1))


def atomic_to_csv(df: pd.DataFrame, path: Path) -> None:
    """Atomically write DataFrame to CSV via thread/pid-unique temp file + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        df.to_csv(tmp_path, index=False)
        atomic_replace(tmp_path, path)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def atomic_write_json(
    path: Path,
    payload: Any,
    *,
    indent: int | None = 2,
    ensure_ascii: bool = False,
) -> None:
    """Atomically write JSON payload via thread/pid-unique temp file + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        tmp_path.write_text(
            json.dumps(payload, ensure_ascii=ensure_ascii, indent=indent),
            encoding="utf-8",
        )
        atomic_replace(tmp_path, path)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def atomic_write_text(path: Path, text: str, *, encoding: str = "utf-8") -> None:
    """Atomically write UTF-8 text file via thread/pid-unique temp file + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        tmp_path.write_text(text, encoding=encoding)
        atomic_replace(tmp_path, path)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


class HostCircuitBreaker:
    """Thread-safe per-host circuit breaker with half-open cooldown recovery."""

    def __init__(self, label: str, *, threshold: int = 3, cooldown_sec: float = 45.0) -> None:
        self.label = label
        self.threshold = threshold
        self.cooldown_sec = cooldown_sec
        self._lock = threading.Lock()
        self._fails: dict[str, int] = {}
        self._until: dict[str, float] = {}

    def reset(self) -> None:
        with self._lock:
            self._fails.clear()
            self._until.clear()

    def is_open(self, host: str, *, threshold: int | None = None) -> bool:
        lim = self.threshold if threshold is None else threshold
        with self._lock:
            if self._fails.get(host, 0) < lim:
                return False
            cd = self._until.get(host, 0.0)
            if cd > 0.0 and time.time() >= cd:
                self._fails[host] = 0
                self._until.pop(host, None)
                return False
            return True

    def record_ok(self, host: str) -> None:
        with self._lock:
            self._fails[host] = 0
            self._until.pop(host, None)

    def record_fail(self, host: str, *, threshold: int | None = None) -> None:
        lim = self.threshold if threshold is None else threshold
        with self._lock:
            cnt = self._fails.get(host, 0) + 1
            self._fails[host] = cnt
            if cnt == lim:
                self._until[host] = time.time() + self.cooldown_sec
                print(
                    f"Warning: [{self.label}] circuit breaker OPENED for '{host}' "
                    f"after {lim} failures (cooldown {self.cooldown_sec:.0f}s)."
                )
