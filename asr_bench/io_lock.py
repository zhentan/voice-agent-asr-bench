"""Shared cross-process and cross-thread advisory file locks for harness I/O and GPU lifecycle."""

from __future__ import annotations

import fcntl
import os
import re
import tempfile
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

_HELD_LOCKS = threading.local()
_UNSAFE_LOCK_CHARS_RE = re.compile(r"[^A-Za-z0-9_.-]+")


def _thread_held_map() -> dict[str, int]:
    held = getattr(_HELD_LOCKS, "counts", None)
    if held is None:
        held = {}
        _HELD_LOCKS.counts = held
    return held


@contextmanager
def advisory_file_lock(lock_path: str | Path) -> Iterator[Path]:
    """Acquire an exclusive ``fcntl.flock`` lock on ``lock_path``.

    Re-entrant within the same thread for the exact same resolved path (avoiding
    self-deadlock when a locked read-merge-write calls ``write_json_atomic``),
    while strictly serializing across separate threads and separate processes.
    """
    resolved = Path(lock_path).expanduser().resolve()
    resolved.parent.mkdir(parents=True, exist_ok=True)
    key = str(resolved)
    held = _thread_held_map()
    count = held.get(key, 0)
    if count > 0:
        held[key] = count + 1
        try:
            yield resolved
        finally:
            held[key] = count
        return

    with open(resolved, "a+", encoding="utf-8") as lock_fh:
        fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
        held[key] = 1
        try:
            yield resolved
        finally:
            held.pop(key, None)
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)


def destination_lock_path(path: str | Path) -> Path:
    """Return canonical hidden lockfile path ``<parent>/.<name>.lock`` for ``path``."""
    target = Path(path).expanduser().resolve()
    return target.parent / f".{target.name}.lock"


@contextmanager
def destination_lock(path: str | Path) -> Iterator[Path]:
    """Acquire the shared exclusive per-destination lock for a results JSON path."""
    with advisory_file_lock(destination_lock_path(path)) as lock_file:
        yield lock_file


def default_gpu_lock_path(gpu_id: str = "0") -> Path:
    """Return canonical shared GPU/service lockfile path in ``XDG_RUNTIME_DIR`` or tempdir."""
    xdg = (os.environ.get("XDG_RUNTIME_DIR") or "").strip()
    base_dir = Path(xdg) if xdg and Path(xdg).is_dir() else Path(tempfile.gettempdir())
    safe_gpu = _UNSAFE_LOCK_CHARS_RE.sub("_", str(gpu_id).strip() or "0")
    return base_dir / f"asr-bench-gpu-{safe_gpu}.lock"


@contextmanager
def gpu_service_lock(gpu_id: str = "0", *, lock_path: str | Path | None = None) -> Iterator[Path]:
    """Acquire exclusive GPU/service lifecycle lock before checking service state."""
    target = Path(lock_path) if lock_path is not None else default_gpu_lock_path(gpu_id)
    with advisory_file_lock(target) as lock_file:
        yield lock_file
