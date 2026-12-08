"""Shared adapter interface, GPU/VRAM helpers, and systemd service lifecycle guard."""

from __future__ import annotations

import abc
import json
import os
import re
import subprocess
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping, Sequence

from asr_bench.schema import ModelSpec, PromptClip

DEFAULT_SERVICE_UNIT = "openrayneo-asr-vllm.service"
DEFAULT_ASR_VENV_BIN = Path.home() / ".local" / "share" / "openrayneo" / "asr-venv" / "bin"
JSON_RESULT_SENTINEL = "__ASR_BENCH_JSON__"

_HOME_PATH_RE = re.compile(r"(?:/home/[^/\s'\"]+|/Users/[^/\s'\"]+|/root(?=/|\b)|[A-Za-z]:\\Users\\[^\\\s'\"]+)")
_SECRET_RE = re.compile(r"(\bhf_[A-Za-z0-9]{6,}\b|\bgh[po]_[A-Za-z0-9]{6,}\b|\bBearer\s+\S+)")


@dataclass
class AdapterContext:
    """Execution parameters shared across all benchmark engine adapters."""

    gpu_id: str = "0"
    port: int = 8009
    repeats: int = 3
    asr_venv_bin: Path | None = None
    dataset_dir: Path | None = None
    timeout_s: float = 360.0


@dataclass
class AdapterRunResult:
    """Raw timing, resource, and transcript outputs returned by an engine adapter."""

    engine_version: str | None
    cold_load_s: float
    peak_vram_mib: int | None
    per_clip: list[dict[str, Any]]


class BaseAdapter(abc.ABC):
    """Abstract interface for a local ASR benchmark engine adapter."""

    engine: str = ""

    @abc.abstractmethod
    def run(
        self,
        spec: ModelSpec,
        clips: Sequence[PromptClip],
        ctx: AdapterContext,
    ) -> AdapterRunResult:
        """Load ``spec``, warm up on ``clips[0]``, and run timed inference across ``clips``."""

    def detect_version(self, ctx: AdapterContext) -> str | None:
        """Best-effort engine version detection."""
        del ctx
        return None


def gpu_env(gpu_id: str = "0", extra: Mapping[str, str] | None = None) -> dict[str, str]:
    """Build subprocess environment pinned to ``gpu_id`` via PCI_BUS_ID with loopback NO_PROXY."""
    env = os.environ.copy()
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    env["NO_PROXY"] = "127.0.0.1,localhost,::1"
    env["no_proxy"] = "127.0.0.1,localhost,::1"
    if extra:
        env.update(extra)
    return env


def resolve_asr_venv_bin(override: Path | str | None = None) -> Path | None:
    """Resolve the ASR virtualenv ``bin/`` directory from CLI flag, env var, or default path."""
    if override is not None:
        p = Path(override).expanduser().resolve()
        return p if p.is_dir() else None
    env_val = (os.environ.get("ASR_VENV_BIN") or "").strip()
    if env_val:
        p = Path(env_val).expanduser().resolve()
        return p if p.is_dir() else None
    return DEFAULT_ASR_VENV_BIN if DEFAULT_ASR_VENV_BIN.is_dir() else None


def sanitize_error_text(text: str, max_len: int = 400) -> str:
    """Strip host home paths and secret token patterns before storing errors in reports."""
    cleaned = _HOME_PATH_RE.sub("~", str(text or ""))
    cleaned = _SECRET_RE.sub("[REDACTED]", cleaned)
    cleaned = " ".join(cleaned.split())
    if len(cleaned) > max_len:
        return cleaned[: max_len - 3] + "..."
    return cleaned


def query_gpu_vram_mib(gpu_id: str = "0") -> int | None:
    """Query current GPU memory used (MiB) via ``nvidia-smi``, returning ``None`` if unavailable."""
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                f"--id={gpu_id}",
                "--query-gpu=memory.used",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
            stderr=subprocess.DEVNULL,
        ).strip()
        first_line = out.splitlines()[0].strip()
        return int(float(first_line))
    except Exception:
        return None


def query_gpu_info(gpu_id: str = "0") -> dict[str, Any]:
    """Query GPU name and total VRAM (MiB) via ``nvidia-smi`` for report ``hardware`` block."""
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                f"--id={gpu_id}",
                "--query-gpu=name,memory.total",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
            stderr=subprocess.DEVNULL,
        ).strip()
        first_line = out.splitlines()[0]
        name_part, _, mem_part = first_line.partition(",")
        gpu_name = name_part.strip() or "unknown"
        total_mib = int(float(mem_part.strip())) if mem_part.strip() else None
        return {
            "gpu_name": gpu_name,
            "gpu_vram_total_mib": total_mib,
            "gpu_index": str(gpu_id),
        }
    except Exception:
        return {
            "gpu_name": "unknown",
            "gpu_vram_total_mib": None,
            "gpu_index": str(gpu_id),
        }


class VramMonitor:
    """Background daemon poller tracking peak GPU VRAM MiB without blocking subprocess pipes."""

    def __init__(
        self,
        gpu_id: str = "0",
        interval_s: float = 0.3,
        query_fn: Callable[[str], int | None] = query_gpu_vram_mib,
    ) -> None:
        self._gpu_id = str(gpu_id)
        self._interval_s = max(0.05, float(interval_s))
        self._query_fn = query_fn
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.peak_mib: int | None = None

    def _sample(self) -> None:
        val = self._query_fn(self._gpu_id)
        if val is not None and (self.peak_mib is None or val > self.peak_mib):
            self.peak_mib = val

    def _loop(self) -> None:
        while not self._stop.wait(self._interval_s):
            self._sample()

    def start(self) -> VramMonitor:
        self._sample()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return self

    def stop(self) -> int | None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        return self.peak_mib

    def __enter__(self) -> VramMonitor:
        return self.start()

    def __exit__(self, exc_type, exc, tb) -> None:
        self.stop()


def service_is_active(unit: str = DEFAULT_SERVICE_UNIT) -> bool:
    """Return ``True`` iff the user systemd service ``unit`` is currently active."""
    try:
        rc = subprocess.run(
            ["systemctl", "--user", "is-active", "--quiet", unit],
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=5,
        ).returncode
        return rc == 0
    except OSError:
        return False


def set_service(unit: str, action: str) -> None:
    """Run ``systemctl --user <action> <unit>`` without raising on missing systemd."""
    try:
        subprocess.run(
            ["systemctl", "--user", action, unit],
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=30,
        )
    except OSError:
        pass


@contextmanager
def pause_asr_service(
    unit: str = DEFAULT_SERVICE_UNIT,
    *,
    skip: bool = False,
    settle_s: float = 2.0,
    check_fn: Callable[[str], bool] | None = None,
    set_fn: Callable[[str, str], None] | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> Iterator[bool]:
    """Pause ``openrayneo-asr-vllm.service`` while benchmarking; ALWAYS restore iff previously active."""
    if skip:
        yield False
        return
    is_active = check_fn or service_is_active
    control = set_fn or set_service
    was_active = bool(is_active(unit))
    if was_active:
        control(unit, "stop")
        if settle_s > 0:
            sleep_fn(settle_s)
    try:
        yield was_active
    finally:
        if was_active:
            control(unit, "start")


def parse_worker_json(stdout: str) -> dict[str, Any]:
    """Extract JSON payload emitted by a subprocess worker (preferring sentinel-prefixed line)."""
    lines = [line.strip() for line in (stdout or "").splitlines() if line.strip()]
    for line in reversed(lines):
        if line.startswith(JSON_RESULT_SENTINEL):
            return json.loads(line[len(JSON_RESULT_SENTINEL) :].strip())
    for line in reversed(lines):
        if line.startswith("{") and line.endswith("}"):
            try:
                return json.loads(line)
            except json.JSONDecodeError:
                continue
    raise RuntimeError("Worker subprocess did not emit a valid JSON result payload")


def run_json_worker(
    cmd: Sequence[str],
    payload: Mapping[str, Any],
    *,
    env: Mapping[str, str],
    gpu_id: str,
    timeout_s: float | None = None,
) -> tuple[dict[str, Any], int | None]:
    """Run an isolated JSON-over-stdin/stdout worker subprocess with concurrent VRAM monitoring."""
    proc = subprocess.Popen(
        list(cmd),
        env=dict(env),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    with VramMonitor(gpu_id=gpu_id) as monitor:
        try:
            stdout, stderr = proc.communicate(json.dumps(payload, ensure_ascii=False), timeout=timeout_s)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.communicate()
            raise RuntimeError(f"Worker timed out after {timeout_s}s") from None
    if proc.returncode != 0:
        tail = sanitize_error_text((stderr or stdout or "").strip()[-800:])
        raise RuntimeError(f"Worker exited with code {proc.returncode}: {tail}")
    data = parse_worker_json(stdout)
    return data, monitor.peak_mib
