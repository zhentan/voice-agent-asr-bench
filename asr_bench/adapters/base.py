"""Shared adapter interface, GPU/VRAM helpers, process-group cleanup, and service guard."""

from __future__ import annotations

import abc
import ctypes
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping, Sequence

from asr_bench.io_lock import gpu_service_lock
from asr_bench.schema import ModelSpec, PromptClip

DEFAULT_SERVICE_UNIT = "openrayneo-asr-vllm.service"
DEFAULT_ASR_VENV_BIN = Path.home() / ".local" / "share" / "openrayneo" / "asr-venv" / "bin"
JSON_RESULT_SENTINEL = "__ASR_BENCH_JSON__"

_QUOTED_PATH_RE = re.compile(
    r"""(?P<q>['"])(?:(?:/(?:home|Users|root|mnt|media|tmp|var|etc)/|[A-Za-z]:[/\\]|(?<![A-Za-z0-9_])Users[/\\])[^'"\r\n]*)(?P=q)"""
)
_HOME_PATH_RE = re.compile(
    r"(?:/home/|/Users/|/root/|[A-Za-z]:[/\\]Users[/\\])(?:(?!:\s)[^\r\n'\"\)\]])*"
)
_USERS_PATH_RE = re.compile(r"(?<![A-Za-z0-9_])Users[/\\](?:(?!:\s)[^\r\n'\"\)\]])*")
_HOST_PATH_RE = re.compile(
    r"(?:/(?:mnt|media|tmp|var|etc)/|(?<![A-Za-z0-9_])[A-Za-z]:\\)(?:(?!:\s)[^\r\n'\"\)\]])*"
)
_SECRET_RE = re.compile(
    r"(?:"
    r"\bBearer\s+\S+"
    r"|(?<![A-Za-z0-9_])hf_(?!repo\b|dataset\b|space\b|hub\b|url\b|link\b|id\b|api\b|cache\b)[A-Za-z0-9_-]{3,}"
    r"|(?<![A-Za-z0-9_])(?:ghp_|gho_|github_pat_)[A-Za-z0-9_-]{3,}"
    r"|(?<![A-Za-z0-9_-])(?:sk-[A-Za-z0-9_-]{3,}|AIza[0-9A-Za-z_-]{3,}|AKIA[0-9A-Z]{16}\b)"
    r"|(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
    r"|(?<![0-9A-Fa-f:-])(?:[0-9A-Fa-f]{2}[:-]){5}[0-9A-Fa-f]{2}(?![0-9A-Fa-f:-])"
    r")"
)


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
    resolved_hf_repo: str | None = None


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


def sanitize_error_text(text: str, max_len: int = 400, *, tail: bool = False) -> str:
    """Redact complete host paths (including spaces) and secrets BEFORE collapsing and slicing."""
    cleaned = _QUOTED_PATH_RE.sub(lambda m: f"{m.group('q')}<path>{m.group('q')}", str(text or ""))
    cleaned = _HOME_PATH_RE.sub("~", cleaned)
    cleaned = _USERS_PATH_RE.sub("<path>", cleaned)
    cleaned = _HOST_PATH_RE.sub("<path>", cleaned)
    cleaned = _SECRET_RE.sub("[REDACTED]", cleaned)
    cleaned = " ".join(cleaned.split())
    if len(cleaned) <= max_len:
        return cleaned
    if max_len <= 3:
        return cleaned[-max_len:] if tail else cleaned[:max_len]
    if tail:
        return "..." + cleaned[-(max_len - 3) :]
    return cleaned[: max_len - 3] + "..."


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
    """Run ``systemctl --user <action> <unit>``, raising ``RuntimeError`` on failure."""
    try:
        proc = subprocess.run(
            ["systemctl", "--user", action, unit],
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
            timeout=30,
        )
    except (OSError, subprocess.SubprocessError) as err:
        raise RuntimeError(
            f"systemctl --user {action} {unit} failed: {sanitize_error_text(str(err), 200)}"
        ) from err
    if proc.returncode != 0:
        detail = sanitize_error_text((proc.stderr or "").strip(), 200)
        suffix = f": {detail}" if detail else ""
        raise RuntimeError(f"systemctl --user {action} {unit} exited with code {proc.returncode}{suffix}")


@contextmanager
def sigterm_guard() -> Iterator[None]:
    """Install a main-thread ``SIGTERM`` -> ``SystemExit(143)`` handler so ``finally:`` blocks unwind."""
    installed = False
    prev_handler: Any = None
    if hasattr(signal, "SIGTERM") and threading.current_thread() is threading.main_thread():
        def _handle_sigterm(signum: int, frame: Any) -> None:
            del signum, frame
            raise SystemExit(143)

        prev_handler = signal.signal(signal.SIGTERM, _handle_sigterm)
        installed = True
    try:
        yield
    finally:
        if installed:
            signal.signal(signal.SIGTERM, prev_handler)


@contextmanager
def pause_asr_service(
    unit: str = DEFAULT_SERVICE_UNIT,
    *,
    skip: bool = False,
    gpu_id: str = "0",
    lock_path: Path | str | None = None,
    settle_s: float = 2.0,
    check_fn: Callable[[str], bool] | None = None,
    set_fn: Callable[[str, str], Any] | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> Iterator[bool]:
    """Guard GPU/service lifecycle with ``SIGTERM`` unwinding, shared GPU lock, and service restore."""
    with sigterm_guard():
        with gpu_service_lock(gpu_id=gpu_id, lock_path=lock_path):
            if skip:
                yield False
                return
            is_active = check_fn or service_is_active
            control = set_fn or set_service
            was_active = bool(is_active(unit))
            if not was_active:
                yield False
                return

            stop_attempted = False
            try:
                stop_attempted = True
                control(unit, "stop")
                if settle_s > 0:
                    sleep_fn(settle_s)
                yield True
            finally:
                restore_err: BaseException | None = None
                if stop_attempted:
                    try:
                        control(unit, "start")
                    except BaseException as err:
                        restore_err = err
                        print(
                            f"WARNING: failed to restore {unit}: {sanitize_error_text(str(err))}",
                            file=sys.stderr,
                            flush=True,
                        )
                if restore_err is not None:
                    raise restore_err


def _pgid_alive(pgid: int) -> bool:
    try:
        os.killpg(pgid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def _reap_nonblocking(proc: subprocess.Popen[Any]) -> None:
    if proc.poll() is not None:
        try:
            proc.wait(timeout=0)
        except Exception:
            pass


def terminate_process_group(proc: subprocess.Popen[Any], timeout_s: float = 15.0) -> None:
    """Terminate an isolated process group cleanly, checking group survival beyond leader exit."""
    pgid = getattr(proc, "pid", None)
    if not isinstance(pgid, int) or isinstance(pgid, bool) or pgid <= 0:
        return
    _reap_nonblocking(proc)
    if not _pgid_alive(pgid) and proc.poll() is not None:
        return

    try:
        os.killpg(pgid, signal.SIGTERM)
    except (ProcessLookupError, OSError):
        pass

    deadline = time.monotonic() + max(0.0, float(timeout_s))
    while time.monotonic() < deadline:
        _reap_nonblocking(proc)
        if not _pgid_alive(pgid) and proc.poll() is not None:
            return
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        if proc.poll() is None:
            try:
                proc.wait(timeout=min(0.1, remaining))
            except subprocess.TimeoutExpired:
                pass
        else:
            time.sleep(min(0.05, remaining))

    _reap_nonblocking(proc)
    if _pgid_alive(pgid) or proc.poll() is None:
        try:
            os.killpg(pgid, signal.SIGKILL)
        except (ProcessLookupError, OSError):
            pass
    try:
        proc.wait(timeout=5.0)
    except Exception:
        pass
    kill_deadline = time.monotonic() + 1.0
    while time.monotonic() < kill_deadline and _pgid_alive(pgid):
        time.sleep(0.05)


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


def child_process_preexec() -> Callable[[], None] | None:
    """Return a Linux ``PR_SET_PDEATHSIG(SIGTERM)`` preexec hook so detached workers die with parent."""
    if sys.platform != "linux" or not hasattr(signal, "SIGTERM"):
        return None
    pr_set_pdeathsig = 1
    sigterm = int(signal.SIGTERM)

    def _set_pdeathsig() -> None:
        try:
            os.setsid()
        except OSError:
            pass
        try:
            ctypes.CDLL(None).prctl(pr_set_pdeathsig, sigterm, 0, 0, 0)
        except Exception:
            pass

    return _set_pdeathsig


def run_json_worker(
    cmd: Sequence[str],
    payload: Mapping[str, Any],
    *,
    env: Mapping[str, str],
    gpu_id: str,
    timeout_s: float | None = None,
    grace_s: float = 5.0,
) -> tuple[dict[str, Any], int | None]:
    """Run an isolated JSON-over-stdin/stdout worker subprocess with process-group cleanup."""
    serialized = json.dumps(payload, ensure_ascii=False, allow_nan=False)
    preexec = child_process_preexec()
    popen_kwargs: dict[str, Any] = {"preexec_fn": preexec} if preexec is not None else {"start_new_session": True}
    with sigterm_guard():
        proc = subprocess.Popen(
            list(cmd),
            env=dict(env),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            **popen_kwargs,
        )
        try:
            with VramMonitor(gpu_id=gpu_id) as monitor:
                try:
                    stdout, stderr = proc.communicate(serialized, timeout=timeout_s)
                except subprocess.TimeoutExpired:
                    terminate_process_group(proc, timeout_s=grace_s)
                    raise RuntimeError(f"Worker timed out after {timeout_s}s") from None
        finally:
            terminate_process_group(proc, timeout_s=grace_s)
            for stream in (proc.stdin, proc.stdout, proc.stderr):
                if stream is not None:
                    try:
                        stream.close()
                    except OSError:
                        pass
    if proc.returncode != 0:
        tail = sanitize_error_text((stderr or stdout or "").strip(), max_len=400, tail=True)
        raise RuntimeError(f"Worker exited with code {proc.returncode}: {tail}")
    data = parse_worker_json(stdout)
    return data, monitor.peak_mib
