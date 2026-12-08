#!/usr/bin/env python3
"""Interactive PipeWire recording CLI for voice-agent-asr-bench.

Records prompts from a JSONL script (default: prompts/v0.1.jsonl) as 16 kHz mono
s16le WAV files with 0600 permissions, validates duration/RMS/clipping immediately,
and atomically maintains manifest.jsonl matching SCHEMA.md section 2.
Stdlib-only at runtime.
"""

from __future__ import annotations

import argparse, contextlib, errno, fcntl, json, math, os, re, select, shutil, signal, subprocess, sys, tempfile, threading, time, wave
from array import array
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, TextIO

SAMPLE_RATE = 16000
CHANNELS = 1
SAMPLE_WIDTH = 2
DEFAULT_TARGET = "openrayneo.channel1"
DEFAULT_MIN_DURATION_S = 0.2
DEFAULT_MAX_DURATION_S = 45.0
DEFAULT_MIN_RMS = 0.003
DEFAULT_CLIP_THRESHOLD = 0.99
SESSION_LOCK_NAME = ".record_eval_set.lock"
SAFE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


@dataclass(frozen=True)
class AudioStats:
    duration_s: float
    sample_rate: int
    channels: int
    sample_width: int
    num_frames: int
    rms: float
    peak: float
    clipped: bool


@dataclass(frozen=True)
class QualityReport:
    ok: bool
    warnings: tuple[str, ...]


def _read_jsonl(path: Path, required_keys: tuple[str, ...], label: str) -> list[dict]:
    items: list[dict] = []
    with path.open("r", encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, start=1):
            line = raw.strip()
            if not line:
                continue
            item = json.loads(line)
            if not isinstance(item, dict) or any(k not in item for k in required_keys):
                raise ValueError(f"Invalid {label} entry at {path}:{line_no}")
            items.append(item)
    return items


def validate_prompt_id(prompt_id: object) -> str:
    if (
        not isinstance(prompt_id, str)
        or not SAFE_ID_RE.fullmatch(prompt_id)
        or ".." in prompt_id
        or "/" in prompt_id
        or "\\" in prompt_id
        or prompt_id.startswith(".")
    ):
        raise ValueError(
            f"Unsafe prompt id {prompt_id!r}: must match {SAFE_ID_RE.pattern} with no '..' or path separators"
        )
    return prompt_id


def validate_prompts(prompts: list[dict]) -> list[dict]:
    seen_ids: set[str] = set()
    for idx, prompt in enumerate(prompts, start=1):
        if not isinstance(prompt, dict):
            raise ValueError(f"Invalid prompt entry #{idx}: expected JSON object")
        pid = validate_prompt_id(prompt.get("id"))
        if pid in seen_ids:
            raise ValueError(f"Duplicate prompt id: {pid!r}")
        seen_ids.add(pid)
    return prompts


def _resolve_session_wav_path(output_dir: Path, filename: str) -> Path:
    root = output_dir.resolve()
    candidate = output_dir / filename
    if candidate.is_symlink():
        raise ValueError(f"Refusing to write through symlink in output directory: {filename!r}")
    resolved = candidate.resolve()
    if resolved.parent != root or not resolved.is_relative_to(root):
        raise ValueError(f"Resolved output WAV path escapes output directory: {filename!r}")
    return resolved


def load_prompts(path: Path) -> list[dict]:
    return validate_prompts(_read_jsonl(path, ("id", "text"), "prompt"))


def load_manifest(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return _read_jsonl(path, ("id",), "manifest")


def upsert_manifest_entry(entries: list[dict], entry: dict) -> list[dict]:
    target_id = entry["id"]
    updated: list[dict] = []
    replaced = False
    for existing in entries:
        if existing.get("id") == target_id:
            if not replaced:
                updated.append(entry)
                replaced = True
        else:
            updated.append(existing)
    if not replaced:
        updated.append(entry)
    return updated


def _write_atomic_0600(path: Path, prefix: str, mode: str, writer: Callable[[object], None]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=prefix, suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        os.chmod(tmp_path, 0o600)
        kwargs = {"encoding": "utf-8"} if "b" not in mode else {}
        with os.fdopen(fd, mode, **kwargs) as fh:
            writer(fh)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
        os.chmod(path, 0o600)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    return path


def write_manifest_atomic(path: Path, entries: list[dict]) -> None:
    def _write(fh: object) -> None:
        for item in entries:
            fh.write(json.dumps(item, ensure_ascii=False) + "\n")  # type: ignore[attr-defined]

    _write_atomic_0600(path, ".manifest.", "w", _write)


def compute_pcm_stats(
    pcm_bytes: bytes, sample_rate: int = SAMPLE_RATE, channels: int = CHANNELS, clip_threshold: float = DEFAULT_CLIP_THRESHOLD
) -> AudioStats:
    frame_bytes = SAMPLE_WIDTH * channels
    aligned_len = (len(pcm_bytes) // frame_bytes) * frame_bytes
    if aligned_len == 0:
        return AudioStats(0.0, sample_rate, channels, SAMPLE_WIDTH, 0, 0.0, 0.0, False)
    samples = array("h")
    samples.frombytes(pcm_bytes[:aligned_len])
    if sys.byteorder != "little":
        samples.byteswap()
    num_samples = len(samples)
    sum_sq = sum(s * s for s in samples)
    max_abs = max(abs(s) for s in samples)
    peak = max_abs / 32768.0
    rms = math.sqrt(sum_sq / (num_samples * (32768.0**2)))
    num_frames = num_samples // channels
    return AudioStats(num_frames / float(sample_rate), sample_rate, channels, SAMPLE_WIDTH, num_frames, rms, peak, peak >= clip_threshold)


def write_wav_s16le(
    path: Path, pcm_bytes: bytes, sample_rate: int = SAMPLE_RATE, channels: int = CHANNELS
) -> Path:
    frame_bytes = SAMPLE_WIDTH * channels
    aligned = pcm_bytes[: (len(pcm_bytes) // frame_bytes) * frame_bytes]

    def _write(raw_fh: object) -> None:
        with wave.open(raw_fh, "wb") as wf:  # type: ignore[arg-type]
            wf.setnchannels(channels)
            wf.setsampwidth(SAMPLE_WIDTH)
            wf.setframerate(sample_rate)
            wf.writeframes(aligned)

    return _write_atomic_0600(path, ".wav.", "wb", _write)


def inspect_wav(path: Path, clip_threshold: float = DEFAULT_CLIP_THRESHOLD) -> AudioStats:
    with wave.open(str(path), "rb") as wf:
        channels, sample_width, sample_rate = wf.getnchannels(), wf.getsampwidth(), wf.getframerate()
        nframes = wf.getnframes()
        raw = wf.readframes(nframes)
    if sample_width != SAMPLE_WIDTH:
        raise ValueError(f"Expected 16-bit PCM WAV (sampwidth=2), got {sample_width} for {path}")
    expected_bytes = nframes * channels * sample_width
    if len(raw) != expected_bytes:
        raise ValueError(f"Truncated WAV PCM data for {path}: got {len(raw)} bytes, expected {expected_bytes}")
    return compute_pcm_stats(raw, sample_rate=sample_rate, channels=channels, clip_threshold=clip_threshold)


def check_audio_quality(
    stats: AudioStats,
    min_duration_s: float = DEFAULT_MIN_DURATION_S,
    max_duration_s: float = DEFAULT_MAX_DURATION_S,
    min_rms: float = DEFAULT_MIN_RMS,
    clip_threshold: float = DEFAULT_CLIP_THRESHOLD,
) -> QualityReport:
    warnings: list[str] = []
    if stats.num_frames == 0 or stats.duration_s < min_duration_s:
        warnings.append(f"too short ({stats.duration_s:.2f}s < {min_duration_s:.2f}s)")
    if stats.duration_s > max_duration_s:
        warnings.append(f"too long ({stats.duration_s:.2f}s > {max_duration_s:.2f}s)")
    if stats.rms < min_rms:
        warnings.append(f"near silence (rms={stats.rms:.4f} < {min_rms:.4f})")
    if stats.peak >= clip_threshold or stats.clipped:
        warnings.append(f"clipping detected (peak={stats.peak:.3f} >= {clip_threshold:.2f})")
    return QualityReport(ok=not warnings, warnings=tuple(warnings))


def _detect_binary(preferred: str, candidates: tuple[str, ...], role: str) -> str:
    if preferred != "auto":
        if shutil.which(preferred) is None:
            raise RuntimeError(f"Requested {role} backend '{preferred}' not found in PATH")
        return preferred
    for candidate in candidates:
        if shutil.which(candidate):
            return candidate
    raise RuntimeError(f"No {role} backend found in PATH (tried: {', '.join(candidates)})")


def detect_record_backend(preferred: str = "auto") -> str:
    return _detect_binary(preferred, ("pw-record", "parecord"), "recorder")


def detect_play_backend(preferred: str = "auto") -> str:
    return _detect_binary(preferred, ("pw-play", "aplay"), "playback")


def build_record_command(
    backend: str,
    target: str,
    sample_rate: int = SAMPLE_RATE,
    channels: int = CHANNELS,
) -> list[str]:
    use_target = bool(target) and target not in {"default", "auto"}
    if backend == "pw-record":
        cmd = ["pw-record", "--rate", str(sample_rate), "--channels", str(channels), "--format", "s16", "--raw"]
        if use_target:
            cmd.extend(["--target", target])
        return cmd + ["-"]
    if backend == "parecord":
        cmd = ["parecord", "--raw", f"--rate={sample_rate}", f"--channels={channels}", "--format=s16le"]
        if use_target:
            cmd.append(f"--device={target}")
        return cmd
    raise ValueError(f"Unsupported recording backend: {backend}")


def build_play_command(player: str, wav_path: Path) -> list[str]:
    if player == "pw-play":
        return ["pw-play", str(wav_path)]
    if player == "aplay":
        return ["aplay", "-q", str(wav_path)]
    raise ValueError(f"Unsupported playback backend: {player}")


def _stop_process(proc: subprocess.Popen[bytes], stdout_eof: bool = False) -> None:
    if proc.poll() is not None:
        return
    if stdout_eof:
        try:
            proc.wait(timeout=0.5)
            return
        except subprocess.TimeoutExpired:
            pass
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGKILL):
        try:
            proc.send_signal(sig)
            proc.wait(timeout=1.0)
            return
        except ProcessLookupError:
            return
        except subprocess.TimeoutExpired:
            continue


def record_pcm_stream(
    cmd: list[str],
    max_s: float = 30.0,
    sample_rate: int = SAMPLE_RATE,
    channels: int = CHANNELS,
    stop_on_enter: bool = True,
    stdin_stream: TextIO | None = None,
) -> bytes:
    """Capture raw s16le PCM bytes from a PipeWire subprocess until Enter, max_s, or EOF."""
    max_bytes = int(max_s * sample_rate * channels * SAMPLE_WIDTH) if max_s > 0 else 0
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdout is not None and proc.stderr is not None

    chunks: list[bytes] = []
    total_bytes = 0
    eof_event = threading.Event()
    stop_event = threading.Event()

    def _reader() -> None:
        nonlocal total_bytes
        try:
            while not stop_event.is_set():
                data = proc.stdout.read(4096)  # type: ignore[union-attr]
                if not data:
                    break
                if max_bytes > 0 and total_bytes + len(data) > max_bytes:
                    chunks.append(data[: max_bytes - total_bytes])
                    total_bytes = max_bytes
                    stop_event.set()
                    break
                chunks.append(data)
                total_bytes += len(data)
        finally:
            eof_event.set()

    reader = threading.Thread(target=_reader, daemon=True)
    reader.start()

    stream = sys.stdin if stdin_stream is None else stdin_stream
    can_select = False
    if stop_on_enter and stream is not None:
        try:
            stream.fileno()
            can_select = True
        except (AttributeError, OSError, ValueError):
            can_select = False

    started = time.monotonic()
    try:
        while not eof_event.is_set() and not stop_event.is_set():
            if max_s > 0 and (time.monotonic() - started) >= max_s:
                stop_event.set()
                break
            if can_select:
                ready, _, _ = select.select([stream], [], [], 0.05)
                if ready:
                    stream.readline()
                    stop_event.set()
                    break
            else:
                eof_event.wait(timeout=0.05)
    finally:
        stop_event.set()
        _stop_process(proc, stdout_eof=eof_event.is_set())
        reader.join(timeout=2.0)
        stderr_text = proc.stderr.read().decode("utf-8", errors="replace").strip()
        proc.stdout.close()
        proc.stderr.close()

    pcm = b"".join(chunks)
    if not pcm and proc.returncode not in (0, None, -signal.SIGINT, -signal.SIGTERM):
        raise RuntimeError(f"Recorder exited with code {proc.returncode}: {stderr_text}")
    return pcm


def build_manifest_entry(
    prompt: dict, wav_name: str, stats: AudioStats, mic: str, speaker_id: str, created_at: str | None = None
) -> dict:
    return {
        "id": prompt["id"],
        "wav": wav_name,
        "category": prompt["category"],
        "language": prompt["language"],
        "reference": prompt["text"],
        "expected_terms": list(prompt.get("expected_terms", [])),
        "pause_expected": bool(prompt.get("pause_expected", False)),
        "duration_s": round(stats.duration_s, 3),
        "sample_rate": stats.sample_rate,
        "rms": round(stats.rms, 6),
        "peak": round(stats.peak, 6),
        "clipped": bool(stats.clipped),
        "mic": mic,
        "speaker_id": speaker_id,
        "created_at": created_at or datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
    }


def format_prompt_banner(prompt: dict, index: int, total: int) -> str:
    pause_flag = " [PAUSE EXPECTED]" if prompt.get("pause_expected") else ""
    lines = [
        "=" * 72,
        f"[{index}/{total}] id={prompt['id']} | category={prompt['category']} | lang={prompt['language']}{pause_flag}",
        f"  TEXT : {prompt['text']}",
    ]
    if prompt.get("notes"):
        lines.append(f"  NOTES: {prompt['notes']}")
    lines.append("=" * 72)
    return "\n".join(lines)


@contextlib.contextmanager
def _acquire_session_lock(output_dir: Path):
    lock_path = output_dir / SESSION_LOCK_NAME
    flags = os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(lock_path, flags, 0o600)
    except OSError as exc:
        raise RuntimeError(f"Cannot open recording session lock {lock_path}: {exc.strerror or exc}") from exc
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            if isinstance(exc, BlockingIOError) or exc.errno in (errno.EACCES, errno.EAGAIN, errno.EWOULDBLOCK):
                raise RuntimeError(
                    f"Recording session already locked ({lock_path}): another recorder is active in this directory."
                ) from exc
            raise RuntimeError(f"Failed to acquire session lock ({lock_path}): {exc.strerror or exc}") from exc
        os.fchmod(fd, 0o600)
        try:
            os.ftruncate(fd, 0)
            os.lseek(fd, 0, os.SEEK_SET)
            os.write(fd, f"{os.getpid()}\n".encode("ascii"))
        except OSError:
            pass
        try:
            yield lock_path
        finally:
            try:
                fcntl.flock(fd, fcntl.LOCK_UN)
            except OSError:
                pass
    finally:
        os.close(fd)


def run_session(
    prompts: list[dict],
    output_dir: Path,
    target: str = DEFAULT_TARGET,
    speaker_id: str = "speaker_01",
    max_s: float = 30.0,
    min_duration_s: float = DEFAULT_MIN_DURATION_S,
    max_duration_s: float = DEFAULT_MAX_DURATION_S,
    min_rms: float = DEFAULT_MIN_RMS,
    overwrite: bool = False,
    record_fn: Callable[[], bytes] | None = None,
    play_fn: Callable[[Path], None] | None = None,
    input_fn: Callable[[str], str] = input,
    out_stream: TextIO = sys.stdout,
) -> list[dict]:
    validate_prompts(prompts)
    for prompt in prompts:
        pid = prompt["id"]
        _resolve_session_wav_path(output_dir, f".take_{pid}.wav")
        _resolve_session_wav_path(output_dir, f"{pid}.wav")

    output_dir.mkdir(parents=True, exist_ok=True)
    with _acquire_session_lock(output_dir):
        manifest_path = output_dir / "manifest.jsonl"
        entries = load_manifest(manifest_path)
        recorded_ids = {item["id"] for item in entries}

        if record_fn is None:
            cmd = build_record_command(detect_record_backend("auto"), target)
            record_fn = lambda: record_pcm_stream(cmd, max_s=max_s, stop_on_enter=True)
        if play_fn is None:
            play_fn = lambda wav: subprocess.run(build_play_command(detect_play_backend("auto"), wav), check=False)

        total = len(prompts)
        for idx, prompt in enumerate(prompts, start=1):
            prompt_id = prompt["id"]
            if not overwrite and prompt_id in recorded_ids:
                continue
            print(format_prompt_banner(prompt, idx, total), file=out_stream)
            stage_wav = _resolve_session_wav_path(output_dir, f".take_{prompt_id}.wav")
            try:
                while True:
                    ready = input_fn("Press Enter to start recording (or [s]kip / [q]uit): ").strip().lower()
                    if ready == "s":
                        print(f"Skipped {prompt_id}.", file=out_stream)
                        break
                    if ready == "q":
                        print("Quitting session; previously accepted takes are saved.", file=out_stream)
                        return entries
                    print(f"Recording ({target}, max {max_s:.0f}s)... Press Enter to stop.", file=out_stream)
                    write_wav_s16le(stage_wav, record_fn(), sample_rate=SAMPLE_RATE, channels=CHANNELS)
                    stats = inspect_wav(stage_wav)
                    report = check_audio_quality(stats, min_duration_s, max_duration_s, min_rms)
                    status = "OK" if report.ok else "WARN: " + "; ".join(report.warnings)
                    print(
                        f"Captured {stats.duration_s:.2f}s | rms={stats.rms:.4f} | "
                        f"peak={stats.peak:.3f} | clipped={stats.clipped} -> {status}",
                        file=out_stream,
                    )
                    while True:
                        choice = input_fn("[a]ccept / [r]e-record / [p]lay / [s]kip / [q]uit: ").strip().lower()
                        if choice == "p":
                            play_fn(stage_wav)
                            continue
                        if choice == "a":
                            final_wav = _resolve_session_wav_path(output_dir, f"{prompt_id}.wav")
                            os.replace(stage_wav, final_wav)
                            os.chmod(final_wav, 0o600)
                            entry = build_manifest_entry(prompt, final_wav.name, stats, target, speaker_id)
                            entries = upsert_manifest_entry(entries, entry)
                            write_manifest_atomic(manifest_path, entries)
                            recorded_ids.add(prompt_id)
                            print(f"Saved {final_wav.name} ({len(entries)} total in manifest).", file=out_stream)
                            break
                        if choice in {"r", "s", "q"}:
                            stage_wav.unlink(missing_ok=True)
                            if choice == "s":
                                print(f"Skipped {prompt_id}.", file=out_stream)
                            elif choice == "q":
                                print("Quitting session; previously accepted takes are saved.", file=out_stream)
                                return entries
                            break
                        print("Please enter a, r, p, s, or q.", file=out_stream)
                    if choice in {"a", "s"}:
                        break
            finally:
                stage_wav.unlink(missing_ok=True)
        return entries


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Interactive PipeWire recorder for voice-agent-asr-bench.")
    parser.add_argument("--prompts", type=Path, default=Path("prompts/v0.1.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("recordings/v0.1"))
    parser.add_argument("--target", default=DEFAULT_TARGET, help="PipeWire/Pulse source name or 'default'.")
    parser.add_argument("--backend", choices=["auto", "pw-record", "parecord"], default="auto")
    parser.add_argument("--player", choices=["auto", "pw-play", "aplay"], default="auto")
    parser.add_argument("--speaker-id", default="speaker_01")
    parser.add_argument("--max-s", type=float, default=30.0)
    parser.add_argument("--min-duration-s", type=float, default=DEFAULT_MIN_DURATION_S)
    parser.add_argument("--min-rms", type=float, default=DEFAULT_MIN_RMS)
    parser.add_argument("--category", default=None)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        prompts = load_prompts(args.prompts)
        if args.category:
            prompts = [p for p in prompts if p.get("category") == args.category]
            if not prompts:
                print(f"No prompts matched category '{args.category}'.", file=sys.stderr)
                return 1
        rec_cmd = build_record_command(detect_record_backend(args.backend), args.target)
        run_session(
            prompts=prompts, output_dir=args.output, target=args.target, speaker_id=args.speaker_id,
            max_s=args.max_s, min_duration_s=args.min_duration_s,
            max_duration_s=max(DEFAULT_MAX_DURATION_S, args.max_s), min_rms=args.min_rms, overwrite=args.overwrite,
            record_fn=lambda: record_pcm_stream(rec_cmd, max_s=args.max_s, stop_on_enter=True),
            play_fn=lambda wav: subprocess.run(build_play_command(detect_play_backend(args.player), wav), check=False),
        )
    except (ValueError, RuntimeError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
