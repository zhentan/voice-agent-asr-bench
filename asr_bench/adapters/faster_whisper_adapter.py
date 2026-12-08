"""Subprocess-isolated ``faster-whisper`` CUDA benchmark adapter via ``uv run``."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any, Sequence

from asr_bench.adapters.base import (
    JSON_RESULT_SENTINEL,
    AdapterContext,
    AdapterRunResult,
    BaseAdapter,
    gpu_env,
    run_json_worker,
)
from asr_bench.schema import ModelSpec, PromptClip, resolve_spec_hf_repo

_FASTER_WHISPER_WORKER_SCRIPT = f"""
import ctypes, glob, importlib.util, json, os, statistics, sys, time, wave
import numpy as np

cfg = json.loads(sys.stdin.read())
model_name = cfg["model_name"]
device = cfg["device"]
compute_type = cfg["compute_type"]
language = cfg.get("language")
beam_size = int(cfg.get("beam_size", 5))
vad_filter = bool(cfg.get("vad_filter", True))
clips = cfg["clips"]
repeats = max(1, int(cfg["repeats"]))

def preload_cuda_libs():
    for pkg in ("nvidia.cublas", "nvidia.cudnn"):
        try:
            spec = importlib.util.find_spec(pkg)
        except ModuleNotFoundError:
            continue
        for loc in (spec.submodule_search_locations or ()) if spec else ():
            for path in sorted(glob.glob(os.path.join(loc, "lib", "lib*.so*"))):
                try:
                    ctypes.CDLL(path, mode=ctypes.RTLD_GLOBAL)
                except OSError:
                    pass

if device != "cpu":
    preload_cuda_libs()

import faster_whisper
from faster_whisper import WhisperModel

t0 = time.monotonic()
model = WhisperModel(model_name, device=device, compute_type=compute_type)
cold_s = time.monotonic() - t0

def run_one(wav_path):
    with wave.open(wav_path, "rb") as wf:
        pcm = wf.readframes(wf.getnframes())
    audio = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
    segments, _ = model.transcribe(
        audio,
        language=language,
        beam_size=beam_size,
        vad_filter=vad_filter,
        condition_on_previous_text=False,
    )
    return " ".join(s.text.strip() for s in segments).strip()

run_one(clips[0]["wav_path"])

per_clip = []
for clip in clips:
    lats = []
    text = ""
    for _ in range(repeats):
        s = time.monotonic()
        text = run_one(clip["wav_path"])
        lats.append(round((time.monotonic() - s) * 1000.0, 1))
    per_clip.append({{
        "id": clip["id"],
        "hypothesis": text,
        "p50_ms": round(float(statistics.median(lats)), 1),
        "latencies_ms": lats,
    }})

result = {{
    "engine_version": getattr(faster_whisper, "__version__", None),
    "cold_load_s": round(cold_s, 2),
    "per_clip": per_clip,
}}
print({JSON_RESULT_SENTINEL!r} + json.dumps(result, ensure_ascii=False, allow_nan=False))
"""


def build_faster_whisper_command(spec: ModelSpec) -> list[str]:
    """Build the isolated subprocess command for ``faster-whisper``."""
    args = spec.engine_args or {}
    python_bin = args.get("python_bin")
    if python_bin:
        return [str(Path(str(python_bin)).expanduser()), "-c", _FASTER_WHISPER_WORKER_SCRIPT]
    uv_bin = shutil.which("uv")
    if not uv_bin:
        raise RuntimeError(
            "uv CLI not found on PATH; install uv or set engine_args.python_bin for faster-whisper"
        )
    cmd = [uv_bin, "run", "--no-project", "--with", "faster-whisper"]
    if str(args.get("device", "cuda")).lower() != "cpu":
        cmd.extend(["--with", "nvidia-cublas-cu12", "--with", "nvidia-cudnn-cu12"])
    cmd.extend(["python", "-c", _FASTER_WHISPER_WORKER_SCRIPT])
    return cmd


class FasterWhisperAdapter(BaseAdapter):
    """Benchmark adapter running ``faster-whisper`` in an isolated ``uv run`` CUDA worker."""

    engine = "faster-whisper"

    def run(
        self,
        spec: ModelSpec,
        clips: Sequence[PromptClip],
        ctx: AdapterContext,
    ) -> AdapterRunResult:
        if not clips:
            raise ValueError("Cannot benchmark an empty clip list")
        args = spec.engine_args or {}
        resolved_checkpoint = resolve_spec_hf_repo(spec)
        cmd = build_faster_whisper_command(spec)
        worker_payload: dict[str, Any] = {
            "model_name": resolved_checkpoint,
            "device": str(args.get("device") or "cuda"),
            "compute_type": str(args.get("compute_type") or "float16"),
            "language": args.get("language", None),
            "beam_size": int(args.get("beam_size", 5)),
            "vad_filter": bool(args.get("vad_filter", True)),
            "repeats": ctx.repeats,
            "clips": [
                {"id": c.id, "wav_path": str(c.resolve_source_path(ctx.dataset_dir))}
                for c in clips
            ],
        }
        data, peak_vram = run_json_worker(
            cmd,
            worker_payload,
            env=gpu_env(ctx.gpu_id),
            gpu_id=ctx.gpu_id,
            timeout_s=max(ctx.timeout_s, 600.0),
        )
        return AdapterRunResult(
            engine_version=data.get("engine_version"),
            cold_load_s=round(float(data["cold_load_s"]), 2),
            peak_vram_mib=peak_vram,
            per_clip=list(data["per_clip"]),
            resolved_hf_repo=resolved_checkpoint,
        )
