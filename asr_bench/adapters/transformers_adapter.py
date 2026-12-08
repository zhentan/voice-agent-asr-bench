"""GPU Hugging Face ``transformers`` ASR benchmark adapter (subprocess-isolated)."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any, Sequence

from asr_bench.adapters.base import (
    JSON_RESULT_SENTINEL,
    AdapterContext,
    AdapterRunResult,
    BaseAdapter,
    gpu_env,
    resolve_asr_venv_bin,
    run_json_worker,
)
from asr_bench.schema import ModelSpec, PromptClip

_OPENRAYNEO_TF_OVERLAY = (
    Path.home() / "Projects" / "OpenRayneo" / "analysis" / "asr-bench" / ".tf527"
)

_TRANSFORMERS_WORKER_SCRIPT = f"""
import json, statistics, sys, time, wave
import numpy as np
import torch
import transformers
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline

cfg = json.loads(sys.stdin.read())
hf_id = cfg["hf_repo"]
tx_mode = cfg["transcript_mode"]
precision = cfg["precision"]
language = cfg.get("language")
use_pipeline = bool(cfg.get("use_pipeline", False))
trust_remote_code = bool(cfg.get("trust_remote_code", False))
clips = cfg["clips"]
repeats = max(1, int(cfg["repeats"]))

dtype_map = {{
    "bf16": torch.bfloat16,
    "bfloat16": torch.bfloat16,
    "fp16": torch.float16,
    "float16": torch.float16,
    "fp32": torch.float32,
    "float32": torch.float32,
}}
torch_dtype = dtype_map.get(str(precision).lower(), torch.bfloat16)
device = "cuda:0" if torch.cuda.is_available() else "cpu"

def load_audio(wav_path):
    with wave.open(wav_path, "rb") as wf:
        return np.frombuffer(wf.readframes(wf.getnframes()), dtype="<i2").astype(np.float32) / 32768.0

t0 = time.monotonic()
asr_pipe = None
processor = None
model = None

if not use_pipeline:
    try:
        processor = AutoProcessor.from_pretrained(hf_id, trust_remote_code=trust_remote_code)
        try:
            model = AutoModelForSpeechSeq2Seq.from_pretrained(
                hf_id, dtype=torch_dtype, trust_remote_code=trust_remote_code
            ).to(device)
        except TypeError:
            model = AutoModelForSpeechSeq2Seq.from_pretrained(
                hf_id, torch_dtype=torch_dtype, trust_remote_code=trust_remote_code
            ).to(device)
        model.eval()
    except ValueError:
        use_pipeline = True

if use_pipeline:
    try:
        asr_pipe = pipeline(
            "automatic-speech-recognition",
            model=hf_id,
            device=0 if device.startswith("cuda") else -1,
            dtype=torch_dtype,
            trust_remote_code=trust_remote_code,
        )
    except TypeError:
        asr_pipe = pipeline(
            "automatic-speech-recognition",
            model=hf_id,
            device=0 if device.startswith("cuda") else -1,
            torch_dtype=torch_dtype,
            trust_remote_code=trust_remote_code,
        )

cold_s = time.monotonic() - t0

def run_one(wav_path):
    audio = load_audio(wav_path)
    if asr_pipe is not None:
        out = asr_pipe(audio)
        return (out.get("text", "") if isinstance(out, dict) else str(out)).strip()
    if hasattr(processor, "apply_transcription_request"):
        inputs = processor.apply_transcription_request(
            audio, language=language, transcript_mode=tx_mode
        )
        inputs = inputs.to(model.device, dtype=model.dtype)
        with torch.inference_mode():
            outputs = model.generate(**inputs)
        chunk_idx = inputs.get("audio_chunk_index") if hasattr(inputs, "get") else None
        kw = {{"skip_special_tokens": True}}
        if chunk_idx is not None:
            kw["audio_chunk_index"] = chunk_idx
        decoded = processor.decode(outputs, **kw)
        return (decoded[0] if isinstance(decoded, list) else str(decoded)).strip()
    inputs = processor(audio, sampling_rate=16000, return_tensors="pt")
    moved = {{}}
    for k, v in inputs.items():
        if torch.is_tensor(v):
            moved[k] = v.to(model.device, dtype=model.dtype) if v.is_floating_point() else v.to(model.device)
        else:
            moved[k] = v
    with torch.inference_mode():
        outputs = model.generate(**moved)
    decoded = processor.batch_decode(outputs, skip_special_tokens=True)
    return (decoded[0] if isinstance(decoded, list) else str(decoded)).strip()

run_one(clips[0]["wav_path"])
if torch.cuda.is_available():
    torch.cuda.synchronize()

per_clip = []
for clip in clips:
    lats = []
    text = ""
    for _ in range(repeats):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        s = time.monotonic()
        text = run_one(clip["wav_path"])
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        lats.append(round((time.monotonic() - s) * 1000.0, 1))
    per_clip.append({{
        "id": clip["id"],
        "hypothesis": text,
        "p50_ms": round(float(statistics.median(lats)), 1),
        "latencies_ms": lats,
    }})

peak_torch = int(torch.cuda.max_memory_allocated() / (1024 * 1024)) if torch.cuda.is_available() else None
result = {{
    "engine_version": getattr(transformers, "__version__", None),
    "cold_load_s": round(cold_s, 2),
    "peak_vram_mib": peak_torch,
    "per_clip": per_clip,
}}
print({JSON_RESULT_SENTINEL!r} + json.dumps(result, ensure_ascii=False, allow_nan=False))
"""


def resolve_transformers_overlay(spec: ModelSpec) -> Path | None:
    """Auto-detect optional ``.tf527`` / ``ASR_TRANSFORMERS_OVERLAY`` overlay directory."""
    candidates: list[Path] = []
    env_overlay = (os.environ.get("ASR_TRANSFORMERS_OVERLAY") or "").strip()
    if env_overlay:
        candidates.append(Path(env_overlay).expanduser())
    arg_overlay = (spec.engine_args or {}).get("transformers_overlay")
    if arg_overlay:
        candidates.append(Path(str(arg_overlay)).expanduser())
    candidates.append(Path.cwd() / ".tf527")
    candidates.append(_OPENRAYNEO_TF_OVERLAY)
    for path in candidates:
        if path.is_dir():
            return path.resolve()
    return None


def resolve_transformers_python(ctx: AdapterContext, spec: ModelSpec) -> str:
    """Choose the Python interpreter for running GPU ``transformers`` models."""
    explicit = (spec.engine_args or {}).get("python_bin")
    if explicit:
        return str(Path(str(explicit)).expanduser())
    venv_bin = resolve_asr_venv_bin(ctx.asr_venv_bin)
    if venv_bin is not None and (venv_bin / "python").is_file():
        return str(venv_bin / "python")
    return sys.executable


class TransformersAdapter(BaseAdapter):
    """Subprocess-isolated GPU ``transformers`` adapter (Cohere Transcribe 2.0 + generic seq2seq)."""

    engine = "transformers"

    def run(
        self,
        spec: ModelSpec,
        clips: Sequence[PromptClip],
        ctx: AdapterContext,
    ) -> AdapterRunResult:
        if not clips:
            raise ValueError("Cannot benchmark an empty clip list")
        python_bin = resolve_transformers_python(ctx, spec)
        overlay = resolve_transformers_overlay(spec)
        extra_env: dict[str, str] = {}
        if overlay is not None:
            existing = os.environ.get("PYTHONPATH", "")
            extra_env["PYTHONPATH"] = f"{overlay}:{existing}" if existing else str(overlay)

        args = spec.engine_args or {}
        worker_payload: dict[str, Any] = {
            "hf_repo": spec.hf_repo,
            "transcript_mode": spec.transcript_mode,
            "precision": spec.precision,
            "language": args.get("language"),
            "use_pipeline": bool(args.get("use_pipeline", False)),
            "trust_remote_code": bool(args.get("trust_remote_code", False)),
            "repeats": ctx.repeats,
            "clips": [
                {"id": c.id, "wav_path": str(c.resolve_source_path(ctx.dataset_dir))}
                for c in clips
            ],
        }
        data, polled_vram = run_json_worker(
            [python_bin, "-c", _TRANSFORMERS_WORKER_SCRIPT],
            worker_payload,
            env=gpu_env(ctx.gpu_id, extra=extra_env),
            gpu_id=ctx.gpu_id,
            timeout_s=max(ctx.timeout_s, 600.0),
        )
        peak_vram = polled_vram if polled_vram is not None else data.get("peak_vram_mib")
        return AdapterRunResult(
            engine_version=data.get("engine_version"),
            cold_load_s=round(float(data["cold_load_s"]), 2),
            peak_vram_mib=peak_vram,
            per_clip=list(data["per_clip"]),
        )
