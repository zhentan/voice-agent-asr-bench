"""Optional ``onnx-asr`` / Parakeet benchmark adapter (graceful actionable error if absent)."""

from __future__ import annotations

import importlib.util
import shutil
import subprocess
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

_ONNX_WORKER_SCRIPT = f"""
import json, statistics, sys, time
import onnx_asr

cfg = json.loads(sys.stdin.read())
model_name = cfg["model_name"]
providers = cfg.get("providers")
clips = cfg["clips"]
repeats = max(1, int(cfg["repeats"]))

t0 = time.monotonic()
kwargs = {{}}
if providers:
    kwargs["providers"] = providers
try:
    model = onnx_asr.load_model(model_name, **kwargs)
except TypeError:
    model = onnx_asr.load_model(model_name)
cold_s = time.monotonic() - t0

def run_one(wav_path):
    res = model.recognize(wav_path)
    if isinstance(res, str):
        return res.strip()
    if isinstance(res, dict) and "text" in res:
        return str(res["text"]).strip()
    if hasattr(res, "text"):
        return str(res.text).strip()
    return str(res).strip()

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
    "engine_version": getattr(onnx_asr, "__version__", None),
    "cold_load_s": round(cold_s, 2),
    "per_clip": per_clip,
}}
print({JSON_RESULT_SENTINEL!r} + json.dumps(result, ensure_ascii=False, allow_nan=False))
"""


def _python_has_onnx_asr(python_bin: str) -> bool:
    if Path(python_bin).resolve() == Path(sys.executable).resolve():
        return importlib.util.find_spec("onnx_asr") is not None
    try:
        rc = subprocess.run(
            [python_bin, "-c", "import onnx_asr"],
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=10,
        ).returncode
        return rc == 0
    except OSError:
        return False


def build_onnx_command(spec: ModelSpec, ctx: AdapterContext) -> list[str]:
    """Resolve command to run ``onnx-asr`` or raise a clear, actionable installation message."""
    args = spec.engine_args or {}
    candidates: list[str] = []
    if args.get("python_bin"):
        candidates.append(str(Path(str(args["python_bin"])).expanduser()))
    candidates.append(sys.executable)
    venv_bin = resolve_asr_venv_bin(ctx.asr_venv_bin)
    if venv_bin is not None and (venv_bin / "python").is_file():
        candidates.append(str(venv_bin / "python"))

    for py_bin in candidates:
        if _python_has_onnx_asr(py_bin):
            return [py_bin, "-c", _ONNX_WORKER_SCRIPT]

    if args.get("auto_uv"):
        uv_bin = shutil.which("uv")
        if uv_bin:
            return [
                uv_bin,
                "run",
                "--no-project",
                "--with",
                "onnx-asr",
                "--with",
                "onnxruntime-gpu",
                "python",
                "-c",
                _ONNX_WORKER_SCRIPT,
            ]

    raise RuntimeError(
        "onnx-asr is not installed in the active Python environment. "
        f"Run with `uv run --no-project --with onnx-asr --with onnxruntime-gpu "
        f"python -m asr_bench.runner --models {spec.model_id} ...` or set engine_args.auto_uv: true."
    )


class OnnxAsrAdapter(BaseAdapter):
    """Optional ``onnx-asr`` / Parakeet adapter."""

    engine = "onnx-asr"

    def run(
        self,
        spec: ModelSpec,
        clips: Sequence[PromptClip],
        ctx: AdapterContext,
    ) -> AdapterRunResult:
        if not clips:
            raise ValueError("Cannot benchmark an empty clip list")
        args = spec.engine_args or {}
        cmd = build_onnx_command(spec, ctx)
        worker_payload: dict[str, Any] = {
            "model_name": str(args.get("model_name") or spec.hf_repo),
            "providers": args.get("providers"),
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
        )
