#!/usr/bin/env python3
"""Generate a public, zero-PII multi-speaker EN/ZH ASR eval set via Apache-2.0 TTS engines.

Uses two independent Apache-2.0 open-weights TTS architectures in hybrid mode to
avoid single-family bias while keeping speaker identity 100% synthetic:
  - ``kokoro``: ``hexgrad/Kokoro-82M`` (half of monolingual EN/ZH/short commands)
  - ``qwen3-tts``: ``Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice`` (other half + all EN<->ZH code-switching)

Outputs clean 16 kHz mono 16-bit PCM WAV files plus a schema-valid ``manifest.jsonl``
ready for ``scripts/package_hf_dataset.py`` and ``scripts/update_benchmark.py``.
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable, Sequence

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.record_eval_set import (  # noqa: E402
    CHANNELS,
    SAMPLE_RATE,
    check_audio_quality,
    compute_pcm_stats,
    load_manifest,
    load_prompts,
    upsert_manifest_entry,
    write_manifest_atomic,
    write_wav_s16le,
)

KOKORO_REPO = "hexgrad/Kokoro-82M"
QWEN3_TTS_REPO = "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice"

KOKORO_EN_VOICES: tuple[str, ...] = ("af_heart", "am_michael", "bf_emma")
KOKORO_ZH_VOICES: tuple[str, ...] = ("zf_xiaoxiao", "zm_yunjian")
QWEN3_EN_VOICES: tuple[str, ...] = ("ryan", "aiden")
QWEN3_ZH_VOICES: tuple[str, ...] = ("vivian", "dylan", "serena", "uncle_fu")
QWEN3_CS_VOICES: tuple[str, ...] = ("vivian", "serena")

DEFAULT_PAUSE_S = 0.85
LEAD_SILENCE_S = 0.15
TAIL_SILENCE_S = 0.20
TARGET_PEAK = 0.80
MIN_SYNTH_DURATION_S = 0.35
MIN_SYNTH_RMS = 0.015


@dataclasses.dataclass(frozen=True)
class VoiceAssignment:
    engine: str  # "kokoro" | "qwen3-tts"
    voice: str
    lang_hint: str
    mic_label: str
    speaker_id: str


def assign_voice(prompt: dict[str, Any], index: int, mode: str = "hybrid") -> VoiceAssignment:
    """Deterministically assign an Apache-2.0 TTS engine and speaker to ``prompt``."""
    lang = str(prompt.get("language") or "en").strip().lower()
    if mode not in ("hybrid", "qwen3-tts", "kokoro"):
        raise ValueError(f"Unsupported engine mode: {mode!r}")

    if lang == "en-zh":
        # Intra-sentence EN<->ZH code-switching requires native bilingual synthesis.
        voice = QWEN3_CS_VOICES[index % len(QWEN3_CS_VOICES)]
        return VoiceAssignment(
            engine="qwen3-tts",
            voice=voice,
            lang_hint="Auto",
            mic_label="synthetic-tts:qwen3-tts-1.7b-customvoice",
            speaker_id=f"qwen3_{voice}",
        )

    use_kokoro = mode == "kokoro" or (mode == "hybrid" and index % 2 == 0)
    if lang == "zh":
        if use_kokoro:
            voice = KOKORO_ZH_VOICES[(index // 2 if mode == "hybrid" else index) % len(KOKORO_ZH_VOICES)]
            return VoiceAssignment("kokoro", voice, "z", "synthetic-tts:kokoro-82m", f"kokoro_{voice}")
        voice = QWEN3_ZH_VOICES[(index // 2 if mode == "hybrid" else index) % len(QWEN3_ZH_VOICES)]
        return VoiceAssignment("qwen3-tts", voice, "Chinese", "synthetic-tts:qwen3-tts-1.7b-customvoice", f"qwen3_{voice}")

    if use_kokoro:
        voice = KOKORO_EN_VOICES[(index // 2 if mode == "hybrid" else index) % len(KOKORO_EN_VOICES)]
        return VoiceAssignment("kokoro", voice, "a", "synthetic-tts:kokoro-82m", f"kokoro_{voice}")
    voice = QWEN3_EN_VOICES[(index // 2 if mode == "hybrid" else index) % len(QWEN3_EN_VOICES)]
    return VoiceAssignment("qwen3-tts", voice, "English", "synthetic-tts:qwen3-tts-1.7b-customvoice", f"qwen3_{voice}")


def split_pause_sentences(text: str) -> list[str]:
    """Split a ``pause_expected`` multi-sentence prompt cleanly on sentence boundaries."""
    parts = [p.strip() for p in re.split(r"(?<=[.!?。！？])\s*", text.strip()) if p.strip()]
    return parts if len(parts) >= 2 else [text.strip()]


def float_to_pcm16_16k(
    samples: Any,
    src_sr: int,
    *,
    target_sr: int = SAMPLE_RATE,
    target_peak: float = TARGET_PEAK,
    lead_s: float = LEAD_SILENCE_S,
    tail_s: float = TAIL_SILENCE_S,
    trim_threshold: float = 0.002,
) -> bytes:
    """Resample float audio to 16 kHz mono, trim dead air, peak-normalize, and return s16le PCM."""
    import numpy as np
    from scipy.signal import resample_poly

    arr = np.asarray(samples, dtype=np.float32)
    if arr.ndim > 1:
        arr = arr.mean(axis=-1)
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    if arr.size == 0:
        return b""

    if int(src_sr) != int(target_sr):
        g = math.gcd(int(target_sr), int(src_sr))
        arr = resample_poly(arr, int(target_sr) // g, int(src_sr) // g).astype(np.float32)

    # Trim leading/trailing near-silence before adding consistent padding.
    active = np.flatnonzero(np.abs(arr) >= trim_threshold)
    if active.size == 0:
        return b""
    pad_edge = int(0.03 * target_sr)
    lo = max(0, int(active[0]) - pad_edge)
    hi = min(arr.size, int(active[-1]) + pad_edge)
    arr = arr[lo:hi]

    peak = float(np.max(np.abs(arr)))
    if peak > 1e-6:
        arr = arr * (target_peak / peak)

    lead = np.zeros(int(round(lead_s * target_sr)), dtype=np.float32)
    tail = np.zeros(int(round(tail_s * target_sr)), dtype=np.float32)
    padded = np.concatenate([lead, arr, tail])
    clipped = np.clip(padded, -0.999, 0.999)
    pcm16 = np.round(clipped * 32767.0).astype("<i2")
    return pcm16.tobytes()


def join_sentence_segments(
    segments: Sequence[tuple[Any, int]],
    *,
    pause_s: float = DEFAULT_PAUSE_S,
    target_sr: int = SAMPLE_RATE,
) -> bytes:
    """Resample each sentence segment cleanly and splice exact ``pause_s`` silence between them."""
    import numpy as np
    from scipy.signal import resample_poly

    cleaned: list[Any] = []
    for samples, src_sr in segments:
        arr = np.asarray(samples, dtype=np.float32)
        if arr.ndim > 1:
            arr = arr.mean(axis=-1)
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
        if arr.size == 0:
            continue
        if int(src_sr) != int(target_sr):
            g = math.gcd(int(target_sr), int(src_sr))
            arr = resample_poly(arr, int(target_sr) // g, int(src_sr) // g).astype(np.float32)
        active = np.flatnonzero(np.abs(arr) >= 0.002)
        if active.size == 0:
            continue
        pad_edge = int(0.03 * target_sr)
        cleaned.append(arr[max(0, int(active[0]) - pad_edge) : min(arr.size, int(active[-1]) + pad_edge)])

    if not cleaned:
        return b""

    gap = np.zeros(int(round(pause_s * target_sr)), dtype=np.float32)
    pieces: list[Any] = []
    for idx, seg in enumerate(cleaned):
        if idx > 0:
            pieces.append(gap)
        pieces.append(seg)
    combined = np.concatenate(pieces)
    return float_to_pcm16_16k(combined, target_sr, target_sr=target_sr)


def _make_kokoro_synthesizer() -> Callable[[str, VoiceAssignment, int], tuple[Any, int]]:
    import kokoro  # type: ignore[import-not-found]
    import numpy as np

    pipelines: dict[str, Any] = {}

    def _synth(text: str, assign: VoiceAssignment, attempt: int) -> tuple[Any, int]:
        del attempt
        if assign.lang_hint not in pipelines:
            pipelines[assign.lang_hint] = kokoro.KPipeline(lang_code=assign.lang_hint, repo_id=KOKORO_REPO)
        pipe = pipelines[assign.lang_hint]
        chunks = [np.asarray(audio, dtype=np.float32) for _, _, audio in pipe(text, voice=assign.voice, speed=1.0)]
        if not chunks:
            return np.zeros(0, dtype=np.float32), 24000
        return np.concatenate(chunks), 24000

    return _synth


def _make_qwen3_synthesizer(gpu_id: str) -> Callable[[str, VoiceAssignment, int], tuple[Any, int]]:
    import torch  # type: ignore[import-not-found]
    from qwen_tts import Qwen3TTSModel  # type: ignore[import-not-found]

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
    model = Qwen3TTSModel.from_pretrained(QWEN3_TTS_REPO, device_map=device, dtype=dtype)

    def _synth(text: str, assign: VoiceAssignment, attempt: int) -> tuple[Any, int]:
        torch.manual_seed(20261208 + attempt * 97 + sum(ord(c) for c in text) % 1000)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(20261208 + attempt * 97)
        wavs, sr = model.generate_custom_voice(
            text=text,
            language=assign.lang_hint,
            speaker=assign.voice,
        )
        return wavs[0], int(sr)

    del gpu_id
    return _synth


def synthesize_prompt_pcm(
    prompt: dict[str, Any],
    assign: VoiceAssignment,
    synth_fn: Callable[[str, VoiceAssignment, int], tuple[Any, int]],
    *,
    pause_s: float = DEFAULT_PAUSE_S,
    max_attempts: int = 3,
) -> tuple[bytes, Any]:
    """Synthesize one prompt to validated 16 kHz mono PCM16, retrying short/silent outputs."""
    text = str(prompt["text"]).strip()
    pause_expected = bool(prompt.get("pause_expected", False))
    last_reason = "empty output"
    for attempt in range(max_attempts):
        if pause_expected:
            sentences = split_pause_sentences(text)
            segs = [synth_fn(sent, assign, attempt) for sent in sentences]
            pcm = join_sentence_segments(segs, pause_s=pause_s)
        else:
            raw, sr = synth_fn(text, assign, attempt)
            pcm = float_to_pcm16_16k(raw, sr)
        stats = compute_pcm_stats(pcm, sample_rate=SAMPLE_RATE, channels=CHANNELS)
        quality = check_audio_quality(stats, min_duration_s=MIN_SYNTH_DURATION_S, min_rms=MIN_SYNTH_RMS)
        if quality.ok:
            return pcm, stats
        last_reason = "; ".join(quality.warnings)
    raise RuntimeError(f"TTS synthesis failed quality gate for {prompt['id']!r} after {max_attempts} attempts: {last_reason}")


def run_engine_pass(
    prompts_path: Path,
    output_dir: Path,
    *,
    engine_filter: str,
    assignment_mode: str = "hybrid",
    gpu_id: str = "0",
    pause_s: float = DEFAULT_PAUSE_S,
    overwrite: bool = False,
    synth_fn: Callable[[str, VoiceAssignment, int], tuple[Any, int]] | None = None,
) -> dict[str, Any]:
    """Synthesize all prompts assigned to ``engine_filter`` and atomically update ``manifest.jsonl``."""
    prompts = load_prompts(prompts_path)
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "manifest.jsonl"
    entries = load_manifest(manifest_path)
    existing_ids = {e["id"] for e in entries if (output_dir / f"{e['id']}.wav").is_file()}

    targets: list[tuple[int, dict[str, Any], VoiceAssignment]] = []
    for idx, prompt in enumerate(prompts):
        assign = assign_voice(prompt, idx, mode=assignment_mode)
        if assign.engine != engine_filter:
            continue
        if not overwrite and prompt["id"] in existing_ids:
            continue
        targets.append((idx, prompt, assign))

    if not targets:
        return {"engine": engine_filter, "generated": 0, "skipped": len(prompts)}

    if synth_fn is None:
        synth_fn = _make_kokoro_synthesizer() if engine_filter == "kokoro" else _make_qwen3_synthesizer(gpu_id)

    generated = 0
    for _, prompt, assign in targets:
        pid = prompt["id"]
        pcm, stats = synthesize_prompt_pcm(prompt, assign, synth_fn, pause_s=pause_s)
        wav_path = output_dir / f"{pid}.wav"
        write_wav_s16le(wav_path, pcm, sample_rate=SAMPLE_RATE, channels=CHANNELS)
        entry = {
            "id": pid,
            "wav": wav_path.name,
            "category": prompt.get("category", "uncategorized"),
            "language": prompt.get("language", "en"),
            "reference": prompt["text"],
            "expected_terms": list(prompt.get("expected_terms") or []),
            "pause_expected": bool(prompt.get("pause_expected", False)),
            "duration_s": round(stats.duration_s, 3),
            "sample_rate": stats.sample_rate,
            "rms": round(stats.rms, 5),
            "peak": round(stats.peak, 4),
            "clipped": bool(stats.clipped),
            "mic": assign.mic_label,
            "speaker_id": assign.speaker_id,
            "created_at": dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z"),
        }
        entries = upsert_manifest_entry(entries, entry)
        write_manifest_atomic(manifest_path, entries)
        generated += 1
        print(f"[{engine_filter}] {pid}: {stats.duration_s:.2f}s rms={stats.rms:.4f} voice={assign.speaker_id}", flush=True)

    # Sort manifest to match canonical prompt script order.
    order = {p["id"]: i for i, p in enumerate(prompts)}
    entries.sort(key=lambda e: order.get(e["id"], 99999))
    write_manifest_atomic(manifest_path, entries)
    return {"engine": engine_filter, "generated": generated, "total_in_manifest": len(entries)}


def _run_hybrid_orchestrator(args: argparse.Namespace) -> int:
    env = os.environ.copy()
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    env["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    script = str(Path(__file__).resolve())
    common = [
        "--prompts", str(args.prompts),
        "--output", str(args.output),
        "--mode", "hybrid",
        "--gpu", str(args.gpu),
        "--pause-s", str(args.pause_s),
    ]
    if args.overwrite:
        common.append("--overwrite")

    steps = [
        ("kokoro", ["uv", "run", "--no-project", "--with", "kokoro", "--with", "misaki[en,zh]", "--with", "scipy", "--with", "soundfile", "python", script, "--engine", "kokoro", *common]),
        ("qwen3-tts", ["uv", "run", "--no-project", "--with", "qwen-tts", "--with", "scipy", "--with", "soundfile", "python", script, "--engine", "qwen3-tts", *common]),
    ]
    for label, cmd in steps:
        print(f"=== Running {label} TTS pass ===", flush=True)
        proc = subprocess.run(cmd, env=env, check=False)
        if proc.returncode != 0:
            print(f"TTS pass '{label}' failed with exit code {proc.returncode}", file=sys.stderr)
            return proc.returncode
    return 0


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate Apache-2.0 multi-speaker TTS eval set for voice-agent-asr-bench.")
    p.add_argument("--prompts", type=Path, default=Path("prompts/v0.1.jsonl"))
    p.add_argument("--output", type=Path, default=Path("recordings/v0.1-tts"))
    p.add_argument("--engine", choices=("all", "kokoro", "qwen3-tts"), default="all")
    p.add_argument("--mode", choices=("hybrid", "qwen3-tts", "kokoro"), default="hybrid")
    p.add_argument("--gpu", default="0")
    p.add_argument("--pause-s", type=float, default=DEFAULT_PAUSE_S)
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.engine == "all":
        return _run_hybrid_orchestrator(args)
    summary = run_engine_pass(
        args.prompts,
        args.output,
        engine_filter=args.engine,
        assignment_mode=args.mode,
        gpu_id=args.gpu,
        pause_s=args.pause_s,
        overwrite=args.overwrite,
    )
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
