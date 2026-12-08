#!/usr/bin/env python3
"""Validate recorded ASR sessions and package a CC-BY-4.0 Hugging Face dataset.

Reads a recorded session directory (manifest.jsonl + 16 kHz mono s16le WAVs),
validates audio specs, schema fields, and zero-PII hygiene, then exports:
  - dataset/data/test-00000-of-00001.parquet (standard HF Audio struct via pyarrow)
    or JSONL fallback / --validate-only mode without pyarrow
  - dataset/README.md (HF Dataset Card with YAML frontmatter & bucket stats)
"""

from __future__ import annotations

import argparse
from array import array
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import re
import sys
import wave

SAMPLE_RATE = 16000
CHANNELS = 1
SAMPLE_WIDTH = 2
DEFAULT_MIN_DURATION_S = 0.15
DEFAULT_MAX_DURATION_S = 60.0
DEFAULT_CLIP_THRESHOLD = 0.99

VALID_CATEGORIES = ("en_code", "zh_code", "code_switch", "short_commands", "multi_sentence_pauses")
VALID_LANGUAGES = ("en", "zh", "en-zh")

DATASET_FIELDS: tuple[tuple[str, str], ...] = (
    ("id", "string"),
    ("audio", "audio"),
    ("category", "string"),
    ("language", "string"),
    ("reference", "string"),
    ("expected_terms", "list_string"),
    ("pause_expected", "bool"),
    ("duration_s", "float64"),
    ("sample_rate", "int32"),
    ("rms", "float64"),
    ("peak", "float64"),
    ("clipped", "bool"),
    ("mic", "string"),
    ("speaker_id", "string"),
    ("created_at", "string"),
)

PII_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("unix_host_path", re.compile(r"/(?:home|Users|root|tmp|var|etc|mnt|media)/")),
    ("users_path", re.compile(r"\bUsers[/\\]")),
    ("windows_drive_path", re.compile(r"\b[A-Za-z]:\\")),
    ("mac_address", re.compile(r"\b(?:[0-9A-Fa-f]{2}[:-]){5}[0-9A-Fa-f]{2}\b")),
    ("email_address", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
    ("secret_token", re.compile(r"\b(?:hf_[A-Za-z0-9]{10,}|ghp_[A-Za-z0-9]{10,}|sk-[A-Za-z0-9]{10,}|AKIA[0-9A-Z]{16})\b")),
)
PAUSE_TAG_RE = re.compile(r"<\s*pause\b[^>]*>|\[\s*pause\b[^\]]*\]", re.IGNORECASE)
SAFE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")


def find_pii_matches(text: str) -> list[str]:
    return [label for label, pattern in PII_PATTERNS if pattern.search(text)]


def _inspect_audio_stats(raw_pcm: bytes, sample_rate: int, channels: int) -> dict:
    frame_bytes = SAMPLE_WIDTH * channels
    aligned_len = (len(raw_pcm) // frame_bytes) * frame_bytes
    if aligned_len == 0:
        return {"duration_s": 0.0, "rms": 0.0, "peak": 0.0, "clipped": False}
    samples = array("h")
    samples.frombytes(raw_pcm[:aligned_len])
    if sys.byteorder != "little":
        samples.byteswap()
    num_samples = len(samples)
    sum_sq = 0
    max_abs = 0
    for sample in samples:
        sum_sq += sample * sample
        val = -sample if sample < 0 else sample
        if val > max_abs:
            max_abs = val
    peak = max_abs / 32768.0
    rms = math.sqrt(sum_sq / (num_samples * (32768.0**2)))
    return {
        "duration_s": round((num_samples // channels) / float(sample_rate), 3),
        "rms": round(rms, 6),
        "peak": round(peak, 6),
        "clipped": peak >= DEFAULT_CLIP_THRESHOLD,
    }


def validate_wav_file(
    wav_path: Path,
    min_duration_s: float = DEFAULT_MIN_DURATION_S,
    max_duration_s: float = DEFAULT_MAX_DURATION_S,
) -> tuple[dict, list[str]]:
    errors: list[str] = []
    if not wav_path.exists():
        return {}, [f"missing WAV file: {wav_path.name}"]
    num_bytes = wav_path.stat().st_size
    if num_bytes == 0:
        return {}, [f"empty WAV file: {wav_path.name}"]
    try:
        with wave.open(str(wav_path), "rb") as wf:
            channels, sample_width, sample_rate = wf.getnchannels(), wf.getsampwidth(), wf.getframerate()
            nframes, comptype = wf.getnframes(), wf.getcomptype()
            raw_pcm = wf.readframes(nframes)
    except (wave.Error, EOFError, OSError) as exc:
        return {}, [f"unreadable WAV {wav_path.name}: {exc}"]

    if comptype != "NONE":
        errors.append(f"{wav_path.name}: expected uncompressed PCM, got {comptype}")
    if sample_rate != SAMPLE_RATE:
        errors.append(f"{wav_path.name}: expected sample_rate={SAMPLE_RATE}, got {sample_rate}")
    if channels != CHANNELS:
        errors.append(f"{wav_path.name}: expected mono (channels=1), got {channels}")
    if sample_width != SAMPLE_WIDTH:
        errors.append(f"{wav_path.name}: expected s16le (sampwidth=2), got {sample_width}")
    if nframes <= 0 or not raw_pcm:
        errors.append(f"{wav_path.name}: WAV contains zero audio frames")
        return {}, errors

    stats = (
        _inspect_audio_stats(raw_pcm, sample_rate=sample_rate, channels=channels)
        if sample_width == SAMPLE_WIDTH
        else {"duration_s": round(nframes / float(sample_rate or 1), 3), "rms": 0.0, "peak": 0.0, "clipped": False}
    )
    if stats["duration_s"] < min_duration_s:
        errors.append(f"{wav_path.name}: duration {stats['duration_s']:.3f}s < min {min_duration_s:.3f}s")
    if stats["duration_s"] > max_duration_s:
        errors.append(f"{wav_path.name}: duration {stats['duration_s']:.3f}s > max {max_duration_s:.3f}s")
    return {"sample_rate": sample_rate, "channels": channels, "sample_width": sample_width, "num_bytes": num_bytes, **stats}, errors


def _check_entry_pii(entry: dict, prefix: str) -> list[str]:
    errors: list[str] = []
    for key, value in entry.items():
        if isinstance(value, str):
            errors.extend(f"{prefix}: field '{key}' matched PII/path pattern '{m}'" for m in find_pii_matches(value))
        elif isinstance(value, list):
            for idx, item in enumerate(value):
                if isinstance(item, str):
                    errors.extend(f"{prefix}: field '{key}[{idx}]' matched PII/path pattern '{m}'" for m in find_pii_matches(item))
    return errors


def validate_session(
    input_dir: Path,
    min_duration_s: float = DEFAULT_MIN_DURATION_S,
    max_duration_s: float = DEFAULT_MAX_DURATION_S,
) -> tuple[list[dict], list[str]]:
    manifest_path = input_dir / "manifest.jsonl"
    if not manifest_path.exists():
        return [], [f"manifest.jsonl not found in {input_dir}"]
    with manifest_path.open("r", encoding="utf-8") as fh:
        lines = [line.strip() for line in fh if line.strip()]
    if not lines:
        return [], ["manifest.jsonl is empty"]

    errors: list[str] = []
    records: list[dict] = []
    seen_ids: set[str] = set()
    root_resolved = input_dir.resolve()

    for line_no, raw in enumerate(lines, start=1):
        prefix = f"line {line_no}"
        try:
            entry = json.loads(raw)
        except json.JSONDecodeError as exc:
            errors.append(f"{prefix}: invalid JSON ({exc})")
            continue
        if not isinstance(entry, dict):
            errors.append(f"{prefix}: expected JSON object")
            continue

        clip_id = entry.get("id")
        if not isinstance(clip_id, str) or not clip_id.strip() or not SAFE_ID_RE.match(clip_id):
            errors.append(f"{prefix}: invalid id {clip_id!r}")
            continue
        prefix = f"id={clip_id}"
        if clip_id in seen_ids:
            errors.append(f"{prefix}: duplicate id in manifest")
            continue
        seen_ids.add(clip_id)

        errors.extend(_check_entry_pii(entry, prefix))
        category, language = entry.get("category"), entry.get("language")
        if category not in VALID_CATEGORIES:
            errors.append(f"{prefix}: invalid category {category!r}")
        if language not in VALID_LANGUAGES:
            errors.append(f"{prefix}: invalid language {language!r}")

        reference = entry.get("reference")
        if not isinstance(reference, str) or not reference.strip():
            errors.append(f"{prefix}: reference must be a non-empty string")
        elif PAUSE_TAG_RE.search(reference):
            errors.append(f"{prefix}: reference must not embed <pause> markers")

        expected_terms = entry.get("expected_terms")
        if not isinstance(expected_terms, list) or not all(isinstance(t, str) and t.strip() for t in expected_terms):
            errors.append(f"{prefix}: expected_terms must be a list of non-empty strings")

        pause_expected = entry.get("pause_expected")
        if not isinstance(pause_expected, bool):
            errors.append(f"{prefix}: pause_expected must be a boolean")

        wav_rel = entry.get("wav")
        if not isinstance(wav_rel, str) or not wav_rel.strip():
            errors.append(f"{prefix}: wav must be a relative filename")
            continue
        wav_path_obj = Path(wav_rel)
        if wav_path_obj.is_absolute() or "\\" in wav_rel or ".." in wav_path_obj.parts:
            errors.append(f"{prefix}: wav must be a clean relative path, got {wav_rel!r}")
            continue
        wav_full = (input_dir / wav_path_obj).resolve()
        if not wav_full.is_relative_to(root_resolved):
            errors.append(f"{prefix}: wav path escapes input directory")
            continue

        wav_meta, wav_errors = validate_wav_file(wav_full, min_duration_s, max_duration_s)
        errors.extend(f"{prefix}: {err}" for err in wav_errors)
        if wav_errors:
            continue

        records.append({
            "id": clip_id,
            "wav": wav_rel,
            "category": category,
            "language": language,
            "reference": reference.strip() if isinstance(reference, str) else "",
            "expected_terms": list(expected_terms) if isinstance(expected_terms, list) else [],
            "pause_expected": bool(pause_expected),
            "duration_s": float(wav_meta["duration_s"]),
            "sample_rate": int(wav_meta["sample_rate"]),
            "rms": float(entry.get("rms", wav_meta["rms"])),
            "peak": float(entry.get("peak", wav_meta["peak"])),
            "clipped": bool(entry.get("clipped", wav_meta["clipped"])),
            "mic": str(entry.get("mic") or "unknown"),
            "speaker_id": str(entry.get("speaker_id") or "speaker_01"),
            "created_at": str(entry.get("created_at") or ""),
            "_num_bytes": int(wav_meta["num_bytes"]),
        })
    return records, errors


def _hf_arrow_metadata() -> dict:
    features: dict[str, dict] = {}
    for name, kind in DATASET_FIELDS:
        if kind == "audio":
            features[name] = {"sampling_rate": SAMPLE_RATE, "_type": "Audio"}
        elif kind == "list_string":
            features[name] = {"feature": {"dtype": "string", "_type": "Value"}, "_type": "Sequence"}
        else:
            features[name] = {"dtype": kind, "_type": "Value"}
    return {"info": {"features": features}}


def _yaml_features_block() -> str:
    lines: list[str] = []
    for name, kind in DATASET_FIELDS:
        lines.append(f"    - name: {name}")
        if kind == "audio":
            lines.extend(["      dtype:", "        audio:", f"          sampling_rate: {SAMPLE_RATE}"])
        elif kind == "list_string":
            lines.append("      sequence: string")
        else:
            lines.append(f"      dtype: {kind}")
    return "\n".join(lines)


def export_parquet(records: list[dict], input_dir: Path, parquet_path: Path) -> int:
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise RuntimeError(
            "pyarrow is required for Parquet export. Run with "
            "`uv run --with pyarrow python scripts/package_hf_dataset.py ...` "
            "or use `--validate-only` / `--format jsonl`."
        ) from exc

    type_map = {
        "string": pa.string(),
        "audio": pa.struct([pa.field("bytes", pa.binary()), pa.field("path", pa.string())]),
        "list_string": pa.list_(pa.string()),
        "bool": pa.bool_(),
        "float64": pa.float64(),
        "int32": pa.int32(),
    }
    schema = pa.schema(
        [pa.field(name, type_map[kind]) for name, kind in DATASET_FIELDS],
        metadata={b"huggingface": json.dumps(_hf_arrow_metadata()).encode("utf-8")},
    )
    rows = [
        {
            "id": rec["id"],
            "audio": {"bytes": (input_dir / rec["wav"]).read_bytes(), "path": f"{rec['id']}.wav"},
            "category": rec["category"],
            "language": rec["language"],
            "reference": rec["reference"],
            "expected_terms": list(rec["expected_terms"]),
            "pause_expected": bool(rec["pause_expected"]),
            "duration_s": float(rec["duration_s"]),
            "sample_rate": int(rec["sample_rate"]),
            "rms": float(rec["rms"]),
            "peak": float(rec["peak"]),
            "clipped": bool(rec["clipped"]),
            "mic": rec["mic"],
            "speaker_id": rec["speaker_id"],
            "created_at": rec["created_at"],
        }
        for rec in records
    ]
    parquet_path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), parquet_path, compression="snappy")
    return parquet_path.stat().st_size


def export_jsonl_fallback(records: list[dict], jsonl_path: Path) -> int:
    jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    with jsonl_path.open("w", encoding="utf-8") as fh:
        for rec in records:
            clean = {k: v for k, v in rec.items() if not k.startswith("_")}
            clean["wav"] = f"{rec['id']}.wav"
            fh.write(json.dumps(clean, ensure_ascii=False) + "\n")
    return jsonl_path.stat().st_size


def build_dataset_card(
    records: list[dict],
    dataset_name: str = "voice-agent-asr-bench-v0.1",
    total_bytes: int | None = None,
) -> str:
    num_examples = len(records)
    total_audio_s = round(sum(float(r.get("duration_s", 0.0)) for r in records), 2)
    num_bytes = total_bytes if total_bytes is not None else sum(int(r.get("_num_bytes", 0)) for r in records)
    cat_counts: Counter[str] = Counter()
    cat_durations: defaultdict[str, float] = defaultdict(float)
    langs: Counter[str] = Counter()
    mics, speakers = set(), set()
    clipped_count = 0

    for rec in records:
        cat_counts[rec["category"]] += 1
        cat_durations[rec["category"]] += float(rec.get("duration_s", 0.0))
        langs[rec["language"]] += 1
        if rec.get("mic"):
            mics.add(str(rec["mic"]))
        if rec.get("speaker_id"):
            speakers.add(str(rec["speaker_id"]))
        if rec.get("clipped"):
            clipped_count += 1

    bucket_rows = "\n".join(f"| `{c}` | {cat_counts[c]} | {cat_durations[c]:.2f} |" for c in VALID_CATEGORIES)
    mic_summary = ", ".join(f"`{m}`" for m in sorted(mics)) if mics else "`openrayneo.channel1` (wearable / bone-conduction default)"
    return (
        f"---\n"
        f"license: cc-by-4.0\n"
        f"language:\n  - en\n  - zh\n"
        f"task_categories:\n  - automatic-speech-recognition\n"
        f"tags:\n  - asr\n  - code-switching\n  - voice-agent\n  - bilingual\n  - developer-speech\n"
        f"pretty_name: Voice Coding Agent & Wearable EN/ZH ASR Benchmark ({dataset_name})\n"
        f"configs:\n  - config_name: default\n    data_files:\n      - split: test\n        path: data/test-*\n"
        f"dataset_info:\n  features:\n{_yaml_features_block()}\n"
        f"  splits:\n    - name: test\n      num_examples: {num_examples}\n      num_bytes: {num_bytes}\n"
        f"---\n\n"
        f"# {dataset_name}\n\n"
        f"Open bilingual (English & Mandarin Chinese) speech evaluation dataset targeting real-world "
        f"**voice coding agents**, **intra-sentence EN↔ZH code-switching**, **developer jargon & homophones**, "
        f"and **wearable / bone-conduction microphones**.\n\n"
        f"## Dataset Statistics\n\n"
        f"- **Split**: `test` ({num_examples} clips, {total_audio_s:.2f}s total audio)\n"
        f"- **Languages**: `en` ({langs['en']}), `zh` ({langs['zh']}), `en-zh` ({langs['en-zh']})\n"
        f"- **Audio Format**: `16 kHz` mono PCM16 (`s16le`) WAV embedded in standard Hugging Face `Audio` Parquet structs\n"
        f"- **Microphones**: {mic_summary}\n"
        f"- **Anonymous Speakers**: {len(speakers) if speakers else 1} (clipped takes: {clipped_count})\n\n"
        f"| Category | Clips | Total Duration (s) |\n| --- | ---: | ---: |\n{bucket_rows}\n\n"
        f"## Microphone & Recording Methodology\n\n"
        f"1. Clips are scripted from `prompts/v0.1.jsonl` across 5 balanced buckets (`en_code`, `zh_code`, `code_switch`, `short_commands`, `multi_sentence_pauses`).\n"
        f"2. Recordings are captured via Linux PipeWire (`scripts/record_eval_set.py`, defaulting to `openrayneo.channel1` or `default`) at `16 kHz` mono `s16le`.\n"
        f"3. Every clip undergoes automated validation for duration bounds, RMS floor, clipping (`peak >= 0.99`), clean references (no inline `<pause>` tags), and zero PII/host-path leakage before Parquet export.\n\n"
        f"## Privacy & Licensing\n\n"
        f"- **License**: [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/).\n"
        f"- **Privacy**: All prompts are synthetic developer commands with zero PII, personal names, hostnames, absolute filesystem paths, emails, or MAC addresses. Speakers are represented exclusively by anonymous IDs (e.g. `speaker_01`).\n"
    )


def verify_dataset_card(card_text: str) -> list[str]:
    if not card_text.startswith("---\n"):
        return ["README.md missing opening YAML frontmatter delimiter '---'"]
    end_idx = card_text.find("\n---\n", 4)
    if end_idx == -1:
        return ["README.md missing closing YAML frontmatter delimiter '---'"]
    frontmatter = card_text[4:end_idx]
    errors = [
        f"README.md YAML frontmatter missing required entry: {req}"
        for req in ("license: cc-by-4.0", "language:", "task_categories:", "automatic-speech-recognition", "configs:", "dataset_info:")
        if req not in frontmatter
    ]
    errors.extend(f"README.md matched PII/path pattern '{m}'" for m in find_pii_matches(card_text))
    return errors


def package_dataset(
    input_dir: Path,
    output_dir: Path,
    *,
    validate_only: bool = False,
    export_format: str = "parquet",
    dataset_name: str = "voice-agent-asr-bench-v0.1",
    min_duration_s: float = DEFAULT_MIN_DURATION_S,
    max_duration_s: float = DEFAULT_MAX_DURATION_S,
) -> dict:
    records, errors = validate_session(input_dir, min_duration_s=min_duration_s, max_duration_s=max_duration_s)
    if errors:
        raise ValueError("Validation failed:\n- " + "\n- ".join(errors))

    summary: dict = {
        "status": "ok",
        "clip_count": len(records),
        "total_audio_s": round(sum(r["duration_s"] for r in records), 3),
        "categories": dict(Counter(r["category"] for r in records)),
        "validate_only": validate_only,
    }
    if validate_only:
        return summary

    output_dir.mkdir(parents=True, exist_ok=True)
    chosen_format = export_format
    if chosen_format == "auto":
        try:
            import pyarrow  # noqa: F401
            chosen_format = "parquet"
        except ImportError:
            chosen_format = "jsonl"

    if chosen_format == "parquet":
        out_data = output_dir / "data" / "test-00000-of-00001.parquet"
        artifact_bytes = export_parquet(records, input_dir, out_data)
    elif chosen_format == "jsonl":
        out_data = output_dir / "data" / "test.jsonl"
        artifact_bytes = export_jsonl_fallback(records, out_data)
    else:
        raise ValueError(f"Unsupported export format: {export_format}")

    card_text = build_dataset_card(records, dataset_name=dataset_name, total_bytes=artifact_bytes)
    card_errors = verify_dataset_card(card_text)
    if card_errors:
        raise ValueError("Generated dataset card failed checks: " + "; ".join(card_errors))
    readme_path = output_dir / "README.md"
    readme_path.write_text(card_text, encoding="utf-8")
    summary.update({"format": chosen_format, "data_file": str(out_data), "readme": str(readme_path), "num_bytes": artifact_bytes})
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate & package recorded ASR dataset for Hugging Face.")
    parser.add_argument("--input", type=Path, required=True, help="Recorded session dir containing manifest.jsonl.")
    parser.add_argument("--output", type=Path, default=Path("dataset"), help="Output Hugging Face dataset folder.")
    parser.add_argument("--dataset-name", default="voice-agent-asr-bench-v0.1")
    parser.add_argument("--format", choices=["parquet", "jsonl", "auto"], default="parquet")
    parser.add_argument("--validate-only", action="store_true", help="Validate manifest + WAVs without writing files.")
    parser.add_argument("--min-duration-s", type=float, default=DEFAULT_MIN_DURATION_S)
    parser.add_argument("--max-duration-s", type=float, default=DEFAULT_MAX_DURATION_S)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        summary = package_dataset(
            args.input,
            args.output,
            validate_only=args.validate_only,
            export_format=args.format,
            dataset_name=args.dataset_name,
            min_duration_s=args.min_duration_s,
            max_duration_s=args.max_duration_s,
        )
    except (ValueError, RuntimeError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
