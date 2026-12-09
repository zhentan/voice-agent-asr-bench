#!/usr/bin/env python3
"""Validate recorded ASR sessions and package a CC-BY-4.0 Hugging Face dataset.

Reads a recorded session directory (manifest.jsonl + 16 kHz mono s16le WAVs),
validates audio specs, schema fields, and zero-PII hygiene, then exports:
  - dataset/data/test-00000-of-00001.parquet (standard HF Audio struct via pyarrow)
    or metadata_only.jsonl (non-audio metadata fallback) / --validate-only mode
  - dataset/README.md (HF Dataset Card with YAML frontmatter & bucket stats)
"""

from __future__ import annotations

import argparse, io, json, math, os, re, shutil, sys, tempfile, unicodedata, urllib.parse, wave
from array import array
from collections import Counter, defaultdict
from pathlib import Path

SAMPLE_RATE, CHANNELS, SAMPLE_WIDTH = 16000, 1, 2
DEFAULT_MIN_DURATION_S, DEFAULT_MAX_DURATION_S, DEFAULT_CLIP_THRESHOLD = 0.15, 60.0, 0.99
PARQUET_SHARD_REL, METADATA_JSONL_REL, README_REL = "data/test-00000-of-00001.parquet", "metadata_only.jsonl", "README.md"

VALID_CATEGORIES = ("en_code", "zh_code", "code_switch", "short_commands", "multi_sentence_pauses")
VALID_LANGUAGES = ("en", "zh", "en-zh")

DATASET_FIELDS: tuple[tuple[str, str], ...] = (
    ("id", "string"), ("audio", "audio"), ("category", "string"), ("language", "string"),
    ("reference", "string"), ("expected_terms", "list_string"), ("pause_expected", "bool"),
    ("duration_s", "float64"), ("sample_rate", "int32"), ("rms", "float64"), ("peak", "float64"),
    ("clipped", "bool"), ("mic", "string"), ("speaker_id", "string"), ("created_at", "string"),
)

PII_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("local_home_path", re.compile(r"(?:/home/|/Users/|/root/|[A-Za-z]:[/\\]Users[/\\])")),
    ("users_path", re.compile(r"(?<![A-Za-z0-9_])Users[/\\]")),
    ("local_host_path", re.compile(r"(?:/(?:mnt|media|tmp|var|etc)/|(?<![A-Za-z0-9_])[A-Za-z]:\\)")),
    ("email_address", re.compile(r"(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
    ("hf_token", re.compile(r"(?<![A-Za-z0-9_])hf_(?!repo\b|dataset\b|space\b|hub\b|url\b|link\b|id\b|api\b|cache\b)[A-Za-z0-9_-]{3,}")),
    ("github_token", re.compile(r"(?<![A-Za-z0-9_])(?:ghp_|gho_|github_pat_)[A-Za-z0-9_-]{3,}")),
    ("api_key", re.compile(r"(?<![A-Za-z0-9_-])(?:sk-[A-Za-z0-9_-]{3,}|AIza[0-9A-Za-z_-]{3,}|AKIA[0-9A-Z]{16}\b)")),
    ("bearer_token", re.compile(r"\bBearer\s+\S+")),
    ("mac_address", re.compile(r"(?<![0-9A-Fa-f:-])(?:[0-9A-Fa-f]{2}[:-]){5}[0-9A-Fa-f]{2}(?![0-9A-Fa-f:-])")),
)
PAUSE_TAG_RE = re.compile(r"<\s*pause\b[^>]*>|\[\s*pause\b[^\]]*\]", re.IGNORECASE)
SAFE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_UNICODE_ESCAPE_RE = re.compile(r"\\u([0-9A-Fa-f]{4})")


def _decoded_variants(text: str) -> list[str]:
    candidates = [text]
    if "%" in text:
        u1 = urllib.parse.unquote(text)
        if u1 != text:
            candidates.append(u1)
            u2 = urllib.parse.unquote(u1)
            if u2 != u1:
                candidates.append(u2)
    extra: list[str] = []
    for item in candidates:
        if "\\" in item:
            unesc = _UNICODE_ESCAPE_RE.sub(lambda m: chr(int(m.group(1), 16)), item).replace(r"\/", "/").replace("\\\\", "\\")
            if unesc != item:
                extra.append(unesc)
                if "%" in unesc:
                    extra.append(urllib.parse.unquote(unesc))
        nfkc = unicodedata.normalize("NFKC", item)
        if nfkc != item:
            extra.append(nfkc)
    return list(dict.fromkeys([*candidates, *extra]))


def find_pii_matches(text: str) -> list[str]:
    variants = _decoded_variants(text)
    return [label for label, pattern in PII_PATTERNS if any(pattern.search(v) for v in variants)]


def encode_clean_wav_bytes(
    pcm_bytes: bytes, sample_rate: int = SAMPLE_RATE, channels: int = CHANNELS, sample_width: int = SAMPLE_WIDTH
) -> bytes:
    """Encode validated PCM frames into a fresh RIFF/WAVE buffer with zero extra chunks."""
    frame_bytes = sample_width * channels
    if frame_bytes <= 0 or len(pcm_bytes) % frame_bytes != 0:
        raise ValueError("PCM byte length is not aligned to WAV frame size")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels); wf.setsampwidth(sample_width); wf.setframerate(sample_rate); wf.writeframes(pcm_bytes)
    return buf.getvalue()


def _inspect_audio_stats(raw_pcm: bytes, sample_rate: int, channels: int) -> dict:
    frame_bytes = SAMPLE_WIDTH * channels
    aligned_len = (len(raw_pcm) // frame_bytes) * frame_bytes
    if aligned_len == 0:
        return {"duration_s": 0.0, "rms": 0.0, "peak": 0.0, "clipped": False}
    samples = array("h")
    samples.frombytes(raw_pcm[:aligned_len])
    if sys.byteorder != "little":
        samples.byteswap()
    peak = max(abs(s) for s in samples) / 32768.0
    rms = math.sqrt(sum(s * s for s in samples) / (len(samples) * (32768.0**2)))
    return {"duration_s": round((len(samples) // channels) / float(sample_rate), 3),
            "rms": round(rms, 6), "peak": round(peak, 6), "clipped": peak >= DEFAULT_CLIP_THRESHOLD}


def validate_wav_file(
    wav_path: Path, min_duration_s: float = DEFAULT_MIN_DURATION_S, max_duration_s: float = DEFAULT_MAX_DURATION_S
) -> tuple[dict, list[str]]:
    errors: list[str] = []
    safe_name = "<redacted>" if find_pii_matches(wav_path.name) else wav_path.name
    if not wav_path.exists():
        return {}, [f"missing WAV file: {safe_name}"]
    if not wav_path.is_file():
        return {}, [f"WAV path is not a regular file: {safe_name}"]
    if wav_path.stat().st_size == 0:
        return {}, [f"empty WAV file: {safe_name}"]
    try:
        with wave.open(str(wav_path), "rb") as wf:
            channels, sample_width, sample_rate = wf.getnchannels(), wf.getsampwidth(), wf.getframerate()
            nframes, comptype = wf.getnframes(), wf.getcomptype()
            raw_pcm = wf.readframes(nframes)
    except (wave.Error, EOFError, OSError) as exc:
        detail = exc.strerror if isinstance(exc, OSError) and exc.strerror else type(exc).__name__
        return {}, [f"unreadable WAV {safe_name}: {detail}"]

    if comptype != "NONE": errors.append(f"{safe_name}: expected uncompressed PCM, got {comptype}")
    if sample_rate != SAMPLE_RATE: errors.append(f"{safe_name}: expected sample_rate={SAMPLE_RATE}, got {sample_rate}")
    if channels != CHANNELS: errors.append(f"{safe_name}: expected mono (channels=1), got {channels}")
    if sample_width != SAMPLE_WIDTH: errors.append(f"{safe_name}: expected s16le (sampwidth=2), got {sample_width}")
    if nframes <= 0:
        return {}, [*errors, f"{safe_name}: WAV contains zero audio frames"]
    expected_bytes = nframes * channels * sample_width
    if expected_bytes <= 0 or len(raw_pcm) != expected_bytes:
        return {}, [*errors, f"{safe_name}: truncated WAV PCM data (got {len(raw_pcm)} bytes, expected {expected_bytes})"]

    stats = (_inspect_audio_stats(raw_pcm, sample_rate=sample_rate, channels=channels) if sample_width == SAMPLE_WIDTH
             else {"duration_s": round(nframes / float(sample_rate or 1), 3), "rms": 0.0, "peak": 0.0, "clipped": False})
    if stats["duration_s"] < min_duration_s:
        errors.append(f"{safe_name}: duration {stats['duration_s']:.3f}s < min {min_duration_s:.3f}s")
    if stats["duration_s"] > max_duration_s:
        errors.append(f"{safe_name}: duration {stats['duration_s']:.3f}s > max {max_duration_s:.3f}s")
    clean_wav = encode_clean_wav_bytes(raw_pcm, sample_rate, channels, sample_width) if not errors else b""
    meta = {"sample_rate": sample_rate, "channels": channels, "sample_width": sample_width,
            "num_bytes": len(clean_wav), "clean_wav_bytes": clean_wav, **stats}
    return meta, errors


def _scan_decoded_pii(obj: object, field_path: str, prefix: str, errors: list[str]) -> None:
    if isinstance(obj, str):
        errors.extend(f"{prefix}: field '{field_path}' matched PII/path pattern '{m}'" for m in find_pii_matches(obj))
    elif isinstance(obj, dict):
        for key, value in obj.items():
            key_str = str(key)
            key_matches = find_pii_matches(key_str)
            if key_matches:
                errors.extend(f"{prefix}: key under '{field_path}' matched PII/path pattern '{m}'" for m in key_matches)
            safe_key = "<redacted>" if key_matches else key_str
            child_path = f"{field_path}.{safe_key}" if field_path else safe_key
            _scan_decoded_pii(value, child_path, prefix, errors)
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            _scan_decoded_pii(item, f"{field_path}[{idx}]" if field_path else f"[{idx}]", prefix, errors)


def _check_entry_pii(entry: dict, prefix: str) -> list[str]:
    errors: list[str] = []
    _scan_decoded_pii(entry, "", prefix, errors)
    return errors


def validate_session(
    input_dir: Path, min_duration_s: float = DEFAULT_MIN_DURATION_S, max_duration_s: float = DEFAULT_MAX_DURATION_S
) -> tuple[list[dict], list[str]]:
    manifest_path = input_dir / "manifest.jsonl"
    if not manifest_path.exists():
        return [], [f"manifest.jsonl not found in {input_dir}"]
    lines = [line.strip() for line in manifest_path.read_text(encoding="utf-8").splitlines() if line.strip()]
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
            errors.append(f"{prefix}: invalid JSON ({exc.msg})"); continue
        if not isinstance(entry, dict):
            errors.append(f"{prefix}: expected JSON object"); continue

        clip_id = entry.get("id")
        id_valid = isinstance(clip_id, str) and bool(SAFE_ID_RE.fullmatch(clip_id)) and ".." not in clip_id
        prefix = f"id={clip_id}" if (id_valid and not find_pii_matches(clip_id)) else f"line {line_no}"
        errors.extend(_check_entry_pii(entry, prefix))
        if not id_valid:
            errors.append(f"{prefix}: invalid id"); continue
        if clip_id in seen_ids:
            errors.append(f"{prefix}: duplicate id in manifest"); continue
        seen_ids.add(clip_id)

        category, language = entry.get("category"), entry.get("language")
        if category not in VALID_CATEGORIES: errors.append(f"{prefix}: invalid category")
        if language not in VALID_LANGUAGES: errors.append(f"{prefix}: invalid language")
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
            errors.append(f"{prefix}: wav must be a relative filename"); continue
        wav_path_obj = Path(wav_rel)
        if wav_path_obj.is_absolute() or "\\" in wav_rel or ".." in wav_path_obj.parts:
            errors.append(f"{prefix}: wav must be a clean relative path"); continue
        wav_full = (input_dir / wav_path_obj).resolve()
        if not wav_full.is_relative_to(root_resolved):
            errors.append(f"{prefix}: wav path escapes input directory"); continue

        wav_meta, wav_errors = validate_wav_file(wav_full, min_duration_s, max_duration_s)
        errors.extend(f"{prefix}: {err}" for err in wav_errors)
        if wav_errors:
            continue
        records.append({
            "id": clip_id, "wav": wav_rel, "category": category, "language": language,
            "reference": reference.strip() if isinstance(reference, str) else "",
            "expected_terms": list(expected_terms) if isinstance(expected_terms, list) else [],
            "pause_expected": bool(pause_expected), "duration_s": float(wav_meta["duration_s"]),
            "sample_rate": int(wav_meta["sample_rate"]), "rms": float(wav_meta["rms"]),
            "peak": float(wav_meta["peak"]), "clipped": bool(wav_meta["clipped"]),
            "mic": str(entry.get("mic") or "unknown"), "speaker_id": str(entry.get("speaker_id") or "speaker_01"),
            "created_at": str(entry.get("created_at") or ""),
            "_num_bytes": int(wav_meta["num_bytes"]), "_clean_wav_bytes": wav_meta["clean_wav_bytes"],
        })
    return records, errors


def _hf_arrow_metadata() -> dict:
    return {"info": {"features": {
        name: ({"sampling_rate": SAMPLE_RATE, "_type": "Audio"} if kind == "audio"
               else {"feature": {"dtype": "string", "_type": "Value"}, "_type": "Sequence"} if kind == "list_string"
               else {"dtype": kind, "_type": "Value"})
        for name, kind in DATASET_FIELDS
    }}}


def _yaml_features_block() -> str:
    lines: list[str] = []
    for name, kind in DATASET_FIELDS:
        lines.append(f"    - name: {name}")
        if kind == "audio": lines.extend(["      dtype:", "        audio:", f"          sampling_rate: {SAMPLE_RATE}"])
        elif kind == "list_string": lines.append("      sequence: string")
        else: lines.append(f"      dtype: {kind}")
    return "\n".join(lines)


def _clean_wav_bytes_for_record(rec: dict, input_dir: Path) -> bytes:
    cached = rec.get("_clean_wav_bytes")
    if isinstance(cached, (bytes, bytearray)) and cached: return bytes(cached)
    wav_meta, wav_errors = validate_wav_file(input_dir / rec["wav"])
    if wav_errors: raise ValueError("Cannot export WAV: " + "; ".join(wav_errors))
    return bytes(wav_meta["clean_wav_bytes"])


def _import_pyarrow():
    try:
        import pyarrow as pa, pyarrow.parquet as pq
    except ImportError as exc:
        raise RuntimeError(
            "pyarrow is required for Parquet export. Run with `uv run --with pyarrow python scripts/package_hf_dataset.py ...` or use `--validate-only` / `--format jsonl`."
        ) from exc
    return pa, pq


def export_parquet(records: list[dict], input_dir: Path, parquet_path: Path) -> int:
    pa, pq = _import_pyarrow()
    type_map = {
        "string": pa.string(), "list_string": pa.list_(pa.string()), "bool": pa.bool_(),
        "float64": pa.float64(), "int32": pa.int32(),
        "audio": pa.struct([pa.field("bytes", pa.binary()), pa.field("path", pa.string())]),
    }
    schema = pa.schema([pa.field(n, type_map[k]) for n, k in DATASET_FIELDS],
                       metadata={b"huggingface": json.dumps(_hf_arrow_metadata()).encode("utf-8")})
    rows = [{
        "id": r["id"], "audio": {"bytes": _clean_wav_bytes_for_record(r, input_dir), "path": f"{r['id']}.wav"},
        "category": r["category"], "language": r["language"], "reference": r["reference"],
        "expected_terms": list(r["expected_terms"]), "pause_expected": bool(r["pause_expected"]),
        "duration_s": float(r["duration_s"]), "sample_rate": int(r["sample_rate"]),
        "rms": float(r["rms"]), "peak": float(r["peak"]), "clipped": bool(r["clipped"]),
        "mic": r["mic"], "speaker_id": r["speaker_id"], "created_at": r["created_at"],
    } for r in records]
    parquet_path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), parquet_path, compression="snappy")
    return parquet_path.stat().st_size


def export_jsonl_fallback(records: list[dict], jsonl_path: Path) -> int:
    jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps({**{k: v for k, v in r.items() if not k.startswith("_")}, "wav": f"{r['id']}.wav"}, ensure_ascii=False) for r in records]
    jsonl_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return jsonl_path.stat().st_size


def _assert_no_symlink_under(root: Path, rel_path: str) -> Path:
    if root.is_symlink(): raise ValueError("Refusing symlinked output directory")
    rel = Path(rel_path)
    if rel.is_absolute() or ".." in rel.parts or "\\" in rel_path:
        raise ValueError(f"Invalid package-owned relative path: {rel_path!r}")
    cur = root
    for part in rel.parts:
        cur = cur / part
        if cur.is_symlink(): raise ValueError(f"Refusing symlinked output path: {cur.relative_to(root).as_posix()}")
    return cur


def _validate_output_targets(output_dir: Path, staged_rels: tuple[str, ...], retire_rels: tuple[str, ...], *, need_data_dir: bool) -> None:
    if output_dir.is_symlink(): raise ValueError("Refusing symlinked output directory")
    if output_dir.exists() and not output_dir.is_dir(): raise ValueError("Output path exists and is not a directory")
    data_dir = output_dir / "data"
    if data_dir.is_symlink(): raise ValueError("Refusing symlinked output subdirectory: data")
    if need_data_dir and data_dir.exists() and not data_dir.is_dir(): raise ValueError("Output data path exists and is not a directory")
    for rel in (*staged_rels, *retire_rels):
        dest = _assert_no_symlink_under(output_dir, rel)
        if dest.exists() and dest.is_dir(): raise ValueError(f"Output target is a directory: {rel}")


def _validate_staged_artifact(stage_data: Path, expected_rows: int, *, metadata_only: bool) -> None:
    if metadata_only:
        lines = [ln for ln in stage_data.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if len(lines) != expected_rows:
            raise ValueError(f"Staged JSONL row count mismatch: got {len(lines)}, expected {expected_rows}")
        for idx, ln in enumerate(lines, start=1):
            obj = json.loads(ln)
            if not isinstance(obj, dict): raise ValueError(f"Staged JSONL line {idx} is not a JSON object")
            errs = _check_entry_pii(obj, f"staged_jsonl:{idx}")
            if errs: raise ValueError("Staged JSONL failed PII checks: " + "; ".join(errs))
        return
    _, pq = _import_pyarrow()
    table = pq.read_table(stage_data)
    if table.num_rows != expected_rows or "audio" not in table.column_names:
        raise ValueError(f"Staged Parquet failed schema/row check (rows={table.num_rows}, expected={expected_rows})")
    for idx, audio in enumerate(table.column("audio").to_pylist()):
        wav_bytes = audio.get("bytes") if isinstance(audio, dict) else None
        if not isinstance(wav_bytes, (bytes, bytearray)) or not wav_bytes:
            raise ValueError(f"Staged Parquet row {idx} has empty audio bytes")
        with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
            nframes, ch, sw, sr = wf.getnframes(), wf.getnchannels(), wf.getsampwidth(), wf.getframerate()
            pcm = wf.readframes(nframes)
        if (sr, ch, sw) != (SAMPLE_RATE, CHANNELS, SAMPLE_WIDTH) or nframes <= 0 or len(pcm) != nframes * ch * sw:
            raise ValueError(f"Staged Parquet row {idx} failed embedded WAV verification")


def _try_rmdir_if_empty(path: Path) -> None:
    if path.is_dir() and not path.is_symlink():
        try: path.rmdir()
        except OSError: pass


def _commit_staged_outputs(
    output_dir: Path, stage_dir: Path, staged_rels: tuple[str, ...], retire_rels: tuple[str, ...], *, metadata_only: bool
) -> None:
    _validate_output_targets(output_dir, staged_rels, retire_rels, need_data_dir=not metadata_only)
    created_data = not (output_dir / "data").exists()
    backup_dir = Path(tempfile.mkdtemp(prefix=".pkg_backup_", dir=str(output_dir)))
    backed_up: list[tuple[Path, Path]] = []
    placed: list[Path] = []
    try:
        for rel in (*staged_rels, *retire_rels):
            dest = _assert_no_symlink_under(output_dir, rel)
            if dest.exists():
                bkp = backup_dir / rel
                bkp.parent.mkdir(parents=True, exist_ok=True)
                os.replace(dest, bkp)
                backed_up.append((dest, bkp))
        for rel in staged_rels:
            dest = _assert_no_symlink_under(output_dir, rel)
            dest.parent.mkdir(parents=True, exist_ok=True)
            os.replace(stage_dir / rel, dest)
            placed.append(dest)
        if metadata_only:
            _try_rmdir_if_empty(output_dir / "data")
    except BaseException:
        for dest in reversed(placed): dest.unlink(missing_ok=True)
        for dest, bkp in reversed(backed_up):
            dest.parent.mkdir(parents=True, exist_ok=True)
            os.replace(bkp, dest)
        if created_data: _try_rmdir_if_empty(output_dir / "data")
        raise
    finally:
        shutil.rmtree(backup_dir, ignore_errors=True)


def build_dataset_card(
    records: list[dict], dataset_name: str = "voice-agent-asr-bench-v0.1", total_bytes: int | None = None, *, metadata_only: bool = False
) -> str:
    num_examples = len(records)
    total_audio_s = round(sum(float(r.get("duration_s", 0.0)) for r in records), 2)
    num_bytes = total_bytes if total_bytes is not None else sum(int(r.get("_num_bytes", 0)) for r in records)
    cat_counts, langs = Counter(r["category"] for r in records), Counter(r["language"] for r in records)
    cat_durations: defaultdict[str, float] = defaultdict(float)
    for rec in records:
        cat_durations[rec["category"]] += float(rec.get("duration_s", 0.0))
    mics = {str(r["mic"]) for r in records if r.get("mic")}
    speakers = {str(r["speaker_id"]) for r in records if r.get("speaker_id")}
    clipped_count = sum(1 for r in records if r.get("clipped"))

    bucket_rows = "\n".join(f"| `{c}` | {cat_counts[c]} | {cat_durations[c]:.2f} |" for c in VALID_CATEGORIES)
    mic_summary = ", ".join(f"`{m}`" for m in sorted(mics)) if mics else "`openrayneo.channel1` (wearable / bone-conduction default)"
    if metadata_only:
        extra_tags, pretty_suffix, split_yaml = "  - metadata-only\n", " (Metadata-Only)", ""
        notice = (
            f"> **Metadata-Only Export — NOT an audio-shard export.** Generated via `--format jsonl` "
            f"(`{METADATA_JSONL_REL}`, {num_bytes} bytes) with no Parquet audio split or embedded WAV audio bytes. "
            f"Do NOT publish as an audio dataset; re-run with `uv run --with pyarrow python scripts/package_hf_dataset.py --format parquet ...` "
            f"to build `{PARQUET_SHARD_REL}`.\n\n"
        )
        split_line = f"- **Export Mode**: Metadata-only (`{METADATA_JSONL_REL}`, {num_examples} clips, {total_audio_s:.2f}s referenced audio; no audio bytes embedded)"
        format_line = "- **Audio Format**: Not embedded in this metadata-only export (source recordings validated as `16 kHz` mono PCM16 `s16le`)"
    else:
        extra_tags, pretty_suffix, notice = "", "", ""
        split_yaml = (
            f"configs:\n  - config_name: default\n    data_files:\n      - split: test\n        path: {PARQUET_SHARD_REL}\n"
            f"dataset_info:\n  features:\n{_yaml_features_block()}\n"
            f"  splits:\n    - name: test\n      num_examples: {num_examples}\n      num_bytes: {num_bytes}\n"
        )
        split_line = f"- **Split**: `test` ({num_examples} clips, {total_audio_s:.2f}s total audio)"
        format_line = f"- **Audio Format**: `16 kHz` mono PCM16 (`s16le`) WAV freshly re-encoded (zero metadata chunks) in Hugging Face `Audio` Parquet shard (`{PARQUET_SHARD_REL}`)"

    all_synthetic = bool(mics) and all(m.startswith("synthetic-tts:") for m in mics)
    synth_tag = "  - synthetic-speech\n" if all_synthetic else ""
    capture_line = (
        "2. Audio is synthesized via Apache-2.0 multi-speaker TTS (`scripts/generate_tts_eval_set.py`: "
        "`hexgrad/Kokoro-82M` + `Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice`) at `16 kHz` mono `s16le` with zero human voiceprints."
        if all_synthetic
        else "2. Recordings are captured via Linux PipeWire (`scripts/record_eval_set.py`, defaulting to `openrayneo.channel1` or `default`) at `16 kHz` mono `s16le`."
    )
    pretty_name_yaml = (
        json.dumps(f"Voice Coding Agent & Wearable EN/ZH ASR Benchmark ({dataset_name}){pretty_suffix}", ensure_ascii=False)
        .replace("\u2028", "\\u2028").replace("\u2029", "\\u2029").replace("\x85", "\\x85")
    )
    return (
        f"---\nlicense: cc-by-4.0\nlanguage:\n  - en\n  - zh\ntask_categories:\n  - automatic-speech-recognition\n"
        f"tags:\n  - asr\n  - code-switching\n  - voice-agent\n  - bilingual\n  - developer-speech\n{synth_tag}{extra_tags}"
        f"pretty_name: {pretty_name_yaml}\n{split_yaml}---\n\n"
        f"# {dataset_name}\n\n{notice}"
        f"Open bilingual (English & Mandarin Chinese) speech evaluation dataset targeting real-world "
        f"**voice coding agents**, **intra-sentence EN↔ZH code-switching**, **developer jargon & homophones**, "
        f"and **wearable / bone-conduction microphones**.\n\n"
        f"- **Benchmark Code & Runner (GitHub):** https://github.com/zhentan/voice-agent-asr-bench\n"
        f"- **Live Leaderboard (HF Space):** https://huggingface.co/spaces/zhen9436/voice-agent-asr-bench\n\n"
        f"## Dataset Statistics\n\n"
        f"{split_line}\n"
        f"- **Languages**: `en` ({langs['en']}), `zh` ({langs['zh']}), `en-zh` ({langs['en-zh']})\n"
        f"{format_line}\n"
        f"- **Microphones**: {mic_summary}\n"
        f"- **Anonymous Speakers**: {len(speakers) if speakers else 1} (clipped takes: {clipped_count})\n\n"
        f"| Category | Clips | Total Duration (s) |\n| --- | ---: | ---: |\n{bucket_rows}\n\n"
        f"## Microphone & Recording Methodology\n\n"
        f"1. Clips are scripted from `prompts/v0.1.jsonl` across 5 balanced buckets (`en_code`, `zh_code`, `code_switch`, `short_commands`, `multi_sentence_pauses`).\n"
        f"{capture_line}\n"
        f"3. Every clip undergoes automated validation for duration bounds, RMS floor, clipping (`peak >= 0.99`), clean references (no inline `<pause>` tags), fresh clean PCM16 WAV re-encoding with measured stats, and zero PII/host-path/secret leakage before export.\n\n"
        f"## Privacy & Licensing\n\n"
        f"- **License**: [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/).\n"
        f"- **Privacy**: All prompts are synthetic developer commands with zero PII, personal names, hostnames, absolute filesystem paths, emails, secrets/tokens, or MAC addresses. Speakers are represented exclusively by anonymous IDs (e.g. `speaker_01`).\n"
    )


def _validate_frontmatter_yaml(frontmatter: str) -> tuple[dict | None, list[str]]:
    try: import yaml  # type: ignore[import-untyped]
    except ImportError: yaml = None
    if yaml is not None:
        try:
            parsed = yaml.safe_load(frontmatter)
        except yaml.YAMLError as exc:
            mark = getattr(exc, "problem_mark", None)
            loc = f" at line {mark.line + 1}" if mark is not None else ""
            return None, [f"README.md YAML frontmatter parse error{loc} ({type(exc).__name__})"]
        return (parsed, []) if isinstance(parsed, dict) else (None, ["README.md YAML frontmatter must be a YAML mapping"])
    for lineno, raw in enumerate(frontmatter.splitlines(), start=1):
        s = raw.strip()
        if not s or s.startswith(("#", "-")): continue
        key, sep, rest = s.partition(":")
        if not sep: return None, [f"README.md YAML frontmatter malformed entry at line {lineno}"]
        val = rest.strip()
        quoted = (val.startswith('"') and val.endswith('"')) or (val.startswith("'") and val.endswith("'"))
        if val and not quoted and (": " in val or val.endswith(":")):
            return None, [f"README.md YAML frontmatter unquoted mapping indicator in '{key.strip()}' at line {lineno}"]
    return None, []


def verify_dataset_card(card_text: str, *, metadata_only: bool = False) -> list[str]:
    if not card_text.startswith("---\n"): return ["README.md missing opening YAML frontmatter delimiter '---'"]
    end_idx = card_text.find("\n---\n", 4)
    if end_idx == -1: return ["README.md missing closing YAML frontmatter delimiter '---'"]
    frontmatter = card_text[4:end_idx]
    parsed_fm, errors = _validate_frontmatter_yaml(frontmatter)
    required = ["license: cc-by-4.0", "language:", "task_categories:", "automatic-speech-recognition"]
    required.append("metadata-only") if metadata_only else required.extend(["configs:", "dataset_info:", f"path: {PARQUET_SHARD_REL}"])
    errors.extend(f"README.md YAML frontmatter missing required entry: {req}" for req in required if req not in frontmatter)
    if metadata_only:
        errors.extend(f"metadata-only README.md frontmatter must not declare {f!r}" for f in ("configs:", "data_files:", "dataset_info:", "data/test-", ".parquet", "audio:") if f in frontmatter)
        if METADATA_JSONL_REL not in card_text: errors.append(f"metadata-only README.md must reference {METADATA_JSONL_REL}")
    elif "data/test-*" in frontmatter:
        errors.append("README.md YAML frontmatter must declare exact shard path, not glob 'data/test-*'")
    if parsed_fm is not None: _scan_decoded_pii(parsed_fm, "frontmatter", "README.md", errors)
    errors.extend(f"README.md matched PII/path pattern '{m}'" for m in find_pii_matches(card_text))
    return errors


def package_dataset(
    input_dir: Path, output_dir: Path, *, validate_only: bool = False, export_format: str = "parquet",
    dataset_name: str = "voice-agent-asr-bench-v0.1", min_duration_s: float = DEFAULT_MIN_DURATION_S,
    max_duration_s: float = DEFAULT_MAX_DURATION_S,
) -> dict:
    records, errors = validate_session(input_dir, min_duration_s=min_duration_s, max_duration_s=max_duration_s)
    if errors: raise ValueError("Validation failed:\n- " + "\n- ".join(errors))
    summary: dict = {
        "status": "ok", "clip_count": len(records), "validate_only": validate_only,
        "total_audio_s": round(sum(r["duration_s"] for r in records), 3),
        "categories": dict(Counter(r["category"] for r in records)),
    }
    if validate_only: return summary

    chosen_format = export_format
    if chosen_format == "auto":
        try: _import_pyarrow(); chosen_format = "parquet"
        except RuntimeError: chosen_format = "jsonl"
    if chosen_format not in ("parquet", "jsonl"): raise ValueError(f"Unsupported export format: {export_format}")
    if chosen_format == "parquet": _import_pyarrow()
    is_metadata_only = chosen_format == "jsonl"
    data_rel = METADATA_JSONL_REL if is_metadata_only else PARQUET_SHARD_REL
    staged_rels, retire_rels = (data_rel, README_REL), ((PARQUET_SHARD_REL,) if is_metadata_only else (METADATA_JSONL_REL,))
    _validate_output_targets(output_dir, staged_rels, retire_rels, need_data_dir=not is_metadata_only)

    created_out = not output_dir.exists()
    if created_out:
        output_dir.mkdir(parents=True, exist_ok=True)
    stage_dir = Path(tempfile.mkdtemp(prefix=".pkg_stage_", dir=str(output_dir)))
    committed = False
    try:
        stage_data = stage_dir / data_rel
        artifact_bytes = export_jsonl_fallback(records, stage_data) if is_metadata_only else export_parquet(records, input_dir, stage_data)
        _validate_staged_artifact(stage_data, len(records), metadata_only=is_metadata_only)
        card_text = build_dataset_card(records, dataset_name=dataset_name, total_bytes=artifact_bytes, metadata_only=is_metadata_only)
        card_errors = verify_dataset_card(card_text, metadata_only=is_metadata_only)
        if card_errors: raise ValueError("Generated dataset card failed checks: " + "; ".join(card_errors))
        (stage_dir / README_REL).write_text(card_text, encoding="utf-8")
        _commit_staged_outputs(output_dir, stage_dir, staged_rels, retire_rels, metadata_only=is_metadata_only)
        committed = True
    finally:
        shutil.rmtree(stage_dir, ignore_errors=True)
        if created_out and not committed:
            _try_rmdir_if_empty(output_dir)
    summary.update({"format": chosen_format, "metadata_only": is_metadata_only, "data_file": str(output_dir / data_rel),
                    "readme": str(output_dir / README_REL), "num_bytes": artifact_bytes})
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Validate & package recorded ASR dataset for Hugging Face.")
    p.add_argument("--input", type=Path, required=True, help="Recorded session dir containing manifest.jsonl.")
    p.add_argument("--output", type=Path, default=Path("dataset"), help="Output Hugging Face dataset folder.")
    p.add_argument("--dataset-name", default="voice-agent-asr-bench-v0.1")
    p.add_argument("--format", choices=["parquet", "jsonl", "auto"], default="parquet")
    p.add_argument("--validate-only", action="store_true", help="Validate manifest + WAVs without writing files.")
    p.add_argument("--min-duration-s", type=float, default=DEFAULT_MIN_DURATION_S)
    p.add_argument("--max-duration-s", type=float, default=DEFAULT_MAX_DURATION_S)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        summary = package_dataset(
            args.input, args.output, validate_only=args.validate_only, export_format=args.format,
            dataset_name=args.dataset_name, min_duration_s=args.min_duration_s, max_duration_s=args.max_duration_s,
        )
    except (ValueError, RuntimeError) as exc:
        print(str(exc), file=sys.stderr); return 1
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
