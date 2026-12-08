"""Schema dataclasses, dataset/catalog loaders, and payload validation for asr_bench.

Conforms strictly to ``SCHEMA.md`` and stays stdlib-only at import time (using
``PyYAML`` when installed, with a clean minimal YAML/JSON fallback parser).
"""

from __future__ import annotations

import dataclasses
import hashlib
import io
import json
import re
import wave
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

from asr_bench.validation import (
    ALLOWED_ENGINES,
    PRIVACY_PATTERNS,
    SCHEMA_VERSION,
    check_privacy_decoded,
    find_payload_errors,
    validate_results_payload,
)

EXPECTED_SAMPLE_RATE = 16000
ALLOWED_CATEGORIES: tuple[str, ...] = (
    "en_code", "zh_code", "code_switch", "short_commands", "multi_sentence_pauses",
)
ALLOWED_LANGUAGES: tuple[str, ...] = ("en", "zh", "en-zh")

SAFE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
_WINDOWS_ABS_RE = re.compile(r"^[A-Za-z]:[\\/]")
_INT_RE = re.compile(r"^-?\d+$")
_FLOAT_RE = re.compile(r"^-?(?:\d+\.\d*|\.\d+|\d+[eE][+-]?\d+|\d+\.\d+[eE][+-]?\d+)$")


def validate_clip_id(raw_id: Any) -> str:
    """Validate a safe, filename-friendly clip ID without traversal or leading dots."""
    if not isinstance(raw_id, str):
        raise ValueError("Clip id must be a non-empty string")
    clip_id = raw_id.strip()
    if not clip_id or ".." in clip_id or not SAFE_ID_RE.match(clip_id):
        raise ValueError(f"Unsafe or empty clip id: {raw_id!r}")
    return clip_id


def _validate_expected_terms(raw: Any, *, context: str = "expected_terms") -> list[str]:
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise ValueError(f"{context} must be a list of non-empty strings")
    cleaned: list[str] = []
    for item in raw:
        if not isinstance(item, str) or not item.strip():
            raise ValueError(f"{context} must be a list of non-empty strings")
        cleaned.append(item.strip())
    return cleaned


def inspect_wav_bytes(raw: bytes) -> tuple[int, float, bytes]:
    """Validate complete 16 kHz mono s16le WAV bytes and return ``(sample_rate, duration_s, pcm)``."""
    try:
        with wave.open(io.BytesIO(raw), "rb") as wf:
            sr, nf, ch, sw = wf.getframerate(), wf.getnframes(), wf.getnchannels(), wf.getsampwidth()
            if wf.getcomptype() != "NONE" or sr != EXPECTED_SAMPLE_RATE or ch != 1 or sw != 2 or nf <= 0:
                raise ValueError("WAV must be non-empty 16kHz mono 16-bit PCM")
            pcm = wf.readframes(nf)
    except (wave.Error, EOFError, OSError) as err:
        raise ValueError(f"Invalid WAV data: {err}") from err
    expected_bytes = nf * ch * sw
    if len(pcm) != expected_bytes:
        raise ValueError(f"Truncated WAV PCM data (expected {expected_bytes} bytes, got {len(pcm)})")
    return sr, round(nf / sr, 3), pcm


def inspect_wav_file(wav_path: Path) -> tuple[int, float] | None:
    """Return ``(sample_rate, duration_s)`` for complete 16 kHz mono s16le WAVs, else ``None``."""
    try:
        with wave.open(str(wav_path), "rb") as wf:
            sr, nf, ch, sw = wf.getframerate(), wf.getnframes(), wf.getnchannels(), wf.getsampwidth()
            if wf.getcomptype() != "NONE" or sr != EXPECTED_SAMPLE_RATE or ch != 1 or sw != 2 or nf <= 0:
                return None
            pcm = wf.readframes(nf)
    except (wave.Error, EOFError, OSError):
        return None
    if len(pcm) != nf * ch * sw:
        return None
    return sr, round(nf / sr, 3)


def _is_absolute_or_unsafe_relpath(raw_wav: str) -> bool:
    if not raw_wav or Path(raw_wav).is_absolute() or _WINDOWS_ABS_RE.match(raw_wav):
        return True
    if raw_wav.startswith(("~", "/", "\\")):
        return True
    if ".." in Path(raw_wav).parts or ".." in raw_wav.replace("\\", "/").split("/"):
        return True
    return bool(check_privacy_decoded(raw_wav, label="wav"))


@dataclass
class PromptClip:
    """Single 16 kHz mono WAV evaluation clip and its metadata."""

    id: str
    wav: str
    category: str = "uncategorized"
    language: str | None = None
    reference: str = ""
    expected_terms: list[str] = field(default_factory=list)
    pause_expected: bool = False
    duration_s: float = 0.0
    sample_rate: int = EXPECTED_SAMPLE_RATE
    rms: float | None = None
    peak: float | None = None
    clipped: bool | None = None
    mic: str | None = None
    speaker_id: str | None = None
    created_at: str | None = None

    def __post_init__(self) -> None:
        self.id = validate_clip_id(self.id)
        raw_wav = str(self.wav).strip()
        if _is_absolute_or_unsafe_relpath(raw_wav):
            raise ValueError("PromptClip.wav must be a safe relative path")
        self.wav = Path(raw_wav).as_posix()
        self.category = (str(self.category).strip() if self.category else "") or "uncategorized"
        if self.language is not None:
            self.language = str(self.language).strip() or None
        self.reference = (str(self.reference) if self.reference is not None else "").strip()
        self.expected_terms = _validate_expected_terms(self.expected_terms, context="PromptClip.expected_terms")
        self.pause_expected = bool(self.pause_expected)
        self.duration_s = round(float(self.duration_s), 3)
        self.sample_rate = int(self.sample_rate)

    def attach_source_path(self, path: Path) -> PromptClip:
        """Bind local WAV path outside dataclass fields so serialization never leaks host paths."""
        object.__setattr__(self, "_source_path", Path(path).resolve())
        return self

    def resolve_source_path(self, dataset_dir: Path | None = None) -> Path:
        """Locate the WAV on disk using the attached path or ``dataset_dir / self.wav``."""
        attached = getattr(self, "_source_path", None)
        if attached is not None:
            return Path(attached)
        if dataset_dir is not None:
            return (Path(dataset_dir).expanduser().resolve() / self.wav).resolve()
        raise FileNotFoundError(f"No local WAV path bound for clip {self.id!r}")

    def read_pcm(self, dataset_dir: Path | None = None) -> bytes:
        """Read validated complete 16 kHz mono s16le PCM bytes from the clip's WAV file."""
        wav_path = self.resolve_source_path(dataset_dir)
        with wave.open(str(wav_path), "rb") as wf:
            sr, nf, ch, sw = wf.getframerate(), wf.getnframes(), wf.getnchannels(), wf.getsampwidth()
            if wf.getcomptype() != "NONE" or sr != EXPECTED_SAMPLE_RATE or ch != 1 or sw != 2 or nf <= 0:
                raise ValueError(f"Clip {self.id!r} WAV must be non-empty 16kHz mono 16-bit PCM")
            pcm = wf.readframes(nf)
        expected_bytes = nf * ch * sw
        if len(pcm) != expected_bytes:
            raise ValueError(
                f"Clip {self.id!r} WAV is truncated (expected {expected_bytes} PCM bytes, got {len(pcm)})"
            )
        return pcm

    def read_wav_bytes(self, dataset_dir: Path | None = None) -> bytes:
        """Read full RIFF/WAVE file bytes from disk after validating PCM completeness."""
        raw = self.resolve_source_path(dataset_dir).read_bytes()
        inspect_wav_bytes(raw)
        return raw

    def to_dict(self) -> dict[str, Any]:
        """Serialize schema-safe clip metadata (never includes host paths)."""
        return dataclasses.asdict(self)


@dataclass
class ModelSpec:
    """Declarative model specification loaded from ``models.yaml``."""

    model_id: str
    display_name: str
    hf_repo: str
    engine: str
    precision: str = "bf16"
    transcript_mode: str = "verbatim"
    enabled: bool = True
    engine_args: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for attr in ("model_id", "display_name", "hf_repo", "precision", "transcript_mode"):
            val = str(getattr(self, attr, "") or "").strip()
            if not val:
                raise ValueError(f"ModelSpec.{attr} must be a non-empty string")
            setattr(self, attr, val)
        if self.engine not in ALLOWED_ENGINES:
            raise ValueError(f"ModelSpec.engine must be one of {', '.join(ALLOWED_ENGINES)}, got {self.engine!r}")
        if not isinstance(self.enabled, bool):
            raise ValueError(f"ModelSpec.enabled must be a bool, got {self.enabled!r}")
        self.engine_args = {} if self.engine_args is None else self.engine_args
        if not isinstance(self.engine_args, dict):
            raise ValueError("ModelSpec.engine_args must be a mapping")


@dataclass
class BenchmarkReport:
    """Top-level benchmark report conforming to ``SCHEMA.md`` section 4."""

    schema_version: str
    generated_at: str
    dataset: dict[str, Any]
    hardware: dict[str, Any]
    models: list[dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        payload = dataclasses.asdict(self)
        validate_results_payload(payload)
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> BenchmarkReport:
        validate_results_payload(payload)
        return cls(
            schema_version=str(payload["schema_version"]),
            generated_at=str(payload["generated_at"]),
            dataset=dict(payload["dataset"]),
            hardware=dict(payload["hardware"]),
            models=[dict(m) for m in payload["models"]],
        )


def _is_private_local_path_value(value: str) -> bool:
    if value.startswith(("/", "~", "./", "../", "\\")) or bool(_WINDOWS_ABS_RE.match(value)):
        return True
    return any(pat.search(value) for _, pat in PRIVACY_PATTERNS)


def resolve_spec_hf_repo(spec: ModelSpec) -> str:
    """Return the privacy-safe effective checkpoint/repo identifier reported for ``spec``."""
    if spec.engine == "faster-whisper":
        override = (spec.engine_args or {}).get("model_name")
        if override is not None and str(override).strip():
            override_str = str(override).strip()
            if not _is_private_local_path_value(override_str):
                return override_str
    return spec.hf_repo


def compute_model_config_fingerprint(spec: ModelSpec, *, repeats: int) -> str:
    """Return a privacy-safe SHA-256 fingerprint of effective ``ModelSpec`` execution config."""
    canonical = json.dumps(
        {
            "hf_repo": resolve_spec_hf_repo(spec),
            "engine": spec.engine,
            "precision": spec.precision,
            "transcript_mode": spec.transcript_mode,
            "engine_args": spec.engine_args,
            "repeats": max(1, int(repeats)),
        },
        sort_keys=True,
        ensure_ascii=False,
        allow_nan=False,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def compute_dataset_fingerprint(
    clips: Sequence[PromptClip],
    *,
    dataset_dir: Path | None = None,
) -> str:
    """Return a deterministic SHA-256 fingerprint of ordered clips, metadata, and PCM bytes."""
    rows = []
    for clip in clips:
        has_source = getattr(clip, "_source_path", None) is not None or dataset_dir is not None
        pcm_sha256 = hashlib.sha256(clip.read_pcm(dataset_dir)).hexdigest() if has_source else None
        rows.append(
            [
                clip.id,
                round(float(clip.duration_s), 3),
                clip.category,
                clip.language,
                clip.reference,
                list(clip.expected_terms),
                bool(clip.pause_expected),
                pcm_sha256,
            ]
        )
    canonical = json.dumps(rows, ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


_inspect_wav = inspect_wav_file


def _clip_from_manifest_row(session_dir: Path, row: Any, line_no: int) -> PromptClip:
    if not isinstance(row, Mapping) or not isinstance(row.get("wav"), str) or not row["wav"].strip():
        raise ValueError(f"manifest.jsonl line {line_no} must be a JSON object with non-empty string 'wav'")
    wav_rel = row["wav"].strip()
    if Path(wav_rel).is_absolute() or _WINDOWS_ABS_RE.match(wav_rel) or wav_rel.startswith(("~", "/", "\\")):
        raise ValueError(f"manifest.jsonl line {line_no} contains absolute wav path")
    wav_path = (session_dir / wav_rel).resolve()
    try:
        rel_posix = wav_path.relative_to(session_dir).as_posix()
    except ValueError as err:
        raise ValueError(f"manifest.jsonl line {line_no} escapes dataset directory") from err
    if any(part.startswith(".") for part in Path(rel_posix).parts) or wav_path.name.startswith("."):
        raise ValueError(f"manifest.jsonl line {line_no} references hidden or staging WAV target")
    if not wav_path.is_file():
        raise ValueError(f"manifest.jsonl line {line_no} references missing WAV file")
    wav_info = _inspect_wav(wav_path)
    if wav_info is None:
        raise ValueError(
            f"manifest.jsonl line {line_no} WAV must be non-empty 16kHz mono 16-bit PCM ({rel_posix})"
        )
    sr, duration_s = wav_info
    raw_id = row["id"] if "id" in row else wav_path.stem
    try:
        clip_id = validate_clip_id(raw_id)
    except ValueError as err:
        raise ValueError(f"manifest.jsonl line {line_no}: {err}") from err
    expected_terms = (
        _validate_expected_terms(row["expected_terms"], context=f"manifest.jsonl line {line_no} expected_terms")
        if "expected_terms" in row
        else []
    )
    return PromptClip(
        id=clip_id,
        wav=rel_posix,
        category=row.get("category") or "uncategorized",
        language=row.get("language"),
        reference=row.get("reference") or "",
        expected_terms=expected_terms,
        pause_expected=bool(row.get("pause_expected", False)),
        duration_s=duration_s,
        sample_rate=sr,
        rms=float(row["rms"]) if row.get("rms") is not None else None,
        peak=float(row["peak"]) if row.get("peak") is not None else None,
        clipped=bool(row["clipped"]) if row.get("clipped") is not None else None,
        mic=str(row["mic"]) if row.get("mic") is not None else None,
        speaker_id=str(row["speaker_id"]) if row.get("speaker_id") is not None else None,
        created_at=str(row["created_at"]) if row.get("created_at") is not None else None,
    ).attach_source_path(wav_path)


def load_dataset(dir_path: str | Path) -> list[PromptClip]:
    """Load 16 kHz mono WAV clips from a rich manifest, minimal OpenRayneo manifest, or bare WAV dir."""
    session_dir = Path(dir_path).expanduser().resolve()
    if not session_dir.is_dir():
        raise FileNotFoundError(f"Dataset directory does not exist: {session_dir.name}")
    manifest_path = session_dir / "manifest.jsonl"
    clips: list[PromptClip] = []
    if manifest_path.is_file():
        seen_ids: set[str] = set()
        for line_no, raw_line in enumerate(manifest_path.read_text(encoding="utf-8").splitlines(), 1):
            if not raw_line.strip():
                continue
            try:
                parsed = json.loads(raw_line)
            except json.JSONDecodeError as err:
                raise ValueError(f"manifest.jsonl line {line_no} is not valid JSON") from err
            clip = _clip_from_manifest_row(session_dir, parsed, line_no)
            if clip.id in seen_ids:
                raise ValueError(f"manifest.jsonl line {line_no} has duplicate clip id {clip.id!r}")
            seen_ids.add(clip.id)
            clips.append(clip)
    else:
        for wav_path in sorted(session_dir.glob("*.wav")):
            if wav_path.name.startswith(".") or wav_path.name.startswith(".take_"):
                continue
            resolved_wav = wav_path.resolve()
            try:
                rel_resolved = resolved_wav.relative_to(session_dir)
            except ValueError as err:
                raise ValueError(f"WAV file {wav_path.name!r} resolves outside dataset directory") from err
            if (
                resolved_wav.name.startswith(".")
                or resolved_wav.name.startswith(".take_")
                or any(part.startswith(".") for part in rel_resolved.parts)
            ):
                continue
            if not resolved_wav.is_file():
                raise ValueError(f"WAV file {wav_path.name!r} does not resolve to an existing file")
            wav_info = _inspect_wav(resolved_wav)
            if wav_info is None:
                continue
            sr, duration_s = wav_info
            clips.append(
                PromptClip(id=wav_path.stem, wav=wav_path.name, duration_s=duration_s, sample_rate=sr)
                .attach_source_path(resolved_wav)
            )
    return clips


def build_dataset_summary(
    name: str,
    clips: Sequence[PromptClip],
    *,
    dataset_dir: Path | None = None,
    dataset_fingerprint: str | None = None,
) -> dict[str, Any]:
    """Build the ``dataset`` summary block conforming to ``SCHEMA.md`` section 4."""
    return {
        "name": str(name).strip() or "unnamed-dataset",
        "clip_count": len(clips),
        "total_audio_s": round(sum(c.duration_s for c in clips), 2),
        "categories": list(dict.fromkeys(c.category for c in clips)),
        "has_references": any(bool((c.reference or "").strip()) for c in clips),
        "dataset_fingerprint": (
            dataset_fingerprint
            if dataset_fingerprint is not None
            else compute_dataset_fingerprint(clips, dataset_dir=dataset_dir)
        ),
    }


def _strip_yaml_comment(line: str) -> str:
    in_single = in_double = False
    for idx, ch in enumerate(line):
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif ch == "#" and not in_single and not in_double and (idx == 0 or line[idx - 1].isspace()):
            return line[:idx].rstrip()
    return line.rstrip()


def _parse_yaml_scalar(raw: str) -> Any:
    val = raw.strip()
    if val in ("", "null", "Null", "NULL", "~"):
        return None
    if val in ("true", "True", "TRUE"):
        return True
    if val in ("false", "False", "FALSE"):
        return False
    if val.startswith("[") and val.endswith("]"):
        try:
            return json.loads(val)
        except json.JSONDecodeError:
            inner = val[1:-1].strip()
            return [] if not inner else [_parse_yaml_scalar(p) for p in inner.split(",")]
    if (val.startswith('"') and val.endswith('"')) or (val.startswith("{") and val.endswith("}")):
        try:
            return json.loads(val)
        except json.JSONDecodeError:
            if val.startswith('"') and val.endswith('"'):
                return val[1:-1]
    if val.startswith("'") and val.endswith("'") and len(val) >= 2:
        return val[1:-1].replace("''", "'")
    if _INT_RE.match(val):
        return int(val)
    if _FLOAT_RE.match(val):
        return float(val)
    return val


def _parse_yaml_block(lines: list[tuple[int, str]], start: int, min_indent: int) -> tuple[Any, int]:
    if start >= len(lines):
        return {}, start
    indent, content = lines[start]
    if content.startswith("- ") or content == "-":
        items: list[Any] = []
        idx = start
        while idx < len(lines):
            cur_indent, cur_text = lines[idx]
            if cur_indent < indent or not (cur_text.startswith("- ") or cur_text == "-"):
                break
            after_dash = cur_text[1:].lstrip()
            if not after_dash:
                val, idx = _parse_yaml_block(lines, idx + 1, cur_indent + 1)
                items.append(val)
            elif re.match(r"^[^:\s][^:]*:(?:\s|$)", after_dash) and not after_dash.startswith(("{", "[", '"', "'")):
                item_indent = cur_indent + (len(cur_text) - len(after_dash))
                synthetic = [(item_indent, after_dash)]
                idx += 1
                while idx < len(lines) and lines[idx][0] > cur_indent:
                    synthetic.append(lines[idx])
                    idx += 1
                val, _ = _parse_yaml_block(synthetic, 0, item_indent)
                items.append(val)
            else:
                items.append(_parse_yaml_scalar(after_dash))
                idx += 1
        return items, idx

    mapping: dict[str, Any] = {}
    idx = start
    while idx < len(lines):
        cur_indent, cur_text = lines[idx]
        if cur_indent < min_indent or cur_indent != indent or cur_text.startswith("- "):
            break
        key, sep, rest = cur_text.partition(":")
        if not sep:
            raise ValueError(f"Malformed YAML line: {cur_text!r}")
        key, rest = key.strip().strip('"').strip("'"), rest.strip()
        idx += 1
        if rest in (">", "|", ">-", "|-", ">+", "|+"):
            block_lines: list[str] = []
            while idx < len(lines) and lines[idx][0] > cur_indent:
                block_lines.append(lines[idx][1])
                idx += 1
            joined = " ".join(block_lines) if rest.startswith(">") else "\n".join(block_lines)
            if not rest.endswith("-") and joined:
                joined += "\n"
            mapping[key] = joined
        elif rest:
            mapping[key] = _parse_yaml_scalar(rest)
        elif idx < len(lines) and lines[idx][0] > cur_indent:
            mapping[key], idx = _parse_yaml_block(lines, idx, lines[idx][0])
        else:
            mapping[key] = None
    return mapping, idx


def parse_minimal_yaml(text: str) -> Any:
    """Stdlib-only minimal YAML subset parser (dicts, lists, scalars, inline JSON collections)."""
    stripped = text.strip()
    if not stripped:
        return {}
    if stripped.startswith(("{", "[")):
        return json.loads(stripped)
    parsed_lines = [
        (len(c) - len(c.lstrip(" ")), c.lstrip(" "))
        for raw in text.splitlines()
        if (c := _strip_yaml_comment(raw)).strip()
    ]
    return {} if not parsed_lines else _parse_yaml_block(parsed_lines, 0, parsed_lines[0][0])[0]


def load_models_catalog(path: str | Path, *, force_fallback: bool = False) -> list[ModelSpec]:
    """Load and validate ``models.yaml`` (using ``PyYAML`` if available, else stdlib fallback)."""
    raw_text = Path(path).expanduser().resolve().read_text(encoding="utf-8")
    if not force_fallback:
        try:
            import yaml  # type: ignore[import-untyped]

            data = yaml.safe_load(raw_text)
        except ImportError:
            data = parse_minimal_yaml(raw_text)
    else:
        data = parse_minimal_yaml(raw_text)

    if not isinstance(data, dict) or not isinstance(data.get("models"), list):
        raise ValueError("models catalog must be a mapping containing a 'models' list")

    specs: list[ModelSpec] = []
    seen_ids: set[str] = set()
    for idx, entry in enumerate(data["models"]):
        if not isinstance(entry, dict):
            raise ValueError(f"models[{idx}] must be a mapping")
        spec = ModelSpec(
            model_id=entry.get("model_id", ""),
            display_name=entry.get("display_name", ""),
            hf_repo=entry.get("hf_repo", ""),
            engine=entry.get("engine", ""),
            precision=entry.get("precision", "bf16"),
            transcript_mode=entry.get("transcript_mode", "verbatim"),
            enabled=entry.get("enabled", True),
            engine_args=entry.get("engine_args") or {},
        )
        if spec.model_id in seen_ids:
            raise ValueError(f"Duplicate model_id in catalog: {spec.model_id!r}")
        seen_ids.add(spec.model_id)
        specs.append(spec)
    return specs


__all__ = [
    "ALLOWED_CATEGORIES",
    "ALLOWED_ENGINES",
    "ALLOWED_LANGUAGES",
    "EXPECTED_SAMPLE_RATE",
    "PRIVACY_PATTERNS",
    "SAFE_ID_RE",
    "SCHEMA_VERSION",
    "BenchmarkReport",
    "ModelSpec",
    "PromptClip",
    "build_dataset_summary",
    "check_privacy_decoded",
    "compute_dataset_fingerprint",
    "compute_model_config_fingerprint",
    "find_payload_errors",
    "inspect_wav_bytes",
    "inspect_wav_file",
    "load_dataset",
    "load_models_catalog",
    "parse_minimal_yaml",
    "resolve_spec_hf_repo",
    "validate_clip_id",
    "validate_results_payload",
]
