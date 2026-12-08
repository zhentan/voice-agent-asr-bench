"""Schema dataclasses, dataset/catalog loaders, and payload validation for asr_bench.

Conforms strictly to ``SCHEMA.md`` and stays stdlib-only at import time (using
``PyYAML`` when installed, with a clean minimal YAML/JSON fallback parser).
"""

from __future__ import annotations

import dataclasses
import json
import re
import wave
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

SCHEMA_VERSION = "1.0"
EXPECTED_SAMPLE_RATE = 16000
ALLOWED_ENGINES: tuple[str, ...] = ("vllm", "transformers", "faster-whisper", "onnx-asr", "docker-vllm")
ALLOWED_CATEGORIES: tuple[str, ...] = (
    "en_code", "zh_code", "code_switch", "short_commands", "multi_sentence_pauses",
)
ALLOWED_LANGUAGES: tuple[str, ...] = ("en", "zh", "en-zh")

_HOST_PATH_RE = re.compile(r"(?:/home/|/Users/|/root/|[A-Za-z]:\\Users\\)")
_SECRET_TOKEN_RE = re.compile(r"(?:\bhf_[A-Za-z0-9]{6,}\b|\bgh[po]_[A-Za-z0-9]{6,}\b|\bBearer\s+\S+)")
_INT_RE = re.compile(r"^-?\d+$")
_FLOAT_RE = re.compile(r"^-?(?:\d+\.\d*|\.\d+|\d+[eE][+-]?\d+|\d+\.\d+[eE][+-]?\d+)$")

_REQUIRED_METRICS_KEYS = (
    "mer_pct", "code_switch_retention_pct", "tech_term_hit_pct", "p50_ms", "p95_ms", "mean_ms", "rtfx",
)
_REQUIRED_CATEGORY_KEYS = (
    "clip_count", "mer_pct", "code_switch_retention_pct", "tech_term_hit_pct", "p50_ms",
)
_REQUIRED_CLIP_KEYS = (
    "id", "category", "language", "duration_s", "reference", "hypothesis",
    "mer_pct", "code_switch_retained", "term_hits", "term_total", "p50_ms", "latencies_ms",
)
_REQUIRED_MODEL_KEYS = (
    "model_id", "display_name", "hf_repo", "engine", "engine_version", "precision",
    "transcript_mode", "gpu_name", "evaluated_at", "repeats", "cold_load_s",
    "peak_vram_mib", "status", "error", "metrics", "by_category", "clips",
)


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
        self.id = str(self.id).strip()
        if not self.id:
            raise ValueError("PromptClip.id must be non-empty")
        raw_wav = str(self.wav).strip()
        if not raw_wav or Path(raw_wav).is_absolute() or _HOST_PATH_RE.search(raw_wav):
            raise ValueError(f"PromptClip.wav must be a relative path, got {raw_wav!r}")
        if ".." in Path(raw_wav).parts:
            raise ValueError(f"PromptClip.wav must not traverse parent directories: {raw_wav!r}")
        self.wav = Path(raw_wav).as_posix()
        self.category = (str(self.category).strip() if self.category else "") or "uncategorized"
        if self.language is not None:
            self.language = str(self.language).strip() or None
        self.reference = (str(self.reference) if self.reference is not None else "").strip()
        self.expected_terms = [str(t).strip() for t in (self.expected_terms or []) if str(t).strip()]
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
        """Read raw 16 kHz mono s16le PCM bytes from the clip's WAV file."""
        with wave.open(str(self.resolve_source_path(dataset_dir)), "rb") as wf:
            return wf.readframes(wf.getnframes())

    def read_wav_bytes(self, dataset_dir: Path | None = None) -> bytes:
        """Read full RIFF/WAVE file bytes from disk."""
        return self.resolve_source_path(dataset_dir).read_bytes()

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


def _inspect_wav(wav_path: Path) -> tuple[int, float] | None:
    """Return ``(sample_rate, duration_s)`` for valid 16 kHz mono s16le WAVs, else ``None``."""
    with wave.open(str(wav_path), "rb") as wf:
        sr, nf, ch, sw = wf.getframerate(), wf.getnframes(), wf.getnchannels(), wf.getsampwidth()
    if sr != EXPECTED_SAMPLE_RATE or ch != 1 or sw != 2 or nf <= 0:
        return None
    return sr, round(nf / sr, 3)


def _clip_from_manifest_row(session_dir: Path, row: Mapping[str, Any], line_no: int) -> PromptClip | None:
    if not isinstance(row, Mapping) or not row.get("wav"):
        raise ValueError(f"manifest.jsonl line {line_no} must be a JSON object with 'wav'")
    wav_rel = str(row["wav"]).strip()
    if Path(wav_rel).is_absolute():
        raise ValueError(f"manifest.jsonl line {line_no} contains absolute wav path")
    wav_path = (session_dir / wav_rel).resolve()
    try:
        rel_posix = wav_path.relative_to(session_dir).as_posix()
    except ValueError as err:
        raise ValueError(f"manifest.jsonl line {line_no} escapes dataset directory") from err
    if not wav_path.is_file():
        return None
    wav_info = _inspect_wav(wav_path)
    if wav_info is None:
        return None
    sr, duration_s = wav_info
    return PromptClip(
        id=str(row.get("id") or wav_path.stem),
        wav=rel_posix,
        category=row.get("category") or "uncategorized",
        language=row.get("language"),
        reference=row.get("reference") or "",
        expected_terms=row.get("expected_terms") or [],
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
        for line_no, raw_line in enumerate(manifest_path.read_text(encoding="utf-8").splitlines(), 1):
            if not raw_line.strip():
                continue
            clip = _clip_from_manifest_row(session_dir, json.loads(raw_line), line_no)
            if clip is not None:
                clips.append(clip)
    else:
        for wav_path in sorted(session_dir.glob("*.wav")):
            wav_info = _inspect_wav(wav_path)
            if wav_info is None:
                continue
            sr, duration_s = wav_info
            clips.append(
                PromptClip(id=wav_path.stem, wav=wav_path.name, duration_s=duration_s, sample_rate=sr)
                .attach_source_path(wav_path)
            )
    return clips


def build_dataset_summary(name: str, clips: Sequence[PromptClip]) -> dict[str, Any]:
    """Build the ``dataset`` summary block conforming to ``SCHEMA.md`` section 4."""
    return {
        "name": str(name).strip() or "unnamed-dataset",
        "clip_count": len(clips),
        "total_audio_s": round(sum(c.duration_s for c in clips), 2),
        "categories": list(dict.fromkeys(c.category for c in clips)),
        "has_references": any(bool((c.reference or "").strip()) for c in clips),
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
        if rest:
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


def _scan_sensitive_strings(obj: Any, path: str, errors: list[str]) -> None:
    if isinstance(obj, str):
        if _HOST_PATH_RE.search(obj):
            errors.append(f"{path}: contains forbidden host path")
        if _SECRET_TOKEN_RE.search(obj):
            errors.append(f"{path}: contains forbidden secret/token pattern")
    elif isinstance(obj, Mapping):
        for k, v in obj.items():
            _scan_sensitive_strings(v, f"{path}.{k}", errors)
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            _scan_sensitive_strings(item, f"{path}[{idx}]", errors)


def _require_keys(obj: Any, keys: Sequence[str], prefix: str, errors: list[str]) -> bool:
    if not isinstance(obj, Mapping):
        errors.append(f"{prefix} must be an object")
        return False
    for key in keys:
        if key not in obj:
            errors.append(f"{prefix} missing key {key!r}")
    return True


def _is_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool)


def find_payload_errors(payload: Any) -> list[str]:
    """Return a list of schema/privacy validation errors for a results.json payload."""
    errors: list[str] = []
    if not _require_keys(payload, ("schema_version", "generated_at", "dataset", "hardware", "models"), "$", errors):
        return errors
    if payload.get("schema_version") != SCHEMA_VERSION:
        errors.append(f"schema_version must be {SCHEMA_VERSION!r}, got {payload.get('schema_version')!r}")
    _require_keys(payload.get("dataset"), ("name", "clip_count", "total_audio_s", "categories", "has_references"), "dataset", errors)
    _require_keys(payload.get("hardware"), ("gpu_name", "gpu_vram_total_mib", "gpu_index"), "hardware", errors)

    models = payload.get("models")
    if not isinstance(models, list):
        errors.append("models must be a list")
    else:
        for idx, m in enumerate(models):
            prefix = f"models[{idx}]"
            if not _require_keys(m, _REQUIRED_MODEL_KEYS, prefix, errors):
                continue
            if m.get("engine") not in ALLOWED_ENGINES:
                errors.append(f"{prefix}.engine invalid: {m.get('engine')!r}")
            if m.get("status") not in ("ok", "error"):
                errors.append(f"{prefix}.status must be 'ok' or 'error', got {m.get('status')!r}")
            if _require_keys(m.get("metrics"), _REQUIRED_METRICS_KEYS, f"{prefix}.metrics", errors):
                for key in _REQUIRED_METRICS_KEYS:
                    val = m["metrics"].get(key)
                    if val is not None and not _is_number(val):
                        errors.append(f"{prefix}.metrics.{key} must be number or null")
            if isinstance(m.get("by_category"), Mapping):
                for cat_name, cat_val in m["by_category"].items():
                    _require_keys(cat_val, _REQUIRED_CATEGORY_KEYS, f"{prefix}.by_category.{cat_name}", errors)
            else:
                errors.append(f"{prefix}.by_category must be an object")
            if isinstance(m.get("clips"), list):
                for c_idx, clip in enumerate(m["clips"]):
                    _require_keys(clip, _REQUIRED_CLIP_KEYS, f"{prefix}.clips[{c_idx}]", errors)
            else:
                errors.append(f"{prefix}.clips must be a list")

    _scan_sensitive_strings(payload, "$", errors)
    return errors


def validate_results_payload(payload: Mapping[str, Any]) -> Mapping[str, Any]:
    """Validate a ``results.json`` payload against ``SCHEMA.md``; raise ``ValueError`` on failure."""
    errors = find_payload_errors(payload)
    if errors:
        raise ValueError("Invalid benchmark results payload: " + "; ".join(errors[:8]))
    return payload
