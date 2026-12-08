"""Privacy, schema, YAML frontmatter, and Parquet/WAV validation gates for HF Hub publishing."""

from __future__ import annotations

import copy
import glob
import json
import math
import os
import re
import struct
import sys
from pathlib import Path, PurePosixPath
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import asr_bench.schema as _asr_schema  # noqa: E402

ALLOWED_ENGINES = frozenset(_asr_schema.ALLOWED_ENGINES)

EXPECTED_WAV_SAMPLE_RATE = 16000
EXPECTED_WAV_CHANNELS = 1
EXPECTED_WAV_BITS = 16
EXPECTED_WAV_BLOCK_ALIGN = EXPECTED_WAV_CHANNELS * (EXPECTED_WAV_BITS // 8)
EXPECTED_WAV_BYTE_RATE = EXPECTED_WAV_SAMPLE_RATE * EXPECTED_WAV_BLOCK_ALIGN

PYARROW_REQUIRED_ERROR = "pyarrow is required for deep Parquet/WAV dataset validation before pushing"
PARTIAL_VALIDATION_NOTICE = (
    "PARTIAL VALIDATION (pyarrow not installed; deep Parquet/WAV inspection skipped — install pyarrow before --push)"
)

PRIVACY_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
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

_YAML_SAFE_KEY_RE = re.compile(r"^[A-Za-z0-9_.-]+$")
_YAML_SAFE_SCALAR_RE = re.compile(r"^[A-Za-z0-9._/][A-Za-z0-9._/+-]*$")
_YAML_RESERVED = frozenset({
    "null", "Null", "NULL", "~", "true", "True", "TRUE", "false", "False", "FALSE",
    "yes", "Yes", "YES", "no", "No", "NO", "on", "On", "ON", "off", "Off", "OFF",
    "y", "Y", "n", "N",
})
_YAML_NUM_RE = re.compile(r"^-?(?:\d+|\d+\.\d*|\.\d+|\d+(?:\.\d*)?[eE][+-]?\d+|0x[0-9a-fA-F]+|0o[0-7]+)$")
_YAML_DATE_RE = re.compile(r"^\d{4}-\d{1,2}-\d{1,2}(?:[Tt\s].*)?$")


def is_finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def reject_non_finite(_constant: str) -> Any:
    raise ValueError("non-finite JSON constant is forbidden")


def match_privacy_rules(text: str) -> list[str]:
    return [rule_name for rule_name, pattern in PRIVACY_PATTERNS if pattern.search(text)]


def scan_text_for_secrets(text: str, label: str) -> list[str]:
    """Return privacy/secret violations found in plain text without echoing matched values."""
    return [
        f"privacy gate [{rule_name}] in {label}:{lineno}"
        for lineno, line in enumerate(text.splitlines(), start=1)
        for rule_name in match_privacy_rules(line)
    ]


def _walk_privacy_decoded(obj: Any, path: str, findings: list[str]) -> None:
    if isinstance(obj, str):
        findings.extend(f"privacy gate [{rule}] at {path}" for rule in match_privacy_rules(obj))
    elif isinstance(obj, dict):
        for key, val in obj.items():
            key_matches = match_privacy_rules(key) if isinstance(key, str) else []
            if key_matches:
                findings.extend(f"privacy gate [{r}] at {path}.<redacted_key>" for r in key_matches)
                child_path = f"{path}.<redacted_key>"
            else:
                child_path = f"{path}.{key}"
            _walk_privacy_decoded(val, child_path, findings)
    elif isinstance(obj, (list, tuple)):
        for idx, item in enumerate(obj):
            _walk_privacy_decoded(item, f"{path}[{idx}]", findings)


def redact_external_error(msg: str) -> str:
    redacted = msg
    for _, pattern in PRIVACY_PATTERNS:
        redacted = pattern.sub("<REDACTED>", redacted)
    return redacted


def check_privacy_decoded(obj: Any, path: str = "$") -> list[str]:
    """Scan decoded JSON/YAML keys and values via asr_bench.schema + strict publisher rules."""
    findings: list[str] = []
    schema_fn = getattr(_asr_schema, "check_privacy_decoded", None)
    if callable(schema_fn):
        try:
            try:
                res = schema_fn(obj)
            except TypeError:
                res = schema_fn(obj, path)
        except ValueError as exc:
            findings.append(redact_external_error(str(exc)))
        else:
            if isinstance(res, list):
                findings.extend(redact_external_error(str(item)) for item in res)

    local_findings: list[str] = []
    _walk_privacy_decoded(obj, path, local_findings)
    seen = set(findings)
    for item in local_findings:
        if item not in seen:
            findings.append(item)
            seen.add(item)
    return findings


def _check_optional_category_rtfx(data: Any, existing_errors: list[str]) -> list[str]:
    """Type-guarded check for optional by_category.*.rtfx alongside canonical schema validation."""
    if not isinstance(data, dict) or not isinstance(data.get("models"), list):
        return []
    extra: list[str] = []
    for idx, model in enumerate(data["models"]):
        if not isinstance(model, dict) or not isinstance(model.get("by_category"), dict):
            continue
        for cname, cvals in model["by_category"].items():
            if not isinstance(cvals, dict) or "rtfx" not in cvals:
                continue
            val = cvals["rtfx"]
            if val is not None and (not is_finite_number(val) or val < 0):
                safe_c = "<redacted_key>" if not isinstance(cname, str) or match_privacy_rules(cname) else cname
                field_path = f"models[{idx}].by_category.{safe_c}.rtfx"
                if not any(field_path in err for err in existing_errors):
                    extra.append(f"{field_path} must be a non-negative finite number or null")
    return extra


def validate_results_schema(data: Any) -> list[str]:
    """Validate benchmark results via canonical asr_bench.schema validator + publisher privacy gates."""
    errors: list[str] = []
    collect_fn = getattr(_asr_schema, "collect_validation_errors", None) or getattr(
        _asr_schema, "find_payload_errors", None
    )
    if callable(collect_fn):
        errors.extend(redact_external_error(str(err)) for err in collect_fn(data))
    else:
        try:
            _asr_schema.validate_results_payload(data)
        except ValueError as exc:
            errors.append(redact_external_error(str(exc)))

    for err in (*_check_optional_category_rtfx(data, errors), *check_privacy_decoded(data, path="data/results.json")):
        if err not in errors:
            errors.append(err)
    return errors


def _find_minimal_yaml_error_line(fm_lines: list[str], exc: Exception) -> int | None:
    if isinstance(exc, json.JSONDecodeError) and isinstance(exc.lineno, int):
        return exc.lineno + 1
    msg = str(exc)
    prefix = "Malformed YAML line: "
    if msg.startswith(prefix):
        target_repr = msg[len(prefix) :]
        for offset, raw in enumerate(fm_lines, start=2):
            stripped = raw.lstrip(" ")
            if repr(stripped) == target_repr or repr(stripped.split("#", 1)[0].rstrip()) == target_repr:
                return offset
    return None


def parse_yaml_frontmatter(markdown_text: str) -> tuple[dict[str, Any] | None, list[str]]:
    """Parse YAML frontmatter without ever echoing untrusted line contents in errors."""
    lines = markdown_text.splitlines()
    if not lines or lines[0].strip() != "---":
        return None, ["README.md must start with YAML frontmatter delimiter '---'"]
    end_idx = next((i for i in range(1, len(lines)) if lines[i].strip() == "---"), None)
    if end_idx is None:
        return None, ["README.md YAML frontmatter is missing closing '---' delimiter"]

    fm_lines = lines[1:end_idx]
    fm_text = "\n".join(fm_lines)
    try:
        import yaml  # type: ignore[import-untyped]
    except ImportError:
        try:
            parsed = _asr_schema.parse_minimal_yaml(fm_text)
        except (ValueError, json.JSONDecodeError) as exc:
            line_no = _find_minimal_yaml_error_line(fm_lines, exc)
            loc = f" at line {line_no}" if line_no is not None else ""
            return None, [f"README.md YAML frontmatter parse error{loc}: malformed YAML syntax"]
    else:
        try:
            parsed = yaml.safe_load(fm_text)
        except yaml.YAMLError as exc:
            mark = getattr(exc, "problem_mark", None)
            line = getattr(mark, "line", None) if mark is not None else None
            loc = f" at line {line + 2}" if isinstance(line, int) else ""
            return None, [f"README.md YAML frontmatter parse error{loc}: invalid YAML syntax"]

    if not isinstance(parsed, dict):
        return None, ["README.md YAML frontmatter must parse to a mapping"]
    return parsed, []


def _format_yaml_key(key: Any) -> str:
    text = str(key)
    safe = _YAML_SAFE_KEY_RE.fullmatch(text) and text not in _YAML_RESERVED
    if safe and not _YAML_NUM_RE.fullmatch(text) and not _YAML_DATE_RE.fullmatch(text):
        return text
    return json.dumps(text, ensure_ascii=False)


def _format_yaml_scalar(value: Any) -> str:
    if value is None: return "null"
    if isinstance(value, bool): return "true" if value else "false"
    if isinstance(value, (int, float)): return str(value)
    text = str(value)
    safe = bool(text) and text not in _YAML_RESERVED and bool(_YAML_SAFE_SCALAR_RE.fullmatch(text))
    if safe and not _YAML_NUM_RE.fullmatch(text) and not _YAML_DATE_RE.fullmatch(text):
        return text
    return json.dumps(text, ensure_ascii=False)


def _dump_yaml_lines(obj: Any, indent: int = 0) -> list[str]:
    pad = " " * indent
    lines: list[str] = []
    if isinstance(obj, dict):
        if not obj:
            return [f"{pad}{{}}"]
        for key, val in obj.items():
            k_str = _format_yaml_key(key)
            if isinstance(val, dict):
                lines.append(f"{pad}{k_str}: {{}}" if not val else f"{pad}{k_str}:")
                if val:
                    lines.extend(_dump_yaml_lines(val, indent + 2))
            elif isinstance(val, list):
                lines.append(f"{pad}{k_str}: []" if not val else f"{pad}{k_str}:")
                if val:
                    lines.extend(_dump_yaml_lines(val, indent + 2))
            else:
                lines.append(f"{pad}{k_str}: {_format_yaml_scalar(val)}")
        return lines
    if isinstance(obj, list):
        if not obj:
            return [f"{pad}[]"]
        for item in obj:
            if isinstance(item, dict):
                if not item:
                    lines.append(f"{pad}- {{}}")
                else:
                    sub = _dump_yaml_lines(item, indent + 2)
                    first = sub[0][indent + 2 :]
                    if first.startswith(('"', "'")):
                        lines.extend([f"{pad}-", *sub])
                    else:
                        lines.extend([f"{pad}- {first}", *sub[1:]])
            elif isinstance(item, list):
                lines.append(f"{pad}- []" if not item else f"{pad}-")
                if item:
                    lines.extend(_dump_yaml_lines(item, indent + 2))
            else:
                lines.append(f"{pad}- {_format_yaml_scalar(item)}")
        return lines
    return [f"{pad}{_format_yaml_scalar(obj)}"]


def dump_yaml_frontmatter(frontmatter: dict[str, Any]) -> str:
    """Serialize frontmatter mapping to single-line-safe YAML compatible with PyYAML and stdlib fallback."""
    return "\n".join(_dump_yaml_lines(frontmatter, 0)) + "\n"


def split_markdown_frontmatter(markdown_text: str) -> tuple[str, str] | None:
    """Split markdown into (frontmatter_body, rest_after_closing_delimiter)."""
    raw_lines = markdown_text.splitlines(keepends=True)
    if not raw_lines or raw_lines[0].strip() != "---":
        return None
    end_idx = next((i for i in range(1, len(raw_lines)) if raw_lines[i].strip() == "---"), None)
    return None if end_idx is None else ("".join(raw_lines[1:end_idx]), "".join(raw_lines[end_idx + 1 :]))


def extract_data_file_patterns(frontmatter: dict[str, Any]) -> list[str]:
    """Extract declared dataset shard glob/path patterns from Dataset Card YAML frontmatter."""
    patterns: list[str] = []

    def _collect(entry: Any) -> None:
        if isinstance(entry, str) and entry.strip():
            patterns.append(entry.strip())
        elif isinstance(entry, list):
            for sub in entry:
                _collect(sub)
        elif isinstance(entry, dict):
            if "path" in entry:
                _collect(entry["path"])
            else:
                for val in entry.values():
                    _collect(val)

    configs = frontmatter.get("configs")
    if isinstance(configs, list):
        for cfg in configs:
            if isinstance(cfg, dict) and "data_files" in cfg:
                _collect(cfg["data_files"])
    if not patterns and "data_files" in frontmatter:
        _collect(frontmatter["data_files"])
    return patterns


def expand_frontmatter_data_files(
    frontmatter: dict[str, Any], resolved_map: dict[str, list[str]]
) -> tuple[dict[str, Any], bool]:
    """Expand any wildcard data_files patterns in frontmatter to exact sorted staged shard paths."""
    updated = copy.deepcopy(frontmatter)
    changed = False

    def _expand_entry(entry: Any) -> Any:
        nonlocal changed
        if isinstance(entry, str):
            pat = entry.strip()
            if pat in resolved_map and (glob.has_magic(pat) or resolved_map[pat] != [pat]):
                changed = True
                matched = resolved_map[pat]
                return matched[0] if len(matched) == 1 else list(matched)
            return entry
        if isinstance(entry, list):
            if all(isinstance(item, str) for item in entry):
                expanded: list[str] = []
                list_changed = False
                for item in entry:
                    pat = item.strip()
                    if glob.has_magic(pat) and pat in resolved_map:
                        list_changed = True
                        expanded.extend(resolved_map[pat])
                    elif pat:
                        expanded.append(pat)
                if list_changed:
                    changed = True
                    return sorted(dict.fromkeys(expanded))
                return entry
            return [_expand_entry(item) for item in entry]
        if isinstance(entry, dict):
            if "path" in entry:
                entry["path"] = _expand_entry(entry["path"])
            else:
                for key in list(entry.keys()):
                    entry[key] = _expand_entry(entry[key])
            return entry
        return entry

    saw_config_data_files = False
    configs = updated.get("configs")
    if isinstance(configs, list):
        for cfg in configs:
            if isinstance(cfg, dict) and "data_files" in cfg:
                saw_config_data_files = True
                cfg["data_files"] = _expand_entry(cfg["data_files"])
    if not saw_config_data_files and "data_files" in updated:
        updated["data_files"] = _expand_entry(updated["data_files"])
    return updated, changed


def rewrite_and_verify_dataset_card(
    staged_readme_path: Path, readme_text: str, frontmatter: dict[str, Any],
    resolved_map: dict[str, list[str]], selected_shards: set[str],
) -> tuple[int | None, list[str]]:
    """Rewrite wildcard data_files in staged README.md to exact shards and re-validate."""
    updated_fm, changed = expand_frontmatter_data_files(frontmatter, resolved_map)
    if not changed:
        return None, []
    parts = split_markdown_frontmatter(readme_text)
    if parts is None:
        return None, ["failed to split Dataset Card README.md frontmatter for wildcard expansion"]
    rewritten = "---\n" + dump_yaml_frontmatter(updated_fm) + "---\n" + parts[1]
    staged_readme_path.write_text(rewritten, encoding="utf-8")
    new_size = staged_readme_path.stat().st_size

    re_text = staged_readme_path.read_text(encoding="utf-8")
    errors = scan_text_for_secrets(re_text, "README.md")
    re_fm, re_errors = parse_yaml_frontmatter(re_text)
    errors.extend(re_errors)
    if re_fm is not None:
        errors.extend(check_privacy_decoded(re_fm, path="README.md:frontmatter"))
        if re_fm != updated_fm:
            errors.append("rewritten staged Dataset Card frontmatter did not preserve expected metadata")
        re_patterns = extract_data_file_patterns(re_fm)
        if any(glob.has_magic(pat) for pat in re_patterns):
            errors.append("rewritten staged Dataset Card README.md still contains wildcard data_files")
        if set(re_patterns) != selected_shards:
            errors.append("rewritten staged Dataset Card data_files do not match validated staged shards")
    return new_size, errors


def validate_clean_wav_bytes(raw: bytes, label: str) -> list[str]:
    """Strictly validate a clean 16 kHz mono PCM16 RIFF/WAVE payload with zero extra/metadata chunks."""
    if len(raw) < 12 or raw[:4] != b"RIFF" or raw[8:12] != b"WAVE":
        return [f"{label}: invalid RIFF/WAVE header"]
    if struct.unpack_from("<I", raw, 4)[0] != len(raw) - 8:
        return [f"{label}: RIFF chunk size mismatch (truncated or trailing bytes)"]

    offset, saw_fmt, saw_data = 12, False, False
    errors: list[str] = []
    while offset < len(raw):
        if offset + 8 > len(raw):
            return [*errors, f"{label}: truncated WAV chunk header"]
        chunk_id = raw[offset : offset + 4]
        chunk_size = struct.unpack_from("<I", raw, offset + 4)[0]
        payload_start, payload_end = offset + 8, offset + 8 + chunk_size
        if payload_end > len(raw):
            return [*errors, f"{label}: truncated WAV chunk payload"]

        if chunk_id == b"fmt ":
            if saw_fmt:
                return [*errors, f"{label}: duplicate WAV fmt chunk"]
            saw_fmt = True
            if chunk_size != 16:
                return [*errors, f"{label}: WAV fmt chunk must be 16-byte standard PCM"]
            audio_fmt, channels, sample_rate, byte_rate, block_align, bits = struct.unpack_from("<HHIIHH", raw, payload_start)
            checks = (
                (audio_fmt == 1, "WAV audio_format must be PCM (1)"),
                (channels == EXPECTED_WAV_CHANNELS, "WAV must be mono (1 channel)"),
                (sample_rate == EXPECTED_WAV_SAMPLE_RATE, "WAV sample_rate must be 16000 Hz"),
                (bits == EXPECTED_WAV_BITS, "WAV bits_per_sample must be 16"),
                (block_align == EXPECTED_WAV_BLOCK_ALIGN, "WAV block_align mismatch"),
                (byte_rate == EXPECTED_WAV_BYTE_RATE, "WAV byte_rate mismatch"),
            )
            errors.extend(f"{label}: {msg}" for ok, msg in checks if not ok)
        elif chunk_id == b"data":
            if saw_data:
                return [*errors, f"{label}: duplicate WAV data chunk"]
            if not saw_fmt:
                errors.append(f"{label}: WAV data chunk appeared before fmt chunk")
            saw_data = True
            if chunk_size <= 0:
                errors.append(f"{label}: WAV data chunk must be non-empty")
            elif chunk_size % EXPECTED_WAV_BLOCK_ALIGN != 0:
                errors.append(f"{label}: WAV data chunk size must align to complete 16-bit mono frames")
        else:
            return [*errors, f"{label}: disallowed non-PCM/metadata WAV chunk present"]

        offset = payload_end + (chunk_size % 2)
        if offset > len(raw):
            return [*errors, f"{label}: truncated WAV chunk padding"]

    if not saw_fmt:
        errors.append(f"{label}: WAV missing required fmt chunk")
    if not saw_data:
        errors.append(f"{label}: WAV missing required data chunk")
    return errors


def _validate_audio_path_field(audio_path: Any, label: str) -> list[str]:
    if audio_path is None:
        return []
    if not isinstance(audio_path, str):
        return [f"{label}: audio.path must be a string"]
    errors = check_privacy_decoded(audio_path, path=label)
    if (
        not audio_path.strip()
        or Path(audio_path).is_absolute()
        or audio_path.startswith(("/", "~", "\\"))
        or "\\" in audio_path
        or ".." in PurePosixPath(audio_path).parts
    ):
        errors.append(f"{label}: audio.path must be a clean relative path")
    return errors


def _import_pyarrow_parquet() -> Any | None:
    try:
        import pyarrow.parquet as pq  # type: ignore[import-not-found]
    except ImportError:
        return None
    return pq


def inspect_staged_parquet(
    staged_path: Path, shard_label: str, *, require_deep: bool = False
) -> tuple[list[str], bool]:
    """Validate Parquet magic and (with pyarrow) inspect every row's embedded WAV PCM & privacy."""
    errors: list[str] = []
    pq = _import_pyarrow_parquet()
    magic_ok = False
    if staged_path.stat().st_size < 12:
        errors.append(f"invalid Parquet shard (too small): {shard_label}")
    else:
        with staged_path.open("rb") as fh:
            head = fh.read(4)
            fh.seek(-4, os.SEEK_END)
            tail = fh.read(4)
        if head != b"PAR1" or tail != b"PAR1":
            errors.append(f"invalid Parquet magic header/footer in {shard_label}")
        else:
            magic_ok = True

    if pq is None:
        if require_deep:
            errors.append(PYARROW_REQUIRED_ERROR)
        return errors, False
    if not magic_ok:
        return errors, True

    try:
        table = pq.read_table(staged_path)
    except Exception as exc:  # noqa: BLE001
        return [f"failed to read Parquet {shard_label} ({type(exc).__name__})"], True
    if table.num_rows <= 0:
        errors.append(f"Parquet {shard_label} has zero rows")
    if "audio" not in table.column_names:
        errors.append(f"Parquet {shard_label} missing required 'audio' column")
    for col_idx, col_name in enumerate(table.column_names):
        col_rules = match_privacy_rules(col_name)
        safe_col = f"<redacted_col_{col_idx}>" if col_rules else col_name
        errors.extend(f"privacy gate [{r}] at {shard_label}:<redacted_col_{col_idx}>" for r in col_rules)
        if col_name == "audio":
            for idx, entry in enumerate(table.column("audio").to_pylist()):
                if not isinstance(entry, dict):
                    errors.append(f"{shard_label}:audio[{idx}] must be an audio struct")
                    continue
                errors.extend(_validate_audio_path_field(entry.get("path"), f"{shard_label}:audio[{idx}].path"))
                raw_wav = entry.get("bytes")
                if not isinstance(raw_wav, (bytes, bytearray)) or len(raw_wav) == 0:
                    errors.append(f"{shard_label}:audio[{idx}].bytes must be non-empty WAV bytes")
                else:
                    errors.extend(validate_clean_wav_bytes(bytes(raw_wav), f"{shard_label}:audio[{idx}].bytes"))
        else:
            errors.extend(check_privacy_decoded(table.column(col_name).to_pylist(), path=f"{shard_label}:{safe_col}"))
    return errors, True


def validate_staged_parquet(staged_path: Path, shard_label: str, *, require_deep: bool = False) -> list[str]:
    """Return Parquet and embedded WAV validation errors for a staged shard."""
    errors, _ = inspect_staged_parquet(staged_path, shard_label, require_deep=require_deep)
    return errors
