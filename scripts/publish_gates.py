"""Privacy, schema, YAML frontmatter, and Parquet validation gates for HF Hub publishing."""

from __future__ import annotations

import json
import math
import os
import re
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import asr_bench.schema as _asr_schema  # noqa: E402

ALLOWED_ENGINES = frozenset(_asr_schema.ALLOWED_ENGINES)
METRICS_KEYS = ("mer_pct", "code_switch_retention_pct", "tech_term_hit_pct", "p50_ms", "p95_ms", "mean_ms", "rtfx")
CAT_METRIC_KEYS = ("mer_pct", "code_switch_retention_pct", "tech_term_hit_pct", "p50_ms")

PRIVACY_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("local_home_path", re.compile(r"(?:/home/|/Users/|/root/|[A-Za-z]:\\Users\\)")),
    ("local_host_path", re.compile(r"(?:/(?:mnt|tmp|var|etc|media)/|(?<![A-Za-z0-9])[A-Za-z]:\\)")),
    ("email_address", re.compile(r"(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
    (
        "hf_token",
        re.compile(r"(?<![A-Za-z0-9_])hf_(?!repo\b|dataset\b|space\b|hub\b|url\b|link\b|id\b|api\b)[A-Za-z0-9_-]{3,}"),
    ),
    ("github_token", re.compile(r"(?<![A-Za-z0-9_])(?:ghp_|gho_|github_pat_)[A-Za-z0-9_-]{3,}")),
    ("api_secret_key", re.compile(r"(?<![A-Za-z0-9_-])(?:sk-[A-Za-z0-9_-]{3,}|AIza[0-9A-Za-z_-]{3,}|AKIA[0-9A-Z]{16}\b)")),
    ("bearer_token", re.compile(r"\bBearer\s+\S+")),
    ("mac_address", re.compile(r"\b(?:[0-9A-Fa-f]{2}[:-]){5}[0-9A-Fa-f]{2}\b")),
)


def is_finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def is_opt_finite(value: Any) -> bool:
    return value is None or is_finite_number(value)


def is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def reject_non_finite(constant: str) -> Any:
    raise ValueError(f"non-finite JSON constant is forbidden: {constant}")


def _match_privacy_rules(text: str) -> list[str]:
    return [rule_name for rule_name, pattern in PRIVACY_PATTERNS if pattern.search(text)]


def scan_text_for_secrets(text: str, label: str) -> list[str]:
    """Return privacy/secret violations found in plain text without echoing matched values."""
    findings: list[str] = []
    for lineno, line in enumerate(text.splitlines(), start=1):
        for rule_name in _match_privacy_rules(line):
            findings.append(f"privacy gate [{rule_name}] in {label}:{lineno}")
    return findings


def _walk_privacy_decoded(obj: Any, path: str, findings: list[str]) -> None:
    if isinstance(obj, str):
        for rule_name in _match_privacy_rules(obj):
            findings.append(f"privacy gate [{rule_name}] at {path}")
    elif isinstance(obj, dict):
        for key, val in obj.items():
            key_matches = _match_privacy_rules(key) if isinstance(key, str) else []
            if key_matches:
                for rule_name in key_matches:
                    findings.append(f"privacy gate [{rule_name}] at {path}.<redacted_key>")
                child_path = f"{path}.<redacted_key>"
            else:
                child_path = f"{path}.{key}"
            _walk_privacy_decoded(val, child_path, findings)
    elif isinstance(obj, (list, tuple)):
        for idx, item in enumerate(obj):
            _walk_privacy_decoded(item, f"{path}[{idx}]", findings)


def _redact_external_error(msg: str) -> str:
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
            findings.append(_redact_external_error(str(exc)))
        else:
            if isinstance(res, list):
                findings.extend(_redact_external_error(str(item)) for item in res)

    local_findings: list[str] = []
    _walk_privacy_decoded(obj, path, local_findings)
    seen = set(findings)
    for item in local_findings:
        if item not in seen:
            findings.append(item)
            seen.add(item)
    return findings


def _validate_clip(clip: Any, cp: str, errors: list[str]) -> None:
    if not isinstance(clip, dict):
        errors.append(f"{cp} must be an object")
        return
    for req_str in ("id", "category"):
        if not isinstance(clip.get(req_str), str) or not clip[req_str].strip():
            errors.append(f"{cp}.{req_str} must be a non-empty string")
    lang = clip.get("language")
    if "language" not in clip or (lang is not None and (not isinstance(lang, str) or not lang.strip())):
        errors.append(f"{cp}.language must exist and be non-empty string or null")
    if not is_finite_number(clip.get("duration_s")):
        errors.append(f"{cp}.duration_s must be a finite number")
    for opt_s in ("reference", "hypothesis"):
        if clip.get(opt_s) is not None and not isinstance(clip.get(opt_s), str):
            errors.append(f"{cp}.{opt_s} must be string or null")
    for opt_n in ("mer_pct", "p50_ms"):
        if not is_opt_finite(clip.get(opt_n)):
            errors.append(f"{cp}.{opt_n} must be finite number or null")
    csr = clip.get("code_switch_retained")
    if csr is not None and not isinstance(csr, bool):
        errors.append(f"{cp}.code_switch_retained must be boolean or null")
    for ikey in ("term_hits", "term_total"):
        iv = clip.get(ikey)
        if iv is not None and not is_int(iv):
            errors.append(f"{cp}.{ikey} must be integer or null")
    lats = clip.get("latencies_ms")
    if not isinstance(lats, list) or not all(is_finite_number(x) for x in lats):
        errors.append(f"{cp}.latencies_ms must be a list of finite numbers")


def _validate_model(model: Any, prefix: str, errors: list[str]) -> None:
    if not isinstance(model, dict):
        errors.append(f"{prefix} must be an object")
        return
    for req_str in ("model_id", "display_name", "precision", "transcript_mode", "status"):
        if not isinstance(model.get(req_str), str) or not model[req_str].strip():
            errors.append(f"{prefix}.{req_str} must be a non-empty string")
    if model.get("status") not in ("ok", "error"):
        errors.append(f"{prefix}.status must be 'ok' or 'error'")
    if not isinstance(model.get("gpu_name"), str) or not model["gpu_name"].strip():
        errors.append(f"{prefix}.gpu_name must be a non-empty string")
    for opt_s in ("hf_repo", "engine_version", "evaluated_at", "error"):
        if model.get(opt_s) is not None and not isinstance(model.get(opt_s), str):
            errors.append(f"{prefix}.{opt_s} must be string or null")
    if model.get("engine") not in ALLOWED_ENGINES:
        errors.append(f"{prefix}.engine must be one of {sorted(ALLOWED_ENGINES)}")
    if "repeats" in model and not is_int(model.get("repeats")):
        errors.append(f"{prefix}.repeats must be an integer")
    for opt_n in ("cold_load_s", "peak_vram_mib"):
        if not is_opt_finite(model.get(opt_n)):
            errors.append(f"{prefix}.{opt_n} must be finite number or null")

    metrics = model.get("metrics")
    if not isinstance(metrics, dict):
        errors.append(f"{prefix}.metrics must be an object")
    else:
        for key in METRICS_KEYS:
            if key not in metrics or not is_opt_finite(metrics[key]):
                errors.append(f"{prefix}.metrics.{key} must exist and be finite number or null")

    by_cat = model.get("by_category")
    if not isinstance(by_cat, dict):
        errors.append(f"{prefix}.by_category must be an object")
    else:
        for cname, cvals in by_cat.items():
            safe_c = "<redacted_key>" if isinstance(cname, str) and _match_privacy_rules(cname) else cname
            if not isinstance(cvals, dict):
                errors.append(f"{prefix}.by_category.{safe_c} must be an object")
                continue
            if not is_int(cvals.get("clip_count")):
                errors.append(f"{prefix}.by_category.{safe_c}.clip_count must be integer")
            for mkey in CAT_METRIC_KEYS:
                if mkey not in cvals or not is_opt_finite(cvals[mkey]):
                    errors.append(f"{prefix}.by_category.{safe_c}.{mkey} must exist and be finite number or null")
            for opt_k in ("p95_ms", "rtfx"):
                if opt_k in cvals and not is_opt_finite(cvals[opt_k]):
                    errors.append(f"{prefix}.by_category.{safe_c}.{opt_k} must be finite number or null")

    clips = model.get("clips")
    if not isinstance(clips, list):
        errors.append(f"{prefix}.clips must be an array")
    else:
        for cidx, clip in enumerate(clips):
            _validate_clip(clip, f"{prefix}.clips[{cidx}]", errors)


def _validate_results_strict(data: Any) -> list[str]:
    errors: list[str] = []
    if not isinstance(data, dict):
        return ["results.json root must be a JSON object"]

    for field_name in ("schema_version", "generated_at"):
        if not isinstance(data.get(field_name), str) or not data[field_name].strip():
            errors.append(f"missing or invalid string field: {field_name}")

    dataset = data.get("dataset")
    if not isinstance(dataset, dict):
        errors.append("missing or invalid object: dataset")
    else:
        if not isinstance(dataset.get("name"), str) or not dataset["name"].strip():
            errors.append("dataset.name must be a non-empty string")
        if not is_int(dataset.get("clip_count")) or dataset["clip_count"] < 0:
            errors.append("dataset.clip_count must be a non-negative integer")
        if not is_finite_number(dataset.get("total_audio_s")) or dataset["total_audio_s"] < 0:
            errors.append("dataset.total_audio_s must be a finite non-negative number")
        cats = dataset.get("categories")
        if not isinstance(cats, list) or not all(isinstance(c, str) for c in cats):
            errors.append("dataset.categories must be a list of strings")
        if not isinstance(dataset.get("has_references"), bool):
            errors.append("dataset.has_references must be a boolean")

    hardware = data.get("hardware")
    if not isinstance(hardware, dict):
        errors.append("missing or invalid object: hardware")
    else:
        if hardware.get("gpu_name") is not None and not isinstance(hardware.get("gpu_name"), str):
            errors.append("hardware.gpu_name must be string or null")
        if not is_opt_finite(hardware.get("gpu_vram_total_mib")):
            errors.append("hardware.gpu_vram_total_mib must be finite number or null")
        if not isinstance(hardware.get("gpu_index"), str) or not hardware["gpu_index"].strip():
            errors.append("hardware.gpu_index must be a non-empty string")

    models = data.get("models")
    if not isinstance(models, list):
        errors.append("missing or invalid array: models")
        return errors
    for idx, model in enumerate(models):
        _validate_model(model, f"models[{idx}]", errors)
    return errors


def validate_results_schema(data: Any) -> list[str]:
    """Validate benchmark results via asr_bench.schema + strict type/finite/decoded-privacy gates."""
    errors: list[str] = []
    if isinstance(data, dict):
        find_fn = getattr(_asr_schema, "find_payload_errors", None)
        if callable(find_fn):
            errors.extend(_redact_external_error(str(e)) for e in find_fn(data))
        else:
            try:
                _asr_schema.validate_results_payload(data)
            except ValueError as exc:
                errors.append(_redact_external_error(str(exc)))

    for err in _validate_results_strict(data):
        if err not in errors:
            errors.append(err)
    for err in check_privacy_decoded(data, path="data/results.json"):
        if err not in errors:
            errors.append(err)
    return errors


def parse_yaml_frontmatter(markdown_text: str) -> tuple[dict[str, Any] | None, list[str]]:
    """Parse YAML frontmatter from Space or Dataset README.md using stdlib-safe YAML parsing."""
    lines = markdown_text.splitlines()
    if not lines or lines[0].strip() != "---":
        return None, ["README.md must start with YAML frontmatter delimiter '---'"]
    end_idx = next((i for i in range(1, len(lines)) if lines[i].strip() == "---"), None)
    if end_idx is None:
        return None, ["README.md YAML frontmatter is missing closing '---' delimiter"]

    fm_text = "\n".join(lines[1:end_idx])
    try:
        parsed = _asr_schema.parse_minimal_yaml(fm_text)
    except (ValueError, json.JSONDecodeError) as exc:
        return None, [f"README.md YAML frontmatter parse error: {exc}"]
    if not isinstance(parsed, dict):
        return None, ["README.md YAML frontmatter must parse to a mapping"]
    return parsed, []


def extract_data_file_patterns(frontmatter: dict[str, Any]) -> list[str]:
    """Extract declared dataset shard glob/path patterns from Dataset Card YAML frontmatter."""
    patterns: list[str] = []

    def _collect(entry: Any) -> None:
        if isinstance(entry, str) and entry.strip():
            patterns.append(entry.strip())
        elif isinstance(entry, list):
            for sub in entry:
                _collect(sub)
        elif isinstance(entry, dict) and "path" in entry:
            _collect(entry["path"])

    configs = frontmatter.get("configs")
    if isinstance(configs, list):
        for cfg in configs:
            if isinstance(cfg, dict) and "data_files" in cfg:
                _collect(cfg["data_files"])
    if not patterns and "data_files" in frontmatter:
        _collect(frontmatter["data_files"])
    return patterns


def validate_staged_parquet(staged_path: Path, rel_path: str) -> list[str]:
    """Validate Parquet magic header/footer and (when pyarrow is available) table schema + privacy."""
    errors: list[str] = []
    if staged_path.stat().st_size < 12:
        return [f"invalid Parquet shard (too small): {rel_path}"]
    with staged_path.open("rb") as fh:
        head = fh.read(4)
        fh.seek(-4, os.SEEK_END)
        tail = fh.read(4)
    if head != b"PAR1" or tail != b"PAR1":
        return [f"invalid Parquet magic header/footer in shard: {rel_path}"]

    try:
        import pyarrow.parquet as pq  # type: ignore[import-not-found]
    except ImportError:
        return errors

    try:
        table = pq.read_table(staged_path)
    except Exception as exc:  # noqa: BLE001
        return [f"failed to read Parquet shard {rel_path}: {exc}"]
    if table.num_rows <= 0:
        errors.append(f"Parquet shard has zero rows: {rel_path}")
    if "audio" not in table.column_names:
        errors.append(f"Parquet shard missing required 'audio' column: {rel_path}")
    for col_name in table.column_names:
        if col_name == "audio":
            for idx, entry in enumerate(table.column("audio").to_pylist()):
                if isinstance(entry, dict) and isinstance(entry.get("path"), str):
                    errors.extend(check_privacy_decoded(entry["path"], path=f"{rel_path}:audio[{idx}].path"))
        else:
            errors.extend(check_privacy_decoded(table.column(col_name).to_pylist(), path=f"{rel_path}:{col_name}"))
    return errors
