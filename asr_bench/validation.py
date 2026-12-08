"""Strict canonical validation and decoded privacy scanning for benchmark payloads."""

from __future__ import annotations

import math
import re
from typing import Any, Mapping, Sequence

SCHEMA_VERSION = "1.0"
ALLOWED_ENGINES: tuple[str, ...] = ("vllm", "transformers", "faster-whisper", "onnx-asr", "docker-vllm")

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

_REQUIRED_METRICS_KEYS = (
    "mer_pct", "code_switch_retention_pct", "tech_term_hit_pct", "p50_ms", "p95_ms", "mean_ms", "rtfx",
)
_REQUIRED_CATEGORY_METRIC_KEYS = (
    "mer_pct", "code_switch_retention_pct", "tech_term_hit_pct", "p50_ms",
)
_REQUIRED_MODEL_STR_KEYS = (
    "model_id", "display_name", "hf_repo", "engine", "engine_version",
    "precision", "transcript_mode", "gpu_name", "evaluated_at", "status",
)


def _match_privacy_rules(text: str) -> list[str]:
    return [rule for rule, pattern in PRIVACY_PATTERNS if pattern.search(text)]


def _walk_privacy(obj: object, path: str, violations: list[str]) -> None:
    if isinstance(obj, str):
        for rule in _match_privacy_rules(obj):
            violations.append(f"{path}: contains forbidden {rule}")
    elif isinstance(obj, Mapping):
        for idx, (key, val) in enumerate(obj.items()):
            key_str = key if isinstance(key, str) else str(key)
            key_rules = _match_privacy_rules(key_str)
            if key_rules:
                for rule in key_rules:
                    violations.append(f"{path}.<key[{idx}]>: key contains forbidden {rule}")
                child_path = f"{path}.<redacted-key[{idx}]>"
            else:
                child_path = f"{path}.{key_str}"
            _walk_privacy(val, child_path, violations)
    elif isinstance(obj, (list, tuple)):
        for idx, item in enumerate(obj):
            _walk_privacy(item, f"{path}[{idx}]", violations)


def check_privacy_decoded(obj: object, *, label: str = "payload") -> list[str]:
    """Walk all decoded keys, list items, and string values for forbidden paths/secrets.

    Never echoes matched secret or path substrings in diagnostics.
    """
    violations: list[str] = []
    _walk_privacy(obj, label, violations)
    return violations


def _is_strict_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _is_finite_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val)


def _is_nonempty_str(val: Any) -> bool:
    return isinstance(val, str) and bool(val.strip())


def _check_opt_nonneg_number(obj: Mapping[str, Any], key: str, prefix: str, errors: list[str], *, required: bool = True) -> None:
    if key not in obj:
        if required:
            errors.append(f"{prefix} missing key {key!r}")
        return
    val = obj[key]
    if val is not None and (not _is_finite_number(val) or val < 0):
        errors.append(f"{prefix}.{key} must be a non-negative finite number or null")


def _check_opt_nonneg_int(obj: Mapping[str, Any], key: str, prefix: str, errors: list[str], *, required: bool = True) -> None:
    if key not in obj:
        if required:
            errors.append(f"{prefix} missing key {key!r}")
        return
    val = obj[key]
    if val is not None and (not _is_strict_int(val) or val < 0):
        errors.append(f"{prefix}.{key} must be a non-negative integer or null")


def _validate_dataset(dataset: Any, errors: list[str]) -> None:
    if not isinstance(dataset, Mapping):
        errors.append("dataset must be an object")
        return
    if not _is_nonempty_str(dataset.get("name")):
        errors.append("dataset.name must be a non-empty string")
    cc = dataset.get("clip_count")
    if not _is_strict_int(cc) or cc < 0:
        errors.append("dataset.clip_count must be a non-negative integer")
    tas = dataset.get("total_audio_s")
    if not _is_finite_number(tas) or tas < 0:
        errors.append("dataset.total_audio_s must be a non-negative finite number")
    cats = dataset.get("categories")
    if not isinstance(cats, list) or not all(_is_nonempty_str(c) for c in cats):
        errors.append("dataset.categories must be a list of non-empty strings")
    if not isinstance(dataset.get("has_references"), bool):
        errors.append("dataset.has_references must be a boolean")
    if (
        "dataset_fingerprint" in dataset
        and dataset["dataset_fingerprint"] is not None
        and not _is_nonempty_str(dataset["dataset_fingerprint"])
    ):
        errors.append("dataset.dataset_fingerprint must be a non-empty string or null")


def _validate_hardware(hardware: Any, errors: list[str]) -> None:
    if not isinstance(hardware, Mapping):
        errors.append("hardware must be an object")
        return
    if not _is_nonempty_str(hardware.get("gpu_name")):
        errors.append("hardware.gpu_name must be a non-empty string")
    _check_opt_nonneg_int(hardware, "gpu_vram_total_mib", "hardware", errors)
    if not _is_nonempty_str(hardware.get("gpu_index")):
        errors.append("hardware.gpu_index must be a non-empty string")


def _validate_clip(clip: Any, prefix: str, errors: list[str]) -> None:
    if not isinstance(clip, Mapping):
        errors.append(f"{prefix} must be an object")
        return
    for key in ("id", "category"):
        if not _is_nonempty_str(clip.get(key)):
            errors.append(f"{prefix}.{key} must be a non-empty string")
    if "language" not in clip:
        errors.append(f"{prefix} missing key 'language'")
    elif clip["language"] is not None and not _is_nonempty_str(clip["language"]):
        errors.append(f"{prefix}.language must be a non-empty string or null")
    dur = clip.get("duration_s")
    if not _is_finite_number(dur) or dur < 0:
        errors.append(f"{prefix}.duration_s must be a non-negative finite number")
    for key in ("reference", "hypothesis"):
        if key not in clip:
            errors.append(f"{prefix} missing key {key!r}")
        elif not isinstance(clip[key], str):
            errors.append(f"{prefix}.{key} must be a string")
    _check_opt_nonneg_number(clip, "mer_pct", prefix, errors)
    if "code_switch_retained" not in clip:
        errors.append(f"{prefix} missing key 'code_switch_retained'")
    elif clip["code_switch_retained"] is not None and not isinstance(clip["code_switch_retained"], bool):
        errors.append(f"{prefix}.code_switch_retained must be a boolean or null")
    _check_opt_nonneg_int(clip, "term_hits", prefix, errors)
    _check_opt_nonneg_int(clip, "term_total", prefix, errors)
    p50 = clip.get("p50_ms")
    if "p50_ms" not in clip or not _is_finite_number(p50) or p50 < 0:
        errors.append(f"{prefix}.p50_ms must be a non-negative finite number")
    lats = clip.get("latencies_ms")
    if not isinstance(lats, list) or not all(_is_finite_number(x) and x >= 0 for x in lats):
        errors.append(f"{prefix}.latencies_ms must be a list of non-negative finite numbers")


def _validate_model(model: Any, prefix: str, errors: list[str]) -> None:
    if not isinstance(model, Mapping):
        errors.append(f"{prefix} must be an object")
        return
    for key in _REQUIRED_MODEL_STR_KEYS:
        if not _is_nonempty_str(model.get(key)):
            errors.append(f"{prefix}.{key} must be a non-empty string")
    if isinstance(model.get("engine"), str) and model["engine"] not in ALLOWED_ENGINES:
        errors.append(f"{prefix}.engine must be one of {list(ALLOWED_ENGINES)}")
    if isinstance(model.get("status"), str) and model["status"] not in ("ok", "error"):
        errors.append(f"{prefix}.status must be 'ok' or 'error'")
    if "error" not in model:
        errors.append(f"{prefix} missing key 'error'")
    elif model["error"] is not None and not isinstance(model["error"], str):
        errors.append(f"{prefix}.error must be a string or null")
    repeats = model.get("repeats")
    if not _is_strict_int(repeats) or repeats < 1:
        errors.append(f"{prefix}.repeats must be an integer >= 1")
    _check_opt_nonneg_number(model, "cold_load_s", prefix, errors)
    _check_opt_nonneg_int(model, "peak_vram_mib", prefix, errors)
    _check_opt_nonneg_int(model, "gpu_vram_total_mib", prefix, errors, required=False)
    for opt_key in ("config_fingerprint", "dataset_fingerprint"):
        if opt_key in model and model[opt_key] is not None and not _is_nonempty_str(model[opt_key]):
            errors.append(f"{prefix}.{opt_key} must be a non-empty string or null")

    metrics = model.get("metrics")
    if not isinstance(metrics, Mapping):
        errors.append(f"{prefix}.metrics must be an object")
    else:
        for key in _REQUIRED_METRICS_KEYS:
            _check_opt_nonneg_number(metrics, key, f"{prefix}.metrics", errors)

    by_cat = model.get("by_category")
    if not isinstance(by_cat, Mapping):
        errors.append(f"{prefix}.by_category must be an object")
    else:
        for cat_idx, (cat_name, cat_val) in enumerate(by_cat.items()):
            safe_cat = "<redacted-key>" if _match_privacy_rules(str(cat_name)) else str(cat_name)
            cp = f"{prefix}.by_category.{safe_cat}" if safe_cat else f"{prefix}.by_category[{cat_idx}]"
            if not _is_nonempty_str(cat_name):
                errors.append(f"{prefix}.by_category keys must be non-empty strings")
            if not isinstance(cat_val, Mapping):
                errors.append(f"{cp} must be an object")
                continue
            cc = cat_val.get("clip_count")
            if not _is_strict_int(cc) or cc < 0:
                errors.append(f"{cp}.clip_count must be a non-negative integer")
            for key in _REQUIRED_CATEGORY_METRIC_KEYS:
                _check_opt_nonneg_number(cat_val, key, cp, errors)
            _check_opt_nonneg_number(cat_val, "p95_ms", cp, errors, required=False)
            _check_opt_nonneg_number(cat_val, "rtfx", cp, errors, required=False)

    clips = model.get("clips")
    if not isinstance(clips, list):
        errors.append(f"{prefix}.clips must be a list")
    else:
        for c_idx, clip in enumerate(clips):
            _validate_clip(clip, f"{prefix}.clips[{c_idx}]", errors)


def find_payload_errors(payload: object) -> list[str]:
    """Return all schema, type, finite-number, and decoded privacy errors for a results payload."""
    if not isinstance(payload, Mapping):
        return ["payload must be a JSON object"]
    errors: list[str] = []
    sv = payload.get("schema_version")
    if not isinstance(sv, str) or sv != SCHEMA_VERSION:
        errors.append(f"schema_version must be {SCHEMA_VERSION!r}")
    if not _is_nonempty_str(payload.get("generated_at")):
        errors.append("generated_at must be a non-empty string")
    _validate_dataset(payload.get("dataset"), errors)
    _validate_hardware(payload.get("hardware"), errors)

    models = payload.get("models")
    if not isinstance(models, list):
        errors.append("models must be a list")
    else:
        dataset = payload.get("dataset")
        declared_clip_count = (
            dataset.get("clip_count")
            if isinstance(dataset, Mapping)
            and _is_strict_int(dataset.get("clip_count"))
            and dataset.get("clip_count") >= 0
            else None
        )
        peer_ok_ids: set[str] | None = None
        peer_ok_prefix: str | None = None
        for idx, model in enumerate(models):
            prefix = f"models[{idx}]"
            _validate_model(model, prefix, errors)
            if not isinstance(model, Mapping) or model.get("status") != "ok":
                continue
            clips = model.get("clips")
            if not isinstance(clips, list):
                continue
            if declared_clip_count is not None and len(clips) != declared_clip_count:
                errors.append(
                    f"{prefix}.clips length ({len(clips)}) must match dataset.clip_count ({declared_clip_count})"
                )
            seen_ids: set[str] = set()
            has_dup = False
            all_valid_ids = True
            for clip in clips:
                if isinstance(clip, Mapping) and _is_nonempty_str(clip.get("id")):
                    cid = clip["id"].strip()
                    if cid in seen_ids:
                        has_dup = True
                    else:
                        seen_ids.add(cid)
                else:
                    all_valid_ids = False
            if has_dup:
                errors.append(f"{prefix}.clips contains duplicate clip id(s)")
            if all_valid_ids:
                if peer_ok_ids is None:
                    peer_ok_ids = seen_ids
                    peer_ok_prefix = prefix
                elif seen_ids != peer_ok_ids:
                    errors.append(f"{prefix}.clips IDs do not match peer model {peer_ok_prefix}")

    errors.extend(check_privacy_decoded(payload, label="payload"))
    return errors


def validate_results_payload(payload: object) -> None:
    """Validate a ``results.json`` payload strictly against ``SCHEMA.md`` and privacy gates."""
    errors = find_payload_errors(payload)
    if errors:
        raise ValueError("Invalid benchmark results payload: " + "; ".join(errors[:8]))
