"""Open, reproducible EN/ZH code-switching & voice-agent ASR benchmark harness."""

from __future__ import annotations

from asr_bench.schema import (
    ALLOWED_CATEGORIES,
    ALLOWED_ENGINES,
    ALLOWED_LANGUAGES,
    SCHEMA_VERSION,
    BenchmarkReport,
    ModelSpec,
    PromptClip,
    build_dataset_summary,
    check_privacy_decoded,
    find_payload_errors,
    load_dataset,
    load_models_catalog,
    validate_results_payload,
)
from asr_bench.scoring import (
    aggregate_model_metrics,
    check_code_switch_retained,
    compute_mer,
    edit_distance,
    score_expected_terms,
    tokenize_mixed,
)

__all__ = [
    "ALLOWED_CATEGORIES",
    "ALLOWED_ENGINES",
    "ALLOWED_LANGUAGES",
    "SCHEMA_VERSION",
    "BenchmarkReport",
    "ModelSpec",
    "PromptClip",
    "aggregate_model_metrics",
    "build_dataset_summary",
    "check_code_switch_retained",
    "check_privacy_decoded",
    "compute_mer",
    "edit_distance",
    "find_payload_errors",
    "load_dataset",
    "load_models_catalog",
    "score_expected_terms",
    "tokenize_mixed",
    "validate_results_payload",
]
