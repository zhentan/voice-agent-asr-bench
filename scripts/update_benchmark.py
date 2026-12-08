#!/usr/bin/env python3
"""Incremental ASR benchmark updater merging new/missing models into ``results/results.json``."""

from __future__ import annotations

import argparse
import fcntl
import json
import sys
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from asr_bench.adapters import BaseAdapter, get_adapter, pause_asr_service, query_gpu_info  # noqa: E402
from asr_bench.runner import (  # noqa: E402
    DEFAULT_GPU,
    DEFAULT_PORT,
    DEFAULT_REPEATS,
    format_markdown_summary,
    run_benchmark,
    select_models,
    sort_model_results,
    utc_now_iso,
    write_json_atomic,
)
from asr_bench.schema import (  # noqa: E402
    SCHEMA_VERSION,
    ModelSpec,
    PromptClip,
    build_dataset_summary,
    compute_dataset_fingerprint,
    compute_model_config_fingerprint,
    load_dataset,
    load_models_catalog,
    validate_results_payload,
)


@dataclass
class UpdateOutcome:
    """Result returned by ``update_benchmark`` for CLI reporting and tests."""

    report: dict[str, Any]
    ran_models: list[str]
    skipped_models: list[str]
    results_path: Path
    synced_space_path: Path | None = None


@contextmanager
def _results_lock(results_path: Path) -> Iterator[None]:
    """Acquire an exclusive advisory file lock on ``<results_path>.lock``."""
    results_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = Path(f"{results_path}.lock")
    with open(lock_path, "a+", encoding="utf-8") as lock_fh:
        fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)


def _clips_match_dataset(
    model_entry: Mapping[str, Any],
    clips: Sequence[PromptClip],
    expected_dataset_fp: str,
) -> bool:
    """Return True iff ``model_entry['clips']`` matches ``clips`` (order, IDs, durations, categories, refs)."""
    stored_fp = model_entry.get("dataset_fingerprint")
    if stored_fp is not None and stored_fp != expected_dataset_fp:
        return False
    entry_clips = model_entry.get("clips")
    if not isinstance(entry_clips, list) or len(entry_clips) != len(clips):
        return False
    for ec, clip in zip(entry_clips, clips):
        if not isinstance(ec, Mapping):
            return False
        if ec.get("id") != clip.id:
            return False
        if round(float(ec.get("duration_s", -1.0)), 3) != round(float(clip.duration_s), 3):
            return False
        if ec.get("category") != clip.category:
            return False
        if ec.get("language") != clip.language:
            return False
        if str(ec.get("reference") or "").strip() != str(clip.reference or "").strip():
            return False
    return True


def _dataset_summary_matches(existing_payload: Mapping[str, Any] | None, clips: Sequence[PromptClip]) -> bool:
    if not existing_payload:
        return False
    ds = existing_payload.get("dataset")
    if not isinstance(ds, Mapping):
        return False
    current = build_dataset_summary(str(ds.get("name") or ""), clips)
    return (
        ds.get("clip_count") == current["clip_count"]
        and ds.get("total_audio_s") == current["total_audio_s"]
        and ds.get("categories") == current["categories"]
        and ds.get("has_references") == current["has_references"]
    )


def _filter_compatible_existing_models(
    existing_payload: Mapping[str, Any] | None,
    clips: Sequence[PromptClip],
    expected_dataset_fp: str,
) -> list[dict[str, Any]]:
    if not existing_payload:
        return []
    summary_ok = _dataset_summary_matches(existing_payload, clips)
    compatible: list[dict[str, Any]] = []
    for entry in existing_payload.get("models") or []:
        if not isinstance(entry, Mapping):
            continue
        if entry.get("status") == "ok":
            if _clips_match_dataset(entry, clips, expected_dataset_fp):
                compatible.append(dict(entry))
        elif summary_ok:
            compatible.append(dict(entry))
    return compatible


def is_cached_model_reusable(
    entry: Mapping[str, Any],
    spec: ModelSpec,
    clips: Sequence[PromptClip],
    *,
    gpu_name: str,
    repeats: int,
    expected_dataset_fp: str,
) -> bool:
    """Verify dataset, hardware, and effective ``ModelSpec`` config before reusing a cached run."""
    if entry.get("status") != "ok":
        return False
    if not _clips_match_dataset(entry, clips, expected_dataset_fp):
        return False
    if entry.get("gpu_name") != gpu_name:
        return False
    eff_repeats = max(1, int(repeats))
    if (
        entry.get("hf_repo") != spec.hf_repo
        or entry.get("engine") != spec.engine
        or entry.get("precision") != spec.precision
        or entry.get("transcript_mode") != spec.transcript_mode
        or entry.get("repeats") != eff_repeats
    ):
        return False
    expected_cfg_fp = compute_model_config_fingerprint(spec, repeats=eff_repeats)
    stored_cfg_fp = entry.get("config_fingerprint")
    if stored_cfg_fp is not None:
        return stored_cfg_fp == expected_cfg_fp
    # Legacy report without config_fingerprint: only reuse if engine_args is empty.
    return not bool(spec.engine_args)


def merge_model_results(
    existing_models: Sequence[Mapping[str, Any]],
    new_models: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Merge ``new_models`` into ``existing_models`` by ``model_id`` and sort cleanly."""
    merged: dict[str, dict[str, Any]] = {}
    for entry in existing_models:
        mid = str(entry.get("model_id") or "")
        if mid:
            merged[mid] = dict(entry)
    for entry in new_models:
        mid = str(entry.get("model_id") or "")
        if mid:
            merged[mid] = dict(entry)
    return sort_model_results(list(merged.values()))


def _read_existing_payload(res_path: Path) -> dict[str, Any] | None:
    if not res_path.is_file():
        return None
    payload = json.loads(res_path.read_text(encoding="utf-8"))
    validate_results_payload(payload)
    return payload


def update_benchmark(
    dataset_dir: str | Path,
    *,
    models_config: str | Path = "models.yaml",
    results_path: str | Path = "results/results.json",
    requested_models: Sequence[str] | None = None,
    force: bool = False,
    repeats: int = DEFAULT_REPEATS,
    gpu_id: str = DEFAULT_GPU,
    port: int = DEFAULT_PORT,
    dataset_name: str | None = None,
    asr_venv_bin: str | Path | None = None,
    skip_service_pause: bool = False,
    sync_space: str | Path | None = None,
    adapter_resolver: Callable[[str], BaseAdapter] = get_adapter,
    service_pauser: Callable[..., Any] = pause_asr_service,
    hardware_probe: Callable[[str], dict[str, Any]] = query_gpu_info,
    log_fn: Callable[[str], None] | None = None,
) -> UpdateOutcome:
    """Incrementally run missing/changed models and merge safely under an exclusive file lock."""
    log = log_fn or (lambda msg: print(msg, flush=True))
    resolved_dir = Path(dataset_dir).expanduser().resolve()
    clips = load_dataset(resolved_dir)
    if not clips:
        raise ValueError(f"No valid 16 kHz mono s16le WAV clips found in {resolved_dir.name}")

    catalog = load_models_catalog(models_config)
    target_specs = select_models(catalog, requested_models)
    if not target_specs:
        raise ValueError("No enabled models selected from models catalog")

    res_path = Path(results_path).expanduser().resolve()
    hardware = hardware_probe(str(gpu_id))
    gpu_name = str(hardware.get("gpu_name") or "unknown")
    eff_repeats = max(1, int(repeats))
    expected_dataset_fp = compute_dataset_fingerprint(clips)

    with _results_lock(res_path):
        existing_payload = _read_existing_payload(res_path)
        existing_by_id = {
            str(m["model_id"]): m
            for m in (existing_payload.get("models") or [])
            if isinstance(m, Mapping) and m.get("model_id")
        } if existing_payload else {}
        compatible_existing = _filter_compatible_existing_models(existing_payload, clips, expected_dataset_fp)
        preserve_ds_name = bool(existing_payload and (compatible_existing or _dataset_summary_matches(existing_payload, clips)))

    to_run: list[ModelSpec] = []
    skipped: list[str] = []
    for spec in target_specs:
        cached = existing_by_id.get(spec.model_id)
        if not force and cached is not None and is_cached_model_reusable(
            cached,
            spec,
            clips,
            gpu_name=gpu_name,
            repeats=eff_repeats,
            expected_dataset_fp=expected_dataset_fp,
        ):
            skipped.append(spec.model_id)
        else:
            to_run.append(spec)

    ds_name = dataset_name or (
        str(existing_payload["dataset"]["name"]) if preserve_ds_name and existing_payload else resolved_dir.name
    )

    fresh_report: dict[str, Any] | None = None
    if to_run:
        fresh_report = run_benchmark(
            clips,
            to_run,
            dataset_name=ds_name,
            repeats=eff_repeats,
            gpu_id=gpu_id,
            port=port,
            asr_venv_bin=asr_venv_bin,
            dataset_dir=resolved_dir,
            skip_service_pause=skip_service_pause,
            adapter_resolver=adapter_resolver,
            service_pauser=service_pauser,
            hardware_probe=lambda _: dict(hardware),
            log_fn=log,
        )
    else:
        log(f"All {len(skipped)} requested/enabled model(s) already evaluated; nothing to run.")

    with _results_lock(res_path):
        latest_payload = _read_existing_payload(res_path)
        latest_compatible = _filter_compatible_existing_models(latest_payload, clips, expected_dataset_fp)
        if fresh_report is not None:
            merged_models = merge_model_results(latest_compatible, fresh_report["models"])
            merged_report: dict[str, Any] = {
                "schema_version": SCHEMA_VERSION,
                "generated_at": fresh_report["generated_at"],
                "dataset": fresh_report["dataset"],
                "hardware": fresh_report["hardware"],
                "models": merged_models,
            }
        else:
            merged_report = {
                "schema_version": SCHEMA_VERSION,
                "generated_at": latest_payload["generated_at"] if latest_payload else utc_now_iso(),
                "dataset": build_dataset_summary(ds_name, clips),
                "hardware": latest_payload["hardware"] if latest_payload else hardware,
                "models": sort_model_results(latest_compatible),
            }

        written = write_json_atomic(res_path, merged_report)
        synced_path: Path | None = None
        if sync_space:
            synced_path = write_json_atomic(sync_space, merged_report)

    return UpdateOutcome(
        report=merged_report,
        ran_models=[s.model_id for s in to_run],
        skipped_models=skipped,
        results_path=written,
        synced_space_path=synced_path,
    )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Incrementally evaluate newly added ASR models and merge into results.json."
    )
    parser.add_argument("--dir", required=True, help="dataset directory with WAVs (+ optional manifest.jsonl)")
    parser.add_argument("--models-config", default="models.yaml", help="path to models.yaml catalog")
    parser.add_argument("--results", default="results/results.json", help="existing/output results JSON path")
    parser.add_argument("--models", nargs="+", default=None, help="explicit model_id list (may include disabled)")
    parser.add_argument("--force", action="store_true", help="re-run selected models even if already present")
    parser.add_argument("--repeats", type=int, default=DEFAULT_REPEATS, help="timed passes per clip after warmup")
    parser.add_argument("--gpu", default=DEFAULT_GPU, help="PCI_BUS_ID GPU index (default 0)")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="loopback port for vLLM servers")
    parser.add_argument("--dataset-name", default=None, help="override dataset name in results.json")
    parser.add_argument("--asr-venv", default=None, help="optional path to ASR virtualenv bin/ directory")
    parser.add_argument(
        "--skip-service-pause",
        action="store_true",
        help="do not pause/restore openrayneo-asr-vllm.service",
    )
    parser.add_argument(
        "--sync-space",
        default=None,
        help="optional destination path (e.g. space/data/results.json) to mirror merged results",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    outcome = update_benchmark(
        args.dir,
        models_config=args.models_config,
        results_path=args.results,
        requested_models=args.models,
        force=args.force,
        repeats=args.repeats,
        gpu_id=args.gpu,
        port=args.port,
        dataset_name=args.dataset_name,
        asr_venv_bin=args.asr_venv,
        skip_service_pause=args.skip_service_pause,
        sync_space=args.sync_space,
    )
    print()
    print(format_markdown_summary(outcome.report))
    print(
        f"\nIncremental update complete: ran={len(outcome.ran_models)} "
        f"({', '.join(outcome.ran_models) or 'none'}), "
        f"skipped={len(outcome.skipped_models)} ({', '.join(outcome.skipped_models) or 'none'})."
    )
    if outcome.synced_space_path is not None:
        print(f"Synced Space data -> {outcome.synced_space_path.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
