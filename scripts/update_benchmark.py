#!/usr/bin/env python3
"""Incremental ASR benchmark updater merging new/missing models into ``results/results.json``."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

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
    build_dataset_summary,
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
    """Incrementally run missing/new models and merge into ``results_path`` (+ optional Space copy)."""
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
    existing_payload: dict[str, Any] | None = None
    existing_models: list[dict[str, Any]] = []
    if res_path.is_file():
        existing_payload = json.loads(res_path.read_text(encoding="utf-8"))
        validate_results_payload(existing_payload)
        existing_models = [dict(m) for m in existing_payload.get("models") or []]

    ok_ids = {m["model_id"] for m in existing_models if m.get("status") == "ok"}
    to_run = [spec for spec in target_specs if force or spec.model_id not in ok_ids]
    skipped = [spec.model_id for spec in target_specs if not (force or spec.model_id not in ok_ids)]
    ds_name = dataset_name or (existing_payload["dataset"]["name"] if existing_payload else resolved_dir.name)

    if to_run:
        fresh_report = run_benchmark(
            clips,
            to_run,
            dataset_name=ds_name,
            repeats=repeats,
            gpu_id=gpu_id,
            port=port,
            asr_venv_bin=asr_venv_bin,
            dataset_dir=resolved_dir,
            skip_service_pause=skip_service_pause,
            adapter_resolver=adapter_resolver,
            service_pauser=service_pauser,
            hardware_probe=hardware_probe,
            log_fn=log,
        )
        merged_models = merge_model_results(existing_models, fresh_report["models"])
        merged_report: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "generated_at": fresh_report["generated_at"],
            "dataset": fresh_report["dataset"],
            "hardware": fresh_report["hardware"],
            "models": merged_models,
        }
    else:
        log(f"All {len(skipped)} requested/enabled model(s) already evaluated; nothing to run.")
        hardware = existing_payload["hardware"] if existing_payload else hardware_probe(str(gpu_id))
        merged_report = {
            "schema_version": SCHEMA_VERSION,
            "generated_at": existing_payload["generated_at"] if existing_payload else utc_now_iso(),
            "dataset": build_dataset_summary(ds_name, clips),
            "hardware": hardware,
            "models": sort_model_results(existing_models),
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
