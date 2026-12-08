#!/usr/bin/env python3
"""Incremental ASR benchmark updater merging new/missing models into ``results/results.json``."""

from __future__ import annotations

import argparse
import json
import math
import sys
from contextlib import ExitStack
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
    destination_lock,
    format_markdown_summary,
    run_benchmark,
    select_models,
    sort_model_results,
    utc_now_iso,
    write_results_json,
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
    resolve_spec_hf_repo,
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


def _extract_vram_mib(obj: Mapping[str, Any] | None) -> int | None:
    if not isinstance(obj, Mapping):
        return None
    raw_mib = obj.get("gpu_vram_total_mib")
    if isinstance(raw_mib, (int, float)) and not isinstance(raw_mib, bool) and math.isfinite(raw_mib) and raw_mib > 0:
        return int(round(raw_mib))
    raw_gib = obj.get("gpu_vram_gib")
    if isinstance(raw_gib, (int, float)) and not isinstance(raw_gib, bool) and math.isfinite(raw_gib) and raw_gib > 0:
        return int(round(float(raw_gib) * 1024))
    return None


def _valid_gpu_name(val: Any) -> str | None:
    if not isinstance(val, str):
        return None
    cleaned = val.strip()
    if not cleaned or cleaned.lower() == "unknown":
        return None
    return cleaned


def _hardware_identity(hw: Mapping[str, Any] | None) -> tuple[str, int] | None:
    if not isinstance(hw, Mapping):
        return None
    name = _valid_gpu_name(hw.get("gpu_name"))
    vram = _extract_vram_mib(hw)
    if name is None or vram is None:
        return None
    return name, vram


def _entry_hardware_matches(
    entry: Mapping[str, Any],
    current_hw: Mapping[str, Any] | None,
    existing_hw: Mapping[str, Any] | None,
) -> bool:
    """Require identical known GPU name AND total VRAM for every retained or cached row."""
    cur_id = _hardware_identity(current_hw)
    if cur_id is None:
        return False
    entry_name = _valid_gpu_name(entry.get("gpu_name"))
    if entry_name is None or entry_name != cur_id[0]:
        return False
    if "gpu_vram_total_mib" in entry or "gpu_vram_gib" in entry:
        entry_vram = _extract_vram_mib(entry)
    else:
        hdr_id = _hardware_identity(existing_hw)
        if hdr_id is None or hdr_id[0] != entry_name:
            return False
        entry_vram = hdr_id[1]
    return entry_vram is not None and entry_vram == cur_id[1]


def _dataset_fingerprint_matches(
    existing_payload: Mapping[str, Any] | None,
    expected_dataset_fp: str,
) -> bool:
    if not isinstance(existing_payload, Mapping):
        return False
    ds = existing_payload.get("dataset")
    if not isinstance(ds, Mapping):
        return False
    stored = ds.get("dataset_fingerprint")
    return isinstance(stored, str) and stored == expected_dataset_fp


def _clips_match_dataset(
    model_entry: Mapping[str, Any],
    clips: Sequence[PromptClip],
    expected_dataset_fp: str,
) -> bool:
    """Return True iff ``model_entry`` has matching ``dataset_fingerprint`` and matching clip rows."""
    stored_fp = model_entry.get("dataset_fingerprint")
    if not isinstance(stored_fp, str) or stored_fp != expected_dataset_fp:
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


def _filter_compatible_existing_models(
    existing_payload: Mapping[str, Any] | None,
    clips: Sequence[PromptClip],
    expected_dataset_fp: str,
    *,
    current_hardware: Mapping[str, Any] | None,
) -> list[dict[str, Any]]:
    if not existing_payload:
        return []
    existing_hw = (
        existing_payload.get("hardware")
        if isinstance(existing_payload.get("hardware"), Mapping)
        else None
    )
    ds_fp_ok = _dataset_fingerprint_matches(existing_payload, expected_dataset_fp)
    compatible: list[dict[str, Any]] = []
    for entry in existing_payload.get("models") or []:
        if not isinstance(entry, Mapping):
            continue
        if not _entry_hardware_matches(entry, current_hardware, existing_hw):
            continue
        if entry.get("status") == "ok":
            if _clips_match_dataset(entry, clips, expected_dataset_fp):
                compatible.append(dict(entry))
        else:
            entry_fp = entry.get("dataset_fingerprint")
            if isinstance(entry_fp, str):
                if entry_fp == expected_dataset_fp:
                    compatible.append(dict(entry))
            elif ds_fp_ok:
                compatible.append(dict(entry))
    return compatible


def is_cached_model_reusable(
    entry: Mapping[str, Any],
    spec: ModelSpec,
    clips: Sequence[PromptClip],
    *,
    hardware: Mapping[str, Any] | None = None,
    gpu_name: str | None = None,
    existing_hardware: Mapping[str, Any] | None = None,
    repeats: int,
    expected_dataset_fp: str,
) -> bool:
    """Verify dataset PCM fingerprint, full hardware identity, and strict config fingerprint."""
    if hardware is None and gpu_name is not None:
        hardware = {"gpu_name": gpu_name}
    if entry.get("status") != "ok":
        return False
    if not _clips_match_dataset(entry, clips, expected_dataset_fp):
        return False
    if not _entry_hardware_matches(entry, hardware, existing_hardware):
        return False
    eff_repeats = max(1, int(repeats))
    if (
        entry.get("hf_repo") != resolve_spec_hf_repo(spec)
        or entry.get("engine") != spec.engine
        or entry.get("precision") != spec.precision
        or entry.get("transcript_mode") != spec.transcript_mode
        or entry.get("repeats") != eff_repeats
    ):
        return False
    expected_cfg_fp = compute_model_config_fingerprint(spec, repeats=eff_repeats)
    stored_cfg_fp = entry.get("config_fingerprint")
    return isinstance(stored_cfg_fp, str) and stored_cfg_fp == expected_cfg_fp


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
    eff_repeats = max(1, int(repeats))
    expected_dataset_fp = compute_dataset_fingerprint(clips, dataset_dir=resolved_dir)

    with destination_lock(res_path):
        existing_payload = _read_existing_payload(res_path)
        existing_hw = (
            existing_payload.get("hardware")
            if isinstance(existing_payload, Mapping) and isinstance(existing_payload.get("hardware"), Mapping)
            else None
        )
        existing_ds_ok = _dataset_fingerprint_matches(existing_payload, expected_dataset_fp)
        existing_by_id = {
            str(m["model_id"]): m
            for m in (existing_payload.get("models") or [])
            if isinstance(m, Mapping) and m.get("model_id")
        } if existing_payload else {}
        preserve_ds_name = bool(existing_payload and existing_ds_ok)

    to_run: list[ModelSpec] = []
    skipped: list[str] = []
    for spec in target_specs:
        cached = existing_by_id.get(spec.model_id)
        if (
            not force
            and existing_ds_ok
            and cached is not None
            and is_cached_model_reusable(
                cached,
                spec,
                clips,
                hardware=hardware,
                existing_hardware=existing_hw,
                repeats=eff_repeats,
                expected_dataset_fp=expected_dataset_fp,
            )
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

    spec_by_id = {spec.model_id: spec for spec in target_specs}
    sync_target = Path(sync_space).expanduser().resolve() if sync_space else None
    lock_targets = sorted({res_path, sync_target} if sync_target else {res_path}, key=str)
    with ExitStack() as lock_stack:
        for lock_dest in lock_targets:
            lock_stack.enter_context(destination_lock(lock_dest))
        current_ds_fp = compute_dataset_fingerprint(clips, dataset_dir=resolved_dir)
        if current_ds_fp != expected_dataset_fp:
            raise RuntimeError(
                "Dataset audio or metadata changed mid-run; "
                "aborting instead of mixing cached and newly measured takes"
            )
        if fresh_report is not None:
            fresh_ds_fp = fresh_report.get("dataset", {}).get("dataset_fingerprint")
            if fresh_ds_fp != expected_dataset_fp:
                raise RuntimeError(
                    "Dataset audio or metadata changed mid-run; "
                    "aborting instead of mixing cached and newly measured takes"
                )
        latest_payload = _read_existing_payload(res_path)
        if skipped:
            if latest_payload is None:
                raise RuntimeError(
                    "Destination results file disappeared concurrently; "
                    "aborting instead of overwriting with an incomplete report"
                )
            if not _dataset_fingerprint_matches(latest_payload, expected_dataset_fp):
                raise RuntimeError(
                    "Destination results dataset changed concurrently; "
                    "aborting instead of overwriting the concurrent run"
                )
            latest_hw = (
                latest_payload.get("hardware")
                if isinstance(latest_payload.get("hardware"), Mapping)
                else None
            )
            latest_by_id = {
                str(m["model_id"]): m
                for m in (latest_payload.get("models") or [])
                if isinstance(m, Mapping) and m.get("model_id")
            }
            for mid in skipped:
                latest_entry = latest_by_id.get(mid)
                if latest_entry is None or not is_cached_model_reusable(
                    latest_entry,
                    spec_by_id[mid],
                    clips,
                    hardware=hardware,
                    existing_hardware=latest_hw,
                    repeats=eff_repeats,
                    expected_dataset_fp=expected_dataset_fp,
                ):
                    raise RuntimeError(
                        f"Cached model {mid!r} was modified or removed concurrently; "
                        "aborting instead of overwriting the concurrent run"
                    )

        latest_compatible = _filter_compatible_existing_models(
            latest_payload,
            clips,
            expected_dataset_fp,
            current_hardware=hardware,
        )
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
                "dataset": build_dataset_summary(
                    ds_name,
                    clips,
                    dataset_dir=resolved_dir,
                    dataset_fingerprint=expected_dataset_fp,
                ),
                "hardware": latest_payload["hardware"] if latest_payload else hardware,
                "models": sort_model_results(latest_compatible),
            }

        written = write_results_json(res_path, merged_report)
        synced_path: Path | None = None
        if sync_target is not None:
            synced_path = written if sync_target == written else write_results_json(sync_target, merged_report)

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
