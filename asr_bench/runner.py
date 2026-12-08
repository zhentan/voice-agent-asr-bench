"""CLI and programmatic orchestrator for multi-engine local ASR benchmark runs."""

from __future__ import annotations

import argparse
import datetime
import inspect
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from asr_bench.adapters import (
    AdapterContext,
    AdapterRunResult,
    BaseAdapter,
    get_adapter,
    pause_asr_service,
    query_gpu_info,
    sanitize_error_text,
)
from asr_bench.adapters.base import sigterm_guard
from asr_bench.io_lock import destination_lock
from asr_bench.schema import (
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
from asr_bench.scoring import aggregate_model_metrics

DEFAULT_PORT = 8009
DEFAULT_REPEATS = 3
DEFAULT_GPU = "0"


def utc_now_iso() -> str:
    """Return current UTC timestamp formatted as ``YYYY-MM-DDTHH:MM:SSZ``."""
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def empty_metrics() -> dict[str, None]:
    """Return a null-populated ``metrics`` block for failed model runs."""
    return {
        "mer_pct": None,
        "code_switch_retention_pct": None,
        "tech_term_hit_pct": None,
        "p50_ms": None,
        "p95_ms": None,
        "mean_ms": None,
        "rtfx": None,
    }


def select_models(
    catalog: Sequence[ModelSpec],
    requested_ids: Sequence[str] | None = None,
) -> list[ModelSpec]:
    """Select enabled models from ``catalog`` or the explicit ``requested_ids`` subset."""
    if not requested_ids:
        return [spec for spec in catalog if spec.enabled]
    by_id = {spec.model_id: spec for spec in catalog}
    missing = [mid for mid in requested_ids if mid not in by_id]
    if missing:
        available = ", ".join(by_id.keys())
        raise ValueError(f"Unknown model_id(s): {', '.join(missing)} (available: {available})")
    selected: list[ModelSpec] = []
    seen: set[str] = set()
    for mid in requested_ids:
        if mid not in seen:
            selected.append(by_id[mid])
            seen.add(mid)
    return selected


def sort_model_results(models: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Sort model entries: ``ok`` first, then ``mer_pct`` asc (nulls last), then ``p50_ms`` asc."""

    def _sort_key(entry: Mapping[str, Any]) -> tuple[int, int, float, int, float, str]:
        ok_rank = 0 if entry.get("status") == "ok" else 1
        metrics = entry.get("metrics") or {}
        mer = metrics.get("mer_pct")
        p50 = metrics.get("p50_ms")
        mer_key = (0, float(mer)) if mer is not None else (1, float("inf"))
        p50_key = (0, float(p50)) if p50 is not None else (1, float("inf"))
        return (ok_rank, mer_key[0], mer_key[1], p50_key[0], p50_key[1], str(entry.get("model_id", "")))

    return [dict(m) for m in sorted(models, key=_sort_key)]


def _normalize_engine_version(version: str | None) -> str:
    cleaned = str(version).strip() if version is not None else ""
    return cleaned or "unknown"


def _normalize_vram_total_mib(val: Any) -> int | None:
    if isinstance(val, int) and not isinstance(val, bool) and val >= 0:
        return val
    return None


def _invoke_service_pauser(
    service_pauser: Callable[..., Any],
    *,
    skip: bool,
    gpu_id: str,
) -> Any:
    params = inspect.signature(service_pauser).parameters
    if "gpu_id" in params or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return service_pauser(skip=skip, gpu_id=gpu_id)
    return service_pauser(skip=skip)


def build_model_entry(
    spec: ModelSpec,
    run_res: AdapterRunResult,
    clips: Sequence[PromptClip],
    *,
    gpu_name: str,
    gpu_vram_total_mib: int | None = None,
    repeats: int,
    evaluated_at: str,
    dataset_dir: Path | None = None,
    dataset_fingerprint: str | None = None,
) -> dict[str, Any]:
    """Convert an ``AdapterRunResult`` into a ``SCHEMA.md`` section 4 model entry."""
    scored = aggregate_model_metrics(clips, run_res.per_clip)
    reported_repo = (run_res.resolved_hf_repo or "").strip() or resolve_spec_hf_repo(spec)
    ds_fp = (
        dataset_fingerprint
        if dataset_fingerprint is not None
        else compute_dataset_fingerprint(clips, dataset_dir=dataset_dir)
    )
    return {
        "model_id": spec.model_id,
        "display_name": spec.display_name,
        "hf_repo": reported_repo,
        "engine": spec.engine,
        "engine_version": _normalize_engine_version(run_res.engine_version),
        "precision": spec.precision,
        "transcript_mode": spec.transcript_mode,
        "gpu_name": gpu_name,
        "gpu_vram_total_mib": _normalize_vram_total_mib(gpu_vram_total_mib),
        "evaluated_at": evaluated_at,
        "repeats": int(repeats),
        "cold_load_s": round(float(run_res.cold_load_s), 2),
        "peak_vram_mib": int(run_res.peak_vram_mib) if run_res.peak_vram_mib is not None else None,
        "status": "ok",
        "error": None,
        "config_fingerprint": compute_model_config_fingerprint(spec, repeats=repeats),
        "dataset_fingerprint": ds_fp,
        "metrics": scored["metrics"],
        "by_category": scored["by_category"],
        "clips": scored["clips"],
    }


def build_error_model_entry(
    spec: ModelSpec,
    error_message: str,
    *,
    gpu_name: str,
    gpu_vram_total_mib: int | None = None,
    repeats: int,
    evaluated_at: str,
    dataset_fingerprint: str | None = None,
) -> dict[str, Any]:
    """Build a sanitized ``status: 'error'`` entry conforming to ``SCHEMA.md`` section 4."""
    return {
        "model_id": spec.model_id,
        "display_name": spec.display_name,
        "hf_repo": resolve_spec_hf_repo(spec),
        "engine": spec.engine,
        "engine_version": "unknown",
        "precision": spec.precision,
        "transcript_mode": spec.transcript_mode,
        "gpu_name": gpu_name,
        "gpu_vram_total_mib": _normalize_vram_total_mib(gpu_vram_total_mib),
        "evaluated_at": evaluated_at,
        "repeats": int(repeats),
        "cold_load_s": None,
        "peak_vram_mib": None,
        "status": "error",
        "error": sanitize_error_text(error_message),
        "config_fingerprint": compute_model_config_fingerprint(spec, repeats=repeats),
        "dataset_fingerprint": dataset_fingerprint,
        "metrics": empty_metrics(),
        "by_category": {},
        "clips": [],
    }


def run_benchmark(
    clips: Sequence[PromptClip],
    specs: Sequence[ModelSpec],
    *,
    dataset_name: str,
    repeats: int = DEFAULT_REPEATS,
    gpu_id: str = DEFAULT_GPU,
    port: int = DEFAULT_PORT,
    asr_venv_bin: Path | str | None = None,
    dataset_dir: Path | None = None,
    skip_service_pause: bool = False,
    fail_fast: bool = False,
    adapter_resolver: Callable[[str], BaseAdapter] = get_adapter,
    service_pauser: Callable[..., Any] = pause_asr_service,
    hardware_probe: Callable[[str], dict[str, Any]] = query_gpu_info,
    log_fn: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Execute ``specs`` across ``clips`` with guaranteed service pause/restore lifecycle."""
    if not clips:
        raise ValueError("Cannot run benchmark on an empty dataset")
    log = log_fn or (lambda msg: print(msg, flush=True))
    hardware = hardware_probe(str(gpu_id))
    gpu_name = str(hardware.get("gpu_name") or "unknown")
    gpu_vram_total_mib = _normalize_vram_total_mib(hardware.get("gpu_vram_total_mib"))
    dataset_fp = compute_dataset_fingerprint(clips, dataset_dir=dataset_dir)
    venv_path = Path(asr_venv_bin).expanduser().resolve() if asr_venv_bin else None
    ctx = AdapterContext(
        gpu_id=str(gpu_id),
        port=int(port),
        repeats=max(1, int(repeats)),
        asr_venv_bin=venv_path,
        dataset_dir=dataset_dir,
    )

    model_entries: list[dict[str, Any]] = []
    with sigterm_guard():
        with _invoke_service_pauser(service_pauser, skip=skip_service_pause, gpu_id=str(gpu_id)):
            for spec in specs:
                log(f">>> Benchmarking {spec.model_id} ({spec.engine}: {resolve_spec_hf_repo(spec)})...")
                evaluated_at = utc_now_iso()
                try:
                    adapter = adapter_resolver(spec.engine)
                    run_res = adapter.run(spec, clips, ctx)
                    entry = build_model_entry(
                        spec,
                        run_res,
                        clips,
                        gpu_name=gpu_name,
                        gpu_vram_total_mib=gpu_vram_total_mib,
                        repeats=ctx.repeats,
                        evaluated_at=evaluated_at,
                        dataset_dir=dataset_dir,
                        dataset_fingerprint=dataset_fp,
                    )
                except Exception as err:
                    if fail_fast:
                        raise
                    log(f"!!! {spec.model_id} failed: {sanitize_error_text(str(err))}")
                    entry = build_error_model_entry(
                        spec,
                        str(err),
                        gpu_name=gpu_name,
                        gpu_vram_total_mib=gpu_vram_total_mib,
                        repeats=ctx.repeats,
                        evaluated_at=evaluated_at,
                        dataset_fingerprint=dataset_fp,
                    )
                model_entries.append(entry)

    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "generated_at": utc_now_iso(),
        "dataset": build_dataset_summary(
            dataset_name,
            clips,
            dataset_dir=dataset_dir,
            dataset_fingerprint=dataset_fp,
        ),
        "hardware": hardware,
        "models": sort_model_results(model_entries),
    }
    validate_results_payload(payload)
    return payload


def write_json_atomic(path: str | Path, payload: Mapping[str, Any]) -> Path:
    """Validate ``payload`` and write JSON atomically under ``destination_lock(path)``."""
    validate_results_payload(payload)
    target = Path(path).expanduser().resolve()
    serialized = json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    with destination_lock(target):
        target.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent))
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(serialized)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_path, target)
        except BaseException:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
            raise
    return target


def write_results_json(path: str | Path, payload: Mapping[str, Any]) -> Path:
    """Write a validated benchmark results payload under the shared per-destination lock."""
    return write_json_atomic(path, payload)


def _fmt_pct(val: float | None) -> str:
    return f"{val:.2f}%" if val is not None else "—"


def _fmt_ms(val: float | None) -> str:
    return f"{val:.1f}" if val is not None else "—"


def _fmt_vram(val: int | None) -> str:
    return f"{val / 1024:.1f} GiB" if val is not None else "—"


def format_markdown_summary(report: Mapping[str, Any]) -> str:
    """Format a concise GitHub-flavored Markdown summary table for ``report``."""
    ds = report.get("dataset") or {}
    hw = report.get("hardware") or {}
    lines = [
        f"### ASR Benchmark Summary — `{ds.get('name', 'dataset')}` "
        f"({ds.get('clip_count', 0)} clips, {ds.get('total_audio_s', 0)}s | {hw.get('gpu_name', 'unknown')})",
        "",
        "| Model | Engine | Precision / Mode | MER% | CS% | Term% | p50 ms | p95 ms | RTFx | Peak VRAM | Load |",
        "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for m in report.get("models") or []:
        name = str(m.get("display_name") or m.get("model_id"))
        eng = str(m.get("engine") or "—")
        mode = f"{m.get('precision', '—')} / {m.get('transcript_mode', '—')}"
        if m.get("status") != "ok":
            err = sanitize_error_text(str(m.get("error") or "failed"), 48)
            lines.append(f"| {name} | `{eng}` | {mode} | ERROR | — | — | — | — | — | — | {err} |")
            continue
        met = m.get("metrics") or {}
        rtfx = f"{met['rtfx']:.1f}x" if met.get("rtfx") is not None else "—"
        load = f"{m['cold_load_s']:.1f}s" if m.get("cold_load_s") is not None else "—"
        lines.append(
            f"| {name} | `{eng}` | {mode} | {_fmt_pct(met.get('mer_pct'))} | "
            f"{_fmt_pct(met.get('code_switch_retention_pct'))} | "
            f"{_fmt_pct(met.get('tech_term_hit_pct'))} | {_fmt_ms(met.get('p50_ms'))} | "
            f"{_fmt_ms(met.get('p95_ms'))} | {rtfx} | {_fmt_vram(m.get('peak_vram_mib'))} | {load} |"
        )
    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Multi-engine local ASR benchmark runner conforming to SCHEMA.md."
    )
    parser.add_argument("--dir", required=True, help="dataset directory with WAVs (+ optional manifest.jsonl)")
    parser.add_argument("--models-config", default="models.yaml", help="path to models.yaml catalog")
    parser.add_argument("--models", nargs="+", default=None, help="subset of model_id values to benchmark")
    parser.add_argument("--repeats", type=int, default=DEFAULT_REPEATS, help="timed passes per clip after warmup")
    parser.add_argument("--gpu", default=DEFAULT_GPU, help="PCI_BUS_ID GPU index (default 0)")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="loopback port for vLLM servers")
    parser.add_argument("--out", default="results/results.json", help="output JSON path")
    parser.add_argument("--dataset-name", default=None, help="dataset label recorded in results.json")
    parser.add_argument("--asr-venv", default=None, help="optional path to ASR virtualenv bin/ directory")
    parser.add_argument(
        "--skip-service-pause",
        action="store_true",
        help="do not pause/restore openrayneo-asr-vllm.service",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    dataset_dir = Path(args.dir).expanduser().resolve()
    clips = load_dataset(dataset_dir)
    if not clips:
        print(f"No valid 16 kHz mono s16le WAV clips found in {dataset_dir.name}", file=sys.stderr)
        return 1

    catalog = load_models_catalog(args.models_config)
    specs = select_models(catalog, args.models)
    if not specs:
        print("No enabled models selected from models catalog.", file=sys.stderr)
        return 1

    dataset_name = args.dataset_name or dataset_dir.name
    report = run_benchmark(
        clips,
        specs,
        dataset_name=dataset_name,
        repeats=args.repeats,
        gpu_id=args.gpu,
        port=args.port,
        asr_venv_bin=args.asr_venv,
        dataset_dir=dataset_dir,
        skip_service_pause=args.skip_service_pause,
    )
    out_path = write_results_json(args.out, report)
    print()
    print(format_markdown_summary(report))
    print(f"\nWrote schema-validated report -> {out_path.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
