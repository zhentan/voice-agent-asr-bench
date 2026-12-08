#!/usr/bin/env python3
"""Dry-run-by-default Hugging Face Hub publisher with privacy & schema pre-flight gates."""

from __future__ import annotations

import argparse
import json
import re
import shlex
import shutil
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

ALLOWED_ENGINES = frozenset({"vllm", "transformers", "faster-whisper", "onnx-asr", "docker-vllm"})
FORBIDDEN_SPACE_AUDIO_EXTS = frozenset({".wav", ".pcm", ".opus", ".flac", ".mp3", ".m4a"})
BINARY_SKIP_SCAN_EXTS = frozenset({".parquet", ".png", ".jpg", ".jpeg", ".webp", ".ico", ".woff2", ".pdf"})
IGNORED_DIRS = frozenset({".git", "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache", ".venv"})
IGNORED_FILES = frozenset({".DS_Store", "Thumbs.db"})

PRIVACY_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("local_home_path", re.compile(r"(?:/home/|/Users/|[A-Za-z]:\\Users\\)")),
    ("email_address", re.compile(r"(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
    (
        "hf_token",
        re.compile(r"(?<![A-Za-z0-9_])hf_(?!repo\b|dataset\b|space\b|hub\b|url\b|link\b|id\b|api\b)[A-Za-z0-9_-]{3,}"),
    ),
    ("github_token", re.compile(r"(?<![A-Za-z0-9_])(?:ghp_|gho_|github_pat_)[A-Za-z0-9_-]{3,}")),
    ("bearer_token", re.compile(r"\bBearer\s+\S+")),
]

REQUIRED_SPACE_FRONTMATTER = ("title", "emoji", "colorFrom", "colorTo", "sdk", "app_file", "pinned", "license")


@dataclass
class StagedFile:
    rel_path: str
    src_path: Path
    size_bytes: int


@dataclass
class PublishPlan:
    repo_type: str  # "space" or "dataset"
    repo_id: str
    root_dir: Path
    files: list[StagedFile] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    @property
    def total_bytes(self) -> int:
        return sum(f.size_bytes for f in self.files)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _is_opt_number(value: Any) -> bool:
    return value is None or _is_number(value)


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def validate_results_schema(data: Any) -> list[str]:
    """Validate a benchmark results object against SCHEMA.md section 4."""
    errors: list[str] = []
    if not isinstance(data, dict):
        return ["results.json root must be a JSON object"]

    if not isinstance(data.get("schema_version"), str) or not data["schema_version"].strip():
        errors.append("missing or invalid string field: schema_version")
    if not isinstance(data.get("generated_at"), str) or not data["generated_at"].strip():
        errors.append("missing or invalid string field: generated_at")

    dataset = data.get("dataset")
    if not isinstance(dataset, dict):
        errors.append("missing or invalid object: dataset")
    else:
        if not isinstance(dataset.get("name"), str) or not dataset["name"].strip():
            errors.append("dataset.name must be a non-empty string")
        if not _is_int(dataset.get("clip_count")) or dataset["clip_count"] < 0:
            errors.append("dataset.clip_count must be a non-negative integer")
        if not _is_number(dataset.get("total_audio_s")) or dataset["total_audio_s"] < 0:
            errors.append("dataset.total_audio_s must be a non-negative number")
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
        if not _is_opt_number(hardware.get("gpu_vram_total_mib")):
            errors.append("hardware.gpu_vram_total_mib must be number or null")

    models = data.get("models")
    if not isinstance(models, list):
        errors.append("missing or invalid array: models")
        return errors

    for idx, model in enumerate(models):
        prefix = f"models[{idx}]"
        if not isinstance(model, dict):
            errors.append(f"{prefix} must be an object")
            continue
        for req_str in ("model_id", "display_name", "precision", "transcript_mode", "status"):
            if not isinstance(model.get(req_str), str) or not model[req_str].strip():
                errors.append(f"{prefix}.{req_str} must be a non-empty string")
        if model.get("hf_repo") is not None and not isinstance(model.get("hf_repo"), str):
            errors.append(f"{prefix}.hf_repo must be string or null")
        if model.get("engine") not in ALLOWED_ENGINES:
            errors.append(f"{prefix}.engine must be one of {sorted(ALLOWED_ENGINES)}")
        if not _is_opt_number(model.get("peak_vram_mib")):
            errors.append(f"{prefix}.peak_vram_mib must be number or null")

        metrics = model.get("metrics")
        if not isinstance(metrics, dict):
            errors.append(f"{prefix}.metrics must be an object")
        else:
            for key in ("mer_pct", "code_switch_retention_pct", "tech_term_hit_pct", "p50_ms", "p95_ms", "mean_ms", "rtfx"):
                if key not in metrics or not _is_opt_number(metrics[key]):
                    errors.append(f"{prefix}.metrics.{key} must exist and be number or null")

        by_cat = model.get("by_category")
        if not isinstance(by_cat, dict):
            errors.append(f"{prefix}.by_category must be an object")
        else:
            for cname, cvals in by_cat.items():
                if not isinstance(cvals, dict):
                    errors.append(f"{prefix}.by_category.{cname} must be an object")
                    continue
                if not _is_int(cvals.get("clip_count")):
                    errors.append(f"{prefix}.by_category.{cname}.clip_count must be integer")
                for mkey in ("mer_pct", "code_switch_retention_pct", "tech_term_hit_pct", "p50_ms"):
                    if mkey not in cvals or not _is_opt_number(cvals[mkey]):
                        errors.append(f"{prefix}.by_category.{cname}.{mkey} must exist and be number or null")

        clips = model.get("clips")
        if not isinstance(clips, list):
            errors.append(f"{prefix}.clips must be an array")
        else:
            for cidx, clip in enumerate(clips):
                cp = f"{prefix}.clips[{cidx}]"
                if not isinstance(clip, dict):
                    errors.append(f"{cp} must be an object")
                    continue
                for req_str in ("id", "category", "language"):
                    if not isinstance(clip.get(req_str), str) or not clip[req_str].strip():
                        errors.append(f"{cp}.{req_str} must be a non-empty string")
                if not _is_number(clip.get("duration_s")):
                    errors.append(f"{cp}.duration_s must be a number")
                if clip.get("reference") is not None and not isinstance(clip.get("reference"), str):
                    errors.append(f"{cp}.reference must be string or null")
                if clip.get("hypothesis") is not None and not isinstance(clip.get("hypothesis"), str):
                    errors.append(f"{cp}.hypothesis must be string or null")
                if not _is_opt_number(clip.get("mer_pct")):
                    errors.append(f"{cp}.mer_pct must be number or null")
                csr = clip.get("code_switch_retained")
                if csr is not None and not isinstance(csr, bool):
                    errors.append(f"{cp}.code_switch_retained must be boolean or null")
                for ikey in ("term_hits", "term_total"):
                    iv = clip.get(ikey)
                    if iv is not None and not _is_int(iv):
                        errors.append(f"{cp}.{ikey} must be integer or null")
                if not _is_opt_number(clip.get("p50_ms")):
                    errors.append(f"{cp}.p50_ms must be number or null")
                lats = clip.get("latencies_ms")
                if not isinstance(lats, list) or not all(_is_number(x) for x in lats):
                    errors.append(f"{cp}.latencies_ms must be a list of numbers")

    return errors


def parse_yaml_frontmatter(markdown_text: str) -> tuple[dict[str, Any] | None, list[str]]:
    """Parse flat YAML frontmatter from an HF Space README.md without external dependencies."""
    lines = markdown_text.splitlines()
    if not lines or lines[0].strip() != "---":
        return None, ["README.md must start with YAML frontmatter delimiter '---'"]

    end_idx = None
    for idx in range(1, len(lines)):
        if lines[idx].strip() == "---":
            end_idx = idx
            break
    if end_idx is None:
        return None, ["README.md YAML frontmatter is missing closing '---' delimiter"]

    parsed: dict[str, Any] = {}
    errors: list[str] = []
    for lineno, raw in enumerate(lines[1:end_idx], start=2):
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if ":" not in stripped:
            errors.append(f"README.md frontmatter line {lineno} is not a key: value pair")
            continue
        key, raw_val = stripped.split(":", 1)
        key = key.strip()
        val_str = raw_val.strip()
        if len(val_str) >= 2 and val_str[0] == val_str[-1] and val_str[0] in ("'", '"'):
            parsed[key] = val_str[1:-1]
        elif val_str.lower() == "true":
            parsed[key] = True
        elif val_str.lower() == "false":
            parsed[key] = False
        else:
            parsed[key] = val_str
    return parsed, errors


def scan_text_for_secrets(text: str, label: str) -> list[str]:
    """Return privacy/secret violations found in text."""
    findings: list[str] = []
    for lineno, line in enumerate(text.splitlines(), start=1):
        for rule_name, pattern in PRIVACY_PATTERNS:
            match = pattern.search(line)
            if match:
                snippet = match.group(0)
                redacted = snippet[:8] + "…" if len(snippet) > 12 else snippet
                findings.append(f"privacy gate [{rule_name}] in {label}:{lineno} (matched {redacted!r})")
    return findings


def _collect_files(root_dir: Path) -> list[StagedFile]:
    staged: list[StagedFile] = []
    for path in sorted(root_dir.rglob("*")):
        rel_parts = path.relative_to(root_dir).parts
        if any(part in IGNORED_DIRS for part in rel_parts):
            continue
        if path.name in IGNORED_FILES or not path.is_file():
            continue
        rel_posix = path.relative_to(root_dir).as_posix()
        staged.append(StagedFile(rel_path=rel_posix, src_path=path, size_bytes=path.stat().st_size))
    return staged


def _scan_staged_files(files: list[StagedFile]) -> list[str]:
    errors: list[str] = []
    for item in files:
        errors.extend(scan_text_for_secrets(item.rel_path, f"filename:{item.rel_path}"))
        if item.src_path.suffix.lower() in BINARY_SKIP_SCAN_EXTS:
            continue
        try:
            content = item.src_path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        errors.extend(scan_text_for_secrets(content, item.rel_path))
    return errors


def validate_space_staging(space_dir: Path, repo_id: str, results_file: Path | None = None) -> PublishPlan:
    """Validate Space structure, frontmatter, schema, audio ban, and privacy gate."""
    plan = PublishPlan(repo_type="space", repo_id=repo_id, root_dir=space_dir)
    if not space_dir.is_dir():
        plan.errors.append(f"space directory does not exist: {space_dir}")
        return plan

    staged = _collect_files(space_dir)
    if results_file is not None:
        if not results_file.is_file():
            plan.errors.append(f"results file does not exist: {results_file}")
        else:
            staged = [f for f in staged if f.rel_path != "data/results.json"]
            staged.append(
                StagedFile(rel_path="data/results.json", src_path=results_file, size_bytes=results_file.stat().st_size)
            )
            staged.sort(key=lambda f: f.rel_path)

    plan.files = staged
    rel_map = {f.rel_path: f for f in staged}

    for item in staged:
        ext = item.src_path.suffix.lower()
        if ext in FORBIDDEN_SPACE_AUDIO_EXTS:
            plan.errors.append(f"forbidden raw audio file in space staging: {item.rel_path}")

    readme_item = rel_map.get("README.md")
    if readme_item is None:
        plan.errors.append("missing required Space file: README.md")
    else:
        fm, fm_errors = parse_yaml_frontmatter(readme_item.src_path.read_text(encoding="utf-8"))
        plan.errors.extend(fm_errors)
        if fm is not None:
            for key in REQUIRED_SPACE_FRONTMATTER:
                if key not in fm or fm[key] == "":
                    plan.errors.append(f"space/README.md frontmatter missing required key: {key}")
            if fm.get("sdk") != "static":
                plan.errors.append(f"space/README.md frontmatter sdk must be 'static' (got {fm.get('sdk')!r})")
            if fm.get("app_file") != "index.html":
                plan.errors.append(f"space/README.md frontmatter app_file must be 'index.html' (got {fm.get('app_file')!r})")
            if "pinned" in fm and not isinstance(fm["pinned"], bool):
                plan.errors.append("space/README.md frontmatter pinned must be a boolean")

    if "index.html" not in rel_map:
        plan.errors.append("missing required Space file: index.html")

    results_item = rel_map.get("data/results.json")
    if results_item is None:
        plan.errors.append("missing required Space file: data/results.json")
    else:
        try:
            results_obj = json.loads(results_item.src_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            plan.errors.append(f"failed to parse results JSON ({results_item.src_path}): {exc}")
        else:
            plan.errors.extend(validate_results_schema(results_obj))

    plan.errors.extend(_scan_staged_files(staged))
    return plan


def validate_dataset_staging(dataset_dir: Path, repo_id: str) -> PublishPlan:
    """Validate Dataset staging directory and privacy gate."""
    plan = PublishPlan(repo_type="dataset", repo_id=repo_id, root_dir=dataset_dir)
    if not dataset_dir.is_dir():
        plan.errors.append(f"dataset directory does not exist: {dataset_dir}")
        return plan

    staged = _collect_files(dataset_dir)
    plan.files = staged
    if not staged:
        plan.errors.append(f"dataset directory is empty: {dataset_dir}")
        return plan

    rel_paths = {f.rel_path for f in staged}
    if "README.md" not in rel_paths:
        plan.errors.append("missing required Dataset Card file: README.md")

    plan.errors.extend(_scan_staged_files(staged))
    return plan


def _format_bytes(num_bytes: int) -> str:
    if num_bytes < 1024:
        return f"{num_bytes} B"
    if num_bytes < 1024 * 1024:
        return f"{num_bytes / 1024:.2f} KiB ({num_bytes} B)"
    return f"{num_bytes / (1024 * 1024):.2f} MiB ({num_bytes} B)"


def _build_push_command(args: argparse.Namespace) -> str:
    cmd = ["uv", "run", "python", "scripts/publish_hf.py"]
    if args.dataset_dir:
        cmd.extend(["--dataset-dir", str(args.dataset_dir), "--dataset-repo", args.dataset_repo])
    if args.space_dir:
        cmd.extend(["--space-dir", str(args.space_dir), "--space-repo", args.space_repo])
    if args.results_file:
        cmd.extend(["--results-file", str(args.results_file)])
    if args.private:
        cmd.append("--private")
    if args.commit_message:
        cmd.extend(["--commit-message", args.commit_message])
    cmd.append("--push")
    return shlex.join(cmd)


def _print_dry_run_summary(plans: list[PublishPlan], args: argparse.Namespace) -> None:
    print("MODE: DRY-RUN (no network writes performed)")
    print("PRE-FLIGHT PRIVACY & INTEGRITY GATE: PASSED")
    grand_total = 0
    for plan in plans:
        grand_total += plan.total_bytes
        print(f"\nTarget [{plan.repo_type}]: {plan.repo_id}")
        print(f"Files ({len(plan.files)} total, {_format_bytes(plan.total_bytes)}):")
        for item in plan.files:
            print(f"  - {item.rel_path} ({item.size_bytes} B)")
    print(f"\nTotal staged payload: {_format_bytes(grand_total)}")
    print("Next step after 'hf auth login':")
    print(f"  {_build_push_command(args)}")


def _validate_repo_id_for_push(repo_id: str, repo_type: str) -> str | None:
    if not repo_id or "<" in repo_id or ">" in repo_id or "/" not in repo_id:
        return f"invalid {repo_type} repo id for --push: {repo_id!r} (expected '<owner>/<repo-name>')"
    return None


def _execute_push(plans: list[PublishPlan], private: bool, commit_message: str) -> int:
    for plan in plans:
        err = _validate_repo_id_for_push(plan.repo_id, plan.repo_type)
        if err:
            print(f"ERROR: {err}", file=sys.stderr)
            return 2

    try:
        from huggingface_hub import HfApi  # type: ignore[import-not-found]
    except ImportError:
        print(
            "ERROR: huggingface_hub is not installed. Install with 'uv sync --extra publish' "
            "or 'uv pip install huggingface_hub' before running with --push.",
            file=sys.stderr,
        )
        return 2

    api = HfApi()
    try:
        user_info = api.whoami()
    except Exception as exc:  # noqa: BLE001
        print(f"ERROR: Not authenticated with Hugging Face Hub ({exc}). Run 'hf auth login' first.", file=sys.stderr)
        return 2

    print(f"Authenticated as: {user_info.get('name', 'unknown')}")
    for plan in plans:
        create_kwargs: dict[str, Any] = {
            "repo_id": plan.repo_id,
            "repo_type": plan.repo_type,
            "exist_ok": True,
            "private": private,
        }
        if plan.repo_type == "space":
            create_kwargs["space_sdk"] = "static"
        api.create_repo(**create_kwargs)

        with tempfile.TemporaryDirectory(prefix="hf_stage_") as tmp_dir:
            stage_root = Path(tmp_dir)
            for item in plan.files:
                dest = stage_root / item.rel_path
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(item.src_path, dest)
            api.upload_folder(
                folder_path=str(stage_root),
                repo_id=plan.repo_id,
                repo_type=plan.repo_type,
                commit_message=commit_message,
            )
        print(f"Pushed {plan.repo_type} ({len(plan.files)} files, {_format_bytes(plan.total_bytes)}) -> {plan.repo_id}")
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Validate and publish voice-agent-asr-bench Dataset and/or Static Space to Hugging Face Hub (dry-run by default)."
    )
    parser.add_argument("--dataset-dir", type=Path, default=None, help="Directory containing packaged HF Dataset files.")
    parser.add_argument(
        "--dataset-repo",
        default="<hf-owner>/voice-agent-asr-bench-dataset",
        help="Target HF Dataset repo id (owner/name).",
    )
    parser.add_argument("--space-dir", type=Path, default=None, help="Directory containing static HF Space files.")
    parser.add_argument(
        "--space-repo",
        default="<hf-owner>/voice-agent-asr-bench",
        help="Target HF Space repo id (owner/name).",
    )
    parser.add_argument(
        "--results-file",
        type=Path,
        default=None,
        help="Optional results.json path to stage as space data/results.json.",
    )
    parser.add_argument("--private", action="store_true", help="Create target HF repo(s) as private when pushing.")
    parser.add_argument(
        "--commit-message",
        default="Update voice-agent-asr-bench benchmark artifacts",
        help="Commit message used on --push.",
    )
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument(
        "--dry-run",
        action="store_true",
        help="Run pre-flight privacy/schema checks and print manifest without network writes (default).",
    )
    mode_group.add_argument(
        "--push",
        action="store_true",
        help="Actually upload staged files to Hugging Face Hub after pre-flight checks pass.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.space_dir is None and args.dataset_dir is None:
        args.space_dir = Path("space")
    elif args.results_file is not None and args.space_dir is None:
        args.space_dir = Path("space")

    plans: list[PublishPlan] = []
    if args.dataset_dir is not None:
        plans.append(validate_dataset_staging(args.dataset_dir, args.dataset_repo))
    if args.space_dir is not None:
        plans.append(validate_space_staging(args.space_dir, args.space_repo, args.results_file))

    all_errors = [err for plan in plans for err in plan.errors]
    if all_errors:
        print("PRE-FLIGHT PRIVACY & INTEGRITY GATE: FAILED", file=sys.stderr)
        for err in all_errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    if not args.push:
        _print_dry_run_summary(plans, args)
        return 0

    return _execute_push(plans, private=args.private, commit_message=args.commit_message)


if __name__ == "__main__":
    raise SystemExit(main())
