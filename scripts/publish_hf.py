#!/usr/bin/env python3
"""Dry-run-by-default Hugging Face Hub publisher with privacy, staging, and schema pre-flight gates."""

from __future__ import annotations

import argparse
import codecs
import contextlib
import json
import os
import shlex
import shutil
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from publish_gates import (  # noqa: E402
    ALLOWED_ENGINES,
    PRIVACY_PATTERNS,
    check_privacy_decoded,
    extract_data_file_patterns,
    parse_yaml_frontmatter,
    reject_non_finite,
    scan_text_for_secrets,
    validate_results_schema,
    validate_staged_parquet,
)

SPACE_ALLOWLIST: tuple[str, ...] = (
    "README.md",
    "index.html",
    "styles.css",
    "app.js",
    "pareto.js",
    "diff.js",
    "data/results.json",
)
FORBIDDEN_AUDIO_EXTS = frozenset({".wav", ".ogg", ".flac", ".mp3", ".opus", ".pcm", ".m4a", ".aac"})
FORBIDDEN_SPACE_EXTS = FORBIDDEN_AUDIO_EXTS | frozenset({".parquet"})
AUDIO_OR_PARQUET_MAGIC: tuple[bytes, ...] = (b"RIFF", b"OggS", b"fLaC", b"ID3", b"PAR1")
IGNORED_DIRS = frozenset({".git", "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache", ".venv"})
IGNORED_FILES = frozenset({".DS_Store", "Thumbs.db"})
REQUIRED_SPACE_FRONTMATTER = ("title", "emoji", "colorFrom", "colorTo", "sdk", "app_file", "pinned", "license")

__all__ = [
    "ALLOWED_ENGINES",
    "PRIVACY_PATTERNS",
    "SPACE_ALLOWLIST",
    "StagedFile",
    "PublishPlan",
    "check_privacy_decoded",
    "parse_yaml_frontmatter",
    "scan_text_for_secrets",
    "validate_results_schema",
    "validate_space_staging",
    "validate_dataset_staging",
    "main",
]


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
    stage_dir: Path | None = None

    @property
    def total_bytes(self) -> int:
        return sum(f.size_bytes for f in self.files)


def _has_symlink_in_relpath(root_dir: Path, target: Path) -> bool:
    if root_dir.is_symlink():
        return True
    try:
        rel_parts = target.relative_to(root_dir).parts
    except ValueError:
        return target.is_symlink()
    cur = root_dir
    for part in rel_parts:
        cur = cur / part
        if cur.is_symlink():
            return True
    return False


def _starts_with_binary_magic(raw: bytes) -> bool:
    return any(raw.startswith(sig) for sig in AUDIO_OR_PARQUET_MAGIC)


def _check_text_file_content(fpath: Path) -> str | None:
    decoder = codecs.getincrementaldecoder("utf-8")()
    with fpath.open("rb") as fh:
        first = fh.read(65536)
        if _starts_with_binary_magic(first):
            return "audio_or_parquet"
        try:
            decoder.decode(first, final=len(first) < 65536)
            while len(first) == 65536:
                chunk = fh.read(65536)
                if not chunk:
                    decoder.decode(b"", final=True)
                    break
                decoder.decode(chunk, final=False)
        except UnicodeDecodeError:
            return "binary"
    return None


def _audit_dir_for_forbidden(root_dir: Path, repo_type: str, *, allow_parquet: bool) -> list[str]:
    errors: list[str] = []
    for dirpath, dirnames, filenames in os.walk(root_dir, followlinks=False):
        dp = Path(dirpath)
        kept_dirs: list[str] = []
        for dname in sorted(dirnames):
            dpath = dp / dname
            rel = dpath.relative_to(root_dir).as_posix()
            if dpath.is_symlink():
                errors.append(f"symlink is forbidden in {repo_type} directory: {rel}")
                continue
            if dname not in IGNORED_DIRS:
                kept_dirs.append(dname)
        dirnames[:] = kept_dirs

        for fname in sorted(filenames):
            fpath = dp / fname
            rel = fpath.relative_to(root_dir).as_posix()
            if fpath.is_symlink():
                errors.append(f"symlink is forbidden in {repo_type} directory: {rel}")
                continue
            if fname in IGNORED_FILES:
                continue
            ext = fpath.suffix.lower()
            if ext in FORBIDDEN_AUDIO_EXTS:
                errors.append(f"forbidden raw audio file in {repo_type} directory: {rel}")
            elif not allow_parquet and ext == ".parquet":
                errors.append(f"forbidden parquet file in {repo_type} directory: {rel}")
            elif not allow_parquet:
                issue = _check_text_file_content(fpath)
                if issue == "audio_or_parquet":
                    errors.append(f"unexpected binary or audio file in {repo_type} directory: {rel}")
                elif issue == "binary":
                    errors.append(f"unexpected binary file in {repo_type} directory: {rel}")
    return errors


def _copy_regular_to_stage(src: Path, stage_root: Path, rel_path: str) -> StagedFile:
    dest = stage_root / rel_path
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dest)
    return StagedFile(rel_path=rel_path, src_path=dest, size_bytes=dest.stat().st_size)


def _validate_space_into_stage(
    space_dir: Path, repo_id: str, results_file: Path | None, stage_root: Path
) -> PublishPlan:
    plan = PublishPlan(repo_type="space", repo_id=repo_id, root_dir=space_dir, stage_dir=stage_root)
    if space_dir.is_symlink():
        plan.errors.append(f"symlink is forbidden for space directory: {space_dir.name}")
        return plan
    if not space_dir.is_dir():
        plan.errors.append(f"space directory does not exist: {space_dir}")
        return plan
    if results_file is not None:
        if results_file.is_symlink():
            plan.errors.append(f"symlink is forbidden for --results-file: {results_file.name}")
        elif not results_file.is_file():
            plan.errors.append(f"results file does not exist: {results_file}")

    plan.errors.extend(_audit_dir_for_forbidden(space_dir, "space", allow_parquet=False))

    staged: list[StagedFile] = []
    for rel_path in SPACE_ALLOWLIST:
        use_override = rel_path == "data/results.json" and results_file is not None
        src = results_file if use_override else (space_dir / rel_path)
        assert src is not None
        if use_override:
            if src.is_symlink() or not src.is_file():
                continue
        else:
            if _has_symlink_in_relpath(space_dir, src):
                plan.errors.append(f"symlink is forbidden in space staging: {rel_path}")
                continue
            if not src.is_file():
                plan.errors.append(f"missing required Space file: {rel_path}")
                continue
        staged.append(_copy_regular_to_stage(src, stage_root, rel_path))

    plan.files = staged
    for item in staged:
        plan.errors.extend(scan_text_for_secrets(item.rel_path, f"filename:{item.rel_path}"))
        raw = item.src_path.read_bytes()
        if _starts_with_binary_magic(raw):
            plan.errors.append(f"unexpected binary or audio content in staged file: {item.rel_path}")
            continue
        try:
            content = raw.decode("utf-8")
        except UnicodeDecodeError:
            plan.errors.append(f"unexpected non-UTF-8 binary content in staged file: {item.rel_path}")
            continue

        if item.rel_path == "README.md":
            fm, fm_errors = parse_yaml_frontmatter(content)
            plan.errors.extend(fm_errors)
            if fm is not None:
                for key in REQUIRED_SPACE_FRONTMATTER:
                    if key not in fm or fm[key] == "":
                        plan.errors.append(f"space/README.md frontmatter missing required key: {key}")
                if fm.get("sdk") != "static":
                    plan.errors.append(f"space/README.md frontmatter sdk must be 'static' (got {fm.get('sdk')!r})")
                if fm.get("app_file") != "index.html":
                    plan.errors.append(
                        f"space/README.md frontmatter app_file must be 'index.html' (got {fm.get('app_file')!r})"
                    )
                if "pinned" in fm and not isinstance(fm["pinned"], bool):
                    plan.errors.append("space/README.md frontmatter pinned must be a boolean")
                plan.errors.extend(check_privacy_decoded(fm, path="README.md:frontmatter"))
            plan.errors.extend(scan_text_for_secrets(content, item.rel_path))
        elif item.rel_path == "data/results.json":
            try:
                results_obj = json.loads(content, parse_constant=reject_non_finite)
            except (json.JSONDecodeError, ValueError) as exc:
                plan.errors.append(f"failed to parse results JSON ({item.rel_path}): {exc}")
            else:
                plan.errors.extend(validate_results_schema(results_obj))
        else:
            plan.errors.extend(scan_text_for_secrets(content, item.rel_path))
    return plan


def validate_space_staging(
    space_dir: Path, repo_id: str, results_file: Path | None = None, *, stage_dir: Path | None = None
) -> PublishPlan:
    """Stage allowlisted Space assets into an explicit temp dir and validate the staged copy."""
    if stage_dir is not None:
        return _validate_space_into_stage(space_dir, repo_id, results_file, stage_dir)
    with tempfile.TemporaryDirectory(prefix="hf_space_check_") as tmp_dir:
        plan = _validate_space_into_stage(space_dir, repo_id, results_file, Path(tmp_dir))
        plan.stage_dir = None
        return plan


def _validate_dataset_into_stage(dataset_dir: Path, repo_id: str, stage_root: Path) -> PublishPlan:
    plan = PublishPlan(repo_type="dataset", repo_id=repo_id, root_dir=dataset_dir, stage_dir=stage_root)
    if dataset_dir.is_symlink():
        plan.errors.append(f"symlink is forbidden for dataset directory: {dataset_dir.name}")
        return plan
    if not dataset_dir.is_dir():
        plan.errors.append(f"dataset directory does not exist: {dataset_dir}")
        return plan

    plan.errors.extend(_audit_dir_for_forbidden(dataset_dir, "dataset", allow_parquet=True))

    readme_src = dataset_dir / "README.md"
    if _has_symlink_in_relpath(dataset_dir, readme_src):
        plan.errors.append("symlink is forbidden for Dataset Card: README.md")
        return plan
    if not readme_src.is_file():
        plan.errors.append("missing required Dataset Card file: README.md")
        return plan

    staged_readme = _copy_regular_to_stage(readme_src, stage_root, "README.md")
    plan.files.append(staged_readme)
    try:
        readme_text = staged_readme.src_path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        plan.errors.append("Dataset Card README.md is not valid UTF-8 text")
        return plan

    plan.errors.extend(scan_text_for_secrets(readme_text, "README.md"))
    fm, fm_errors = parse_yaml_frontmatter(readme_text)
    plan.errors.extend(fm_errors)
    if fm is None:
        return plan
    plan.errors.extend(check_privacy_decoded(fm, path="README.md:frontmatter"))

    tags = fm.get("tags")
    if isinstance(tags, list) and any(str(t).lower() == "metadata-only" for t in tags):
        plan.errors.append("metadata-only Dataset Card is not allowed for audio dataset publication")
    ds_info = fm.get("dataset_info")
    if isinstance(ds_info, dict) and isinstance(ds_info.get("features"), list):
        has_audio = any(isinstance(f, dict) and f.get("name") == "audio" for f in ds_info["features"])
        if not has_audio:
            plan.errors.append("Dataset Card dataset_info.features is missing required 'audio' feature")

    patterns = extract_data_file_patterns(fm)
    if not patterns:
        plan.errors.append("Dataset Card YAML frontmatter missing configs/data_files shard declarations")
        return plan

    root_resolved = dataset_dir.resolve()
    selected_shards: dict[str, Path] = {}
    for pattern in patterns:
        pat_obj = Path(pattern)
        if pat_obj.is_absolute() or pattern.startswith(("/", "~")) or "\\" in pattern or ".." in pat_obj.parts:
            plan.errors.append(f"invalid Dataset Card data_files pattern: {pattern!r}")
            continue
        matches = [p for p in sorted(dataset_dir.glob(pattern)) if p.is_file() or p.is_symlink()]
        if not matches:
            plan.errors.append(f"Dataset Card data_files pattern {pattern!r} matched no Parquet shards")
            continue
        for match in matches:
            rel = match.relative_to(dataset_dir).as_posix()
            if _has_symlink_in_relpath(dataset_dir, match):
                plan.errors.append(f"symlink matched by data_files is forbidden: {rel}")
                continue
            if not match.resolve().is_relative_to(root_resolved):
                plan.errors.append(f"data_files match escapes dataset directory: {rel}")
                continue
            ext = match.suffix.lower()
            if ext == ".jsonl":
                plan.errors.append(f"metadata-only JSONL matched by data_files is forbidden: {rel}")
            elif ext != ".parquet":
                plan.errors.append(f"data_files pattern {pattern!r} matched non-Parquet file: {rel}")
            else:
                selected_shards[rel] = match

    if not selected_shards:
        plan.errors.append("no valid Parquet shards matched by Dataset Card data_files")
        return plan

    for rel_path, src_path in sorted(selected_shards.items()):
        staged_item = _copy_regular_to_stage(src_path, stage_root, rel_path)
        plan.files.append(staged_item)
        plan.errors.extend(scan_text_for_secrets(rel_path, f"filename:{rel_path}"))
        plan.errors.extend(validate_staged_parquet(staged_item.src_path, rel_path))
    return plan


def validate_dataset_staging(dataset_dir: Path, repo_id: str, *, stage_dir: Path | None = None) -> PublishPlan:
    """Stage README.md + exact card-selected Parquet shards into an explicit temp dir and validate."""
    if stage_dir is not None:
        return _validate_dataset_into_stage(dataset_dir, repo_id, stage_dir)
    with tempfile.TemporaryDirectory(prefix="hf_ds_check_") as tmp_dir:
        plan = _validate_dataset_into_stage(dataset_dir, repo_id, Path(tmp_dir))
        plan.stage_dir = None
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
        if plan.stage_dir is None or not plan.stage_dir.is_dir():
            print(f"ERROR: missing validated staging directory for {plan.repo_type} {plan.repo_id!r}", file=sys.stderr)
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

        if private:
            try:
                info = api.repo_info(repo_id=plan.repo_id, repo_type=plan.repo_type)
            except Exception as exc:  # noqa: BLE001
                print(
                    f"ERROR: ABORTING UPLOAD: unable to verify private visibility for {plan.repo_type} "
                    f"{plan.repo_id!r} ({exc}).",
                    file=sys.stderr,
                )
                return 2
            if getattr(info, "private", None) is not True:
                print(
                    f"ERROR: ABORTING UPLOAD: --private was requested, but {plan.repo_type} repo "
                    f"{plan.repo_id!r} already exists and is PUBLIC (private={getattr(info, 'private', None)!r}).",
                    file=sys.stderr,
                )
                return 2

    for plan in plans:
        assert plan.stage_dir is not None
        api.upload_folder(
            folder_path=str(plan.stage_dir),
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
    parser.add_argument("--dataset-repo", default="<hf-owner>/voice-agent-asr-bench-dataset", help="Target HF Dataset repo id.")
    parser.add_argument("--space-dir", type=Path, default=None, help="Directory containing static HF Space files.")
    parser.add_argument("--space-repo", default="<hf-owner>/voice-agent-asr-bench", help="Target HF Space repo id.")
    parser.add_argument("--results-file", type=Path, default=None, help="Optional results.json path to stage as data/results.json.")
    parser.add_argument("--private", action="store_true", help="Create target HF repo(s) as private and verify visibility before push.")
    parser.add_argument("--commit-message", default="Update voice-agent-asr-bench benchmark artifacts", help="Commit message on --push.")
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument("--dry-run", action="store_true", help="Run pre-flight checks and print manifest without network writes (default).")
    mode_group.add_argument("--push", action="store_true", help="Upload validated staging directory to Hugging Face Hub.")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if args.space_dir is None and args.dataset_dir is None:
        args.space_dir = Path("space")
    elif args.results_file is not None and args.space_dir is None:
        args.space_dir = Path("space")

    with contextlib.ExitStack() as stack:
        plans: list[PublishPlan] = []
        if args.dataset_dir is not None:
            ds_stage = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="hf_ds_stage_")))
            plans.append(validate_dataset_staging(args.dataset_dir, args.dataset_repo, stage_dir=ds_stage))
        if args.space_dir is not None:
            sp_stage = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="hf_space_stage_")))
            plans.append(validate_space_staging(args.space_dir, args.space_repo, args.results_file, stage_dir=sp_stage))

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
