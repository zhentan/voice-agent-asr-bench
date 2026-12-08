#!/usr/bin/env python3
"""Dry-run-by-default Hugging Face Hub publisher with privacy, staging, and schema pre-flight gates."""

from __future__ import annotations

import argparse, codecs, contextlib, errno, json, os, shlex, shutil, stat, sys, tempfile
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any, Callable

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from publish_gates import (  # noqa: E402
    ALLOWED_ENGINES, PARTIAL_VALIDATION_NOTICE, PRIVACY_PATTERNS, PYARROW_REQUIRED_ERROR,
    check_privacy_decoded, extract_data_file_patterns, inspect_staged_parquet, match_privacy_rules,
    parse_yaml_frontmatter, redact_external_error, reject_non_finite,
    rewrite_and_verify_dataset_card, scan_text_for_secrets, validate_results_schema,
)

SPACE_ALLOWLIST: tuple[str, ...] = (
    "README.md", "index.html", "styles.css", "app.js", "pareto.js", "diff.js", "data/results.json",
)
FORBIDDEN_AUDIO_EXTS = frozenset({".wav", ".ogg", ".flac", ".mp3", ".opus", ".pcm", ".m4a", ".aac"})
AUDIO_OR_PARQUET_MAGIC: tuple[bytes, ...] = (b"RIFF", b"OggS", b"fLaC", b"ID3", b"PAR1")
IGNORED_DIRS = frozenset({".git", "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache", ".venv"})
IGNORED_FILES = frozenset({".DS_Store", "Thumbs.db"})
REQUIRED_SPACE_FRONTMATTER = ("title", "emoji", "colorFrom", "colorTo", "sdk", "app_file", "pinned", "license")

_O_CLOEXEC = getattr(os, "O_CLOEXEC", 0)
_O_NONBLOCK = getattr(os, "O_NONBLOCK", 0)
_DIR_OPEN_FLAGS = getattr(os, "O_PATH", os.O_RDONLY) | os.O_DIRECTORY | os.O_NOFOLLOW | _O_CLOEXEC
_LEAF_OPEN_FLAGS = os.O_RDONLY | os.O_NOFOLLOW | _O_NONBLOCK | _O_CLOEXEC

__all__ = [
    "ALLOWED_ENGINES", "PRIVACY_PATTERNS", "SPACE_ALLOWLIST", "StagedFile", "PublishPlan",
    "check_privacy_decoded", "parse_yaml_frontmatter", "scan_text_for_secrets",
    "validate_results_schema", "validate_space_staging", "validate_dataset_staging", "main",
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
    partial_validation: bool = False

    @property
    def total_bytes(self) -> int:
        return sum(f.size_bytes for f in self.files)


class _StageOpenError(Exception):
    def __init__(self, kind: str) -> None:
        self.kind = kind


def _is_symlink_open_err(exc: OSError, name: str, dir_fd: int | None = None) -> bool:
    if exc.errno == errno.ELOOP:
        return True
    if exc.errno == errno.ENOTDIR:
        try:
            st = os.lstat(name, dir_fd=dir_fd) if dir_fd is not None else os.lstat(name)
            return stat.S_ISLNK(st.st_mode)
        except OSError:
            return False
    return False


def _open_root_dir(root_dir: Path, repo_type: str) -> tuple[int | None, str | None]:
    raw_path = os.fspath(root_dir)
    try:
        return os.open(raw_path, _DIR_OPEN_FLAGS), None
    except OSError as exc:
        if _is_symlink_open_err(exc, raw_path):
            return None, f"symlink is forbidden for {repo_type} directory"
        if exc.errno == errno.ENOENT:
            return None, f"{repo_type} directory does not exist"
        if exc.errno == errno.ENOTDIR:
            return None, f"{repo_type} path is not a directory"
        return None, f"failed to open {repo_type} directory ({errno.errorcode.get(exc.errno, exc.errno)})"


def _open_regular_leaf(name: str, *, dir_fd: int | None = None) -> int:
    try:
        fd = os.open(name, _LEAF_OPEN_FLAGS, dir_fd=dir_fd) if dir_fd is not None else os.open(name, _LEAF_OPEN_FLAGS)
    except OSError as exc:
        kind = "symlink" if exc.errno == errno.ELOOP else ("missing" if exc.errno == errno.ENOENT else "not_regular")
        raise _StageOpenError(kind) from exc
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            os.close(fd)
            raise _StageOpenError("not_regular")
    except OSError as exc:
        os.close(fd)
        raise _StageOpenError("not_regular") from exc
    return fd


def _open_regular_from_root(root_fd: int, rel_path: str) -> int:
    if "\\" in rel_path:
        raise _StageOpenError("invalid")
    parts = PurePosixPath(rel_path).parts
    if not parts or any(part in ("", ".", "..", "/") for part in parts):
        raise _StageOpenError("invalid")

    cur_fd = root_fd
    opened_dirs: list[int] = []
    try:
        for part in parts[:-1]:
            try:
                next_fd = os.open(part, _DIR_OPEN_FLAGS, dir_fd=cur_fd)
            except OSError as exc:
                kind = "symlink" if _is_symlink_open_err(exc, part, cur_fd) else ("missing" if exc.errno == errno.ENOENT else "not_regular")
                raise _StageOpenError(kind) from exc
            opened_dirs.append(next_fd)
            cur_fd = next_fd
        return _open_regular_leaf(parts[-1], dir_fd=cur_fd)
    finally:
        for fd in reversed(opened_dirs):
            os.close(fd)


def _copy_fd_to_stage(leaf_fd: int, stage_root: Path, rel_path: str) -> StagedFile:
    with os.fdopen(leaf_fd, "rb") as src_fh:
        dest = stage_root / rel_path
        dest.parent.mkdir(parents=True, exist_ok=True)
        with dest.open("wb") as dst_fh:
            shutil.copyfileobj(src_fh, dst_fh)
            size_bytes = dst_fh.tell()
    return StagedFile(rel_path=rel_path, src_path=dest, size_bytes=size_bytes)


def _format_open_error(kind: str, subject: str, missing_prefix: str) -> str:
    if kind == "symlink":
        return f"symlink is forbidden for {subject}"
    return f"{missing_prefix}: {subject}" if kind == "missing" else f"{subject} is not a regular file"


def _starts_with_binary_magic(raw: bytes) -> bool:
    return any(raw.startswith(sig) for sig in AUDIO_OR_PARQUET_MAGIC)


def _check_text_file_content(fpath: Path) -> str | None:
    try:
        fd = _open_regular_leaf(os.fspath(fpath))
    except _StageOpenError as exc:
        return "binary" if exc.kind == "not_regular" else None
    decoder = codecs.getincrementaldecoder("utf-8")()
    with os.fdopen(fd, "rb") as fh:
        first = fh.read(65536)
        if _starts_with_binary_magic(first):
            return "audio_or_parquet"
        try:
            decoder.decode(first, final=len(first) < 65536)
            while len(first) == 65536:
                chunk = fh.read(65536)
                decoder.decode(chunk, final=not chunk)
                if not chunk:
                    break
        except UnicodeDecodeError:
            return "binary"
    return None


def _audit_dir_for_forbidden(root_dir: Path, repo_type: str, *, allow_parquet: bool) -> list[str]:
    errors: list[str] = []
    entry_idx = 0
    for dirpath, dirnames, filenames in os.walk(root_dir, followlinks=False):
        dp = Path(dirpath)
        kept_dirs: list[str] = []
        for dname in sorted(dirnames):
            entry_idx += 1
            dpath = dp / dname
            rel = dpath.relative_to(root_dir).as_posix()
            label = f"{repo_type} entry #{entry_idx}" if match_privacy_rules(rel) else rel
            if dpath.is_symlink():
                errors.append(f"symlink is forbidden in {repo_type} directory: {label}")
            elif dname not in IGNORED_DIRS:
                kept_dirs.append(dname)
        dirnames[:] = kept_dirs

        for fname in sorted(filenames):
            entry_idx += 1
            fpath = dp / fname
            rel = fpath.relative_to(root_dir).as_posix()
            label = f"{repo_type} entry #{entry_idx}" if match_privacy_rules(rel) else rel
            if fpath.is_symlink():
                errors.append(f"symlink is forbidden in {repo_type} directory: {label}")
            elif fname in IGNORED_FILES:
                continue
            elif fpath.suffix.lower() in FORBIDDEN_AUDIO_EXTS:
                errors.append(f"forbidden raw audio file in {repo_type} directory: {label}")
            elif not allow_parquet and fpath.suffix.lower() == ".parquet":
                errors.append(f"forbidden parquet file in {repo_type} directory: {label}")
            elif not allow_parquet:
                issue = _check_text_file_content(fpath)
                if issue:
                    kind = "binary or audio" if issue == "audio_or_parquet" else "binary"
                    errors.append(f"unexpected {kind} file in {repo_type} directory: {label}")
    return errors


def _validate_space_into_stage(
    space_dir: Path, repo_id: str, results_file: Path | None, stage_root: Path
) -> PublishPlan:
    plan = PublishPlan(repo_type="space", repo_id=repo_id, root_dir=space_dir, stage_dir=stage_root)
    root_fd, root_err = _open_root_dir(space_dir, "space")
    if root_err or root_fd is None:
        plan.errors.append(root_err or "failed to open space directory")
        return plan

    try:
        plan.errors.extend(_audit_dir_for_forbidden(space_dir, "space", allow_parquet=False))
        staged: list[StagedFile] = []
        for rel_path in SPACE_ALLOWLIST:
            use_override = rel_path == "data/results.json" and results_file is not None
            try:
                leaf_fd = _open_regular_leaf(os.fspath(results_file)) if use_override else _open_regular_from_root(root_fd, rel_path)
            except _StageOpenError as exc:
                if use_override:
                    plan.errors.append(_format_open_error(exc.kind, "--results-file", "results file does not exist"))
                else:
                    plan.errors.append(_format_open_error(exc.kind, rel_path, "missing required Space file"))
                continue
            staged.append(_copy_fd_to_stage(leaf_fd, stage_root, rel_path))
    finally:
        os.close(root_fd)

    plan.files = staged
    for file_idx, item in enumerate(staged, start=1):
        plan.errors.extend(f"privacy gate [{r}] in space file #{file_idx} filename" for r in match_privacy_rules(item.rel_path))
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
                        plan.errors.append(f"space/README.md frontmatter missing required field '{key}'")
                if fm.get("sdk") != "static":
                    plan.errors.append("space/README.md frontmatter sdk must be 'static'")
                if fm.get("app_file") != "index.html":
                    plan.errors.append("space/README.md frontmatter field 'app_file' must be 'index.html'")
                if "pinned" in fm and not isinstance(fm["pinned"], bool):
                    plan.errors.append("space/README.md frontmatter field 'pinned' must be a boolean")
                plan.errors.extend(check_privacy_decoded(fm, path="README.md:frontmatter"))
            plan.errors.extend(scan_text_for_secrets(content, item.rel_path))
        elif item.rel_path == "data/results.json":
            try:
                results_obj = json.loads(content, parse_constant=reject_non_finite)
            except json.JSONDecodeError as exc:
                plan.errors.append(f"failed to parse results JSON (line {exc.lineno}, col {exc.colno})")
            except ValueError as exc:
                plan.errors.append(f"failed to parse results JSON ({redact_external_error(str(exc))})")
            else:
                plan.errors.extend(validate_results_schema(results_obj))
        else:
            plan.errors.extend(scan_text_for_secrets(content, item.rel_path))
    return plan


def _run_with_stage_dir(prefix: str, stage_dir: Path | None, runner: Callable[[Path], PublishPlan]) -> PublishPlan:
    if stage_dir is not None:
        return runner(stage_dir)
    with tempfile.TemporaryDirectory(prefix=prefix) as tmp_dir:
        plan = runner(Path(tmp_dir))
        plan.stage_dir = None
        return plan


def validate_space_staging(
    space_dir: Path, repo_id: str, results_file: Path | None = None, *, stage_dir: Path | None = None
) -> PublishPlan:
    return _run_with_stage_dir("hf_space_check_", stage_dir, lambda s: _validate_space_into_stage(space_dir, repo_id, results_file, s))


def _resolve_dataset_patterns(
    dataset_dir: Path, patterns: list[str], plan: PublishPlan
) -> tuple[set[str], dict[str, list[str]], bool]:
    root_resolved = dataset_dir.resolve()
    selected: set[str] = set()
    resolved_map: dict[str, list[str]] = {}
    failed = False
    for pat_idx, pattern in enumerate(patterns, start=1):
        pat_obj = Path(pattern)
        if pat_obj.is_absolute() or pattern.startswith(("/", "~")) or "\\" in pattern or ".." in pat_obj.parts:
            plan.errors.append(f"invalid Dataset Card data_files entry #{pat_idx} (unsafe path pattern)")
            failed = True
            continue
        matches = [p for p in sorted(dataset_dir.glob(pattern)) if p.is_file() or p.is_symlink()]
        if not matches:
            plan.errors.append(f"Dataset Card data_files entry #{pat_idx} matched no Parquet shards")
            failed = True
            continue
        matched_for_pat: list[str] = []
        for match in matches:
            rel = match.relative_to(dataset_dir).as_posix()
            if match.is_symlink():
                plan.errors.append(f"symlink matched by data_files entry #{pat_idx} is forbidden")
                failed = True
            elif not match.resolve().is_relative_to(root_resolved):
                plan.errors.append(f"data_files entry #{pat_idx} match escapes dataset directory")
                failed = True
            elif match.suffix.lower() == ".jsonl":
                plan.errors.append(f"metadata-only JSONL matched by data_files entry #{pat_idx} is forbidden")
                failed = True
            elif match.suffix.lower() != ".parquet":
                plan.errors.append(f"Dataset Card data_files entry #{pat_idx} matched non-Parquet file")
                failed = True
            else:
                selected.add(rel)
                matched_for_pat.append(rel)
        if matched_for_pat:
            resolved_map[pattern] = sorted(dict.fromkeys(matched_for_pat))
    return selected, resolved_map, failed


def _validate_dataset_into_stage(
    dataset_dir: Path, repo_id: str, stage_root: Path, *, require_deep: bool = False
) -> PublishPlan:
    plan = PublishPlan(repo_type="dataset", repo_id=repo_id, root_dir=dataset_dir, stage_dir=stage_root)
    root_fd, root_err = _open_root_dir(dataset_dir, "dataset")
    if root_err or root_fd is None:
        plan.errors.append(root_err or "failed to open dataset directory")
        return plan

    try:
        plan.errors.extend(_audit_dir_for_forbidden(dataset_dir, "dataset", allow_parquet=True))
        try:
            readme_fd = _open_regular_from_root(root_fd, "README.md")
        except _StageOpenError as exc:
            plan.errors.append(_format_open_error(exc.kind, "Dataset Card: README.md", "missing required"))
            return plan

        staged_readme = _copy_fd_to_stage(readme_fd, stage_root, "README.md")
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
            if not any(isinstance(f, dict) and f.get("name") == "audio" for f in ds_info["features"]):
                plan.errors.append("Dataset Card dataset_info.features is missing required 'audio' feature")

        patterns = extract_data_file_patterns(fm)
        if not patterns:
            plan.errors.append("Dataset Card YAML frontmatter missing configs/data_files shard declarations")
            return plan

        selected_shards, resolved_map, pattern_failed = _resolve_dataset_patterns(dataset_dir, patterns, plan)
        if not selected_shards:
            plan.errors.append("no valid Parquet shards matched by Dataset Card data_files")
            return plan

        staged_rels: set[str] = set()
        for shard_idx, rel_path in enumerate(sorted(selected_shards), start=1):
            shard_label = f"dataset shard #{shard_idx}"
            try:
                leaf_fd = _open_regular_from_root(root_fd, rel_path)
            except _StageOpenError as exc:
                plan.errors.append(_format_open_error(exc.kind, shard_label, "missing Parquet"))
                continue
            staged_item = _copy_fd_to_stage(leaf_fd, stage_root, rel_path)
            plan.files.append(staged_item)
            staged_rels.add(rel_path)
            plan.errors.extend(f"privacy gate [{r}] in {shard_label} filename" for r in match_privacy_rules(rel_path))
            pq_errors, deep_ok = inspect_staged_parquet(staged_item.src_path, shard_label, require_deep=require_deep)
            plan.errors.extend(pq_errors)
            if not deep_ok and not require_deep:
                plan.partial_validation = True

        if not pattern_failed and not plan.errors and staged_rels == selected_shards:
            new_size, rw_errors = rewrite_and_verify_dataset_card(
                staged_readme.src_path, readme_text, fm, resolved_map, staged_rels
            )
            if new_size is not None:
                staged_readme.size_bytes = new_size
            plan.errors.extend(rw_errors)
    finally:
        os.close(root_fd)
    return plan


def validate_dataset_staging(
    dataset_dir: Path, repo_id: str, *, stage_dir: Path | None = None, require_deep: bool = False
) -> PublishPlan:
    return _run_with_stage_dir("hf_ds_check_", stage_dir, lambda s: _validate_dataset_into_stage(dataset_dir, repo_id, s, require_deep=require_deep))


def _format_bytes(num_bytes: int) -> str:
    if num_bytes < 1024:
        return f"{num_bytes} B"
    unit, denom = ("KiB", 1024) if num_bytes < 1024 * 1024 else ("MiB", 1024 * 1024)
    return f"{num_bytes / denom:.2f} {unit} ({num_bytes} B)"


def _build_push_command(args: argparse.Namespace) -> str:
    cmd = ["uv", "run", "python", "scripts/publish_hf.py"]
    for flag, val in (
        ("--dataset-dir", args.dataset_dir), ("--dataset-repo", args.dataset_repo if args.dataset_dir else None),
        ("--space-dir", args.space_dir), ("--space-repo", args.space_repo if args.space_dir else None),
        ("--results-file", args.results_file), ("--commit-message", args.commit_message),
    ):
        if val:
            cmd.extend([flag, str(val)])
    if args.private:
        cmd.append("--private")
    return shlex.join([*cmd, "--push"])


def _print_dry_run_summary(plans: list[PublishPlan], args: argparse.Namespace) -> None:
    print("MODE: DRY-RUN (no network writes performed)")
    gate_status = PARTIAL_VALIDATION_NOTICE if any(p.partial_validation for p in plans) else "PASSED"
    print(f"PRE-FLIGHT PRIVACY & INTEGRITY GATE: {gate_status}")
    grand_total = sum(plan.total_bytes for plan in plans)
    for plan in plans:
        print(f"\nTarget [{plan.repo_type}]: {plan.repo_id}")
        print(f"Files ({len(plan.files)} total, {_format_bytes(plan.total_bytes)}):")
        for item in plan.files:
            print(f"  - {item.rel_path} ({item.size_bytes} B)")
    print(f"\nTotal staged payload: {_format_bytes(grand_total)}\nNext step after 'hf auth login':\n  {_build_push_command(args)}")


def _push_error(msg: str) -> int:
    print(f"ERROR: {msg}", file=sys.stderr)
    return 2


def _execute_push(plans: list[PublishPlan], private: bool, commit_message: str) -> int:
    for plan in plans:
        if plan.repo_type == "dataset" and plan.partial_validation:
            return _push_error(PYARROW_REQUIRED_ERROR)
        if not plan.repo_id or "<" in plan.repo_id or ">" in plan.repo_id or "/" not in plan.repo_id:
            return _push_error(f"invalid {plan.repo_type} repo id for --push (expected '<owner>/<repo-name>')")
        if plan.stage_dir is None or not plan.stage_dir.is_dir():
            return _push_error(f"missing validated staging directory for {plan.repo_type}")

    try:
        from huggingface_hub import HfApi  # type: ignore[import-not-found]
    except ImportError:
        return _push_error("huggingface_hub is not installed. Install with 'uv sync --extra publish' or 'uv pip install huggingface_hub' before running with --push.")

    api = HfApi()
    try:
        user_info = api.whoami()
    except Exception as exc:  # noqa: BLE001
        return _push_error(f"Not authenticated with Hugging Face Hub ({redact_external_error(str(exc))}). Run 'hf auth login' first.")

    print(f"Authenticated as: {user_info.get('name', 'unknown')}")
    for plan in plans:
        create_kwargs: dict[str, Any] = {"repo_id": plan.repo_id, "repo_type": plan.repo_type, "exist_ok": True, "private": private}
        if plan.repo_type == "space":
            create_kwargs["space_sdk"] = "static"
        api.create_repo(**create_kwargs)
        if private:
            try:
                info = api.repo_info(repo_id=plan.repo_id, repo_type=plan.repo_type)
            except Exception as exc:  # noqa: BLE001
                return _push_error(f"ABORTING UPLOAD: unable to verify private visibility for {plan.repo_type} ({redact_external_error(str(exc))}).")
            if getattr(info, "private", None) is not True:
                return _push_error(f"ABORTING UPLOAD: --private was requested, but {plan.repo_type} repo already exists and is PUBLIC (private={getattr(info, 'private', None)!r}).")

    for plan in plans:
        assert plan.stage_dir is not None
        api.upload_folder(folder_path=str(plan.stage_dir), repo_id=plan.repo_id, repo_type=plan.repo_type, commit_message=commit_message)
        print(f"Pushed {plan.repo_type} ({len(plan.files)} files, {_format_bytes(plan.total_bytes)}) -> {plan.repo_id}")
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Validate and publish voice-agent-asr-bench Dataset and/or Static Space to Hugging Face Hub (dry-run by default).")
    parser.add_argument("--dataset-dir", type=Path, default=None, help="Directory containing packaged HF Dataset files.")
    parser.add_argument("--dataset-repo", default="<hf-owner>/voice-agent-asr-bench-dataset", help="Target HF Dataset repo id.")
    parser.add_argument("--space-dir", type=Path, default=None, help="Directory containing static HF Space files.")
    parser.add_argument("--space-repo", default="<hf-owner>/voice-agent-asr-bench", help="Target HF Space repo id.")
    parser.add_argument("--results-file", type=Path, default=None, help="Optional results.json path to stage as data/results.json.")
    parser.add_argument("--private", action="store_true", help="Create target HF repo(s) as private and verify visibility before push.")
    parser.add_argument("--commit-message", default="Update voice-agent-asr-bench benchmark artifacts", help="Commit message on --push.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="Run pre-flight checks and print manifest without network writes (default).")
    mode.add_argument("--push", action="store_true", help="Upload validated staging directory to Hugging Face Hub.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.space_dir is None and (args.dataset_dir is None or args.results_file is not None):
        args.space_dir = Path("space")

    with contextlib.ExitStack() as stack:
        plans: list[PublishPlan] = []
        if args.dataset_dir is not None:
            ds_stage = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="hf_ds_stage_")))
            plans.append(validate_dataset_staging(args.dataset_dir, args.dataset_repo, stage_dir=ds_stage, require_deep=bool(args.push)))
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
