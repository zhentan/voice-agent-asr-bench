#!/usr/bin/env python3
"""Weekly Hugging Face ASR Release Radar for voice-agent-asr-bench.

Checks two things against the live Hugging Face Hub API (no GPU required):
1. Tracked models in models.yaml whose HF repo was modified after evaluated_at in results.json
   (or enabled models not yet present with status == "ok").
2. Newly created or trending open EN/ZH speech-to-text models that likely fit a 24 GiB GPU.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable

import yaml

HF_API_BASE = "https://huggingface.co/api/models"
USER_AGENT = "voice-agent-asr-bench-radar/0.1"

WATCHED_ORGS: tuple[str, ...] = (
    "Qwen", "CohereLabs", "nvidia", "zai-org", "FunAudioLLM",
    "mistralai", "FireRedTeam", "openai", "kyutai", "moonshine-ai", "StepFun",
)
WATCHED_ORGS_LOWER = frozenset(o.lower() for o in WATCHED_ORGS)

EXPAND_FIELDS: tuple[str, ...] = (
    "lastModified", "createdAt", "likes", "downloads", "trendingScore",
    "tags", "safetensors", "gated", "pipeline_tag", "sha",
)

NON_ASR_TAGS = frozenset({
    "speaker-diarization", "pyannote-audio", "pyannote-audio-pipeline",
    "voice-activity-detection", "audio-classification", "emotion-recognition",
    "language-identification", "text-to-speech", "text-to-audio", "vocoder",
    "speech-enhancement", "audio-to-audio", "source-separation", "forced-aligner",
})

NON_ASR_ID_PATTERNS = (
    "diarization", "pyannote", "vad", "forcedaligner", "forced-aligner",
    "tts", "vocoder", "codec", "tokenizer", "embed", "rerank",
)

NON_CUDA_REPACK_PATTERNS = (
    "gguf", "mlx", "coreml", "openvino", "tflite", "rkllm", "rknn", "axera",
)

AUDIO_LLM_ID_HINTS = (
    "asr", "transcribe", "whisper", "parakeet", "voxtral", "sensevoice",
    "firered", "moonshine", "stt", "speech", "audio", "omni",
)

ISO_LANG_RE = re.compile(r"^[a-z]{2,3}$")
TARGET_LANGS = frozenset({"en", "zh", "multilingual"})
NON_LANG_2_3_TAGS = frozenset({
    "asr", "stt", "tts", "vad", "ctc", "rnnt", "tdt", "llm", "vlm",
    "gpu", "cpu", "fp8", "fp16", "int4", "int8", "bf16", "mlx", "onnx",
    "jax", "tf", "pt", "vllm", "sglang", "nemo", "espnet", "kaldi",
})

FetchFn = Callable[[str], Any]


@dataclass(frozen=True)
class TrackedUpdate:
    model_id: str
    display_name: str
    hf_repo: str
    reason: str  # "weights_updated" | "not_benchmarked"
    evaluated_at: str | None
    hf_last_modified: str | None
    hf_sha: str | None


@dataclass(frozen=True)
class CandidateModel:
    hf_repo: str
    pipeline_tag: str
    watched_org: bool
    likes: int
    downloads: int
    trending_score: float
    created_at: str | None
    last_modified: str | None
    params_total: int | None
    vram_fit: str
    suggested_engine: str
    languages: list[str]
    gated: bool
    license_tag: str | None


def parse_iso_utc(raw: str | None) -> datetime | None:
    if not raw or not isinstance(raw, str):
        return None
    text = raw.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)


def default_fetch_json(url: str, *, token: str | None = None, timeout: float = 20.0) -> Any:
    headers = {"User-Agent": USER_AGENT, "Accept": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _build_list_url(params: list[tuple[str, str]]) -> str:
    full_params = [*params, *[("expand[]", field) for field in EXPAND_FIELDS]]
    return f"{HF_API_BASE}?{urllib.parse.urlencode(full_params)}"


def load_models_catalog(path: Path) -> list[dict[str, Any]]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    models = raw.get("models")
    if not isinstance(models, list):
        raise ValueError(f"{path}: expected top-level 'models' list")
    return [m for m in models if isinstance(m, dict)]


def load_results_map(path: Path | None) -> dict[str, dict[str, Any]]:
    if path is None or not path.is_file():
        return {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    out: dict[str, dict[str, Any]] = {}
    for entry in raw.get("models", []):
        if isinstance(entry, dict) and entry.get("model_id"):
            out[str(entry["model_id"])] = entry
    return out


def load_ignore_list(path: Path | None) -> set[str]:
    if path is None or not path.is_file():
        return set()
    ignored: set[str] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        cleaned = line.split("#", 1)[0].strip().lower()
        if cleaned:
            ignored.add(cleaned)
    return ignored


def extract_languages(tags: list[str]) -> list[str]:
    langs: list[str] = []
    for raw_tag in tags:
        tag = str(raw_tag).strip().lower()
        if tag == "multilingual":
            langs.append("multilingual")
        elif tag.startswith("language:"):
            code = tag.split(":", 1)[1].strip()
            if code:
                langs.append(code)
        elif ISO_LANG_RE.match(tag) and tag not in NON_LANG_2_3_TAGS:
            langs.append(tag)
    return sorted(dict.fromkeys(langs))


def extract_license(tags: list[str]) -> str | None:
    for raw_tag in tags:
        tag = str(raw_tag).strip()
        if tag.lower().startswith("license:"):
            return tag.split(":", 1)[1]
    return None


def format_languages(langs: list[str]) -> str:
    if not langs:
        return "untagged"
    priority = [code for code in ("en", "zh", "multilingual") if code in langs]
    others = [code for code in langs if code not in priority]
    shown = priority[:3] if priority else others[:3]
    if len(shown) < 3:
        shown.extend(others[: 3 - len(shown)])
    remaining = len(langs) - len(shown)
    return ", ".join(shown) + (f" (+{remaining})" if remaining > 0 else "")


def format_params(params_total: int | None) -> str:
    if not params_total or params_total <= 0:
        return "—"
    if params_total >= 1_000_000_000:
        return f"{params_total / 1_000_000_000:.2f}B"
    if params_total >= 1_000_000:
        return f"{params_total / 1_000_000:.0f}M"
    return str(params_total)


def estimate_vram_fit(params_total: int | None) -> str:
    if not params_total or params_total <= 0:
        return "Unknown"
    billions = params_total / 1_000_000_000
    if billions <= 9.0:
        return "Fits 24 GiB (bf16)"
    if billions <= 16.0:
        return "Tight / 8-bit"
    return ">24 GiB (quantized)"


def suggest_engine(repo_id: str, tags: list[str]) -> str:
    lower_id = repo_id.lower()
    lower_tags = {str(t).lower() for t in tags}
    if "onnx" in lower_tags or "onnx" in lower_id or "parakeet" in lower_id:
        return "onnx-asr"
    if "ctranslate2" in lower_tags or "faster-whisper" in lower_id:
        return "faster-whisper"
    if "vllm" in lower_id or "vllm" in lower_tags or any(k in lower_id for k in ("qwen3-asr", "glm-asr", "voxtral")):
        return "vllm"
    return "transformers"


def is_candidate_relevant(
    model: dict[str, Any],
    *,
    tracked_repos: set[str],
    ignored_repos: set[str],
    now: datetime,
    lookback_days: int,
    min_likes: int,
) -> CandidateModel | None:
    repo_id = str(model.get("id") or "").strip()
    if not repo_id or "/" not in repo_id:
        return None
    repo_lower = repo_id.lower()
    if repo_lower in tracked_repos or repo_lower in ignored_repos:
        return None

    owner, name = repo_lower.split("/", 1)
    watched_org = owner in WATCHED_ORGS_LOWER
    pipeline_tag = str(model.get("pipeline_tag") or "").strip().lower()
    tags = [str(t) for t in (model.get("tags") or [])]
    tags_lower = {t.lower() for t in tags}

    if tags_lower & NON_ASR_TAGS:
        return None
    if any(pat in name for pat in NON_ASR_ID_PATTERNS):
        return None
    if not watched_org and (
        any(pat in repo_lower for pat in NON_CUDA_REPACK_PATTERNS)
        or bool(tags_lower & {"gguf", "mlx", "coreml", "openvino"})
    ):
        return None

    if pipeline_tag == "audio-text-to-text":
        if not any(hint in name for hint in AUDIO_LLM_ID_HINTS):
            return None
    elif pipeline_tag not in ("automatic-speech-recognition", ""):
        return None

    languages = extract_languages(tags)
    if languages and not (set(languages) & TARGET_LANGS):
        return None

    likes = int(model.get("likes") or 0)
    downloads = int(model.get("downloads") or 0)
    trending_score = float(model.get("trendingScore") or 0.0)

    min_org_likes = 5 if watched_org else min_likes
    if likes < min_org_likes and trending_score < (10.0 if not watched_org else 5.0):
        return None

    created_dt = parse_iso_utc(model.get("createdAt"))
    modified_dt = parse_iso_utc(model.get("lastModified"))
    latest_dt = modified_dt or created_dt
    cutoff = now - timedelta(days=lookback_days)
    recent = latest_dt is not None and latest_dt >= cutoff
    hot_recent = trending_score >= 20.0 and created_dt is not None and created_dt >= (now - timedelta(days=180))
    if not recent and not hot_recent:
        return None

    safetensors = model.get("safetensors")
    params_total = int(safetensors["total"]) if isinstance(safetensors, dict) and safetensors.get("total") else None

    return CandidateModel(
        hf_repo=repo_id,
        pipeline_tag=pipeline_tag or "automatic-speech-recognition",
        watched_org=watched_org,
        likes=likes,
        downloads=downloads,
        trending_score=round(trending_score, 1),
        created_at=model.get("createdAt"),
        last_modified=model.get("lastModified"),
        params_total=params_total,
        vram_fit=estimate_vram_fit(params_total),
        suggested_engine=suggest_engine(repo_id, tags),
        languages=languages,
        gated=bool(model.get("gated")),
        license_tag=extract_license(tags),
    )


def check_tracked_models(
    catalog: list[dict[str, Any]],
    results_map: dict[str, dict[str, Any]],
    fetch_json: FetchFn,
) -> tuple[list[TrackedUpdate], list[str]]:
    updates: list[TrackedUpdate] = []
    errors: list[str] = []
    repo_cache: dict[str, dict[str, Any] | None] = {}

    for entry in catalog:
        model_id = str(entry.get("model_id") or "")
        display_name = str(entry.get("display_name") or model_id)
        hf_repo = str(entry.get("hf_repo") or "").strip()
        enabled = bool(entry.get("enabled", True))
        if not model_id or not hf_repo:
            continue

        result = results_map.get(model_id)
        evaluated_at = result.get("evaluated_at") if isinstance(result, dict) and result.get("status") == "ok" else None
        if not evaluated_at and not enabled:
            continue

        if hf_repo not in repo_cache:
            try:
                repo_cache[hf_repo] = fetch_json(f"{HF_API_BASE}/{urllib.parse.quote(hf_repo, safe='/')}")
            except Exception as exc:  # noqa: BLE001
                repo_cache[hf_repo] = None
                errors.append(f"Failed to query tracked repo {hf_repo}: {type(exc).__name__}: {exc}")

        meta = repo_cache[hf_repo]
        hf_mod = meta.get("lastModified") if isinstance(meta, dict) else None
        hf_sha = meta.get("sha") if isinstance(meta, dict) else None

        if not evaluated_at:
            updates.append(
                TrackedUpdate(
                    model_id=model_id,
                    display_name=display_name,
                    hf_repo=hf_repo,
                    reason="not_benchmarked",
                    evaluated_at=None,
                    hf_last_modified=hf_mod,
                    hf_sha=hf_sha,
                )
            )
            continue

        eval_dt = parse_iso_utc(evaluated_at)
        mod_dt = parse_iso_utc(hf_mod)
        if eval_dt is not None and mod_dt is not None and mod_dt > eval_dt:
            updates.append(
                TrackedUpdate(
                    model_id=model_id,
                    display_name=display_name,
                    hf_repo=hf_repo,
                    reason="weights_updated",
                    evaluated_at=evaluated_at,
                    hf_last_modified=hf_mod,
                    hf_sha=hf_sha,
                )
            )
    return updates, errors


def discover_candidates(
    catalog: list[dict[str, Any]],
    ignored_repos: set[str],
    fetch_json: FetchFn,
    *,
    now: datetime,
    lookback_days: int,
    min_likes: int,
    max_candidates: int,
) -> tuple[list[CandidateModel], list[str]]:
    tracked_repos = {str(m.get("hf_repo") or "").strip().lower() for m in catalog if m.get("hf_repo")}
    queries: list[tuple[str, list[tuple[str, str]]]] = [
        ("asr-trending", [("pipeline_tag", "automatic-speech-recognition"), ("sort", "trendingScore"), ("direction", "-1"), ("limit", "50")]),
        ("asr-recent", [("pipeline_tag", "automatic-speech-recognition"), ("sort", "lastModified"), ("direction", "-1"), ("limit", "50")]),
        ("audio-llm-trending", [("pipeline_tag", "audio-text-to-text"), ("sort", "trendingScore"), ("direction", "-1"), ("limit", "30")]),
    ]
    for org in WATCHED_ORGS:
        queries.append(
            (f"org-{org}", [("author", org), ("pipeline_tag", "automatic-speech-recognition"), ("sort", "lastModified"), ("direction", "-1"), ("limit", "10")])
        )

    raw_by_id: dict[str, dict[str, Any]] = {}
    errors: list[str] = []
    for label, params in queries:
        try:
            items = fetch_json(_build_list_url(params))
        except Exception as exc:  # noqa: BLE001
            errors.append(f"Query {label} failed: {type(exc).__name__}: {exc}")
            continue
        if not isinstance(items, list):
            continue
        for item in items:
            if not isinstance(item, dict) or not item.get("id"):
                continue
            key = str(item["id"]).lower()
            if key not in raw_by_id:
                raw_by_id[key] = item

    candidates: list[CandidateModel] = []
    for item in raw_by_id.values():
        cand = is_candidate_relevant(
            item,
            tracked_repos=tracked_repos,
            ignored_repos=ignored_repos,
            now=now,
            lookback_days=lookback_days,
            min_likes=min_likes,
        )
        if cand is not None:
            candidates.append(cand)

    candidates.sort(
        key=lambda c: (
            1 if c.watched_org else 0,
            c.trending_score,
            c.likes,
            c.last_modified or c.created_at or "",
        ),
        reverse=True,
    )
    return candidates[:max_candidates], errors


def compute_fingerprint(tracked: list[TrackedUpdate], candidates: list[CandidateModel]) -> str:
    payload = {
        "tracked": sorted((t.model_id, t.reason, t.hf_sha or t.hf_last_modified or "") for t in tracked),
        "candidates": sorted(c.hf_repo.lower() for c in candidates),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def render_markdown(
    tracked: list[TrackedUpdate],
    candidates: list[CandidateModel],
    errors: list[str],
    *,
    now: datetime,
    lookback_days: int,
    fingerprint: str,
) -> str:
    date_str = now.strftime("%Y-%m-%d")
    lines = [
        f"<!-- radar-fingerprint: {fingerprint} -->",
        f"# Weekly ASR Release Radar ({date_str})",
        "",
        f"Automated scan of Hugging Face Hub (`lookback={lookback_days}d`) against `models.yaml` and `results/results.json`.",
        "",
    ]

    lines.append("## 1. Tracked Models Needing Attention")
    lines.append("")
    if tracked:
        lines.extend([
            "| Model | HF Repo | Reason | Evaluated At | HF Last Modified | SHA |",
            "| --- | --- | --- | --- | --- | --- |",
        ])
        for item in tracked:
            sha_short = f"`{item.hf_sha[:8]}`" if item.hf_sha else "—"
            eval_str = (item.evaluated_at or "—")[:10]
            mod_str = (item.hf_last_modified or "—")[:10]
            reason_label = "Weights updated" if item.reason == "weights_updated" else "Not yet benchmarked"
            lines.append(
                f"| `{item.model_id}` ({item.display_name}) | [{item.hf_repo}](https://huggingface.co/{item.hf_repo}) | "
                f"{reason_label} | {eval_str} | {mod_str} | {sha_short} |"
            )
    else:
        lines.append("All enabled models in `models.yaml` are up to date with their latest Hugging Face Hub commits.")
    lines.append("")

    lines.append("## 2. New / Trending EN & ZH ASR Candidates")
    lines.append("")
    if candidates:
        lines.extend([
            "| Model | Params | 24 GiB Fit | Engine Hint | Likes | Trend | Updated | Langs | License |",
            "| --- | ---: | --- | --- | ---: | ---: | --- | --- | --- |",
        ])
        for cand in candidates:
            star = "★ " if cand.watched_org else ""
            gated = " 🔒" if cand.gated else ""
            updated = (cand.last_modified or cand.created_at or "—")[:10]
            langs = format_languages(cand.languages)
            lic = cand.license_tag or "—"
            lines.append(
                f"| {star}[{cand.hf_repo}](https://huggingface.co/{cand.hf_repo}){gated} | "
                f"{format_params(cand.params_total)} | {cand.vram_fit} | `{cand.suggested_engine}` | "
                f"{cand.likes} | {cand.trending_score:.1f} | {updated} | {langs} | {lic} |"
            )
    else:
        lines.append("No new EN/ZH ASR candidate models matched the filter criteria in this window.")
    lines.append("")

    lines.extend([
        "## Next Steps",
        "",
        "1. Add promising models to `models.yaml` (or add unwanted repos to `.github/radar-ignore.txt`).",
        "2. Run the incremental RTX 3090 benchmark locally:",
        "```bash",
        "uv run --no-project --with PyYAML python scripts/update_benchmark.py \\",
        "  --dir recordings/v0.1-tts \\",
        "  --models-config models.yaml \\",
        "  --results results/results.json \\",
        "  --sync-space space/data/results.json \\",
        "  --gpu 0 --repeats 3",
        "```",
        "3. Commit and `git push` to `main` — the `Sync HF Space` workflow will automatically publish the updated leaderboard.",
    ])

    if errors:
        lines.extend(["", "<details><summary>Non-fatal API warnings</summary>", ""])
        lines.extend(f"- {err}" for err in errors)
        lines.extend(["", "</details>"])
    lines.append("")
    return "\n".join(lines)


def run_radar(
    *,
    models_config: Path,
    results_path: Path | None,
    ignore_path: Path | None,
    lookback_days: int = 14,
    min_likes: int = 15,
    max_candidates: int = 15,
    now: datetime | None = None,
    fetch_json: FetchFn | None = None,
) -> dict[str, Any]:
    now_dt = now or datetime.now(timezone.utc)
    token = os.environ.get("HF_TOKEN") or None
    fetcher = fetch_json or (lambda url: default_fetch_json(url, token=token))

    catalog = load_models_catalog(models_config)
    results_map = load_results_map(results_path)
    ignored = load_ignore_list(ignore_path)

    tracked_updates, tracked_errors = check_tracked_models(catalog, results_map, fetcher)
    candidates, cand_errors = discover_candidates(
        catalog,
        ignored,
        fetcher,
        now=now_dt,
        lookback_days=lookback_days,
        min_likes=min_likes,
        max_candidates=max_candidates,
    )
    errors = [*tracked_errors, *cand_errors]
    fingerprint = compute_fingerprint(tracked_updates, candidates)
    markdown = render_markdown(
        tracked_updates,
        candidates,
        errors,
        now=now_dt,
        lookback_days=lookback_days,
        fingerprint=fingerprint,
    )
    return {
        "generated_at": now_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "lookback_days": lookback_days,
        "has_updates": bool(tracked_updates or candidates),
        "fingerprint": fingerprint,
        "updated_tracked": [asdict(t) for t in tracked_updates],
        "candidates": [asdict(c) for c in candidates],
        "errors": errors,
        "markdown": markdown,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Scan Hugging Face Hub for updated tracked models and new EN/ZH ASR releases.")
    parser.add_argument("--models-config", type=Path, default=Path("models.yaml"))
    parser.add_argument("--results", type=Path, default=Path("results/results.json"))
    parser.add_argument("--ignore", type=Path, default=Path(".github/radar-ignore.txt"))
    parser.add_argument("--lookback-days", type=int, default=14)
    parser.add_argument("--min-likes", type=int, default=15)
    parser.add_argument("--max-candidates", type=int, default=15)
    parser.add_argument("--now", default=None, help="Override UTC timestamp (ISO-8601) for deterministic testing.")
    parser.add_argument("--out-md", type=Path, default=None, help="Write Markdown report to this path.")
    parser.add_argument("--out-json", type=Path, default=None, help="Write JSON summary to this path.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    now_dt = parse_iso_utc(args.now) if args.now else None
    report = run_radar(
        models_config=args.models_config,
        results_path=args.results,
        ignore_path=args.ignore,
        lookback_days=args.lookback_days,
        min_likes=args.min_likes,
        max_candidates=args.max_candidates,
        now=now_dt,
    )
    if args.out_md is not None:
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text(report["markdown"], encoding="utf-8")
    else:
        print(report["markdown"])
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        json_payload = {k: v for k, v in report.items() if k != "markdown"}
        args.out_json.write_text(json.dumps(json_payload, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
