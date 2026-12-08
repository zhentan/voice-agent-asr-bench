"""Mixed EN/CJK tokenization, MER%, code-switch retention, and term-hit scoring."""

from __future__ import annotations

import math
import statistics
import unicodedata
from typing import Any, Mapping, Sequence

from asr_bench.schema import PromptClip


def _is_hanzi(ch: str) -> bool:
    code = ord(ch)
    return (
        0x3400 <= code <= 0x4DBF
        or 0x4E00 <= code <= 0x9FFF
        or 0xF900 <= code <= 0xFAFF
        or 0x20000 <= code <= 0x2FA1F
    )


def _count_hanzi(text: str) -> int:
    return sum(1 for ch in unicodedata.normalize("NFKC", text or "") if _is_hanzi(ch))


def _has_latin_word(text: str) -> bool:
    for token in tokenize_mixed(text):
        if any(ch.isascii() and ch.isalpha() for ch in token):
            return True
    return False


def tokenize_mixed(text: str | None) -> list[str]:
    """NFKC-normalized lowercase mixed EN-word + CJK-character tokenizer.

    Strips Unicode punctuation, symbols, control characters, and whitespace;
    splits Hanzi per character; keeps ASCII/alphanumeric words intact (preserving digits).
    """
    nfkc = unicodedata.normalize("NFKC", text or "").lower()
    tokens: list[str] = []
    word: list[str] = []
    for ch in nfkc:
        cat = unicodedata.category(ch)
        if cat[0] in ("P", "S", "C") or ch.isspace():
            if word:
                tokens.append("".join(word))
                word.clear()
        elif _is_hanzi(ch):
            if word:
                tokens.append("".join(word))
                word.clear()
            tokens.append(ch)
        else:
            word.append(ch)
    if word:
        tokens.append("".join(word))
    return tokens


def edit_distance(ref: Sequence[str], hyp: Sequence[str]) -> int:
    """Exact Levenshtein edit distance between two token sequences."""
    if not ref:
        return len(hyp)
    if not hyp:
        return len(ref)
    prev = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        curr = [i] + [0] * len(hyp)
        for j, h in enumerate(hyp, 1):
            cost = 0 if r == h else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[-1]


def compute_mer(reference: str | None, hypothesis: str | None) -> float | None:
    """Compute Mixed Error Rate percentage: ``edit_distance(ref, hyp) / len(ref) * 100``.

    Returns:
        - ``None`` when ``reference`` is ``None`` (missing reference)
        - ``0.0`` when both tokenized reference and hypothesis are empty
        - ``100.0`` when tokenized reference is empty and hypothesis is non-empty
        - ``round(100.0 * edits / len(ref_tokens), 2)`` otherwise
    """
    if reference is None:
        return None
    ref_toks = tokenize_mixed(reference)
    hyp_toks = tokenize_mixed(hypothesis or "")
    if not ref_toks:
        return 0.0 if not hyp_toks else 100.0
    edits = edit_distance(ref_toks, hyp_toks)
    return round(100.0 * edits / len(ref_toks), 2)


def check_code_switch_retained(
    reference: str | None,
    hypothesis: str | None,
    category: str | None = None,
    language: str | None = None,
) -> bool | None:
    """Check whether a code-switch clip retained both Hanzi and Latin words.

    Returns ``None`` when the clip is not code-switch (reference lacks either
    Hanzi or Latin words AND ``category != 'code_switch'``). Otherwise returns
    ``True`` iff ``hypothesis`` retains both Hanzi characters and Latin words
    with at least 40% of the reference's Hanzi character count.
    """
    del language  # preserved in signature for schema callers
    ref_text = reference or ""
    ref_hanzi = _count_hanzi(ref_text)
    ref_has_latin = _has_latin_word(ref_text)
    is_code_switch = (ref_hanzi > 0 and ref_has_latin) or (category == "code_switch")
    if not is_code_switch:
        return None

    hyp_text = hypothesis or ""
    hyp_hanzi = _count_hanzi(hyp_text)
    hyp_has_latin = _has_latin_word(hyp_text)
    if hyp_hanzi <= 0 or not hyp_has_latin:
        return False
    # Exact integer check for hyp_hanzi >= 0.4 * ref_hanzi (avoids float drift)
    return hyp_hanzi * 5 >= ref_hanzi * 2


def _contains_token_subsequence(haystack: Sequence[str], needle: Sequence[str]) -> bool:
    n_len = len(needle)
    if n_len == 0 or n_len > len(haystack):
        return False
    for idx in range(len(haystack) - n_len + 1):
        if list(haystack[idx : idx + n_len]) == list(needle):
            return True
    return False


def score_expected_terms(
    expected_terms: Sequence[str] | None,
    hypothesis: str | None,
) -> tuple[int, int]:
    """Return ``(hits, total)`` checking normalized contiguous token subsequence presence."""
    if not expected_terms:
        return 0, 0
    hyp_toks = tokenize_mixed(hypothesis or "")
    hits = 0
    total = 0
    for term in expected_terms:
        term_toks = tokenize_mixed(term)
        if not term_toks:
            continue
        total += 1
        if _contains_token_subsequence(hyp_toks, term_toks):
            hits += 1
    return hits, total


def _percentile(sorted_vals: Sequence[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    rank = max(0, min(len(sorted_vals) - 1, math.ceil(pct * len(sorted_vals)) - 1))
    return float(sorted_vals[rank])


def _clip_field(clip: PromptClip | Mapping[str, Any], name: str, default: Any = None) -> Any:
    if isinstance(clip, Mapping):
        return clip.get(name, default)
    return getattr(clip, name, default)


def aggregate_model_metrics(
    clips: Sequence[PromptClip | Mapping[str, Any]],
    per_clip_results: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Aggregate overall ``metrics``, ``by_category``, and scored ``clips`` per ``SCHEMA.md``."""
    by_id: dict[str, Mapping[str, Any]] = {}
    for row in per_clip_results:
        if "id" in row:
            by_id[str(row["id"])] = row

    if len(by_id) == len(clips) and all(str(_clip_field(c, "id")) in by_id for c in clips):
        paired = [(c, by_id[str(_clip_field(c, "id"))]) for c in clips]
    elif len(clips) == len(per_clip_results):
        paired = list(zip(clips, per_clip_results))
    else:
        raise ValueError(
            f"Clip count ({len(clips)}) does not match per_clip_results ({len(per_clip_results)})"
        )

    scored_clips: list[dict[str, Any]] = []
    all_lats: list[float] = []
    total_edits = 0
    total_ref_tokens = 0
    cs_hits = 0
    cs_total = 0
    terms_hits = 0
    terms_total = 0
    total_audio_s = 0.0
    total_infer_ms = 0.0

    cat_buckets: dict[str, dict[str, Any]] = {}

    for clip, row in paired:
        clip_id = str(_clip_field(clip, "id"))
        category = str(_clip_field(clip, "category", "uncategorized") or "uncategorized")
        language = _clip_field(clip, "language", None)
        duration_s = round(float(_clip_field(clip, "duration_s", 0.0)), 3)
        reference = str(_clip_field(clip, "reference", "") or "").strip()
        expected_terms = _clip_field(clip, "expected_terms", []) or []

        raw_hyp = row.get("hypothesis") if "hypothesis" in row else row.get("transcript", "")
        hypothesis = str(raw_hyp or "").strip()

        raw_lats = row.get("latencies_ms") if "latencies_ms" in row else row.get("lats_ms", [])
        latencies_ms = [round(float(x), 1) for x in (raw_lats or [])]
        if latencies_ms:
            p50_ms = round(float(statistics.median(latencies_ms)), 1)
            all_lats.extend(latencies_ms)
        elif row.get("p50_ms") is not None:
            p50_ms = round(float(row["p50_ms"]), 1)
            all_lats.append(p50_ms)
        else:
            p50_ms = 0.0

        bucket = cat_buckets.setdefault(
            category,
            {
                "clip_count": 0,
                "edits": 0,
                "ref_tokens": 0,
                "cs_hits": 0,
                "cs_total": 0,
                "term_hits": 0,
                "term_total": 0,
                "lats": [],
            },
        )
        bucket["clip_count"] += 1
        bucket["lats"].extend(latencies_ms if latencies_ms else ([p50_ms] if p50_ms > 0 else []))

        if reference:
            ref_toks = tokenize_mixed(reference)
            hyp_toks = tokenize_mixed(hypothesis)
            if ref_toks:
                ed = edit_distance(ref_toks, hyp_toks)
                clip_mer: float | None = round(100.0 * ed / len(ref_toks), 2)
                total_edits += ed
                total_ref_tokens += len(ref_toks)
                bucket["edits"] += ed
                bucket["ref_tokens"] += len(ref_toks)
            else:
                clip_mer = 0.0 if not hyp_toks else 100.0
        else:
            clip_mer = None

        cs_retained = check_code_switch_retained(
            reference or None,
            hypothesis,
            category=category,
            language=language,
        )
        if cs_retained is not None:
            cs_total += 1
            cs_hits += int(cs_retained)
            bucket["cs_total"] += 1
            bucket["cs_hits"] += int(cs_retained)

        t_hits, t_total = score_expected_terms(expected_terms, hypothesis)
        terms_hits += t_hits
        terms_total += t_total
        bucket["term_hits"] += t_hits
        bucket["term_total"] += t_total

        total_audio_s += duration_s
        total_infer_ms += p50_ms

        scored_clips.append(
            {
                "id": clip_id,
                "category": category,
                "language": language,
                "duration_s": duration_s,
                "reference": reference,
                "hypothesis": hypothesis,
                "mer_pct": clip_mer,
                "code_switch_retained": cs_retained,
                "term_hits": t_hits,
                "term_total": t_total,
                "p50_ms": p50_ms,
                "latencies_ms": latencies_ms,
            }
        )

    sorted_lats = sorted(all_lats)
    total_infer_s = total_infer_ms / 1000.0
    metrics = {
        "mer_pct": round(100.0 * total_edits / total_ref_tokens, 2) if total_ref_tokens > 0 else None,
        "code_switch_retention_pct": round(100.0 * cs_hits / cs_total, 2) if cs_total > 0 else None,
        "tech_term_hit_pct": round(100.0 * terms_hits / terms_total, 2) if terms_total > 0 else None,
        "p50_ms": round(float(statistics.median(sorted_lats)), 1) if sorted_lats else 0.0,
        "p95_ms": round(_percentile(sorted_lats, 0.95), 1) if sorted_lats else 0.0,
        "mean_ms": round(float(statistics.fmean(sorted_lats)), 1) if sorted_lats else 0.0,
        "rtfx": round(total_audio_s / total_infer_s, 1) if total_infer_s > 0 else 0.0,
    }

    by_category: dict[str, dict[str, Any]] = {}
    for cat_name, b in cat_buckets.items():
        cat_lats = sorted(b["lats"])
        by_category[cat_name] = {
            "clip_count": b["clip_count"],
            "mer_pct": round(100.0 * b["edits"] / b["ref_tokens"], 2) if b["ref_tokens"] > 0 else None,
            "code_switch_retention_pct": (
                round(100.0 * b["cs_hits"] / b["cs_total"], 2) if b["cs_total"] > 0 else None
            ),
            "tech_term_hit_pct": (
                round(100.0 * b["term_hits"] / b["term_total"], 2) if b["term_total"] > 0 else None
            ),
            "p50_ms": round(float(statistics.median(cat_lats)), 1) if cat_lats else 0.0,
        }

    return {
        "metrics": metrics,
        "by_category": by_category,
        "clips": scored_clips,
    }
