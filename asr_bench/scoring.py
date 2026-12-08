"""Mixed EN/CJK tokenization, MER%, code-switch retention, and term-hit scoring."""

from __future__ import annotations

import math
import statistics
import unicodedata
from collections import Counter
from typing import Any, Mapping, Sequence

from asr_bench.schema import PromptClip

_TERM_SYMBOL_CHARS = frozenset("_+.#/-")
_MULTI_CHAR_OPERATORS: tuple[str, ...] = (
    "===", "!==", ">>=", "<<=",
    "::", "==", "!=", "<=", ">=", "=>", "->", "&&", "||",
    "+=", "-=", "*=", "/=", "%=", "&=", "|=", "^=", "<<", ">>", "**", "//", "??", "?.",
)
_SINGLE_CHAR_OPERATORS = frozenset("=!<>:&|*^%~")
_STANDALONE_ARITH_OPERATORS = frozenset("+-/")

HAN_CODEPOINT_RANGES: tuple[tuple[int, int], ...] = (
    (0x2E80, 0x2E99), (0x2E9B, 0x2EF3), (0x2F00, 0x2FD5),
    (0x3005, 0x3005), (0x3007, 0x3007), (0x3021, 0x3029), (0x3038, 0x303B),
    (0x3400, 0x4DBF), (0x4E00, 0x9FFF), (0xF900, 0xFAFF), (0x16FE3, 0x16FE3),
    (0x20000, 0x2A6DF), (0x2A700, 0x2B73F), (0x2B740, 0x2B81F),
    (0x2B820, 0x2CEAF), (0x2CEB0, 0x2EBEF), (0x2EBF0, 0x2EE5F),
    (0x2F800, 0x2FA1F), (0x30000, 0x3134F), (0x31350, 0x323AF),
)


def _is_han(ch: str) -> bool:
    code = ord(ch)
    return any(lo <= code <= hi for lo, hi in HAN_CODEPOINT_RANGES)


_is_hanzi = _is_han


def _hanzi_counter(text: str) -> Counter[str]:
    return Counter(ch for ch in unicodedata.normalize("NFKC", text or "") if _is_han(ch))


def _latin_words(text: str) -> set[str]:
    return {
        token
        for token in tokenize_mixed(text)
        if any(ch.isascii() and ch.isalpha() for ch in token)
    }


def tokenize_mixed(text: str | None) -> list[str]:
    """NFKC-normalized lowercase mixed EN-word + CJK-character tokenizer.

    Splits on Unicode punctuation (including ``_``), symbols, control/unassigned
    characters, and whitespace; splits all Unicode Han characters individually;
    keeps contiguous non-Han alphanumeric words intact.
    """
    nfkc = unicodedata.normalize("NFKC", text or "").lower()
    tokens: list[str] = []
    word: list[str] = []
    for ch in nfkc:
        if _is_han(ch):
            if word:
                tokens.append("".join(word))
                word.clear()
            tokens.append(ch)
        elif unicodedata.category(ch)[0] in ("P", "S", "C", "Z") or ch.isspace():
            if word:
                tokens.append("".join(word))
                word.clear()
        else:
            word.append(ch)
    if word:
        tokens.append("".join(word))
    return tokens


def _clean_term_token(raw: str) -> str:
    tok = raw.rstrip(".")
    if tok.startswith(".."):
        tok = tok.lstrip(".")
    if not tok or not any(ch.isalnum() for ch in tok):
        return ""
    return tok


def _has_operator_or_namespace(text: str) -> bool:
    nfkc = unicodedata.normalize("NFKC", text or "")
    if any(op in nfkc for op in _MULTI_CHAR_OPERATORS):
        return True
    if any(ch in _SINGLE_CHAR_OPERATORS for ch in nfkc):
        return True
    n = len(nfkc)
    for idx, ch in enumerate(nfkc):
        if ch in _STANDALONE_ARITH_OPERATORS:
            prev_ws = idx == 0 or nfkc[idx - 1].isspace()
            next_ws = idx + 1 == n or nfkc[idx + 1].isspace()
            if prev_ws and next_ws:
                return True
    return False


def _match_multi_op(text: str, idx: int) -> str | None:
    for op in _MULTI_CHAR_OPERATORS:
        if text.startswith(op, idx):
            return op
    return None


def _is_cli_flag_token(tok: str) -> bool:
    return tok.startswith("-") and any(ch.isalnum() for ch in tok)


def _tokenize_for_terms(text: str | None, *, preserve_operators: bool = False) -> list[str]:
    """Tokenize text for technical-term matching, preserving ``_+.#/-`` (and operators when requested)."""
    nfkc = unicodedata.normalize("NFKC", text or "").lower()
    tokens: list[str] = []
    word: list[str] = []

    def _flush() -> None:
        if not word:
            return
        cleaned = _clean_term_token("".join(word))
        word.clear()
        if cleaned:
            tokens.append(cleaned)

    n = len(nfkc)
    idx = 0
    while idx < n:
        ch = nfkc[idx]
        if _is_han(ch):
            _flush()
            tokens.append(ch)
            idx += 1
            continue
        if preserve_operators:
            op = _match_multi_op(nfkc, idx)
            if op is not None:
                _flush()
                tokens.append(op)
                idx += len(op)
                continue
            if ch in _SINGLE_CHAR_OPERATORS:
                _flush()
                tokens.append(ch)
                idx += 1
                continue
            if ch in _STANDALONE_ARITH_OPERATORS:
                prev_ws = idx == 0 or nfkc[idx - 1].isspace()
                next_ws = idx + 1 == n or nfkc[idx + 1].isspace()
                if prev_ws and next_ws:
                    _flush()
                    tokens.append(ch)
                    idx += 1
                    continue
        if ch in _TERM_SYMBOL_CHARS:
            word.append(ch)
        elif unicodedata.category(ch)[0] in ("P", "S", "C", "Z") or ch.isspace():
            _flush()
        else:
            word.append(ch)
        idx += 1
    _flush()
    return tokens


def _expand_hyphen_tokens(tokens: Sequence[str]) -> list[str]:
    """Expand plain multi-word hyphenated phrases (e.g. ``tool-calling`` -> ``tool calling``).

    Preserves CLI flags (``--force``) and versioned/symbolic identifiers (``cc-by-4.0``).
    """
    expanded: list[str] = []
    for tok in tokens:
        if "-" in tok and not tok.startswith("-"):
            parts = tok.split("-")
            if all(part and part.isalnum() for part in parts):
                expanded.extend(parts)
                continue
        expanded.append(tok)
    return expanded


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
    """Check whether a bilingual code-switch clip retained matched Hanzi and Latin content.

    Returns ``None`` whenever ``reference`` does not contain BOTH Han characters
    and Latin words (even if ``category == 'code_switch'``). Otherwise returns
    ``True`` iff ``hypothesis`` retains at least 40% of matched reference Han
    characters (multiset overlap) AND at least one matched reference Latin word.
    """
    del category, language  # preserved in signature for schema callers
    ref_text = reference or ""
    ref_han = _hanzi_counter(ref_text)
    ref_han_total = sum(ref_han.values())
    ref_latin = _latin_words(ref_text)
    if ref_han_total == 0 or not ref_latin:
        return None

    hyp_text = hypothesis or ""
    hyp_han = _hanzi_counter(hyp_text)
    hyp_latin = _latin_words(hyp_text)
    matched_han = sum((ref_han & hyp_han).values())
    if matched_han <= 0 or not (ref_latin & hyp_latin):
        return False
    # Exact integer check for matched_han / ref_han_total >= 0.40 (avoids float drift)
    return matched_han * 5 >= ref_han_total * 2


def _contains_token_subsequence(haystack: Sequence[str], needle: Sequence[str]) -> bool:
    n_len = len(needle)
    if n_len == 0 or n_len > len(haystack):
        return False
    for idx in range(len(haystack) - n_len + 1):
        if list(haystack[idx : idx + n_len]) == list(needle):
            return True
    return False


def _split_infix_arith(tokens: Sequence[str], op_char: str) -> list[str]:
    """Split infix arithmetic token (e.g. ``a-b`` -> ``a - b``) without splitting CLI flags."""
    out: list[str] = []
    for tok in tokens:
        if op_char in tok and not tok.startswith(op_char) and not tok.endswith(op_char):
            parts = tok.split(op_char)
            if all(part for part in parts):
                for idx, part in enumerate(parts):
                    if idx > 0:
                        out.append(op_char)
                    out.append(part)
                continue
        out.append(tok)
    return out


def score_expected_terms(
    expected_terms: Sequence[str] | None,
    hypothesis: str | None,
) -> tuple[int, int]:
    """Return ``(hits, total)`` checking symbol- and operator-preserving technical term presence."""
    if not expected_terms:
        return 0, 0
    hyp_str = hypothesis or ""
    hyp_toks = _tokenize_for_terms(hyp_str, preserve_operators=False)
    hyp_expanded = _expand_hyphen_tokens(hyp_toks)
    hyp_op_toks: list[str] | None = None
    hyp_op_expanded: list[str] | None = None
    hits = 0
    total = 0
    for term in expected_terms:
        use_ops = _has_operator_or_namespace(term)
        term_toks = _tokenize_for_terms(term, preserve_operators=use_ops)
        if not term_toks:
            continue
        total += 1
        if use_ops:
            if hyp_op_toks is None:
                hyp_op_toks = _tokenize_for_terms(hyp_str, preserve_operators=True)
                hyp_op_expanded = _expand_hyphen_tokens(hyp_op_toks)
            cur_hyp = hyp_op_toks
            cur_hyp_exp = hyp_op_expanded or []
        else:
            cur_hyp = hyp_toks
            cur_hyp_exp = hyp_expanded
        if _contains_token_subsequence(cur_hyp, term_toks):
            hits += 1
            continue
        if use_ops and any(op in term_toks for op in ("+", "-", "/")):
            split_hyp = list(cur_hyp)
            for op in ("+", "-", "/"):
                if op in term_toks:
                    split_hyp = _split_infix_arith(split_hyp, op)
            if _contains_token_subsequence(split_hyp, term_toks):
                hits += 1
                continue
        if not any(_is_cli_flag_token(tok) for tok in term_toks):
            term_expanded = _expand_hyphen_tokens(term_toks)
            if _contains_token_subsequence(cur_hyp_exp, term_expanded):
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


def _pair_clips_with_results(
    clips: Sequence[PromptClip | Mapping[str, Any]],
    per_clip_results: Sequence[Mapping[str, Any]],
) -> list[tuple[PromptClip | Mapping[str, Any], Mapping[str, Any]]]:
    clip_ids: list[str] = []
    seen_clip_ids: set[str] = set()
    for clip in clips:
        cid = str(_clip_field(clip, "id") or "").strip()
        if not cid:
            raise ValueError("Every clip must have a non-empty 'id'")
        if cid in seen_clip_ids:
            raise ValueError(f"Duplicate clip id in dataset: {cid!r}")
        seen_clip_ids.add(cid)
        clip_ids.append(cid)

    has_any_id = any("id" in row for row in per_clip_results)
    if has_any_id:
        by_id: dict[str, Mapping[str, Any]] = {}
        for idx, row in enumerate(per_clip_results):
            raw_id = row.get("id")
            if not isinstance(raw_id, str) or not raw_id.strip():
                raise ValueError(f"per_clip_results[{idx}] missing non-empty string 'id'")
            rid = raw_id.strip()
            if rid in by_id:
                raise ValueError(f"Duplicate id in per_clip_results: {rid!r}")
            by_id[rid] = row
        missing = [cid for cid in clip_ids if cid not in by_id]
        extra = [rid for rid in by_id if rid not in seen_clip_ids]
        if missing or extra or len(per_clip_results) != len(clips):
            raise ValueError(
                f"per_clip_results IDs do not match clips 1-to-1 (missing={missing[:5]}, extra={extra[:5]})"
            )
        return [(clip, by_id[cid]) for clip, cid in zip(clips, clip_ids)]

    if len(clips) != len(per_clip_results):
        raise ValueError(
            f"Clip count ({len(clips)}) does not match per_clip_results ({len(per_clip_results)})"
        )
    return list(zip(clips, per_clip_results))


def _aggregate_mer(edits: int, ref_tokens: int, ref_clips: int) -> float | None:
    if ref_clips == 0:
        return None
    if ref_tokens == 0:
        return 100.0 if edits > 0 else 0.0
    return round(100.0 * edits / ref_tokens, 2)


def aggregate_model_metrics(
    clips: Sequence[PromptClip | Mapping[str, Any]],
    per_clip_results: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Aggregate overall ``metrics``, ``by_category``, and scored ``clips`` per ``SCHEMA.md``."""
    paired = _pair_clips_with_results(clips, per_clip_results)

    scored_clips: list[dict[str, Any]] = []
    all_lats: list[float] = []
    total_edits = 0
    total_ref_tokens = 0
    total_ref_clips = 0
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
                "ref_clips": 0,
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
            total_ref_clips += 1
            bucket["ref_clips"] += 1
            if ref_toks:
                ed = edit_distance(ref_toks, hyp_toks)
                clip_mer: float | None = round(100.0 * ed / len(ref_toks), 2)
                total_edits += ed
                total_ref_tokens += len(ref_toks)
                bucket["edits"] += ed
                bucket["ref_tokens"] += len(ref_toks)
            else:
                ed = len(hyp_toks)
                clip_mer = 0.0 if ed == 0 else 100.0
                total_edits += ed
                bucket["edits"] += ed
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
        "mer_pct": _aggregate_mer(total_edits, total_ref_tokens, total_ref_clips),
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
            "mer_pct": _aggregate_mer(b["edits"], b["ref_tokens"], b["ref_clips"]),
            "code_switch_retention_pct": (
                round(100.0 * b["cs_hits"] / b["cs_total"], 2) if b["cs_total"] > 0 else None
            ),
            "tech_term_hit_pct": (
                round(100.0 * b["term_hits"] / b["term_total"], 2) if b["term_total"] > 0 else None
            ),
            "p50_ms": round(float(statistics.median(cat_lats)), 1) if cat_lats else 0.0,
            "p95_ms": round(_percentile(cat_lats, 0.95), 1) if cat_lats else 0.0,
        }

    return {
        "metrics": metrics,
        "by_category": by_category,
        "clips": scored_clips,
    }
