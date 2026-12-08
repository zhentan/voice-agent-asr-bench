"""Hermetic unit tests for ``asr_bench.scoring`` (stdlib-only)."""

from __future__ import annotations

import unittest

from asr_bench.schema import PromptClip
from asr_bench.scoring import (
    aggregate_model_metrics,
    check_code_switch_retained,
    compute_mer,
    edit_distance,
    score_expected_terms,
    tokenize_mixed,
)


class TestTokenizeMixed(unittest.TestCase):
    def test_english_punctuation_and_digits(self) -> None:
        self.assertEqual(
            tokenize_mixed("Run cargo clippy on Raspberry Pi 5!"),
            ["run", "cargo", "clippy", "on", "raspberry", "pi", "5"],
        )

    def test_nfkc_fullwidth_and_case_normalization(self) -> None:
        self.assertEqual(
            tokenize_mixed("部署 ｖＬＬＭ 到 ＧＰＵ０，耗时３秒！"),
            ["部", "署", "vllm", "到", "gpu0", "耗", "时", "3", "秒"],
        )

    def test_mixed_hanzi_and_latin_without_spaces(self) -> None:
        self.assertEqual(
            tokenize_mixed("帮我把PR的git rebase一下，再跑pytest。"),
            ["帮", "我", "把", "pr", "的", "git", "rebase", "一", "下", "再", "跑", "pytest"],
        )

    def test_empty_and_punctuation_only(self) -> None:
        self.assertEqual(tokenize_mixed(""), [])
        self.assertEqual(tokenize_mixed(None), [])
        self.assertEqual(tokenize_mixed("... — !? 。，"), [])


class TestComputeMer(unittest.TestCase):
    def test_exact_match_and_edits(self) -> None:
        self.assertEqual(compute_mer("Run cargo clippy.", "run cargo clippy"), 0.0)
        # 1 substitution out of 4 tokens -> 25.0%
        self.assertEqual(compute_mer("Run cargo clippy now", "Run cargo test now"), 25.0)
        # Mixed CJK + EN: 5 ref tokens ["请", "跑", "一", "遍", "pytest"], 1 deletion -> 20.0%
        self.assertEqual(compute_mer("请跑一遍pytest", "请跑遍pytest"), 20.0)
        self.assertEqual(edit_distance(["a", "b"], ["a", "c", "d"]), 2)

    def test_empty_and_missing_inputs(self) -> None:
        self.assertIsNone(compute_mer(None, "anything"))
        self.assertEqual(compute_mer("", ""), 0.0)
        self.assertEqual(compute_mer("...", "?!"), 0.0)
        self.assertEqual(compute_mer("", "hallucinated text"), 100.0)
        self.assertEqual(compute_mer("...", "hallucinated"), 100.0)
        self.assertEqual(compute_mer("hello world", ""), 100.0)


class TestCodeSwitchRetention(unittest.TestCase):
    def test_non_code_switch_returns_none(self) -> None:
        self.assertIsNone(
            check_code_switch_retained(
                "Run cargo clippy with all targets.",
                "Run cargo clippy with all targets.",
                category="en_code",
                language="en",
            )
        )
        self.assertIsNone(
            check_code_switch_retained(
                "请帮我检查一下当前服务状态。",
                "请帮我检查一下当前服务状态。",
                category="zh_code",
                language="zh",
            )
        )
        self.assertIsNone(
            check_code_switch_retained("", "hello", category="uncategorized", language=None)
        )

    def test_good_code_switch_retained(self) -> None:
        ref = "你觉得这个 Kubernetes deployment 配置有没有问题？"
        hyp = "你觉得这个 Kubernetes deployment 配置有没有问题"
        self.assertTrue(
            check_code_switch_retained(ref, hyp, category="code_switch", language="en-zh")
        )

    def test_catches_whisper_zh_to_en_translation(self) -> None:
        ref = "帮我把这个 PR 的 git rebase 一下，然后跑一遍 pytest。"
        whisper_hyp = "Help me rebase this PR and run pytest once."
        self.assertFalse(
            check_code_switch_retained(ref, whisper_hyp, category="code_switch", language="en-zh")
        )

    def test_catches_partial_you_juede_hanzi_drop(self) -> None:
        # 13 Hanzi in ref; "you觉得..." retains only 2 Hanzi (< 40% threshold = 5.2)
        ref = "你觉得这个 Kubernetes deployment 配置有没有问题？"
        partial_hyp = "you觉得 this Kubernetes deployment config has any problem?"
        self.assertFalse(
            check_code_switch_retained(ref, partial_hyp, category="code_switch", language="en-zh")
        )

    def test_catches_en_dropped_to_pure_hanzi(self) -> None:
        ref = "用 vLLM 跑一下测试"
        hyp = "用大语言模型跑一下测试"
        self.assertFalse(
            check_code_switch_retained(ref, hyp, category="code_switch", language="en-zh")
        )

    def test_exact_40_percent_boundary(self) -> None:
        # 5 Hanzi in ref -> 2 Hanzi is exactly 40% (pass), 1 Hanzi is 20% (fail)
        ref = "请帮我看下 pytest"
        self.assertTrue(check_code_switch_retained(ref, "帮看 pytest", category="code_switch"))
        self.assertFalse(check_code_switch_retained(ref, "看 pytest", category="code_switch"))


class TestScoreExpectedTerms(unittest.TestCase):
    def test_bye_vs_buy_vs_goodbye(self) -> None:
        self.assertEqual(score_expected_terms(["bye"], "Let's try bye."), (1, 1))
        self.assertEqual(score_expected_terms(["bye"], "Let's try buy."), (0, 1))
        self.assertEqual(score_expected_terms(["bye"], "Say goodbye now."), (0, 1))
        self.assertEqual(score_expected_terms(["bye"], "Bye!"), (1, 1))

    def test_multi_word_phrases_and_tech_terms(self) -> None:
        terms = ["cargo clippy", "tool calling", "Raspberry Pi 5", "vLLM"]
        hyp = "Use cargo clippy and enable tool-calling on Raspberry Pi 5 with vllm."
        self.assertEqual(score_expected_terms(terms, hyp), (4, 4))

        # Non-contiguous tokens must not match a multi-word phrase
        self.assertEqual(
            score_expected_terms(["cargo clippy"], "Run cargo test then clippy."),
            (0, 1),
        )
        # Wrong digit must not match
        self.assertEqual(
            score_expected_terms(["Raspberry Pi 5"], "Deploy on Raspberry Pi 4."),
            (0, 1),
        )

    def test_cjk_terms_and_empty_terms(self) -> None:
        self.assertEqual(score_expected_terms(["结束对话"], "现在结束对话吧。"), (1, 1))
        self.assertEqual(score_expected_terms([], "anything"), (0, 0))
        self.assertEqual(score_expected_terms(None, "anything"), (0, 0))


class TestAggregateModelMetrics(unittest.TestCase):
    def test_overall_and_by_category_aggregation(self) -> None:
        clips = [
            PromptClip(
                id="en_01",
                wav="en_01.wav",
                category="en_code",
                language="en",
                reference="Run cargo clippy now.",
                expected_terms=["cargo clippy"],
                duration_s=2.0,
            ),
            PromptClip(
                id="cs_01",
                wav="cs_01.wav",
                category="code_switch",
                language="en-zh",
                reference="帮我跑一遍 pytest。",
                expected_terms=["pytest"],
                duration_s=3.0,
            ),
            PromptClip(
                id="cs_02",
                wav="cs_02.wav",
                category="code_switch",
                language="en-zh",
                reference="你觉得这个 Docker 配置怎么样？",
                expected_terms=["Docker"],
                duration_s=3.0,
            ),
        ]
        per_clip = [
            {"id": "en_01", "hypothesis": "Run cargo clippy now", "latencies_ms": [100.0, 120.0, 110.0]},
            {"id": "cs_01", "hypothesis": "帮我跑一遍 pytest", "latencies_ms": [140.0, 150.0, 160.0]},
            # Simulated Whisper translation failure on cs_02
            {"id": "cs_02", "hypothesis": "What do you think about this Docker config?", "latencies_ms": [200.0, 220.0, 210.0]},
        ]
        agg = aggregate_model_metrics(clips, per_clip)
        metrics = agg["metrics"]
        by_cat = agg["by_category"]

        self.assertEqual(metrics["code_switch_retention_pct"], 50.0)
        self.assertEqual(metrics["tech_term_hit_pct"], 100.0)
        self.assertGreater(metrics["mer_pct"], 0.0)
        self.assertEqual(metrics["p50_ms"], 150.0)
        # total_audio_s = 8.0s; sum(p50_ms) = 110 + 150 + 210 = 470ms -> 8.0 / 0.47 = 17.0x
        self.assertEqual(metrics["rtfx"], 17.0)

        self.assertEqual(by_cat["en_code"]["clip_count"], 1)
        self.assertEqual(by_cat["en_code"]["mer_pct"], 0.0)
        self.assertIsNone(by_cat["en_code"]["code_switch_retention_pct"])
        self.assertEqual(by_cat["en_code"]["tech_term_hit_pct"], 100.0)

        self.assertEqual(by_cat["code_switch"]["clip_count"], 2)
        self.assertEqual(by_cat["code_switch"]["code_switch_retention_pct"], 50.0)

    def test_nullable_metrics_when_unlabeled(self) -> None:
        clips = [
            PromptClip(id="u1", wav="u1.wav", category="uncategorized", duration_s=2.0, reference=""),
        ]
        per_clip = [{"id": "u1", "hypothesis": "hello world", "latencies_ms": [100.0, 100.0]}]
        agg = aggregate_model_metrics(clips, per_clip)
        self.assertIsNone(agg["metrics"]["mer_pct"])
        self.assertIsNone(agg["metrics"]["code_switch_retention_pct"])
        self.assertIsNone(agg["metrics"]["tech_term_hit_pct"])
        self.assertIsNone(agg["clips"][0]["mer_pct"])
        self.assertIsNone(agg["clips"][0]["code_switch_retained"])


if __name__ == "__main__":
    unittest.main()
