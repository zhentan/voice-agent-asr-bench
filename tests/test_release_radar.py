"""Hermetic unit tests for scripts/asr_release_radar.py."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

try:
    import yaml  # noqa: F401
    import asr_release_radar as radar
    HAS_YAML = True
except ImportError:
    HAS_YAML = False


@unittest.skipUnless(HAS_YAML, "PyYAML is required for asr_release_radar tests")
class TestAsrReleaseRadar(unittest.TestCase):
    def setUp(self) -> None:
        self.now = datetime(2026, 12, 15, 16, 0, 0, tzinfo=timezone.utc)

    def test_filters_irrelevant_and_ranks_watched_orgs(self) -> None:
        tracked = {"qwen/qwen3-asr-1.7b"}
        ignored = {"someorg/ignored-asr"}

        candidates_raw = [
            # Already tracked -> skip
            {
                "id": "Qwen/Qwen3-ASR-1.7B",
                "pipeline_tag": "automatic-speech-recognition",
                "likes": 1200,
                "downloads": 500000,
                "trendingScore": 100,
                "lastModified": "2026-12-10T00:00:00Z",
                "tags": ["en", "zh"],
            },
            # Ignored -> skip
            {
                "id": "someorg/ignored-asr",
                "pipeline_tag": "automatic-speech-recognition",
                "likes": 500,
                "downloads": 10000,
                "trendingScore": 50,
                "lastModified": "2026-12-10T00:00:00Z",
                "tags": ["en"],
            },
            # Diarization pipeline -> skip
            {
                "id": "pyannote/speaker-diarization-4.0",
                "pipeline_tag": "automatic-speech-recognition",
                "likes": 900,
                "downloads": 100000,
                "trendingScore": 80,
                "lastModified": "2026-12-10T00:00:00Z",
                "tags": ["speaker-diarization", "en"],
            },
            # MLX community repack -> skip
            {
                "id": "mlx-community/qwen3-asr-mlx-4bit",
                "pipeline_tag": "automatic-speech-recognition",
                "likes": 120,
                "downloads": 5000,
                "trendingScore": 40,
                "lastModified": "2026-12-10T00:00:00Z",
                "tags": ["mlx", "en", "zh"],
            },
            # French-only model -> skip
            {
                "id": "community/french-asr-v2",
                "pipeline_tag": "automatic-speech-recognition",
                "likes": 80,
                "downloads": 2000,
                "trendingScore": 25,
                "lastModified": "2026-12-10T00:00:00Z",
                "tags": ["fr"],
            },
            # Valid official release -> keep
            {
                "id": "CohereLabs/cohere-transcribe-2.0-vllm",
                "pipeline_tag": "automatic-speech-recognition",
                "likes": 20,
                "downloads": 1500,
                "trendingScore": 18,
                "createdAt": "2026-12-07T01:00:00Z",
                "lastModified": "2026-12-07T01:44:35Z",
                "tags": ["en", "zh", "license:apache-2.0", "vllm"],
                "safetensors": {"total": 2_147_302_279},
                "gated": False,
            },
            # Valid audio-text-to-text LLM -> keep
            {
                "id": "mistralai/Voxtral-Mini-4B-ASR",
                "pipeline_tag": "audio-text-to-text",
                "likes": 95,
                "downloads": 9000,
                "trendingScore": 44,
                "createdAt": "2026-12-12T00:00:00Z",
                "lastModified": "2026-12-12T00:00:00Z",
                "tags": ["multilingual", "license:apache-2.0"],
                "safetensors": {"total": 4_200_000_000},
                "gated": False,
            },
        ]

        kept = []
        for raw in candidates_raw:
            cand = radar.is_candidate_relevant(
                raw,
                tracked_repos=tracked,
                ignored_repos=ignored,
                now=self.now,
                lookback_days=14,
                min_likes=15,
            )
            if cand is not None:
                kept.append(cand)

        self.assertEqual(
            {c.hf_repo for c in kept},
            {"CohereLabs/cohere-transcribe-2.0-vllm", "mistralai/Voxtral-Mini-4B-ASR"},
        )
        cohere = next(c for c in kept if c.hf_repo.startswith("CohereLabs"))
        self.assertEqual(cohere.vram_fit, "Fits 24 GiB (bf16)")
        self.assertEqual(cohere.suggested_engine, "vllm")
        self.assertEqual(cohere.license_tag, "apache-2.0")

    def test_run_radar_detects_tracked_weight_updates_and_renders_report(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            models_yaml = tmp_path / "models.yaml"
            models_yaml.write_text(
                "models:\n"
                "  - model_id: qwen3-asr-1.7b\n"
                "    display_name: Qwen3-ASR 1.7B\n"
                "    hf_repo: Qwen/Qwen3-ASR-1.7B\n"
                "    enabled: true\n"
                "  - model_id: new-unrun-model\n"
                "    display_name: New Unrun\n"
                "    hf_repo: Qwen/Qwen4-ASR-1B\n"
                "    enabled: true\n"
                "  - model_id: optional-disabled\n"
                "    display_name: Optional\n"
                "    hf_repo: nvidia/parakeet-tdt-0.6b-v3\n"
                "    enabled: false\n",
                encoding="utf-8",
            )
            results_json = tmp_path / "results.json"
            results_json.write_text(
                json.dumps(
                    {
                        "models": [
                            {
                                "model_id": "qwen3-asr-1.7b",
                                "status": "ok",
                                "evaluated_at": "2026-12-09T00:35:11Z",
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )

            def fake_fetch(url: str) -> Any:
                if url.endswith("/Qwen/Qwen3-ASR-1.7B"):
                    return {
                        "id": "Qwen/Qwen3-ASR-1.7B",
                        "lastModified": "2026-12-14T12:00:00Z",
                        "sha": "abcdef1234567890",
                    }
                if url.endswith("/Qwen/Qwen4-ASR-1B"):
                    return {
                        "id": "Qwen/Qwen4-ASR-1B",
                        "lastModified": "2026-12-10T00:00:00Z",
                        "sha": "1111222233334444",
                    }
                if "sort=trendingScore" in url and "automatic-speech-recognition" in url:
                    return [
                        {
                            "id": "FunAudioLLM/SenseVoice-v2",
                            "pipeline_tag": "automatic-speech-recognition",
                            "likes": 65,
                            "downloads": 4000,
                            "trendingScore": 35,
                            "createdAt": "2026-12-11T00:00:00Z",
                            "lastModified": "2026-12-13T00:00:00Z",
                            "tags": ["en", "zh", "license:apache-2.0"],
                            "safetensors": {"total": 1_200_000_000},
                            "gated": False,
                        }
                    ]
                return []

            report = radar.run_radar(
                models_config=models_yaml,
                results_path=results_json,
                ignore_path=None,
                now=self.now,
                fetch_json=fake_fetch,
            )

            self.assertTrue(report["has_updates"])
            reasons = {u["model_id"]: u["reason"] for u in report["updated_tracked"]}
            self.assertEqual(
                reasons,
                {
                    "qwen3-asr-1.7b": "weights_updated",
                    "new-unrun-model": "not_benchmarked",
                },
            )
            self.assertEqual([c["hf_repo"] for c in report["candidates"]], ["FunAudioLLM/SenseVoice-v2"])
            self.assertIn("radar-fingerprint:", report["markdown"])
            self.assertIn("FunAudioLLM/SenseVoice-v2", report["markdown"])
            self.assertIn("Weights updated", report["markdown"])
            self.assertEqual(
                radar.format_languages(["ar", "de", "el", "en", "es", "fr", "zh"]),
                "en, zh, ar (+4)",
            )


if __name__ == "__main__":
    unittest.main()
