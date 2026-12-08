"""Hermetic unit tests for schema loaders, adapters, runner, and incremental updater."""

from __future__ import annotations

import copy
import dataclasses
import http.server
import json
import os
import struct
import tempfile
import threading
import unittest
import wave
from pathlib import Path
from unittest import mock

from asr_bench.adapters import (
    AdapterContext,
    AdapterRunResult,
    BaseAdapter,
    DockerVllmAdapter,
    OnnxAsrAdapter,
    pause_asr_service,
)
from asr_bench.adapters.docker_vllm_adapter import build_docker_vllm_command
from asr_bench.adapters.faster_whisper_adapter import build_faster_whisper_command
from asr_bench.adapters.transformers_adapter import resolve_transformers_overlay
from asr_bench.adapters.vllm_adapter import LoopbackHttpTranscriber, build_vllm_command
from asr_bench.runner import format_markdown_summary, run_benchmark, write_json_atomic
from asr_bench.schema import (
    ModelSpec,
    PromptClip,
    load_dataset,
    load_models_catalog,
    validate_results_payload,
)
from scripts.update_benchmark import update_benchmark

REPO_ROOT = Path(__file__).resolve().parents[1]
FAKE_HW = lambda idx: {"gpu_name": "RTX 3090", "gpu_vram_total_mib": 24576, "gpu_index": idx}  # noqa: E731


def _write_wav(path: Path, *, duration_s: float = 0.5, sample_rate: int = 16000, channels: int = 1) -> None:
    nframes = int(duration_s * sample_rate)
    samples = struct.pack(f"<{nframes * channels}h", *([1000] * (nframes * channels)))
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(samples)


class _StubAdapter(BaseAdapter):
    engine = "vllm"

    def __init__(self, responses: dict[str, dict[str, str]], latencies: dict[str, float] | None = None, fail_ids: set[str] | None = None) -> None:
        self.responses = responses
        self.latencies = latencies or {}
        self.fail_ids = fail_ids or set()
        self.calls: list[str] = []

    def run(self, spec: ModelSpec, clips, ctx: AdapterContext) -> AdapterRunResult:
        self.calls.append(spec.model_id)
        if spec.model_id in self.fail_ids:
            raise RuntimeError("Simulated crash at /home/alice/model.bin with hf_secretToken123456")
        lat = self.latencies.get(spec.model_id, 120.0)
        clip_map = self.responses.get(spec.model_id, {})
        per_clip = [
            {
                "id": c.id,
                "hypothesis": clip_map.get(c.id, c.reference),
                "p50_ms": lat,
                "latencies_ms": [lat, lat + 5.0, lat - 5.0][: ctx.repeats],
            }
            for c in clips
        ]
        return AdapterRunResult("0.9.0-test", 3.5, 4096, per_clip)


class TestLoadersAndValidation(unittest.TestCase):
    def test_load_dataset_rich_minimal_and_bare_wavs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            rich_dir = root / "rich"
            rich_dir.mkdir()
            _write_wav(rich_dir / "en_01.wav")
            rich_row = {
                "id": "en_01", "wav": "en_01.wav", "category": "en_code", "language": "en",
                "reference": "Run cargo clippy.", "expected_terms": ["cargo clippy"],
                "pause_expected": False, "duration_s": 0.5, "sample_rate": 16000,
                "rms": 0.04, "peak": 0.5, "clipped": False, "mic": "openrayneo.channel1",
                "speaker_id": "speaker_01", "created_at": "2026-12-08T19:00:00+00:00",
            }
            (rich_dir / "manifest.jsonl").write_text(json.dumps(rich_row) + "\n", encoding="utf-8")
            rich_clips = load_dataset(rich_dir)
            self.assertEqual(len(rich_clips), 1)
            c = rich_clips[0]
            self.assertEqual((c.category, c.expected_terms, c.wav), ("en_code", ["cargo clippy"], "en_01.wav"))
            serialized = json.dumps(c.to_dict()) + json.dumps(dataclasses.asdict(c)) + repr(c)
            self.assertNotIn(str(root), serialized)
            self.assertTrue(c.read_pcm())

            min_dir = root / "minimal"
            min_dir.mkdir()
            _write_wav(min_dir / "20261208_001.wav")
            min_row = {"id": "20261208_001", "wav": "20261208_001.wav", "duration_s": 0.5, "sample_rate": 16000}
            (min_dir / "manifest.jsonl").write_text(json.dumps(min_row) + "\n", encoding="utf-8")
            min_clips = load_dataset(min_dir)
            self.assertEqual(
                (min_clips[0].category, min_clips[0].expected_terms, min_clips[0].pause_expected, min_clips[0].reference),
                ("uncategorized", [], False, ""),
            )

            bare_dir = root / "bare"
            bare_dir.mkdir()
            _write_wav(bare_dir / "clip_b.wav")
            _write_wav(bare_dir / "clip_a.wav")
            _write_wav(bare_dir / "bad_48k.wav", sample_rate=48000)
            bare_clips = load_dataset(bare_dir)
            self.assertEqual([x.id for x in bare_clips], ["clip_a", "clip_b"])
            self.assertEqual(bare_clips[0].category, "uncategorized")

    def test_models_catalog_yaml_and_stdlib_fallback_match(self) -> None:
        catalog_path = REPO_ROOT / "models.yaml"
        loaded_default = load_models_catalog(catalog_path)
        loaded_fallback = load_models_catalog(catalog_path, force_fallback=True)
        self.assertEqual(loaded_default, loaded_fallback)
        by_id = {m.model_id: m for m in loaded_default}
        for required in (
            "qwen3-asr-0.6b", "qwen3-asr-1.7b", "glm-asr-nano", "faster-whisper-turbo",
            "cohere-transcribe-2.0", "cohere-transcribe-2.0-clean", "cohere-transcribe-2.0-nano",
            "cohere-transcribe-2.0-vllm-docker", "parakeet-tdt-0.6b-v3",
        ):
            self.assertIn(required, by_id)
        self.assertFalse(by_id["cohere-transcribe-2.0-vllm-docker"].enabled)
        self.assertFalse(by_id["parakeet-tdt-0.6b-v3"].enabled)
        self.assertEqual(
            by_id["parakeet-tdt-0.6b-v3"].engine_args["providers"],
            ["CUDAExecutionProvider", "CPUExecutionProvider"],
        )

    def test_validate_results_payload_rejects_host_paths_and_tokens(self) -> None:
        clip = PromptClip(id="c1", wav="c1.wav", category="en_code", language="en", reference="Run pytest.", duration_s=1.0)
        spec = ModelSpec("m1", "Model 1", "org/m1", "vllm")
        report = run_benchmark(
            [clip], [spec], dataset_name="test-set", skip_service_pause=True,
            adapter_resolver=lambda _: _StubAdapter({"m1": {"c1": "Run pytest."}}),
            hardware_probe=FAKE_HW, log_fn=lambda _: None,
        )
        validate_results_payload(report)

        bad_home = copy.deepcopy(report)
        bad_home["models"][0]["clips"][0]["hypothesis"] = "File at /home/alice/secret.wav"
        with self.assertRaises(ValueError):
            validate_results_payload(bad_home)

        bad_token = copy.deepcopy(report)
        bad_token["models"][0]["error"] = "auth failed with hf_SuperSecretToken999"
        with self.assertRaises(ValueError):
            validate_results_payload(bad_token)


class TestServiceGuardAndRunner(unittest.TestCase):
    def test_service_pause_restores_in_finally_and_noops_when_inactive(self) -> None:
        actions: list[tuple[str, str]] = []
        with self.assertRaises(RuntimeError):
            with pause_asr_service(
                unit="openrayneo-asr-vllm.service", settle_s=0.0,
                check_fn=lambda _: True, set_fn=lambda u, a: actions.append((u, a)),
            ):
                raise RuntimeError("boom during adapter run")
        self.assertEqual(actions, [("openrayneo-asr-vllm.service", "stop"), ("openrayneo-asr-vllm.service", "start")])

        actions.clear()
        with pause_asr_service(settle_s=0.0, check_fn=lambda _: False, set_fn=lambda u, a: actions.append((u, a))) as active:
            self.assertFalse(active)
        self.assertEqual(actions, [])

    def test_runner_restores_service_even_when_adapter_throws(self) -> None:
        actions: list[str] = []

        def fake_pauser(*, skip: bool = False):
            return pause_asr_service(skip=skip, settle_s=0.0, check_fn=lambda _: True, set_fn=lambda _u, a: actions.append(a))

        clip = PromptClip(id="c1", wav="c1.wav", category="en_code", language="en", reference="Run pytest.", duration_s=1.0)
        specs = [
            ModelSpec("bad-model", "Bad Model", "org/bad", "vllm"),
            ModelSpec("good-model", "Good Model", "org/good", "vllm"),
        ]
        stub = _StubAdapter({"good-model": {"c1": "Run pytest."}}, fail_ids={"bad-model"})
        report = run_benchmark(
            [clip], specs, dataset_name="test-ds",
            adapter_resolver=lambda _: stub, service_pauser=fake_pauser,
            hardware_probe=FAKE_HW, log_fn=lambda _: None,
        )
        self.assertEqual(actions, ["stop", "start"])
        self.assertEqual([m["model_id"] for m in report["models"]], ["good-model", "bad-model"])
        self.assertNotIn("/home/", report["models"][1]["error"])
        self.assertNotIn("hf_secret", report["models"][1]["error"])
        self.assertIn("Good Model", format_markdown_summary(report))

        actions.clear()
        with self.assertRaises(RuntimeError):
            run_benchmark(
                [clip], [specs[0]], dataset_name="test-ds", fail_fast=True,
                adapter_resolver=lambda _: stub, service_pauser=fake_pauser,
                hardware_probe=FAKE_HW, log_fn=lambda _: None,
            )
        self.assertEqual(actions, ["stop", "start"])


class TestIncrementalUpdater(unittest.TestCase):
    def test_skips_existing_adds_new_force_reruns_and_syncs_space(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ds_dir = root / "ds"
            ds_dir.mkdir()
            _write_wav(ds_dir / "c1.wav", duration_s=1.0)
            row = {
                "id": "c1", "wav": "c1.wav", "category": "en_code", "language": "en",
                "reference": "Run cargo clippy now", "expected_terms": ["cargo clippy"], "pause_expected": False,
            }
            (ds_dir / "manifest.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")

            models_yaml = root / "models.yaml"
            models_yaml.write_text(
                "models:\n"
                "  - model_id: slow-accurate\n"
                "    display_name: Slow Accurate\n"
                "    hf_repo: org/slow-accurate\n"
                "    engine: vllm\n"
                "    enabled: true\n"
                "  - model_id: fast-typo\n"
                "    display_name: Fast Typo\n"
                "    hf_repo: org/fast-typo\n"
                "    engine: transformers\n"
                "    enabled: true\n",
                encoding="utf-8",
            )
            results_path = root / "results" / "results.json"
            space_path = root / "space" / "data" / "results.json"

            stub1 = _StubAdapter({"fast-typo": {"c1": "Run cargo test now"}}, latencies={"fast-typo": 80.0})
            out1 = update_benchmark(
                ds_dir, models_config=models_yaml, results_path=results_path, requested_models=["fast-typo"],
                skip_service_pause=True, adapter_resolver=lambda _: stub1, hardware_probe=FAKE_HW, log_fn=lambda _: None,
            )
            self.assertEqual(out1.ran_models, ["fast-typo"])

            stub2 = _StubAdapter(
                {"slow-accurate": {"c1": "Run cargo clippy now"}, "fast-typo": {"c1": "SHOULD NOT RUN"}},
                latencies={"slow-accurate": 180.0},
            )
            out2 = update_benchmark(
                ds_dir, models_config=models_yaml, results_path=results_path, sync_space=space_path,
                skip_service_pause=True, adapter_resolver=lambda _: stub2, hardware_probe=FAKE_HW, log_fn=lambda _: None,
            )
            self.assertEqual((out2.ran_models, out2.skipped_models, stub2.calls), (["slow-accurate"], ["fast-typo"], ["slow-accurate"]))
            self.assertEqual([m["model_id"] for m in out2.report["models"]], ["slow-accurate", "fast-typo"])
            self.assertEqual(
                json.loads(results_path.read_text(encoding="utf-8")),
                json.loads(space_path.read_text(encoding="utf-8")),
            )

            stub3 = _StubAdapter({"fast-typo": {"c1": "Run cargo clippy now"}}, latencies={"fast-typo": 75.0})
            out3 = update_benchmark(
                ds_dir, models_config=models_yaml, results_path=results_path, requested_models=["fast-typo"],
                force=True, skip_service_pause=True, adapter_resolver=lambda _: stub3,
                hardware_probe=FAKE_HW, log_fn=lambda _: None,
            )
            self.assertEqual(out3.ran_models, ["fast-typo"])
            self.assertEqual([m["model_id"] for m in out3.report["models"]], ["fast-typo", "slow-accurate"])


class TestAdaptersHermetic(unittest.TestCase):
    def test_loopback_transcriber_and_command_builders(self) -> None:
        with self.assertRaises(ValueError):
            LoopbackHttpTranscriber("https://example.com/v1/audio/transcriptions", "m")

        class _Handler(http.server.BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                body = self.rfile.read(int(self.headers.get("Content-Length", "0")))
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                ok = b'name="file"' in body and b"Qwen/Qwen3-ASR-0.6B" in body
                self.wfile.write(json.dumps({"text": "ok transcript" if ok else "bad"}).encode("utf-8"))

            def log_message(self, fmt, *args) -> None:
                pass

        server = http.server.HTTPServer(("127.0.0.1", 0), _Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            tx = LoopbackHttpTranscriber(
                f"http://127.0.0.1:{server.server_address[1]}/v1/audio/transcriptions",
                "Qwen/Qwen3-ASR-0.6B",
            )
            self.assertEqual(tx.transcribe_wav(b"RIFFfakewav"), "ok transcript")
        finally:
            server.shutdown()
            server.server_close()

        vllm_spec = ModelSpec("q", "Q", "Qwen/Qwen3-ASR-0.6B", "vllm", engine_args={"max_model_len": 4096})
        vllm_cmd = build_vllm_command(Path("/usr/bin/vllm"), vllm_spec, 8011)
        self.assertEqual((vllm_cmd[3:7]), ["--host", "127.0.0.1", "--port", "8011"])

        fw_spec = ModelSpec("fw", "FW", "Systran/faster-whisper-large-v3-turbo", "faster-whisper")
        with mock.patch("asr_bench.adapters.faster_whisper_adapter.shutil.which", return_value="/usr/bin/uv"):
            fw_cmd = build_faster_whisper_command(fw_spec)
        self.assertIn("nvidia-cublas-cu12", fw_cmd)
        self.assertIn("nvidia-cudnn-cu12", fw_cmd)

        docker_spec = ModelSpec(
            "cd", "CD", "CohereLabs/cohere-transcribe-2.0", "docker-vllm", enabled=False,
            engine_args={"image": "vllm/vllm-openai:cohere-asr-v2", "mount_hf_cache": False},
        )
        docker_cmd = build_docker_vllm_command("docker", "asr-bench-test", docker_spec, gpu_id="0", port=8012)
        self.assertIn("127.0.0.1:8012:8000", docker_cmd)

        with tempfile.TemporaryDirectory() as tmp:
            overlay_dir = Path(tmp) / ".tf527"
            overlay_dir.mkdir()
            tf_spec = ModelSpec("cohere", "Cohere", "CohereLabs/cohere-transcribe-2.0", "transformers")
            with mock.patch.dict(os.environ, {"ASR_TRANSFORMERS_OVERLAY": str(overlay_dir)}):
                self.assertEqual(resolve_transformers_overlay(tf_spec), overlay_dir.resolve())

    def test_onnx_missing_docker_cleanup_and_atomic_write(self) -> None:
        clip = PromptClip(id="c1", wav="c1.wav", duration_s=1.0)
        onnx_spec = ModelSpec("parakeet", "Parakeet", "nvidia/parakeet-tdt-0.6b-v3", "onnx-asr", enabled=False)
        with mock.patch("asr_bench.adapters.onnx_adapter._python_has_onnx_asr", return_value=False):
            with self.assertRaises(RuntimeError) as ctx_err:
                OnnxAsrAdapter().run(onnx_spec, [clip], AdapterContext())
            self.assertIn("onnx-asr", str(ctx_err.exception))

        docker_spec = ModelSpec("cd", "CD", "CohereLabs/cohere-transcribe-2.0", "docker-vllm", enabled=False)
        fake_proc = mock.MagicMock(returncode=1)
        fake_proc.poll.return_value = 1
        with (
            mock.patch("asr_bench.adapters.docker_vllm_adapter.check_docker_available", return_value="docker"),
            mock.patch("asr_bench.adapters.docker_vllm_adapter.subprocess.Popen", return_value=fake_proc),
            mock.patch("asr_bench.adapters.docker_vllm_adapter.force_remove_container") as mock_rm,
            mock.patch("asr_bench.adapters.docker_vllm_adapter.time.sleep"),
        ):
            with self.assertRaises(RuntimeError):
                DockerVllmAdapter().run(docker_spec, [clip], AdapterContext(port=8099))
            mock_rm.assert_called_once()

        with tempfile.TemporaryDirectory() as tmp:
            out = write_json_atomic(
                Path(tmp) / "out.json",
                {
                    "schema_version": "1.0", "generated_at": "2026-12-08T19:30:00Z",
                    "dataset": {"name": "d", "clip_count": 0, "total_audio_s": 0.0, "categories": [], "has_references": False},
                    "hardware": {"gpu_name": "RTX 3090", "gpu_vram_total_mib": 24576, "gpu_index": "0"},
                    "models": [],
                },
            )
            self.assertTrue(out.is_file())


if __name__ == "__main__":
    unittest.main()
