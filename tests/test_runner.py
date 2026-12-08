"""Hermetic unit tests for schema loaders, adapters, runner, and incremental updater."""

from __future__ import annotations

import copy, dataclasses, http.server, json, os, signal, socket, struct, subprocess, sys, tempfile, threading, time, unittest, wave
from pathlib import Path
from unittest import mock

from asr_bench.adapters import (
    AdapterContext, AdapterRunResult, BaseAdapter, DockerVllmAdapter, FasterWhisperAdapter,
    OnnxAsrAdapter, VllmAdapter, pause_asr_service, set_service, terminate_process_group,
)
from asr_bench.adapters.base import run_json_worker
from asr_bench.adapters.docker_vllm_adapter import build_docker_vllm_command
from asr_bench.adapters.faster_whisper_adapter import build_faster_whisper_command
from asr_bench.adapters.transformers_adapter import resolve_transformers_overlay
from asr_bench.adapters.vllm_adapter import LoopbackHttpTranscriber, build_vllm_command, wait_for_vllm_ready
from asr_bench.runner import format_markdown_summary, run_benchmark, write_json_atomic
from asr_bench.schema import (
    ModelSpec, PromptClip, check_privacy_decoded, load_dataset, load_models_catalog, validate_results_payload,
)
from scripts.update_benchmark import update_benchmark

REPO_ROOT = Path(__file__).resolve().parents[1]
FAKE_HW = lambda idx: {"gpu_name": "RTX 3090", "gpu_vram_total_mib": 24576, "gpu_index": idx}  # noqa: E731
FAKE_HW_4090 = lambda idx: {"gpu_name": "RTX 4090", "gpu_vram_total_mib": 24576, "gpu_index": idx}  # noqa: E731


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

    def __init__(self, responses: dict[str, dict[str, str]], latencies: dict[str, float] | None = None,
                 fail_ids: set[str] | None = None, on_run=None) -> None:
        self.responses, self.latencies, self.fail_ids, self.on_run = responses, latencies or {}, fail_ids or set(), on_run
        self.calls: list[str] = []

    def run(self, spec: ModelSpec, clips, ctx: AdapterContext) -> AdapterRunResult:
        self.calls.append(spec.model_id)
        if self.on_run is not None:
            self.on_run(spec)
        if spec.model_id in self.fail_ids:
            raise RuntimeError("Crash at /home/alice/model.bin /mnt/x/a.wav with hf_secretToken123456 sk-abc999")
        lat = self.latencies.get(spec.model_id, 120.0)
        clip_map = self.responses.get(spec.model_id, {})
        per_clip = [
            {"id": c.id, "hypothesis": clip_map.get(c.id, c.reference), "p50_ms": lat,
             "latencies_ms": [lat, lat + 5.0, lat - 5.0][: ctx.repeats]}
            for c in clips
        ]
        return AdapterRunResult("0.9.0-test", 3.5, 4096, per_clip)


def _sample_report() -> dict:
    clip = PromptClip(id="c1", wav="c1.wav", category="en_code", language="en", reference="Run pytest.", duration_s=1.0)
    spec = ModelSpec("m1", "Model 1", "org/m1", "vllm")
    return run_benchmark(
        [clip], [spec], dataset_name="test-set", skip_service_pause=True,
        adapter_resolver=lambda _: _StubAdapter({"m1": {"c1": "Run pytest."}}),
        hardware_probe=FAKE_HW, log_fn=lambda _: None,
    )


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
            c = load_dataset(rich_dir)[0]
            self.assertEqual((c.category, c.expected_terms, c.wav), ("en_code", ["cargo clippy"], "en_01.wav"))
            self.assertNotIn(str(root), json.dumps(c.to_dict()) + json.dumps(dataclasses.asdict(c)) + repr(c))
            self.assertTrue(c.read_pcm())

            min_dir = root / "minimal"
            min_dir.mkdir()
            _write_wav(min_dir / "20261208_001.wav")
            (min_dir / "manifest.jsonl").write_text(
                json.dumps({"id": "20261208_001", "wav": "20261208_001.wav", "duration_s": 0.5, "sample_rate": 16000}) + "\n",
                encoding="utf-8",
            )
            mc = load_dataset(min_dir)[0]
            self.assertEqual((mc.category, mc.expected_terms, mc.pause_expected, mc.reference), ("uncategorized", [], False, ""))

            bare_dir = root / "bare"
            bare_dir.mkdir()
            for name, sr in (("clip_b.wav", 16000), ("clip_a.wav", 16000), (".take_clip_a.wav", 16000), ("bad_48k.wav", 48000)):
                _write_wav(bare_dir / name, sample_rate=sr)
            self.assertEqual([x.id for x in load_dataset(bare_dir)], ["clip_a", "clip_b"])

    def test_load_dataset_boundary_and_fail_closed_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            outside = root / "outside.wav"
            _write_wav(outside)

            bare = root / "bare_sym"
            bare.mkdir()
            os.symlink(outside, bare / "escape.wav")
            with self.assertRaises(ValueError):
                load_dataset(bare)

            cases = [
                [{"id": "c1", "wav": "missing.wav"}],
                [{"id": "c1", "wav": "bad_48k.wav"}],
                [{"id": "c1", "wav": "../outside.wav"}],
                [{"id": "c1", "wav": "sym_out.wav"}],
                [{"id": "", "wav": "ok.wav"}],
                [{"id": "../evil", "wav": "ok.wav"}],
                [{"id": "dup", "wav": "ok.wav"}, {"id": "dup", "wav": "ok2.wav"}],
            ]
            for idx, rows in enumerate(cases):
                with self.subTest(case=idx):
                    d = root / f"mf_{idx}"
                    d.mkdir()
                    _write_wav(d / "ok.wav")
                    _write_wav(d / "ok2.wav")
                    _write_wav(d / "bad_48k.wav", sample_rate=48000)
                    os.symlink(outside, d / "sym_out.wav")
                    (d / "manifest.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
                    with self.assertRaises(ValueError):
                        load_dataset(d)

    def test_models_catalog_yaml_and_stdlib_fallback_match(self) -> None:
        catalog_path = REPO_ROOT / "models.yaml"
        loaded_default = load_models_catalog(catalog_path)
        self.assertEqual(loaded_default, load_models_catalog(catalog_path, force_fallback=True))
        by_id = {m.model_id: m for m in loaded_default}
        for required in (
            "qwen3-asr-0.6b", "qwen3-asr-1.7b", "glm-asr-nano", "faster-whisper-turbo",
            "cohere-transcribe-2.0", "cohere-transcribe-2.0-clean", "cohere-transcribe-2.0-nano",
            "cohere-transcribe-2.0-vllm-docker", "parakeet-tdt-0.6b-v3",
        ):
            self.assertIn(required, by_id)
        fw = by_id["faster-whisper-turbo"]
        self.assertEqual(fw.hf_repo, "mobiuslabsgmbh/faster-whisper-large-v3-turbo")
        self.assertEqual(fw.engine_args["model_name"], "mobiuslabsgmbh/faster-whisper-large-v3-turbo")
        self.assertFalse(by_id["cohere-transcribe-2.0-vllm-docker"].enabled)
        self.assertFalse(by_id["parakeet-tdt-0.6b-v3"].enabled)
        self.assertEqual(by_id["parakeet-tdt-0.6b-v3"].engine_args["providers"], ["CUDAExecutionProvider", "CPUExecutionProvider"])

    def test_decoded_privacy_gate_and_strict_results_validator(self) -> None:
        report = _sample_report()
        validate_results_payload(report)

        blind = copy.deepcopy(report)
        blind["dataset"]["has_references"] = False
        blind["models"][0]["metrics"]["mer_pct"] = None
        blind["models"][0]["clips"][0].update({"language": None, "reference": "", "mer_pct": None, "code_switch_retained": None})
        validate_results_payload(blind)

        leaks = [
            "/home/alice/secret.wav", "/Users/bob/a.wav", "/mnt/recordings/c.wav", "/tmp/audio/c.wav",
            "/var/log/a.log", "/root/key", r"C:\Users\bob\a.wav", "alice@example.com", "hf_SuperSecret999",
            "ghp_SecretToken123", "gho_SecretToken456", "sk-SuperSecretKey99", "AIzaSyFakeKey12345",
            "Bearer topSecretJwt", "aa:bb:cc:dd:ee:ff",
        ]
        for secret in leaks:
            with self.subTest(secret_prefix=secret[:6]):
                escaped_decoded = json.loads(json.dumps({"v": secret}).replace("/", r"\/"))
                errs_val = check_privacy_decoded(escaped_decoded)
                errs_key = check_privacy_decoded({secret: "ok"})
                self.assertTrue(errs_val and errs_key)
                for msg in errs_val + errs_key:
                    self.assertNotIn(secret, msg)

        mutations = [
            lambda d: d["models"][0].__setitem__("gpu_name", {"bad": 1}),
            lambda d: d["models"][0]["metrics"].__setitem__("p50_ms", float("nan")),
            lambda d: d["models"][0]["clips"][0]["latencies_ms"].__setitem__(0, float("inf")),
            lambda d: d["dataset"].__setitem__("clip_count", True),
            lambda d: d["models"][0].__setitem__("repeats", True),
            lambda d: d["models"][0]["clips"][0].__setitem__("p50_ms", False),
            lambda d: d["hardware"].pop("gpu_index"),
            lambda d: d["models"][0].__setitem__("engine_version", None),
            lambda d: d["models"][0].__setitem__("peak_vram_mib", 123.4),
        ]
        for idx, mutate in enumerate(mutations):
            with self.subTest(mutation=idx):
                bad = copy.deepcopy(report)
                mutate(bad)
                with self.assertRaises(ValueError):
                    validate_results_payload(bad)

        with tempfile.TemporaryDirectory() as tmp:
            bad_nan = copy.deepcopy(report)
            bad_nan["models"][0]["metrics"]["p50_ms"] = float("nan")
            with self.assertRaises(ValueError):
                write_json_atomic(Path(tmp) / "nan.json", bad_nan)


class TestServiceGuardAndRunner(unittest.TestCase):
    def test_pause_service_restores_on_error_sleep_interrupt_sigterm_and_checks_rc(self) -> None:
        actions: list[tuple[str, str]] = []
        with self.assertRaises(RuntimeError):
            with pause_asr_service(unit="svc", settle_s=0.0, check_fn=lambda _: True, set_fn=lambda u, a: actions.append((u, a))):
                raise RuntimeError("boom during adapter run")
        self.assertEqual(actions, [("svc", "stop"), ("svc", "start")])

        actions.clear()
        with self.assertRaises(KeyboardInterrupt):
            with pause_asr_service(
                unit="svc", settle_s=1.0, check_fn=lambda _: True, set_fn=lambda u, a: actions.append((u, a)),
                sleep_fn=lambda _s: (_ for _ in ()).throw(KeyboardInterrupt()),
            ):
                pass
        self.assertEqual(actions, [("svc", "stop"), ("svc", "start")])

        actions.clear()
        prev_handler = signal.getsignal(signal.SIGTERM)
        with self.assertRaises(SystemExit) as exit_ctx:
            with pause_asr_service(unit="svc", settle_s=0.0, check_fn=lambda _: True, set_fn=lambda u, a: actions.append((u, a))):
                os.kill(os.getpid(), signal.SIGTERM)
        self.assertEqual((exit_ctx.exception.code, actions, signal.getsignal(signal.SIGTERM)),
                         (143, [("svc", "stop"), ("svc", "start")], prev_handler))

        actions.clear()
        with pause_asr_service(settle_s=0.0, check_fn=lambda _: False, set_fn=lambda u, a: actions.append((u, a))) as active:
            self.assertFalse(active)
        self.assertEqual(actions, [])

        fake_fail = subprocess.CompletedProcess(["systemctl"], 1, stdout="", stderr="start failed")
        with mock.patch("asr_bench.adapters.base.subprocess.run", return_value=fake_fail):
            with self.assertRaises(RuntimeError):
                set_service("svc", "start")

    def test_runner_restores_service_even_when_adapter_throws(self) -> None:
        actions: list[str] = []
        fake_pauser = lambda *, skip=False: pause_asr_service(  # noqa: E731
            skip=skip, settle_s=0.0, check_fn=lambda _: True, set_fn=lambda _u, a: actions.append(a)
        )
        clip = PromptClip(id="c1", wav="c1.wav", category="en_code", language="en", reference="Run pytest.", duration_s=1.0)
        specs = [ModelSpec("bad-model", "Bad Model", "org/bad", "vllm"), ModelSpec("good-model", "Good Model", "org/good", "vllm")]
        stub = _StubAdapter({"good-model": {"c1": "Run pytest."}}, fail_ids={"bad-model"})
        report = run_benchmark(
            [clip], specs, dataset_name="test-ds", adapter_resolver=lambda _: stub,
            service_pauser=fake_pauser, hardware_probe=FAKE_HW, log_fn=lambda _: None,
        )
        self.assertEqual((actions, [m["model_id"] for m in report["models"]]), (["stop", "start"], ["good-model", "bad-model"]))
        self.assertEqual(check_privacy_decoded(report), [])
        self.assertIn("Good Model", format_markdown_summary(report))


class TestIncrementalUpdater(unittest.TestCase):
    def _write_ds(self, ds_dir: Path, rows: list[dict], duration_s: float = 1.0) -> None:
        ds_dir.mkdir(parents=True, exist_ok=True)
        for row in rows:
            _write_wav(ds_dir / row["wav"], duration_s=duration_s)
        (ds_dir / "manifest.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    def test_skips_force_invalidates_and_merges_concurrently(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ds1 = root / "ds1"
            self._write_ds(ds1, [{"id": "c1", "wav": "c1.wav", "category": "en_code", "language": "en",
                                  "reference": "Run cargo clippy now", "expected_terms": ["cargo clippy"]}])
            models_yaml = root / "models.yaml"
            base_yaml = (
                "models:\n"
                "  - model_id: slow-accurate\n    display_name: Slow Accurate\n    hf_repo: org/slow-accurate\n"
                "    engine: vllm\n    enabled: true\n    engine_args:\n      max_model_len: 4096\n"
                "  - model_id: fast-typo\n    display_name: Fast Typo\n    hf_repo: org/fast-typo\n"
                "    engine: transformers\n    enabled: true\n"
            )
            models_yaml.write_text(base_yaml, encoding="utf-8")
            results_path, space_path = root / "results" / "results.json", root / "space" / "data" / "results.json"

            out1 = update_benchmark(
                ds1, models_config=models_yaml, results_path=results_path, requested_models=["fast-typo"],
                skip_service_pause=True, adapter_resolver=lambda _: _StubAdapter({"fast-typo": {"c1": "Run cargo test now"}}, {"fast-typo": 80.0}),
                hardware_probe=FAKE_HW, log_fn=lambda _: None,
            )
            self.assertEqual(out1.ran_models, ["fast-typo"])

            out2 = update_benchmark(
                ds1, models_config=models_yaml, results_path=results_path, sync_space=space_path, skip_service_pause=True,
                adapter_resolver=lambda _: _StubAdapter({"slow-accurate": {"c1": "Run cargo clippy now"}}, {"slow-accurate": 180.0}),
                hardware_probe=FAKE_HW, log_fn=lambda _: None,
            )
            self.assertEqual((out2.ran_models, out2.skipped_models), (["slow-accurate"], ["fast-typo"]))
            self.assertEqual(json.loads(results_path.read_text("utf-8")), json.loads(space_path.read_text("utf-8")))

            out_force = update_benchmark(
                ds1, models_config=models_yaml, results_path=results_path, requested_models=["fast-typo"], force=True,
                skip_service_pause=True, adapter_resolver=lambda _: _StubAdapter({"fast-typo": {"c1": "Run cargo clippy now"}}, {"fast-typo": 75.0}),
                hardware_probe=FAKE_HW, log_fn=lambda _: None,
            )
            self.assertEqual((out_force.ran_models, [m["model_id"] for m in out_force.report["models"]]),
                             (["fast-typo"], ["fast-typo", "slow-accurate"]))

            # Config change (engine_args) invalidates slow-accurate only; hardware change invalidates fast-typo
            models_yaml.write_text(base_yaml.replace("4096", "8192"), encoding="utf-8")
            out_cfg = update_benchmark(
                ds1, models_config=models_yaml, results_path=results_path, skip_service_pause=True,
                adapter_resolver=lambda _: _StubAdapter({"slow-accurate": {"c1": "Run cargo clippy now"}}),
                hardware_probe=FAKE_HW, log_fn=lambda _: None,
            )
            self.assertEqual((out_cfg.ran_models, out_cfg.skipped_models), (["slow-accurate"], ["fast-typo"]))

            out_hw = update_benchmark(
                ds1, models_config=models_yaml, results_path=results_path, requested_models=["fast-typo"], skip_service_pause=True,
                adapter_resolver=lambda _: _StubAdapter({"fast-typo": {"c1": "Run cargo clippy now"}}),
                hardware_probe=FAKE_HW_4090, log_fn=lambda _: None,
            )
            self.assertEqual(out_hw.ran_models, ["fast-typo"])

            # Dataset change (2 clips vs 1) reruns and drops stale 1-clip models
            ds2 = root / "ds2"
            self._write_ds(ds2, [
                {"id": "c1", "wav": "c1.wav", "category": "en_code", "language": "en", "reference": "One"},
                {"id": "c2", "wav": "c2.wav", "category": "en_code", "language": "en", "reference": "Two"},
            ])
            out_ds = update_benchmark(
                ds2, models_config=models_yaml, results_path=results_path, requested_models=["fast-typo"], skip_service_pause=True,
                adapter_resolver=lambda _: _StubAdapter({"fast-typo": {"c1": "One", "c2": "Two"}}),
                hardware_probe=FAKE_HW, log_fn=lambda _: None,
            )
            self.assertEqual((out_ds.ran_models, [m["model_id"] for m in out_ds.report["models"]], len(out_ds.report["models"][0]["clips"])),
                             (["fast-typo"], ["fast-typo"], 2))

            # Two concurrent updaters preserve BOTH models via flock + re-read under lock
            conc_path = root / "results" / "concurrent.json"
            barrier, errors = threading.Barrier(2, timeout=5.0), []

            def _worker(model_id: str) -> None:
                try:
                    stub = _StubAdapter({model_id: {"c1": "Run cargo clippy now"}}, on_run=lambda _s: barrier.wait())
                    update_benchmark(
                        ds1, models_config=models_yaml, results_path=conc_path, requested_models=[model_id],
                        skip_service_pause=True, adapter_resolver=lambda _: stub, hardware_probe=FAKE_HW, log_fn=lambda _: None,
                    )
                except BaseException as exc:
                    errors.append(exc)

            threads = [threading.Thread(target=_worker, args=(mid,)) for mid in ("slow-accurate", "fast-typo")]
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=10.0)
            self.assertEqual(errors, [])
            self.assertEqual({m["model_id"] for m in json.loads(conc_path.read_text("utf-8"))["models"]}, {"slow-accurate", "fast-typo"})


class TestAdaptersHermetic(unittest.TestCase):
    def test_vllm_port_guard_api_key_auth_and_model_verification(self) -> None:
        with self.assertRaises(ValueError):
            LoopbackHttpTranscriber("https://example.com/v1/audio/transcriptions", "m")

        state = {"require_auth": True, "api_key": "nonce-xyz-123", "model": "Qwen/Qwen3-ASR-0.6B"}

        class _Handler(http.server.BaseHTTPRequestHandler):
            def _auth(self) -> bool:
                return not state["require_auth"] or self.headers.get("Authorization") == f"Bearer {state['api_key']}"

            def do_GET(self) -> None:
                if not self._auth():
                    self.send_response(401); self.end_headers(); return
                self.send_response(200); self.send_header("Content-Type", "application/json"); self.end_headers()
                self.wfile.write(json.dumps({"data": [{"id": state["model"]}]}).encode("utf-8"))

            def do_POST(self) -> None:
                if not self._auth():
                    self.send_response(401); self.end_headers(); return
                body = self.rfile.read(int(self.headers.get("Content-Length", "0")))
                self.send_response(200); self.send_header("Content-Type", "application/json"); self.end_headers()
                ok = b'name="file"' in body and state["model"].encode("utf-8") in body
                self.wfile.write(json.dumps({"text": "ok transcript" if ok else "bad"}).encode("utf-8"))

            def log_message(self, fmt, *args) -> None:
                pass

        server = http.server.HTTPServer(("127.0.0.1", 0), _Handler)
        port = server.server_address[1]
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            alive_proc = mock.MagicMock()
            alive_proc.poll.return_value = None
            clip = PromptClip(id="c1", wav="c1.wav", duration_s=1.0)
            vspec = ModelSpec("q", "Q", "Qwen/Qwen3-ASR-0.6B", "vllm")
            dspec = ModelSpec("cd", "CD", "CohereLabs/cohere-transcribe-2.0", "docker-vllm", enabled=False)

            with mock.patch("asr_bench.adapters.vllm_adapter.resolve_vllm_binary", return_value=Path("/usr/bin/vllm")):
                with mock.patch("asr_bench.adapters.vllm_adapter.subprocess.Popen") as popen_mock:
                    with self.assertRaises(RuntimeError):
                        VllmAdapter().run(vspec, [clip], AdapterContext(port=port))
                    popen_mock.assert_not_called()
            with mock.patch("asr_bench.adapters.docker_vllm_adapter.check_docker_available", return_value="docker"):
                with mock.patch("asr_bench.adapters.docker_vllm_adapter.subprocess.Popen") as popen_mock:
                    with self.assertRaises(RuntimeError):
                        DockerVllmAdapter().run(dspec, [clip], AdapterContext(port=port))
                    popen_mock.assert_not_called()

            wait_for_vllm_ready(port, alive_proc, expected_model=state["model"], api_key=state["api_key"], timeout_s=3.0)
            for kwargs in (
                {"expected_model": "other/model", "api_key": state["api_key"]},
                {"expected_model": state["model"], "api_key": "wrong-key"},
            ):
                with self.assertRaises(RuntimeError):
                    wait_for_vllm_ready(port, alive_proc, timeout_s=2.0, **kwargs)
            state["require_auth"] = False
            with self.assertRaises(RuntimeError):
                wait_for_vllm_ready(port, alive_proc, expected_model=state["model"], api_key=state["api_key"], timeout_s=2.0)

            state["require_auth"] = True
            tx = LoopbackHttpTranscriber(f"http://127.0.0.1:{port}/v1/audio/transcriptions", state["model"], api_key=state["api_key"])
            self.assertEqual(tx.transcribe_wav(b"RIFFfakewav"), "ok transcript")
        finally:
            server.shutdown(); server.server_close()

        vcmd = build_vllm_command(Path("/usr/bin/vllm"), ModelSpec("q", "Q", "Qwen/Qwen3-ASR-0.6B", "vllm"), 8011, api_key="k1")
        dcmd = build_docker_vllm_command(
            "docker", "c", ModelSpec("cd", "CD", "CohereLabs/cohere-transcribe-2.0", "docker-vllm", enabled=False, engine_args={"mount_hf_cache": False}),
            gpu_id="0", port=8012, api_key="k2",
        )
        self.assertEqual((vcmd[-2:], dcmd[-2:]), (["--api-key", "k1"], ["--api-key", "k2"]))
        self.assertIn("127.0.0.1:8012:8000", dcmd)

    def test_process_group_cleanup_kills_grandchildren_on_timeout_and_dead_leader(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pid1, pid2 = Path(tmp) / "gc1.pid", Path(tmp) / "gc2.pid"
            hang_cmd = (
                "import pathlib, subprocess, sys, time; "
                "p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)']); "
                f"pathlib.Path({str(pid1)!r}).write_text(str(p.pid)); time.sleep(30)"
            )
            with self.assertRaises(RuntimeError):
                run_json_worker([sys.executable, "-c", hang_cmd], {}, env=os.environ, gpu_id="0", timeout_s=0.4, grace_s=0.3)
            with self.assertRaises(ProcessLookupError):
                os.kill(int(pid1.read_text("utf-8").strip()), 0)

            exit_cmd = (
                "import os, pathlib, subprocess, sys; "
                "p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)']); "
                f"pathlib.Path({str(pid2)!r}).write_text(str(p.pid)); os._exit(0)"
            )
            proc = subprocess.Popen([sys.executable, "-c", exit_cmd], start_new_session=True)
            proc.wait(timeout=3.0)
            deadline = time.monotonic() + 2.0
            while not pid2.is_file() and time.monotonic() < deadline:
                time.sleep(0.02)
            gc_pid2 = int(pid2.read_text("utf-8").strip())
            os.kill(gc_pid2, 0)
            terminate_process_group(proc, timeout_s=0.5)
            with self.assertRaises(ProcessLookupError):
                os.kill(gc_pid2, 0)

    def test_faster_whisper_defaults_to_hf_repo_and_transcribes_220ms_clip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            stub_pkg = root / "stubs"
            stub_pkg.mkdir()
            (stub_pkg / "numpy.py").write_text(
                "import array\nfloat32 = float\nclass _A(list):\n"
                "    def astype(self, _): return _A([float(x) for x in self])\n"
                "    def __truediv__(self, v): return [x / v for x in self]\n"
                "def frombuffer(b, dtype='<i2'): a = array.array('h'); a.frombytes(b); return _A(a)\n",
                encoding="utf-8",
            )
            (stub_pkg / "faster_whisper.py").write_text(
                "from types import SimpleNamespace\n__version__ = '1.1.0-stub'\nclass WhisperModel:\n"
                "    def __init__(self, model_name, **kw): self.model_name = model_name\n"
                "    def transcribe(self, audio, **kw): return [SimpleNamespace(text=f'Bye:{self.model_name}:{len(audio)}')], None\n",
                encoding="utf-8",
            )
            wav_path = root / "bye_220ms.wav"
            _write_wav(wav_path, duration_s=0.22)
            clip = PromptClip(id="bye_220ms", wav="bye_220ms.wav", duration_s=0.22).attach_source_path(wav_path)
            spec = ModelSpec("fw-custom", "FW Custom", "org/custom-whisper-ct2", "faster-whisper",
                             engine_args={"python_bin": sys.executable, "device": "cpu"})
            with mock.patch.dict(os.environ, {"PYTHONPATH": str(stub_pkg)}):
                res = FasterWhisperAdapter().run(spec, [clip], AdapterContext(repeats=2))
            self.assertEqual(res.per_clip[0]["hypothesis"], f"Bye:org/custom-whisper-ct2:{int(0.22 * 16000)}")
            self.assertEqual(len(res.per_clip[0]["latencies_ms"]), 2)

        fw_spec = ModelSpec("fw", "FW", "mobiuslabsgmbh/faster-whisper-large-v3-turbo", "faster-whisper")
        with mock.patch("asr_bench.adapters.faster_whisper_adapter.shutil.which", return_value="/usr/bin/uv"):
            fw_cmd = build_faster_whisper_command(fw_spec)
        self.assertIn("nvidia-cublas-cu12", fw_cmd)
        self.assertIn("nvidia-cudnn-cu12", fw_cmd)

    def test_overlay_onnx_missing_docker_cleanup_and_atomic_write(self) -> None:
        clip = PromptClip(id="c1", wav="c1.wav", duration_s=1.0)
        with tempfile.TemporaryDirectory() as tmp:
            overlay_dir = Path(tmp) / ".tf527"
            overlay_dir.mkdir()
            with mock.patch.dict(os.environ, {"ASR_TRANSFORMERS_OVERLAY": str(overlay_dir)}):
                self.assertEqual(resolve_transformers_overlay(ModelSpec("c", "C", "CohereLabs/cohere-transcribe-2.0", "transformers")),
                                 overlay_dir.resolve())

        with mock.patch("asr_bench.adapters.onnx_adapter._python_has_onnx_asr", return_value=False):
            with self.assertRaises(RuntimeError) as ctx_err:
                OnnxAsrAdapter().run(ModelSpec("p", "P", "nvidia/parakeet-tdt-0.6b-v3", "onnx-asr", enabled=False), [clip], AdapterContext())
            self.assertIn("onnx-asr", str(ctx_err.exception))

        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", 0))
            free_port = s.getsockname()[1]
        fake_proc = mock.MagicMock(returncode=1)
        fake_proc.poll.return_value = 1
        with (
            mock.patch("asr_bench.adapters.docker_vllm_adapter.check_docker_available", return_value="docker"),
            mock.patch("asr_bench.adapters.docker_vllm_adapter.subprocess.Popen", return_value=fake_proc),
            mock.patch("asr_bench.adapters.docker_vllm_adapter.force_remove_container") as mock_rm,
            mock.patch("asr_bench.adapters.docker_vllm_adapter.time.sleep"),
        ):
            with self.assertRaises(RuntimeError):
                DockerVllmAdapter().run(ModelSpec("cd", "CD", "CohereLabs/cohere-transcribe-2.0", "docker-vllm", enabled=False),
                                        [clip], AdapterContext(port=free_port))
            mock_rm.assert_called_once()

        with tempfile.TemporaryDirectory() as tmp:
            out = write_json_atomic(
                Path(tmp) / "out.json",
                {"schema_version": "1.0", "generated_at": "2026-12-08T19:30:00Z",
                 "dataset": {"name": "d", "clip_count": 0, "total_audio_s": 0.0, "categories": [], "has_references": False},
                 "hardware": {"gpu_name": "RTX 3090", "gpu_vram_total_mib": 24576, "gpu_index": "0"}, "models": []},
            )
            self.assertTrue(out.is_file())


if __name__ == "__main__":
    unittest.main()
