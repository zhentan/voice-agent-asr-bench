"""Hermetic unit tests for schema loaders, adapters, runner, and incremental updater."""

from __future__ import annotations

import copy, dataclasses, http.server, json, os, signal, socket, struct, subprocess, sys, tempfile, threading, time, unittest, wave
from pathlib import Path
from unittest import mock

from asr_bench.adapters import (
    AdapterContext, AdapterRunResult, BaseAdapter, DockerVllmAdapter, FasterWhisperAdapter,
    OnnxAsrAdapter, VllmAdapter, pause_asr_service, sanitize_error_text, set_service, terminate_process_group,
)
from asr_bench.adapters.base import run_json_worker
from asr_bench.adapters.docker_vllm_adapter import build_docker_vllm_command
from asr_bench.adapters.faster_whisper_adapter import build_faster_whisper_command
from asr_bench.adapters.transformers_adapter import resolve_transformers_overlay
from asr_bench.adapters.vllm_adapter import (
    LoopbackHttpTranscriber,
    build_vllm_command,
    ensure_loopback_port_available,
    wait_for_vllm_ready,
)
from asr_bench.runner import (
    destination_lock,
    format_markdown_summary,
    run_benchmark,
    write_json_atomic,
    write_results_json,
)
from asr_bench.schema import (
    ModelSpec,
    PromptClip,
    check_privacy_decoded,
    compute_dataset_fingerprint,
    find_payload_errors,
    inspect_wav_file,
    load_dataset,
    load_models_catalog,
    validate_results_payload,
)
from scripts.update_benchmark import update_benchmark

REPO_ROOT = Path(__file__).resolve().parents[1]
FAKE_HW = lambda idx: {"gpu_name": "RTX 3090", "gpu_vram_total_mib": 24576, "gpu_index": idx}  # noqa: E731
FAKE_HW_3090_12G = lambda idx: {"gpu_name": "RTX 3090", "gpu_vram_total_mib": 12288, "gpu_index": idx}  # noqa: E731
FAKE_HW_4090 = lambda idx: {"gpu_name": "RTX 4090", "gpu_vram_total_mib": 24576, "gpu_index": idx}  # noqa: E731
FAKE_HW_UNKNOWN = lambda idx: {"gpu_name": "unknown", "gpu_vram_total_mib": None, "gpu_index": idx}  # noqa: E731


def _write_wav(
    path: Path,
    *,
    duration_s: float = 0.5,
    sample_rate: int = 16000,
    channels: int = 1,
    amplitude: int = 1000,
) -> None:
    nframes = int(duration_s * sample_rate)
    samples = struct.pack(f"<{nframes * channels}h", *([amplitude] * (nframes * channels)))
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
            # Item #8: visible symlink pointing to a hidden .take_*.wav or hidden subdir must be skipped
            os.symlink(bare_dir / ".take_clip_a.wav", bare_dir / "visible_take_link.wav")
            hidden_sub = bare_dir / ".staging"
            hidden_sub.mkdir()
            _write_wav(hidden_sub / "draft.wav", sample_rate=16000)
            os.symlink(hidden_sub / "draft.wav", bare_dir / "visible_staged_link.wav")
            self.assertEqual([x.id for x in load_dataset(bare_dir)], ["clip_a", "clip_b"])

    def test_truncated_wav_and_strict_expected_terms_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            trunc = root / "truncated.wav"
            _write_wav(trunc, duration_s=0.5)
            raw = trunc.read_bytes()
            trunc.write_bytes(raw[:-200])
            self.assertIsNone(inspect_wav_file(trunc))

            # Manifest mode rejects truncated WAV immediately
            mf_dir = root / "mf_trunc"
            mf_dir.mkdir()
            (mf_dir / "truncated.wav").write_bytes(raw[:-200])
            (mf_dir / "manifest.jsonl").write_text(
                json.dumps({"id": "t1", "wav": "truncated.wav"}) + "\n",
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                load_dataset(mf_dir)

            # Bare-dir mode excludes truncated WAV
            bare = root / "bare_trunc"
            bare.mkdir()
            (bare / "truncated.wav").write_bytes(raw[:-200])
            _write_wav(bare / "good.wav", duration_s=0.5)
            self.assertEqual([c.id for c in load_dataset(bare)], ["good"])

            # PromptClip.read_pcm and read_wav_bytes reject truncated WAVs directly
            clip = PromptClip(id="t1", wav="truncated.wav", duration_s=0.5).attach_source_path(trunc)
            with self.assertRaises(ValueError):
                clip.read_pcm()
            with self.assertRaises(ValueError):
                clip.read_wav_bytes()

            # Item #19: expected_terms must be a list of non-empty strings (never a str)
            with self.assertRaises(ValueError):
                PromptClip(id="c1", wav="c1.wav", expected_terms="pytest")  # type: ignore[arg-type]
            for bad_terms in ("pytest", "", [123], ["ok", ""], {"a": 1}, True):
                with self.subTest(bad_terms=bad_terms):
                    d = root / f"terms_{abs(hash(str(bad_terms))) % 100000}"
                    d.mkdir(exist_ok=True)
                    _write_wav(d / "ok.wav")
                    (d / "manifest.jsonl").write_text(
                        json.dumps({"id": "c1", "wav": "ok.wav", "expected_terms": bad_terms}) + "\n",
                        encoding="utf-8",
                    )
                    with self.assertRaises(ValueError):
                        load_dataset(d)
            ok_dir = root / "terms_null"
            ok_dir.mkdir()
            _write_wav(ok_dir / "ok.wav")
            (ok_dir / "manifest.jsonl").write_text(
                json.dumps({"id": "c1", "wav": "ok.wav", "expected_terms": None}) + "\n",
                encoding="utf-8",
            )
            self.assertEqual(load_dataset(ok_dir)[0].expected_terms, [])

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
        self.assertNotIn("model_name", fw.engine_args)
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
            "/home/alice/secret.wav", "/Users/bob/a.wav", "/mnt/recordings/c.wav", "/media/usb/c.wav",
            "/tmp/audio/c.wav", "/var/log/a.log", "/etc/hosts", "/root/key", r"C:\Users\bob\a.wav",
            "C:/Users/bob/a.wav", r"Users\bob\a.wav", "Users/bob/a.wav", r"D:\data\clip.wav",
            "alice@example.com", "hf_SuperSecret999", "ghp_SecretToken123", "gho_SecretToken456",
            "github_pat_SecretToken789", "sk-SuperSecretKey99", "AIzaSyFakeKey12345",
            "AKIA0123456789ABCDEF", "Bearer topSecretJwt", "aa:bb:cc:dd:ee:ff",
        ]
        for secret in leaks:
            with self.subTest(secret_prefix=secret[:8]):
                escaped_decoded = json.loads(json.dumps({"v": secret}).replace("/", r"\/"))
                errs_val = check_privacy_decoded(escaped_decoded)
                errs_key = check_privacy_decoded({secret: "ok"})
                self.assertTrue(errs_val and errs_key)
                for msg in errs_val + errs_key:
                    self.assertNotIn(secret, msg)
                # Item #5: sanitize_error_text redacts complete paths & secrets BEFORE slicing
                sanitized = sanitize_error_text(f"err: {secret} end")
                self.assertEqual(check_privacy_decoded(sanitized), [])
                # Straddling head and tail truncation boundaries must still leave zero leaks
                long_prefix = "x" * 180 + " " + secret + " " + "y" * 180
                self.assertEqual(check_privacy_decoded(sanitize_error_text(long_prefix, max_len=190)), [])
                self.assertEqual(check_privacy_decoded(sanitize_error_text(long_prefix, max_len=190, tail=True)), [])

        # Worker error tail redacts full stderr BEFORE slicing
        worker_err_cmd = (
            "import sys; sys.stderr.write('z' * 500 + ' /media/usb/alice/clip.wav ' + r'Users\\bob\\secret.wav ' + 'w' * 390); sys.exit(2)"
        )
        with self.assertRaises(RuntimeError) as wctx:
            run_json_worker([sys.executable, "-c", worker_err_cmd], {}, env=os.environ, gpu_id="0")
        self.assertEqual(check_privacy_decoded(str(wctx.exception)), [])
        self.assertNotIn("alice", str(wctx.exception))
        self.assertNotIn("bob", str(wctx.exception))

        # Item #20 & #21: clip_count mismatch, duplicate clip IDs, peer clip-ID mismatch, category rtfx, object engine
        two_clip_report = copy.deepcopy(report)
        two_clip_report["dataset"]["clip_count"] = 2
        clip2 = copy.deepcopy(two_clip_report["models"][0]["clips"][0])
        clip2["id"] = "c2"
        two_clip_report["models"][0]["clips"].append(clip2)
        m2 = copy.deepcopy(two_clip_report["models"][0])
        m2["model_id"] = "m2"
        two_clip_report["models"].append(m2)
        two_clip_report["models"][0]["by_category"]["en_code"]["rtfx"] = 42.5
        two_clip_report["models"][1]["by_category"]["en_code"]["rtfx"] = None
        validate_results_payload(two_clip_report)

        # Error model with empty clips alongside ok model remains valid
        with_err = copy.deepcopy(two_clip_report)
        err_m = copy.deepcopy(two_clip_report["models"][0])
        err_m.update({"model_id": "m_err", "status": "error", "error": "oom", "clips": [], "by_category": {}})
        with_err["models"].append(err_m)
        validate_results_payload(with_err)

        # Object-valued engine must produce clean error list (never TypeError)
        bad_eng = copy.deepcopy(report)
        bad_eng["models"][0]["engine"] = {"bad": 1}
        self.assertTrue(any("engine" in e for e in find_payload_errors(bad_eng)))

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
            # Item #21: bad category rtfx
            lambda d: d["models"][0]["by_category"]["en_code"].__setitem__("rtfx", "fast"),
            lambda d: d["models"][0]["by_category"]["en_code"].__setitem__("rtfx", True),
            lambda d: d["models"][0]["by_category"]["en_code"].__setitem__("rtfx", -1.0),
            lambda d: d["models"][0]["by_category"]["en_code"].__setitem__("rtfx", float("nan")),
            # Item #20: clip_count mismatch
            lambda d: d["dataset"].__setitem__("clip_count", 2),
        ]
        for idx, mutate in enumerate(mutations):
            with self.subTest(mutation=idx):
                bad = copy.deepcopy(report)
                mutate(bad)
                with self.assertRaises(ValueError):
                    validate_results_payload(bad)

        # Item #20: duplicate clip IDs within model & peer clip-ID mismatch across ok models
        dup_id_report = copy.deepcopy(two_clip_report)
        dup_id_report["models"][0]["clips"][1]["id"] = "c1"
        with self.assertRaises(ValueError):
            validate_results_payload(dup_id_report)

        peer_mismatch = copy.deepcopy(two_clip_report)
        peer_mismatch["models"][1]["clips"][1]["id"] = "c3"
        with self.assertRaises(ValueError):
            validate_results_payload(peer_mismatch)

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

        # Item #14: SIGTERM unwinds finally blocks even with skip=True or inactive service
        for kwargs in (
            {"skip": True},
            {"skip": False, "settle_s": 0.0, "check_fn": lambda _: False},
        ):
            with self.subTest(sigterm_case=kwargs):
                unwound = []
                prev_h = signal.getsignal(signal.SIGTERM)
                with self.assertRaises(SystemExit) as ec:
                    with pause_asr_service(**kwargs):
                        try:
                            os.kill(os.getpid(), signal.SIGTERM)
                        finally:
                            unwound.append("cleaned")
                self.assertEqual((ec.exception.code, unwound, signal.getsignal(signal.SIGTERM)), (143, ["cleaned"], prev_h))

        # Item #15: shared GPU/service lock serializes inspection through service restoration
        with tempfile.TemporaryDirectory() as tmp:
            gpu_lock = Path(tmp) / "gpu.lock"
            events: list[str] = []
            t1_entered = threading.Event()
            t1_release = threading.Event()
            t2_started = threading.Event()
            t2_checked = threading.Event()

            def _t1() -> None:
                with pause_asr_service(
                    unit="svc",
                    lock_path=gpu_lock,
                    settle_s=0.0,
                    check_fn=lambda _: (events.append("t1_check"), True)[1],
                    set_fn=lambda _u, act: events.append(f"t1_{act}"),
                ):
                    t1_entered.set()
                    t1_release.wait(timeout=5.0)

            def _t2() -> None:
                t1_entered.wait(timeout=5.0)
                t2_started.set()
                with pause_asr_service(
                    unit="svc",
                    lock_path=gpu_lock,
                    settle_s=0.0,
                    check_fn=lambda _: (events.append("t2_check"), t2_checked.set(), False)[2],
                    set_fn=lambda _u, act: events.append(f"t2_{act}"),
                ):
                    pass

            th1, th2 = threading.Thread(target=_t1), threading.Thread(target=_t2)
            th1.start(); th2.start()
            self.assertTrue(t2_started.wait(timeout=3.0))
            time.sleep(0.15)
            # Thread 2 must NOT inspect service state while Thread 1 holds the GPU lock
            self.assertFalse(t2_checked.is_set())
            t1_release.set()
            th1.join(timeout=5.0); th2.join(timeout=5.0)
            self.assertEqual(events, ["t1_check", "t1_stop", "t1_start", "t2_check"])

        fake_fail = subprocess.CompletedProcess(["systemctl"], 1, stdout="", stderr="start failed")
        with mock.patch("asr_bench.adapters.base.subprocess.run", return_value=fake_fail):
            with self.assertRaises(RuntimeError):
                set_service("svc", "start")

    def test_sigterm_during_skip_service_pause_kills_worker_group(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pid_file = Path(tmp) / "worker_child.pid"

            class _SlowWorkerAdapter(BaseAdapter):
                engine = "vllm"

                def run(self, spec: ModelSpec, clips, ctx: AdapterContext) -> AdapterRunResult:
                    hang = (
                        "import pathlib, subprocess, sys, time; "
                        "p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)']); "
                        f"pathlib.Path({str(pid_file)!r}).write_text(str(p.pid)); time.sleep(30)"
                    )

                    def _send_term() -> None:
                        deadline = time.monotonic() + 3.0
                        while not pid_file.is_file() and time.monotonic() < deadline:
                            time.sleep(0.02)
                        os.kill(os.getpid(), signal.SIGTERM)

                    threading.Thread(target=_send_term, daemon=True).start()
                    run_json_worker([sys.executable, "-c", hang], {}, env=os.environ, gpu_id="0", timeout_s=10.0, grace_s=0.3)
                    raise AssertionError("unreachable")

            clip = PromptClip(id="c1", wav="c1.wav", reference="ok", duration_s=1.0)
            spec = ModelSpec("slow", "Slow", "org/slow", "vllm")
            prev_h = signal.getsignal(signal.SIGTERM)
            with self.assertRaises(SystemExit) as ec:
                run_benchmark(
                    [clip], [spec], dataset_name="sigterm-ds", skip_service_pause=True,
                    adapter_resolver=lambda _: _SlowWorkerAdapter(), hardware_probe=FAKE_HW, log_fn=lambda _: None,
                )
            self.assertEqual((ec.exception.code, signal.getsignal(signal.SIGTERM)), (143, prev_h))
            with self.assertRaises(ProcessLookupError):
                os.kill(int(pid_file.read_text("utf-8").strip()), 0)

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
    def _write_ds(self, ds_dir: Path, rows: list[dict], duration_s: float = 1.0, amplitude: int = 1000) -> None:
        ds_dir.mkdir(parents=True, exist_ok=True)
        for row in rows:
            _write_wav(ds_dir / row["wav"], duration_s=duration_s, amplitude=amplitude)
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
            # Item #11: unselected slow-accurate from RTX 3090 must NOT be retained under RTX 4090 header
            self.assertEqual(out_hw.ran_models, ["fast-typo"])
            self.assertEqual([m["model_id"] for m in out_hw.report["models"]], ["fast-typo"])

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

            def _worker(model_id: str, gpu_slot: str) -> None:
                try:
                    stub = _StubAdapter({model_id: {"c1": "Run cargo clippy now"}}, on_run=lambda _s: barrier.wait())
                    update_benchmark(
                        ds1, models_config=models_yaml, results_path=conc_path, requested_models=[model_id],
                        gpu_id=gpu_slot, skip_service_pause=True, adapter_resolver=lambda _: stub,
                        hardware_probe=FAKE_HW, log_fn=lambda _: None,
                    )
                except BaseException as exc:
                    errors.append(exc)

            threads = [
                threading.Thread(target=_worker, args=(mid, str(idx)))
                for idx, mid in enumerate(("slow-accurate", "fast-typo"))
            ]
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=10.0)
            self.assertEqual(errors, [])
            conc_models = json.loads(conc_path.read_text("utf-8"))["models"]
            self.assertEqual({m["model_id"] for m in conc_models}, {"slow-accurate", "fast-typo"})
            self.assertTrue(all(m["status"] == "ok" for m in conc_models))

    def test_pcm_retake_legacy_vram_mismatch_and_cache_only_concurrent_abort(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ds1 = root / "ds1"
            row1 = {"id": "c1", "wav": "c1.wav", "category": "en_code", "language": "en",
                    "reference": "Run cargo clippy now", "expected_terms": ["cargo clippy"], "pause_expected": False}
            self._write_ds(ds1, [row1], duration_s=1.0, amplitude=1000)
            models_yaml = root / "models.yaml"
            models_yaml.write_text(
                "models:\n"
                "  - model_id: m1\n    display_name: M1\n    hf_repo: org/m1\n    engine: vllm\n    enabled: true\n"
                "  - model_id: m2\n    display_name: M2\n    hf_repo: org/m2\n    engine: transformers\n    enabled: true\n",
                encoding="utf-8",
            )
            res_path = root / "results" / "results.json"

            # Initial run for both models on RTX 3090 24 GiB
            out0 = update_benchmark(
                ds1, models_config=models_yaml, results_path=res_path, dataset_name="custom-ds-name",
                skip_service_pause=True,
                adapter_resolver=lambda _: _StubAdapter({"m1": {"c1": "Run cargo clippy now"}, "m2": {"c1": "Run cargo clippy now"}}),
                hardware_probe=FAKE_HW, log_fn=lambda _: None,
            )
            self.assertEqual(set(out0.ran_models), {"m1", "m2"})
            fp_before = compute_dataset_fingerprint(load_dataset(ds1), dataset_dir=ds1)

            # Item #10: equal-duration PCM retake changes fingerprint & invalidates cache
            self._write_ds(ds1, [row1], duration_s=1.0, amplitude=4500)
            fp_after = compute_dataset_fingerprint(load_dataset(ds1), dataset_dir=ds1)
            self.assertNotEqual(fp_before, fp_after)
            out_retake = update_benchmark(
                ds1, models_config=models_yaml, results_path=res_path, requested_models=["m1"],
                skip_service_pause=True,
                adapter_resolver=lambda _: _StubAdapter({"m1": {"c1": "Run cargo clippy now"}}),
                hardware_probe=FAKE_HW, log_fn=lambda _: None,
            )
            self.assertEqual((out_retake.ran_models, out_retake.skipped_models), (["m1"], []))
            # Old dataset name and stale m2 must NOT be preserved after dataset fingerprint mismatch
            self.assertEqual(out_retake.report["dataset"]["name"], ds1.name)
            self.assertEqual([m["model_id"] for m in out_retake.report["models"]], ["m1"])

            # Populate both m1 and m2 on retake ds1 (24 GiB)
            update_benchmark(
                ds1, models_config=models_yaml, results_path=res_path, skip_service_pause=True,
                adapter_resolver=lambda _: _StubAdapter({"m2": {"c1": "Run cargo clippy now"}}),
                hardware_probe=FAKE_HW, log_fn=lambda _: None,
            )

            # Item #10: legacy report missing config_fingerprint or dataset_fingerprint is NEVER reused
            for strip_key in ("config_fingerprint", "dataset_fingerprint"):
                legacy = json.loads(res_path.read_text("utf-8"))
                for m in legacy["models"]:
                    m.pop(strip_key, None)
                if strip_key == "dataset_fingerprint":
                    legacy["dataset"].pop("dataset_fingerprint", None)
                legacy_path = root / "results" / f"legacy_{strip_key}.json"
                write_results_json(legacy_path, legacy)
                out_leg = update_benchmark(
                    ds1, models_config=models_yaml, results_path=legacy_path, requested_models=["m1"],
                    skip_service_pause=True,
                    adapter_resolver=lambda _: _StubAdapter({"m1": {"c1": "Run cargo clippy now"}}),
                    hardware_probe=FAKE_HW, log_fn=lambda _: None,
                )
                self.assertEqual((out_leg.ran_models, out_leg.skipped_models), (["m1"], []))

            # Item #11: same GPU name with DIFFERENT VRAM invalidates selected AND drops unselected row
            out_vram = update_benchmark(
                ds1, models_config=models_yaml, results_path=res_path, requested_models=["m1"],
                skip_service_pause=True,
                adapter_resolver=lambda _: _StubAdapter({"m1": {"c1": "Run cargo clippy now"}}),
                hardware_probe=FAKE_HW_3090_12G, log_fn=lambda _: None,
            )
            self.assertEqual((out_vram.ran_models, [m["model_id"] for m in out_vram.report["models"]]), (["m1"], ["m1"]))

            # Item #11: unknown hardware identity is ALWAYS a cache miss and drops stale rows
            out_unk = update_benchmark(
                ds1, models_config=models_yaml, results_path=res_path, requested_models=["m1"],
                skip_service_pause=True,
                adapter_resolver=lambda _: _StubAdapter({"m1": {"c1": "Run cargo clippy now"}}),
                hardware_probe=FAKE_HW_UNKNOWN, log_fn=lambda _: None,
            )
            self.assertEqual(out_unk.ran_models, ["m1"])

            # Restore clean 24 GiB report for Item #12 cache-only concurrent overwrite tests
            update_benchmark(
                ds1, models_config=models_yaml, results_path=res_path, force=True, skip_service_pause=True,
                adapter_resolver=lambda _: _StubAdapter({"m1": {"c1": "Run cargo clippy now"}, "m2": {"c1": "Run cargo clippy now"}}),
                hardware_probe=FAKE_HW, log_fn=lambda _: None,
            )
            ds2 = root / "ds2"
            self._write_ds(ds2, [{"id": "d2", "wav": "d2.wav", "category": "en_code", "language": "en", "reference": "Other"}])
            ds2_report = run_benchmark(
                load_dataset(ds2), [ModelSpec("m1", "M1", "org/m1", "vllm")], dataset_name="ds2",
                dataset_dir=ds2, skip_service_pause=True,
                adapter_resolver=lambda _: _StubAdapter({"m1": {"d2": "Other"}}),
                hardware_probe=FAKE_HW, log_fn=lambda _: None,
            )

            # Item #12: cache-only run aborts when concurrent writer swaps dataset between initial and final lock
            def _swap_dataset_on_log(msg: str) -> None:
                if "nothing to run" in msg:
                    write_results_json(res_path, ds2_report)

            with self.assertRaises(RuntimeError):
                update_benchmark(
                    ds1, models_config=models_yaml, results_path=res_path, requested_models=["m1"],
                    skip_service_pause=True, hardware_probe=FAKE_HW, log_fn=_swap_dataset_on_log,
                )
            # Destination MUST still hold concurrent ds2 report (not clobbered!)
            self.assertEqual(json.loads(res_path.read_text("utf-8"))["dataset"]["name"], "ds2")

            # Item #12: cache-only run also aborts if skipped model is modified/removed on the same dataset
            update_benchmark(
                ds1, models_config=models_yaml, results_path=res_path, force=True, skip_service_pause=True,
                adapter_resolver=lambda _: _StubAdapter({"m1": {"c1": "Run cargo clippy now"}, "m2": {"c1": "Run cargo clippy now"}}),
                hardware_probe=FAKE_HW, log_fn=lambda _: None,
            )

            def _remove_m1_on_log(msg: str) -> None:
                if "nothing to run" in msg:
                    cur = json.loads(res_path.read_text("utf-8"))
                    cur["models"] = [m for m in cur["models"] if m["model_id"] != "m1"]
                    write_results_json(res_path, cur)

            with self.assertRaises(RuntimeError):
                update_benchmark(
                    ds1, models_config=models_yaml, results_path=res_path, requested_models=["m1"],
                    skip_service_pause=True, hardware_probe=FAKE_HW, log_fn=_remove_m1_on_log,
                )

    def test_shared_destination_lock_blocks_standalone_writer_and_sync_space(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / "results" / "shared.json"
            space_target = root / "space" / "results.json"
            report = _sample_report()

            # Same-thread nested write under destination_lock does not deadlock
            with destination_lock(target):
                write_results_json(target, report)
            self.assertTrue(target.is_file())

            # Separate thread holding destination_lock blocks standalone write_results_json until released
            write_done = threading.Event()
            lock_acquired = threading.Event()
            release_lock = threading.Event()

            def _holder() -> None:
                with destination_lock(target):
                    lock_acquired.set()
                    release_lock.wait(timeout=5.0)

            def _writer() -> None:
                lock_acquired.wait(timeout=5.0)
                write_results_json(target, report)
                write_done.set()

            th_hold, th_write = threading.Thread(target=_holder), threading.Thread(target=_writer)
            th_hold.start(); th_write.start()
            self.assertTrue(lock_acquired.wait(timeout=3.0))
            time.sleep(0.15)
            self.assertFalse(write_done.is_set())
            release_lock.set()
            th_hold.join(timeout=5.0); th_write.join(timeout=5.0)
            self.assertTrue(write_done.is_set())

            # --sync-space also acquires destination_lock on sync destination separately
            ds1 = root / "ds_sync"
            self._write_ds(ds1, [{"id": "c1", "wav": "c1.wav", "category": "en_code", "language": "en", "reference": "Ok"}])
            models_yaml = root / "models_sync.yaml"
            models_yaml.write_text(
                "models:\n  - model_id: m1\n    display_name: M1\n    hf_repo: org/m1\n    engine: vllm\n    enabled: true\n",
                encoding="utf-8",
            )
            sync_done = threading.Event()
            sync_lock_held = threading.Event()
            release_sync_lock = threading.Event()

            def _hold_sync() -> None:
                with destination_lock(space_target):
                    sync_lock_held.set()
                    release_sync_lock.wait(timeout=5.0)

            def _run_update() -> None:
                sync_lock_held.wait(timeout=5.0)
                update_benchmark(
                    ds1, models_config=models_yaml, results_path=root / "results" / "sync_src.json",
                    sync_space=space_target, skip_service_pause=True,
                    adapter_resolver=lambda _: _StubAdapter({"m1": {"c1": "Ok"}}),
                    hardware_probe=FAKE_HW, log_fn=lambda _: None,
                )
                sync_done.set()

            t_hs, t_up = threading.Thread(target=_hold_sync), threading.Thread(target=_run_update)
            t_hs.start(); t_up.start()
            self.assertTrue(sync_lock_held.wait(timeout=3.0))
            time.sleep(0.15)
            self.assertFalse(sync_done.is_set())
            release_sync_lock.set()
            t_hs.join(timeout=5.0); t_up.join(timeout=5.0)
            self.assertTrue(sync_done.is_set())
            self.assertTrue(space_target.is_file())


class TestAdaptersHermetic(unittest.TestCase):
    def test_vllm_port_guard_api_key_auth_and_model_verification(self) -> None:
        with self.assertRaises(ValueError):
            LoopbackHttpTranscriber("https://example.com/v1/audio/transcriptions", "m")

        state: dict = {
            "require_auth": True,
            "api_key": "nonce-xyz-123",
            "model": "Qwen/Qwen3-ASR-0.6B",
            "close_after_post": False,
            "drop_on_next_post": False,
            "redirect_post": False,
            "events": [],
            "post_count": 0,
        }

        class _Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def _auth(self) -> bool:
                return not state["require_auth"] or self.headers.get("Authorization") == f"Bearer {state['api_key']}"

            def _send_json(self, code: int, payload: dict, *, close: bool = False) -> None:
                raw = json.dumps(payload).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                if close:
                    self.send_header("Connection", "close")
                    self.close_connection = True
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self) -> None:
                cport = self.client_address[1]
                authed = self._auth()
                state["events"].append(("GET", cport, bool(self.headers.get("Authorization"))))
                if not authed:
                    self._send_json(401, {"error": "unauthorized"})
                    return
                self._send_json(200, {"data": [{"id": state["model"]}]})

            def do_POST(self) -> None:
                cport = self.client_address[1]
                if state["drop_on_next_post"]:
                    state["drop_on_next_post"] = False
                    state["events"].append(("POST_DROP", cport, True))
                    self.close_connection = True
                    return
                if state["redirect_post"]:
                    self.send_response(302)
                    self.send_header("Location", "http://example.com/evil")
                    self.send_header("Content-Length", "0")
                    self.send_header("Connection", "close")
                    self.close_connection = True
                    self.end_headers()
                    return
                if not self._auth():
                    self._send_json(401, {"error": "unauthorized"})
                    return
                body = self.rfile.read(int(self.headers.get("Content-Length", "0")))
                state["post_count"] += 1
                state["events"].append(("POST", cport, True))
                ok = b'name="file"' in body and state["model"].encode("utf-8") in body
                self._send_json(200, {"text": "ok transcript" if ok else "bad"}, close=bool(state["close_after_post"]))

            def log_message(self, fmt, *args) -> None:
                pass

        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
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

            # Item #16: unauth GET + auth GET + POST run over the EXACT SAME TCP connection
            state["require_auth"] = True
            state["events"].clear()
            state["post_count"] = 0
            with LoopbackHttpTranscriber(
                f"http://127.0.0.1:{port}/v1/audio/transcriptions",
                state["model"],
                api_key=state["api_key"],
                proc=alive_proc,
            ) as tx:
                self.assertEqual(tx.transcribe_wav(b"RIFFfakewav1"), "ok transcript")
                self.assertEqual(len(state["events"]), 3)
                ports_1 = {ev[1] for ev in state["events"]}
                self.assertEqual(len(ports_1), 1)  # single authenticated TCP connection
                self.assertEqual([ev[0] for ev in state["events"]], ["GET", "GET", "POST"])
                self.assertEqual([ev[2] for ev in state["events"][:2]], [False, True])

                # Second POST reuses the same authenticated connection without extra handshake
                self.assertEqual(tx.transcribe_wav(b"RIFFfakewav2"), "ok transcript")
                self.assertEqual(len(state["events"]), 4)
                self.assertEqual(state["events"][3][1], next(iter(ports_1)))

                # Mid-flight stale keep-alive drop retries ONCE after re-authenticating the new TCP socket
                state["events"].clear()
                state["drop_on_next_post"] = True
                self.assertEqual(tx.transcribe_wav(b"RIFFfakewav3"), "ok transcript")
                self.assertEqual([ev[0] for ev in state["events"]], ["POST_DROP", "GET", "GET", "POST"])
                reconnect_ports = {ev[1] for ev in state["events"][1:]}
                self.assertEqual(len(reconnect_ports), 1)
                self.assertNotEqual(reconnect_ports, ports_1)

                # If replacement server disables auth before reconnect, ZERO POST bytes reach it
                state["close_after_post"] = True
                self.assertEqual(tx.transcribe_wav(b"RIFFfakewav4"), "ok transcript")
                state["close_after_post"] = False
                posts_before_rogue = state["post_count"]
                state["require_auth"] = False
                with self.assertRaises(RuntimeError):
                    tx.transcribe_wav(b"RIFFsecret-never-sent")
                self.assertEqual(state["post_count"], posts_before_rogue)

                # Redirects are refused
                state["require_auth"] = True
                state["redirect_post"] = True
                with self.assertRaises(RuntimeError) as rctx:
                    tx.transcribe_wav(b"RIFFredir")
                self.assertIn("redirect", str(rctx.exception).lower())
                state["redirect_post"] = False

                # Exited vLLM proc aborts before sending WAV bytes
                dead_proc = mock.MagicMock(returncode=137)
                dead_proc.poll.return_value = 137
                with LoopbackHttpTranscriber(
                    f"http://127.0.0.1:{port}/v1/audio/transcriptions",
                    state["model"],
                    api_key=state["api_key"],
                    proc=dead_proc,
                ) as dead_tx:
                    posts_before_dead = state["post_count"]
                    with self.assertRaises(RuntimeError):
                        dead_tx.transcribe_wav(b"RIFFdeadproc")
                    self.assertEqual(state["post_count"], posts_before_dead)
        finally:
            server.shutdown(); server.server_close()

        # Item #22: single-token --api-key=<hex> including leading-dash safety
        vcmd = build_vllm_command(Path("/usr/bin/vllm"), ModelSpec("q", "Q", "Qwen/Qwen3-ASR-0.6B", "vllm"), 8011, api_key="-k1")
        dcmd = build_docker_vllm_command(
            "docker", "c", ModelSpec("cd", "CD", "CohereLabs/cohere-transcribe-2.0", "docker-vllm", enabled=False, engine_args={"mount_hf_cache": False}),
            gpu_id="0", port=8012, api_key="-k2",
        )
        self.assertEqual((vcmd[-1], dcmd[-1]), ("--api-key=-k1", "--api-key=-k2"))
        self.assertIn("127.0.0.1:8012:8000", dcmd)

    def test_ensure_loopback_port_available_allows_time_wait_and_rejects_active_listener(self) -> None:
        # Item #26: create a genuine TIME_WAIT socket on loopback and verify SO_REUSEADDR allows relaunch
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind(("127.0.0.1", 0))
        tw_port = srv.getsockname()[1]
        srv.listen(1)
        cli = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        cli.connect(("127.0.0.1", tw_port))
        accepted, _ = srv.accept()
        # Server closes first -> server endpoint enters TIME_WAIT
        accepted.close()
        srv.close()
        cli.close()
        ensure_loopback_port_available(tw_port)

        # Active listener MUST still fail fast
        active = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        active.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        active.bind(("127.0.0.1", 0))
        active_port = active.getsockname()[1]
        active.listen(1)
        try:
            with self.assertRaises(RuntimeError):
                ensure_loopback_port_available(active_port)
        finally:
            active.close()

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
            self.assertEqual(res.resolved_hf_repo, "org/custom-whisper-ct2")
            self.assertEqual(len(res.per_clip[0]["latencies_ms"]), 2)

            # Item #17: explicit engine_args.model_name override is loaded AND recorded as reported hf_repo
            override_spec = ModelSpec(
                "fw-override", "FW Override", "org/catalog-default", "faster-whisper",
                engine_args={"python_bin": sys.executable, "device": "cpu", "model_name": "org/actual-override"},
            )
            with mock.patch.dict(os.environ, {"PYTHONPATH": str(stub_pkg)}):
                report = run_benchmark(
                    [clip], [override_spec], dataset_name="fw-test", repeats=1, skip_service_pause=True,
                    adapter_resolver=lambda _: FasterWhisperAdapter(), hardware_probe=FAKE_HW, log_fn=lambda _: None,
                )
            self.assertEqual(report["models"][0]["hf_repo"], "org/actual-override")
            self.assertIn("org/actual-override", report["models"][0]["clips"][0]["hypothesis"])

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
