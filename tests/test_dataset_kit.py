"""Hermetic unit tests for dataset-kit (prompts, recorder CLI, HF packager)."""

from __future__ import annotations

import fcntl, importlib.util, io, json, math, os, re, stat, struct, sys, tempfile, unicodedata, unittest, wave
from array import array
from collections import Counter
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts import package_hf_dataset as pkg, record_eval_set as rec

HAS_PYARROW = importlib.util.find_spec("pyarrow") is not None
HAS_YAML = importlib.util.find_spec("yaml") is not None
HANZI_RE, ASCII_WORD_RE = re.compile(r"[\u4e00-\u9fff]"), re.compile(r"[A-Za-z]+")


def make_sine_pcm(duration_s: float = 1.0, amplitude: float = 0.25, freq_hz: float = 440.0, sample_rate: int = 16000) -> bytes:
    scale = int(max(0.0, min(1.0, amplitude)) * 32767)
    samples = array("h", (int(scale * math.sin(2.0 * math.pi * freq_hz * i / sample_rate)) for i in range(int(duration_s * sample_rate))))
    if sys.byteorder != "little": samples.byteswap()
    return samples.tobytes()


def write_custom_wav(path: Path, pcm_bytes: bytes, *, sample_rate: int = 16000, channels: int = 1, sample_width: int = 2) -> Path:
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(channels); wf.setsampwidth(sample_width); wf.setframerate(sample_rate); wf.writeframes(pcm_bytes)
    return path


def append_riff_info_chunk(path: Path, artist: str, comment: str) -> None:
    def _subchunk(tag: bytes, text: str) -> bytes:
        payload = text.encode("utf-8") + b"\x00"
        pad = b"\x00" if len(payload) % 2 else b""
        return tag + struct.pack("<I", len(payload)) + payload + pad

    info = _subchunk(b"IART", artist) + _subchunk(b"ICMT", comment)
    list_chunk = b"LIST" + struct.pack("<I", 4 + len(info)) + b"INFO" + info
    raw = path.read_bytes()
    combined = raw + (b"\x00" if len(raw) % 2 else b"") + list_chunk
    path.write_bytes(b"RIFF" + struct.pack("<I", len(combined) - 8) + combined[8:])


class TestPromptScript(unittest.TestCase):
    def test_v0_1_prompts_schema_counts_and_hygiene(self) -> None:
        prompts = rec.load_prompts(REPO_ROOT / "prompts" / "v0.1.jsonl")
        self.assertEqual(len(prompts), 60)
        counts = Counter(p["category"] for p in prompts)
        self.assertEqual(set(counts.keys()), set(pkg.VALID_CATEGORIES))
        for cat in pkg.VALID_CATEGORIES:
            self.assertEqual(counts[cat], 12, f"Expected 12 prompts for {cat}")
        seen_ids: set[str] = set()
        all_texts: list[str] = []
        for item in prompts:
            self.assertEqual(set(item.keys()), {"id", "category", "text", "language", "expected_terms", "pause_expected", "notes"})
            pid = item["id"]
            self.assertNotIn(pid, seen_ids); seen_ids.add(pid)
            self.assertIn(item["language"], pkg.VALID_LANGUAGES)
            self.assertTrue(isinstance(item["text"], str) and item["text"].strip())
            self.assertIsNone(pkg.PAUSE_TAG_RE.search(item["text"]), f"Pause tag in {pid}")
            self.assertTrue(isinstance(item["expected_terms"], list) and item["expected_terms"])
            self.assertIsInstance(item["pause_expected"], bool)
            self.assertTrue(isinstance(item["notes"], str) and item["notes"].strip())
            norm_text = unicodedata.normalize("NFKC", item["text"]).lower()
            for term in item["expected_terms"]:
                self.assertTrue(isinstance(term, str) and term.strip())
                self.assertIn(unicodedata.normalize("NFKC", term).lower(), norm_text, f"Term {term!r} not in {pid}")
            for field_val in (pid, item["text"], item["notes"], *item["expected_terms"]):
                self.assertEqual(pkg.find_pii_matches(field_val), [], f"PII match in {pid}")
            if item["category"] == "code_switch":
                self.assertIsNotNone(ASCII_WORD_RE.search(item["text"]))
                self.assertIsNotNone(HANZI_RE.search(item["text"]))
                self.assertEqual(item["language"], "en-zh")
            self.assertEqual(item["pause_expected"], item["category"] == "multi_sentence_pauses")
            all_texts.append(item["text"])
        corpus = "\n".join(all_texts)
        for required_term in (
            "git rebase", "cargo clippy", "vLLM", "tool calling", "Raspberry Pi 5", "systemd",
            "PipeWire", "Docker", "PR", "tmux", "pytest", "CUDA", "Smart Turn", "Kubernetes",
            "SQLite", "JSONL", "WebSocket", "Bye.", "Let's try bye.", "End conversation.",
            "Cancel.", "Stop.", "Status.", "New chat.", "结束对话。", "查看状态。",
        ):
            self.assertIn(required_term, corpus, f"Missing required phrase/term: {required_term}")


class TestRecordEvalSet(unittest.TestCase):
    def test_command_builders(self) -> None:
        self.assertEqual(rec.build_record_command("pw-record", "openrayneo.channel1"),
                         ["pw-record", "--rate", "16000", "--channels", "1", "--format", "s16", "--raw", "--target", "openrayneo.channel1", "-"])
        self.assertEqual(rec.build_record_command("pw-record", "default"),
                         ["pw-record", "--rate", "16000", "--channels", "1", "--format", "s16", "--raw", "-"])
        self.assertEqual(rec.build_record_command("parecord", "openrayneo.channel1"),
                         ["parecord", "--raw", "--rate=16000", "--channels=1", "--format=s16le", "--device=openrayneo.channel1"])
        self.assertEqual(rec.build_record_command("parecord", "default"),
                         ["parecord", "--raw", "--rate=16000", "--channels=1", "--format=s16le"])
        self.assertEqual(rec.build_play_command("pw-play", Path("clip.wav")), ["pw-play", "clip.wav"])
        self.assertEqual(rec.build_play_command("aplay", Path("clip.wav")), ["aplay", "-q", "clip.wav"])

    def test_wav_write_permissions_and_quality_checks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            wav_path = Path(tmp) / "ok.wav"
            rec.write_wav_s16le(wav_path, make_sine_pcm(duration_s=1.0, amplitude=0.3))
            self.assertEqual(stat.S_IMODE(wav_path.stat().st_mode), 0o600)
            stats = rec.inspect_wav(wav_path)
            self.assertAlmostEqual(stats.duration_s, 1.0, places=3)
            self.assertEqual((stats.sample_rate, stats.channels, stats.clipped), (16000, 1, False))
            self.assertTrue(rec.check_audio_quality(stats).ok)
            for pcm, expected_kw in (
                (b"\x00\x00" * 16000, "silence"),
                (make_sine_pcm(duration_s=0.05, amplitude=0.3), "short"),
                (make_sine_pcm(duration_s=0.5, amplitude=1.0), "clipping"),
            ):
                s = rec.compute_pcm_stats(pcm)
                rep = rec.check_audio_quality(s)
                self.assertFalse(rep.ok)
                self.assertTrue(any(expected_kw in w for w in rep.warnings))
                if expected_kw == "clipping": self.assertTrue(s.clipped)

    def test_mocked_pipewire_stream_recording(self) -> None:
        expected_pcm = make_sine_pcm(duration_s=0.25, amplitude=0.25)
        emit_cmd = [sys.executable, "-c",
                    "import math, sys; from array import array; scale = int(0.25 * 32767); "
                    "s = array('h', (int(scale * math.sin(2*math.pi*440*i/16000)) for i in range(4000))); "
                    "sys.stdout.buffer.write(s.tobytes()); sys.stdout.buffer.flush()"]
        self.assertEqual(rec.record_pcm_stream(emit_cmd, max_s=5.0, stop_on_enter=False), expected_pcm)
        infinite_cmd = [sys.executable, "-c",
                        "import sys, time\nwhile True:\n sys.stdout.buffer.write(b'\\x10\\x00'*400); sys.stdout.buffer.flush(); time.sleep(0.01)"]
        capped = rec.record_pcm_stream(infinite_cmd, max_s=0.1, stop_on_enter=False)
        self.assertGreater(len(capped), 0); self.assertLessEqual(len(capped), int(0.1 * 16000 * 2))
        fail_cmd = [sys.executable, "-c", "import sys; sys.stderr.write('target missing\\n'); sys.exit(2)"]
        with self.assertRaises(RuntimeError) as ctx:
            rec.record_pcm_stream(fail_cmd, max_s=2.0, stop_on_enter=False)
        self.assertIn("target missing", str(ctx.exception))

    def test_session_resume_rerecord_play_and_atomic_manifest(self) -> None:
        prompts = rec.load_prompts(REPO_ROOT / "prompts" / "v0.1.jsonl")[:3]
        take_iter = iter([make_sine_pcm(0.5, 0.2), make_sine_pcm(0.75, 0.3), make_sine_pcm(1.0, 0.25)])
        played: list[Path] = []
        answers = iter(["", "p", "r", "", "a", "s", "", "a"])
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "session"
            entries = rec.run_session(
                prompts=prompts, output_dir=out_dir, target="openrayneo.channel1", speaker_id="speaker_01",
                record_fn=lambda: next(take_iter), play_fn=lambda p: played.append(p),
                input_fn=lambda _msg: next(answers), out_stream=io.StringIO(),
            )
            self.assertEqual(len(played), 1)
            self.assertEqual([e["id"] for e in entries], [prompts[0]["id"], prompts[2]["id"]])
            self.assertAlmostEqual(entries[0]["duration_s"], 0.75, places=3)
            self.assertEqual(stat.S_IMODE((out_dir / "manifest.jsonl").stat().st_mode), 0o600)
            self.assertEqual(stat.S_IMODE((out_dir / f"{prompts[0]['id']}.wav").stat().st_mode), 0o600)
            self.assertEqual(list(out_dir.glob(".take_*")), [])

            resume_answers = iter(["", "a"])
            resumed = rec.run_session(
                prompts=prompts, output_dir=out_dir, target="openrayneo.channel1",
                record_fn=lambda: make_sine_pcm(0.6, 0.25), play_fn=lambda _p: None,
                input_fn=lambda _msg: next(resume_answers), out_stream=io.StringIO(),
            )
            self.assertEqual({e["id"] for e in resumed}, {p["id"] for p in prompts})

            overwrite_answers = iter(["", "a", "q"])
            updated = rec.run_session(
                prompts=prompts, output_dir=out_dir, overwrite=True,
                record_fn=lambda: make_sine_pcm(1.25, 0.35), play_fn=lambda _p: None,
                input_fn=lambda _msg: next(overwrite_answers), out_stream=io.StringIO(),
            )
            self.assertEqual(len(updated), 3)
            self.assertAlmostEqual({e["id"]: e for e in updated}[prompts[0]["id"]]["duration_s"], 1.25, places=3)

    def test_rejects_unsafe_duplicate_ids_and_symlink_escape_before_writing(self) -> None:
        base_prompt = rec.load_prompts(REPO_ROOT / "prompts" / "v0.1.jsonl")[0]
        called = False
        def _never_record() -> bytes:
            nonlocal called; called = True
            return make_sine_pcm(0.5, 0.2)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for idx, bad_id in enumerate(("../escape", "foo/bar", r"foo\bar", ".hidden", "a..b", "ok\n", "a" * 129, "")):
                bad_prompt, out_dir = {**base_prompt, "id": bad_id}, root / f"bad_{idx}"
                with self.assertRaises(ValueError):
                    rec.run_session([bad_prompt], out_dir, record_fn=_never_record, play_fn=lambda _p: None, input_fn=lambda _m: "")
                self.assertFalse(out_dir.exists(), f"Output dir created for unsafe id {bad_id!r}")
                pfile = root / f"prompts_{idx}.jsonl"
                pfile.write_text(json.dumps(bad_prompt) + "\n", encoding="utf-8")
                with self.assertRaises(ValueError): rec.load_prompts(pfile)
            dup_dir = root / "dup_session"
            with self.assertRaises(ValueError):
                rec.run_session([base_prompt, dict(base_prompt)], dup_dir, record_fn=_never_record, play_fn=lambda _p: None, input_fn=lambda _m: "")
            self.assertFalse(dup_dir.exists())
            sym_dir = root / "sym_session"; sym_dir.mkdir()
            outside = root / "outside.wav"; outside.write_bytes(b"keep")
            (sym_dir / f"{base_prompt['id']}.wav").symlink_to(outside)
            with self.assertRaises(ValueError):
                rec.run_session([base_prompt], sym_dir, record_fn=_never_record, play_fn=lambda _p: None, input_fn=lambda _m: "")
            self.assertEqual(outside.read_bytes(), b"keep"); self.assertFalse(called)

    def test_concurrent_session_lock_contention_and_release(self) -> None:
        prompts = rec.load_prompts(REPO_ROOT / "prompts" / "v0.1.jsonl")[:2]
        pcm_a, pcm_b = make_sine_pcm(0.5, 0.25), make_sine_pcm(0.8, 0.35)
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "locked_session"
            contender_called, step = False, 0

            def _input_with_contention(_msg: str) -> str:
                nonlocal step, contender_called
                step += 1
                if step == 1: return ""
                if step == 2:
                    stage_wav = out_dir / f".take_{prompts[0]['id']}.wav"
                    before_stage = stage_wav.read_bytes()
                    self.assertEqual(stat.S_IMODE((out_dir / rec.SESSION_LOCK_NAME).stat().st_mode), 0o600)
                    with self.assertRaises(RuntimeError) as ctx:
                        rec.run_session(prompts, out_dir, record_fn=lambda: pcm_b, play_fn=lambda _p: None,
                                        input_fn=lambda _m: "a", out_stream=io.StringIO())
                    self.assertIn("locked", str(ctx.exception).lower())
                    self.assertEqual(stage_wav.read_bytes(), before_stage)
                    self.assertFalse((out_dir / "manifest.jsonl").exists())
                    contender_called = True
                    return "a"
                return "q"

            entries = rec.run_session(prompts, out_dir, record_fn=lambda: pcm_a, play_fn=lambda _p: None,
                                      input_fn=_input_with_contention, out_stream=io.StringIO())
            self.assertTrue(contender_called)
            self.assertEqual([e["id"] for e in entries], [prompts[0]["id"]])
            self.assertEqual(list(out_dir.glob(".take_*")), [])

            # Exception mid-review must also release lock and clean up .take_*.wav.
            with self.assertRaises(KeyboardInterrupt):
                rec.run_session(prompts, out_dir, record_fn=lambda: pcm_b, play_fn=lambda _p: None,
                                input_fn=lambda m: "" if "start" in m else (_ for _ in ()).throw(KeyboardInterrupt()),
                                out_stream=io.StringIO())
            self.assertEqual(list(out_dir.glob(".take_*")), [])

            res_it = iter(["", "a"])
            resumed = rec.run_session(prompts, out_dir, record_fn=lambda: pcm_b, play_fn=lambda _p: None,
                                      input_fn=lambda _m: next(res_it), out_stream=io.StringIO())
            self.assertEqual(len(resumed), 2)

            lock_fd = os.open(out_dir / rec.SESSION_LOCK_NAME, os.O_CREAT | os.O_RDWR, 0o600)
            try:
                fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                stderr_buf = io.StringIO()
                with mock.patch.object(rec, "detect_record_backend", return_value="pw-record"), \
                     mock.patch.object(sys, "stderr", stderr_buf):
                    rc = rec.main(["--prompts", str(REPO_ROOT / "prompts" / "v0.1.jsonl"), "--output", str(out_dir)])
                self.assertEqual(rc, 1)
                self.assertIn("locked", stderr_buf.getvalue().lower())
            finally:
                fcntl.flock(lock_fd, fcntl.LOCK_UN); os.close(lock_fd)


class TestPackageHfDataset(unittest.TestCase):
    def _build_valid_session(self, session_dir: Path) -> list[dict]:
        session_dir.mkdir(parents=True, exist_ok=True)
        all_prompts = rec.load_prompts(REPO_ROOT / "prompts" / "v0.1.jsonl")
        entries: list[dict] = []
        for idx, prompt in enumerate((all_prompts[0], all_prompts[24], all_prompts[48]), start=1):
            wav_name = f"{prompt['id']}.wav"
            wav_path = session_dir / wav_name
            rec.write_wav_s16le(wav_path, make_sine_pcm(duration_s=0.5 * idx, amplitude=0.3))
            entries.append(rec.build_manifest_entry(prompt, wav_name, rec.inspect_wav(wav_path), "openrayneo.channel1", "speaker_01"))
        rec.write_manifest_atomic(session_dir / "manifest.jsonl", entries)
        return entries

    def test_template_dataset_readme_valid(self) -> None:
        readme_text = (REPO_ROOT / "dataset" / "README.md").read_text(encoding="utf-8")
        self.assertEqual(pkg.verify_dataset_card(readme_text), [])

    def test_validation_rejects_bad_audio_missing_wav_empty_ref_and_pii(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            d1 = base / "missing_wav"; entries = self._build_valid_session(d1); (d1 / entries[0]["wav"]).unlink()
            self.assertTrue(any("missing WAV" in e for e in pkg.validate_session(d1)[1]))
            d2 = base / "bad_rate"; entries = self._build_valid_session(d2)
            write_custom_wav(d2 / entries[0]["wav"], make_sine_pcm(0.5, 0.2, sample_rate=48000), sample_rate=48000)
            self.assertTrue(any("sample_rate=16000" in e for e in pkg.validate_session(d2)[1]))
            d3 = base / "stereo"; entries = self._build_valid_session(d3)
            write_custom_wav(d3 / entries[0]["wav"], make_sine_pcm(0.5, 0.2) * 2, channels=2)
            self.assertTrue(any("mono" in e for e in pkg.validate_session(d3)[1]))
            d4 = base / "pii"; entries = self._build_valid_session(d4)
            entries[0]["mic"] = "/home/alice/openrayneo"
            entries[1]["speaker_id"] = "user@example.com"
            entries[2]["reference"] = "Connect device aa:bb:cc:dd:ee:ff from Users/bob"
            rec.write_manifest_atomic(d4 / "manifest.jsonl", entries)
            joined = "\n".join(pkg.validate_session(d4)[1])
            for rule in ("local_home_path", "email_address", "mac_address", "users_path"): self.assertIn(rule, joined)
            d5 = base / "empty_ref"; entries = self._build_valid_session(d5); entries[0]["reference"] = "   "
            rec.write_manifest_atomic(d5 / "manifest.jsonl", entries)
            self.assertTrue(any("reference must be a non-empty string" in e for e in pkg.validate_session(d5)[1]))

    def test_validate_only_and_jsonl_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            session_dir, out_dir = Path(tmp) / "rec", Path(tmp) / "dataset"
            self._build_valid_session(session_dir)
            val = pkg.package_dataset(session_dir, out_dir, validate_only=True)
            self.assertEqual((val["status"], val["clip_count"], out_dir.exists()), ("ok", 3, False))
            stale_shard = out_dir / "data" / "test-00000-of-00001.parquet"
            stale_shard.parent.mkdir(parents=True, exist_ok=True); stale_shard.write_bytes(b"PAR1stale")
            fb = pkg.package_dataset(session_dir, out_dir, export_format="jsonl")
            self.assertEqual((fb["format"], fb["metadata_only"]), ("jsonl", True))
            self.assertTrue((out_dir / "metadata_only.jsonl").exists())
            self.assertFalse((out_dir / "data" / "test.jsonl").exists()); self.assertFalse(stale_shard.exists())
            readme_text = (out_dir / "README.md").read_text(encoding="utf-8")
            self.assertEqual(pkg.verify_dataset_card(readme_text, metadata_only=True), [])
            self.assertTrue(pkg.verify_dataset_card(readme_text, metadata_only=False))
            self.assertIn("metadata-only", readme_text.lower())
            for banned in ("data_files:", "data/test-*", "configs:"): self.assertNotIn(banned, readme_text)

    def test_privacy_rejects_paths_and_secrets_without_echoing_values(self) -> None:
        secrets = [
            ("/mnt/recordings/alice/clip.wav", "reference", "local_host_path"),
            ("/mnt/recordings/secret_path.wav", "wav", "local_host_path"),
            ("/media/usb/alice/clip.wav", "reference", "local_host_path"),
            ("%2Fmedia%2Fusb%2Fencoded.wav", "reference", "local_host_path"),
            ("/tmp/private_take.wav", "mic", "local_host_path"),
            ("/var/lib/private/take", "mic", "local_host_path"),
            ("/root/.cache/take", "mic", "local_home_path"),
            (r"C:\Users\alice\clip.wav", "reference", "local_home_path"),
            (r"Users\alice\clip.wav", "reference", "users_path"),
            (r"D:\recordings\clip.wav", "reference", "local_host_path"),
            ("sk-proj-SuperSecretKey987654", "reference", "api_key"),
            ("sk-SecretIdToken987654", "id", "api_key"),
            ("AIzaSySuperSecretApiKey12345", "reference", "api_key"),
            ("hf_SuperSecretHfTok12345", "reference", "hf_token"),
            ("ghp_SuperSecretGhTok12345", "reference", "github_token"),
            ("gho_SuperSecretOauth12345", "reference", "github_token"),
            ("Bearer SuperSecretJwtToken999", "reference", "bearer_token"),
            ("private.user@example.com", "speaker_id", "email_address"),
            ("aa:bb:cc:dd:ee:ff", "mic", "mac_address"),
        ]
        self.assertEqual(pkg.find_pii_matches("use hf_cache and hf_repo settings"), [])
        with tempfile.TemporaryDirectory() as tmp:
            for idx, (secret, field, expected_rule) in enumerate(secrets):
                d = Path(tmp) / f"leak_{idx}"
                entries = self._build_valid_session(d)
                entries[0][field] = secret
                rec.write_manifest_atomic(d / "manifest.jsonl", entries)
                _, errs = pkg.validate_session(d)
                joined = "\n".join(errs)
                self.assertIn(expected_rule, joined, f"Missed {expected_rule} for {field}")
                self.assertNotIn(secret, joined, f"Leaked secret value in diagnostics for {field}: {joined}")

            # JSON-escaped path (\/mnt\/...) and nested dict key secret caught on decoded values without leaking.
            d_esc = Path(tmp) / "escaped"
            entries = self._build_valid_session(d_esc)
            entries[0]["extra"] = {"sk-NestedKeySecret999": "ok"}
            raw_line = json.dumps(entries[0]).replace(entries[0]["reference"], r"\/mnt\/recordings\/secret99.wav")
            (d_esc / "manifest.jsonl").write_text(raw_line + "\n", encoding="utf-8")
            _, errs = pkg.validate_session(d_esc)
            joined = "\n".join(errs)
            self.assertIn("local_host_path", joined)
            self.assertIn("api_key", joined)
            self.assertNotIn("secret99.wav", joined)
            self.assertNotIn("NestedKeySecret999", joined)

    def test_clean_wav_reencode_strips_riff_info_and_overrides_stale_stats(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            session_dir = Path(tmp) / "rec"
            out_dir = Path(tmp) / "dataset"
            entries = self._build_valid_session(session_dir)

            # Clip 0: clean quiet signal + appended private RIFF LIST/INFO metadata + bogus manifest stats.
            wav0 = session_dir / entries[0]["wav"]
            pcm0 = make_sine_pcm(duration_s=0.6, amplitude=0.25)
            rec.write_wav_s16le(wav0, pcm0)
            actual0 = rec.inspect_wav(wav0)
            append_riff_info_chunk(wav0, artist="Secret Speaker Name", comment="/home/alice/private-studio")
            self.assertIn(b"Secret Speaker Name", wav0.read_bytes())
            entries[0].update({"duration_s": 99.0, "rms": 0.999, "peak": 0.999, "clipped": True})

            # Clip 1: clipped signal while manifest falsely claims unclipped.
            wav1 = session_dir / entries[1]["wav"]
            rec.write_wav_s16le(wav1, make_sine_pcm(duration_s=0.5, amplitude=1.0))
            actual1 = rec.inspect_wav(wav1)
            entries[1].update({"duration_s": 0.2, "rms": 0.01, "peak": 0.02, "clipped": False})
            rec.write_manifest_atomic(session_dir / "manifest.jsonl", entries)

            records, errs = pkg.validate_session(session_dir)
            self.assertEqual(errs, [])
            self.assertAlmostEqual(records[0]["duration_s"], round(actual0.duration_s, 3), places=3)
            self.assertAlmostEqual(records[0]["rms"], round(actual0.rms, 6), places=6)
            self.assertAlmostEqual(records[0]["peak"], round(actual0.peak, 6), places=6)
            self.assertFalse(records[0]["clipped"])
            self.assertTrue(records[1]["clipped"])
            self.assertNotIn(b"Secret Speaker Name", records[0]["_clean_wav_bytes"])
            self.assertNotIn(b"LIST", records[0]["_clean_wav_bytes"])

            if HAS_PYARROW:
                import pyarrow.parquet as pq

                unrelated = out_dir / "data" / "test-00001-of-00002.parquet"
                unrelated.parent.mkdir(parents=True, exist_ok=True)
                unrelated.write_bytes(b"PAR1keep")
                stale_meta = out_dir / "metadata_only.jsonl"
                stale_meta.write_text("{}\n", encoding="utf-8")
                pkg.package_dataset(session_dir, out_dir, export_format="parquet")
                self.assertEqual(unrelated.read_bytes(), b"PAR1keep")
                self.assertFalse(stale_meta.exists())
                rows = pq.read_table(out_dir / "data" / "test-00000-of-00001.parquet").to_pylist()
                embedded = rows[0]["audio"]["bytes"]
                for forbidden in (b"LIST", b"INFO", b"Secret Speaker Name", b"private-studio"):
                    self.assertNotIn(forbidden, embedded)
                with wave.open(io.BytesIO(embedded), "rb") as wf:
                    self.assertEqual((wf.getnchannels(), wf.getsampwidth(), wf.getframerate()), (1, 2, 16000))
                    self.assertEqual(wf.readframes(wf.getnframes()), pcm0)
                self.assertAlmostEqual(rows[0]["rms"], round(actual0.rms, 6), places=6)
                self.assertAlmostEqual(rows[0]["peak"], round(actual0.peak, 6), places=6)
                self.assertFalse(rows[0]["clipped"])
                self.assertTrue(rows[1]["clipped"])

    def test_rejects_truncated_wavs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            session_dir = Path(tmp) / "trunc"
            entries = self._build_valid_session(session_dir)
            wav_path = session_dir / entries[0]["wav"]
            full_bytes = wav_path.read_bytes()
            for cut in (100, 1, len(full_bytes) - 44):
                wav_path.write_bytes(full_bytes[:-cut])
                meta, errs = pkg.validate_wav_file(wav_path)
                self.assertEqual(meta, {})
                self.assertTrue(any("truncated" in e.lower() for e in errs), f"Missed truncation cut={cut}: {errs}")
                _, s_errs = pkg.validate_session(session_dir)
                self.assertTrue(any("truncated" in e.lower() for e in s_errs))
                with self.assertRaises(ValueError):
                    rec.inspect_wav(wav_path)

    def test_pretty_name_yaml_quoting_and_pyyaml_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            session_dir = Path(tmp) / "rec"
            self._build_valid_session(session_dir)
            records, errs = pkg.validate_session(session_dir)
            self.assertEqual(errs, [])
            for meta_only, suffix in ((False, ""), (True, " (Metadata-Only)")):
                for name in ("ASR: December", 'ASR: "December" #1'):
                    card = pkg.build_dataset_card(records, dataset_name=name, total_bytes=128, metadata_only=meta_only)
                    self.assertEqual(pkg.verify_dataset_card(card, metadata_only=meta_only), [])
                    if HAS_YAML:
                        import yaml

                        fm_text = card[4 : card.find("\n---\n", 4)]
                        parsed = yaml.safe_load(fm_text)
                        self.assertEqual(
                            parsed["pretty_name"],
                            f"Voice Coding Agent & Wearable EN/ZH ASR Benchmark ({name}){suffix}",
                        )
            bad_card = pkg.build_dataset_card(records, dataset_name="ok", total_bytes=128).replace(
                'pretty_name: "Voice Coding Agent & Wearable EN/ZH ASR Benchmark (ok)"',
                "pretty_name: Voice Coding Agent & Wearable EN/ZH ASR Benchmark (ASR: December)",
            )
            self.assertTrue(pkg.verify_dataset_card(bad_card))

    def test_safe_staging_symlinks_unrelated_shards_and_rollback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); session_dir = root / "rec"
            self._build_valid_session(session_dir)
            fmt = "parquet" if HAS_PYARROW else "jsonl"
            data_rel = pkg.PARQUET_SHARD_REL if fmt == "parquet" else pkg.METADATA_JSONL_REL

            # 1. Reject symlinked --output, <out>/data, README.md, and shard target file.
            real_target = root / "real_target"; real_target.mkdir()
            sym_out = root / "sym_out"; sym_out.symlink_to(real_target)
            with self.assertRaises(ValueError): pkg.package_dataset(session_dir, sym_out, export_format=fmt)
            self.assertEqual(list(real_target.iterdir()), [])

            ext_data = root / "ext_data"; ext_data.mkdir()
            (ext_data / "keep.parquet").write_bytes(b"KEEP")
            out_sym_data = root / "out_sym_data"; out_sym_data.mkdir()
            (out_sym_data / "data").symlink_to(ext_data)
            for check_fmt in ("jsonl", fmt):
                with self.assertRaises(ValueError): pkg.package_dataset(session_dir, out_sym_data, export_format=check_fmt)
            self.assertEqual((ext_data / "keep.parquet").read_bytes(), b"KEEP")

            secret_file = root / "outside_target"; secret_file.write_text("DO NOT TOUCH", encoding="utf-8")
            for rel_target in ("README.md", pkg.PARQUET_SHARD_REL, pkg.METADATA_JSONL_REL):
                case_dir = root / f"sym_{rel_target.replace('/', '_')}"
                link_path = case_dir / rel_target
                link_path.parent.mkdir(parents=True, exist_ok=True); link_path.symlink_to(secret_file)
                with self.assertRaises(ValueError): pkg.package_dataset(session_dir, case_dir, export_format=fmt)
            self.assertEqual(secret_file.read_text(encoding="utf-8"), "DO NOT TOUCH")

            # 2. Preserve unrelated shards/jsonl and previous export on card validation failure.
            out_dir = root / "dataset"
            pkg.package_dataset(session_dir, out_dir, export_format=fmt)
            orig_readme, orig_data = (out_dir / "README.md").read_bytes(), (out_dir / data_rel).read_bytes()
            unrelated_pq, unrelated_jl = out_dir / "data" / "custom-00000-of-00001.parquet", out_dir / "data" / "notes.jsonl"
            unrelated_pq.parent.mkdir(parents=True, exist_ok=True)
            unrelated_pq.write_bytes(b"UNRELATED_PQ"); unrelated_jl.write_text('{"note": "keep"}\n', encoding="utf-8")
            with self.assertRaises(ValueError):
                pkg.package_dataset(session_dir, out_dir, export_format=fmt, dataset_name="/home/alice/leak")
            self.assertEqual((out_dir / "README.md").read_bytes(), orig_readme)
            self.assertEqual((out_dir / data_rel).read_bytes(), orig_data)
            self.assertEqual(unrelated_pq.read_bytes(), b"UNRELATED_PQ")
            self.assertEqual(unrelated_jl.read_text(encoding="utf-8"), '{"note": "keep"}\n')

            # 3. Roll back completely if swapping README.md fails mid-commit.
            real_replace = os.replace
            def _fail_on_readme_swap(src, dst):
                if ".pkg_stage_" in str(src) and Path(dst).name == "README.md": raise OSError("simulated swap failure")
                return real_replace(src, dst)
            with mock.patch.object(pkg.os, "replace", side_effect=_fail_on_readme_swap):
                with self.assertRaises(OSError):
                    pkg.package_dataset(session_dir, out_dir, export_format=fmt, dataset_name="v2-rollback-test")
            self.assertEqual((out_dir / "README.md").read_bytes(), orig_readme)
            self.assertEqual((out_dir / data_rel).read_bytes(), orig_data)
            self.assertEqual(unrelated_pq.read_bytes(), b"UNRELATED_PQ")
            self.assertEqual(list(root.glob(".pkg_*")), [])

    @unittest.skipUnless(HAS_PYARROW, "pyarrow not installed")
    def test_parquet_export_hf_audio_struct_roundtrip(self) -> None:
        import pyarrow as pa, pyarrow.parquet as pq
        with tempfile.TemporaryDirectory() as tmp:
            session_dir, out_dir = Path(tmp) / "rec", Path(tmp) / "dataset"
            entries = self._build_valid_session(session_dir)
            summary = pkg.package_dataset(session_dir, out_dir, export_format="parquet")
            self.assertEqual(summary["format"], "parquet")
            parquet_path = out_dir / "data" / "test-00000-of-00001.parquet"
            table = pq.read_table(parquet_path)
            self.assertEqual(table.num_rows, len(entries))
            self.assertEqual(table.schema.field("audio").type, pa.struct([pa.field("bytes", pa.binary()), pa.field("path", pa.string())]))
            hf_meta = json.loads(table.schema.metadata[b"huggingface"].decode("utf-8"))
            self.assertEqual((hf_meta["info"]["features"]["audio"]["_type"], hf_meta["info"]["features"]["audio"]["sampling_rate"]), ("Audio", 16000))
            for row, expected in zip(table.to_pylist(), entries):
                self.assertEqual((row["id"], row["audio"]["path"], row["reference"], row["expected_terms"], row["pause_expected"]),
                                 (expected["id"], f"{expected['id']}.wav", expected["reference"], expected["expected_terms"], expected["pause_expected"]))
                self.assertEqual(row["audio"]["bytes"], (session_dir / expected["wav"]).read_bytes())
            readme_text = (out_dir / "README.md").read_text(encoding="utf-8")
            self.assertEqual(pkg.verify_dataset_card(readme_text), [])
            self.assertIn("path: data/test-00000-of-00001.parquet", readme_text)
            self.assertNotIn("data/test-*", readme_text); self.assertIn("num_examples: 3", readme_text)


class TestGenerateTtsEvalSet(unittest.TestCase):
    def test_hybrid_voice_assignment_and_pause_split_and_synthetic_card(self) -> None:
        from scripts import generate_tts_eval_set as gen
        prompts = rec.load_prompts(REPO_ROOT / "prompts" / "v0.1.jsonl")
        assignments = [gen.assign_voice(p, i, mode="hybrid") for i, p in enumerate(prompts)]
        engines = {a.engine for a in assignments}
        speakers = {a.speaker_id for a in assignments}
        self.assertEqual(engines, {"kokoro", "qwen3-tts"})
        self.assertGreaterEqual(len(speakers), 6)
        for p, a in zip(prompts, assignments):
            if p["language"] == "en-zh":
                self.assertEqual(a.engine, "qwen3-tts")
        self.assertEqual(len(gen.split_pause_sentences("First check out. Then bisect commits.")), 2)
        self.assertEqual(len(gen.split_pause_sentences("先检查音频增益。如果没有问题再继续。")), 2)
        card = pkg.build_dataset_card(
            [{"id": "c1", "category": "en_code", "language": "en", "duration_s": 2.0,
              "mic": "synthetic-tts:kokoro-82m", "speaker_id": "kokoro_af_heart", "clipped": False, "_num_bytes": 64000}],
            dataset_name="voice-agent-asr-bench-v0.1",
        )
        self.assertIn("synthetic-speech", card)
        self.assertIn("zero human voiceprints", card)


if __name__ == "__main__":
    unittest.main()
