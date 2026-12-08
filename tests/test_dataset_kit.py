"""Hermetic unit tests for dataset-kit (prompts, recorder CLI, HF packager)."""

from __future__ import annotations

from array import array
from collections import Counter
import importlib.util
import io
import json
import math
from pathlib import Path
import re
import stat
import struct
import sys
import tempfile
import unicodedata
import unittest
import wave

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts import package_hf_dataset as pkg
from scripts import record_eval_set as rec

HAS_PYARROW = importlib.util.find_spec("pyarrow") is not None
HANZI_RE = re.compile(r"[\u4e00-\u9fff]")
ASCII_WORD_RE = re.compile(r"[A-Za-z]+")


def make_sine_pcm(duration_s: float = 1.0, amplitude: float = 0.25, freq_hz: float = 440.0, sample_rate: int = 16000) -> bytes:
    n_samples = int(duration_s * sample_rate)
    scale = int(max(0.0, min(1.0, amplitude)) * 32767)
    samples = array("h", (int(scale * math.sin(2.0 * math.pi * freq_hz * i / sample_rate)) for i in range(n_samples)))
    if sys.byteorder != "little":
        samples.byteswap()
    return samples.tobytes()


def write_custom_wav(path: Path, pcm_bytes: bytes, *, sample_rate: int = 16000, channels: int = 1, sample_width: int = 2) -> Path:
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(sample_width)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_bytes)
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
        prompts_path = REPO_ROOT / "prompts" / "v0.1.jsonl"
        prompts = rec.load_prompts(prompts_path)
        self.assertEqual(len(prompts), 60)

        counts = Counter(p["category"] for p in prompts)
        self.assertEqual(set(counts.keys()), set(pkg.VALID_CATEGORIES))
        for cat in pkg.VALID_CATEGORIES:
            self.assertEqual(counts[cat], 12, f"Expected 12 prompts for {cat}")

        seen_ids: set[str] = set()
        all_texts: list[str] = []
        for item in prompts:
            self.assertEqual(
                set(item.keys()),
                {"id", "category", "text", "language", "expected_terms", "pause_expected", "notes"},
            )
            pid = item["id"]
            self.assertNotIn(pid, seen_ids)
            seen_ids.add(pid)
            self.assertIn(item["language"], pkg.VALID_LANGUAGES)
            self.assertIsInstance(item["text"], str)
            self.assertTrue(item["text"].strip())
            self.assertIsNone(pkg.PAUSE_TAG_RE.search(item["text"]), f"Pause tag in {pid}")
            self.assertIsInstance(item["expected_terms"], list)
            self.assertTrue(item["expected_terms"], f"Empty expected_terms in {pid}")
            self.assertIsInstance(item["pause_expected"], bool)
            self.assertIsInstance(item["notes"], str)
            self.assertTrue(item["notes"].strip())

            norm_text = unicodedata.normalize("NFKC", item["text"]).lower()
            for term in item["expected_terms"]:
                self.assertIsInstance(term, str)
                self.assertTrue(term.strip())
                self.assertIn(
                    unicodedata.normalize("NFKC", term).lower(),
                    norm_text,
                    f"Term {term!r} not found in {pid}",
                )

            for field_val in (pid, item["text"], item["notes"], *item["expected_terms"]):
                self.assertEqual(pkg.find_pii_matches(field_val), [], f"PII match in {pid}")

            if item["category"] == "code_switch":
                self.assertIsNotNone(ASCII_WORD_RE.search(item["text"]), f"No ASCII English in {pid}")
                self.assertIsNotNone(HANZI_RE.search(item["text"]), f"No Hanzi in {pid}")
                self.assertEqual(item["language"], "en-zh")

            if item["category"] == "multi_sentence_pauses":
                self.assertTrue(item["pause_expected"], f"Expected pause_expected=True for {pid}")
            else:
                self.assertFalse(item["pause_expected"], f"Expected pause_expected=False for {pid}")

            all_texts.append(item["text"])

        corpus = "\n".join(all_texts)
        required_terms = (
            "git rebase", "cargo clippy", "vLLM", "tool calling", "Raspberry Pi 5", "systemd",
            "PipeWire", "Docker", "PR", "tmux", "pytest", "CUDA", "Smart Turn", "Kubernetes",
            "SQLite", "JSONL", "WebSocket", "Bye.", "Let's try bye.", "End conversation.",
            "Cancel.", "Stop.", "Status.", "New chat.", "结束对话。", "查看状态。",
        )
        for required_term in required_terms:
            self.assertIn(required_term, corpus, f"Missing required phrase/term: {required_term}")


class TestRecordEvalSet(unittest.TestCase):
    def test_command_builders(self) -> None:
        self.assertEqual(
            rec.build_record_command("pw-record", "openrayneo.channel1"),
            ["pw-record", "--rate", "16000", "--channels", "1", "--format", "s16", "--raw", "--target", "openrayneo.channel1", "-"],
        )
        self.assertEqual(
            rec.build_record_command("pw-record", "default"),
            ["pw-record", "--rate", "16000", "--channels", "1", "--format", "s16", "--raw", "-"],
        )
        self.assertEqual(
            rec.build_record_command("parecord", "openrayneo.channel1"),
            ["parecord", "--raw", "--rate=16000", "--channels=1", "--format=s16le", "--device=openrayneo.channel1"],
        )
        self.assertEqual(
            rec.build_record_command("parecord", "default"),
            ["parecord", "--raw", "--rate=16000", "--channels=1", "--format=s16le"],
        )
        self.assertEqual(rec.build_play_command("pw-play", Path("clip.wav")), ["pw-play", "clip.wav"])
        self.assertEqual(rec.build_play_command("aplay", Path("clip.wav")), ["aplay", "-q", "clip.wav"])

    def test_wav_write_permissions_and_quality_checks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            wav_path = Path(tmp) / "ok.wav"
            rec.write_wav_s16le(wav_path, make_sine_pcm(duration_s=1.0, amplitude=0.3))
            self.assertEqual(stat.S_IMODE(wav_path.stat().st_mode), 0o600)

            stats = rec.inspect_wav(wav_path)
            self.assertAlmostEqual(stats.duration_s, 1.0, places=3)
            self.assertEqual(stats.sample_rate, 16000)
            self.assertEqual(stats.channels, 1)
            self.assertFalse(stats.clipped)
            self.assertTrue(rec.check_audio_quality(stats).ok)

            silent = rec.compute_pcm_stats(b"\x00\x00" * 16000)
            silent_report = rec.check_audio_quality(silent)
            self.assertFalse(silent_report.ok)
            self.assertTrue(any("silence" in w for w in silent_report.warnings))

            short = rec.compute_pcm_stats(make_sine_pcm(duration_s=0.05, amplitude=0.3))
            short_report = rec.check_audio_quality(short)
            self.assertFalse(short_report.ok)
            self.assertTrue(any("short" in w for w in short_report.warnings))

            clipped = rec.compute_pcm_stats(make_sine_pcm(duration_s=0.5, amplitude=1.0))
            clipped_report = rec.check_audio_quality(clipped)
            self.assertTrue(clipped.clipped)
            self.assertFalse(clipped_report.ok)
            self.assertTrue(any("clipping" in w for w in clipped_report.warnings))

    def test_mocked_pipewire_stream_recording(self) -> None:
        expected_pcm = make_sine_pcm(duration_s=0.25, amplitude=0.25)
        emit_cmd = [
            sys.executable,
            "-c",
            (
                "import math, sys; from array import array; "
                "scale = int(0.25 * 32767); "
                "s = array('h', (int(scale * math.sin(2*math.pi*440*i/16000)) for i in range(4000))); "
                "sys.stdout.buffer.write(s.tobytes()); sys.stdout.buffer.flush()"
            ),
        ]
        captured = rec.record_pcm_stream(emit_cmd, max_s=5.0, stop_on_enter=False)
        self.assertEqual(captured, expected_pcm)

        # Verify max_s caps an unbounded stream and terminates subprocess cleanly.
        infinite_cmd = [
            sys.executable,
            "-c",
            "import sys, time\nwhile True:\n sys.stdout.buffer.write(b'\\x10\\x00'*400); sys.stdout.buffer.flush(); time.sleep(0.01)",
        ]
        capped = rec.record_pcm_stream(infinite_cmd, max_s=0.1, stop_on_enter=False)
        self.assertGreater(len(capped), 0)
        self.assertLessEqual(len(capped), int(0.1 * 16000 * 2))

        fail_cmd = [sys.executable, "-c", "import sys; sys.stderr.write('target missing\\n'); sys.exit(2)"]
        with self.assertRaises(RuntimeError) as ctx:
            rec.record_pcm_stream(fail_cmd, max_s=2.0, stop_on_enter=False)
        self.assertIn("target missing", str(ctx.exception))

    def test_session_resume_rerecord_play_and_atomic_manifest(self) -> None:
        prompts = rec.load_prompts(REPO_ROOT / "prompts" / "v0.1.jsonl")[:3]
        takes = [
            make_sine_pcm(duration_s=0.5, amplitude=0.2),
            make_sine_pcm(duration_s=0.75, amplitude=0.3),
            make_sine_pcm(duration_s=1.0, amplitude=0.25),
        ]
        take_iter = iter(takes)
        played: list[Path] = []

        # Prompt 1: start -> play -> re-record -> start -> accept
        # Prompt 2: skip before recording
        # Prompt 3: start -> accept
        answers = iter(["", "p", "r", "", "a", "s", "", "a"])
        buf = io.StringIO()

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "session"
            entries = rec.run_session(
                prompts=prompts, output_dir=out_dir, target="openrayneo.channel1", speaker_id="speaker_01",
                record_fn=lambda: next(take_iter), play_fn=lambda p: played.append(p),
                input_fn=lambda _msg: next(answers), out_stream=buf,
            )
            self.assertEqual(len(played), 1)
            self.assertEqual([e["id"] for e in entries], [prompts[0]["id"], prompts[2]["id"]])
            self.assertAlmostEqual(entries[0]["duration_s"], 0.75, places=3)

            manifest_path = out_dir / "manifest.jsonl"
            self.assertEqual(stat.S_IMODE(manifest_path.stat().st_mode), 0o600)
            wav0 = out_dir / f"{prompts[0]['id']}.wav"
            self.assertEqual(stat.S_IMODE(wav0.stat().st_mode), 0o600)
            self.assertEqual(list(out_dir.glob(".take_*")), [])

            # Resume run skips already-accepted prompts 1 & 3, records only prompt 2.
            resume_answers = iter(["", "a"])
            resumed = rec.run_session(
                prompts=prompts, output_dir=out_dir, target="openrayneo.channel1",
                record_fn=lambda: make_sine_pcm(duration_s=0.6, amplitude=0.25), play_fn=lambda _p: None,
                input_fn=lambda _msg: next(resume_answers), out_stream=io.StringIO(),
            )
            self.assertEqual(len(resumed), 3)
            self.assertEqual({e["id"] for e in resumed}, {p["id"] for p in prompts})

            # Overwrite updates prompt 1 in place without creating duplicate IDs.
            overwrite_answers = iter(["", "a", "q"])
            updated = rec.run_session(
                prompts=prompts, output_dir=out_dir, overwrite=True,
                record_fn=lambda: make_sine_pcm(duration_s=1.25, amplitude=0.35), play_fn=lambda _p: None,
                input_fn=lambda _msg: next(overwrite_answers), out_stream=io.StringIO(),
            )
            self.assertEqual(len(updated), 3)
            by_id = {e["id"]: e for e in updated}
            self.assertAlmostEqual(by_id[prompts[0]["id"]]["duration_s"], 1.25, places=3)

    def test_rejects_unsafe_duplicate_ids_and_symlink_escape_before_writing(self) -> None:
        base_prompt = rec.load_prompts(REPO_ROOT / "prompts" / "v0.1.jsonl")[0]
        called = False

        def _never_record() -> bytes:
            nonlocal called
            called = True
            return make_sine_pcm(duration_s=0.5, amplitude=0.2)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for idx, bad_id in enumerate(("../escape", "foo/bar", r"foo\bar", ".hidden", "a..b", "ok\n", "a" * 129, "")):
                bad_prompt = {**base_prompt, "id": bad_id}
                out_dir = root / f"bad_{idx}"
                with self.assertRaises(ValueError):
                    rec.run_session([bad_prompt], out_dir, record_fn=_never_record, play_fn=lambda _p: None, input_fn=lambda _m: "")
                self.assertFalse(out_dir.exists(), f"Output dir created for unsafe id {bad_id!r}")
                pfile = root / f"prompts_{idx}.jsonl"
                pfile.write_text(json.dumps(bad_prompt) + "\n", encoding="utf-8")
                with self.assertRaises(ValueError):
                    rec.load_prompts(pfile)

            dup_dir = root / "dup_session"
            with self.assertRaises(ValueError):
                rec.run_session([base_prompt, dict(base_prompt)], dup_dir, record_fn=_never_record, play_fn=lambda _p: None, input_fn=lambda _m: "")
            self.assertFalse(dup_dir.exists())

            sym_dir = root / "sym_session"
            sym_dir.mkdir()
            outside = root / "outside.wav"
            outside.write_bytes(b"keep")
            (sym_dir / f"{base_prompt['id']}.wav").symlink_to(outside)
            with self.assertRaises(ValueError):
                rec.run_session([base_prompt], sym_dir, record_fn=_never_record, play_fn=lambda _p: None, input_fn=lambda _m: "")
            self.assertEqual(outside.read_bytes(), b"keep")
            self.assertFalse(called)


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

            # 1. Missing WAV
            d1 = base / "missing_wav"
            entries = self._build_valid_session(d1)
            (d1 / entries[0]["wav"]).unlink()
            _, errs = pkg.validate_session(d1)
            self.assertTrue(any("missing WAV" in e for e in errs))

            # 2. Wrong sample rate (48 kHz)
            d2 = base / "bad_rate"
            entries = self._build_valid_session(d2)
            write_custom_wav(d2 / entries[0]["wav"], make_sine_pcm(0.5, 0.2, sample_rate=48000), sample_rate=48000)
            _, errs = pkg.validate_session(d2)
            self.assertTrue(any("sample_rate=16000" in e for e in errs))

            # 3. Stereo WAV
            d3 = base / "stereo"
            entries = self._build_valid_session(d3)
            write_custom_wav(d3 / entries[0]["wav"], make_sine_pcm(0.5, 0.2) * 2, channels=2)
            _, errs = pkg.validate_session(d3)
            self.assertTrue(any("mono" in e for e in errs))

            # 4. PII & host paths in manifest
            d4 = base / "pii"
            entries = self._build_valid_session(d4)
            entries[0]["mic"] = "/home/alice/openrayneo"
            entries[1]["speaker_id"] = "user@example.com"
            entries[2]["reference"] = "Connect device aa:bb:cc:dd:ee:ff from Users/bob"
            rec.write_manifest_atomic(d4 / "manifest.jsonl", entries)
            _, errs = pkg.validate_session(d4)
            joined = "\n".join(errs)
            self.assertIn("unix_host_path", joined)
            self.assertIn("email_address", joined)
            self.assertIn("mac_address", joined)
            self.assertIn("users_path", joined)

            # 5. Empty reference
            d5 = base / "empty_ref"
            entries = self._build_valid_session(d5)
            entries[0]["reference"] = "   "
            rec.write_manifest_atomic(d5 / "manifest.jsonl", entries)
            _, errs = pkg.validate_session(d5)
            self.assertTrue(any("reference must be a non-empty string" in e for e in errs))

    def test_validate_only_and_jsonl_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            session_dir = Path(tmp) / "rec"
            out_dir = Path(tmp) / "dataset"
            self._build_valid_session(session_dir)

            val = pkg.package_dataset(session_dir, out_dir, validate_only=True)
            self.assertEqual(val["status"], "ok")
            self.assertEqual(val["clip_count"], 3)
            self.assertFalse(out_dir.exists())

            stale_shard = out_dir / "data" / "test-00000-of-00001.parquet"
            stale_shard.parent.mkdir(parents=True, exist_ok=True)
            stale_shard.write_bytes(b"PAR1stale")

            fb = pkg.package_dataset(session_dir, out_dir, export_format="jsonl")
            self.assertEqual(fb["format"], "jsonl")
            self.assertTrue(fb["metadata_only"])
            self.assertTrue((out_dir / "metadata_only.jsonl").exists())
            self.assertFalse((out_dir / "data" / "test.jsonl").exists())
            self.assertFalse(stale_shard.exists())
            readme_text = (out_dir / "README.md").read_text(encoding="utf-8")
            self.assertEqual(pkg.verify_dataset_card(readme_text, metadata_only=True), [])
            self.assertTrue(pkg.verify_dataset_card(readme_text, metadata_only=False))
            self.assertIn("metadata-only", readme_text.lower())
            self.assertNotIn("data_files:", readme_text)
            self.assertNotIn("data/test-*", readme_text)
            self.assertNotIn("configs:", readme_text)

    def test_privacy_rejects_paths_and_secrets_without_echoing_values(self) -> None:
        secrets = [
            ("/mnt/recordings/alice/clip.wav", "reference", "unix_host_path"),
            ("/mnt/recordings/secret_path.wav", "wav", "unix_host_path"),
            ("/tmp/private_take.wav", "mic", "unix_host_path"),
            ("/var/lib/private/take", "mic", "unix_host_path"),
            ("/root/.cache/take", "mic", "unix_host_path"),
            (r"C:\Users\alice\clip.wav", "reference", "windows_drive_path"),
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
            self.assertIn("unix_host_path", joined)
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

                stale = out_dir / "data" / "test-00001-of-00002.parquet"
                stale.parent.mkdir(parents=True, exist_ok=True)
                stale.write_bytes(b"PAR1stale")
                pkg.package_dataset(session_dir, out_dir, export_format="parquet")
                self.assertFalse(stale.exists())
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

    @unittest.skipUnless(HAS_PYARROW, "pyarrow not installed")
    def test_parquet_export_hf_audio_struct_roundtrip(self) -> None:
        import pyarrow as pa
        import pyarrow.parquet as pq

        with tempfile.TemporaryDirectory() as tmp:
            session_dir = Path(tmp) / "rec"
            out_dir = Path(tmp) / "dataset"
            entries = self._build_valid_session(session_dir)

            summary = pkg.package_dataset(session_dir, out_dir, export_format="parquet")
            self.assertEqual(summary["format"], "parquet")
            parquet_path = out_dir / "data" / "test-00000-of-00001.parquet"
            self.assertTrue(parquet_path.exists())

            table = pq.read_table(parquet_path)
            self.assertEqual(table.num_rows, len(entries))
            expected_audio_type = pa.struct([pa.field("bytes", pa.binary()), pa.field("path", pa.string())])
            self.assertEqual(table.schema.field("audio").type, expected_audio_type)

            hf_meta = json.loads(table.schema.metadata[b"huggingface"].decode("utf-8"))
            self.assertEqual(hf_meta["info"]["features"]["audio"]["_type"], "Audio")
            self.assertEqual(hf_meta["info"]["features"]["audio"]["sampling_rate"], 16000)

            rows = table.to_pylist()
            for row, expected in zip(rows, entries):
                self.assertEqual(row["id"], expected["id"])
                self.assertEqual(row["audio"]["path"], f"{expected['id']}.wav")
                self.assertEqual(row["audio"]["bytes"], (session_dir / expected["wav"]).read_bytes())
                self.assertEqual(row["reference"], expected["reference"])
                self.assertEqual(row["expected_terms"], expected["expected_terms"])
                self.assertEqual(row["pause_expected"], expected["pause_expected"])

            readme_text = (out_dir / "README.md").read_text(encoding="utf-8")
            self.assertEqual(pkg.verify_dataset_card(readme_text), [])
            self.assertIn("path: data/test-00000-of-00001.parquet", readme_text)
            self.assertNotIn("data/test-*", readme_text)
            self.assertIn("num_examples: 3", readme_text)


if __name__ == "__main__":
    unittest.main()
