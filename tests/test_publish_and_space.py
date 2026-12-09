"""Hermetic unit tests for sample fixtures, static HF Space UI, and publish_hf.py."""

from __future__ import annotations

import contextlib, copy, io, json, os, re, shutil, struct, subprocess, sys, tempfile, types, unittest, wave
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import publish_gates  # noqa: E402
import publish_hf  # noqa: E402

VALID_DATASET_CARD = """---
license: cc-by-4.0
language:
  - en
  - zh
task_categories:
  - automatic-speech-recognition
tags:
  - asr
configs:
  - config_name: default
    data_files:
      - split: test
        path: data/test-*
dataset_info:
  features:
    - name: id
      dtype: string
    - name: audio
      dtype:
        audio:
          sampling_rate: 16000
---

# voice-agent-asr-bench-test
Clean metadata.
"""


def _make_clean_wav_bytes(num_frames: int = 160, *, sample_rate: int = 16000, channels: int = 1, sampwidth: int = 2) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(sampwidth)
        wf.setframerate(sample_rate)
        wf.writeframes(b"\x00\x00" * num_frames * channels)
    return buf.getvalue()


def _append_wav_chunk(wav_bytes: bytes, chunk_id: bytes, payload: bytes) -> bytes:
    pad = b"\x00" if len(payload) % 2 else b""
    body = wav_bytes[8:] + chunk_id + struct.pack("<I", len(payload)) + payload + pad
    return b"RIFF" + struct.pack("<I", len(body)) + body


def _write_parquet_shard(path: Path, wav_bytes: bytes, audio_path: str = "c1.wav") -> bool:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError:
        path.write_bytes(b"PAR1fakebodyPAR1")
        return False
    schema = pa.schema([
        pa.field("id", pa.string()),
        pa.field("audio", pa.struct([pa.field("bytes", pa.binary()), pa.field("path", pa.string())])),
    ])
    tbl = pa.Table.from_pylist([{"id": "c1", "audio": {"bytes": wav_bytes, "path": audio_path}}], schema=schema)
    pq.write_table(tbl, path)
    return True


class TestSampleFixtures(unittest.TestCase):
    def test_sample_and_space_results_conform_to_schema(self) -> None:
        sample_path = REPO_ROOT / "results" / "sample_results.json"
        results_path = REPO_ROOT / "results" / "results.json"
        space_path = REPO_ROOT / "space" / "data" / "results.json"
        self.assertTrue(sample_path.is_file() and space_path.is_file())
        sample_raw = sample_path.read_text(encoding="utf-8")
        space_raw = space_path.read_text(encoding="utf-8")
        expected_space = results_path.read_text(encoding="utf-8") if results_path.is_file() else sample_raw
        self.assertEqual(space_raw, expected_space)

        for label, raw in (("sample_results.json", sample_raw), ("space/data/results.json", space_raw)):
            data = json.loads(raw)
            self.assertEqual(publish_hf.validate_results_schema(data), [])
            self.assertEqual(publish_hf.check_privacy_decoded(data), [])
            self.assertEqual(data["schema_version"], "1.0")
            self.assertGreaterEqual(len(data["models"]), 3)
            self.assertEqual(publish_hf.scan_text_for_secrets(raw, label), [])

        sample_data = json.loads(sample_raw)
        self.assertEqual(sample_data["dataset"]["name"], "sample-fixture-v0.1")
        self.assertTrue(any(m["peak_vram_mib"] is None for m in sample_data["models"]))
        self.assertTrue(any(c["code_switch_retention_pct"] is None for m in sample_data["models"] for c in m["by_category"].values()))

    def test_schema_accepts_blind_null_metrics_and_optional_category_rtfx(self) -> None:
        data = json.loads((REPO_ROOT / "results" / "sample_results.json").read_text(encoding="utf-8"))
        blind = copy.deepcopy(data)
        blind["dataset"]["has_references"] = False
        for model in blind["models"]:
            model["peak_vram_mib"] = None
            for k in ("mer_pct", "code_switch_retention_pct", "tech_term_hit_pct"):
                model["metrics"][k] = None
            for cat in model["by_category"].values():
                for k in ("mer_pct", "code_switch_retention_pct", "tech_term_hit_pct"):
                    cat[k] = None
                cat["rtfx"] = 18.5
            for clip in model["clips"]:
                clip.update({"language": None, "reference": "", "mer_pct": None, "code_switch_retained": None, "term_hits": None, "term_total": None})
        self.assertEqual(publish_hf.validate_results_schema(blind), [])

    def test_schema_rejects_bad_types_non_str_engine_and_bad_category_rtfx(self) -> None:
        base = json.loads((REPO_ROOT / "results" / "sample_results.json").read_text(encoding="utf-8"))

        bad_nan = copy.deepcopy(base)
        bad_nan["models"][0]["metrics"]["p50_ms"] = float("nan")
        self.assertTrue(any("p50_ms" in e for e in publish_hf.validate_results_schema(bad_nan)))

        bad_gpu = copy.deepcopy(base)
        bad_gpu["models"][0]["gpu_name"] = {"vendor": "nvidia"}
        self.assertTrue(any("gpu_name" in e for e in publish_hf.validate_results_schema(bad_gpu)))

        bad_idx = copy.deepcopy(base)
        del bad_idx["hardware"]["gpu_index"]
        self.assertTrue(any("gpu_index" in e for e in publish_hf.validate_results_schema(bad_idx)))

        # Item #21: object/list engine must never crash with TypeError; string/NaN category rtfx rejected
        for bad_eng in ({"nested": "vllm"}, ["vllm"], 42):
            bad_obj = copy.deepcopy(base)
            bad_obj["models"][0]["engine"] = bad_eng
            errs = publish_hf.validate_results_schema(bad_obj)
            self.assertTrue(any("models[0].engine" in e for e in errs), errs)

        first_cat = next(iter(base["models"][0]["by_category"]))
        for bad_rtfx in ("fast", -1.0, float("nan")):
            bad_cat = copy.deepcopy(base)
            bad_cat["models"][0]["by_category"][first_cat]["rtfx"] = bad_rtfx
            errs = publish_hf.validate_results_schema(bad_cat)
            self.assertTrue(any("rtfx" in e for e in errs), errs)


class TestSpaceStaticBundle(unittest.TestCase):
    def test_space_readme_frontmatter(self) -> None:
        fm, errors = publish_hf.parse_yaml_frontmatter((REPO_ROOT / "space" / "README.md").read_text(encoding="utf-8"))
        self.assertEqual(errors, [])
        assert fm is not None
        self.assertEqual((fm.get("sdk"), fm.get("app_file"), fm.get("pinned"), fm.get("license")), ("static", "index.html", False, "apache-2.0"))
        for key in ("title", "emoji", "colorFrom", "colorTo"):
            self.assertTrue(isinstance(fm.get(key), str) and fm[key].strip(), f"missing frontmatter {key}")

    def test_space_html_css_js_structure_and_xss_safety(self) -> None:
        space_dir = REPO_ROOT / "space"
        index_html = (space_dir / "index.html").read_text(encoding="utf-8")
        styles_css = (space_dir / "styles.css").read_text(encoding="utf-8")
        app_js = (space_dir / "app.js").read_text(encoding="utf-8")

        self.assertEqual(re.findall(r'https?://[^\s"\'<>)]+', styles_css), [], "External URL in styles.css")
        self.assertEqual(
            re.findall(r'<(?:script|link|img|iframe|audio|video|source)\b[^>]*\b(?:src|href)\s*=\s*["\']https?://', index_html, re.IGNORECASE),
            [],
            "External subresource URL in index.html",
        )
        allowed_links = {
            "https://github.com/zhentan/voice-agent-asr-bench",
            "https://github.com/zhentan/voice-agent-asr-bench.git",
            "https://huggingface.co/datasets/zhen9436/voice-agent-asr-bench-dataset",
        }
        found_urls = set(re.findall(r'https?://[^\s"\'<>)]+', index_html))
        self.assertTrue(found_urls.issubset(allowed_links), f"Unexpected external URL(s) in index.html: {found_urls - allowed_links}")
        self.assertIn("https://github.com/zhentan/voice-agent-asr-bench", found_urls)
        self.assertIn("https://huggingface.co/datasets/zhen9436/voice-agent-asr-bench-dataset", found_urls)
        for snippet in ("prefers-color-scheme: dark", 'data-theme="dark"', "max-width: 1380px", ".diff-skip-notice"):
            self.assertIn(snippet, styles_css)
        self.assertIn('id="theme-toggle"', index_html)
        html_ids = set(re.findall(r'\bid="([^"]+)"', index_html))
        js_ids = set(re.findall(r'getElementById\("([^"]+)"\)', app_js))
        self.assertGreater(len(js_ids), 10)
        self.assertEqual(js_ids - html_ids, set())

        js_files = sorted(space_dir.glob("*.js"))
        self.assertTrue(any(p.name == "app.js" for p in js_files))
        unsafe_sinks = ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write", "eval(", "new Function")
        for js_path in js_files:
            src = js_path.read_text(encoding="utf-8")
            for sink in unsafe_sinks:
                self.assertNotIn(sink, src, f"Unsafe DOM sink {sink!r} in {js_path.name}")
            self.assertLessEqual(len(src.splitlines()), 550, f"{js_path.name} exceeds 550 LOC")
        for py_path in (SCRIPTS_DIR / "publish_hf.py", SCRIPTS_DIR / "publish_gates.py"):
            self.assertLessEqual(len(py_path.read_text(encoding="utf-8").splitlines()), 550)


class TestSpaceJsRuntime(unittest.TestCase):
    def test_node_vm_tokenizer_han_ranges_p95_dp_and_render_caps(self) -> None:
        node_script = r"""
const fs = require("fs"), vm = require("vm"), assert = require("assert");
function makeNode(tag) {
  return {
    tagName: tag, nodeType: 1, attrs: {}, children: [], style: {},
    setAttribute(k, v) { this.attrs[k] = v; },
    appendChild(c) {
      if (!c || typeof c !== "object" || typeof c.nodeType !== "number") throw new TypeError("appendChild requires Node");
      this.children.push(c); return c;
    },
    replaceChildren() { this.children = []; },
  };
}
const sandbox = {
  window: {}, console, Int32Array, Math, Number, String, Array, Object, Set, Map, URL,
  document: {
    createElement: (tag) => makeNode(tag),
    createTextNode: (text) => ({ nodeType: 3, textContent: String(text) }),
    addEventListener: () => {},
  },
};
sandbox.window = sandbox;
vm.createContext(sandbox);
vm.runInContext(fs.readFileSync("space/app.js", "utf8"), sandbox);
vm.runInContext(fs.readFileSync("space/diff.js", "utf8"), sandbox);

const vb = sandbox.window.VoiceBench, diff = sandbox.window.VoiceBenchDiff;
const plain = (v) => JSON.parse(JSON.stringify(v));

// Item #23: explicit Unicode Han ranges (Ext B/G/H/I, CJK radicals checked before SEP_CHAR_RE) + underscore/NFKC
assert.strictEqual(diff.isHanCodePoint(0x31350), true);
assert.strictEqual(diff.isHanCodePoint(0x2ebf0), true);
assert.strictEqual(diff.isHanCodePoint(0x2e80), true);
assert.strictEqual(diff.isHanCodePoint(0x2e9a), false);
assert.deepStrictEqual(plain(diff.tokenizeMixed("max_model_len").map((t) => t.key)), ["max", "model", "len"]);
const eqOps = plain(diff.computeTokenDiff("max_model_len", "max model len"));
assert.ok(Array.isArray(eqOps) && eqOps.length === 3 && eqOps.every((op) => op.type === "eq"));

const hanInput = "试\u{20000}和\u{30000}\u{31350}\u{2EBF0}\u2E80〇_vLLM_ＡＢＣ!";
const hanToks = plain(diff.tokenizeMixed(hanInput));
assert.deepStrictEqual(
  hanToks.map((t) => t.key),
  ["试", "\u{20000}", "和", "\u{30000}", "\u{31350}", "\u{2EBF0}", "\u2E80", "〇", "vllm", "abc"]
);
assert.deepStrictEqual(hanToks.map((t) => t.isCjk), [true, true, true, true, true, true, true, true, false, false]);

// Nearest-rank p95 + by_category.p95_ms precedence
assert.strictEqual(vb.percentile([10, 110], 0.95), 110);
assert.strictEqual(vb.percentile([10, 20, 30, 40, 50], 0.95), 50);
const mA = { metrics: { p95_ms: 110 }, by_category: { en_code: { clip_count: 1, mer_pct: 0, p50_ms: 60 } },
  clips: [{ category: "en_code", duration_s: 2, p50_ms: 60, latencies_ms: [10, 110] }] };
assert.strictEqual(vb.resolveModelMetrics(mA, "en_code").p95_ms, 110);
const mB = { metrics: { p95_ms: 110 }, by_category: { en_code: { clip_count: 1, mer_pct: 0, p50_ms: 60, p95_ms: 99.5 } },
  clips: [{ category: "en_code", duration_s: 2, p50_ms: 60, latencies_ms: [10, 110] }] };
assert.strictEqual(vb.resolveModelMetrics(mB, "en_code").p95_ms, 99.5);

// Item #25: bound actual (m+1)*(n+1) DP cells AND rendered tokens independently
const expectedSkip = { skipped: true, reason: "Transcript too long for token diff" };
// Case 1: 1-token ref + 250,000-token hyp (previously bypassed m*n <= 250000!)
const hugeHyp = "w ".repeat(250000).trim();
assert.deepStrictEqual(plain(diff.computeTokenDiff("a", hugeHyp)), expectedSkip);
const hostHuge = makeNode("div");
diff.renderDiffTokens(hostHuge, "a", hugeHyp, true);
assert.strictEqual(hostHuge.children.length, 2);
assert.strictEqual(hostHuge.children[0].attrs.class, "diff-skip-notice");
assert.strictEqual(hostHuge.children[1].attrs.class, "diff-plain-text");
// Case 2: 1-token ref + 4001-token hyp (8004 DP cells <= 250000, exceeds MAX_RENDER_TOKENS)
assert.deepStrictEqual(plain(diff.computeTokenDiff("a", "w ".repeat(4001).trim())), expectedSkip);
// Case 3: 499 x 500 (m*n=249500 <= 250000, but (m+1)*(n+1)=250500 > 250000)
const r499 = Array.from({ length: 499 }, (_, i) => `r${i}`).join(" ");
const h500 = Array.from({ length: 500 }, (_, i) => `h${i}`).join(" ");
assert.deepStrictEqual(plain(diff.computeTokenDiff(r499, h500)), expectedSkip);

// Defensive coercion never passes plain object into appendChild
assert.strictEqual(vb.strOr({ bad: 1 }), "—");
const td = vb.el("td", { title: { bad: 1 } }, { bad: 1 });
assert.strictEqual(td.children.length, 0);
assert.strictEqual("title" in td.attrs, false);
console.log("NODE_VM_OK");
"""
        proc = subprocess.run(["node", "-e", node_script], cwd=REPO_ROOT, capture_output=True, text=True, check=False)
        self.assertEqual(proc.returncode, 0, msg=proc.stderr or proc.stdout)
        self.assertIn("NODE_VM_OK", proc.stdout)


class TestPublishHfCliAndGates(unittest.TestCase):
    def _copy_space(self, tmp_dir: Path) -> Path:
        dest = tmp_dir / "space"
        shutil.copytree(REPO_ROOT / "space", dest)
        return dest

    def _make_valid_dataset(self, tmp_dir: Path, *, wav_bytes: bytes | None = None, card: str = VALID_DATASET_CARD) -> Path:
        ds_dir = tmp_dir / "dataset"
        (ds_dir / "data").mkdir(parents=True)
        (ds_dir / "README.md").write_text(card, encoding="utf-8")
        _write_parquet_shard(ds_dir / "data" / "test-00000-of-00001.parquet", _make_clean_wav_bytes() if wav_bytes is None else wav_bytes)
        return ds_dir

    def test_dry_run_cli_and_default_mode_without_hf_hub(self) -> None:
        proc = subprocess.run([sys.executable, str(SCRIPTS_DIR / "publish_hf.py"), "--dry-run"], cwd=REPO_ROOT, capture_output=True, text=True, check=False)
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        for token in ("MODE: DRY-RUN", "PRE-FLIGHT PRIVACY & INTEGRITY GATE: PASSED", "data/results.json", "--push"):
            self.assertIn(token, proc.stdout)

        buf = io.StringIO()
        with mock.patch.dict(sys.modules, {"huggingface_hub": None}), contextlib.redirect_stdout(buf):
            rc = publish_hf.main(["--space-dir", str(REPO_ROOT / "space")])
        self.assertEqual(rc, 0)
        self.assertIn("MODE: DRY-RUN", buf.getvalue())

    def test_privacy_gate_unified_decoded_rules_and_zero_echo(self) -> None:
        cases = [
            ("local_home_path", "/home/alice/private_recording.wav", "alice"),
            ("local_home_path", "/Users/bob/recordings/clip.wav", "bob"),
            ("local_home_path", "/root/secret_key.pem", "secret_key.pem"),
            ("local_home_path", "C:/Users/carol/private.wav", "carol"),
            ("users_path", r"Users\dave\clip.wav", "dave"),
            ("users_path", "Users/erin/clip.wav", "erin"),
            ("local_host_path", "/mnt/recordings/session_01/take.wav", "/mnt/recordings"),
            ("local_host_path", "/media/usb_drive/take.wav", "usb_drive"),
            ("local_host_path", "/tmp/raw_capture_99.wav", "raw_capture_99"),
            ("local_host_path", "/var/log/private_asr.log", "private_asr"),
            ("local_host_path", r"D:\audio\private_take.wav", "private_take"),
            ("email_address", "contact private.person@example.com for audio", "private.person@example.com"),
            ("hf_token", "token hf_secretToken12345", "hf_secretToken12345"),
            ("github_token", "token ghp_secret123456", "ghp_secret123456"),
            ("github_token", "token gho_secret123456", "gho_secret123456"),
            ("api_key", "key sk-projSecret987654321", "sk-projSecret987654321"),
            ("api_key", "key AIzaSySecretKey1234567", "AIzaSySecretKey1234567"),
            ("api_key", "aws AKIAIOSFODNN7EXAMPLE", "AKIAIOSFODNN7EXAMPLE"),
            ("bearer_token", "Authorization: Bearer eyJhbGciOiJIUzI1NiJ9", "eyJhbGciOiJIUzI1NiJ9"),
            ("mac_address", "device aa:bb:cc:dd:ee:ff connected", "aa:bb:cc:dd:ee:ff"),
        ]
        for expected_rule, secret_val, forbidden_echo in cases:
            with self.subTest(rule=expected_rule, secret_val=secret_val):
                with tempfile.TemporaryDirectory() as tmp:
                    space_copy = self._copy_space(Path(tmp))
                    results_path = space_copy / "data" / "results.json"
                    data = json.loads(results_path.read_text(encoding="utf-8"))
                    data["models"][0]["clips"][0]["hypothesis"] = secret_val
                    results_path.write_text(json.dumps(data).replace("/mnt/", r"\u002fmnt\u002f"), encoding="utf-8")
                    plan = publish_hf.validate_space_staging(space_copy, "org/space")
                    self.assertTrue(any(expected_rule in e for e in plan.errors), plan.errors)
                    self.assertNotIn(forbidden_echo, "\n".join(plan.errors))

    def test_zero_verbatim_untrusted_echo_for_app_file_yaml_and_shard_names(self) -> None:
        # Item #6: rejected app_file / sdk, malformed YAML (both PyYAML and fallback), secret shard filename
        with tempfile.TemporaryDirectory() as tmp:
            space_copy = self._copy_space(Path(tmp))
            (space_copy / "README.md").write_text(
                "---\ntitle: Bad\nemoji: x\ncolorFrom: a\ncolorTo: b\nsdk: bad_sdk_hf_Leak111\n"
                "app_file: /home/alice/secret_app_hf_Leak222.html\npinned: false\nlicense: mit\n---\n",
                encoding="utf-8",
            )
            plan = publish_hf.validate_space_staging(space_copy, "org/space")
            joined = "\n".join(plan.errors)
            self.assertIn("frontmatter field 'app_file'", joined)
            self.assertIn("sdk must be 'static'", joined)
            for leaked in ("secret_app_hf_Leak222", "bad_sdk_hf_Leak111", "alice"):
                self.assertNotIn(leaked, joined)

            malformed_md = "---\ntitle: Good\nbad_yaml_secret hf_SecretYamlLine333\n---\n"
            for patch_yaml in (False, True):
                ctx = mock.patch.dict(sys.modules, {"yaml": None}) if patch_yaml else contextlib.nullcontext()
                with ctx:
                    fm, errs = publish_hf.parse_yaml_frontmatter(malformed_md)
                self.assertIsNone(fm)
                msg = "\n".join(errs)
                self.assertIn("line 3", msg)
                self.assertNotIn("hf_SecretYamlLine333", msg)
                self.assertNotIn("bad_yaml_secret", msg)

            ds_dir = Path(tmp) / "ds_secret_shard"
            (ds_dir / "data").mkdir(parents=True)
            (ds_dir / "README.md").write_text(VALID_DATASET_CARD, encoding="utf-8")
            _write_parquet_shard(ds_dir / "data" / "test-hf_SecretShard444.parquet", _make_clean_wav_bytes())
            ds_plan = publish_hf.validate_dataset_staging(ds_dir, "org/ds")
            ds_msg = "\n".join(ds_plan.errors)
            self.assertIn("dataset shard #1", ds_msg)
            self.assertIn("hf_token", ds_msg)
            self.assertNotIn("hf_SecretShard444", ds_msg)

    def test_pinned_fd_staging_supports_0111_dirs_and_rejects_symlinks_and_fifos(self) -> None:
        # Item #2: search-only 0111 dirs work via O_PATH; symlinks and FIFOs rejected without blocking
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            target = tmp_path / "outside.txt"
            target.write_text("outside", encoding="utf-8")

            space_0111 = self._copy_space(tmp_path / "s1")
            data_dir = space_0111 / "data"
            os.chmod(data_dir, 0o111)
            try:
                plan_0111 = publish_hf.validate_space_staging(space_0111, "org/space")
            finally:
                os.chmod(data_dir, 0o755)
            self.assertEqual(plan_0111.errors, [])
            self.assertEqual([f.rel_path for f in plan_0111.files], list(publish_hf.SPACE_ALLOWLIST))

            # Symlinks in space & dataset
            space_sym = self._copy_space(tmp_path / "s2")
            (space_sym / "linked.txt").symlink_to(target)
            self.assertTrue(any("symlink is forbidden" in e for e in publish_hf.validate_space_staging(space_sym, "org/space").errors))

            space_fifo = self._copy_space(tmp_path / "s3")
            (space_fifo / "app.js").unlink()
            os.mkfifo(space_fifo / "app.js")
            fifo_plan = publish_hf.validate_space_staging(space_fifo, "org/space")
            self.assertTrue(any("not a regular file" in e for e in fifo_plan.errors), fifo_plan.errors)

            ds_dir = self._make_valid_dataset(tmp_path / "d1")
            (ds_dir / "linked.parquet").symlink_to(target)
            self.assertTrue(any("symlink is forbidden" in e for e in publish_hf.validate_dataset_staging(ds_dir, "org/ds").errors))

    def test_space_allowlist_and_forbidden_audio_parquet_binary_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            space_copy = self._copy_space(Path(tmp))
            (space_copy / "unrelated_notes.txt").write_text("harmless\n", encoding="utf-8")
            plan = publish_hf.validate_space_staging(space_copy, "org/space")
            self.assertEqual(plan.errors, [])
            self.assertEqual([f.rel_path for f in plan.files], list(publish_hf.SPACE_ALLOWLIST))

        for fname, payload in (
            ("stray.wav", b"RIFF\x00\x00\x00\x00"), ("stray.ogg", b"OggS\x00\x00\x00\x00"),
            ("stray.flac", b"fLaC\x00\x00\x00\x00"), ("stray.mp3", b"ID3\x03\x00\x00\x00"),
            ("stray.opus", b"OggS\x00\x00\x00\x00"), ("stray.pcm", b"\x00\x01\x02\x03"),
            ("leak.parquet", b"PAR1fakebodyPAR1"), ("mystery.bin", b"\xff\xfe\xfd\x00\x80\x81"),
        ):
            with self.subTest(fname=fname), tempfile.TemporaryDirectory() as tmp:
                space_copy = self._copy_space(Path(tmp))
                (space_copy / fname).write_bytes(payload)
                self.assertTrue(publish_hf.validate_space_staging(space_copy, "org/space").errors)

    def test_embedded_wav_validation_and_pyarrow_push_gate(self) -> None:
        # Item #3: direct WAV validation (runs stdlib-only and with pyarrow)
        clean_wav = _make_clean_wav_bytes(160)
        self.assertEqual(publish_gates.validate_clean_wav_bytes(clean_wav, "clip"), [])
        list_wav = _append_wav_chunk(clean_wav, b"LIST", b"INFOINAM\x04\x00\x00\x00test")
        truncated_wav = clean_wav[:-5]
        stereo_wav = _make_clean_wav_bytes(160, channels=2)
        wrong_sr_wav = _make_clean_wav_bytes(160, sample_rate=8000)

        for label, bad_wav in (("riff0000", b"RIFF0000"), ("truncated", truncated_wav), ("list_info", list_wav), ("stereo", stereo_wav), ("8khz", wrong_sr_wav)):
            with self.subTest(wav=label):
                self.assertTrue(publish_gates.validate_clean_wav_bytes(bad_wav, label))
                with tempfile.TemporaryDirectory() as tmp:
                    ds_dir = self._make_valid_dataset(Path(tmp), wav_bytes=bad_wav)
                    if publish_gates._import_pyarrow_parquet() is not None:
                        plan = publish_hf.validate_dataset_staging(ds_dir, "org/ds", require_deep=True)
                        self.assertTrue(plan.errors, f"Expected Parquet WAV failure for {label}")

        # Missing pyarrow: --dry-run marks PARTIAL VALIDATION; --push / require_deep=True FAILS CLOSED
        with tempfile.TemporaryDirectory() as tmp:
            ds_dir = self._make_valid_dataset(Path(tmp))
            with mock.patch.dict(sys.modules, {"pyarrow": None, "pyarrow.parquet": None}):
                strict_plan = publish_hf.validate_dataset_staging(ds_dir, "org/ds", require_deep=True)
                self.assertTrue(any("pyarrow is required" in e for e in strict_plan.errors), strict_plan.errors)

                out_dry, err_push = io.StringIO(), io.StringIO()
                with contextlib.redirect_stdout(out_dry):
                    rc_dry = publish_hf.main(["--dataset-dir", str(ds_dir), "--dataset-repo", "org/ds", "--dry-run"])
                self.assertEqual(rc_dry, 0)
                self.assertIn("PARTIAL VALIDATION", out_dry.getvalue())

                with contextlib.redirect_stderr(err_push):
                    rc_push = publish_hf.main(["--dataset-dir", str(ds_dir), "--dataset-repo", "org/ds", "--push"])
                self.assertEqual(rc_push, 1)
                self.assertIn("pyarrow is required", err_push.getvalue())

    def test_dataset_wildcard_card_rewrite_and_bad_input_rejection(self) -> None:
        # Item #4: multi-split wildcard card rewrites staged README.md to exact sorted shards without mutating source
        multi_card = (
            "---\nlicense: cc-by-4.0\npretty_name: \"ASR Bench: v0.1\"\n"
            "configs:\n  - config_name: default\n    data_files:\n"
            "      - split: train\n        path: data/train-*.parquet\n"
            "      - split: test\n        path: data/test-*.parquet\n"
            "dataset_info:\n  features:\n    - name: audio\n      dtype:\n        audio:\n          sampling_rate: 16000\n"
            "---\n\n# Body Heading\nPreserved body.\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            ds_dir, stage_dir = Path(tmp) / "ds", Path(tmp) / "stage"
            stage_dir.mkdir()
            (ds_dir / "data").mkdir(parents=True)
            (ds_dir / "README.md").write_text(multi_card, encoding="utf-8")
            wav = _make_clean_wav_bytes()
            for name in ("train-00001-of-00002.parquet", "train-00000-of-00002.parquet", "test-00000-of-00001.parquet", "unrelated.parquet"):
                _write_parquet_shard(ds_dir / "data" / name, wav)

            plan = publish_hf.validate_dataset_staging(ds_dir, "org/ds", stage_dir=stage_dir)
            self.assertEqual(plan.errors, [])
            self.assertNotIn("data/unrelated.parquet", [f.rel_path for f in plan.files])
            self.assertIn("data/train-*.parquet", (ds_dir / "README.md").read_text(encoding="utf-8"))

            staged_card = (stage_dir / "README.md").read_text(encoding="utf-8")
            self.assertNotIn("*", staged_card)
            self.assertIn("# Body Heading\nPreserved body.\n", staged_card)
            fm, fm_errs = publish_hf.parse_yaml_frontmatter(staged_card)
            self.assertEqual(fm_errs, [])
            assert fm is not None
            self.assertEqual(fm["pretty_name"], "ASR Bench: v0.1")
            df = fm["configs"][0]["data_files"]
            self.assertEqual(df[0], {"split": "train", "path": ["data/train-00000-of-00002.parquet", "data/train-00001-of-00002.parquet"]})
            self.assertEqual(df[1], {"split": "test", "path": "data/test-00000-of-00001.parquet"})

            # Stray WAV, missing shard, metadata-only JSONL, and checked-in template dataset/
            ds2 = self._make_valid_dataset(Path(tmp) / "d2")
            (ds2 / "scratch.txt").write_text("not in card", encoding="utf-8")
            ok_buf = io.StringIO()
            with contextlib.redirect_stdout(ok_buf):
                rc = publish_hf.main(["--dataset-dir", str(ds2), "--dataset-repo", "org/bench-ds", "--dry-run"])
            self.assertEqual(rc, 0)
            self.assertIn("data/test-00000-of-00001.parquet", ok_buf.getvalue())
            self.assertNotIn("scratch.txt", ok_buf.getvalue())

            (ds2 / "rejected_take.wav").write_bytes(b"RIFF\x00\x00\x00\x00")
            self.assertTrue(any("forbidden raw audio file" in e for e in publish_hf.validate_dataset_staging(ds2, "org/ds").errors))
            (ds2 / "rejected_take.wav").unlink()
            (ds2 / "data" / "test-00000-of-00001.parquet").unlink()
            self.assertTrue(any("matched no Parquet shards" in e for e in publish_hf.validate_dataset_staging(ds2, "org/ds").errors))
            (ds2 / "data" / "test-metadata.jsonl").write_text('{"id":"c1"}\n', encoding="utf-8")
            self.assertTrue(any("metadata-only JSONL" in e for e in publish_hf.validate_dataset_staging(ds2, "org/ds").errors))
            repo_ds = REPO_ROOT / "dataset"
            if list((repo_ds / "data").glob("*.parquet")):
                self.assertEqual(publish_hf.validate_dataset_staging(repo_ds, "org/ds").errors, [])
            else:
                self.assertTrue(any("matched no Parquet shards" in e for e in publish_hf.validate_dataset_staging(repo_ds, "org/ds").errors))

    def test_private_push_aborts_if_public_and_overrides_block_leaks(self) -> None:
        for repo_is_private, expected_rc, expected_uploads in ((False, 2, 0), (True, 0, 1)):
            with self.subTest(repo_is_private=repo_is_private):
                uploaded_files: list[str] = []

                class FakeHfApi:
                    def __init__(self) -> None:
                        self.repo_info_calls: list[dict] = []
                        self.upload_calls: list[dict] = []

                    def whoami(self) -> dict:
                        return {"name": "tester"}

                    def create_repo(self, **kwargs) -> None:
                        pass

                    def repo_info(self, **kwargs):
                        self.repo_info_calls.append(kwargs)
                        return types.SimpleNamespace(private=repo_is_private)

                    def upload_folder(self, **kwargs) -> None:
                        self.upload_calls.append(kwargs)
                        root = Path(kwargs["folder_path"])
                        uploaded_files.extend(sorted(p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()))

                fake_api = FakeHfApi()
                fake_mod = types.SimpleNamespace(HfApi=lambda: fake_api)
                with tempfile.TemporaryDirectory() as tmp:
                    space_copy = self._copy_space(Path(tmp))
                    (space_copy / "do_not_upload.txt").write_text("local only\n", encoding="utf-8")
                    out_buf, err_buf = io.StringIO(), io.StringIO()
                    with mock.patch.dict(sys.modules, {"huggingface_hub": fake_mod}), contextlib.redirect_stdout(out_buf), contextlib.redirect_stderr(err_buf):
                        rc = publish_hf.main(["--space-dir", str(space_copy), "--space-repo", "org/private-target", "--private", "--push"])
                self.assertEqual(rc, expected_rc, msg=err_buf.getvalue())
                self.assertEqual(fake_api.repo_info_calls, [{"repo_id": "org/private-target", "repo_type": "space"}])
                self.assertEqual(len(fake_api.upload_calls), expected_uploads)
                if not repo_is_private:
                    self.assertIn("ABORTING UPLOAD", err_buf.getvalue())
                    self.assertIn("PUBLIC", err_buf.getvalue())
                else:
                    self.assertEqual(uploaded_files, sorted(publish_hf.SPACE_ALLOWLIST))

        with tempfile.TemporaryDirectory() as tmp:
            override_ok = Path(tmp) / "custom_results.json"
            shutil.copy2(REPO_ROOT / "results" / "sample_results.json", override_ok)
            ok_buf, err_buf = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(ok_buf):
                self.assertEqual(publish_hf.main(["--space-dir", str(REPO_ROOT / "space"), "--results-file", str(override_ok), "--dry-run"]), 0)
            self.assertIn("data/results.json", ok_buf.getvalue())
            bad_data = json.loads(override_ok.read_text(encoding="utf-8"))
            bad_data["models"][0]["error"] = "leak hf_secretToken999"
            override_ok.write_text(json.dumps(bad_data), encoding="utf-8")
            with contextlib.redirect_stderr(err_buf):
                self.assertEqual(publish_hf.main(["--space-dir", str(REPO_ROOT / "space"), "--results-file", str(override_ok), "--dry-run"]), 1)
            self.assertIn("hf_token", err_buf.getvalue())
            self.assertNotIn("hf_secretToken999", err_buf.getvalue())

        err_missing = io.StringIO()
        with mock.patch.dict(sys.modules, {"huggingface_hub": None}), contextlib.redirect_stderr(err_missing):
            rc = publish_hf.main(["--space-dir", str(REPO_ROOT / "space"), "--space-repo", "org/bench", "--push"])
        self.assertEqual(rc, 2)
        self.assertIn("huggingface_hub is not installed", err_missing.getvalue())


if __name__ == "__main__":
    unittest.main()
