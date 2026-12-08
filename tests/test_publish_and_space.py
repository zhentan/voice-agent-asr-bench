"""Hermetic unit tests for sample fixtures, static HF Space UI, and publish_hf.py."""

from __future__ import annotations

import contextlib
import copy
import io
import json
import re
import shutil
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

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


class TestSampleFixtures(unittest.TestCase):
    def test_sample_and_space_results_conform_to_schema(self) -> None:
        sample_path = REPO_ROOT / "results" / "sample_results.json"
        space_path = REPO_ROOT / "space" / "data" / "results.json"
        self.assertTrue(sample_path.is_file(), "results/sample_results.json must exist")
        self.assertTrue(space_path.is_file(), "space/data/results.json must exist")

        sample_raw = sample_path.read_text(encoding="utf-8")
        space_raw = space_path.read_text(encoding="utf-8")
        self.assertEqual(sample_raw, space_raw, "space/data/results.json should match results/sample_results.json")

        data = json.loads(sample_raw)
        self.assertEqual(publish_hf.validate_results_schema(data), [])
        self.assertEqual(publish_hf.check_privacy_decoded(data), [])
        self.assertEqual(data["schema_version"], "1.0")
        self.assertEqual(data["dataset"]["name"], "sample-fixture-v0.1")
        self.assertGreaterEqual(len(data["models"]), 3)
        self.assertEqual(publish_hf.scan_text_for_secrets(sample_raw, "sample_results.json"), [])

        self.assertTrue(any(m["peak_vram_mib"] is None for m in data["models"]))
        self.assertTrue(
            any(
                cat_metrics["code_switch_retention_pct"] is None
                for m in data["models"]
                for cat_metrics in m["by_category"].values()
            )
        )

    def test_schema_accepts_blind_null_metrics_and_null_language(self) -> None:
        data = json.loads((REPO_ROOT / "results" / "sample_results.json").read_text(encoding="utf-8"))
        blind = copy.deepcopy(data)
        blind["dataset"]["has_references"] = False
        for model in blind["models"]:
            model["peak_vram_mib"] = None
            model["metrics"]["mer_pct"] = None
            model["metrics"]["code_switch_retention_pct"] = None
            model["metrics"]["tech_term_hit_pct"] = None
            for cat_metrics in model["by_category"].values():
                cat_metrics["mer_pct"] = None
                cat_metrics["code_switch_retention_pct"] = None
                cat_metrics["tech_term_hit_pct"] = None
            for clip in model["clips"]:
                clip["language"] = None
                clip["reference"] = ""
                clip["mer_pct"] = None
                clip["code_switch_retained"] = None
                clip["term_hits"] = None
                clip["term_total"] = None
        self.assertEqual(publish_hf.validate_results_schema(blind), [])

    def test_schema_rejects_nan_object_gpu_name_and_missing_gpu_index(self) -> None:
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


class TestSpaceStaticBundle(unittest.TestCase):
    def test_space_readme_frontmatter(self) -> None:
        readme_path = REPO_ROOT / "space" / "README.md"
        self.assertTrue(readme_path.is_file())
        fm, errors = publish_hf.parse_yaml_frontmatter(readme_path.read_text(encoding="utf-8"))
        self.assertEqual(errors, [])
        assert fm is not None
        self.assertEqual(fm.get("sdk"), "static")
        self.assertEqual(fm.get("app_file"), "index.html")
        self.assertIs(fm.get("pinned"), False)
        self.assertEqual(fm.get("license"), "apache-2.0")
        for key in ("title", "emoji", "colorFrom", "colorTo"):
            self.assertTrue(isinstance(fm.get(key), str) and fm[key].strip(), f"missing frontmatter {key}")

    def test_space_html_css_js_structure_and_xss_safety(self) -> None:
        space_dir = REPO_ROOT / "space"
        index_html = (space_dir / "index.html").read_text(encoding="utf-8")
        styles_css = (space_dir / "styles.css").read_text(encoding="utf-8")
        app_js = (space_dir / "app.js").read_text(encoding="utf-8")

        for name, content in (("index.html", index_html), ("styles.css", styles_css)):
            urls = re.findall(r'https?://[^\s"\'<>)]+', content)
            self.assertEqual(urls, [], f"External CDN/URL found in {name}: {urls}")

        self.assertIn("prefers-color-scheme: dark", styles_css)
        self.assertIn('data-theme="dark"', styles_css)
        self.assertIn("max-width: 1380px", styles_css)
        self.assertIn(".diff-skip-notice", styles_css)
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
                self.assertNotIn(sink, src, f"Unsafe DOM sink {sink!r} found in {js_path.name}")
            self.assertLessEqual(len(src.splitlines()), 550, f"{js_path.name} exceeds 550 LOC")

        for py_path in (SCRIPTS_DIR / "publish_hf.py", SCRIPTS_DIR / "publish_gates.py"):
            self.assertLessEqual(len(py_path.read_text(encoding="utf-8").splitlines()), 550)


class TestSpaceJsRuntime(unittest.TestCase):
    def test_node_vm_tokenizer_nearest_rank_p95_dp_cap_and_coercion(self) -> None:
        node_script = r"""
const fs = require("fs");
const vm = require("vm");
const assert = require("assert");

function makeNode(tag) {
  return {
    tagName: tag,
    nodeType: 1,
    attrs: {},
    children: [],
    style: {},
    setAttribute(k, v) { this.attrs[k] = v; },
    appendChild(c) {
      if (!c || typeof c !== "object" || typeof c.nodeType !== "number") {
        throw new TypeError("appendChild requires a Node");
      }
      this.children.push(c);
      return c;
    },
    replaceChildren() { this.children = []; },
  };
}

const sandbox = {
  window: {},
  document: {
    createElement: (tag) => makeNode(tag),
    createTextNode: (text) => ({ nodeType: 3, textContent: String(text) }),
    addEventListener: () => {},
  },
  console,
  Int32Array,
  Math,
  Number,
  String,
  Array,
  Object,
  Set,
  Map,
  URL,
};
sandbox.window = sandbox;
vm.createContext(sandbox);
vm.runInContext(fs.readFileSync("space/app.js", "utf8"), sandbox);
vm.runInContext(fs.readFileSync("space/diff.js", "utf8"), sandbox);

const vb = sandbox.window.VoiceBench;
const diff = sandbox.window.VoiceBenchDiff;
const plain = (v) => JSON.parse(JSON.stringify(v));

// Finding #18: underscore splitting + NFKC + full Unicode Han (including non-BMP Ext B & G)
assert.deepStrictEqual(plain(diff.tokenizeMixed("max_model_len").map((t) => t.key)), ["max", "model", "len"]);
const eqOps = plain(diff.computeTokenDiff("max_model_len", "max model len"));
assert.ok(Array.isArray(eqOps) && eqOps.length === 3 && eqOps.every((op) => op.type === "eq"));

const hanToks = plain(diff.tokenizeMixed("试𠀀和𰀀ＡＢＣ!"));
assert.deepStrictEqual(hanToks.map((t) => t.key), ["试", "𠀀", "和", "𰀀", "abc"]);
assert.deepStrictEqual(hanToks.map((t) => t.isCjk), [true, true, true, true, false]);

// Finding #19: nearest-rank p95 (matching asr_bench/scoring.py) + prefer by_category.p95_ms
assert.strictEqual(vb.percentile([10, 110], 0.95), 110);
assert.strictEqual(vb.percentile([10, 20, 30, 40, 50], 0.95), 50);
const modelA = {
  metrics: { p95_ms: 110 },
  by_category: { en_code: { clip_count: 1, mer_pct: 0, p50_ms: 60 } },
  clips: [{ category: "en_code", duration_s: 2, p50_ms: 60, latencies_ms: [10, 110] }],
};
assert.strictEqual(vb.resolveModelMetrics(modelA, "en_code").p95_ms, 110);
const modelB = {
  metrics: { p95_ms: 110 },
  by_category: { en_code: { clip_count: 1, mer_pct: 0, p50_ms: 60, p95_ms: 99.5 } },
  clips: [{ category: "en_code", duration_s: 2, p50_ms: 60, latencies_ms: [10, 110] }],
};
assert.strictEqual(vb.resolveModelMetrics(modelB, "en_code").p95_ms, 99.5);

// Finding #20: DP cap at 250,000 cells + clean plain-text notice render
const longRef = Array.from({ length: 501 }, (_, i) => `w${i}`).join(" ");
const longHyp = Array.from({ length: 501 }, (_, i) => `h${i}`).join(" ");
const capped = plain(diff.computeTokenDiff(longRef, longHyp));
assert.deepStrictEqual(capped, { skipped: true, reason: "Transcript too long for token diff" });
const host = makeNode("div");
diff.renderDiffTokens(host, longRef, longHyp, true);
assert.strictEqual(host.children.length, 2);
assert.strictEqual(host.children[0].attrs.class, "diff-skip-notice");
assert.strictEqual(host.children[1].attrs.class, "diff-plain-text");

// Finding #13: defensive coercion never passes plain object into appendChild
assert.strictEqual(vb.strOr({ bad: 1 }), "—");
const td = vb.el("td", { title: { bad: 1 } }, { bad: 1 });
assert.strictEqual(td.children.length, 0);
assert.strictEqual("title" in td.attrs, false);
console.log("NODE_VM_OK");
"""
        proc = subprocess.run(
            ["node", "-e", node_script],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr or proc.stdout)
        self.assertIn("NODE_VM_OK", proc.stdout)


class TestPublishHfCliAndGates(unittest.TestCase):
    def _copy_space(self, tmp_dir: Path) -> Path:
        dest = tmp_dir / "space"
        shutil.copytree(REPO_ROOT / "space", dest)
        return dest

    def _make_valid_dataset(self, tmp_dir: Path) -> Path:
        ds_dir = tmp_dir / "dataset"
        (ds_dir / "data").mkdir(parents=True)
        (ds_dir / "README.md").write_text(VALID_DATASET_CARD, encoding="utf-8")
        pq_path = ds_dir / "data" / "test-00000-of-00001.parquet"
        try:
            import pyarrow as pa
            import pyarrow.parquet as pq
        except ImportError:
            pq_path.write_bytes(b"PAR1fakebodyPAR1")
        else:
            schema = pa.schema([
                pa.field("id", pa.string()),
                pa.field("audio", pa.struct([pa.field("bytes", pa.binary()), pa.field("path", pa.string())])),
            ])
            tbl = pa.Table.from_pylist([{"id": "c1", "audio": {"bytes": b"RIFF0000", "path": "c1.wav"}}], schema=schema)
            pq.write_table(tbl, pq_path)
        return ds_dir

    def test_dry_run_cli_succeeds_without_network_or_hf_hub(self) -> None:
        proc = subprocess.run(
            [sys.executable, str(SCRIPTS_DIR / "publish_hf.py"), "--dry-run"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        self.assertIn("MODE: DRY-RUN", proc.stdout)
        self.assertIn("PRE-FLIGHT PRIVACY & INTEGRITY GATE: PASSED", proc.stdout)
        self.assertIn("data/results.json", proc.stdout)
        self.assertIn("--push", proc.stdout)

    def test_default_mode_is_dry_run_without_huggingface_hub(self) -> None:
        buf = io.StringIO()
        with mock.patch.dict(sys.modules, {"huggingface_hub": None}):
            with contextlib.redirect_stdout(buf):
                rc = publish_hf.main(["--space-dir", str(REPO_ROOT / "space")])
        self.assertEqual(rc, 0)
        self.assertIn("MODE: DRY-RUN", buf.getvalue())

    def test_privacy_gate_decoded_and_never_echoes_secret_values(self) -> None:
        cases = [
            ("local_home_path", "/home/alice/private_recording.wav", "alice"),
            ("local_home_path", "/Users/bob/recordings/clip.wav", "bob"),
            ("local_home_path", "/root/secret_key.pem", "secret_key.pem"),
            ("local_host_path", "/mnt/recordings/session_01/take.wav", "/mnt/recordings"),
            ("local_host_path", "/tmp/raw_capture_99.wav", "raw_capture_99"),
            ("local_host_path", "/var/log/private_asr.log", "private_asr"),
            ("local_host_path", r"D:\audio\private_take.wav", "private_take"),
            ("email_address", "contact private.person@example.com for audio", "private.person@example.com"),
            ("hf_token", "token hf_secretToken12345", "hf_secretToken12345"),
            ("github_token", "token ghp_secret123456", "ghp_secret123456"),
            ("github_token", "token gho_secret123456", "gho_secret123456"),
            ("api_secret_key", "key sk-projSecret987654321", "sk-projSecret987654321"),
            ("api_secret_key", "key AIzaSySecretKey1234567", "AIzaSySecretKey1234567"),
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
                    # Escape slashes as \u002f to prove decoded JSON scanning catches escaped strings!
                    encoded = json.dumps(data).replace("/mnt/", r"\u002fmnt\u002f")
                    results_path.write_text(encoded, encoding="utf-8")

                    plan = publish_hf.validate_space_staging(space_copy, "org/space")
                    self.assertTrue(any(expected_rule in e for e in plan.errors), plan.errors)
                    joined = "\n".join(plan.errors)
                    self.assertNotIn(forbidden_echo, joined, f"Secret leaked in error output: {joined}")

    def test_space_allowlist_and_forbidden_audio_parquet_binary_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            space_copy = self._copy_space(Path(tmp))
            (space_copy / "unrelated_notes.txt").write_text("harmless local scratch\n", encoding="utf-8")
            plan = publish_hf.validate_space_staging(space_copy, "org/space")
            self.assertEqual(plan.errors, [])
            self.assertEqual([f.rel_path for f in plan.files], list(publish_hf.SPACE_ALLOWLIST))

        for fname, payload in (
            ("stray.wav", b"RIFF\x00\x00\x00\x00"),
            ("stray.ogg", b"OggS\x00\x00\x00\x00"),
            ("stray.flac", b"fLaC\x00\x00\x00\x00"),
            ("stray.mp3", b"ID3\x03\x00\x00\x00"),
            ("stray.opus", b"OggS\x00\x00\x00\x00"),
            ("stray.pcm", b"\x00\x01\x02\x03"),
            ("leak.parquet", b"PAR1fakebodyPAR1"),
            ("mystery.bin", b"\xff\xfe\xfd\x00\x80\x81"),
        ):
            with self.subTest(fname=fname):
                with tempfile.TemporaryDirectory() as tmp:
                    space_copy = self._copy_space(Path(tmp))
                    (space_copy / fname).write_bytes(payload)
                    plan = publish_hf.validate_space_staging(space_copy, "org/space")
                    self.assertTrue(plan.errors, f"Expected failure for stray {fname}")

    def test_symlinks_rejected_in_space_and_dataset(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            target = tmp_path / "outside.txt"
            target.write_text("outside", encoding="utf-8")

            space_copy = self._copy_space(tmp_path)
            (space_copy / "linked.txt").symlink_to(target)
            plan = publish_hf.validate_space_staging(space_copy, "org/space")
            self.assertTrue(any("symlink is forbidden" in e for e in plan.errors), plan.errors)

            ds_dir = self._make_valid_dataset(tmp_path)
            (ds_dir / "linked.parquet").symlink_to(target)
            ds_plan = publish_hf.validate_dataset_staging(ds_dir, "org/ds")
            self.assertTrue(any("symlink is forbidden" in e for e in ds_plan.errors), ds_plan.errors)

    def test_dataset_staging_selects_card_shards_and_rejects_bad_inputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ds_dir = self._make_valid_dataset(Path(tmp))
            (ds_dir / "scratch.txt").write_text("not in card", encoding="utf-8")

            ok_buf = io.StringIO()
            with contextlib.redirect_stdout(ok_buf):
                rc = publish_hf.main(["--dataset-dir", str(ds_dir), "--dataset-repo", "org/bench-ds", "--dry-run"])
            self.assertEqual(rc, 0)
            self.assertIn("data/test-00000-of-00001.parquet", ok_buf.getvalue())
            self.assertNotIn("scratch.txt", ok_buf.getvalue())

            # Stray WAV rejected
            (ds_dir / "rejected_take.wav").write_bytes(b"RIFF\x00\x00\x00\x00")
            wav_plan = publish_hf.validate_dataset_staging(ds_dir, "org/bench-ds")
            self.assertTrue(any("forbidden raw audio file" in e for e in wav_plan.errors), wav_plan.errors)
            (ds_dir / "rejected_take.wav").unlink()

            # Missing Parquet shard (checked-in template dataset/ or deleted shard) rejected
            (ds_dir / "data" / "test-00000-of-00001.parquet").unlink()
            missing_plan = publish_hf.validate_dataset_staging(ds_dir, "org/bench-ds")
            self.assertTrue(any("matched no Parquet shards" in e for e in missing_plan.errors), missing_plan.errors)

            # Metadata-only JSONL rejected
            (ds_dir / "data" / "test-metadata.jsonl").write_text('{"id":"c1"}\n', encoding="utf-8")
            jsonl_plan = publish_hf.validate_dataset_staging(ds_dir, "org/bench-ds")
            self.assertTrue(any("metadata-only JSONL" in e for e in jsonl_plan.errors), jsonl_plan.errors)

            # Checked-in template dataset/ without Parquet shard is rejected
            tpl_plan = publish_hf.validate_dataset_staging(REPO_ROOT / "dataset", "org/bench-ds")
            self.assertTrue(any("matched no Parquet shards" in e for e in tpl_plan.errors), tpl_plan.errors)

    def test_private_push_aborts_before_upload_if_repo_is_public(self) -> None:
        for repo_is_private, expected_rc, expected_uploads in ((False, 2, 0), (True, 0, 1)):
            with self.subTest(repo_is_private=repo_is_private):
                uploaded_files: list[str] = []

                class FakeHfApi:
                    def __init__(self) -> None:
                        self.create_calls: list[dict] = []
                        self.repo_info_calls: list[dict] = []
                        self.upload_calls: list[dict] = []

                    def whoami(self) -> dict:
                        return {"name": "tester"}

                    def create_repo(self, **kwargs) -> None:
                        self.create_calls.append(kwargs)

                    def repo_info(self, **kwargs):
                        self.repo_info_calls.append(kwargs)
                        return types.SimpleNamespace(private=repo_is_private)

                    def upload_folder(self, **kwargs) -> None:
                        self.upload_calls.append(kwargs)
                        root = Path(kwargs["folder_path"])
                        uploaded_files.extend(
                            sorted(p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file())
                        )

                fake_api = FakeHfApi()
                fake_mod = types.SimpleNamespace(HfApi=lambda: fake_api)

                with tempfile.TemporaryDirectory() as tmp:
                    space_copy = self._copy_space(Path(tmp))
                    (space_copy / "do_not_upload.txt").write_text("local only\n", encoding="utf-8")
                    out_buf, err_buf = io.StringIO(), io.StringIO()
                    with mock.patch.dict(sys.modules, {"huggingface_hub": fake_mod}):
                        with contextlib.redirect_stdout(out_buf), contextlib.redirect_stderr(err_buf):
                            rc = publish_hf.main(
                                [
                                    "--space-dir",
                                    str(space_copy),
                                    "--space-repo",
                                    "org/private-target",
                                    "--private",
                                    "--push",
                                ]
                            )

                self.assertEqual(rc, expected_rc, msg=err_buf.getvalue())
                self.assertEqual(len(fake_api.repo_info_calls), 1)
                self.assertEqual(
                    fake_api.repo_info_calls[0], {"repo_id": "org/private-target", "repo_type": "space"}
                )
                self.assertEqual(len(fake_api.upload_calls), expected_uploads)
                if not repo_is_private:
                    self.assertIn("ABORTING UPLOAD", err_buf.getvalue())
                    self.assertIn("PUBLIC", err_buf.getvalue())
                else:
                    self.assertEqual(uploaded_files, sorted(publish_hf.SPACE_ALLOWLIST))

    def test_space_gate_fails_closed_on_invalid_frontmatter_or_schema(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            space_copy = self._copy_space(Path(tmp))
            (space_copy / "README.md").write_text("---\ntitle: Bad\nsdk: gradio\n---\n", encoding="utf-8")
            results_path = space_copy / "data" / "results.json"
            bad_data = json.loads(results_path.read_text(encoding="utf-8"))
            bad_data["models"][0]["engine"] = "unknown-engine"
            results_path.write_text(json.dumps(bad_data), encoding="utf-8")

            plan = publish_hf.validate_space_staging(space_copy, "org/space")
            self.assertTrue(any("sdk must be 'static'" in e for e in plan.errors), plan.errors)
            self.assertTrue(any("models[0].engine" in e for e in plan.errors), plan.errors)

    def test_results_file_override_validates_and_blocks_leaks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            override_ok = Path(tmp) / "custom_results.json"
            shutil.copy2(REPO_ROOT / "results" / "sample_results.json", override_ok)

            ok_buf = io.StringIO()
            with contextlib.redirect_stdout(ok_buf):
                rc = publish_hf.main(
                    ["--space-dir", str(REPO_ROOT / "space"), "--results-file", str(override_ok), "--dry-run"]
                )
            self.assertEqual(rc, 0)
            self.assertIn("data/results.json", ok_buf.getvalue())

            bad_data = json.loads(override_ok.read_text(encoding="utf-8"))
            bad_data["models"][0]["error"] = "leak hf_secretToken999"
            override_ok.write_text(json.dumps(bad_data), encoding="utf-8")

            err_buf = io.StringIO()
            with contextlib.redirect_stderr(err_buf):
                rc_bad = publish_hf.main(
                    ["--space-dir", str(REPO_ROOT / "space"), "--results-file", str(override_ok), "--dry-run"]
                )
            self.assertEqual(rc_bad, 1)
            self.assertIn("hf_token", err_buf.getvalue())
            self.assertNotIn("hf_secretToken999", err_buf.getvalue())

    def test_push_fails_cleanly_when_huggingface_hub_missing(self) -> None:
        err_buf = io.StringIO()
        with mock.patch.dict(sys.modules, {"huggingface_hub": None}):
            with contextlib.redirect_stderr(err_buf):
                rc = publish_hf.main(
                    [
                        "--space-dir",
                        str(REPO_ROOT / "space"),
                        "--space-repo",
                        "example-org/voice-agent-asr-bench",
                        "--push",
                    ]
                )
        self.assertEqual(rc, 2)
        self.assertIn("huggingface_hub is not installed", err_buf.getvalue())


if __name__ == "__main__":
    unittest.main()
