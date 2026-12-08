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
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import publish_hf  # noqa: E402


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
        self.assertEqual(data["schema_version"], "1.0")
        self.assertEqual(data["dataset"]["name"], "sample-fixture-v0.1")
        self.assertGreaterEqual(len(data["models"]), 3)
        self.assertEqual(publish_hf.scan_text_for_secrets(sample_raw, "sample_results.json"), [])

        # Confirm nullable peak_vram_mib and nullable code_switch_retention_pct are exercised
        self.assertTrue(any(m["peak_vram_mib"] is None for m in data["models"]))
        self.assertTrue(
            any(
                cat_metrics["code_switch_retention_pct"] is None
                for m in data["models"]
                for cat_metrics in m["by_category"].values()
            )
        )

    def test_schema_accepts_blind_null_metrics(self) -> None:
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
                clip["reference"] = ""
                clip["mer_pct"] = None
                clip["code_switch_retained"] = None
                clip["term_hits"] = None
                clip["term_total"] = None
        self.assertEqual(publish_hf.validate_results_schema(blind), [])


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

        # Zero external CDN dependencies in HTML/CSS
        for name, content in (("index.html", index_html), ("styles.css", styles_css)):
            urls = re.findall(r'https?://[^\s"\'<>)]+', content)
            self.assertEqual(urls, [], f"External CDN/URL found in {name}: {urls}")

        # Light + dark theme support
        self.assertIn("prefers-color-scheme: dark", styles_css)
        self.assertIn('data-theme="dark"', styles_css)
        self.assertIn('id="theme-toggle"', index_html)

        # Every DOM id queried by app.js exists in index.html
        html_ids = set(re.findall(r'\bid="([^"]+)"', index_html))
        js_ids = set(re.findall(r'getElementById\("([^"]+)"\)', app_js))
        self.assertGreater(len(js_ids), 10)
        self.assertEqual(js_ids - html_ids, set())

        # Static XSS guard: no unsafe HTML sinks in any Space JS module
        js_files = sorted(space_dir.glob("*.js"))
        self.assertTrue(any(p.name == "app.js" for p in js_files))
        unsafe_sinks = ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write", "eval(", "new Function")
        for js_path in js_files:
            src = js_path.read_text(encoding="utf-8")
            for sink in unsafe_sinks:
                self.assertNotIn(sink, src, f"Unsafe DOM sink {sink!r} found in {js_path.name}")
            # Enforce LOC hygiene
            self.assertLessEqual(len(src.splitlines()), 550, f"{js_path.name} exceeds 550 LOC")


class TestPublishHfCliAndGates(unittest.TestCase):
    def _copy_space(self, tmp_dir: Path) -> Path:
        dest = tmp_dir / "space"
        shutil.copytree(REPO_ROOT / "space", dest)
        return dest

    def test_dry_run_cli_succeeds_without_network_or_hf_hub(self) -> None:
        proc = subprocess.run(
            [sys.executable, str(REPO_ROOT / "scripts" / "publish_hf.py"), "--dry-run"],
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

    def test_privacy_gate_fails_closed_on_home_path(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            space_copy = self._copy_space(Path(tmp))
            results_path = space_copy / "data" / "results.json"
            data = json.loads(results_path.read_text(encoding="utf-8"))
            data["models"][0]["clips"][0]["hypothesis"] = "read /home/user/private.wav now"
            results_path.write_text(json.dumps(data), encoding="utf-8")

            plan = publish_hf.validate_space_staging(space_copy, "org/space")
            self.assertTrue(any("local_home_path" in e for e in plan.errors), plan.errors)

            err_buf = io.StringIO()
            with contextlib.redirect_stderr(err_buf):
                rc = publish_hf.main(["--space-dir", str(space_copy), "--dry-run"])
            self.assertEqual(rc, 1)
            self.assertIn("FAILED", err_buf.getvalue())

    def test_privacy_gate_fails_closed_on_secret_tokens_and_emails(self) -> None:
        leak_samples = [
            ("hf_token", "token = hf_secretToken12345"),
            ("github_token", "token = ghp_secret123456"),
            ("github_token", "token = gho_secret123456"),
            ("bearer_token", "Authorization: Bearer eyJhbGciOiJIUzI1NiJ9"),
            ("email_address", "contact private.person@example.com for audio"),
            ("local_home_path", "path /Users/alice/recordings/clip.wav"),
        ]
        for expected_rule, leaked_line in leak_samples:
            with self.subTest(rule=expected_rule, leaked_line=leaked_line):
                with tempfile.TemporaryDirectory() as tmp:
                    space_copy = self._copy_space(Path(tmp))
                    (space_copy / "notes.txt").write_text(leaked_line + "\n", encoding="utf-8")
                    plan = publish_hf.validate_space_staging(space_copy, "org/space")
                    self.assertTrue(any(expected_rule in e for e in plan.errors), plan.errors)

    def test_space_gate_fails_closed_on_stray_audio_files(self) -> None:
        for ext in (".wav", ".pcm", ".opus"):
            with self.subTest(ext=ext):
                with tempfile.TemporaryDirectory() as tmp:
                    space_copy = self._copy_space(Path(tmp))
                    (space_copy / f"stray_clip{ext}").write_bytes(b"RIFF\x00\x00\x00\x00")
                    plan = publish_hf.validate_space_staging(space_copy, "org/space")
                    self.assertTrue(any("forbidden raw audio file" in e for e in plan.errors), plan.errors)

                    err_buf = io.StringIO()
                    with contextlib.redirect_stderr(err_buf):
                        rc = publish_hf.main(["--space-dir", str(space_copy), "--dry-run"])
                    self.assertEqual(rc, 1)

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

    def test_dataset_staging_validates_and_blocks_leaks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ds_dir = Path(tmp) / "dataset"
            ds_dir.mkdir()
            (ds_dir / "README.md").write_text("# Dataset Card\nClean metadata.\n", encoding="utf-8")
            (ds_dir / "train-00000.parquet").write_bytes(b"PAR1fakebinary")

            ok_buf = io.StringIO()
            with contextlib.redirect_stdout(ok_buf):
                rc = publish_hf.main(["--dataset-dir", str(ds_dir), "--dataset-repo", "org/bench-ds", "--dry-run"])
            self.assertEqual(rc, 0)
            self.assertIn("train-00000.parquet", ok_buf.getvalue())

            (ds_dir / "README.md").write_text("Leaked path /home/user/audio\n", encoding="utf-8")
            err_buf = io.StringIO()
            with contextlib.redirect_stderr(err_buf):
                rc_bad = publish_hf.main(["--dataset-dir", str(ds_dir), "--dataset-repo", "org/bench-ds", "--dry-run"])
            self.assertEqual(rc_bad, 1)
            self.assertIn("local_home_path", err_buf.getvalue())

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
