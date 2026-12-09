# Weekly & Incremental Benchmark Updates

This runbook explains how to add newly released ASR models to `models.yaml` and run incremental local RTX 3090 benchmark updates without re-evaluating already completed models.

## 1. Prerequisites

- Linux workstation with NVIDIA GPU (`nvidia-smi` accessible, e.g. PCI bus GPU `0` = RTX 3090).
- [`uv`](https://docs.astral.sh/uv/) installed on `PATH`.
- Local ASR virtualenv (`vllm` + `transformers` + `torch`) at `~/.local/share/openrayneo/asr-venv/bin`, or set `ASR_VENV_BIN=/path/to/venv/bin` / pass `--asr-venv`.
- Recorded evaluation set directory (e.g. `recordings/v0.1` containing `manifest.jsonl` and `16 kHz` mono PCM16 WAV clips).
- Optional: `onnx-asr` (`uv run --with onnx-asr --with onnxruntime-gpu ...`) or Docker + NVIDIA Container Toolkit for `docker-vllm` entries.

## 2. Adding a New Model

1. Append a new entry under `models:` in `models.yaml` conforming to `SCHEMA.md` section 3 (`model_id`, `display_name`, `hf_repo`, `engine`, `precision`, `transcript_mode`, `enabled: true`, `engine_args`).
2. Run the incremental updater:

```bash
uv run --no-project --with PyYAML python scripts/update_benchmark.py \
  --dir recordings/v0.1 \
  --models-config models.yaml \
  --results results/results.json \
  --sync-space space/data/results.json \
  --gpu 0 \
  --repeats 3
```

What happens automatically:
- Already-evaluated models with `status: "ok"` in `results/results.json` are skipped.
- Previously failed models (`status: "error"`) and newly added enabled models are evaluated.
- If `openrayneo-asr-vllm.service` is active on GPU 0, it is stopped before GPU runs and **always restored in a `finally:` block** once the run finishes or aborts. Pass `--skip-service-pause` if you do not run that user service.
- Merged results are validated against `SCHEMA.md` (zero host paths, zero tokens), sorted by `mer_pct` ascending then `p50_ms` ascending, and written atomically to `results/results.json` and `space/data/results.json`.

### Useful Flags

- Re-evaluate one specific model (for example after upgrading `vllm` or `transformers`):

```bash
uv run --no-project --with PyYAML python scripts/update_benchmark.py \
  --dir recordings/v0.1 \
  --models qwen3-asr-1.7b \
  --force \
  --sync-space space/data/results.json
```

- Run an optional `enabled: false` model (e.g. `parakeet-tdt-0.6b-v3` or `cohere-transcribe-2.0-vllm-docker`):

```bash
uv run --no-project --with PyYAML --with onnx-asr --with onnxruntime-gpu \
  python scripts/update_benchmark.py \
  --dir recordings/v0.1 \
  --models parakeet-tdt-0.6b-v3 \
  --sync-space space/data/results.json
```

## 3. Automated GitHub Actions (Space Sync + Weekly Model Radar)

Two GitHub Actions workflows automate discovery and publishing without needing a cloud GPU:

1. **Auto-sync HF Space on push (`.github/workflows/sync-hf-space.yml`):**
   - Runs unit tests, JS syntax checks, `results.json` ↔ `space/data/results.json` parity, and `scripts/publish_hf.py --dry-run` on every PR and push to `main`.
   - On `push` to `main` (or manual `workflow_dispatch`), automatically pushes `space/` to `https://huggingface.co/spaces/zhen9436/voice-agent-asr-bench` when the `HF_TOKEN` repository secret is configured.
   - **One-time setup:** create a fine-grained Hugging Face token with **Write** permission scoped only to `zhen9436/voice-agent-asr-bench`, then save it as `HF_TOKEN` in GitHub **Settings → Secrets and variables → Actions**.
2. **Weekly ASR Release Radar (`.github/workflows/asr-release-radar.yml`):**
   - Runs every Monday at `16:00 UTC` (or manually via `workflow_dispatch`) using `scripts/asr_release_radar.py`.
   - Scans Hugging Face Hub for (a) tracked models in `models.yaml` updated since `evaluated_at` in `results/results.json`, and (b) newly released or trending EN/ZH open ASR models with 24 GiB VRAM fit estimates.
   - Opens or updates a single `model-radar` GitHub Issue (deduplicated by `radar-fingerprint`). Mute unwanted repos by adding `owner/repo` lines to `.github/radar-ignore.txt`.

### Manual Publishing Fallback

Always run dry-run first to inspect the privacy & schema gate before pushing manually:

```bash
uv run --no-project --with PyYAML python scripts/publish_hf.py --space-dir space --results-file results/results.json
# Once verified and authenticated via `hf auth login`:
uv run --no-project --with huggingface_hub --with PyYAML python scripts/publish_hf.py \
  --space-dir space --results-file results/results.json --space-repo zhen9436/voice-agent-asr-bench --push
```

## 4. Automated Weekly Updates (`systemd --user` Timer)

Create `~/.config/systemd/user/voice-agent-asr-bench.service`:

```ini
[Unit]
Description=Incremental Voice Agent ASR Benchmark Update
After=network-online.target

[Service]
Type=oneshot
WorkingDirectory=%h/Projects/voice-agent-asr-bench
Environment=CUDA_DEVICE_ORDER=PCI_BUS_ID
Environment=CUDA_VISIBLE_DEVICES=0
Environment=NO_PROXY=127.0.0.1,localhost,::1
ExecStart=/usr/bin/env uv run --no-project --with PyYAML python scripts/update_benchmark.py \
  --dir recordings/v0.1 \
  --models-config models.yaml \
  --results results/results.json \
  --sync-space space/data/results.json \
  --gpu 0 \
  --repeats 3
```

Create `~/.config/systemd/user/voice-agent-asr-bench.timer`:

```ini
[Unit]
Description=Run incremental ASR benchmark weekly (Sunday 03:30 local)

[Timer]
OnCalendar=Sun *-*-* 03:30:00
RandomizedDelaySec=15m
Persistent=true

[Install]
WantedBy=timers.target
```

Enable and verify:

```bash
systemctl --user daemon-reload
systemctl --user enable --now voice-agent-asr-bench.timer
systemctl --user list-timers voice-agent-asr-bench.timer
```

### Cron Alternative

If you prefer `crontab -e` instead of `systemd --user`:

```cron
30 3 * * 0 cd $HOME/Projects/voice-agent-asr-bench && uv run --no-project --with PyYAML python scripts/update_benchmark.py --dir recordings/v0.1 --sync-space space/data/results.json >> local_results/weekly-update.log 2>&1
```
