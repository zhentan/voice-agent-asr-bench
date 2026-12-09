# Voice Coding Agent & Wearable EN/ZH ASR Benchmark

- **Live Leaderboard (HF Space):** https://huggingface.co/spaces/zhen9436/voice-agent-asr-bench
- **Public Dataset (CC-BY-4.0, HF Hub):** https://huggingface.co/datasets/zhen9436/voice-agent-asr-bench-dataset
- **Source Code & Harness (GitHub):** https://github.com/zhentan/voice-agent-asr-bench

An open, reproducible benchmark evaluating local speech-to-text models on the real-world intersection that standard studio leaderboards miss:

1. **Single-stream `batch=1` latency (`p50`/`p95` ms) & Peak VRAM** on consumer GPUs (e.g. RTX 3090).
2. **Intra-sentence EN↔ZH code-switching** (catching models that silently translate Mandarin into broken English or corrupt mixed syllables).
3. **Developer & voice-agent vocabulary + homophones** (`git rebase`, `cargo clippy`, `vLLM`, `tool calling`, `Raspberry Pi 5`, `bye` vs `buy`).
4. **Wearable / bone-conduction microphone acoustics** (e.g. RayNeo iO Ch1) and multi-sentence pause handling.

## Quick Start

```bash
git clone https://github.com/zhentan/voice-agent-asr-bench.git
cd voice-agent-asr-bench

# Option A: Generate the zero-voiceprint Apache-2.0 multi-speaker TTS v0.1 dataset
uv run python scripts/generate_tts_eval_set.py --prompts prompts/v0.1.jsonl --out-dir recordings/v0.1-tts --engine all

# Option B: Record your own private local eval set (stays gitignored in recordings/)
uv run python scripts/record_eval_set.py --prompts prompts/v0.1.jsonl --out-dir recordings/v0.1

# Run the multi-engine benchmark incrementally across models in models.yaml
uv run --no-project --with PyYAML python scripts/update_benchmark.py \
  --manifest recordings/v0.1-tts/manifest.jsonl \
  --models models.yaml \
  --results results/results.json \
  --space-results space/data/results.json \
  --repeats 3 --gpu 0

# Preview the static leaderboard locally
uv run --no-project python -m http.server 7860 --directory space
```

## Repository Layout

- `prompts/v0.1.jsonl` — 60 curated bilingual developer prompts (5 buckets × 12 prompts).
- `scripts/generate_tts_eval_set.py` — Hybrid Apache-2.0 multi-speaker TTS generator (`Kokoro-82M` + `Qwen3-TTS-12Hz-1.7B-CustomVoice`).
- `scripts/record_eval_set.py` — Interactive PipeWire recording CLI (`16 kHz` mono PCM16 WAV + `manifest.jsonl`).
- `scripts/package_hf_dataset.py` — Exports a clean CC-BY-4.0 Hugging Face Parquet audio dataset + Dataset Card.
- `asr_bench/` — Modular multi-engine benchmark harness (`vllm`, `transformers`, `faster-whisper`, `onnx-asr`, optional Docker `vllm`).
- `models.yaml` — Declarative catalog of benchmarked ASR models & serving configs.
- `scripts/update_benchmark.py` — Incremental updater merging newly benchmarked models into `results/results.json`.
- `space/` — Static Hugging Face Space leaderboard (sortable table, Pareto scatter plot, category filters, token diff viewer).
- `scripts/publish_hf.py` — Dry-run-by-default uploader for Hugging Face Dataset + Space (`--push` required to upload).
- `scripts/asr_release_radar.py` — Weekly Hugging Face Hub scanner detecting tracked weight updates and new EN/ZH ASR releases.
- `.github/workflows/` — Automated HF Space sync on `main` push (`sync-hf-space.yml`) and weekly ASR Release Radar issue generator (`asr-release-radar.yml`).
- `SCHEMA.md` — Canonical JSON/JSONL schema shared across all tools.

## License

- Code: Apache-2.0 (`LICENSE`).
- Dataset prompts & audio packages: CC-BY-4.0.
