# Voice Coding Agent & Wearable EN/ZH ASR Benchmark

An open, reproducible benchmark evaluating local speech-to-text models on the real-world intersection that standard studio leaderboards miss:

1. **Single-stream `batch=1` latency (`p50`/`p95` ms) & Peak VRAM** on consumer GPUs (e.g. RTX 3090).
2. **Intra-sentence EN↔ZH code-switching** (catching models that silently translate Mandarin into broken English or corrupt mixed syllables).
3. **Developer & voice-agent vocabulary + homophones** (`git rebase`, `cargo clippy`, `vLLM`, `tool calling`, `Raspberry Pi 5`, `bye` vs `buy`).
4. **Wearable / bone-conduction microphone acoustics** (e.g. RayNeo iO Ch1) and multi-sentence pause handling.

## Repository Layout

- `prompts/v0.1.jsonl` — 60 curated bilingual developer prompts (5 buckets × 12 prompts).
- `scripts/record_eval_set.py` — Interactive PipeWire recording CLI (`16 kHz` mono PCM16 WAV + `manifest.jsonl`).
- `scripts/package_hf_dataset.py` — Exports a clean CC-BY-4.0 Hugging Face Parquet audio dataset + Dataset Card.
- `asr_bench/` — Modular multi-engine benchmark harness (`vllm`, `transformers`, `faster-whisper`, `onnx-asr`, optional Docker `vllm`).
- `models.yaml` — Declarative catalog of benchmarked ASR models & serving configs.
- `scripts/update_benchmark.py` — Incremental updater merging newly benchmarked models into `results/results.json`.
- `space/` — Static Hugging Face Space leaderboard (sortable table, Pareto scatter plot, category filters, token diff viewer).
- `scripts/publish_hf.py` — Dry-run-by-default uploader for Hugging Face Dataset + Space (`--push` required to upload).
- `SCHEMA.md` — Canonical JSON/JSONL schema shared across all tools.

## License

- Code: Apache-2.0 (`LICENSE`).
- Dataset prompts & audio packages: CC-BY-4.0.
