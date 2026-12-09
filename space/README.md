---
title: Voice Coding Agent & Wearable EN/ZH ASR Leaderboard
emoji: 🎙️
colorFrom: indigo
colorTo: blue
sdk: static
app_file: index.html
pinned: false
license: apache-2.0
datasets:
  - zhen9436/voice-agent-asr-bench-dataset
---

# Voice Coding Agent & Wearable EN/ZH ASR Leaderboard

A static, zero-cold-start Hugging Face Space for comparing local speech-to-text models on real-world developer voice-coding prompts and wearable microphone recordings.

- **Benchmark Code & Harness (GitHub):** https://github.com/zhentan/voice-agent-asr-bench
- **Evaluation Dataset (CC-BY-4.0):** https://huggingface.co/datasets/zhen9436/voice-agent-asr-bench-dataset

## What This Leaderboard Measures

- **Mixed Error Rate (`MER%`)**: Character-level error rate on CJK Han characters combined with word-level error rate on Latin/numeric tokens after NFKC normalization and punctuation stripping.
- **Code-Switch Retention (`Code-Switch%`)**: Percentage of bilingual `en-zh` clips where both Chinese characters and English technical terms are preserved without silent translation or script collapse.
- **Tech-Term Hit (`Tech-Term%`)**: Case-insensitive NFKC hit rate on curated developer vocabulary, CLI flags, and homophones (`cargo clippy`, `git rebase`, `vLLM`, `tool calling`, `bye` vs `buy`).
- **Single-Stream `batch=1` Latency & VRAM**: Sequential wall-clock `p50`/`p95` latency (ms), real-time speed factor (`RTFx`), and peak GPU VRAM (GiB) on consumer hardware.

## Local Preview & Submission

1. Clone the benchmark harness from GitHub and run it locally against the dataset or your recorded `manifest.jsonl`:
   ```bash
   git clone https://github.com/zhentan/voice-agent-asr-bench.git
   cd voice-agent-asr-bench
   uv run python -m asr_bench --manifest recordings/manifest.jsonl --models models.yaml --out results/results.json
   ```
2. Preview this Space locally with zero dependencies:
   ```bash
   uv run --no-project python -m http.server 7860 --directory space
   ```
3. Validate privacy & schema gates (dry-run by default) before publishing:
   ```bash
   uv run --no-project python scripts/publish_hf.py --dry-run --space-dir space --results-file results/results.json
   ```
4. Submit new model runs by opening a pull request on [GitHub](https://github.com/zhentan/voice-agent-asr-bench) with updated `results/results.json` and `space/data/results.json` conforming to `SCHEMA.md`.

## License

- Code and Space UI: Apache-2.0
- Prompt scripts and packaged benchmark audio: CC-BY-4.0
