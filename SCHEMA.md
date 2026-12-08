# Shared Data Contracts (`SCHEMA.md`)

All components (`dataset-kit`, `bench-harness`, `space-ui`) MUST conform to these exact field names and types.

## 1. Prompt Script (`prompts/v0.1.jsonl`)

60 JSON lines (5 categories × 12 prompts):

```json
{
  "id": "en_code_01",
  "category": "en_code",
  "text": "Run cargo clippy with all targets and treat warnings as errors.",
  "language": "en",
  "expected_terms": ["cargo clippy", "warnings"],
  "pause_expected": false,
  "notes": "Rust CLI tooling jargon"
}
```

- `category` enum: `"en_code"`, `"zh_code"`, `"code_switch"`, `"short_commands"`, `"multi_sentence_pauses"`.
- `language` enum: `"en"`, `"zh"`, `"en-zh"`.
- `text`: clean reference transcript (never embed `<pause>` markers in `text`; put speaker guidance in `notes`).
- `expected_terms`: list of key developer terms, commands, or homophones (`bye` vs `buy`, `tool calling`, `vLLM`, `Raspberry Pi 5`, etc.) checked case-insensitively / NFKC-normalized for `tech_term_hit_pct`.
- `pause_expected`: boolean (`true` for `multi_sentence_pauses` / Smart Turn pause prompts).

## 2. Recorded Session Manifest (`manifest.jsonl`)

Each line describes one `16 kHz` mono `s16le` WAV stored alongside `manifest.jsonl`:

```json
{
  "id": "en_code_01",
  "wav": "en_code_01.wav",
  "category": "en_code",
  "language": "en",
  "reference": "Run cargo clippy with all targets and treat warnings as errors.",
  "expected_terms": ["cargo clippy", "warnings"],
  "pause_expected": false,
  "duration_s": 4.25,
  "sample_rate": 16000,
  "rms": 0.041,
  "peak": 0.62,
  "clipped": false,
  "mic": "openrayneo.channel1",
  "speaker_id": "speaker_01",
  "created_at": "2026-12-08T19:00:00+00:00"
}
```

Compatibility rule: `asr_bench` loaders MUST also accept minimal OpenRayneo `--save-audio-dir` manifests where `category`, `language`, `expected_terms`, `pause_expected`, `rms`, `peak`, `clipped`, `mic`, `speaker_id` may be absent (defaulting `category` to `"uncategorized"`, `expected_terms` to `[]`, `pause_expected` to `false`, `reference` to `""`).

## 3. Model Catalog (`models.yaml`)

Top-level key `models` mapping list of entries:

```yaml
models:
  - model_id: qwen3-asr-1.7b
    display_name: Qwen3-ASR 1.7B
    hf_repo: Qwen/Qwen3-ASR-1.7B
    engine: vllm
    precision: bf16
    transcript_mode: verbatim
    enabled: true
    engine_args:
      max_model_len: 4096
      gpu_memory_utilization: 0.35
```

Allowed `engine` values: `"vllm"`, `"transformers"`, `"faster-whisper"`, `"onnx-asr"`, `"docker-vllm"`.

## 4. Benchmark Results (`results/results.json` & `space/data/results.json`)

```json
{
  "schema_version": "1.0",
  "generated_at": "2026-12-08T19:30:00Z",
  "dataset": {
    "name": "voice-agent-asr-bench-v0.1",
    "clip_count": 60,
    "total_audio_s": 312.5,
    "categories": ["en_code", "zh_code", "code_switch", "short_commands", "multi_sentence_pauses"],
    "has_references": true
  },
  "hardware": {
    "gpu_name": "NVIDIA GeForce RTX 3090",
    "gpu_vram_total_mib": 24576,
    "gpu_index": "0"
  },
  "models": [
    {
      "model_id": "qwen3-asr-1.7b",
      "display_name": "Qwen3-ASR 1.7B",
      "hf_repo": "Qwen/Qwen3-ASR-1.7B",
      "engine": "vllm",
      "engine_version": "0.35.0",
      "precision": "bf16",
      "transcript_mode": "verbatim",
      "gpu_name": "NVIDIA GeForce RTX 3090",
      "evaluated_at": "2026-12-08T19:30:00Z",
      "repeats": 3,
      "cold_load_s": 48.2,
      "peak_vram_mib": 8500,
      "status": "ok",
      "error": null,
      "metrics": {
        "mer_pct": 2.45,
        "code_switch_retention_pct": 100.0,
        "tech_term_hit_pct": 95.0,
        "p50_ms": 155.1,
        "p95_ms": 382.8,
        "mean_ms": 185.0,
        "rtfx": 92.4
      },
      "by_category": {
        "en_code": {
          "clip_count": 12,
          "mer_pct": 1.8,
          "code_switch_retention_pct": null,
          "tech_term_hit_pct": 96.0,
          "p50_ms": 140.0
        }
      },
      "clips": [
        {
          "id": "en_code_01",
          "category": "en_code",
          "language": "en",
          "duration_s": 4.25,
          "reference": "Run cargo clippy with all targets and treat warnings as errors.",
          "hypothesis": "Run cargo clippy with all targets and treat warnings as errors.",
          "mer_pct": 0.0,
          "code_switch_retained": null,
          "term_hits": 2,
          "term_total": 2,
          "p50_ms": 145.2,
          "latencies_ms": [144.1, 145.2, 148.0]
        }
      ]
    }
  ]
}
```

### Nullable Rules
- `mer_pct`, `code_switch_retention_pct`, `tech_term_hit_pct`, `code_switch_retained`, `peak_vram_mib` MAY be `null` when references / code-switch clips / expected terms / GPU telemetry are absent; consumers MUST render `null` cleanly as `—` / `n/a`.
- `clips` MUST NEVER contain raw local filesystem paths (`/home/...`) or private tokens; use only clip `id` and relative metadata.
