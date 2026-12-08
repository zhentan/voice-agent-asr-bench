---
license: cc-by-4.0
language:
  - en
  - zh
task_categories:
  - automatic-speech-recognition
tags:
  - asr
  - code-switching
  - voice-agent
  - bilingual
  - developer-speech
pretty_name: Voice Coding Agent & Wearable EN/ZH ASR Benchmark (voice-agent-asr-bench-v0.1)
configs:
  - config_name: default
    data_files:
      - split: test
        path: data/test-00000-of-00001.parquet
dataset_info:
  features:
    - name: id
      dtype: string
    - name: audio
      dtype:
        audio:
          sampling_rate: 16000
    - name: category
      dtype: string
    - name: language
      dtype: string
    - name: reference
      dtype: string
    - name: expected_terms
      sequence: string
    - name: pause_expected
      dtype: bool
    - name: duration_s
      dtype: float64
    - name: sample_rate
      dtype: int32
    - name: rms
      dtype: float64
    - name: peak
      dtype: float64
    - name: clipped
      dtype: bool
    - name: mic
      dtype: string
    - name: speaker_id
      dtype: string
    - name: created_at
      dtype: string
  splits:
    - name: test
      num_examples: 60
      num_bytes: 0
---

# voice-agent-asr-bench-v0.1

Open bilingual (English & Mandarin Chinese) speech evaluation dataset targeting real-world **voice coding agents**, **intra-sentence EN↔ZH code-switching**, **developer jargon & homophones**, and **wearable / bone-conduction microphones**.

> Template card generated from `prompts/v0.1.jsonl`. Run `uv run --with pyarrow python scripts/package_hf_dataset.py --input recordings/v0.1 --output dataset` after recording to populate `data/test-00000-of-00001.parquet` and refresh duration/byte statistics. (`--format jsonl` produces a non-audio `metadata_only.jsonl` export instead.)

## Dataset Statistics

- **Split**: `test` (60 scripted clips, 0.00s packaged audio in template)
- **Languages**: `en` (24), `zh` (20), `en-zh` (16)
- **Audio Format**: `16 kHz` mono PCM16 (`s16le`) WAV freshly re-encoded (zero metadata chunks) in Hugging Face `Audio` Parquet shard (`data/test-00000-of-00001.parquet`)
- **Microphones**: `openrayneo.channel1` (wearable / bone-conduction default)
- **Anonymous Speakers**: 1 (clipped takes: 0)

| Category | Clips | Total Duration (s) |
| --- | ---: | ---: |
| `en_code` | 12 | 0.00 |
| `zh_code` | 12 | 0.00 |
| `code_switch` | 12 | 0.00 |
| `short_commands` | 12 | 0.00 |
| `multi_sentence_pauses` | 12 | 0.00 |

## Microphone & Recording Methodology

1. Clips are scripted from `prompts/v0.1.jsonl` across 5 balanced buckets (`en_code`, `zh_code`, `code_switch`, `short_commands`, `multi_sentence_pauses`).
2. Recordings are captured via Linux PipeWire (`scripts/record_eval_set.py`, defaulting to `openrayneo.channel1` or `default`) at `16 kHz` mono `s16le`.
3. Every clip undergoes automated validation for duration bounds, RMS floor, clipping (`peak >= 0.99`), clean references (no inline `<pause>` tags), fresh clean PCM16 WAV re-encoding with measured stats, and zero PII/host-path/secret leakage before export.

## Privacy & Licensing

- **License**: [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/).
- **Privacy**: All prompts are synthetic developer commands with zero PII, personal names, hostnames, absolute filesystem paths, emails, secrets/tokens, or MAC addresses. Speakers are represented exclusively by anonymous IDs (e.g. `speaker_01`).
