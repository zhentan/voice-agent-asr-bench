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
  - synthetic-speech
pretty_name: "Voice Coding Agent & Wearable EN/ZH ASR Benchmark (voice-agent-asr-bench-v0.1)"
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
      num_bytes: 10579378
---

# voice-agent-asr-bench-v0.1

Open bilingual (English & Mandarin Chinese) speech evaluation dataset targeting real-world **voice coding agents**, **intra-sentence EN↔ZH code-switching**, **developer jargon & homophones**, and **wearable / bone-conduction microphones**.

- **Benchmark Code & Runner (GitHub):** https://github.com/zhentan/voice-agent-asr-bench
- **Live Leaderboard (HF Space):** https://huggingface.co/spaces/zhen9436/voice-agent-asr-bench

## Dataset Statistics

- **Split**: `test` (60 clips, 360.14s total audio)
- **Languages**: `en` (24), `zh` (20), `en-zh` (16)
- **Audio Format**: `16 kHz` mono PCM16 (`s16le`) WAV freshly re-encoded (zero metadata chunks) in Hugging Face `Audio` Parquet shard (`data/test-00000-of-00001.parquet`)
- **Microphones**: `synthetic-tts:kokoro-82m`, `synthetic-tts:qwen3-tts-1.7b-customvoice`
- **Anonymous Speakers**: 11 (clipped takes: 0)

| Category | Clips | Total Duration (s) |
| --- | ---: | ---: |
| `en_code` | 12 | 70.44 |
| `zh_code` | 12 | 58.95 |
| `code_switch` | 12 | 81.94 |
| `short_commands` | 12 | 15.59 |
| `multi_sentence_pauses` | 12 | 133.23 |

## Microphone & Recording Methodology

1. Clips are scripted from `prompts/v0.1.jsonl` across 5 balanced buckets (`en_code`, `zh_code`, `code_switch`, `short_commands`, `multi_sentence_pauses`).
2. Audio is synthesized via Apache-2.0 multi-speaker TTS (`scripts/generate_tts_eval_set.py`: `hexgrad/Kokoro-82M` + `Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice`) at `16 kHz` mono `s16le` with zero human voiceprints.
3. Every clip undergoes automated validation for duration bounds, RMS floor, clipping (`peak >= 0.99`), clean references (no inline `<pause>` tags), fresh clean PCM16 WAV re-encoding with measured stats, and zero PII/host-path/secret leakage before export.

## Privacy & Licensing

- **License**: [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/).
- **Privacy**: All prompts are synthetic developer commands with zero PII, personal names, hostnames, absolute filesystem paths, emails, secrets/tokens, or MAC addresses. Speakers are represented exclusively by anonymous IDs (e.g. `speaker_01`).
