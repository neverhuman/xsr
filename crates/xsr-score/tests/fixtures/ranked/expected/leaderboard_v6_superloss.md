# XSR v6.0.0 Cross-Engine `v6 Super-Loss`, Physiology, Intelligibility & Economics Leaderboard

_Auto-compiled from `benchmarks/v6/engines/*.json` (13 total systems: 12 ranked waveform-measured, 1 unranked pending fleet rescore, 3 real-human references; schema `xsr.tts_benchmark_entry/v6`, formula `xsr.hpl_v6_superloss/v3`, sha `2265d628c72a`). Anchors: per-speaker 5–95% quantiles over LibriTTS-R + HiFi-TTS (Jenny excluded). Pinned judges: WER `mobiuslabsgmbh/faster-whisper-large-v3-turbo`, UTMOS `tarepan/SpeechMOS:v1.2.0:utmos22_strong`. Low-RTFx (`< 0.1x`) economics are omitted (`—`)._

## Ranked Leaderboard (Waveform-Measured, Pinned Judges)

| System | Category | SR | RTFx ↑ | Compute / Audible TTFA ↓ | Modelled Power (assumed W) ↓ | Modelled $/1M Chars ↓ | v6 Super-Loss ↓ | Held-out (tile+UTMOS+WER) ↓ | Max Clock (4–7k) ↓ | 8-PC (4–7k) ↓ | PCT Dist ↓ | PSHT 2–4k | Air 12k ↓ | UTMOS ↑ | WER ↓ | Sentinel/JPC ↑ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Real Human Jenny Studio L0 (48 kHz)** | `real_human` | 48k | — | — | — | — | **0.007** [0.006, 0.008] | 0.000 | +1.62 dB | 31.4% | 0.030 | 0.310 | 1.8 dB | 4.41 | 1.90% | 0.971 |
| **Real Human LibriTTS-R dev-clean (24 kHz)** | `real_human` | 24k | — | — | — | — | **0.048** [0.043, 0.053] | 0.062 | +1.62 dB | 31.4% | 0.210 | 0.310 | — | 4.28 | 3.90% | — |
| **Real Human HiFi-TTS test-clean (44.1 kHz)** | `real_human` | 44.1k | — | — | — | — | **0.075** [0.067, 0.083] | 0.152 | +2.50 dB | 31.4% | 0.030 | 0.310 | 1.8 dB | 4.02 | 2.20% | — |
| Kokoro-82M (INT8 ONNX CPU) | `oss_cpu` | 44.1k | 250.0x | 1255.3 / 1296.7 ms | 18 mW | $0.0025 | **0.101** [0.091, 0.112] | 0.000 | +2.80 dB | 23.8% | 0.142 | 0.293 | 1.8 dB | 4.60 | 3.00% | — |
| **XSR v6.0.0 Track A (INT8, 1 core)** | `xsr` | 48k | 18.8x | — / 71.5 ms | 532 mW | $0.0415 | **0.101** [0.091, 0.112] | 0.035 | +2.31 dB | 38.2% | 0.000 | 0.476 | 1.8 dB | 4.31 | 2.05% | 0.500 |
| **XSR v6.0.0 (INT8, 1 core)** | `xsr` | 48k | 74.8x | 9.8 / 61.0 ms | 74 mW | $0.0085 | **0.102** [0.091, 0.112] | 0.035 | +2.31 dB | 38.2% | 0.142 | 0.476 | 1.8 dB | 4.31 | 2.05% | 0.442 |
| Kokoro-82M (INT8 ONNX CPU) | `oss_gpu` | 32k | 12.3x | 1255.3 / 1296.7 ms | 17.07 W | $1.43 | **0.143** [0.129, 0.158] | 0.111 | +2.80 dB | 23.8% | 0.142 | 0.293 | 1.8 dB | 4.48 | 5.00% | — |
| Kokoro-82M (INT8 ONNX CPU) | `oss_gpu` | 44.1k (16k arch) | 3.2x | 1255.3 / 1296.7 ms | 8.62 W | $3.51 | **0.143** [0.129, 0.158] | 0.111 | +2.80 dB | 23.8% | 0.142 | 0.293 | — | 4.48 | 5.00% | — |
| Kokoro-82M (INT8 ONNX CPU) | `oss_cpu` | 24k (16k arch) | 4.7x | 1255.3 / 1296.7 ms | 964 mW | $0.14 | **0.164** [0.147, 0.180] | 0.000 | +2.80 dB | 23.8% | 0.142 | 0.550 | — | 4.48 | 1.52% | — |
| Kokoro-82M (INT8 ONNX CPU) | `oss_cpu` | 48k | — | 1255.3 / 1296.7 ms | — | — | **0.178** [0.160, 0.196] | 0.203 | +2.80 dB | 23.8% | 0.142 | 0.293 | 1.8 dB | 4.48 | 6.25% | 0.250 |
| R&D_100% #1, "quoted" \ café 😀 | `oss_cpu` | 22.1k | 0.6x | — | 16.13 W | $1.26 | **0.945** [0.851, 1.040] | 1.641 | +6.40 dB | 71.2% | 0.142 | 0.293 | — | 3.10 | 11.88% | — |
| Kokoro-82M (INT8 ONNX CPU) | `oss_gpu` | 24k (16k arch) | 0.1x | 1255.3 / 1296.7 ms | — | — | **1.235** [1.112, 1.359] | 2.984 | +2.80 dB | 23.8% | 0.142 | 0.293 | — | 4.48 | 44.00% | — |

## Pending Fleet Rescore — Unranked (1 systems)

_Unmeasured v6 physiological or pinned-judge perceptual terms are never scored as `0.0` (RT-1/RT-3). Rows move automatically to the ranked table once rescored across the 5-node fleet._

| System | Category | SR | RTFx ↑ | Modelled Power (assumed W) ↓ | Modelled $/1M Chars ↓ | v6 Super-Loss ↓ | Held-out Loss ↓ | Max Clock (4–7k) ↓ | 8-PC (4–7k) ↓ | PCT Dist ↓ | PSHT 2–4k | Air 12k ↓ | UTMOS ↑ | WER ↓ | Sentinel/JPC ↑ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Piper VITS lessac-medium (ONNX) | `oss_cpu` | 22.1k (16k arch) | 18.4x | 292.9 / 356.0 ms | 245 mW | $0.0347 | _pending_ | — | +1.27 dB | 34.1% | 0.168 | 0.311 | — | 4.32 | — | — |
