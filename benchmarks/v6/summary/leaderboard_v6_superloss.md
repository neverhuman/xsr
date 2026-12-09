# XSR v6.0.0 Cross-Engine `v6 Super-Loss`, Physiology, Intelligibility & Economics Leaderboard

_Auto-compiled from `benchmarks/v6/engines/*.json` (31 systems: 3 real-human references, 16 waveform-measured, schema `xsr.tts_benchmark_entry/v6`, formula `xsr.hpl_v6_superloss/v1`). Lower `v6 Super-Loss` = closer to clean, intelligible human speech; `JPC/Sentinel` is strictly held-out Anti-Goodhart and NEVER enters `v6 Super-Loss`._

| System | Category | SR | RTFx ↑ | Power (1× RT) ↓ | $/1M Chars ↓ | v6 Super-Loss ↓ | Max Clock ↓ | 8-PC ↓ | PCT Dist ↓ | PSHT 2–4k | Air 12k ↓ | UTMOS ↑ | WER ↓ | Sentinel/JPC ↑ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Real Human LibriTTS-R dev-clean (24 kHz)** | `real_human` | 24 kHz | — | — | — | **0.031** | +1.55 dB | 20.4% | 0.000 | 0.360 | — | 4.27 | 2.39% | — |
| **Real Human Jenny Studio L0 (48 kHz)** | `real_human` | 48 kHz | — | — | — | **0.034** | +2.09 dB | 16.2% | 0.000 | 0.296 | 5.4 dB | 4.36 | 3.67% | 0.983 |
| **Real Human HiFi-TTS test-clean (44.1 kHz)** | `real_human` | 44.1 kHz | — | — | — | **0.062** | +2.40 dB | 19.5% | 0.000 | 0.223 | 3.0 dB | — | — | 0.977 |
| Coqui VITS-LJSpeech (22.05 kHz) | `oss_cpu` | 22.1 kHz | 1.5x | 6.56 W | $0.51 | **0.026** | +1.33 dB | 16.7% | — | — | — | 4.37 | 4.03% | — |
| VITS-LJSpeech (Sherpa-ONNX, 22.05 kHz) | `oss_cpu` | 22.1 kHz | 1.3x | 7.82 W | $0.61 | **0.065** | +1.28 dB | 17.8% | — | — | — | 4.30 | 5.14% | — |
| Piper en_US-amy-medium (VITS, 22.05 kHz) | `oss_cpu` | 22.1 kHz | 9.5x | 1.05 W | $0.0820 | **0.082** | +2.37 dB | 18.8% | — | — | — | 4.45 | 4.03% | — |
| Kokoro-82M (INT8 ONNX CPU) | `oss_cpu` | 16 kHz | 4.7x | 964 mW | $0.14 | **0.102** | +2.47 dB | 19.2% | 0.199 | 0.301 | — | 4.48 | 1.80% | — |
| Matcha-TTS + Vocos (Sherpa-ONNX, 22.05 kHz) | `oss_cpu` | 22.1 kHz | 12.5x | 801 mW | $0.0625 | **0.116** | +1.91 dB | 16.3% | — | — | — | 3.73 | 3.97% | — |
| **XSR v5.0.0 (Pure-Rust INT8, 48 kHz)** | `xsr` | 48 kHz | 72.0x | 76 mW | $0.0088 | **0.148** | +1.83 dB | 20.4% | 0.353 | 0.468 | 13.8 dB | 3.92 | 3.55% | 0.992 |
| Parler-TTS Mini v1 (DAC Codec, 44.1 kHz) | `oss_cpu` | 44.1 kHz | 0.0x | 1111.11 W | $86.74 | **0.201** | +2.49 dB | 19.6% | — | — | — | 4.11 | 6.93% | 0.930 |
| Piper VITS lessac-medium (ONNX) | `oss_cpu` | 16 kHz | 18.4x | 245 mW | $0.0347 | **0.219** | +1.96 dB | 34.0% | 0.204 | 0.312 | — | 4.32 | 2.75% | — |
| Piper en_US-ryan-high (VITS, 22.05 kHz) | `oss_cpu` | 22.1 kHz | 1.6x | 6.43 W | $0.50 | **0.221** | +1.94 dB | 26.3% | — | — | — | 4.32 | 5.72% | — |
| Kokoro-82M (FP32 RTX 4090 GPU) | `oss_gpu` | 16 kHz | 67.1x | 2.83 W | $0.26 | **0.278** | +4.00 dB | 24.5% | 0.534 | 0.318 | — | 4.51 | 1.85% | — |
| Kokoro v0.19 FP32 (Sherpa-ONNX, 24 kHz) | `oss_cpu` | 24 kHz | 1.1x | 8.86 W | $0.69 | **0.290** | +2.41 dB | 24.8% | — | — | — | 4.12 | 7.73% | — |
| Qwen3-TTS 0.6B (MLX Metal) | `oss_gpu` | 16 kHz | 4.4x | 6.35 W | $2.59 | **0.313** | +2.80 dB | 34.7% | 0.377 | 0.225 | — | 4.24 | 2.59% | — |
| Silero TTS v3_en (48 kHz) | `oss_cpu` | 48 kHz | 2.9x | 3.41 W | $0.27 | **0.343** | +1.56 dB | 39.5% | — | — | — | 3.59 | 4.45% | 0.086 |
| Facebook MMS-TTS eng (VITS, 16 kHz) | `oss_cpu` | 16 kHz | 1.8x | 5.58 W | $0.44 | **0.384** | +3.89 dB | 18.9% | — | — | — | 4.11 | 9.80% | — |
| VITS-VCTK (Sherpa-ONNX, 22.05 kHz) | `oss_cpu` | 22.1 kHz | 1.6x | 6.35 W | $0.50 | **0.419** | +2.44 dB | 28.9% | — | — | — | 4.08 | 10.75% | — |
| Soprano 1.1 80M (RTX 3090 GPU) | `oss_gpu` | 16 kHz | 2.9x | 72.16 W | $6.07 | **0.453** | +5.17 dB | 29.1% | 0.544 | 0.584 | — | 4.20 | 2.96% | — |
| F5-TTS v1 Base (DiT Flow + Vocos, 24 kHz) | `oss_cpu` | 24 kHz | 0.0x | 1666.67 W | $130.12 | **0.501** | +6.27 dB | 23.6% | — | — | — | 4.34 | 6.62% | — |
| XSR v3.0.0 (Pure-Rust INT8, 48 kHz) | `xsr` | 48 kHz | 45.1x | 122 mW | $0.0141 | **0.511** | +7.26 dB | 23.4% | 0.194 | 0.419 | 4.2 dB | 4.03 | 5.35% | 0.553 |
| Phonon-31M (ONNX) | `oss_cpu` | 16 kHz | 35.9x | 126 mW | $0.0178 | **0.520** | +7.97 dB | 29.6% | 0.104 | 0.258 | — | 4.43 | 2.48% | — |
| KittenTTS Nano 0.1 (ONNX) | `oss_cpu` | 16 kHz | 20.5x | 219 mW | $0.0310 | **0.562** | +6.07 dB | 36.5% | 0.100 | 0.396 | — | 3.81 | 2.70% | — |
| Kyutai Pocket-TTS (100M, 24 kHz) | `oss_cpu` | 24 kHz | 1.6x | 6.24 W | $0.49 | **0.573** | +9.57 dB | 27.4% | — | — | — | 4.39 | 3.32% | — |
| Nano-Edge v23 (ONNX) | `oss_cpu` | 16 kHz | 226.4x | 20 mW | $0.0028 | **0.592** | +9.64 dB | 23.1% | 0.421 | 0.383 | — | 4.46 | 1.64% | — |
| Supertone Supertonic 3 (ONNX, 16k archive) | `oss_cpu` | 16 kHz | 3.2x | 1.41 W | $0.20 | **0.611** | +9.88 dB | 20.6% | 0.634 | 0.229 | — | 4.44 | 1.64% | — |
| Suno Bark Small (EnCodec LLM, 24 kHz) | `oss_cpu` | 24 kHz | 0.0x | 526.32 W | $41.09 | **0.766** | +6.40 dB | 34.3% | — | — | — | 3.54 | 10.27% | — |
| Microsoft SpeechT5 + HiFi-GAN (16 kHz) | `oss_cpu` | 16 kHz | 0.7x | 13.44 W | $1.05 | **0.770** | +5.26 dB | 35.9% | — | — | — | 2.85 | 9.16% | — |
| MeloTTS VITS2 (Sherpa-ONNX, 44.1 kHz) | `oss_cpu` | 44.1 kHz | 1.1x | 9.23 W | $0.72 | **1.383** | +3.07 dB | 23.8% | — | — | — | 2.93 | 39.95% | 0.369 |
| Pivo 1.4M (ONNX, 16 kHz) | `oss_cpu` | 16 kHz | 39.6x | 114 mW | $0.0161 | **1.498** | +12.51 dB | 63.8% | 0.552 | 0.530 | — | 4.32 | 1.27% | — |
| XSR v4.0.0 (Pure-Rust INT8, 48 kHz) | `xsr` | 48 kHz | 56.1x | 98 mW | $0.0114 | **1.556** | +13.52 dB | 80.7% | 0.235 | 0.419 | 5.7 dB | 4.15 | 5.03% | 0.013 |
