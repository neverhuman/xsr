# XSR v5.0.0 Cross-Engine `v5 Super-Loss`, Speed, Power & Cloud Cost Leaderboard

_Auto-compiled from `benchmarks/v5/engines/*.json` (30 systems, schema `xsr.tts_benchmark_entry/v5`). Lower `v5 Super-Loss` = closer to real human speech; power = continuous `1× RT` active draw (`mW` = `mJ/audio-s`); cloud cost = self-hosted on-demand `$/1M chars` at `950 chars/min`._

| System | Category | SR | RTFx ↑ | True TTFA ↓ | Power (1× RT) ↓ | Cloud $/1M Chars ↓ | v5 Super-Loss ↓ | Max Env Clock ↓ | Max 8-PC ↓ | UTMOS22 ↑ | WER ↓ | JPC-Frozen ↑ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Real Human Jenny Studio L0 (48 kHz)** | `real_human` | 48 kHz | — | — | — | — | **0.017** | +1.54 dB | 18.8% | 4.364 | 3.67% | 0.983 |
| **Real Human LibriTTS-R dev-clean (24 kHz)** | `real_human` | 24 kHz | — | — | — | — | **0.066** | +1.84 dB | 16.8% | 4.270 | 2.39% | — |
| Coqui VITS-LJSpeech (22.05 kHz) | `oss_cpu` | 22.1 kHz | 1.5x | 4185.8 ms | 6.56 W | $0.51 | **0.031** | +1.33 dB | 16.7% | 4.372 | 4.03% | — |
| VITS-LJSpeech (Sherpa-ONNX, 22.05 kHz) | `oss_cpu` | 22.1 kHz | 1.3x | 4921.1 ms | 7.82 W | $0.61 | **0.047** | +1.28 dB | 17.8% | 4.303 | 5.14% | — |
| Piper en_US-amy-medium (VITS, 22.05 kHz) | `oss_cpu` | 22.1 kHz | 9.5x | 747.7 ms | 1.05 W | $0.0820 | **0.104** | +2.37 dB | 18.8% | 4.453 | 4.03% | — |
| Parler-TTS Mini v1 (DAC Codec, 44.1 kHz) | `oss_cpu` | 44.1 kHz | 0.0x | 398531.6 ms | 1111.11 W | $86.74 | **0.152** | +2.49 dB | 19.6% | 4.108 | 6.93% | 0.930 |
| Kokoro-82M (INT8 ONNX CPU) | `oss_cpu` | 16 kHz | 4.7x | 1290.3 ms | 964 mW | $0.14 | **0.161** | +2.42 dB | 21.0% | 4.483 | 1.80% | — |
| Matcha-TTS + Vocos (Sherpa-ONNX, 22.05 kHz) | `oss_cpu` | 22.1 kHz | 12.5x | 554.7 ms | 801 mW | $0.0625 | **0.178** | +1.91 dB | 16.3% | 3.731 | 3.97% | — |
| Piper VITS lessac-medium (ONNX) | `oss_cpu` | 16 kHz | 18.4x | 355.9 ms | 245 mW | $0.0347 | **0.237** | +1.70 dB | 31.4% | 4.318 | 2.75% | — |
| **XSR v5.0.0 (Stage 1B Vocoder Preview, Copy-Synth)** | `xsr` | 48 kHz | 64.6x | 10.6 ms | 85 mW | $0.0099 | **0.248** | +3.00 dB | 17.9% | 3.902 | — | 0.985 |
| Kokoro v0.19 FP32 (Sherpa-ONNX, 24 kHz) | `oss_cpu` | 24 kHz | 1.1x | 5344.6 ms | 8.86 W | $0.69 | **0.268** | +2.41 dB | 24.8% | 4.119 | 7.73% | — |
| Piper en_US-ryan-high (VITS, 22.05 kHz) | `oss_cpu` | 22.1 kHz | 1.6x | 3335.1 ms | 6.43 W | $0.50 | **0.270** | +1.94 dB | 26.3% | 4.316 | 5.72% | — |
| Facebook MMS-TTS eng (VITS, 16 kHz) | `oss_cpu` | 16 kHz | 1.8x | 4080.1 ms | 5.58 W | $0.44 | **0.300** | +3.89 dB | 18.9% | 4.112 | 9.80% | — |
| VITS-VCTK (Sherpa-ONNX, 22.05 kHz) | `oss_cpu` | 22.1 kHz | 1.6x | 3329.5 ms | 6.35 W | $0.50 | **0.313** | +2.44 dB | 28.9% | 4.077 | 10.75% | — |
| Kokoro-82M (FP32 RTX 4090 GPU) | `oss_gpu` | 16 kHz | 67.1x | 425.7 ms | 2.83 W | $0.26 | **0.414** | +4.20 dB | 27.4% | 4.510 | 1.85% | — |
| Qwen3-TTS 0.6B (MLX Metal) | `oss_gpu` | 16 kHz | 4.4x | 510.5 ms | 6.35 W | $2.59 | **0.449** | +3.04 dB | 35.6% | 4.239 | 2.59% | — |
| Silero TTS v3_en (48 kHz) | `oss_cpu` | 48 kHz | 2.9x | 1910.8 ms | 3.41 W | $0.27 | **0.457** | +1.56 dB | 39.5% | 3.592 | 4.45% | 0.086 |
| Soprano 1.1 80M (RTX 3090 GPU) | `oss_gpu` | 16 kHz | 2.9x | 146.3 ms | 72.16 W | $6.07 | **0.466** | +5.01 dB | 27.1% | 4.205 | 2.96% | — |
| XSR v3.0.0 (Pure-Rust INT8, 48 kHz) | `xsr` | 48 kHz | 45.1x | 9.9 ms | 122 mW | $0.0141 | **0.475** | +7.11 dB | 22.5% | 4.028 | 5.35% | 0.553 |
| F5-TTS v1 Base (DiT Flow + Vocos, 24 kHz) | `oss_cpu` | 24 kHz | 0.0x | 944978.2 ms | 1666.67 W | $130.12 | **0.558** | +6.27 dB | 23.6% | 4.343 | 6.62% | — |
| MeloTTS VITS2 (Sherpa-ONNX, 44.1 kHz) | `oss_cpu` | 44.1 kHz | 1.1x | 6179.4 ms | 9.23 W | $0.72 | **0.578** | +3.07 dB | 23.8% | 2.932 | 39.95% | 0.369 |
| Kyutai Pocket-TTS (100M, 24 kHz) | `oss_cpu` | 24 kHz | 1.6x | 2981.7 ms | 6.24 W | $0.49 | **0.629** | +9.57 dB | 27.4% | 4.387 | 3.32% | — |
| Phonon-31M (ONNX) | `oss_cpu` | 16 kHz | 35.9x | 155.2 ms | 126 mW | $0.0178 | **0.672** | +7.83 dB | 32.3% | 4.428 | 2.48% | — |
| Nano-Edge v23 (ONNX) | `oss_cpu` | 16 kHz | 226.4x | 350.4 ms | 20 mW | $0.0028 | **0.709** | +9.53 dB | 23.2% | 4.465 | 1.64% | — |
| Supertone Supertonic 3 (ONNX, 16k archive) | `oss_cpu` | 16 kHz | 3.2x | 2583.8 ms | 1.41 W | $0.20 | **0.739** | +10.09 dB | 21.1% | 4.443 | 1.64% | — |
| Suno Bark Small (EnCodec LLM, 24 kHz) | `oss_cpu` | 24 kHz | 0.0x | 686146.1 ms | 526.32 W | $41.09 | **0.763** | +6.40 dB | 34.3% | 3.544 | 10.27% | — |
| KittenTTS Nano 0.1 (ONNX) | `oss_cpu` | 16 kHz | 20.5x | 575.8 ms | 219 mW | $0.0310 | **0.774** | +6.19 dB | 39.8% | 3.809 | 2.70% | — |
| Microsoft SpeechT5 + HiFi-GAN (16 kHz) | `oss_cpu` | 16 kHz | 0.7x | 9753.9 ms | 13.44 W | $1.05 | **0.857** | +5.26 dB | 35.9% | 2.848 | 9.16% | — |
| XSR v4.0.0 (Pure-Rust INT8, 48 kHz) | `xsr` | 48 kHz | 56.1x | 11.9 ms | 98 mW | $0.0114 | **1.733** | +13.72 dB | 81.6% | 4.146 | 5.03% | 0.013 |
| Pivo 1.4M (ONNX, 16 kHz) | `oss_cpu` | 16 kHz | 39.6x | 62.1 ms | 114 mW | $0.0161 | **1.747** | +12.53 dB | 65.6% | 4.324 | 1.27% | — |
