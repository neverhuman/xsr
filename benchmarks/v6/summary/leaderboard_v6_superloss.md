# XSR v6.0.0 Cross-Engine `v6 Super-Loss`, Physiology, Intelligibility & Economics Leaderboard

_Auto-compiled from `benchmarks/v6/engines/*.json` (31 total systems: 0 ranked waveform-measured, 31 unranked pending fleet rescore, 3 real-human references; schema `xsr.tts_benchmark_entry/v6`, formula `xsr.hpl_v6_superloss/v2`, sha `a6197d19ef23`). Anchors: per-speaker 5–95% quantiles over LibriTTS-R + HiFi-TTS (Jenny excluded). Pinned judges: WER `mobiuslabsgmbh/faster-whisper-large-v3-turbo`, UTMOS `tarepan/SpeechMOS:v1.2.0:utmos22_strong`. Low-RTFx (`< 0.1x`) economics are omitted (`—`)._

## Ranked Leaderboard (Waveform-Measured, Pinned Judges)

| System | Category | SR | RTFx ↑ | Compute / Audible TTFA ↓ | Modelled Power (assumed W) ↓ | Modelled $/1M Chars ↓ | v6 Super-Loss ↓ | Held-out (tile+UTMOS+WER) ↓ | Max Clock (4–7k) ↓ | 8-PC (4–7k) ↓ | PCT Dist ↓ | PSHT 2–4k | Air 12k ↓ | UTMOS ↑ | WER ↓ | Sentinel/JPC ↑ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|

## Pending Fleet Rescore — Unranked (31 systems)

_Unmeasured v6 physiological or pinned-judge perceptual terms are never scored as `0.0` (RT-1/RT-3). Rows move automatically to the ranked table once rescored across the 5-node fleet._

| System | Category | SR | RTFx ↑ | Modelled Power (assumed W) ↓ | Modelled $/1M Chars ↓ | v6 Super-Loss ↓ | Held-out Loss ↓ | Max Clock (4–7k) ↓ | 8-PC (4–7k) ↓ | PCT Dist ↓ | PSHT 2–4k | Air 12k ↓ | UTMOS ↑ | WER ↓ | Sentinel/JPC ↑ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Suno Bark Small (EnCodec LLM, 24 kHz) | `oss_cpu` | 24k | 0.0x | 686036.1 / 686126.1 ms | — | — | _pending_ | — | +6.40 dB | 34.3% | — | — | — | 3.54 | — | — |
| Coqui VITS-LJSpeech (22.05 kHz) | `oss_cpu` | 22.1k | 1.5x | 4173.2 / 4186.5 ms | 6.56 W | $0.51 | _pending_ | — | +1.11 dB | 21.1% | 0.867 | 0.404 | — | — | — | — |
| F5-TTS v1 Base (DiT Flow + Vocos, 24 kHz) | `oss_cpu` | 24k | 0.0x | 944383.2 / 944808.2 ms | — | — | _pending_ | — | +6.27 dB | 23.6% | — | — | — | 4.34 | — | — |
| KittenTTS Nano 0.1 (ONNX) | `oss_cpu` | 24k (16k arch) | 20.5x | 458.2 / 544.5 ms | 219 mW | $0.0310 | _pending_ | — | +6.71 dB | 40.4% | 0.201 | 0.394 | — | 3.81 | — | — |
| Kokoro-82M (INT8 ONNX CPU) | `oss_cpu` | 24k (16k arch) | 4.7x | 1255.3 / 1296.7 ms | 964 mW | $0.14 | _pending_ | — | +2.80 dB | 23.8% | 0.118 | 0.293 | — | 4.48 | — | — |
| Kokoro-82M (FP32 RTX 4090 GPU) | `oss_gpu` | 24k (16k arch) | 67.1x | 99.2 / 421.0 ms | 2.83 W | $0.26 | _pending_ | — | +4.13 dB | 28.8% | 0.114 | 0.315 | — | 4.51 | — | — |
| Kokoro v0.19 FP32 (Sherpa-ONNX, 24 kHz) | `oss_cpu` | 24k | 1.1x | 5292.1 / 5347.4 ms | 8.86 W | $0.69 | _pending_ | — | +2.25 dB | 27.7% | 0.080 | 0.279 | — | — | — | — |
| Matcha-TTS + Vocos (Sherpa-ONNX, 22.05 kHz) | `oss_cpu` | 22.1k | 12.5x | 546.2 / 552.5 ms | 801 mW | $0.0625 | _pending_ | — | +1.31 dB | 20.6% | 0.789 | 0.273 | — | — | — | — |
| MeloTTS VITS2 (Sherpa-ONNX, 44.1 kHz) | `oss_cpu` | 44.1k | 1.1x | 6024.4 / 6142.3 ms | 9.23 W | $0.72 | _pending_ | — | +2.15 dB | 30.6% | 0.640 | 0.511 | 36.6 dB | — | — | 0.369 |
| Facebook MMS-TTS eng (VITS, 16 kHz) | `oss_cpu` | 16k | 1.8x | 3709.8 / 4009.2 ms | 5.58 W | $0.44 | _pending_ | — | +3.27 dB | 22.7% | 0.104 | 0.190 | — | — | — | — |
| Nano-Edge v23 (ONNX) | `oss_cpu` | 24k (16k arch) | 226.4x | 29.7 / 348.7 ms | 20 mW | $0.0028 | _pending_ | — | +9.80 dB | 27.6% | 0.081 | 0.381 | — | 4.46 | — | — |
| Parler-TTS Mini v1 (DAC Codec, 44.1 kHz) | `oss_cpu` | 44.1k | 0.0x | 398121.6 / 398181.6 ms | — | — | _pending_ | — | +2.49 dB | 19.6% | — | — | — | 4.11 | — | 0.930 |
| Phonon-31M (ONNX) | `oss_cpu` | 24k (16k arch) | 35.9x | 7.0 / 156.5 ms | 126 mW | $0.0178 | _pending_ | — | +8.03 dB | 33.4% | 0.215 | 0.260 | — | 4.43 | — | — |
| Piper en_US-amy-medium (VITS, 22.05 kHz) | `oss_cpu` | 22.1k | 9.5x | 690.0 / 748.4 ms | 1.05 W | $0.0820 | _pending_ | — | +1.93 dB | 22.4% | 0.275 | 0.461 | — | — | — | — |
| Piper en_US-ryan-high (VITS, 22.05 kHz) | `oss_cpu` | 22.1k | 1.6x | 3330.1 / 3335.5 ms | 6.43 W | $0.50 | _pending_ | — | +1.62 dB | 29.6% | 0.546 | 0.275 | — | — | — | — |
| Piper VITS lessac-medium (ONNX) | `oss_cpu` | 22.1k (16k arch) | 18.4x | 292.9 / 356.0 ms | 245 mW | $0.0347 | _pending_ | — | +1.27 dB | 34.1% | 0.168 | 0.311 | — | 4.32 | — | — |
| Pivo 1.4M (ONNX, 16 kHz) | `oss_cpu` | 16k | 39.6x | 1.6 / 64.8 ms | 114 mW | $0.0161 | _pending_ | — | +12.17 dB | 64.9% | 0.318 | 0.521 | — | 4.32 | — | — |
| Kyutai Pocket-TTS (100M, 24 kHz) | `oss_cpu` | 24k | 1.6x | 2870.4 / 3081.8 ms | 6.24 W | $0.49 | _pending_ | — | +9.33 dB | 30.3% | 0.051 | 0.211 | — | — | — | — |
| Qwen3-TTS 0.6B (MLX Metal) | `oss_gpu` | 24k (16k arch) | 4.4x | 72.1 / 510.2 ms | 6.35 W | $2.59 | _pending_ | — | +3.56 dB | 40.9% | 0.079 | 0.235 | — | 4.24 | — | — |
| **Real Human HiFi-TTS test-clean (44.1 kHz)** | `real_human` | 44.1k | — | — | — | — | _pending_ | — | +1.57 dB | 19.5% | 0.064 | 0.243 | 2.8 dB | — | — | 0.727 |
| **Real Human Jenny Studio L0 (48 kHz)** | `real_human` | 48k | — | — | — | — | _pending_ | — | +1.16 dB | 18.1% | 0.398 | 0.317 | 4.6 dB | — | — | 0.983 |
| **Real Human LibriTTS-R dev-clean (24 kHz)** | `real_human` | 24k | — | — | — | — | _pending_ | — | +1.99 dB | 22.0% | 0.315 | 0.306 | — | — | — | — |
| Silero TTS v3_en (48 kHz) | `oss_cpu` | 48k | 2.9x | 1893.3 / 1918.7 ms | 3.41 W | $0.27 | _pending_ | — | +1.44 dB | 38.9% | 0.271 | 0.332 | 2.5 dB | 3.59 | — | 0.086 |
| Soprano 1.1 80M (RTX 3090 GPU) | `oss_gpu` | 32k (16k arch) | 2.9x | 109.7 / 150.6 ms | 72.16 W | $6.07 | _pending_ | — | +5.19 dB | 32.6% | 0.155 | 0.585 | — | 4.20 | — | — |
| Microsoft SpeechT5 + HiFi-GAN (16 kHz) | `oss_cpu` | 16k | 0.7x | 9713.9 / 9773.2 ms | 13.44 W | $1.05 | _pending_ | — | +2.42 dB | 27.9% | 0.353 | 0.210 | — | — | — | — |
| Supertone Supertonic 3 (ONNX, 16k archive) | `oss_cpu` | 44.1k (16k arch) | 3.2x | 1992.5 / 2541.1 ms | 1.41 W | $0.20 | _pending_ | — | +9.51 dB | 24.9% | 0.219 | 0.230 | — | 4.44 | — | — |
| VITS-LJSpeech (Sherpa-ONNX, 22.05 kHz) | `oss_cpu` | 22.1k | 1.3x | 4903.6 / 4916.9 ms | 7.82 W | $0.61 | _pending_ | — | +1.41 dB | 22.0% | 0.827 | 0.419 | — | — | — | — |
| VITS-VCTK (Sherpa-ONNX, 22.05 kHz) | `oss_cpu` | 22.1k | 1.6x | 3327.0 / 3343.9 ms | 6.35 W | $0.50 | _pending_ | — | +2.61 dB | 33.2% | 0.692 | 0.479 | — | — | — | — |
| XSR v3.0.0 (Pure-Rust INT8, 48 kHz) | `xsr` | 48k | 45.1x | 9.9 / 9.9 ms | 122 mW | $0.0141 | _pending_ | — | +7.11 dB | 22.5% | — | — | — | 4.03 | — | 0.553 |
| XSR v4.0.0 (Pure-Rust INT8, 48 kHz) | `xsr` | 48k | 56.1x | 11.9 / 11.9 ms | 98 mW | $0.0114 | _pending_ | — | +13.72 dB | 81.6% | — | — | — | 4.15 | — | 0.013 |
| XSR v5.0.0 (Pure-Rust INT8, 48 kHz) | `xsr` | 48k | 72.0x | 9.8 / 61.1 ms | 76 mW | $0.0088 | _pending_ | — | +1.49 dB | 24.6% | 0.893 | 0.476 | 13.7 dB | — | — | 0.992 |
