# XSR v6 Cross-Engine `v6 Super-Loss`, Physiology, Intelligibility & Economics Leaderboard

_Auto-compiled from `benchmarks/v6/engines/*.json` (39 total systems: 37 ranked waveform-measured, 2 unranked pending fleet rescore, 3 real-human references; schema `xsr.tts_benchmark_entry/v6`, formula `xsr.hpl_v6_superloss/v3`, sha `2265d628c72a`). Anchors: per-speaker 5–95% quantiles over LibriTTS-R + HiFi-TTS (Jenny excluded). Pinned judges: WER `mobiuslabsgmbh/faster-whisper-large-v3-turbo`, UTMOS `tarepan/SpeechMOS:v1.2.0:utmos22_strong`. Low-RTFx (`< 0.1x`) economics are omitted (`—`)._

## Ranked Leaderboard (Waveform-Measured, Pinned Judges)

| System | Category | SR | RTFx ↑ | Compute / Audible TTFA ↓ | Modelled Power (assumed W) ↓ | Modelled $/1M Chars ↓ | v6 Super-Loss ↓ | Held-out (tile+UTMOS+WER) ↓ | Max Clock (4–7k) ↓ | 8-PC (4–7k) ↓ | PCT Dist ↓ | PSHT 2–4k | Air 12k ↓ | UTMOS ↑ | WER ↓ | Sentinel/JPC ↑ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Real Human Jenny Studio L0 (48 kHz)** | `real_human` | 48k | — | — | — | — | **0.089** [0.075, 0.139] | 0.001 | +1.16 dB | 18.1% | 0.656 | 0.317 | 4.6 dB | 4.37 | 3.52% | 0.431 |
| **Real Human HiFi-TTS test-clean (44.1 kHz)** | `real_human` | 44.1k | — | — | — | — | **0.115** [0.092, 0.156] | 0.130 | +1.57 dB | 19.5% | 0.254 | 0.243 | 2.8 dB | 4.07 | 1.60% | 0.380 |
| **Real Human LibriTTS-R dev-clean (24 kHz)** | `real_human` | 24k | — | — | — | — | **0.153** [0.142, 0.178] | 0.042 | +1.99 dB | 22.0% | 0.788 | 0.306 | — | 4.26 | 1.55% | 0.316 |
| Piper en_US-amy-medium (VITS, 22.05 kHz) | `oss_cpu` | 22.1k | 9.5x | 690.0 / 748.4 ms | 1.05 W | $0.0820 | **0.059** [0.055, 0.098] | 0.004 | +1.93 dB | 22.4% | 0.468 | 0.461 | — | 4.44 | 3.55% | 0.323 |
| Piper VITS lessac-medium (ONNX) | `oss_cpu` | 22.1k (16k arch) | 18.4x | 292.9 / 356.0 ms | 245 mW | $0.0347 | **0.086** [0.076, 0.116] | 0.015 | +1.27 dB | 34.1% | 0.572 | 0.311 | — | 4.32 | 3.39% | 0.452 |
| Spark-TTS 0.5B (BiCodec, 16 kHz) | `oss_cpu` | 16k | — | — | — | — | **0.107** [0.080, 0.138] | 0.016 | +1.49 dB | 23.7% | 0.383 | 0.258 | — | 4.32 | 2.81% | 0.152 |
| Coqui VITS-LJSpeech (22.05 kHz) | `oss_cpu` | 22.1k | 1.5x | 4173.2 / 4186.5 ms | 6.56 W | $0.51 | **0.120** [0.116, 0.141] | 0.000 | +1.11 dB | 21.1% | 1.132 | 0.404 | — | 4.37 | 3.18% | 0.220 |
| Qwen3-TTS 0.6B (MLX Metal) | `oss_gpu` | 24k (16k arch) | 4.4x | 72.1 / 510.2 ms | 6.35 W | $2.59 | **0.128** [0.098, 0.174] | 0.102 | +3.56 dB | 40.9% | 0.307 | 0.235 | — | 4.24 | 3.44% | 0.573 |
| Parler-TTS Mini v1 (DAC Codec, 44.1 kHz) | `oss_cpu` | 44.1k | 0.0x | 398121.6 / 398179.0 ms | — | — | **0.133** [0.124, 0.160] | 0.072 | +1.51 dB | 23.8% | 0.160 | 0.299 | 19.9 dB | 4.19 | 3.18% | 0.389 |
| VITS-LJSpeech (Sherpa-ONNX, 22.05 kHz) | `oss_cpu` | 22.1k | 1.3x | 4903.6 / 4916.9 ms | 7.82 W | $0.61 | **0.157** [0.124, 0.198] | 0.099 | +1.41 dB | 22.0% | 1.138 | 0.419 | — | 4.35 | 4.82% | 0.227 |
| Chatterbox 0.5B (Resemble AI, 24 kHz) | `oss_cpu` | 24k | — | — | — | — | **0.162** [0.137, 0.194] | 0.000 | +3.93 dB | 35.2% | 0.687 | 0.198 | — | 4.39 | 2.70% | 0.797 |
| Piper en_US-ryan-high (VITS, 22.05 kHz) | `oss_cpu` | 22.1k | 1.6x | 3330.1 / 3335.5 ms | 6.43 W | $0.50 | **0.166** [0.110, 0.269] | 0.165 | +1.62 dB | 29.6% | 0.727 | 0.275 | — | 4.31 | 5.46% | 0.594 |
| Kokoro-82M (INT8 ONNX CPU) | `oss_cpu` | 24k (16k arch) | 4.7x | 1255.3 / 1296.7 ms | 964 mW | $0.14 | **0.220** [0.207, 0.237] | 0.000 | +2.80 dB | 23.8% | 0.185 | 0.293 | — | 4.48 | 2.65% | 0.112 |
| StyleTTS 2 (LJSpeech, 24 kHz) | `oss_cpu` | 24k | — | — | — | — | **0.225** [0.212, 0.240] | 0.000 | +5.69 dB | 24.1% | 1.068 | 0.264 | — | 4.45 | 2.54% | 0.471 |
| Supertone Supertonic 3 (ONNX, 16k archive) | `oss_cpu` | 44.1k (16k arch) | 3.2x | 1992.5 / 2541.1 ms | 1.41 W | $0.20 | **0.257** [0.239, 0.275] | 0.000 | +9.51 dB | 24.9% | 0.399 | 0.230 | — | 4.44 | 2.28% | 0.620 |
| Phonon-31M (Q8 GGUF) | `oss_cpu` | 24k (16k arch) | 35.9x | 7.0 / 156.5 ms | 126 mW | $0.0178 | **0.260** [0.239, 0.281] | 0.000 | +8.03 dB | 33.4% | 0.597 | 0.260 | — | 4.43 | 3.02% | 0.347 |
| Matcha-TTS + Vocos (Sherpa-ONNX, 22.05 kHz) | `oss_cpu` | 22.1k | 12.5x | 546.2 / 552.5 ms | 801 mW | $0.0625 | **0.263** [0.252, 0.289] | 0.257 | +1.31 dB | 20.6% | 1.175 | 0.273 | — | 3.79 | 3.39% | 0.080 |
| Kokoro-82M (FP32 RTX 4090 GPU) | `oss_gpu` | 24k (16k arch) | 67.1x | 99.2 / 421.0 ms | 2.83 W | $0.26 | **0.265** [0.250, 0.295] | 0.000 | +4.13 dB | 28.8% | 0.354 | 0.315 | — | 4.51 | 2.60% | 0.245 |
| Microsoft SpeechT5 + HiFi-GAN (16 kHz) | `oss_cpu` | 16k | 0.7x | 9713.9 / 9773.2 ms | 13.44 W | $1.05 | **0.283** [0.261, 0.311] | 0.052 | +2.42 dB | 27.9% | 1.092 | 0.210 | — | 4.24 | 2.33% | 0.238 |
| Kokoro v1.0 Multi-Lang FP32 (Sherpa-ONNX, 24 kHz) | `oss_cpu` | 24k | 1.1x | 5292.1 / 5347.4 ms | 8.86 W | $0.69 | **0.333** [0.312, 0.365] | 0.137 | +2.25 dB | 27.7% | 0.366 | 0.279 | — | 4.10 | 3.81% | 0.433 |
| **XSR v6.2 Kestrel (Pure-Rust INT8, 48 kHz)** | `xsr` | 48k | 27.0x | 22.2 / 73.6 ms | 371 mW | $0.0290 | **0.342** [0.332, 0.367] | 0.110 | +1.93 dB | 23.8% | 1.424 | 0.486 | 9.3 dB | 4.11 | 3.02% | 0.070 |
| Zonos v0.1 transformer (Zyphra, 44.1 kHz) | `oss_cpu` | 44.1k | — | — | — | — | **0.346** [0.307, 0.394] | 0.225 | +8.57 dB | 25.2% | 0.596 | 0.182 | 3.4 dB | 4.03 | 4.55% | 0.149 |
| Silero TTS v3_en (48 kHz) | `oss_cpu` | 48k | 2.9x | 1893.3 / 1918.7 ms | 3.41 W | $0.27 | **0.359** [0.344, 0.396] | 0.374 | +1.44 dB | 38.9% | 0.698 | 0.332 | 2.5 dB | 3.59 | 3.44% | 0.381 |
| **XSR v6.1 Kestrel (Pure-Rust INT8, 48 kHz)** | `xsr` | 48k | 29.2x | 21.8 / 75.6 ms | 342 mW | $0.0267 | **0.367** [0.359, 0.401] | 0.119 | +1.93 dB | 24.2% | 1.424 | 0.475 | 8.9 dB | 4.09 | 3.12% | 0.066 |
| **XSR v6.0 Kestrel (Pure-Rust INT8, 48 kHz)** | `xsr` | 48k | 27.2x | 24.9 / 83.9 ms | 368 mW | $0.0287 | **0.371** [0.359, 0.394] | 0.180 | +1.48 dB | 24.1% | 1.349 | 0.433 | 11.1 dB | 3.96 | 3.12% | 0.061 |
| XSR v5.0.0 (Pure-Rust INT8, 48 kHz) | `xsr` | 48k | 72.0x | 9.8 / 61.1 ms | 76 mW | $0.0088 | **0.391** [0.383, 0.415] | 0.191 | +1.49 dB | 24.6% | 1.355 | 0.476 | 13.7 dB | 3.94 | 3.50% | 0.077 |
| Nano-Edge v23 (ONNX) | `oss_cpu` | 24k (16k arch) | 226.4x | 29.7 / 348.7 ms | 20 mW | $0.0028 | **0.393** [0.376, 0.417] | 0.000 | +9.80 dB | 27.6% | 0.289 | 0.381 | — | 4.46 | 2.44% | 0.256 |
| Facebook MMS-TTS eng (VITS, 16 kHz) | `oss_cpu` | 16k | 1.8x | 3709.8 / 4009.2 ms | 5.58 W | $0.44 | **0.410** [0.368, 0.480] | 0.390 | +3.27 dB | 22.7% | 0.460 | 0.190 | — | 4.10 | 7.26% | 0.390 |
| VITS-VCTK (Sherpa-ONNX, 22.05 kHz) | `oss_cpu` | 22.1k | 1.6x | 3327.0 / 3343.9 ms | 6.35 W | $0.50 | **0.414** [0.376, 0.470] | 0.424 | +2.61 dB | 33.2% | 0.854 | 0.479 | — | 4.06 | 7.47% | 0.362 |
| Kyutai Pocket-TTS (100M, 24 kHz) | `oss_cpu` | 24k | 1.6x | 2870.4 / 3081.8 ms | 6.24 W | $0.49 | **0.450** [0.426, 0.482] | 0.000 | +9.33 dB | 30.3% | 0.416 | 0.211 | — | 4.36 | 2.33% | 0.555 |
| F5-TTS v1 Base (DiT Flow + Vocos, 24 kHz) | `oss_cpu` | 24k | 0.0x | 944383.2 / 945827.3 ms | — | — | **0.478** [0.457, 0.500] | 0.000 | +8.43 dB | 19.7% | 0.954 | 0.188 | — | 4.38 | 2.54% | 0.398 |
| Soprano 1.1 80M (RTX 3090 GPU) | `oss_gpu` | 32k (16k arch) | 2.9x | 109.7 / 150.6 ms | 72.16 W | $6.07 | **0.479** [0.456, 0.522] | 0.074 | +5.19 dB | 32.6% | 0.697 | 0.585 | — | 4.20 | 3.60% | 0.110 |
| KittenTTS Nano 0.1 (ONNX) | `oss_cpu` | 24k (16k arch) | 20.5x | 458.2 / 544.5 ms | 219 mW | $0.0310 | **0.524** [0.503, 0.547] | 0.294 | +6.71 dB | 40.4% | 1.306 | 0.394 | — | 3.81 | 2.97% | 0.167 |
| Suno Bark Small (EnCodec LLM, 24 kHz) | `oss_cpu` | 24k | 0.0x | 686036.1 / 686120.2 ms | — | — | **0.724** [0.670, 0.786] | 0.768 | +6.43 dB | 32.5% | 1.091 | 0.184 | — | 3.48 | 8.47% | 0.273 |
| Pivo 1.4M (ONNX, 16 kHz) | `oss_cpu` | 16k | 39.6x | 1.6 / 63.9 ms | 114 mW | $0.0161 | **0.789** [0.754, 0.813] | 0.369 | +12.06 dB | 64.0% | 0.954 | 0.522 | — | 4.32 | 2.38% | 0.112 |
| eSpeak NG 1.52 (formant, 22.05 kHz) | `oss_cpu` | 22.1k | — | — | — | — | **1.003** [0.973, 1.043] | 1.254 | +5.53 dB | 27.1% | 2.492 | 0.483 | — | 1.96 | 5.56% | 0.844 |
| MeloTTS VITS2 (Sherpa-ONNX, 44.1 kHz) | `oss_cpu` | 44.1k | 1.1x | 6024.4 / 6142.3 ms | 9.23 W | $0.72 | **1.348** [1.243, 1.460] | 3.069 | +2.15 dB | 30.6% | 0.830 | 0.511 | 36.6 dB | 2.92 | 36.23% | 0.179 |

## Pending Fleet Rescore — Unranked (2 systems)

_Unmeasured v6 physiological or pinned-judge perceptual terms are never scored as `0.0` (RT-1/RT-3). Rows move automatically to the ranked table once rescored across the 5-node fleet._

| System | Category | SR | RTFx ↑ | Modelled Power (assumed W) ↓ | Modelled $/1M Chars ↓ | v6 Super-Loss ↓ | Held-out Loss ↓ | Max Clock (4–7k) ↓ | 8-PC (4–7k) ↓ | PCT Dist ↓ | PSHT 2–4k | Air 12k ↓ | UTMOS ↑ | WER ↓ | Sentinel/JPC ↑ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| XSR v3.0.0 (Pure-Rust INT8, 48 kHz) | `xsr` | 48k | 45.1x | 9.9 / 9.9 ms | 122 mW | $0.0141 | _pending_ | — | +7.11 dB | 22.5% | — | — | — | 4.03 | — | 0.553 |
| XSR v4.0.0 (Pure-Rust INT8, 48 kHz) | `xsr` | 48k | 56.1x | 11.9 / 11.9 ms | 98 mW | $0.0114 | _pending_ | — | +13.72 dB | 81.6% | — | — | — | 4.15 | — | 0.013 |
