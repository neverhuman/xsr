# XSR v2.0.0 — Pure-Rust 48 kHz Studio-Quality, Ultra-Low-Power Dual-Streaming TTS

**Exact Architectural Reverse of [JSR / Isosyll](https://github.com/neverhuman/jsr) ASR — Now in Native 48 kHz Broadcast Studio Audio**

> **Technical White Paper:** [**`docs/xsr-whitepaper.pdf`**](docs/xsr-whitepaper.pdf) — *XSR v2.0.0: Native 48 kHz Pure-Rust Hybrid INT8/FP32 Dual-Streaming Speech Synthesis, Holistic Human Speech Optimization, and Single-Core Power Efficiency* (DOPE v3 technical report with SHA-256-pinned multi-hardware receipts, `XSR-HSI / HSL v1` proofs, neural `UTMOS`, neutral `whisper-large-v3-turbo` WER, and energy-per-audio-second comparisons).

**XSR v2.0.0** delivers **broadcast-mastered 48 kHz studio speech** in pure Rust with **zero Python, PyTorch, ONNX Runtime, or external BLAS dependencies** at inference time — running at **`34.4×` real-time (`5.0–6.1 ms` compute TTFA, `103 MB` peak RAM, `2.9%` active core duty, `~131 mW` continuous 1× RT power)** on a single Apple M3 Ultra core and **`21.1×` RT (`9.6 ms` TTFA)** on a single AMD Zen 2 core, while producing **0-ULP SHA-256 bit-identical 48 kHz WAV waveforms** (`3dffbbd9e94049fc...`) across ARM64 NEON and x86-64 AVX2.

Verified `.safetensors` weights for our flagship single-female studio voice (**Cori — Hi-Fi TTS `spk=92`, 48 kHz native, `63.3 MB` hybrid INT8 acoustic + pure-FP32 vocoder**) are committed directly in-repo under [`models/xsr-v2.0.0-cori-48k/`](models/xsr-v2.0.0-cori-48k/) so you can clone, build, and speak in 30 seconds.

---

## Try XSR v2.0.0 Locally (3 Commands)

```bash
git clone https://github.com/neverhuman/xsr && cd xsr
cargo build --release -p xsr-cli
./target/release/xsr stream --model models/xsr-v2.0.0-cori-48k --voice cori \
  --text "Hello! Testing XSR v2 pure-Rust dual-streaming speech synthesis." -o xsr_v2.wav
```

Pre-built **macOS Apple Silicon (`aarch64-apple-darwin`)** and **Linux (`x86_64-unknown-linux-gnu`)** release binaries + SHA-256 checksums are published on [GitHub Releases (`v2.0.0`)](https://github.com/neverhuman/xsr/releases/tag/v2.0.0), and `./ops/personal/install-release.sh` installs and verifies the `v2.0.0` bundle automatically into `~/.local/share/xsr/model`.

---

## Proven Authentic Human Speech Progression (`XSR-HSI / HSL v1`)

Every release is gated against our frozen, versioned **8-pillar Holistic Authentic Human Speech KPI (`XSR-HSI / HSL v1`, spec hash `0f2932a9fb6c8002`)** committed in [`benchmarks/hsi_history.jsonl`](benchmarks/hsi_history.jsonl) and scored on the **exact same 40 held-out multi-book `spk=92` test utterances + 8 tech/acronym/punctuation prompts** using pure-Rust `xsr`, neural `utmos22_strong`, and neutral `faster-whisper-large-v3-turbo`:

| Metric (40 Held-Out Test Utterances + 8 Tech Suite) | `v1.1.0` (`16 kHz`) | `v2_preview` (`24 kHz`) | `v2.0.0-stage4b` (`48 kHz`) | **`v2.0.0` (Final, `48 kHz`)** | Human `spk=92` Studio GT |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Overall Holistic Speech Loss `HSL` (↓)** | `2.674` | `1.989` | `0.303` | **`0.275`** (`-89.7%` vs `v1.1`) | `0.007` |
| **Overall Human Speech Index `HSI` (0–100 ↑)** | `10.30` | `18.44` | `77.31` | **`79.15`** (`+68.9 pts`) | `99.39` |
| **Acoustic `HSI` (`P1–P6`, 0–100 ↑)** | `7.43` | `19.72` | `92.47` | **`92.86`** (`93.5%` of GT!) | `99.27` |
| **Neural `UTMOS` (`utmos22_strong`, 1–5 ↑)** | `2.841` | `1.671` | `2.991` | **`3.090`** (`+1.42` vs prev) | `4.132` |
| **Loudness (`LUFS`) / 4× True Peak (`dBTP`)** | `-19.2 / -4.34` | `-23.9 / -5.68` | `-15.8 / -1.49` | **`-16.16 / -1.50`** *(exact!)* | `-17.5 / -2.44` |
| **`< 30 Hz` / `< 50 Hz` Signal Hygiene (↓)** | `-36.2 / -35.8` | `-40.5 / -40.0` | `-76.4 / -72.9` | **`-80.75 / -75.58 dBFS`** | `-92.2 / -70.8` |
| **Start 10 ms Edge / Pause Floor (↓)** | `-97.6 / -88.4` | `-38.1 / -47.1` | `-87.2 / -53.8` | **`-89.78 / -54.62 dBFS`** | `-85.5 / -56.6` |
| **Periodicity `0–1` / `1–2` / `2–3` / `3–4` / `4–6 kHz` (↑)** | `.97/.24/.09/.07/.07` | `.95/.33/.27/.24/.17` | `.98/.64/.27/.35/.28` | **`.980/.623/.290/.380/.293`** | `.980/.734/.378/.298/.227` |
| **Harmonic-to-Interharmonic `1–2` / `2–3` / `3–4 kHz` (↑)** | `4.97 / 3.12 / 3.03` | `4.46 / 2.84 / 2.47` | `8.89 / 5.90 / 6.98` | **`10.34 / 6.22 / 7.62 dB`** | `13.37 / 7.57 / 6.18 dB` |
| **Glottal Jitter (`%`) / Shimmer (`dB`)** | `3.39% / 1.14` | `6.78% / 1.76` | `1.83% / 0.94` | **`1.88% / 0.93 dB`** *(human!)* | `1.76% / 0.89 dB` |
| **`H1–A3` Vocal Tilt / Formant Contrast (`dB`)** | `37.8 / 27.8` | `34.2 / 32.0` | `28.6 / 31.0` | **`29.53 / 31.77 dB`** | `29.17 / 29.73 dB` |
| **`4–8 kHz` Pitch-Sync Env / `100 Hz` Hop Buzz** | `0.000 / 15.39 dB` | `0.114 / 3.01 dB` | `0.436 / 3.39 dB` | **`0.462 / 3.45 dB`** (`-11.9 dB`!) | `0.398 / 4.58 dB` |
| **Plosive 10→90% Rise (`ms`) / Sibilant Centroid** | `9.77 ms / 5.8 kHz` | `1.92 ms / 5.6 kHz` | `6.55 ms / 7.0 kHz` | **`7.13 ms / 6,978 Hz`** | `6.94 ms / 6,920 Hz` |
| **`8–12 kHz` / `12–20 kHz` 48 kHz Studio Air** | `-120 / -120 dBFS` | `-52.0 / -120 dBFS` | `-37.0 / -45.3 dBFS` | **`-37.49 / -45.75 dBFS`** | `-39.16 / -49.08 dBFS` |
| **Whisper-v3-Turbo Test WER (↓) / Tech Suite (↑)** | `1.63% / 75.0%` | `2.38% / 87.5%` | `2.08% / 100%` | **`2.67% / 100% (8/8)`** | `0.88% / —` |
| **Speaker Cosine Fidelity (↑) / Cross-ISA 0-ULP** | `0.816 / 0-ULP` | `0.942 / 0-ULP` | `0.995 / 0-ULP` | **`0.995 / 0-ULP SHA-256`** | `1.000 / —` |

![Holistic Authentic Human Speech Index Progression](docs/plots/v2/hsi_progression.png)

![Full-Band Glottal Harmonics and Broadcast Signal Hygiene](docs/plots/v2/harmonics_and_hygiene.png)

![Narrowband 0-20 kHz Spectrogram Before vs After](docs/plots/v2/spectrogram_before_after.png)

---

## Speed, Memory, & Power Consumption vs. Open-Weight TTS

We engineer XSR around **real-world laptop & edge power efficiency** — not just raw GPU benchmarks. Every CPU row below was measured strictly pinned to **1 CPU core** alongside measured Apple Metal and NVIDIA RTX 4090/3090 GPU anchors. Continuous 1× real-time power and energy per synthesized audio-second follow the exact auditable relation $P_{1\times} = E_{\text{audio}} = P_{\text{active}} / \text{RTFx}$ (Apple Silicon 1 P-core active $\approx 4.5\,\text{W}$, Apple M4 Max Metal GPU $\approx 28\,\text{W}$, RTX 4090 measured active $\approx 190\,\text{W}$, RTX 3090 measured active $\approx 220\,\text{W}$):

![Speed, Memory, and Power Efficiency vs Open-Weight TTS](docs/plots/v2/speed_power_efficiency.png)

| System | Hardware / Runtime | Native Rate | Compute TTFA | Throughput (`RTFx`) | Active Duty (`1× RT`) | Peak RAM (+VRAM) | Continuous Power (`1× RT`) | Energy / Audio-s (`mJ/s`) | Continuous Speech / `70 Wh` Battery |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **XSR v1.1.0** *(Ultra-Low-Power)* | **1c Apple Silicon (Pure Rust INT8)** | `16 kHz` | **`2.80 ms`** | **`77.4×`** | **`1.29%`** | **`81 MB`** | **`~58 mW`** | **`~58 mJ/s`** | **`~1,200 hrs`** |
| **XSR v2.0.0** *(Studio 48 kHz)* | **1c Apple M3 Ultra (Pure Rust INT8+FP32)** | **`48 kHz`**\* | **`5.0–6.1 ms`** | **`34.4×`** | **`2.91%`** | **`103 MB`** | **`~131 mW`** | **`~131 mJ/s`** | **`~535 hrs`** |
| **XSR v2.0.0** *(Server x86)* | **1c AMD Zen 2 (Pure Rust AVX2)** | **`48 kHz`** | **`9.6 ms`** | **`21.1×`** | **`4.74%`** | `103–426 MB` | `~403 mW` | `~403 mJ/s` | — *(server)* |
| Gradium Phonon 31M | 1c Apple M4 Max (Q8 GGUF) | `24 kHz` | `6.97 ms` | `35.9×` | `2.79%` | `1,035 MB` *(10×)* | `~125 mW` | `~125 mJ/s` | `~558 hrs` |
| Piper VITS (`lessac-med`) | 1c Apple M4 Max (ONNX Runtime) | `22 kHz` | `292.9 ms` | `18.4×` | `5.43%` | `576 MB` *(5.6×)* | `~245 mW` | `~245 mJ/s` | `~286 hrs` |
| KittenTTS Nano 0.1 | 1c Apple M4 Max (ONNX Runtime) | `24 kHz` | `458.2 ms` | `20.5×` | `4.88%` | `928 MB` *(9.0×)* | `~220 mW` | `~220 mJ/s` | `~319 hrs` |
| Kokoro-82M (INT8 ONNX) | 1c Apple M4 Max (ONNX Runtime) | `24 kHz` | `1,255.3 ms` | `4.7×` | `21.28%` | `750 MB` *(7.3×)* | **`~957 mW`** *(7.3×)* | **`~957 mJ/s`** | `~73 hrs` |
| Supertone Supertonic 3 | 1c Apple M4 Max (ONNX Runtime) | `44 kHz` | `1,992.5 ms` | `3.2×` | `31.25%` | `784 MB` *(7.6×)* | **`~1,406 mW`** *(10.7×)* | **`~1,406 mJ/s`** | `~50 hrs` |
| Kokoro-82M (FP32 CUDA) | NVIDIA RTX 4090 GPU | `24 kHz` | `99.2 ms` | `67.1×` | `1.49%` GPU | `3,399 MB` *(33×)* | **`~2.83 W`** *(22×)* | **`~2,832 mJ/s`** | — *(desktop GPU)* |
| Qwen3-TTS 0.6B (8-bit) | Apple M4 Max Metal GPU (`mlx`) | `24 kHz` | `72.1 ms` | `4.4×` | `22.73%` GPU | `1,300 MB` *(12.6×)* | **`~6.36 W`** *(49×)* | **`~6,364 mJ/s`** | `~11 hrs` |
| Soprano 1.1 (80M) | NVIDIA RTX 3090 GPU | `32 kHz` | `109.7 ms` | `2.9×` | `34.48%` GPU | `2,394 MB` *(23×)* | **`~75.9 W`** *(580×)* | **`~75,862 mJ/s`** | — *(desktop GPU)* |

*\*Native 48 kHz output matches macOS CoreAudio's native hardware rate (`48 kHz → 48 kHz`), eliminating runtime polyphase resampling CPU & power overhead completely.*

### Key Efficiency & Engineering Insights
1. **Why XSR v2.0.0 Delivers 48 kHz Studio Audio at `~131 mW` (`34.4× RT` on 1 Core):**
   - **Hybrid Precision Split (`63.3 MB` total):** `acoustic.int8.safetensors` (`42.4 MB` per-row centered INT8 `PackedI8`) keeps the 40.5M-param multirate Conformer + 2-step `FlowMelRefiner` blazing fast (`148× RT`), while `vocos.fp32.safetensors` (`18.8 MB`, `d=256`, 8 causal ConvNeXt blocks) stays **pure FP32** so zero quantization noise enters phase or upper harmonics!
   - **Register-Blocked 0-ULP SIMD Kernels (`crates/xsr-kernels`):** Upgraded `gemm_f32` to bit-exact `6×16` AVX2 FMA and `4×16` ARM64 NEON register blocking (`2.3×` instant FP32 vocoder speedup), plus an `O(1)` monotonic max-deque `TruePeakLimiter4x` (`crates/xsr-audio/src/post.rs`).
   - **6×–11× Lower Power than ONNX CPU TTS, 22×–580× Lower Power than GPU TTS:** Even at native 48 kHz studio fidelity, XSR v2.0.0 consumes **`~131 mJ/s`** — **7.3× less energy than CPU Kokoro-82M**, **10.7× less than Supertonic-3**, **49× less than Apple Metal Qwen3-TTS 0.6B**, and **10× less RAM than Phonon-31M** (`103 MB` vs `1,035 MB`).
2. **Why Every `F1`–`F8` Defect Collapsed Simultaneously:**
   - **48-Harmonic Chebyshev HNS + Dual-Domain Harmonic Spectral Residual (`Z_out = 4·tanh(0.25·H) · STFT(exc) + Z_res`):** Replacing the old 8-harmonic cutoff (`1.52 kHz` ceiling!) with 48 Nyquist-capped harmonics + `0.1/sqrt(k)` tilt + `cos²` anti-alias taper restored `1–6 kHz` harmonics by `2.2×–5.5×`.
   - **Exact 100.0 Hz / 4-Overlap COLA (`V2_48K`: `hop=480, win=1920, fft=2048, 128-mel`):** Zero fractional-frame drift against MFA 3.4.5 and JSR, hard-zeroed DC bin, and **pure-Rust Tier-0 Broadcast DSP** (`68 Hz` 4th-order `f64` Butterworth HPF + static `-16.5 LUFS` gain + 4× polyphase `-1.50 dBTP` limiter + `6/25 ms` fades + deterministic TPDF dither).
   - **Differentiable `HolisticHumanSpeechLoss` (`python/xsr/xsr/holistic_speech_loss.py`):** Training-only GPU-vectorized multi-band pitch-lag periodicity, continuous $\cos^2/\sin^2$ HIR, `4–8 kHz` analytic Hilbert pitch-sync, `100 Hz` hop-buzz notch, `0.5 ms` plosive onset sharpness, `H1-A3`/`H1-H2`/air balance, pause floor, and `Δmel/Δ²mel` coarticulation — zero runtime cost in Rust!

![Training Convergence and Single-Core Throughput](docs/plots/v2/training_and_speed.png)

---

## Pure-Rust v2.0.0 Dual-Streaming Architecture

```text
Text (batch or incremental token stream, with XSR v2 / version / currency normalization)
  → [xsr-text]       Deterministic normalizer + 76,908-word MFA lexicon + G2P (punctuation-aware prosody)
  → [TextEnc]        Causal RoPE Conformer (INT8 PackedI8) + Single Studio Female Voice (Cori, spk=92)
  → [VarAdaptor]     Causal DurationPredictor + Speed Control + 4:1 Pack (100→25 Hz) + F0 / VUV / Energy
  → [Acoustic]       Multirate (25 ↔ 12.5 Hz) RoPE Conformer (INT8 AVX2 / NEON) → 25→100 Hz UpStem
  → [FlowRefiner]    2-Step Causal Rectified-Bridge FlowMelRefiner (128-bin 48 kHz Mel, INT8)
  → [HNS + Vocos]    48-Harmonic Chebyshev CausalHarmonicSource + Pure-FP32 NSF_VOCOS_48K_FAST (4×16 NEON / 6×16 AVX2)
  → [iSTFT + DSP]    2048-pt 0-ULP IRFFT (1920w/480h 4-overlap COLA, zero-DC) → 68 Hz HPF → 4× -1.5 dBTP Limiter → TPDF Dither
  → 48 kHz PCM16     0-ULP SHA-256 Bit-Identical across ARM64 NEON & x86-64 AVX2 (zero CoreAudio resampling!)
```

### Interactive TUI (`xsr tui`) & CLI Controls
- **Quickstart TUI:** `./ops/personal/launch-speak.sh` (auto-detects native `48 kHz` bundle, zero CoreAudio resampling, `--speed 0.50..2.00`, `Ctrl+S` WAV export, `Ctrl+L` Live-Type dual-streaming).
- **Direct CLI Streaming:** `xsr stream --model models/xsr-v2.0.0-cori-48k --voice cori --text "..." -o out.wav`
- **Verify Integrity:** `xsr verify --model models/xsr-v2.0.0-cori-48k`
- **Re-Score & Regression-Gate Future Versions:**
  ```bash
  PYTHONPATH=python/xsr python3 scripts/score_human_speech_kpi.py \
    --label v2.1.0 --xsr-bin ./target/release/xsr --model /path/to/new_bundle \
    --voice cori --manifest-test /path/to/manifest_test.jsonl --whisper --utmos \
    --record-version --require-beat v2.0.0
  ```

---

## Historical v1.1.0 Multi-Comparator 1-Core Benchmark (Apple M4 Max + GPU Anchors)

All rows below synthesized the exact same **100 unseen LibriSpeech `validation.clean` utterances (`dev_clean100_cased`)** on **1 pinned CPU core** (plus GPU anchors) under neutral `openai/whisper-large-v3-turbo` (`docs/paper/data/MANIFEST.txt`):

![XSR vs Dec 2026 Open-Weight TTS Pareto Frontier](docs/assets/benchmark_pareto_ttfa_wer.svg)

| System | Hardware / Runtime | Str. | OK | Compute TTFB p50 | Lead Sil. (`-40 dBFS`) | True Audible TTFA p50 | Throughput (RTFx) | Peak RSS | Artifact | Clean WER (`whisper-v3-turbo`, 95% CI) | Hard-Text WER (`adv25`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **XSR v1.1.0 (Dual-Stream)** | **1c Apple M4 Max (Pure Rust INT8)** | **T+A** | **100/100** | **`2.80 ms`** | **`80 ms`** | **`82.9 ms`** | **`77.4×`** | **`81 MB`** | **`52.5 MB`** | **`2.48%`** `(1.7–3.4)` | `10.82%` |
| Gradium Phonon 31M | 1c Apple M4 Max (Q8 GGUF / `ptts`) | A | 100/100 | `6.97 ms` | `145 ms` | `155.2 ms` | `35.9×` | `1,035 MB` | `64.5 MB` | `2.48%` `(1.7–3.4)` | `7.09%` |
| `nano-edge` v2.3 (3.3M) | 1c Apple M4 Max (ONNX Runtime) | A | 100/100 | `29.70 ms` | `320 ms` | `350.4 ms` | `226.4×` | `742 MB` | `63.5 MB` | `1.64%` `(1.0–2.4)` | `4.48%` |
| PiVo-1.4M† | 1c Apple M4 Max (FARGAN ONNX) | A | **67/100** | `1.60 ms` | `60 ms` | `62.1 ms` | `39.6×` | `269 MB` | `5.6 MB` | `1.27%` *(67 only)* | `9.25%` *(17/25)* |
| Piper VITS (`lessac-med`) | 1c Apple M4 Max (ONNX Runtime) | No | 100/100 | `292.94 ms` | `60 ms` | `355.9 ms` | `18.4×` | `576 MB` | `60.3 MB` | `2.75%` `(1.9–3.6)` | `8.58%` |
| KittenTTS Nano 0.1 (15M) | 1c Apple M4 Max (ONNX Runtime) | No | 100/100‡ | `458.18 ms` | `120 ms` | `575.8 ms` | `20.5×` | `928 MB` | `24.0 MB` | `2.70%` `(1.8–3.7)` | `12.69%` |
| Kokoro-82M (INT8 ONNX) | 1c Apple M4 Max (ONNX Runtime) | No | 100/100 | `1,255.3 ms` | `40 ms` | `1,290.3 ms` | `4.7×` | `750 MB` | `115.0 MB` | `1.80%` `(1.1–2.5)` | `7.84%` |
| Supertone Supertonic 3 | 1c Apple M4 Max (ONNX Runtime) | No | 100/100 | `1,992.5 ms` | `549 ms` | `2,583.8 ms` | `3.2×` | `784 MB` | `384.8 MB` | `1.64%` `(1.0–2.3)` | `5.22%` |
| Qwen3-TTS 0.6B (8-bit) | Apple M4 Max **Metal GPU** (`mlx`) | A | 100/100 | `72.1 ms` | `435 ms` | `510.5 ms` | `4.4×` | `1,300 MB` | `720 MB` | `2.59%` `(1.9–3.5)` | `89.18%` *(AR loops)* |
| Kokoro-82M (FP32) | **NVIDIA RTX 4090 CUDA** | No | 100/100 | `99.2 ms` | `325 ms` | `425.7 ms` | `67.1×` | `2,624 MB` *(+775 VRAM)* | `327 MB` | `1.85%` `(1.2–2.6)` | `7.09%` |
| Soprano 1.1 (80M) | **NVIDIA RTX 3090 CUDA** | A | 100/100 | `109.7 ms` | `35 ms` | `146.3 ms` | `2.9×` | `2,009 MB` *(+385 VRAM)* | `320 MB` | `2.96%` `(2.0–4.0)` | `10.45%` |

![Raw Compute TTFB vs Leading Silence Breakdown](docs/assets/benchmark_ttfa_breakdown.svg)

---

## Developer & Reproduction Commands

```bash
# Run full Rust & Python verification suites (including HolisticHumanSpeechLoss & XSR-HSI v1)
cargo test --workspace
PYTHONPATH=python/xsr python3 python/xsr/tests/test_holistic_speech_loss.py

# Rebuild DOPE v3 Technical White Paper (docs/xsr-whitepaper.pdf)
./docs/paper/build.sh
```
