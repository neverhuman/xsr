# XSR — Ultra-Fast Pure-Rust INT8 Dual-Streaming TTS

**Exact Architectural Reverse of [JSR / Isosyll](https://github.com/neverhuman/jsr) ASR**

> **Technical White Paper:** [**`docs/xsr-whitepaper.pdf`**](docs/xsr-whitepaper.pdf) — *XSR: Exact Reverse-ASR Pure-Rust INT8 Dual-Streaming Speech Synthesis* (10-page DOPE v3 technical report with full 6-machine benchmark receipts, `v1.0.0 → v1.1.0` forensic audio quality ablations, neutral `whisper-large-v3-turbo` 95% CIs, and SHA-256 provenance).

XSR **v1.1.0** inverts every stage of JSR's pure-Rust CPU speech recognizer into a single-pass, dual-streaming, bit-exact INT8 Text-to-Speech engine with **zero Python, PyTorch, ONNX Runtime, or external BLAS dependencies** at inference time — running at **`77.4×` real-time (`2.80 ms` compute TTFB, `82.9 ms` True Audible TTFA, `81.1 MB` peak RAM, `2.48%` neutral `whisper-large-v3-turbo` WER)** on a single Apple M4 Max core, **`69.9×` RT (`2.53 ms` TTFB)** on Apple M3 Ultra, and **`29.4×` RT (`7.03 ms` TTFB, `87.0 ms` True Audible TTFA, `72.7 MB` RAM)** on a single AMD Zen 2 core, while producing **0-ULP SHA-256 bit-identical WAV waveforms** across ARM64 NEON and x86-64 AVX2.

---

## What's New in XSR v1.1.0 (Audio Quality + Instant Onset — Zero Slowdown)

| Verified Metric (Pure-Rust INT8, 1 Apple M4 Max Core / `validation.clean`) | `v1.0.0` | **`v1.1.0`** | **Improvement** |
|---|---:|---:|---:|
| **End-to-End 100 Hz Buzz (`hop100_h1_db`; Natural GT = `6.03 dB`)** | `18.60 dB` | **`8.11 dB`** | **`-10.49 dB` (>11× power drop)** |
| **Low-Band / High-Band Harmonic Mel Ripple (↑)** | `0.675` / `0.316` | **`1.037` / `0.536`** | **`+53.5%` / `+69.4%` restored** |
| **Voiced Sub-Band Periodicity `0.5–1 kHz` / `1–2 kHz` (↑)** | `0.17` / `-4.21 dB` | **`0.66` / `-3.70 dB`** | **`+0.49 dB` / `+0.51 dB`** |
| **Copy-Synth INT8 `PESQ-WB` (↑)** | `3.178` | **`3.204`** *(≥ FP32 `3.200`)* | **`+0.026` (0 INT8 drop)** |
| **Neutral `openai/whisper-large-v3-turbo` Clean WER (↓)** | `2.85%` | **`2.48%`** `(1.68–3.43)` | **`-0.37 pp` (ties Phonon-31M!)** |
| **Leading Silence (`-40 dBFS`) → True Audible TTFA p50 (↓)** | `315 ms` → `318.2 ms` | **`80 ms` → `82.9 ms`** | **`-235 ms` (3.8× faster onset!)** |
| **Compute TTFB p50 / Single-Core Throughput (RTFx)** | `3.42 ms` / `77.0×` | **`2.80 ms` / `77.4×`** | **18% lower TTFB, faster RTFx** |
| **CoreAudio Resampler Image Rejection (`16 → 48 kHz`)** | `-2.6..-10.6 dBc` | **`> 90 dB`** *(32-tap Kaiser-Sinc)* | **`+80 dB` cleaner highs** |
| **Cross-ISA Determinism (ARM64 NEON vs. x86-64 AVX2)** | 0-ULP SHA-256 | **0-ULP SHA-256** | **Bit-for-bit identical** |

**Key v1.1.0 engineering upgrades:**
- **Exact-COLA `480w/160h` Periodic-Hann iSTFT** ($\sum w^2 = 1.125$ exact zero-ripple) + strict FP32 spectral/phase head.
- **Stage 2 Joint E2E Adversarial + 4-Group Differential LR Cosine-to-Floor Cooldown + Unified Rust-Exact INT8 QAT** (`123` acoustic + `17` vocos layers): Complex Multi-Band STFTD + MPD + Anti-Wrapping Phase + 2D Mel PatchGAN + Frequency-Delta L1 + JSR ASR WER Guardrail.
- **32-Tap Polyphase Kaiser-Sinc CoreAudio Resampler (`>90 dB` alias rejection)** + zero-alloc float-native playback + DC blocker + `-1 dBFS` soft limiter + TPDF dither.
- **Instant Onset (`--max-lead-sil-ms 30` default in TUI)**, **Intuitive Speed Control (`--speed 0.50..2.00`)**, and **1-Key TUI WAV Export (`Ctrl+S` / `--auto-save`)**.

---

## Try It on Your Local Mac (3 Commands)

Pre-compiled **macOS Apple Silicon (`aarch64-apple-darwin`)** and **Linux (`x86_64`)** binaries plus the verified **52.5 MB `v1.1.0` INT8 model bundle** (2,338 LibriSpeech speakers + 76,908-word lexicon) are published on [GitHub Releases (`v1.1.0`)](https://github.com/neverhuman/xsr/releases/tag/v1.1.0):

```bash
git clone https://github.com/neverhuman/xsr && cd xsr
cargo build --release -p xsr-cli          # or pass --with-bin below to download pre-built macOS ARM64 binary
./ops/personal/install-release.sh         # downloads & SHA-256 verifies v1.1.0 INT8 bundle -> ~/.local/share/xsr/model
./ops/personal/launch-speak.sh            # launches colorful pure-Rust TUI with real-time CoreAudio playback
```

### Native-rate streaming

`xsr stream --raw-pcm` writes mono signed 16-bit little-endian samples at the bundle's native rate. The published v1.1 bundle uses 16 kHz. Native v2 development bundles use 24 kHz and select voices with `--voice ID`. WAV headers and the TUI read the rate from the loaded bundle. [V2 development and verification](docs/v2-development.md)

### Speaking Speed Control (`--speed` / `XSR_SPEED`) & WAV Export
Tune speaking speed intuitively (`0.50`–`2.00`, where `1.25` = 25% faster; default `1.00` is 0-ULP bit-identical to `v1.0.0`) and export WAVs for human or AI listening:

```bash
# Faster speech via CLI flag or environment variable
./ops/personal/launch-speak.sh --speed 1.25 --auto-save
XSR_SPEED=1.35 XSR_AUTO_SAVE=1 ./ops/personal/launch-speak.sh

# Direct CLI synthesis / streaming / benchmarking at custom speed
xsr speak --model ~/.local/share/xsr/model --text "Hello at brisk conversational speed." --speed 1.25 -o fast.wav
xsr bench --model ~/.local/share/xsr/model --speed 1.25 --dual-stream
```

### Interactive TUI Controls (`xsr tui`)
- **`Enter`**: Synthesize & stream audio immediately (with live **ARPAbet Phonemes**, waveform oscillogram, VU meter, RTF, and TTFA dashboard)
- **`Ctrl+S`** *(or **`F4`**)*: Export the last utterance (works in both Enter-to-Speak and Live-Type modes) to `<out-dir>/xsr_tui_NNN_spkX_S.SSx.wav` **plus** stable `<out-dir>/xsr_latest.wav` & `xsr_latest.json` sidecar (default `./exports`, override via `--out-dir DIR` or `$XSR_OUT_DIR`)
- **`Ctrl+E`**: Toggle **Auto-Export WAV** ON/OFF live (`[AUTO-WAV]` badge in header; or launch with `--auto-save` / `XSR_AUTO_SAVE=1`)
- **`Ctrl+]` / `Alt+Right` / `F10`**: Speak **faster** (`+0.05×`, up to `2.00×`) | **`Ctrl+[` / `Alt+Left` / `F9`**: Speak **slower** (`-0.05×`, down to `0.50×`) | **`Ctrl+0`**: Reset to `1.00×`
- **`Ctrl+L`**: Toggle true incremental **Live-Type** dual-streaming (`XsrStream::push_text` speaks as you type)
- **`Tab` / `Shift+Tab`**: Cycle multi-speaker voices (`0..2337`) | **`F2`**: Cycle 5 color themes | **`F3`**: Cycle chunk schedules (`4,8,16` vs `4` vs `0`)
- **`F5`–`F8`**: Instant demo prompts | **`Esc`**: Stop playback | **`Ctrl+Q`**: Quit

---

## Head-to-Head Open-Source TTS Benchmark (TTFA, RTFx & Neutral WER)

Full methodology, SHA-256-pinned receipts (`docs/paper/data/MANIFEST.txt`), and ablations are published in [**`docs/xsr-whitepaper.pdf`**](docs/xsr-whitepaper.pdf). Every CPU comparator was executed in an isolated process strictly pinned to **1 CPU core** (`OMP/OPENBLAS/MKL/ORT_NUM_THREADS=1`, explicit `SessionOptions(intra_op=1, inter_op=1)` for ONNX, `ptts.set_num_threads(1)` for Phonon-31M, `taskset` on Linux), separating **raw compute TTFB** from **leading silence to `-40 dBFS` → True Audible TTFA**, and scored by an independent neutral ASR judge (**`openai/whisper-large-v3-turbo`** with `EnglishTextNormalizer` and 1,000-resample bootstrap 95% CIs, alongside `isosyll v5.0.0`).

![XSR v1.1.0 vs Dec 2026 Open-Weight TTS Pareto Frontier](docs/assets/benchmark_pareto_ttfa_wer.svg)

### Measured Primary End-User Benchmark: Apple M4 Max (1 CPU Core) + Measured GPU Anchors

All rows below synthesized the exact same **100 unseen LibriSpeech `validation.clean` utterances (40 speakers, sentence-cased with terminal periods: `dev_clean100_cased`)** and were scored by the identical neutral `whisper-large-v3-turbo` ASR pipeline.

| System | Hardware / Runtime | Str. | OK | Compute TTFB p50 | Lead Sil. (`-40 dBFS`) | True Audible TTFA p50 | Throughput (RTFx) | Peak RSS | Artifact | Clean WER (`whisper-v3-turbo`, 95% CI) | Hard-Text WER (`adv25`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **XSR v1.1.0 (Dual-Stream)** | **1c Apple M4 Max (Pure Rust INT8)** | **T+A** | **100/100** | **`2.80 ms`** | **`80 ms`** | **`82.9 ms`** | **`77.4×`** | **`81 MB`** | **`52.5 MB`** | **`2.48%`** `(1.7–3.4)` | `10.82%` |
| **XSR v1.1.0 (Stream 4,8,16)** | **1c Apple M4 Max (Pure Rust INT8)** | **A** | **100/100** | **`6.81 ms`** | **`80 ms`** | **`87.0 ms`** | **`78.2×`** | **`81 MB`** | **`52.5 MB`** | **`2.48%`** `(1.7–3.4)` | `10.82%` |
| **XSR v1.1.0 (Offline c=0)** | **1c Apple M4 Max (Pure Rust INT8)** | No | **100/100** | `84.75 ms` | **`80 ms`** | `167.9 ms` | `73.8×` | `87 MB` | `52.5 MB` | **`2.43%`** `(1.6–3.4)` | `11.57%` |
| *XSR v1.0.0 (Dual-Stream)* | *1c Apple M4 Max (baseline)* | *T+A* | *100/100* | *`3.42 ms`* | *`315 ms`* | *`318.2 ms`* | *`77.0×`* | *`79 MB`* | *`52.5 MB`* | *`2.85%` `(2.0–3.9)`* | *`8.58%`* |
| Gradium Phonon 31M | 1c Apple M4 Max (Q8 GGUF / `ptts`) | A | 100/100 | `6.97 ms` | `145 ms` | **`155.2 ms`** | `35.9×` | `1,035 MB` | `64.5 MB` | `2.48%` `(1.7–3.4)` | `7.09%` |
| `nano-edge` v2.3 (3.3M) | 1c Apple M4 Max (ONNX Runtime) | A | 100/100 | `29.70 ms` | `320 ms` | `350.4 ms` | **`226.4×`** | `742 MB` | `63.5 MB` | **`1.64%`** `(1.0–2.4)` | **`4.48%`** |
| PiVo-1.4M† | 1c Apple M4 Max (FARGAN ONNX) | A | **67/100** | `1.60 ms` | `60 ms` | `62.1 ms` | `39.6×` | `269 MB` | `5.6 MB` | `1.27%` *(67 only)* | `9.25%` *(17/25)* |
| Piper VITS (`lessac-med`) | 1c Apple M4 Max (ONNX Runtime) | No | 100/100 | `292.94 ms` | `60 ms` | `355.9 ms` | `18.4×` | `576 MB` | `60.3 MB` | `2.75%` `(1.9–3.6)` | `8.58%` |
| KittenTTS Nano 0.1 (15M) | 1c Apple M4 Max (ONNX Runtime) | No | 100/100‡ | `458.18 ms` | `120 ms` | `575.8 ms` | `20.5×` | `928 MB` | `24.0 MB` | `2.70%` `(1.8–3.7)` | `12.69%` |
| Kokoro-82M (INT8 ONNX) | 1c Apple M4 Max (ONNX Runtime) | No | 100/100 | `1,255.3 ms` | `40 ms` | `1,290.3 ms` | `4.7×` | `750 MB` | `115.0 MB` | `1.80%` `(1.1–2.5)` | `7.84%` |
| Supertone Supertonic 3 | 1c Apple M4 Max (ONNX Runtime) | No | 100/100 | `1,992.5 ms` | `549 ms` | `2,583.8 ms` | `3.2×` | `784 MB` | `384.8 MB` | `1.64%` `(1.0–2.3)` | `5.22%` |
| *Measured GPU Anchors (separate hardware class; identical prompts & ASR judge)* | | | | | | | | | | | |
| Qwen3-TTS 0.6B (8-bit) | Apple M4 Max **Metal GPU** (`mlx-audio`) | A | 100/100 | `72.1 ms` | `435 ms` | `510.5 ms` | `4.4×` | `1,300 MB` | `720 MB` | `2.59%` `(1.9–3.5)` | `89.18%` *(AR loops)* |
| Kokoro-82M (FP32) | **NVIDIA RTX 4090 CUDA** (`xbabe1`) | No | 100/100 | `99.2 ms` | `325 ms` | `425.7 ms` | `67.1×` | `2,624 MB` *(+775 MB VRAM)* | `327 MB` | `1.85%` `(1.2–2.6)` | `7.09%` |
| Soprano 1.1 (80M) | **NVIDIA RTX 3090 CUDA** (`xbabe2`) | A | 100/100 | `109.7 ms` | `35 ms` | `146.3 ms` | `2.9×` | `2,009 MB` *(+385 MB VRAM)* | `320 MB` | `2.96%` `(2.0–4.0)` | `10.45%` |

*†PiVo-1.4M rejects OOV words without manual pronunciation overrides (`67/100` clean, `17/25` hard, `14/20` sweep). ‡KittenTTS Nano crashes on 2/10 long paragraphs in `latency_sweep_20` with an ONNX `/bert/Expand` shape error (`18/20`).*

**Key takeaways:**
- **#1 Fastest Full-Coverage True Audible TTFA Measured (`82.9 ms` on 1 CPU Core):** Pure-Rust INT8 **XSR v1.1.0** delivers **`2.80 ms` compute TTFB** and **`82.9 ms` True Audible TTFA** (`80 ms` lead silence) — beating **Gradium Phonon-31M** (`155.2 ms`, 1.9× faster), **NVIDIA RTX 3090 Soprano 1.1** (`146.3 ms`, 1.8× faster), **NVIDIA RTX 4090 Kokoro-82M** (`425.7 ms`, 5.1× faster), and **`nano-edge` v2.3** (`350.4 ms`, 4.2× faster) while running at **`77.4× RT`** in just **`81 MB` RAM** (**12.8× leaner than Phonon-31M, 32× leaner than RTX 4090 Kokoro**).
- **`2.48%` Neutral WER Tying Gradium Phonon-31M (Zero Streaming Penalty):** Joint E2E adversarial fine-tuning + 4-group differential cosine cooldown cut clean WER from `2.85% → 2.48%` (and offline `2.91% → 2.43%`) while slashing end-to-end 100 Hz buzz by **`-10.49 dB`** (`18.60 → 8.11 dB`) and maintaining **100% completion stability** across all 145 prompts.
- **Hidden Leading Silence & All-Caps LibriSpeech Trap:** Separating compute TTFB from `-40 dBFS` speech onset exposes `120–549 ms` of leading silence across modern synthesizers; XSR v1.1.0's `--max-lead-sil-ms 30` clamp eliminates `235 ms` of MFA `<SIL>` delay. Evaluating on raw uppercase unpunctuated LibriSpeech strings inflates mixed-case TTS WER dramatically (`Phonon-31M` `2.48%→26.5%`, `nano-edge` `1.64%→10.2%`, `Supertonic 3` `1.64%→32.5%`, `Qwen3-0.6B MLX` `2.59%→44.6%`, `PiVo-1.4M` `1.27%→225.6%`).

![Raw Compute TTFB vs Leading Silence to True Audible TTFA Breakdown](docs/assets/benchmark_ttfa_breakdown.svg)

### Cross-Hardware Single-Core Fleet Scaling & 0-ULP Determinism

Every machine below ran the exact same `v1.1.0` INT8 bundle on **1 pinned CPU core**; SHA-256 verification confirms **100% 0-ULP bit-identical PCM16 WAV outputs** across Apple M4 Max (ARM64 NEON) and AMD Zen 2 (x86-64 AVX2):

| System (1 Pinned CPU Core) | Apple M4 Max TTFB / True TTFA / RTFx | Apple M3 Ultra (`xbabe4`) TTFB / RTFx | Quiet AMD Zen 2 (`xbabe0`, `taskset -c 10`) TTFB / True TTFA / RTFx |
|---|---:|---:|---:|
| **XSR v1.1.0 (Dual-Stream)** | **`2.80 ms` / `82.9 ms` / `77.4×`** *(`81 MB`)* | **`2.53 ms` / `69.9×`** *(v1.0)* | **`7.03 ms` / `87.0 ms` / `29.4×`** *(`72.7 MB`)* |
| **XSR v1.1.0 (Stream 4,8,16)** | **`6.81 ms` / `87.0 ms` / `78.2×`** *(`81 MB`)* | **`6.97 ms` / `69.8×`** *(v1.0)* | **`17.14 ms` / `97.0 ms` / `29.7×`** *(`72.7 MB`)* |
| **XSR v1.1.0 (Offline c=0)** | `84.75 ms` / `167.9 ms` / `73.8×` | `94.48 ms` / `64.5×` | `221.04 ms` / `303.6 ms` / `28.5×` |
| Gradium Phonon 31M | `6.97 ms` / `155.2 ms` / `35.9×` *(`1,035 MB`)* | `30.70 ms` / `30.7×` | `103.06 ms` / — / `4.4×` |
| `nano-edge` v2.3 (3.3M) | `29.70 ms` / `350.4 ms` / `226.4×` *(`742 MB`)* | `92.65 ms` / `78.5×` | `96.10 ms` / — / `74.0×` |
| Piper VITS (`lessac-med`) | `292.94 ms` / `355.9 ms` / `18.4×` *(`576 MB`)* | `406.88 ms` / `13.6×` | `425.38 ms` / — / `13.3×` |
| Kokoro-82M (INT8 ONNX) | `1,255.3 ms` / `1,290 ms` / `4.7×` *(`750 MB`)* | `1,717.6 ms` / `3.5×` | `4,441.2 ms` / — / `1.4×` |

### Published December 2026 Frontier Context (`[reported]` — Strictly Separated)

> Numbers below are compiled from the [Hugging Face Open TTS Leaderboard](https://huggingface.co/spaces/hf-audio/open_tts_leaderboard) (2026-12-03 snapshot) and official model cards. Hardware, serving stacks, prompts, and ASR judges differ across rows; these `[reported]` figures are **never** mixed into our measured tables or plots.

| Model `[reported]` | Params | Reported Hardware | Reported TTFA | Reported WER | License |
|---|---:|---|---|---|---|
| Zyphra ZONOS3-Mini | 0.8B (100M act.) | A100 GPU / CPU ggml | `12.1 ms` (A100) / `163.2 ms` (CPU) | `1.16%` (HF CPU) | Apache-2.0 |
| Kyutai Pocket TTS | 100M | CPU / A100 GPU | `125.9 ms` (CPU) / `41.0 ms` (A100) | `1.00%` (HF CPU) | CC-BY-4.0 *(Gated)* |
| Qwen3-TTS 1.7B (CustomVoice) | 1.7B | A100 GPU (`audio.cpp` / def.) | `22.0 ms` (`audio.cpp`) / `389 ms` (def.) | `1.24%` (Seed-TTS en) | Apache-2.0 |
| Chatterbox Flash | 0.5B | GPU (unspecified) | `118 ms` (def.) / `103 ms` (fast) | `1.96–2.04%` (Seed-TTS en) | MIT |
| Fun-CosyVoice 3 | 0.5B | GPU (vLLM / TRT-LLM) | `~150 ms` | `1.68–2.24%` (Seed-TTS en) | Apache-2.0 |
| VibeVoice-Realtime 0.5B | 0.5B | A100 GPU | `79.6 ms` (A100) / `~300 ms` (vendor) | `2.00%` (LibriSpeech test-clean) | MIT (Research) |
| Fish Audio S2-Pro | 4–5B | NVIDIA H200 GPU | `~100 ms` (H200) | `1.31%` (Seed-TTS en) | Non-Commercial |
| Higgs TTS 3 | 4B | NVIDIA H100 GPU | `617 ms` end-to-end (H100) | `1.11%` (Seed-TTS en) | Non-Commercial |

---

## Final v1.0.0 Dual-Oracle Speech Quality & Vocoder Receipts

Trained end-to-end across **960h LibriSpeech** (`2,338` speakers) with **Closed-Loop `XSR ⇄ JSR` RNN-T `TTS-MWER`** (differentiable STE `Soft-LR` → gradient-checkpointed `XsrVocos` → anti-gaming noise → frozen JSR `D2_S_960h` RNN-T + CTC + 3-layer Speech LPIPS), **Stage 3B Exact Per-Row INT8 QAT** (matching Rust `xsr-kernels` bit-for-algorithm), **128-Core Active Hard-Utterance Mining**, and **Top-K SWA Checkpoint Soup**.

| Evaluation Suite (Pure-Rust INT8 `v1.0.0`, Streaming `4,8,16`) | Oracle A: `isosyll v5.0.0` WER / CER | Oracle B: `faster-whisper small.en` **Norm WER / CER** | `ΔWER_stream` (Stream vs Offline) | Dead Silence / Clipping | Status |
|---|---|---|---|---|---|
| **Extended `validation.clean` (100 utts / 40 speakers)** | **`3.443%`** / **`1.338%`** | **`3.972%`** / **`1.230%`** | — | **`0.0%` / `0.0%`** | **`v1_pass = TRUE`** |
| **Stratified `dev_panel` (50 utts / 40 speakers)** | **`3.860%`** / **`1.504%`** | **`4.211%`** / **`1.139%`** | **`-0.117%`** *(stream ≤ offline)* | **`0.0%` / `0.0%`** | All norm gates PASS |
| **25-Prompt `adversarial_panel`** *(currency, dates, decimals, acronyms)* | *(spoken words vs raw `$`)* | **`9.434%`** / **`2.805%`** | — | **`0.0%` / `0.0%`** | `$42.50`, `2026`, `99.5%`, `v1.0.0` @ `0.0%` |

### Stage 1 Neural Vocoder (`VOCOS_M_LA2` vs `VOCOS_S` Copy-Synthesis on `validation.clean`)

| Vocoder | Params | Lookahead | Step | Wideband PESQ (↑) | STOI (↑) | MCD dB (↓) | Mel L1 (↓) | `isosyll` ΔWER (↓) |
|---|---|---|---|---|---|---|---|---|
| `VOCOS_S` (baseline) | 1.6M | 0 ms | 72,000 | `2.722` | `0.9497` | `1.582 dB` | `0.5520` | **`0.000%`** |
| **`VOCOS_M_LA2` (v1.0.0)** | **7.54M** | **20 ms** | **10,000** | **`2.963`** | **`0.9564`** | **`1.221 dB`** | **`0.3958`** | **`0.000%`** |

---

## Training Loss & Dual-Oracle WER Plots

### Training Loss Convergence (Stage 1 Vocoder & Stage 3A → 3B Closed-Loop Acoustic)
![XSR v1.0.0 Training Loss Curves](docs/assets/training_loss_curves.svg)

### Dual-Oracle Streaming WER & `VOCOS_M_LA2` Quality Progression
![XSR v1.0.0 Dual-Oracle WER & Vocoder Progression](docs/assets/wer_and_vocoder_progression.svg)

---

## Exact Reverse Architecture

```text
Text (batch or incremental token stream)
  → [xsr-text]   Deterministic normalizer + 76,908-word MFA lexicon + compound/derivational/soft-C/G G2P (76 tokens)
  → [TextEnc]    Causal RoPE Conformer (chunk=8, INT8 PackedI8) + 2,338-Speaker Embedding
  → [VarAdaptor] Causal DurationPredictor + Error-Diffused Speed Control + Sub-Frame 4:1 Pack (100→25 Hz) + F0/VUV + Energy
  → [Acoustic]   Exact JSR Multirate (25 ↔ 12.5 Hz) RoPE Conformer (INT8 AVX2 / AVX-512 / NEON, adaptive 4→8→16)
  → [UpStem]     Exact inverse of CausalStem: 25 → 50 → 100 Hz Sub-Pixel + Causal DW-Conv + PostNet + InvCMVN
  → [XsrVocos]   VOCOS_M_LA2_COLA (100 Hz ConvNeXt, 20 ms lookahead → FP32 head → 512-pt 0-ULP IRFFT + 480w/160h periodic-Hann COLA)
  → 16 kHz PCM16 (CoreAudio 32-tap Polyphase Kaiser-Sinc >90 dB 48 kHz + DC blocker + soft limiter / PipeWire / WAV + xsr_latest.wav)
```

---

## Developer & Paper Reproduction Commands

```bash
# Run full verification suites (Python pytest + paper integrity + Rust workspace tests + clippy)
PYTHONPATH=python/xsr pytest python/xsr/tests -v
cargo fmt --all --check && cargo clippy --workspace --all-targets -- -D warnings && cargo test --workspace

# CLI synthesis, speed tuning & benchmarking
./target/release/xsr verify --model ~/.local/share/xsr/model
./target/release/xsr speak --model ~/.local/share/xsr/model --text "Hello from pure-Rust INT8 XSR!" --speed 1.20 --out hello.wav
./target/release/xsr bench --model ~/.local/share/xsr/model --chunk-schedule 4,8,16 --dual-stream

# Regenerate paper metrics, tables, README benchmark SVGs, and rebuild docs/xsr-whitepaper.pdf
python3 scripts/build_paper_data.py
./docs/paper/build.sh
```
