# XSR — Ultra-Fast Pure-Rust INT8 Dual-Streaming TTS

**Exact Architectural Reverse of [JSR / Isosyll](https://github.com/neverhuman/jsr) ASR**

XSR inverts every stage of JSR's pure-Rust CPU speech recognizer into a single-pass, dual-streaming, bit-exact INT8 Text-to-Speech engine with **zero Python, PyTorch, ONNX Runtime, or external BLAS dependencies** at inference time — running at **66.7× real-time (`7.75 ms` TTFA)** on a single Apple Silicon core with a colorful interactive CoreAudio/PipeWire terminal UI (`xsr tui`).

---

## Try It on Your Local Mac (3 Commands)

Pre-compiled **macOS Apple Silicon (`aarch64-apple-darwin`)** and **Linux (`x86_64`)** binaries plus the verified **47 MB `v1.0.0` INT8 model bundle** (2,338 LibriSpeech speakers + 76,908-word lexicon) are published on [GitHub Releases (`v1.0.0`)](https://github.com/neverhuman/xsr/releases/tag/v1.0.0):

```bash
git clone https://github.com/neverhuman/xsr && cd xsr
cargo build --release -p xsr-cli          # or pass --with-bin below to download pre-built macOS ARM64 binary
./ops/personal/install-release.sh         # downloads & SHA-256 verifies v1.0.0 INT8 bundle -> ~/.local/share/xsr/model
./ops/personal/launch-speak.sh            # launches colorful pure-Rust TUI with real-time CoreAudio playback
```

### Interactive TUI Controls (`xsr tui`)
- **`Enter`**: Synthesize & stream audio immediately (with live **Live Phonemes**, waveform oscillogram, RTF, and TTFA dashboard)
- **`Ctrl+L`**: Toggle true incremental **Live-Type** dual-streaming (`XsrStream::push_text` speaks as you type)
- **`Tab` / `Shift+Tab`**: Cycle multi-speaker voices (`0..2337`)
- **`F2`**: Cycle 5 color themes (`Cyberpunk`, `Nord`, `Solarized`, `Amber`, `Mono`)
- **`F3`**: Cycle chunk schedules (`4,8,16` adaptive streaming vs `0` offline)
- **`F4`**: Save last utterance WAV (`~/Downloads` or `/tmp`)
- **`F5`–`F8`**: Instant demo prompts | **`F9` / `F10`**: Speaking speed (`0.70×–1.50×`) | **`Esc`**: Stop | **`Ctrl+Q`**: Quit

---

## Final v1.0.0 Dual-Oracle Speech Quality & WER

Trained end-to-end across **960h LibriSpeech** (`2,338` speakers) with **Closed-Loop `XSR ⇄ JSR` RNN-T `TTS-MWER`** (differentiable STE `Soft-LR` → gradient-checkpointed `XsrVocos` → anti-gaming noise → frozen JSR `D2_S_960h` RNN-T + CTC + 3-layer Speech LPIPS), **Stage 3B Exact Per-Row INT8 QAT** (matching Rust `xsr-kernels` bit-for-algorithm), **128-Core Active Hard-Utterance Mining**, and **Top-K SWA Checkpoint Soup**.

All scores below are measured directly on the **released pure-Rust INT8 `v1.0.0` bundle** (`xsr-s-mr-v1.0.0-int8-bundle.tar.gz`) in **adaptive streaming mode (`4,8,16`)** across **40 unseen speakers** and multiple voices (`0/1/2`), scored by **two independent ASR oracles**: Oracle A ([`isosyll v5.0.0`](https://github.com/neverhuman/jsr)) and Oracle B (`faster-whisper small.en`, both raw and ASR-normalized for spoken digits/currency):

| Evaluation Suite (Pure-Rust INT8 `v1.0.0`, Streaming `4,8,16`) | Oracle A: `isosyll v5.0.0` WER / CER | Oracle B: `faster-whisper` Raw WER | Oracle B: `faster-whisper` **Norm WER / CER** | Norm Oracle Gap | `ΔWER_stream` (Stream vs Offline) | Dead Silence / Clipping | Status |
|---|---|---|---|---|---|---|---|
| **Extended `validation.clean` (100 utts / 40 speakers)** | **`3.443%`** / **`1.338%`** | **`4.502%`** | **`3.972%`** / **`1.230%`** | **`0.530%`** | — | **`0.0%` / `0.0%`** | **`v1_pass = TRUE`** |
| **Stratified `dev_panel` (50 utts / 40 speakers)** | **`3.860%`** / **`1.504%`** | `5.263%` | **`4.211%`** / **`1.139%`** | **`0.351%`** | **`-0.117%`** *(stream ≤ offline)* | **`0.0%` / `0.0%`** | All norm gates PASS |
| **25-Prompt `adversarial_panel`** *(currency, dates, decimals, acronyms, compounds)* | *(spoken words vs raw `$`)* | `17.054%` | **`9.434%`** / **`2.805%`** | — | — | **`0.0%` / `0.0%`** | `$42.50`, `2026`, `99.5%`, `v1.0.0` @ `0.0%` Whisper WER |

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

## Pure-Rust Single-Core INT8 Speed & 0-ULP Cross-ISA Determinism

Benchmarked with `xsr bench --threads 1 --chunk-schedule 4,8,16` on the **released `v1.0.0` INT8 bundle** (`XSR_S_MR + VOCOS_M_LA2`, 55.1 MB uncompressed / 47 MB `.tar.gz`):

| Hardware (1 CPU Core, Pure-Rust INT8) | SIMD Kernel | Throughput (RTF) | Time-to-First-Audio (TTFA) | Breakdown (`7.58 s` audio) | Cross-ISA Parity |
|---|---|---|---|---|---|
| **Apple M3 Ultra (macOS ARM64)** | NEON `sdot` | **`66.7×` Real-Time** | **`7.75 ms`** | text `5.6 ms` + ac `51.8 ms` + voc `52.4 ms` + istft `3.8 ms` | **5/5 WAVs 0-ULP SHA-256 identical** |
| **AMD Zen 2 (Linux x86-64)** | AVX2 + FMA | **`25.5×` Real-Time** | **`21.20 ms`** | text `13.2 ms` + ac `152.5 ms` + voc `123.6 ms` + istft `11.4 ms` | **5/5 WAVs 0-ULP SHA-256 identical** |

---

## Exact Reverse Architecture

```text
Text (batch or incremental token stream)
  → [xsr-text]   Deterministic normalizer + 76,908-word MFA lexicon + compound/derivational/soft-C/G G2P (76 tokens)
  → [TextEnc]    Causal RoPE Conformer (chunk=8, INT8 PackedI8) + 2,338-Speaker Embedding
  → [VarAdaptor] Causal DurationPredictor + Sub-Frame 4:1 Pack (100 Hz → 25 Hz) + Pitch (F0/VUV) + Energy
  → [Acoustic]   Exact JSR Multirate (25 ↔ 12.5 Hz) RoPE Conformer (INT8 AVX2 / AVX-512 / NEON, adaptive 4→8→16)
  → [UpStem]     Exact inverse of CausalStem: 25 → 50 → 100 Hz Sub-Pixel + Causal DW-Conv + PostNet + InvCMVN
  → [XsrVocos]   VOCOS_M_LA2 (100 Hz ConvNeXt, 20 ms lookahead → 257 complex STFT → 512-pt 0-ULP IRFFT + 400w/160h OLA)
  → 16 kHz PCM16 (CoreAudio Catmull-Rom 48 kHz / PipeWire / WAV)
```

---

## Developer Commands

```bash
# Run full verification suites (30/30 Python pytest + 7/7 Rust workspace tests + clippy)
PYTHONPATH=python/xsr pytest python/xsr/tests -v
cargo fmt --all --check && cargo clippy --workspace --all-targets -- -D warnings && cargo test --workspace

# CLI synthesis & benchmarking
./target/release/xsr verify --model ~/.local/share/xsr/model
./target/release/xsr speak --model ~/.local/share/xsr/model --text "Hello from pure-Rust INT8 XSR!" --out hello.wav
./target/release/xsr bench --model ~/.local/share/xsr/model --threads 1 --chunk-schedule 4,8,16

# Regenerate README loss & WER SVG plots from training logs
python3 scripts/generate_readme_plots.py
```
