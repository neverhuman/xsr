# XSR v4.0.0 — The Living Human Voice Release (Pure-Rust 48 kHz Studio TTS)

**Exact Architectural Reverse of [JSR / Isosyll](https://github.com/neverhuman/jsr) ASR — Living-Voice Studio Fidelity (`4.14–4.23` UTMOS22, `0.00` INT8 Tax), `48.8×` Real-Time & `~113 mW` on One CPU Core**

> **Technical White Paper:** [**`docs/xsr-whitepaper.pdf`**](docs/xsr-whitepaper.pdf) (14 pages, vector DOPE v3) — *XSR v4.0: Living Human Speech at 48 kHz in Pure Rust at 48.8× Real Time* (4-Component Glottal Synthesis, 8-Pillar `LivingVoiceLoss v4`, Hybrid Mixed-Precision QAT, 4-Round Iterative Heterogeneous DiLoCo, `XSR-HSI v4` 18-axis forensics, neural `UTMOS22`, neutral `whisper-large-v3-turbo` WER, and 1-core energy comparisons). See also [**`CHANGELOG.md`**](CHANGELOG.md) and [**GitHub Release `v4.0.0`**](https://github.com/neverhuman/xsr/releases/tag/v4.0.0).

**XSR v4.0.0** delivers **living-voice lossless 48 kHz studio female speech** (**Jenny — 26.52 h native uncompressed 48 kHz PCM, MFA 3.4.5 aligned**) in **100% Pure Rust** with **zero Python, PyTorch, ONNX Runtime, or external BLAS dependencies** at inference time — running **`+8.2%` to `+11.5%` faster than `v3.0.0`** at **`48.8×` real-time (`11.89 ms` TTFA, `71.9 ms` energy onset, `-40%` faster vocoder, `2.05%` active core duty, `~113 mW` continuous 1× RT power)** on a single Apple M3 Ultra core, while shrinking bundle size by **`-10.1 MB`** (`62.3 MB` total including a `218 KB` Pure-Rust neural OOV G2P!) and producing **0-ULP SHA-256 bit-identical 48 kHz WAV waveforms** (`1a12a2a64beb50a5...`) between ARM64 NEON and x86-64 AVX2.

Verified `.safetensors` weights for our flagship single-speaker studio female voice (**Jenny**, **`62.3 MB`** total: `48.88 MB` Mixed-Precision INT8 acoustic + `7.85 MB` Hybrid Trunk-INT8 4-component vocoder + `5.37 MB` `199,908`-entry audited `v4` lexicon + `218 KB` Neural Conv+BiGRU CTC OOV G2P) are committed directly in-repo under [`models/xsr-v4.0.0-jenny-48k/`](models/xsr-v4.0.0-jenny-48k/) and published as standalone downloads on [**GitHub Release `v4.0.0`**](https://github.com/neverhuman/xsr/releases/tag/v4.0.0) (alongside 100% backward-compatible [`models/xsr-v3.0.0-jenny-48k/`](models/xsr-v3.0.0-jenny-48k/) and [`models/xsr-v2.0.0-cori-48k/`](models/xsr-v2.0.0-cori-48k/)).

---

## Try XSR v4.0.0 Locally (3 Commands)

```bash
git clone https://github.com/neverhuman/xsr && cd xsr
cargo build --release -p xsr-cli
./target/release/xsr stream --model models/xsr-v4.0.0-jenny-48k --voice jenny --seed 42 \
  --text "Welcome to XSR version 4.0.0 — living human studio speech at 48.8 times real time on one CPU core!" \
  -o xsr_v4.wav
```

- **Verify SafeTensor Integrity:** `./target/release/xsr verify --model models/xsr-v4.0.0-jenny-48k`
- **Deterministic Seed & Take-to-Take Variety:** `--seed 42 --prosody-temp 0.80` (`speak` & `stream`, `--stdin == --text` 0-ULP bit-exact!)
- **Full Backward Compatibility:** `v4.0.0` loads `xsr.bundle/v4` (`models/xsr-v4.0.0-jenny-48k`), `xsr.bundle/v3` (`models/xsr-v3.0.0-jenny-48k`), `xsr.bundle/v2` (`models/xsr-v2.0.0-cori-48k`), and `xsr.bundle/v1` seamlessly.

---

## SafeTensors Model Weights, Checksums & Direct Download

All `.safetensors` weights are committed directly on `main` under [`models/xsr-v4.0.0-jenny-48k/`](models/xsr-v4.0.0-jenny-48k/) and attached to [**GitHub Release `v4.0.0`**](https://github.com/neverhuman/xsr/releases/tag/v4.0.0) both individually and as a single archive (`xsr-v4.0.0-jenny-48k.tar.gz`) with `SHA256SUMS.txt`:

| File | Precision / Format | Size | SHA-256 (`MANIFEST.json`) |
| :--- | :--- | ---: | :--- |
| [`acoustic.int8.safetensors`](models/xsr-v4.0.0-jenny-48k/acoustic.int8.safetensors) | Mixed-Precision Per-Row INT8 (`41.7M` params) | `48.88 MB` (`48,875,439 B`) | `d52950967fce54b5...9123f3` |
| [`vocos.int8.safetensors`](models/xsr-v4.0.0-jenny-48k/vocos.int8.safetensors) | Hybrid Trunk-INT8 + FP32 Heads (`4.49M` params) | `7.85 MB` (`7,850,369 B`) | `81ecf00404ba6fad...bc08c3` |
| [`oov_g2p.safetensors`](models/xsr-v4.0.0-jenny-48k/oov_g2p.safetensors) | FP32 Conv+BiGRU CTC Neural OOV G2P (`75K` params) | `218 KB` (`217,814 B`) | `dd8cab3f781858ff...5db0c` |
| [`lexicon.tsv`](models/xsr-v4.0.0-jenny-48k/lexicon.tsv) | UTF-8 Audited `v4` ARPAbet Lexicon (`199,908` entries) | `5.37 MB` (`5,367,611 B`) | `4adc19cd93cc784a...35c65` |
| [`arch.json`](models/xsr-v4.0.0-jenny-48k/arch.json) / [`provenance.json`](models/xsr-v4.0.0-jenny-48k/provenance.json) / [`MANIFEST.json`](models/xsr-v4.0.0-jenny-48k/MANIFEST.json) | `xsr.bundle/v4` Config, Provenance & Integrity Manifest | `5.9 KB` | Verified by `xsr verify` |
| [`hsi_v4_receipt.json`](models/xsr-v4.0.0-jenny-48k/hsi_v4_receipt.json) | Pinned `xsr.hsi/v4` Empirical Evaluation Receipt | `2.1 KB` | Shipped `L4'` Rust receipt |

```bash
# Optional: download the standalone SafeTensors model bundle directly from GitHub Release v4.0.0
gh release download v4.0.0 -R neverhuman/xsr -p "xsr-v4.0.0-jenny-48k.tar.gz" -p "SHA256SUMS.txt"
sha256sum -c --ignore-missing SHA256SUMS.txt
tar -xzf xsr-v4.0.0-jenny-48k.tar.gz
```

---

## Longitudinal Speech Quality & Forensic Progression (`v1.1.0 → v2.0.0 → v3.0.0 → v4.0.0 → Human L0`)

Every `v4.0.0` metric below is measured on the **real shipped Pure-Rust Hybrid INT8 bundle** ([`models/xsr-v4.0.0-jenny-48k/hsi_v4_receipt.json`](models/xsr-v4.0.0-jenny-48k/hsi_v4_receipt.json)) across `153` held-out Jenny test utterances, `20` held-out dev utterances, `30` contiguous 4-sentence paragraphs, and our `1,000`-case exact Python ↔ Rust semiotic suite ([`tests/semiotic_1000.json`](tests/semiotic_1000.json)):

| Metric | `v1.1.0` (`16 kHz`) | `v2.0.0` (`48 kHz` Cori) | `v3.0.0` Shipped (Pure-Rust INT8) | **`v4.0.0` Shipped `L4'` (Pure-Rust Hybrid INT8)** | Human `L0` (Jenny `48 kHz`) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Held-Out `test-153` `UTMOS22` (1–5 ↑)** | `3.450` | `3.090` | `4.080` | **`4.142`** *(+0.062 vs v3, +1.052 vs v2!)* | `4.365` |
| **Held-Out `dev-20` `UTMOS22` (1–5 ↑)** | — | — | `4.191` *(min `3.677`)* | **`4.231`** *(+0.040 vs v3; min `3.892` = **+0.215 floor**!)* | `4.354` |
| **Hybrid INT8 Quantization Tax (MOS ↓)** | — | — | `+0.056` *(FP32 `4.247` → INT8 `4.191`)* | **`-0.0057`** *(Hybrid INT8 **beats** FP32!)* | `0.000` |
| **`Whisper-large-v3-turbo` WER (`test-153` ↓)** | `2.48%` | `2.67%` | `3.56%` | **`3.515%`** *(cleaner than v3!)* | `0.88%` |
| **Glottal LF Phase Coherence `R` (↑)** | — | — | `0.3377` | **`0.4049`** *(**97.0% of Human L0**, +19.9% vs v3!)* | `0.4173` |
| **Pause `100 Hz` Grid Coherence (480-samp dB ↓)** | — | — | `6.31 dB` | **`4.17 dB`** *(**-2.14 dB** cleaner pauses!)* | `0.00 dB` |
| **Voiced Crest Factor (match L0)** | — | — | `2.807` | **`2.776`** *(within **0.8%** of Human L0!)* | `2.754` |
| **Unvoiced `70–1000 Hz` Harmonic Leak (dB ↓)** | — | `-8.7 dB` | `-26.8 dB` | **`-28.31 dB`** *(**-1.51 dB** cleaner!)* | `-26.03 dB` |
| **Expressive Pitch Range `F0 IQR` (st, match L0)** | — | — | `2.78 st` | **`3.29 st`** *(**96.4% of Human L0**, +18.5% vs v3!)* | `3.41 st` |
| **Cross-Seed Take Variety `r` (≤ 0.75)** | — | — | `~0.92` *(near-det)* | **`0.613`** *(genuine ClausePlan variation!)* | — |
| **Octave Jumps / Plosive Pre-Echo** | — | — | `0.0` | **`0.0` / `-19.04 dB`** *(8.56 ms rise)* | `0.0` |
| **Semiotic & G2P Exact Parity (Python ↔ Rust)** | — | — | `500 / 500` | **`1,000 / 1,000 (100.00%)`** *+ 218 KB Neural OOV G2P* | — |
| **Bundle Size on Disk (MB ↓)** | `39 MB` | `63.3 MB` | `72.4 MB` *(w/ lex)* | **`62.3 MB`** *(**-10.1 MB** smaller w/ Hybrid Vocos INT8!)* | — |
| **Apple M3 Ultra 1-Core Speed / Power (↑ / ↓)** | `77.4×` *(16k)* | `44.2× / 128 mW` | `45.1× / 122 mW` | **`48.8× RT / ~113 mW`** *(**-40% vocoder ms**!)* | — |
| **Cross-ISA & `--stdin == --text` Determinism** | `0-ULP` | `0-ULP` | `0-ULP` | **`0-ULP` SHA-256** *(`AVX2 ↔ NEON` & `--stdin == --text`)* | — |

![XSR v4.0.0 Perceptual Naturalness & WER Progression](docs/plots/v4/v4_utmos_progression.png)

![XSR v4.0.0 4-Component Vocoder Forensic Physics Breakthroughs](docs/plots/v4/v4_forensic_physics.png)

![XSR v4.0.0 Hybrid QAT, Worst-Case Quality Floor, and Take-to-Take Variety](docs/plots/v4/v4_prosody_expressive.png)

---

## Training-Only 8-Pillar `LivingVoiceLoss v4`, `xsr.hvo4` & 4-Round Iterative Heterogeneous DiLoCo

A centerpiece of `v4.0.0` is our fully differentiable, training-only **8-pillar `LivingVoiceLoss v4` (`LVL-v4`)** ([`python/xsr/xsr/living_voice_loss_v4.py`](python/xsr/xsr/living_voice_loss_v4.py) & standalone [`python/xsr/xsr/hvo4/`](python/xsr/xsr/hvo4/) objective, critics, reference bank, and split-half dead-zone `dHND`) paired with **4-Round Iterative Heterogeneous DiLoCo with Outer Nesterov Momentum** ([`scripts/diloco_outer_step.py`](scripts/diloco_outer_step.py)) across an NVIDIA RTX 4090 (`xbabe1`), RTX 3090 (`xbabe3`), and Apple M3 Ultra MPS (`xbabe4`):

![LivingVoiceLoss v4 8-Pillar Architecture](docs/plots/v4/v4_living_voice_loss.png)

![4-Round Iterative Heterogeneous DiLoCo Convergence & Outer Nesterov Lift](docs/plots/v4/v4_diloco_convergence.png)

### Key Breakthroughs in `v4.0.0`
1. **4-Component Causal Glottal-Modulated 48 kHz Vocoder (`NSF_VOCOS_48K_V4`, `4.49M` params, `7.85 MB` Hybrid Trunk-INT8):**
   - **Harmonic Valley Breakthrough:** Replaced the clamped `exp(r_m - 1.5)/r_m` filter (which had a `-13 dB` inter-formant floor) with `exp(0.5 * (r_m - 1.0)).clamp(-4.0, 2.2)` in both Python (`vocos.py`) and Rust (`istft.rs`), unlocking deep inter-formant valleys and `+33.8 dB` spectral dynamic range with zero division.
   - **4 Physically Decoupled Components:** `768`-bin (`0–18 kHz`) LF-glottal-modulated harmonics + `96`-band hybrid ERB continuous incoherent white noise (`0–24 kHz`) + phase-aligned sub-frame transient burst (`burst_head`) + glottal open-quotient modulator (`glottal_mod_head`). Lifts Glottal Phase Coherence `R` from `0.338 → 0.405` (`97.0%` of human Jenny `0.417`) and cuts 480-sample pause grid coherence by `-2.14 dB`.
   - **Hybrid Vocos Trunk-INT8 + FP32 Sensitive Heads:** Quantizes only the 17 ConvNeXt trunk `pw1`/`pw2`/`in_conv` layers to INT8 while keeping `head`, `exc_in`, `exc_mid`, `burst_head`, and `glottal_mod_head` strictly FP32 — cutting vocoder size **`17.94 → 7.85 MB` (`-10.1 MB`)** and runtime **`-40%`** with **`-0.0057 MOS`** (zero!) quantization tax under `--qat-vocos`.
2. **Hierarchical Clause-Aware Acoustic Model (`XSR_V4_48K_STUDIO`, `41.7M` params, `48.88 MB` Mixed-Precision INT8):**
   - **Clause-Lookahead `BidirClauseEncoder` + 9-dim `ClausePlanFlow`:** Plans macro clause pitch, range, slope, cadence, and energy before speaking (`0.613` cross-seed F0 correlation for genuine take-to-take variation).
   - **Hierarchical Macro/Micro Flow Temperature Split:** Samples `ClausePlanFlow` at full `1.0 × temp` for expressive sentence-level delivery while running micro `TokenDurationFlow` & `PackProsodyFlow` at `0.40 × temp` (`v4_textplan` only, 0-ULP preserved for `v1`/`v2`/`v3`), eliminating worst-case outlier drops (`dev-20` min `3.677 → 3.892`, `+0.215 MOS` floor).
   - **Anchored 2-Step Shortcut+FiLM `FlowMelRefiner` (`σ = 0.08`):** Adds positive refinement over `mel_pre_norm` in 2 causal Euler steps conditioned on 7-dim 100 Hz `(log_f0_z, Δlog_f0_z, vuv, ap_4band)`.
3. **1,000/1,000 Semiotic Frontend v4 + 218 KB Pure-Rust Neural OOV G2P (`oov_g2p.safetensors`):**
   - Unified `96`-token `v4` TextPlan (`<b_colon>`, `<quote_open>`, `<quote_close>`, `<emph>`, `<contrast>`, `<list_item>`, `<breath_soft>`) backed by a `199,908`-entry audited lexicon with exact Python ↔ Rust parity (`1,000/1,000 = 100.00%`) plus a 75K-param (`218 KB`) Conv+BiGRU CTC neural OOV G2P running in `<0.04 ms/word` in Pure Rust.
4. **True 4-Round Iterative Heterogeneous DiLoCo with Outer Nesterov Momentum (`scripts/diloco_outer_step.py`):**
   - Synchronized `23,000` combined Stage 3 E2E + Hybrid Mixed-Precision QAT steps across RTX 4090 + RTX 3090 + Apple M3 Ultra MPS over 4 rounds (`pseudo_grad_l2` converged smoothly `12.88 → 8.02 → 6.95 → 4.15` acoustic and `4.04 → 2.21 → 1.93 → 1.06` vocoder). `float64` Outer Nesterov (`outer_lr = 0.50`, `μ = 0.70`) lifted `dev-20` UTMOS22 by `+0.043 MOS` over plain multi-node averaging (`4.189 → 4.232`).

**Crucial Guarantee:** 100% of `LivingVoiceLoss v4`, `xsr.hvo4`, `TriDiscriminatorV4`, `JsrWaveformCriticV4`, `FrozenWavLMCritic`, `SplitHalfDeadZoneDHND`, `MelDeltaPatchGAN`, and `Prosody-D` **vanish completely after training** — adding **0 FLOPs and 0 bytes** to Pure-Rust inference!

---

## Speed, Memory, and Ultra-Low Power Consumption (`v4.0.0` Is *Faster* and *Smaller* Than `v3.0.0`!)

![XSR v4.0.0 Speed, Naturalness, and Ultra-Low Power Pareto Frontier](docs/plots/v4/v4_speed_power_pareto.png)

| System | Hardware / Runtime | Sample Rate | Compute TTFA | Throughput (`1-core`) | Active Core Duty (`1× RT`) | Bundle / Peak RAM | Continuous `1× RT` Power | Energy / Audio-Sec | Est. `70 Wh` Laptop Battery |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **XSR v4.0.0 (Jenny 48k)** | **1c Apple M3 Ultra (Pure Rust Hybrid INT8)** | **`48 kHz`**\* | **`11.89 ms`** | **`48.8× RT`** | **`2.05%`** | **`62.3 MB` / `~98 MB`** | **`~113 mW`** | **`~113 mJ/s`** | **`~619 hrs`** |
| **XSR v3.0.0 (Jenny 48k)** | 1c Apple M3 Ultra (Pure Rust Hybrid INT8/FP32) | `48 kHz`\* | `9.94 ms` | `45.1× RT` | `2.22%` | `72.4 MB` / `~108 MB` | `~122 mW` | `~122 mJ/s` | `~574 hrs` |
| **XSR v2.0.0 (Cori 48k)** | 1c Apple M3 Ultra (Pure Rust Hybrid INT8/FP32) | `48 kHz`\* | `8.39 ms` | `44.2× RT` | `2.26%` | `63.3 MB` / `103 MB` | `~128 mW` | `~128 mJ/s` | `~547 hrs` |
| **XSR v1.1.0 (16k)** | 1c Apple M4 Max (Pure Rust INT8) | `16 kHz` | `2.80 ms` | `77.4× RT` | `1.29%` | `39 MB` / `81 MB` | `~58 mW` | `~58 mJ/s` | `~1,200 hrs` |
| Gradium Phonon 31M | 1c Apple M4 Max (Q8 GGUF) | `24 kHz` | `6.97 ms` | `35.9× RT` | `2.79%` | `1,035 MB` *(10.6×)* | `~125 mW` | `~125 mJ/s` | `~558 hrs` |
| Piper VITS (`lessac-med`) | 1c Apple M4 Max (ONNX Runtime) | `22 kHz` | `292.9 ms` | `18.4× RT` | `5.43%` | `576 MB` *(5.9×)* | `~245 mW` | `~245 mJ/s` | `~286 hrs` |
| Kokoro-82M (INT8 ONNX) | 1c Apple M4 Max (ONNX Runtime) | `24 kHz` | `1,255.3 ms` | `4.7× RT` | `21.28%` | `750 MB` *(7.7×)* | **`~957 mW`** *(8.5×)* | **`~957 mJ/s`** | `~73 hrs` |
| Kokoro-82M (FP32 CUDA) | NVIDIA RTX 4090 GPU | `24 kHz` | `99.2 ms` | `67.1× RT` | `1.49%` GPU | `3,399 MB` *(35×)* | **`~2.83 W`** *(25×)* | **`~2,832 mJ/s`** | — *(desktop GPU)* |
| Qwen3-TTS 0.6B (8-bit) | Apple M4 Max Metal GPU (`mlx`) | `24 kHz` | `72.1 ms` | `4.4× RT` | `22.73%` GPU | `1,300 MB` *(13×)* | **`~6.36 W`** *(56×)* | **`~6,364 mJ/s`** | `~11 hrs` |

*\*Native 48 kHz output matches macOS CoreAudio's native hardware rate (`48 kHz → 48 kHz`), eliminating runtime polyphase resampling CPU & power overhead. Back-to-back 15-iteration `xsr bench` on Apple M3 Ultra confirmed `v4.0.0` runs **`+11.5%` faster overall** (`-40.0%` vocoder time: `46.76 ms` vs `v3.0.0` `77.90 ms`) and reaches **`48.8× RT`** idle (`11.89 ms` TTFA, `71.9 ms` energy onset).*

---

## Pure-Rust v4.0.0 Dual-Streaming Architecture

```text
Text (batch, --stdin, or UTF-8 safe incremental stream: currencies, ordinals, ratios, alphanum IDs, quotes, lists)
  → [xsr-text v4]    1,000/1,000 Semiotic Normalizer + 199,908-Entry Lexicon + 218 KB Neural OOV G2P + 96-token TextPlan
  → [TextEnc+Clause] Causal Elastic-Chunk RoPE Conformer (INT8) → BidirClauseEncoder → 9-dim ClausePlanFlow (1.0× temp)
  → [Dur & Prosody]  4-Step OT-CFM TokenDurationFlow + Variance-Whitened 28-dim PackProsodyFlow (0.40× micro temp)
  → [Acoustic]       Multirate (25 ↔ 12.5 Hz) RoPE Conformer (INT8 AVX2/NEON) → Anti-Checkerboard CausalUpsamplingStem
  → [FlowRefiner]    2-Step Anchored Shortcut + 7-dim Acoustic FiLM FlowMelRefiner (128-bin 48 kHz Mel, σ=0.08)
  → [HNS v4 + Vocos] 4-Component Glottal-Modulated NSF_VOCOS_48K_V4 (768-bin Harm + 96-ERB Noise + Burst + GlottalMod)
                     Hybrid Trunk-INT8 (7.85 MB, -40% voc time) + Strictly FP32 Head/Exc/Burst/Glottal (0.000 MOS tax!)
  → [iSTFT + DSP]    2048-pt 0-ULP IRFFT (1920w/480h COLA) → 68 Hz HPF → +2.20 dB (-16.0 LUFS) → 4× -1.5 dBTP Limiter → TPDF
  → 48 kHz PCM16     0-ULP SHA-256 Bit-Identical across ARM64 NEON & x86-64 AVX2 (zero CoreAudio resampling!)
```

---

## Developer & Verification Commands

```bash
# Run full Pure-Rust test suite (23/23 tests, 0 warnings)
cargo test --workspace

# Verify v4.0.0 and backward-compatible v3.0.0 / v2.0.0 SafeTensor bundles
./target/release/xsr verify --model models/xsr-v4.0.0-jenny-48k
./target/release/xsr verify --model models/xsr-v3.0.0-jenny-48k
./target/release/xsr verify --model models/xsr-v2.0.0-cori-48k

# Run 1,000-case Python <-> Rust exact Semiotic & G2P parity suite (1000/1000 = 100%)
PYTHONPATH=python/xsr python3 scripts/eval_semiotic_1000.py

# Run complete XSR-HSI v4 evaluation receipt
PYTHONPATH=python/xsr python3 scripts/eval_v4_hsi.py \
  --xsr-bin ./target/release/xsr --model models/xsr-v4.0.0-jenny-48k --out-dir /tmp/hsi_v4

# Benchmark 1-core throughput & TTFA
./target/release/xsr bench --model models/xsr-v4.0.0-jenny-48k --iters 15

# Rebuild DOPE v3 Technical White Paper (docs/xsr-whitepaper.pdf)
./docs/paper/build.sh
```

---

## Citation

```bibtex
@misc{taylor2026xsrv4,
  author       = {Taylor, Jepson and Butler, Ricky Ray and Morrow, Jordan and Alexander, Alton and Hildebrandt, Jordan and Jirongo, Besterlyne},
  title        = {{XSR v4.0}: Living Human Speech at 48\,{kHz} in Pure Rust at 48.8$\times$ Real Time},
  year         = {2026},
  howpublished = {NEVERHUMAN Research Technical Report, \url{https://github.com/neverhuman/xsr}}
}
```
