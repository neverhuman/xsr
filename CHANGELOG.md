# Changelog

All notable changes to **XSR** are documented in this file.

## [3.0.0] — 2026-12-07

### Major Breakthroughs
- **Lossless 48 kHz Studio Female Voice (`models/xsr-v3.0.0-jenny-48k`, `65.5 MB`)**: Trained on 26.52 hours (`20,521` utterances, `9,353,132` centered 100 Hz frames) of native uncompressed 48 kHz studio Jenny PCM aligned with MFA 3.3.8 (`99.985%` yield, `13,380` tagged studio breaths, `1,115` `<pt_yn_q>` clauses) and paired with a clean `199,888`-word MFA `english_us_arpa` + modern tech lexicon (`lexicon.tsv`).
- **`+0.99` to `+1.16` MOS Jump in Pure-Rust Speech Naturalness**:
  - Held-out `n=153` Jenny test set (Pure-Rust INT8 `L4'`): **`UTMOS22 = 4.080 ± 0.255`** (`max = 4.444`, vs `v2.0.0` `3.090` = **`+0.990 MOS`**).
  - Held-out `n=20` Jenny dev set: **`4.191 ± 0.200`** Pure-Rust INT8 (`4.247 ± 0.157` FP32 Multi-Node EMA Soup, within `0.11` of human lossless Jenny `L0 = 4.365`).
  - `Whisper-large-v3-turbo` WER (`n=153` Pure-Rust INT8): **`3.56%`** (median utterance WER **`0.00%`**).
  - `WavLM` neural speaker similarity vs Jenny `L0`: **`0.8386 ± 0.0567`** (`99.4%` of human self-similarity `0.8433`).
- **Faster & Lower-Power Than `v2.0.0` on 1 Apple Silicon Core**:
  - Apple M3 Ultra 1-core `xsr bench --threads 1`: **`45.1× RT`** (vs `v2.0.0` `44.2× RT`), **`TTFA = 9.94 ms`**, **`CPU p50 = 152.45 ms`** (`-4.4%`), **`Vocoder = 66.89 ms`** (**`-17.9%`**), **`energy onset = 79.94 ms`** (**`-29.5%`**), continuous 1× RT power **`~122 mW`** (`~122 mJ/s`).
  - **0-ULP Cross-ISA Bit-Exact Determinism**: Identical SHA-256 (`d605e03c1b99fb408bf867f04a35908b04676e72a0d80cfcdc8a695646841357`) across `x86_64 AVX2` and `aarch64 NEON` over a `32.43s` (`1,556,640`-sample) 48 kHz stress-test passage.

### Architecture & Pure-Rust Engine (`xsr.bundle/v3`)
- **3-Component Causal 48 kHz Vocoder (`NSF_VOCOS_48K_V3`, `d=256`, `4.39M` params, `17.55 MB` FP32)**:
  - Explicit harmonic (`0..16 kHz`, `683` bins), 80-band ERB continuous incoherent white noise (`0..24 kHz`), and sparse transient residual (`T`) synthesis (`-31.4%` head FLOPs vs `v2.0.0`).
  - **Single-FFT Dual Real-Signal Packing (`FFT(h + j·n)`)** and sparse 2-tap ERB table in Rust (`crates/xsr-audio/src/istft.rs`, `crates/xsr-engine/src/engine.rs`) with zero heap allocations.
  - Decoupled HNS v3 (`crates/xsr-audio/src/hns.rs`, `python/xsr/xsr/hns.py`): hard STE voicing gate (`g_v = clamp((vuv-0.15)/0.25, 0, 1)`), 4-band aperiodicity carrier modulation, and centered STFT alignment.
  - Eliminated all `v2.0.0` vocoder artifacts: `50Hz_comb` **`0.794 → 0.127`**, `100Hz_coh` **`17.35 → 7.00 dB`**, unvoiced `70–1000 Hz` leak **`-8.7 → -26.8 dB`**, `3–4 kHz` periodicity **`0.334`** (L0 `0.307`).
- **Studio Acoustic & Seeded OT-CFM Prosody (`XSR_V3_48K_STUDIO`, `41.22M` params, `45.76 MB` INT8)**:
  - 4-step Seeded OT-CFM `TokenDurationFlow` (raises inter-sentence `pause_cv` **`0.185 → 0.566`**, `0.853` on 4-sentence paragraphs) and 4-step Seeded OT-CFM `PackProsodyFlow` (28-dim with 4-band aperiodicity; breaks `v2`'s `93.8%` sawtooth ramp to `80.0%` dev / `88.9%` test and delivers **`+1.23 st`** Yes/No `?` vs `.` terminal rise).
  - Anti-checkerboard `CausalUpsamplingStem` (`repeat_interleave(2)` + causal DW-Conv) and 2-step Stochastic OT-CFM `FlowMelRefiner` (`σ=0.35`, zero extra Rust FLOPs).
  - CLI `--seed U32` and `--prosody-temp F32` controls on `xsr speak` and `xsr stream`.
- **Typed Semiotic Text Frontend v3 (`crates/xsr-text`, `python/xsr/xsr/g2p.py`)**:
  - Unified 89-token `v3` vocabulary (`V3_VOCAB_SIZE = 89`, preserving `v1`/`v2` IDs `0..77`) with `<b_comma>`, `<b_semi>`, `<b_ellipsis>`, `<b_paragraph>`, `<breath>`, and clause-type prefixes (`<pt_decl>`, `<pt_yn_q>`, `<pt_wh_q>`, `<pt_excl>`, `<pt_cont>`, `<pt_unk>`).
  - Context-aware post-number units (`50 ms → MILLISECONDS`, `48 kHz`, `128 mW`, `-3.5°C`), times (`3:45 PM`, `12:05 AM`), semver deduplication, modern tech lexicon, heteronym disambiguation, pre-vocalic `THE`, UTF-8 safe streaming clause splitter, and hard `"No Vowel, No Word"` invariant (**`500/500 = 100.00%`** on `scripts/eval_semiotic_500.py`).
- **Broadcast Mastering DSP Hygiene (`crates/xsr-audio/src/post.rs`)**:
  - Full 240-sample (`5 ms`) lookahead ramp in `TruePeakLimiter4x` + `gr_duty_pct()` telemetry; calibrated to `-16.02 LUFS`, `-1.73 dBTP`, `-104.08 dBFS <30 Hz`.
- **Full Backward Compatibility**: `xsr.bundle/v2` (`models/xsr-v2.0.0-cori-48k`) and `xsr.bundle/v1` remain 100% supported and verified.

### Differentiable Training Objective (`SuperAuthenticSpeechLoss v3`) & Multi-Node Training
- **3-Route Differentiable Objective (`python/xsr/xsr/super_authentic_loss.py`)**:
  - **Route A (`L_aligned`)**: True-Hz F0 contract (`assert_f0_hz_contract`), `45×` 6-scale auditory `MultiScaleMelLoss` + 6-scale linear MR-STFT, exact STFT OLA consistency, shift-invariant IF + 2nd-order GD curvature phase, symmetric two-sided multi-band periodicity & log-HIR, differentiable 50 Hz / 100 Hz hop-coherence, 3-component separation hygiene, `TriDiscriminatorV3` (48 kHz MPD + Complex STFT-D + Sub-Band CQT-D), and frozen `microsoft/wavlm-base-plus` feature matching.
  - **Route B (`L_free`)**: Undetached closed-loop `forward_closed_loop` (STE Soft-LR + `PackProsodyFlow`), 4× boundary/terminal-weighted OT-CFM, multi-scale F0 contour (`DCT + Δ/Δ²`), Takamichi Modulation Spectrum (`L_MS`), 2D `(Mel, ΔMel)` PatchGAN, whole-utterance `Prosody-D`, and free-running `WavLM` `SLM-Adv`.
  - **Route C (`L_consistency`)**: `MCR-TTS` full-context → elastic streaming distillation (`{8, 16, 32, full}`) + 25 Hz pack-seam continuity.
- **Multi-Node Acceleration & DiLoCo EMA Souping**: Vectorized HNS, RAM feature preloading, `BucketBatchSampler`, MPS `bfloat16` autocast, and heterogeneous RTX 4090 CUDA + Apple M3 Ultra MPS Stage 3 souping (`scripts/soup_v3_checkpoints.py`).
- **Fail-Closed `XSR-HSI v2` Evaluation Suite (`python/xsr/xsr/hsi_v2.py`, `scripts/eval_oracle_ladder.py`)**.

---

## [2.0.0] — 2026-12-07
- Native 48 kHz single-speaker female studio voice (`models/xsr-v2.0.0-cori-48k`, `63.3 MB`, Cori Hi-Fi TTS `spk=92`).
- Hybrid INT8 acoustic + pure-FP32 `NSF_VOCOS_48K_FAST` with 48-harmonic Chebyshev HNS, 2-step causal `FlowMelRefiner`, `6×16` AVX2 / `4×16` NEON register-blocked GEMM, Tier-0 broadcast DSP, and `HolisticHumanSpeechLoss` (`XSR-HSI / HSL v1`: `HSL 2.674 → 0.275`, `UTMOS 3.090`).

## [1.1.0] — 2026-12-04
- Initial Pure-Rust 16 kHz dual-streaming INT8 TTS engine (`77.4× RT`, `2.80 ms` compute TTFA, `81 MB` RAM, `~58 mW`, `0-ULP` AVX2 ↔ NEON, `2.48%` clean WER).
