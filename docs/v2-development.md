# XSR v2.0.0 — Studio 48 kHz Architecture, Training & `XSR-HSI / HSL v1` Guide

XSR **v2.0.0** ships a native **48 kHz broadcast-mastered** pure-Rust dual-streaming TTS engine paired with a single studio-grade General American female voice (**Cori — Hi-Fi TTS Speaker `92`, 26.35 h clean studio recordings**) committed directly in [`models/xsr-v2.0.0-cori-48k/`](../models/xsr-v2.0.0-cori-48k/).

## 1. Committed Release Bundle (`models/xsr-v2.0.0-cori-48k/`)

| File | Size | Precision / Role |
| :--- | ---: | :--- |
| `acoustic.int8.safetensors` | `42.36 MB` | Per-row centered INT8 `PackedI8` (`XSR_S_MR_48K_STUDIO` + 2-step `FlowMelRefiner`) |
| `vocos.fp32.safetensors` | `18.85 MB` | Pure-FP32 `NSF_VOCOS_48K_FAST` (`d=256`, 8 ConvNeXt blocks, 48-harmonic HNS residual) |
| `lexicon.tsv` | `2.09 MB` | Canonical 76,908-word MFA English pronunciation lexicon |
| `arch.json` | `2.3 KB` | Full `xsr.bundle/v2` architecture, `cori` voice catalog, and `-16.5 LUFS` Tier-0 DSP config |
| `MANIFEST.json` | `0.6 KB` | SHA-256 digests and exact byte sizes verified by `xsr verify` |

Total footprint: **`63.3 MB`** (both `.safetensors` files comfortably under GitHub's 100 MB limit).

## 2. Exact `V2_48K` Studio Geometry & Pure-Rust Engine

- **Audio Profile (`V2_48K`):** `sample_rate = 48_000`, `hop = 480` (`10.0 ms` exact `100.0 Hz`), `win = 1920` (`40.0 ms`, exact 4-overlap periodic Hann COLA $\sum w^2 = 1.500$), `fft_size = 2048`, `128` log-mel bins (`20 Hz–24 kHz`), hard-zeroed DC bin + `0.25×` bin-1 taper.
- **48-Harmonic Causal HNS + Dual-Domain Spectral Residual:** `crates/xsr-audio/src/hns.rs` & `python/xsr/xsr/hns.py` generate bit-exact Chebyshev Nyquist-capped harmonics (`k = 1..48`, `0.1/sqrt(k)` tilt, `cos²` anti-alias taper `0.40..0.46·sr`, deterministic xorshift32 noise) combined via `Z_out = 4·tanh(0.25·H)·STFT(exc) + Z_res`.
- **Tier-0 Broadcast Mastering DSP (`crates/xsr-audio/src/post.rs`):** `68 Hz` 4th-order `f64` Butterworth TDF-II HPF → static calibrated `voice_gain_db` → 4× polyphase Kaiser-sinc `TruePeakLimiter4x` (`5 ms` lookahead, `80 ms` release, `O(1)` monotonic deque, `-1.50 dBTP` ceiling) → `6/25 ms` raised-cosine fades → deterministic xorshift64 TPDF dither.
- **0-ULP Cross-ISA SIMD (`crates/xsr-kernels`):** Register-blocked `6×16` AVX2 FMA and `4×16` ARM64 NEON `gemm_f32` (`2.3×` FP32 vocoder speedup), verified 0-ULP SHA-256 bit-identical (`3dffbbd9e94049fc...`) across Linux `x86_64` and Apple M3 Ultra `aarch64`.

## 3. Reproducible Multi-Stage Training & `HolisticHumanSpeechLoss`

1. **Corpus & MFA 3.4.5 Alignment (`scripts/prep_studio_female_48k.py`, `scripts/pack_mfa_48k.py`):** 34,517 train (`26.35 h`) / 38 dev / 83 test utterances (`soxr VHQ` 44.1→48 kHz, 50 Hz zero-phase HPF, breaths/pauses preserved, `99.99%` exact `10.0 ms` MFA alignment).
2. **Stage 3 Vocoder (`scripts/train_vocoder_48k_studio.py`):** 45,000 steps `NSF_VOCOS_48K_FAST` on RTX 4090 (`val_ms_mel = 0.8012`, top-3 soup `39k/42k/45k`).
3. **Stage 4a Acoustic (`scripts/train_acoustic_48k_studio.py --stage acoustic`):** 17,500 steps `XSR_S_MR_48K_STUDIO` (`val_mel_l1 = 0.3868`, `val_dur_l1 = 17.25 ms`) on Apple M3 Ultra MPS.
4. **Stage 4b Joint E2E (`--stage e2e`):** 12,000 steps joint Acoustic + FP32 Vocos on RTX 4090 (`val_mel_l1 = 0.3482`, `val_dur_l1 = 17.13 ms`, top-3 soup `8k/10k/12k`).
5. **Stage 4c Differentiable `HolisticHumanSpeechLoss` + Acoustic INT8 QAT (`--qat --holistic-loss`):** 6,000 steps optimizing multi-band pitch-lag periodicity, continuous $\cos^2/\sin^2$ HIR, `4–8 kHz` Hilbert pitch-sync, `100 Hz` hop-buzz notch, `0.5 ms` plosive onset sharpness, `H1-A3`/`H1-H2`/air balance, pause floor, and `Δmel/Δ²mel` coarticulation. Final champion pairs `Stage 4b` Acoustic (`2.08%–2.67%` WER, `100%` tech pass) with the `40/30/30` Stage 3/4b/4c Holistic Vocos basin (`HSL = 0.2752`, `HSI = 79.15`, `Acoustic HSI = 92.86`, `UTMOS = 3.090`).

## 4. Frozen `XSR-HSI / HSL v1` Release Gate

Every future release (`v2.1.0`, `v3.0.0`, ...) is verified against `benchmarks/hsi_history.jsonl` (`spec_version: "hsi/v1"`, `spec_sha256: "0f2932a9fb6c8002"`):

```bash
PYTHONPATH=python/xsr python3 scripts/score_human_speech_kpi.py \
  --label v2.1.0 --xsr-bin ./target/release/xsr --model /path/to/bundle \
  --voice cori --manifest-test /path/to/manifest_test.jsonl \
  --ref-wav-dir /path/to/human_ref --whisper --utmos \
  --out-dir /tmp/eval_v21 --record-version --require-beat v2.0.0
```
