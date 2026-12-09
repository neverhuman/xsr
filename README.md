# XSR v5.0.0 — Source-True Living Speech (Pure-Rust 48 kHz Studio TTS)

**Exact Architectural Reverse of [JSR / Isosyll](https://github.com/neverhuman/jsr) ASR — Continuous-Time Stochastic 48 kHz Vocoding (`v5 Super-Loss = 0.130`, `JPC-Frozen = 0.992`), `72.0×` Real-Time, `9.78 ms` TTFA, `76 mW` & `$0.0088 / 1M chars` on One CPU Core**

> **Technical White Paper:** [**`docs/xsr-whitepaper.pdf`**](docs/xsr-whitepaper.pdf) (15 pages, vector DOPE v3) — *XSR v5.0: Source-True Living Speech at 48 kHz in Pure Rust at 72.0× Real Time* (Source-True Continuous-Time Stochastic Vocoding, `v5 Super-Loss` Forensics, ARMv8.6 `i8mm` SIMD, Critic-Matched Heterogeneous DiLoCo + Pure Convex SWA, and a 30-System Open-Source + Real Human Benchmark). See also [**`CHANGELOG.md`**](CHANGELOG.md), [**`benchmarks/v5/summary/leaderboard_v5_superloss.md`**](benchmarks/v5/summary/leaderboard_v5_superloss.md), and [**GitHub Release `v5.0.0`**](https://github.com/neverhuman/xsr/releases/tag/v5.0.0).

**XSR v5.0.0** delivers **source-true lossless 48 kHz studio female speech** (**Jenny — native uncompressed 48 kHz PCM, MFA 3.4.5 aligned**) in **100% Pure Rust** with **zero Python, PyTorch, ONNX Runtime, or external BLAS dependencies** at inference time — running **`+28.4%` faster than `v4.0.0`** (`+47.6%` faster than original `v4.0.0`) at **`72.0×` real-time (`9.78 ms` compute TTFA, `1.39%` active core duty, `76 mW` continuous 1× RT power, `916 hours` on a 70 Wh battery, `$0.0088 / 1M chars`)** on a single Apple M3 Ultra core via our new **ARMv8.6 `i8mm` (`SMMLA`)** kernel, while shrinking bundle size by **`-5.0 MiB`** (`57.25 MiB` total!), producing **4-way 0-ULP SHA-256 bit-identical 48 kHz WAVs** (`1555d035995fa12a...`) across x86-64 AVX2, scalar, ARM64 NEON/`i8mm`, and `--stdin`, and cutting **`v5 Super-Loss` by `92.5%` (`1.733 → 0.130`)**!

Verified `.safetensors` weights for our flagship 48 kHz studio narrator (**Jenny**, **`57.25 MiB`** total: `46.61 MiB` Mixed-Precision INT8 acoustic + `5.30 MiB` Source-True Hybrid Trunk-INT8 vocoder + `5.12 MiB` `199,908`-entry audited lexicon + `213 KiB` Neural Conv+BiGRU CTC OOV G2P) are committed directly under [`models/xsr-v5.0.0-jenny-48k/`](models/xsr-v5.0.0-jenny-48k/) and published on [**GitHub Release `v5.0.0`**](https://github.com/neverhuman/xsr/releases/tag/v5.0.0) alongside 100% backward-compatible [`models/xsr-v4.0.0-jenny-48k/`](models/xsr-v4.0.0-jenny-48k/), [`models/xsr-v3.0.0-jenny-48k/`](models/xsr-v3.0.0-jenny-48k/), and [`models/xsr-v2.0.0-cori-48k/`](models/xsr-v2.0.0-cori-48k/).

---

## Try XSR v5.0.0 Locally (3 Commands)

```bash
git clone https://github.com/neverhuman/xsr && cd xsr
cargo build --release -p xsr-cli
./target/release/xsr stream --model models/xsr-v5.0.0-jenny-48k --voice jenny --seed 42 \
  --text "Welcome to XSR version 5.0.0 — source-true living studio speech at 72 times real time on one CPU core!" \
  -o xsr_v5.wav
```

- **Verify SafeTensor Integrity:** `./target/release/xsr verify --model models/xsr-v5.0.0-jenny-48k`
- **Rate-Aware Elastic Speed & Seed Variety:** `--speed 0.80..1.50 --seed 42 --prosody-temp 0.80` (`speak` & `stream`, `--stdin == --text` 0-ULP bit-exact!)
- **4-Generation Backward Compatibility:** `xsr` loads and verifies `xsr.bundle/v5`, `v4`, `v3`, `v2`, and `v1` seamlessly.

---

## SafeTensors Model Weights, Checksums & Direct Download

All `.safetensors` weights are committed directly on `main` under [`models/xsr-v5.0.0-jenny-48k/`](models/xsr-v5.0.0-jenny-48k/) and attached to [**GitHub Release `v5.0.0`**](https://github.com/neverhuman/xsr/releases/tag/v5.0.0) both individually and as a single archive (`xsr-v5.0.0-jenny-48k.tar.gz`) with `SHA256SUMS.txt`:

| File | Precision / Format | Size | SHA-256 (`MANIFEST.json`) |
| :--- | :--- | ---: | :--- |
| [`acoustic.int8.safetensors`](models/xsr-v5.0.0-jenny-48k/acoustic.int8.safetensors) | Mixed-Precision Per-Row INT8 (`41.70M` params) | `46.61 MiB` (`48,878,179 B`) | `072d114ea7d06b95...9206fc` |
| [`vocos.int8.safetensors`](models/xsr-v5.0.0-jenny-48k/vocos.int8.safetensors) | Source-True Hybrid Trunk-INT8 + FP32 Heads (`3.91M` params) | `5.30 MiB` (`5,556,733 B`) | `d8bd6e90f1c1abef...0ffd45` |
| [`oov_g2p.safetensors`](models/xsr-v5.0.0-jenny-48k/oov_g2p.safetensors) | FP32 Conv+BiGRU CTC Neural OOV G2P (`75K` params) | `213 KiB` (`217,814 B`) | `dd8cab3f781858ff...c5db0c` |
| [`lexicon.tsv`](models/xsr-v5.0.0-jenny-48k/lexicon.tsv) | UTF-8 Audited ARPAbet Lexicon (`199,908` entries) | `5.12 MiB` (`5,367,611 B`) | `4adc19cd93cc784a...2335c65` |
| [`arch.json`](models/xsr-v5.0.0-jenny-48k/arch.json) / [`provenance.json`](models/xsr-v5.0.0-jenny-48k/provenance.json) / [`MANIFEST.json`](models/xsr-v5.0.0-jenny-48k/MANIFEST.json) | `xsr.bundle/v5` Config, Provenance & Integrity Manifest | `6.8 KiB` | Verified by `xsr verify` |
| [`hsi_v5_receipt.json`](models/xsr-v5.0.0-jenny-48k/hsi_v5_receipt.json) | Pinned `xsr.hsi/v5` Fail-Closed Empirical Evaluation Receipt | `7.2 KiB` | Shipped Pure-Rust INT8 receipt |

```bash
# Optional: download the standalone SafeTensors model bundle directly from GitHub Release v5.0.0
gh release download v5.0.0 -R neverhuman/xsr -p "xsr-v5.0.0-jenny-48k.tar.gz" -p "SHA256SUMS.txt"
sha256sum -c --ignore-missing SHA256SUMS.txt
tar -xzf xsr-v5.0.0-jenny-48k.tar.gz
```

---

## 30-System Open-Source + Real Human Benchmark: `v5 Super-Loss`, Speed, Power & Cloud Cost

We benchmarked **28 open-weight TTS engines** (across 1-core CPU and GPU) alongside **2 real human studio corpora** (**Studio Jenny 48 kHz** and **LibriTTS-R 24 kHz**) on identical `dev_clean100_cased` prompts under a strict, machine-validated JSON schema ([`benchmarks/v5/schema/tts_benchmark_entry.v5.schema.json`](benchmarks/v5/schema/tts_benchmark_entry.v5.schema.json), `30/30` PASS `--strict`).

Our blind hop-agnostic **`v5 Super-Loss`** (`xsr.hpl_v5_superloss/v1`) exposes the **High-MOS Vocoder Clock Paradox**: engines scoring `UTMOS22 4.15–4.46` routinely hide `+6 to +14 dB` hop-rate envelope clocks and `65–82%` frame-clocked frication tiling artifacts that a held-out acoustic classifier flags immediately.

![XSR v5: v5 Super-Loss (human authenticity, lower is more human) vs speed in x real-time, 30-system benchmark](docs/plots/v5/v5_hero_superloss_speed.png)

![v5 Super-Loss Forensic Anatomy Across 19 Systems](docs/plots/v5/v5_superloss_breakdown.png)

![TTS Inference Economics: Continuous 1x RT Power & Cloud $/1M Character Cost](docs/plots/v5/v5_power_cost_economics.png)

### Key Highlights from the 30-System Leaderboard ([Full Table](benchmarks/v5/summary/leaderboard_v5_superloss.md))

| System | Category | SR | RTFx ↑ | True TTFA ↓ | Power (`1× RT`) ↓ | `70 Wh` Batt ↑ | Cloud `$/1M ch` ↓ | **`v5 Super-Loss` ↓** | Max Clock ↓ | Max 8-PC ↓ | UTMOS22 ↑ | WER ↓ | `JPC-Frozen` ↑ |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Real Human Jenny Studio L0** | `real_human` | `48 kHz` | — | — | — | — | — | **`0.017`** | `+1.54 dB` | `18.8%` | `4.36` | `3.67%` | `0.983` |
| **Real Human LibriTTS-R** | `real_human` | `24 kHz` | — | — | — | — | — | **`0.066`** | `+1.84 dB` | `16.8%` | `4.27` | `2.39%` | — |
| Coqui VITS-LJSpeech | `oss_cpu` | `22.1 kHz` | `1.5×` | `4,186 ms` | `6.56 W` | `11 h` | `$0.51` | `0.031` | `+1.33 dB` | `16.7%` | `4.37` | `4.03%` | — |
| Piper `en_US-amy-medium` | `oss_cpu` | `22.1 kHz` | `9.5×` | `748 ms` | `1.05 W` | `67 h` | `$0.0820` | `0.104` | `+2.37 dB` | `18.8%` | `4.45` | `4.03%` | — |
| **XSR v5.0.0 (Pure-Rust INT8)** | **`xsr`** | **`48 kHz`** | **`72.0×`** | **`9.8 ms`** | **`76 mW`** | **`916 h`** | **`$0.0088`** | **`0.130`** | **`+1.78 dB`** | **`19.6%`** | `3.92` | **`3.55%`** | **`0.992`** |
| Parler-TTS Mini v1 | `oss_cpu` | `44.1 kHz` | `<0.1×` | `398.5 s` | `1,111 W` | `0 h` | `$86.74` | `0.152` | `+2.49 dB` | `19.6%` | `4.11` | `6.93%` | `0.930` |
| Kokoro-82M (INT8 ONNX CPU) | `oss_cpu` | `16 kHz` | `4.7×` | `1,290 ms` | `964 mW` | `73 h` | `$0.14` | `0.161` | `+2.42 dB` | `21.0%` | `4.48` | `1.80%` | — |
| Matcha-TTS + Vocos | `oss_cpu` | `22.1 kHz` | `12.5×` | `555 ms` | `801 mW` | `87 h` | `$0.0625` | `0.178` | `+1.91 dB` | `16.3%` | `3.73` | `3.97%` | — |
| Piper VITS `lessac-medium` | `oss_cpu` | `16 kHz` | `18.4×` | `356 ms` | `245 mW` | `286 h` | `$0.0347` | `0.237` | `+1.70 dB` | `31.4%` | `4.32` | `2.75%` | — |
| Kokoro-82M (RTX 4090 GPU) | `oss_gpu` | `16 kHz` | `67.1×` | `426 ms` | `2.83 W` | — | `$0.26` | `0.414` | `+4.20 dB` | `27.4%` | `4.51` | `1.85%` | — |
| Qwen3-TTS 0.6B (MLX Metal) | `oss_gpu` | `16 kHz` | `4.4×` | `511 ms` | `6.35 W` | `11 h` | `$2.59` | `0.449` | `+3.04 dB` | `35.6%` | `4.24` | `2.59%` | — |
| Silero TTS v3 (`48 kHz`) | `oss_cpu` | `48 kHz` | `2.9×` | `1,911 ms` | `3.41 W` | `20 h` | `$0.27` | `0.457` | `+1.56 dB` | `39.5%` | `3.59` | `4.45%` | `0.086` |
| XSR v3.0.0 (Pure-Rust INT8) | `xsr` | `48 kHz` | `45.1×` | `9.9 ms` | `122 mW` | `574 h` | `$0.0141` | `0.475` | `+7.11 dB` | `22.5%` | `4.03` | `5.35%` | `0.553` |
| F5-TTS v1 Base (CPU) | `oss_cpu` | `24 kHz` | `<0.1×` | `945.0 s` | `1,667 W` | `0 h` | `$130.12` | `0.558` | `+6.27 dB` | `23.6%` | `4.34` | `6.62%` | — |
| Kyutai Pocket-TTS (100M) | `oss_cpu` | `24 kHz` | `1.6×` | `2,982 ms` | `6.24 W` | `11 h` | `$0.49` | `0.629` | `+9.57 dB` | `27.4%` | `4.39` | `3.32%` | — |
| Phonon-31M (ONNX) | `oss_cpu` | `16 kHz` | `35.9×` | `155 ms` | `126 mW` | `558 h` | `$0.0178` | `0.672` | `+7.83 dB` | `32.3%` | `4.43` | `2.48%` | — |
| Nano-Edge v23 (ONNX) | `oss_cpu` | `16 kHz` | `226.4×` | `350 ms` | `20 mW` | `3,522 h` | `$0.0028` | `0.709` | `+9.53 dB` | `23.2%` | `4.46` | `1.64%` | — |
| Supertone Supertonic 3 | `oss_cpu` | `16 kHz` | `3.2×` | `2,584 ms` | `1.41 W` | `50 h` | `$0.20` | `0.739` | `+10.09 dB` | `21.1%` | `4.44` | `1.64%` | — |
| XSR v4.0.0 (Pure-Rust INT8) | `xsr` | `48 kHz` | `56.1×` | `11.9 ms` | `98 mW` | `714 h` | `$0.0114` | `1.733` | `+13.72 dB` | `81.6%` | `4.15` | `5.03%` | `0.013` |
| Pivo 1.4M (ONNX) | `oss_cpu` | `16 kHz` | `39.6×` | `62 ms` | `114 mW` | `616 h` | `$0.0161` | `1.747` | `+12.53 dB` | `65.6%` | `4.32` | `1.27%` | — |

- **#1 Full-Band 48 kHz Studio TTS** and **#1 Streaming / Real-Time (`≥ 10× RT`) TTS** on `v5 Super-Loss` (`0.130`).
- **#1 Highest Anti-Goodhart `JPC-Frozen P(human)`** across all 28 TTS engines (**`0.992`** mean / **`0.997`** median — exceeding real Human Jenny OOF `0.983` and **`79.3×` higher** than `v4.0.0`!).
- **Orders-of-Magnitude Economics:** **`$0.0088 / 1M chars`** (`$0.15 / 1,000 audio-hrs`) is **`1,705×` cheaper than OpenAI TTS API (`$15/1M`)** and **`18,750×–34,090×` cheaper than ElevenLabs (`$165–$300/1M`)**, running for **`916 hours` (`38.2 days`)** of continuous 48 kHz studio speech on a single `70 Wh` laptop battery!

---

## Longitudinal Progression (`v1.1.0 → v2.0.0 → v3.0.0 → v4.0.0 → v5.0.0 → Human L0`)

![XSR Longitudinal Progression v1.1 to v5.0.0 to Human L0 (version-history chart)](docs/plots/v5/v5_longitudinal_progression.png)

![Heterogeneous DiLoCo & Pure Convex SWA Convergence Ledger](docs/plots/v5/v5_diloco_convergence.png)

| Metric (Shipped Pure-Rust INT8) | `v2.0.0` (`48k`) | `v3.0.0` (`48k`) | `v4.0.0` (`48k`) | **`v5.0.0` Shipped (`48k`)** | Human `L0` (Jenny `48k`) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **`v5 Super-Loss` (`dev_clean100_cased` ↓)** | — | `0.475` | `1.733` | **`0.130`** *(`-92.5%` / `13.4×` vs v4!)* | `0.017` |
| **Sealed `JPC-Frozen P(human)` (`clean100` / `test-153` ↑)** | — | `0.553` / — | `0.013` / `0.021` | **`0.992` / `0.979`** *(`79.3×` vs v4, beats L0!)* | `0.983` / `0.972` |
| **10 ms 8-PC Tile Capture (`4–8k / 8–12k` ↓)** | — | `22.5%` / — | `81.6%` / `87.1%` | **`15.9%` / `20.9%`** *(matches Human L0!)* | `15.6%` / `22.9%` |
| **Cyclic Clock Score `S` (`4–8k / 8–12k` ↓)** | — | — | `0.0655` / `0.0983` | **`0.0055` / `0.0091`** *(beats Human L0!)* | `0.0075` / `0.0089` |
| **200 Hz Envelope Clock (`4–8k / 8–12k` ↓)** | — | `+7.11 dB` | `+13.72` / `+8.5 dB` | **`+0.78` / `+0.43 dB`** *(sub-1 dB!)* | `+1.54 dB` |
| **Cross-Seed 4–12 kHz Stochasticity `cos²` (↓)** | — | — | `0.9996` | **`0.0203`** *(`49.3×` less deterministic!)* | `~0.01` |
| **Pause 480-Sample Grid Coherence (dB ↓)** | — | `6.31 dB` | `6.01 dB` | **`0.00 dB`** *(zero frame grid!)* | `0.00 dB` |
| **Held-Out `UTMOS22` (`test-153` / `dev-20` / `clean100` ↑)** | `3.09` | `4.08` / `4.19` / `4.03` | `4.14` / `4.23` / `4.15` | **`3.99` / `3.99` / `3.92`** *(zero clock gaming)* | `4.37` / `4.35` / `4.36` |
| **Hybrid INT8 Quantization Tax (FP32→INT8 MOS ↓)** | — | `+0.056` | `-0.0057` | **`-0.0051`** *(INT8 beats FP32!)* | `0.000` |
| **`Whisper-v3-turbo` WER (`clean100` / `test-153` ↓)** | `2.67%` | `5.35%` / `3.56%` | `5.03%` / `3.52%` | **`3.55%`** / `4.14%` *(`-1.48 pp` on `clean100`!)* | `3.67%` / `0.88%` |
| **Semiotic Parity (`semiotic_1000` & `semiotic_v4`)** | — | `500/500` | `1,000/1,000` | **`1,000/1,000` & `1,099/1,099`** *(15 heteronyms)* | — |
| **Apple M3 Ultra 1-Core Speed / TTFA (↑ / ↓)** | `44.2×` / `8.4 ms` | `45.1×` / `9.9 ms` | `56.1×` / `11.9 ms` | **`72.0× RT` / `9.78 ms`** *(`+28.4%` vs v4!)* | — |
| **Bundle Size / Power (`1× RT`) / Cloud `$/1M ch`** | `63.3 MB` / `128 mW` | `72.4 MB` / `122 mW` | `62.3 MB` / `98 mW` | **`57.25 MiB` / `76 mW` / `$0.0088`** | — |
| **4-Way Cross-ISA Parity (`AVX2=Scalar=NEON=stdin`)** | `0-ULP` | `0-ULP` | `0-ULP` | **`0-ULP SHA-256`** (`1555d035995fa12a...`) | — |

---

## Pure-Rust v5.0.0 Dual-Streaming Architecture

```text
Text (batch, --stdin, or UTF-8 safe incremental stream: currencies, dates, units, IDs, 15 POS heteronyms)
  → [xsr-text v5]    1,000/1,000 + 1,099/1,099 Semiotic Normalizer + 199,908-Entry Lexicon + 213 KiB Neural OOV G2P
  → [TextEnc+Clause] Causal Elastic-Chunk RoPE Conformer (INT8 i8mm/AVX2) → BidirClauseEncoder → 9-dim ClausePlanFlow
  → [Elastic Flows]  Rate-Aware Elastic TokenDurationFlow (--speed 0.65..1.85) + 28-dim PackProsodyFlow (0.40× micro temp)
  → [Acoustic]       Multirate (25 ↔ 12.5 Hz) RoPE Conformer (ARMv8.6 i8mm / AVX2) → Anti-Checkerboard CausalUpsamplingStem
  → [FlowRefiner]    2-Step Anchored Shortcut + 7-dim Acoustic FiLM FlowMelRefiner (128-bin 48 kHz Mel, σ=0.08)
  → [Source-True v5] NSF_VOCOS_48K_V5 (3.91M, 5.30 MiB Hybrid Trunk-INT8 + FP32 Head/Exc/Burst/Glottal/SourceCtrl)
                     Continuous-Time Stochastic Frication + Analytic Unit-RMS Sub-Frame Bursts + Zero Quiet Smoothing
  → [iSTFT + DSP]    2048-pt 0-ULP IRFFT (1920w/480h COLA) → 68 Hz HPF → +2.20 dB (-16.0 LUFS) → 4× -1.5 dBTP Limiter → TPDF
  → 48 kHz PCM16     4-Way 0-ULP SHA-256 Bit-Identical across x86-64 AVX2, Scalar, ARM64 NEON/i8mm & --stdin
```

> **Strict Runtime Boundary — Pure-Rust SafeTensors Inference Only (Python Training-Only):**
> - **All inference (`crates/`):** 100% Pure Rust (`xsr speak`, `xsr stream`, `xsr tui`, `xsr bench`, `xsr verify`, `xsr prepare-int8`) loading `.safetensors` bundles directly via our zero-unsafe Rust parser ([`crates/xsr-core/src/safetensors.rs`](crates/xsr-core/src/safetensors.rs)). Zero Python, PyTorch, ONNX Runtime, or C/C++ FFI at runtime.
> - **Deep learning training only (`python/xsr/`):** Strictly for PyTorch training, differentiable training-only losses (`hvo4`/`hvo5`), QAT, and exporting `.safetensors` weights (`python3 -m xsr.export`) consumed by Rust.

---

## Developer & Verification Commands

```bash
# Run full Pure-Rust test suite (31/31 tests, 0 warnings)
cargo test --workspace

# Verify v5.0.0 and 4-generation backward-compatible SafeTensor bundles
./target/release/xsr verify --model models/xsr-v5.0.0-jenny-48k
./target/release/xsr verify --model models/xsr-v4.0.0-jenny-48k
./target/release/xsr verify --model models/xsr-v3.0.0-jenny-48k
./target/release/xsr verify --model models/xsr-v2.0.0-cori-48k

# Run exact Python <-> Rust Semiotic & Heteronym Parity Suites (1,000/1,000 & 1,099/1,099)
PYTHONPATH=python/xsr python3 scripts/eval_semiotic_1000.py --lexicon models/xsr-v5.0.0-jenny-48k/lexicon.tsv
PYTHONPATH=python/xsr python3 scripts/eval_semiotic_v4.py --lexicon models/xsr-v5.0.0-jenny-48k/lexicon.tsv

# Validate all 30 benchmark JSONs & recompile leaderboard + LaTeX tables
python3 benchmarks/v5/validate_benchmarks.py --strict

# Benchmark 1-core throughput & compute TTFA
RAYON_NUM_THREADS=1 ./target/release/xsr bench --model models/xsr-v5.0.0-jenny-48k --prec int8 --iters 15 --json

# Rebuild DOPE v3 Technical White Paper (docs/xsr-whitepaper.pdf)
./docs/paper/build.sh
```

---

## Citation

```bibtex
@misc{taylor2026xsrv5,
  author       = {Taylor, Jepson and Butler, Ricky Ray and Morrow, Jordan and Alexander, Alton and Hildebrandt, Jordan and Jirongo, Besterlyne},
  title        = {{XSR v5.0}: Source-True Living Speech at 48\,{kHz} in Pure Rust at 72.0$\times$ Real Time},
  year         = {2026},
  howpublished = {NEVERHUMAN Research Technical Report, \url{https://github.com/neverhuman/xsr}}
}
```
