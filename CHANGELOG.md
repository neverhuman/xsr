# Changelog

All notable changes to **XSR** are documented in this file.

## [Unreleased]

## [6.2.0] — 2026-12-13 ("Kestrel")

### Same networks, a finer vocoder grid
- **`models/xsr-v6.2.0-jenny-48k/`** (58.2 MiB INT8, `xsr.bundle/v5`): v6.1.0's acoustic model, lexicon and OOV model byte-identical, with no new training. The vocoder is v6.1.0's, re-gridded from one 40 ms window per 10 ms frame (`NSF_VOCOS_48K_V5`, W1920) to a 30 ms window with two 5 ms sub-hops (`NSF_VOCOS_48K_V6_2_KESTREL_W1440`) by `warmstart_vocos_v6_from_v5`: harmonic rows interpolated, the head's 96 noise-band rows remapped from the hybrid to the smooth ERB band layout, sub-hop heads identical (`room_floor_log`, same shape, is copied by index). Vocoder 3.91 M → 4.16 M parameters.
- **Rebuilt from code:** `scripts/warmstart_v62_vocoder.py` (CPU, deterministic) plus `scripts/export_v6_safetensors.py` rebuild `vocos.int8.safetensors` (`59a4f899…`) byte for byte from v6.1.0's source checkpoint (`80822cd4…`).
- **Census (`dev_clean100_cased`, default seed, frozen scorer `9518967`):** composite **0.3417** [0.3315, 0.3671] (v6.1.0 0.3669), held-out **0.1102** [0.0931, 0.1534] (0.1189), UTMOS22 **4.1107** (4.0919), WER **3.019%** (3.125%), onset rise20 **5.08 ms** (5.50 ms) with 162 detected releases and closure floor −61.0 dB (−60.7 dB), `maxTile` 23.82% (24.25%); 12 kHz air ridge 9.31 dB (8.91 dB, outside the composite). Rank 18 of 31; v6.1.0 is now listed as an earlier release.
- **Three seed sets:** composite lower at all three (mean 0.3429 vs 0.3660), held-out lower at all three (mean 0.1205 vs 0.1335), WER lower at all three (mean 3.072% vs 3.302%), UTMOS22 higher at all three (mean 4.088 vs 4.069).
- **Model-selection split (118 clips):** composite 0.4007 [0.355, 0.491] (v6.1.0 0.3975), held-out 0.2091 (0.1609), UTMOS22 4.144 (4.128), WER 5.05% (4.30%).
- **Locked test (`test_153`, read once after selection):** **PASS**: 23/23 v6.1.0 receipt gates kept; outside those, `v6.d3_stop_rise20_ms` FAIL → PASS, UTMOS22 4.134 (v6.1.0 4.111; floor 4.081), WER 3.996% (4.092%; ceiling 4.592%). The receipt's own fail-closed verdict stays false, as for v6.1.0, because of absolute gates neither release passes (24 PASS / 13 FAIL / 3 MISSING vs 23 / 14 / 3) (`benchmarks/v6/release/v6.2.0/g5_locked_test.json`; receipt `models/xsr-v6.2.0-jenny-48k/hsi_v6_receipt.json`).
- **Speed and energy, paired A-B-A-B-A-B with v6.1.0 in one sitting per machine (valid sessions only):** one M3 Ultra core **61.4×** RT (v6.1.0 71.2×; 0.863×), 9.65 ms compute TTFA, 0.0799 J/audio-s (0.0667); one 3995WX core **27.0×** RT (29.5×; 0.915×), 22.17 ms compute TTFA, 0.318 J/audio-s (0.281). Slower because the vocoder synthesises two sub-hops per frame; above the release floor (20× / 50×). Receipts: `benchmarks/v6/release/v6.2.0/speed/`.
- **Spectrum and pauses (diagnostic, `benchmarks/v6/release/v6.2.0/diagnostics/`):** long-term spectrum within 0.14 dB of v6.1.0 below 12 kHz (+0.47 / +0.55 dB at 12–20 kHz on model_select / census). Pauses are noisier: median level of frames more than 50 dB below the clip peak −55.6 dB re peak vs −63.7 dB (census), −52.7 vs −55.2 dB (model_select); cause untested (first suspect: `room_floor_log` copied by index, not remapped).
- **0-ULP parity:** 10 sentences SHA-256-identical in eight runs: x86-64 glibc AVX2, scalar, streaming; x86-64 static musl AVX2, scalar; M3 Ultra NEON, scalar, streaming (digest list `376ab226d11a…`; `benchmarks/v6/release/v6.2.0/parity/`, with `xsr verify` and byte-identity in `parity/verify.txt`). G1/G2 score receipts for both versions are in `benchmarks/v6/release/v6.2.0/selection/`.

### Fixed
- **Warm-start noise bias (#85):** `warmstart_vocos_v6_from_v5` subtracted 0.7 from the ERB noise bias for every window ≥ 720 samples, a calibration tuned for W720; at W960/W1440 it cut the noise path by about 7 dB (4–5 dB too dark above 4 kHz at step 0). It now applies only below 960 samples; `python/xsr/tests/test_v62_warmstart_nobias.py` pins both cases. The Stage 3 trainer gains a sub-hop env-clock guard for multi-sub-hop vocoders.

### How it was selected (disclosed rule change)
- The selection rule and G5's rule were posted to the coordination log at 2026-12-12 20:53 UTC, before any v6.2 locked-test read; the owner had earlier (~20:15 UTC) replaced the plan's absolute target (composite ≤ 0.3475) with "beat v6.1 everywhere". **G1** (model_select): composite < 0.3975, held-out ≤ 0.1609, WER ≤ 4.796%; **G2**: at all three census seed sets composite lower, held-out no worse, WER ≤ +0.5 pp; **G3** parity; **G4** ≥ 20× (3995WX core) and ≥ 50× (M3 Ultra core); **G5** locked test once (23 v6.1.0 gates kept, UTMOS22 ≥ 4.081, WER ≤ 4.592%); **G6** review.
- No trained candidate passed G1 (Stage 1 vocoder fine-tunes A5a W960 / A5b W1440: 0.471–0.482). The untrained W1440 candidate passed G2 3/3 but failed all three G1 clauses (composite 0.4007, inside the 95% interval; held-out 0.2091; WER 5.05%). The untrained grids were outside the 20:53 UTC rule's pool (the A5a/A5b fine-tunes) and were scored from 20:56 UTC. **After seeing these results the project owner (~22:00 UTC) replaced G1 with non-inferiority** (composite ≤ 0.4025), with held-out and WER judged at G2's three census seed sets instead, and admitted the untrained step-0 grids to the candidate pool. No other gate changed. Decision, amendment and receipts: `benchmarks/v6/release/v6.2.0/selection_decision.json`. The census prompts are G2's selection set, so the v6.2.0 census row is not independent of the decision to ship it. **G6:** the exact merged commit was reviewed on PR #86 by a fresh read-only reviewer with no part in the build, as for v6.1.0; the co-producing agent's review is recorded there but not counted as independent.

### Negative results (not shipped)
- Stage 1 vocoder fine-tunes on the new grids (A5a W960, A5b W1440; 1–2k steps): composite 0.471–0.482; a 100 Hz frame-clock split between the two sub-hops (env_100hz up to 6 dB) and UTMOS22 3.82–3.89.
- W720 grid: retired (env-clock and UTMOS regressions).
- Untrained W960/W1440 with the old −0.7 offset: 4–5 dB dark above 4 kHz.
- Untrained W960 (`w960_step0_nobias`): model_select composite 0.3711, but held-out 0.2093 and census held-out worse than v6.1.0 at all three seed sets (0.16–0.18).
- Stage 3 joint fine-tune at W960 (`s3_v62_w960_slm_4090`): stopped at step 500; not scored for v6.2.

### Tooling
- New W960/W1440 presets with sub-hop synthesis and a sub-hop complex-loss warning (#84); `scripts/voc_harmonicity_diag.py` (voiced harmonic-to-interharmonic ratio, LTAS and noise floor A/B) and the v6.2 vocoder trainer options (#83).
- **CI runs only on the neverhuman self-hosted LAN runners** (ephemeral VMs on xbabe0–xbabe4, runner group `neverhuman-lan`), never on GitHub-hosted runners. `.github/workflows/ci.yml` runs `just check` and `just test-web` on every push to `main` and every same-repository pull request; pull requests from forks are skipped. `crates/xsr-core/tests/ci_runner_policy.rs` (part of `just check`) fails if any workflow names another runner, uses a matrix or expression `runs-on`, or calls a reusable workflow.
- `LICENSE` (Apache-2.0 text, as declared in `Cargo.toml`) added at the repository root; same bytes as the LICENSE shipped in the v6.1.0 binary tarballs.
- Hero and paper Figure 1 star the certified v6.2.0 row ("XSR v6.2 Kestrel"); README sample re-rendered with v6.2.0.

## [6.1.0] — 2026-12-11 ("Kestrel")

### New weights on the same engine
- **`models/xsr-v6.1.0-jenny-48k/`** (57.2 MiB INT8, `xsr.bundle/v5`, same graph, tensor layout, lexicon and OOV model as v6.0.0): the tensor-by-tensor average, at α = 0.5, of v6.0.0 and a Stage 3 fine-tune (`s3_v61_kestrel_slm_4090`: acoustic step 500 + vocoder step 1000, EMA, WavLM-feature discriminator, PCT held out of the loss). Both networks averaged; QAT INT8 export.
- **Census (`dev_clean100_cased`, default seed, frozen scorer `9518967`):** composite **0.3669** [0.3591, 0.4011] (v6.0.0 0.3711), held-out **0.1189** [0.1024, 0.1676] (0.1797), UTMOS22 **4.0919** (3.9599; part of this is indirect pressure from Stage 3's WavLM-feature discriminator, and no second MOS judge has been run), WER 3.125% (3.125%), 48 kHz air ridge **8.91 dB** (11.09 dB). Onset rise20 5.50 ms (5.35 ms) with 161 detected releases and a quieter closure floor (−60.7 dB vs −59.5 dB). Rank 20 of 31; v6.0.0 is now listed as an earlier release.
- **Three seed sets:** composite lower than v6.0.0 at all three (mean 0.3660 vs 0.3876), held-out lower at all three (mean 0.1335 vs 0.1858), UTMOS22 higher at all three; WER mean 3.302% vs 3.178% (worse at seed 4000+i, 3.655% vs 3.019%).
- **Locked test (`test_153`, read once after selection):** UTMOS22 **4.111** (v6.0.0 4.006); WER 4.092% (3.611%; +0.48 pp, inside the pre-registered 0.5 pp allowance); all 23 receipt gates that v6.0.0 passes still pass (`benchmarks/v6/release/v6.1.0/g5_locked_test.json`; receipt `models/xsr-v6.1.0-jenny-48k/hsi_v6_receipt.json`).
- **Speed and energy, paired A-B-A-B with v6.0.0 in one sitting per machine:** one M3 Ultra core 76.3× RT (v6.0.0 75.2×; 1.014×), 8.48 ms compute TTFA, 0.0722 J/audio-s; one 3995WX core 29.3× RT (28.5×; 1.026×), 21.78 ms compute TTFA, 0.2861 J/audio-s. Both ratios are within the session-to-session spread, so this is "no slowdown", not a speed-up; M3 Ultra energy 0.0722 vs 0.0690 J/audio-s is also within the spread. Audible TTFA drops by about 6 ms because lead silence falls from 59.0 to 53.8 ms. Receipts: `benchmarks/v6/release/v6.1.0/speed/`.
- **0-ULP parity:** 10 sentences SHA-256-identical across x86-64 AVX2, scalar and streaming and M3 Ultra NEON and scalar (digest list `73f4244ba9b8…`; all five lists in `benchmarks/v6/release/v6.1.0/parity/`).

### How it was selected (disclosed rule change)
- Six gates were posted to the coordination log (G1–G4 and G6 at 2026-12-11 02:34 UTC, G5's exact rule at 14:51 UTC) before any Stage 3 or weight-averaged candidate was scored; an earlier vocoder candidate (`zt`) had been scored at 01:38 UTC and rejected. This candidate's G1 miss was posted at 17:03 UTC, and the owner amended G1 at 21:37 UTC, after Stage 3b, grafts, a v6.0.0-vocoder family and Stage 3c had failed their screens. Owner decisions are recorded in the (non-public) coordination log. Decision, amendment and receipts: `benchmarks/v6/release/v6.1.0/selection_decision.json`. **G1** (model_select, 118 clips) required a composite strictly below v6.0.0's 0.3966; v6.1.0 scored 0.3975 (+0.0009, inside both 95% intervals) with better held-out (0.1609 vs 0.2298), UTMOS22 and WER. **After seeing this result the project owner amended G1 to non-inferiority** (composite ≤ v6.0.0 + 0.005, held-out ≤ v6.0.0, WER ≤ v6.0.0 + 0.5 pp). No other gate changed. G2 (three seed sets) passed 3/3, G3 (verify, parity, tokenizer), G4 (speed ≥ 0.98×), G5 (locked test: 23/23 gates kept, UTMOS22 +0.105, WER +0.48 pp of the 0.5 pp allowed) passed; G6 (independent review of the merged commit) is recorded on PR #81. **G6's reviewer was also changed:** the pre-registered reviewers (`xsr_grok` or the red team) had been inactive since 2026-12-10, so the owner chose a fresh read-only reviewer agent with no part in building the release, before the review ran.
- The selection gate G2 reads the census prompts, so the v6.1.0 census row is not independent of the decision to ship it.

### Negative results (not shipped)
- The Stage 3 fine-tune alone (receipts and per-term diagnostics: `benchmarks/v6/release/v6.1.0/diagnostics/`): held-out 0.1847 and UTMOS22 4.18 on model_select, but composite 0.4145, because physiology regressed: its vocoder worsened LP-residual kurtosis and glottal asymmetry, its acoustic model cut cycle jitter (0.099% → 0.083%) and shimmer (0.045 → 0.036 dB) below the human bands. Its step-500 checkpoint: 0.4189.
- `hilbert_logm_v1` minimum-phase vocoder (kept fail-closed, used by no bundle): inside the human jitter/shimmer/phase bands in copy-synthesis, but −0.79 UTMOS22 and composite 0.6326 in real synthesis. Copy-synthesis diagnostics are not a release gate.
- Single-module grafts (v6.0.0 prosody flows or vocoder into the fine-tune) and sampling temperatures 0.90–1.10: none recovered jitter and shimmer.
- Stage 3c with the vocoder frozen bit-exact (`--freeze-prefixes`, #80): physiology held, onsets regressed at steps 250 and 500. Continues as v6.2 work.

### Tooling and documentation
- README leaderboard: with `--selection-decision`, other v6 rows print as unnumbered earlier releases (`web/src/readme.ts`); hero and paper Figure 1 star the certified v6.1.0 row ("XSR v6.1 Kestrel").
- White paper: v6.1 section (Stage 3, weight interpolation, the six gates and the G1 amendment), and a correction: the shipped bundles trained under hvo6 partition `5d8e7019d9c5` (46 terms, 32 trained, including the RT-46 closure-floor guard), not `0c4897bb7f19` as the v6.0.0 paper stated.
- Versioned binaries: `xsr 6.1.0` for Linux x86-64 and macOS arm64 on the GitHub release, with the model tarball, the white paper and `SHA256SUMS.txt`.

---

## [6.0.0] — 2026-12-10 ("Kestrel")

### Major Release (*Physiological-True Living Speech — Pure-Rust 48 kHz INT8*)
- **Certified `XSR v6.0.0 "Kestrel"` Bundle ([`models/xsr-v6.0.0-jenny-48k/`](models/xsr-v6.0.0-jenny-48k/), `57.2 MiB` INT8 SafeTensors, Apache-2.0):**
  - Strictly outperforms `v5.0.0` across every headline metric on BOTH `model_select` (118 clips) and canonical `dev_clean100_cased` (100 clips) under `xsr.hpl_v6_superloss/v3` (`2265d628c72a`, pinned `UTMOS22` + `faster-whisper-large-v3-turbo`):
    - **Canonical `dev_clean100_cased` Composite Super-Loss:** **`0.3711`** `[0.3593, 0.3943]` vs `v5.0.0` `0.3914` `[0.3832, 0.4152]` (paired bootstrap $\Delta = -0.0231$, 95% CI `[-0.0449, -0.0028]`, **`99.0%` of draws strictly better**).
    - **Strictly Untrained Held-Out Sub-Score (tile + UTMOS + WER):** **`0.1797`** `[0.1604, 0.2417]` vs `v5.0.0` `0.1908` (**`-5.8%`**).
    - **Intelligibility & Perceptual:** **`WER = 3.125%`** (`-0.371 pp` vs `v5.0.0` `3.496%`, beating real human Jenny `3.515%`); **`UTMOS22 = 3.9599`** (vs `3.9357`).
    - **Physiology & Fullband 48 kHz Air:** Stop-release `onset_rise20` sharpened **`5.77 → 5.35 ms`** (`163` detected releases, quiet closure floor `-59.5 dB` vs Jenny `-64.5 dB`); `maxTile` reduced **`24.6% → 24.1%`**; out-of-composite 12 kHz air ridge reduced **`-2.63 dB`** (`13.72 → 11.09 dB`).
  - **Measured Speed & Hardware Energy (100% Pure Rust, zero Python/ONNX/BLAS runtime deps):**
    - **Apple M3 Ultra (1 core):** **`68.0× RT`** (`9.97 ms` compute TTFA / `69.5 ms` audible TTFA), **`0.0673 J/audio-s`** (**`14,861 audio-h/kWh`** via `proc_pid_rusage`).
    - **AMD Threadripper PRO 3995WX (1 core):** **`27.2× RT`** (`24.9 ms` compute TTFA / `83.9 ms` audible TTFA, **2.2× faster** than Matcha-TTS on the same CPU), **`0.2686 J/audio-s`** (**`3,722 audio-h/kWh`** via AMD MSR).
  - **4-Way 0-ULP Bit-Exactness:** Identical WAV SHA-256 (`9a061a7bcda17d3ece6d61c6d70e4a45f4fcef81e5da0d69339fe1cf4be35508`) across `x86_64 AVX2`, `x86_64 scalar`, `xsr stream`, and `aarch64 NEON` (`xbabe4`).
- **Eight-Family Differentiable Objective (`hvo6`) & Stability Hardening (PR #59 / PR #60):**
  - Implemented `hvo6` over eight speech-production families with hashed active/sentinel partition, cone-projected `CoreOnlyAdamWController`, `float64` gradient clipping, `CoreLossSpikeGuard` automatic rollback, persisted cosine LR schedules, isolated CPU `controller_dev` UTMOS/WER non-regression stopping, and internal long-pause scanning (`RT-67`).
  - Round 1 candidates failed closed on `model_select` (`0.8719` / `0.9397` held-out vs `v5.0.0` `0.2583`) and were rejected; Round 2b (300-step cosine-annealed fine-tune from the `v5.0.0` champion archive on the frozen v5 graph) swept all metrics (`0.2298` held-out `-11.0%`, `0.3966` composite `-5.8%`, `UTMOS 4.0472`, `WER 4.726%`).
- **37-System Sample-Rate-Fair Benchmark (`benchmarks/v6/`) & Pure-Rust Cross-Validator (`crates/xsr-score`, `crates/xsr-bench`):**
  - All 35 non-legacy ranked rows (including 3 real-human reference corpora and `XSR v6 Kestrel`) validated with 0-byte parity between Python `validate_benchmarks.py --strict --require-ranked-humans` and Rust `xsr-score validate --strict --require-ranked-humans --check`.
  - Shipped clean single-scatter Kestrel hero (`scripts/plot_hero_kestrel.py`), Paper Figs 1–4, and final white paper [`docs/xsr-whitepaper.pdf`](docs/xsr-whitepaper.pdf) (`XSR_PAPER_FINAL=1`).
  - *(Naming note: "Kestrel" is the v6 model name for XSR; independent open-source projects also use the name Kestrel, including `mchen04/kestrel-tts` and Moondream Kestrel.)*

---

## [5.0.0] — 2026-12-09

### Major Breakthroughs (*Source-True Living Speech Release*)
- **Source-True Continuous-Time 48 kHz Vocoder (`NSF_VOCOS_48K_V5`, `3.91M` params, `5.30 MiB` Hybrid Trunk-INT8 — `-32.5%` Smaller Than `v4.0.0`)**: Eliminated the *High-MOS Vocoder Clock Paradox* exposed in `v4.0.0` via continuous-time stochastic frication, analytic unit-RMS sub-frame bursts, FP32 `source_ctrl_head`, and zero quiet-frame phase smoothing (`no_quiet_smooth=true`):
  - **`v5 Super-Loss` (`dev_clean100_cased`):** **`0.130`** vs `v4.0.0` `1.733` (**`-92.5%` / `13.4×` reduction**; **#1 among all 48 kHz studio and `≥ 10× RT` streaming engines** across our 30-system open-source + real human benchmark!).
  - **Sealed 30% Hold-Out `JPC-Frozen P(human)`:** **`0.992`** mean / **`0.997`** median on `dev_clean100_cased` (`0.979` / `0.997` on `test-153`) — **`79.3×` higher than `v4.0.0`** (`0.013`) and exceeding real Human Jenny OOF (`0.983`)!
  - **10 ms 8-PC Frication Tile Capture (`4–8k / 8–12k`):** **`15.9% / 20.9%`** (down from `81.6% / 87.1%` in `v4.0.0`, matching Human Jenny `15.6% / 22.9%`).
  - **Cyclic Clock Score `S` (`4–8k / 8–12k`):** **`0.00552 / 0.00910`** (both beating real Human Jenny `0.00753 / 0.00889`, `11.9×` cleaner than `v4.0.0`).
  - **200 Hz Envelope Clock Prominence (`4–8k / 8–12k`):** **`+0.78 / +0.43 dB`** (down from `+13.72 / +8.5 dB` in `v4.0.0`), with **`0.00 dB`** 480-sample pause grid coherence and **`0.0203`** cross-seed 4–12 kHz $\cos^2$ (`49.3×` less deterministic than `v4.0.0`'s `0.9996`).
- **ARMv8.6 `i8mm` (`SMMLA 4×8×4`) Pure-Rust SIMD Kernel (`72.0× RT`, `9.78 ms` TTFA, `76 mW`, `$0.0088 / 1M chars`)**:
  - Shipped [`models/xsr-v5.0.0-jenny-48k/`](models/xsr-v5.0.0-jenny-48k/) totals **`57.25 MiB`** (`-5.0 MiB` smaller than `v4.0.0`) and streams at **`72.01× RT`** median (peak `72.46× RT`, **`+28.4%` faster than `v4.0.0` `56.1× RT`**) with **`9.78 ms` compute TTFA** (`9.69 ms` TTFB), **`160.3 MiB` peak RSS**, **`76.4 mW` continuous `1× RT` core power** (**`916 h` on a `70 Wh` battery**), and **`$0.0088 / 1M chars`** self-hosted cloud cost (**`1,705×` cheaper than OpenAI TTS API**, **`18,750×–34,090×` cheaper than ElevenLabs**).
  - **Zero INT8 Quantization Tax**: **`-0.0051 MOS`** (Pure-Rust INT8 beats FP32 on `dev-20`).
  - **4-Way 0-ULP Cross-ISA Bit-Exactness**: Identical SHA-256 (`1555d035995fa12a36c3765c62680717c3e035a9718a0cede4207bd45d704b9a`) across `x86_64 AVX2`, `x86_64 scalar`, `aarch64 NEON/i8mm`, and `xsr stream --stdin`.
- **Rate-Aware Elastic Acoustic Model (`XSR_V5_48K_STUDIO`) & Semiotic Frontend v5**:
  - Strictly monotonic `--speed` control (`0.80× → 4.79s`, `1.00× → 3.86s`, `1.25× → 3.08s`, `1.50× → 2.55s`) with FP32-protected `rate_txt_proj` / `rate_dec_proj`.
  - Lowered `dev_clean100_cased` `Whisper-large-v3-turbo` WER by **`-1.48 pp`** vs `v4.0.0` (`5.03% → 3.55%`, beating human Jenny `3.67%`).
  - **`1,000/1,000 (100%)`** `semiotic_1000` + **`1,099/1,099 (100%)`** `semiotic_v4` Python ↔ Rust exact parity including 15 POS-contextual heteronyms.
- **Standardized 30-System Benchmark (`benchmarks/v5/`) & Dual-Theme Publication Plots (`docs/plots/v5/`)**:
  - Machine-validated `xsr.tts_benchmark_entry/v5` JSON schema (`30/30` PASS `--strict`) scoring 28 open-source CPU/GPU TTS engines + 2 real human studio corpora on `v5 Super-Loss`, throughput, True TTFA, `1× RT` power, 70 Wh battery life, and cloud `$/1M chars`.
  - 5 dual-theme publication plots (dark PNGs for README, white vector PDFs for DOPE v3 white paper `docs/xsr-whitepaper.pdf`).
- **4-Generation Backward Compatibility & Verification**: `31/31` Pure-Rust workspace tests PASS; `xsr verify` PASS on `v5.0.0`, `v4.0.0`, `v3.0.0`, and `v2.0.0`.

---

## [4.0.0] — 2026-12-08

### Major Breakthroughs (*The Living Human Voice Release*)
- **Lossless 48 kHz Studio Female Voice (`models/xsr-v4.0.0-jenny-48k`, `62.3 MB` — `-6.4 MB` Smaller Than `v3.0.0`)**: Trained on 26.52 hours (`20,522/20,527 = 99.98%` aligned with MFA 3.4.5, `15,333` tagged studio breaths, `1,200`-clip real Jenny breath & room-tone bank) using surgical `v3 → v4` warm-start (`97.79%` vocoder, `94.88%` acoustic) and **4-Round Iterative Heterogeneous DiLoCo with Outer Nesterov Momentum** (`23,000` combined Stage 3 E2E + Hybrid Mixed-Precision QAT steps across RTX 4090 + RTX 3090 + Apple M3 Ultra MPS).
- **Measurable Upgrade Over `v3.0.0` Across Naturalness, Quantization, Physics, Intelligibility, Speed & Size**:
  - Held-out `n=153` Jenny test set (Pure-Rust Hybrid INT8 `L4'`): **`UTMOS22 = 4.142`** (`+0.062 MOS` over `v3.0.0` `4.080`, `+1.052 MOS` over `v2.0.0`).
  - Held-out `n=20` Jenny dev set: **`UTMOS22 = 4.231`** (`+0.040 MOS` over `v3.0.0` `4.191`; worst-case min **`3.892`** vs `v3.0.0` `3.677` = **`+0.215 MOS` floor lift**).
  - **Zero Hybrid INT8 Quantization Tax**: **`-0.0057 MOS`** (Hybrid INT8 slightly beats FP32, eliminating `v3.0.0`'s `+0.056 MOS` INT8 tax).
  - **`Whisper-large-v3-turbo` WER (`test-153`):** **`3.515%`** (improved over `v3.0.0` `3.56%`).
  - **Forensic Human Glottal & Pause Physics (`XSR-HSI v4`)**: Glottal LF phase coherence `R` lifted **`0.338 → 0.405`** (**`97.0%` of Human Jenny `0.417`**), 480-sample pause grid coherence reduced **`6.31 → 4.17 dB` (`-2.14 dB`)**, voiced crest matched within `0.8%` of human L0 (`2.776` vs `2.754`), unvoiced `70–1000 Hz` leak reduced **`-26.8 → -28.31 dB`**, expressive `F0 IQR` lifted **`2.78 → 3.29 st`** (**`96.4%` of Human L0 `3.41 st`**), cross-seed F0 correlation **`0.613`** (`<= 0.75`), **`0.0` octave jumps**, and **`-19.04 dB`** plosive pre-echo.
- **Faster & Lower-Power Than `v3.0.0` on 1 Apple Silicon Core**:
  - Apple M3 Ultra 1-core `xsr bench`: **`48.8× RT`** idle (`11.89 ms` TTFA, `71.9 ms` energy onset, **`~113 mW`** continuous 1× RT power; **`+11.5%` faster** back-to-back than `v3.0.0`, with **`-40.0%` vocoder time** via Hybrid Vocos Trunk-INT8 `7.85 MB`).
  - **0-ULP Cross-ISA & CLI Bit-Exact Determinism**: Identical SHA-256 (`1a12a2a64beb50a5f629fdee577728b9f0a00795dbc58fe0daad356621709480`) across `x86_64 AVX2` and `aarch64 NEON`, plus `--stdin == --text` 0-ULP SHA-256 verified (`2315efde...`).

### Independent Verification of the Shipped Bundle
Re-measured on the shipped `v4.0.0` and `v3.0.0` bundles through the release CLI, with one scorer per metric for both versions and the recordings (details: README, white paper §"Independent Verification", `docs/paper/data/evidence/v4_verification/`).
- **Confirmed:** `UTMOS22` test-153 `4.140–4.154` (v3 `4.095–4.106`, recordings `4.365`); corpus-wide 304 sentences `4.166` vs `4.077`; two-paragraph passages `3.928` vs `3.690`. Whisper WER test-153 `2.74–3.13%` vs v3 `2.94–3.71%` (recordings `2.89%` with the same scorer); corpus-wide sentences `2.48–2.59%` vs `2.96–3.11%`; passages `1.99–2.12%` vs `2.55–2.63%`. Glottal phase `R` `0.403` (recordings `0.422`), `F0` IQR `3.21 st` (`3.47`), slew spikes `277/min` vs v3 `4,868` (`163`). `--stdin == --text` bit-exact.
- **Corrected:** bundle `62.32 MB` vs v3 `68.69 MB` (`-6.4 MB`, not `-10.1 MB`); vocoder `17.55 → 7.85 MB`; OOV G2P `108K` params; v3 cross-seed `F0` correlation `0.67` (v4 `0.64`), not `~0.92`; the `0.88%` human WER is from a different scorer.
- **Open:** none of the four release gates in `hsi_v4_receipt.json` is met; no breaths (recordings ~9/min); sentence/paragraph pauses ~155 / 330–435 ms vs v3 ~400 / ~900 ms; formant bandwidths, plosive rise and 4–8 kHz HNR further from the recordings than v3; high-band pitch sync unchanged (~0.14 vs 0.31); 236 of 1,099 whole-sequence reading cases wrong; speed parity with v3 on one AMD Zen 2 core (`18.3×` vs `18.0×`, compute `-7.5%`, vocoder `-33%`, acoustic `+17%`); M3 Ultra figures not re-measured.

### Architecture, Frontend & Distributed Training
- **4-Component Causal Glottal-Modulated Vocoder (`NSF_VOCOS_48K_V4`, `4.49M` params, `7.85 MB` Hybrid Trunk-INT8)**: Unclamped-valley harmonic filter `exp(0.5*(r_m - 1.0)).clamp(-4.0, 2.2)`, `768`-bin harmonics (`0–18 kHz`), `96`-band piecewise-ERB noise (`0–24 kHz`), sub-frame transient `burst_head`, and `glottal_mod_head` with Hybrid Trunk-INT8 QAT (`head`/`exc`/`burst`/`glottal` FP32).
- **Clause-Aware Acoustic Model (`XSR_V4_48K_STUDIO`, `41.7M` params, `48.88 MB` Mixed-Precision INT8)**: Vectorized 0-ULP SIMD `BidirClauseEncoder`, 9-dim `ClausePlanFlow`, variance-whitened 28-dim `PackProsodyFlow`, 2-step Anchored Shortcut + 7-dim Acoustic FiLM `FlowMelRefiner` (`σ=0.08`), and Hierarchical Macro/Micro Flow Temperature Split (`1.0×` macro / `0.40×` micro on `v4_textplan`, 0-ULP preserved for `v1`/`v2`/`v3`).
- **Semiotic Frontend v4 (`1,000/1,000` on the substring-match Python ↔ Rust suite; `863/1,099` on the whole-sequence suite `scripts/eval_semiotic_v4.py`) + Neural OOV G2P (`218 KB`, `108K` params)**: `96`-token `v4` TextPlan (`tests/semiotic_1000.json`), `199,908`-entry audited `lexicon.tsv`, and Pure-Rust Conv+BiGRU CTC `oov_g2p.safetensors` (`<0.04 ms/OOV`).
- **8-Pillar `LivingVoiceLoss v4` (`python/xsr/xsr/living_voice_loss_v4.py`, `python/xsr/xsr/hvo4/`) + True Iterative DiLoCo (`scripts/diloco_outer_step.py`)**: Differentiable psychoacoustic ERB/cepstral formants, GCI LF phase/crest, subband HNR/HF-sync/pre-echo, dual-ascent hard physics constraints, `JsrWaveformCriticV4`, `FrozenWavLMCritic`, `SplitHalfDeadZoneDHND`, `TriDiscriminatorV4`, and `float64` Outer Nesterov Momentum across heterogeneous CUDA + MPS nodes.
- **100% Backward Compatibility**: Verified `xsr verify` across `xsr.bundle/v4`, `xsr.bundle/v3`, and `xsr.bundle/v2`, with `23/23` Rust workspace tests passing and 0 compiler warnings.

---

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
