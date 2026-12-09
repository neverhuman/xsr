# XSR v6.0.0 Standardized TTS Benchmark Suite (`benchmarks/v6/`)

Single source of truth for cross-engine `v6 Super-Loss` physiological human-authenticity, intelligibility (`WER`), speed, power, and self-hosted cloud-cost benchmarks across real human corpora, open-source TTS systems, and the XSR Pure-Rust INT8 lineage.

## Directory Contract
- `schema/tts_benchmark_entry.v6.schema.json` — Strict Draft 2020-12 JSON Schema (`xsr.tts_benchmark_entry/v6`).
- `dev_clean100_cased_ids.txt` — Frozen canonical 100-clip utterance ID manifest (`dev_clean100_cased`, RT-4).
- `engines/<engine_id>.json` — Atomic, provenance-stamped per-system receipts (zero `/tmp/` paths, zero raw WAVs in git; carries `wav_manifest_sha256`, per-clip manifest path, `anchor_set_sha256`, `formula_version_sha256`, `host_tag`, and `scoring_mode`).
- `summary/leaderboard_v6_superloss.{json,csv,md}` — Auto-compiled leaderboard artifacts separating **ranked (`waveform_measured`)** from **unranked (`pending_rescore`)** entries.
- `validate_benchmarks.py` — Fail-closed validator & compiler emitting `docs/paper/data/v6_{superloss_table,economics_table,superloss_macros}.tex` (prefix `VSix`).

## Red-Team Scientific Integrity Guarantees (RT-1 through RT-27)
1. **Fail-Closed Missing-Term Policy (RT-1)**: `compute_v6_super_loss` returns `(None, None)` if ANY of the 11 required inputs is missing or non-finite — NEVER substituting `0.0`. Unmeasured entries remain strictly unranked (`pending_rescore`, `composite_score: null`).
2. **Single Pinned Perceptual Judges & Hard-Coded Runtime Pins (RT-3 / RT-25)**: All ranked entries use hard-coded pinned versions (`soxr==1.1.0`, `numpy==1.26.x`, `scipy==1.16.3`, `faster-whisper==1.2.1`) asserted fail-closed at scorer start-up, plus pinned judge IDs & revisions:
   - WER: `mobiuslabsgmbh/faster-whisper-large-v3-turbo` (`hf_rev=0a363e9161cbc7ed1431c9597a8ceaf0c4f78fcf`)
   - UTMOS: `tarepan/SpeechMOS:v1.2.0:utmos22_strong`
3. **Full Canonical Clip Counts & Clip-Level Bootstrap CI (RT-4 / RT-22)**: Every forensic family runs on ALL canonical clips (zero subsampling), `--strict` enforces `n_utts == 100` (`153` for Jenny `test_153`), and every ranked receipt reports clip-level 95% bootstrap CIs (`n_boot = 200`, fixed seed `20260601`) for both `composite_ci95` and `heldout_ci95` (plotted as error bars on the hero figure).
4. **Per-Speaker Multi-Speaker Anchors & LOCO Calibration (RT-5 / RT-11)**: Physiological distances use per-speaker 5–95% quantile bands over 40 held-out speakers (`37` LibriTTS-R `dev-clean` + `3` HiFi-TTS, **excluding Jenny**), with Leave-One-Corpus-Out (LOCO) for LibriTTS-R and HiFi-TTS and pinned `anchor_set_sha256`.
5. **Hardware Transparency & Low-RTFx Guard (RT-6)**: Records `speed_host_cpu_model` and `speed_protocol`; omits 1× RT power/cost extrapolation (`null` + footnote) whenever `rtfx_med < 0.1`.
6. **Strict v6-Only Figures (RT-7 / §7d)**: `plot_v6_hero.py` and `generate_v6_plots.py` require `xsr_v6_*` by default and NEVER draw older XSR (`v3`/`v4`/`v5`) points, bars, or arrows. GPU/Metal engines use a distinct marker & legend entry (`G-4`).
7. **Persistent Paths & Per-Clip SHA-256 Manifests (RT-8)**: Zero `/tmp/` paths permitted; per-clip SHA-256 TSV manifests live under `/mnt/xbabe3-external/xsr/v6_studio/bench/clip_manifests/`.
8. **Native vs Archive Sample-Rate Fairness (RT-9)**: Records both `native_sr_hz` and `archive_sr_hz`; Tier-B (`air_12khz_ridge_db`, `8–16 kHz`) and `JPC-frozen` gate on `min(native_sr_hz, archive_sr_hz)`.
9. **Anti-Goodhart Firewall & Strictly Untrained Held-Out Sub-Score (RT-13 / RT-34)**: `anti_goodhart_sentinel` (`excluded_from_training_target: true`) NEVER enters `v6_super_loss` or training targets. Because `hvo6` family `F8` (`MaskedCyclicClockExcessLoss`) trains cyclic clock and 1 ms envelope prominence, `heldout_composite_score` includes **ONLY strictly untrained terms** (`term_tile` 8-PC tile capture + `term_utmos` UTMOS22 + `term_wer` Whisper-large-v3-turbo WER, raw weight sum `0.41`, renormalized to `1.00`).
10. **Resampler-Safe 4.0–7.0 kHz Tier-A Band & P90 Hinge Floors (RT-18 / RT-26 / RT-27)**: Formula bumped to `xsr.hpl_v6_superloss/v2` (strict SHA match enforced on every receipt). Tier-A clock, 8-PC tiling, and envelope prominence run strictly over `4.0–7.0 kHz` (`<= 0.875 × 8 kHz` Nyquist of `16 kHz` sources), with hinge floors calibrated directly as the 90th percentile across the 40 held-out multi-speaker human anchors (no Jenny): `tile_8pc_floor_pct = 36.98%`, `env_prom_floor_db = 2.123 dB`, `clock_s_floor = 0.03207` (`4/40` human speakers strictly above zero on each term).
11. **Zero-Leakage Jenny Split (RT-10/RT-19)**: `real_human_jenny_l0_48k` uses strictly `locked_test_subsets.test_153_uids` (`splits_v6.json`, ZERO train clips). Note: `panel_304` is `seen_by_v3_v4_lineage` and is never used as a clean Jenny benchmark reference.
12. **Modelled Economics Transparency (RT-21)**: Power & cloud cost columns are explicitly marked `Modelled Power (assumed W)` / `Modelled $/1M Chars` with `"economics_method": "modelled_assumed_platform_tdp_w"`.
13. **Comparable TTFA & Host Load Provenance (RT-31 / RT-32)**: Every receipt records BOTH `compute_ttfa_ms` (compute-to-first-chunk latency) AND `audible_ttfa_ms = compute_ttfa_ms + lead_silence_ms_med`, with `lead_silence_ms_med` measured by the identical `-40 dBFS` onset detector on every engine including XSR, plus optional `foreign_load_pct` & `speed_run_id` speed provenance.

## Benchmark Term × `hvo6` Training Family Matrix (RT-34 Transparency)

| `v6 Super-Loss` Term | Weight | Included in `heldout_composite_score`? | Trained by `hvo6`? | `hvo6` Family / Notes |
| --- | :---: | :---: | :---: | --- |
| `term_tile` (4–7 kHz 8-PC tile capture) | `0.18` | **YES** (`43.9%` renorm) | **No** | Strictly held-out non-differentiable multi-hop PCA tiling test |
| `term_env_clock` (4–7 kHz 1 ms env prom) | `0.18` | No | Yes | `F8` (`MaskedCyclicClockExcessLoss`) |
| `term_cyc_clock` (4–7 kHz cyclic clock) | `0.09` | No | Yes | `F8` (`MaskedCyclicClockExcessLoss`) |
| `term_pct_coupling` (12-track PCT dist) | `0.12` | No | Yes | `F4` / `F5` (multi-band physiological coupling & temporal dynamics) |
| `term_midband_clarity` (2–4 kHz PSHT + sharp) | `0.07` | No | Yes | `F1` / `F2` (midband harmonic/formant cepstral clarity) |
| `term_glottal_lpr` (LPC-18 residual kurtosis) | `0.05` | No | Yes | `F3` (glottal excitation & harmonic phase structure) |
| `term_fric_erb` (ERB frication manifold) | `0.05` | No | Yes | `F6` (frication ERB shape & temporal modulation) |
| `term_tract` (vocal-tract tilt/nasal) | `0.03` | No | Yes | `F7` (vocal-tract spectral tilt & cepstral slope) |
| `term_utmos` (UTMOS22-strong MOS) | `0.09` | **YES** (`22.0%` renorm) | **No** | Strictly held-out frozen neural MOS judge (`tarepan/SpeechMOS:v1.2.0`) |
| `term_wer` (Whisper-large-v3-turbo WER) | `0.14` | **YES** (`34.1%` renorm) | **No** | Strictly held-out frozen ASR intelligibility judge |
| `anti_goodhart_sentinel` (`frozen_sentinel` / `JPC`) | `0.00` | Separate audit column | **No** | Strict Anti-Goodhart firewall; excluded from both training and Super-Loss |

## Validate & Recompile All Downstream Tables
```bash
python3 benchmarks/v6/validate_benchmarks.py --strict
```
