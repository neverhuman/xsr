# XSR v6.0.0 Standardized TTS Benchmark Suite (`benchmarks/v6/`)

Single source of truth for cross-engine `v6 Super-Loss` (`/v3`) speech-authenticity physiology, vocoder clock hygiene, intelligibility (`WER`), speed, modelled power, and self-hosted cloud-cost benchmarks across real human corpora, open-source TTS systems, and the XSR Pure-Rust INT8 lineage.

## Directory Contract
- `schema/tts_benchmark_entry.v6.schema.json` — Strict Draft 2020-12 JSON Schema (`xsr.tts_benchmark_entry/v6`).
- `dev_clean100_cased_ids.txt` — Frozen canonical 100-clip utterance ID manifest (`dev_clean100_cased`, RT-4).
- `engines/<engine_id>.json` — Atomic, provenance-stamped per-system receipts (zero `/tmp/` paths, zero raw WAVs in git; carries `wav_manifest_sha256`, per-clip manifest path, `anchor_set_sha256`, `formula_version_sha256`, `host_tag`, and `scoring_mode`).
- `summary/leaderboard_v6_superloss.{json,csv,md}` — Auto-compiled leaderboard artifacts separating **ranked (`waveform_measured`)** from **unranked (`pending_rescore`)** entries.
- `validate_benchmarks.py` — Fail-closed validator & compiler emitting `docs/paper/data/v6_{superloss_table,economics_table,superloss_macros}.tex` (prefix `VSix`).

## Red-Team Scientific Integrity Guarantees (RT-1 through RT-38, `/v3`)
1. **Fail-Closed Missing-Term Policy (RT-1)**: `compute_v6_super_loss` returns `(None, None)` if ANY of the 13 required `/v3` inputs is missing or non-finite — NEVER substituting `0.0`. Unmeasured entries remain strictly unranked (`pending_rescore`, `composite_score: null`).
2. **Single Pinned Perceptual Judges & Hard-Coded Runtime Pins (RT-3 / RT-25 / C-1)**: All ranked entries use hard-coded pinned versions (`soxr==1.1.0`, `numpy==1.26.x`, `scipy==1.16.3`, `faster-whisper==1.2.1`) asserted fail-closed at scorer start-up, plus deterministic pinned judge settings (`cpu_threads=4`, `num_workers=1`, explicit HF `revision`):
   - WER: `mobiuslabsgmbh/faster-whisper-large-v3-turbo` (`revision=0a363e9161cbc7ed1431c9597a8ceaf0c4f78fcf`)
   - UTMOS: `tarepan/SpeechMOS:v1.2.0:utmos22_strong`
3. **Full Canonical Clip Counts & Clip-Level Bootstrap CI (RT-4 / RT-22)**: Every forensic family runs on ALL canonical clips (zero subsampling), `--strict` enforces `n_utts == 100` (`153` for Jenny `test_153`), and every ranked receipt reports clip-level 95% bootstrap CIs (`n_boot = 200`, fixed seed `20260601`) for both `composite_ci95` and `heldout_ci95` (plotted as error bars on the hero figure).
4. **Per-Speaker Multi-Speaker Anchors & LOCO Calibration — Zero Hardcoded Magic Anchors (RT-5 / RT-11 / `/v3`)**: ALL physiological anchors and hinge floors are calibrated directly from the exact same 40 held-out human speakers (`37` LibriTTS-R `dev-clean` + `3` HiFi-TTS, **excluding Jenny**, `/mnt/xbabe3-external/xsr/v6_studio/refbank/human_ref_profiles_v6.json`), with Leave-One-Corpus-Out (LOCO) for LibriTTS-R and HiFi-TTS and pinned `anchor_set_sha256`:
   - 4–7 kHz P90 hinge floors (RT-27): `tile_8pc = 36.98%`, `env_prom = 2.123 dB`, `clock_s = 0.03207` (`4/40` speakers above zero on each).
   - 2–4 kHz PSHT P10–P90 band: `[0.1927, 0.4917]` (IQR scale `0.1784`).
   - 2–4 kHz Midband cepstral sharpness P10 floor: `3.5792 dB` (IQR scale `0.8653 dB`).
   - Stop-release 0.25 ms burst attack P90 ceilings (`1.5–7.0 kHz` on 16 kHz copy): `onset_rise20_ms = 2.5003 ms` (`p90 - p10 = 0.9732 ms`), `onset_pre_echo_db = 1.1357 dB` (`p90 - p10 = 1.6069 dB`).
   - 4–7 kHz envelope modulation `>12.5 Hz` share P05–P95 band: `[0.0883, 0.1402]` (`p95 - p05 = 0.0519`).
5. **Hardware Transparency & Low-RTFx Guard (RT-6)**: Records `speed_host_cpu_model` and `speed_protocol`; omits 1× RT power/cost extrapolation (`null` + footnote) whenever `rtfx_med < 0.1`.
6. **Strict v6-Only Figures & Detached GPU Panel (RT-7 / RT-38 / §7d)**: `plot_v6_hero.py` and `generate_v6_plots.py` require `xsr_v6_*` by default, NEVER draw older XSR (`v3`/`v4`/`v5`) points, bars, or arrows, and place GPU/Metal engines strictly off the 1-core CPU X-axis in a detached reference strip (`G-4`).
7. **Persistent Paths & Per-Clip SHA-256 Manifests (RT-8)**: Zero `/tmp/` paths permitted; per-clip SHA-256 TSV manifests live under `/mnt/xbabe3-external/xsr/v6_studio/bench/clip_manifests/`.
8. **Native vs Archive Sample-Rate Fairness (RT-9 / RT-18)**: All Tier-A physiology metrics run strictly on the `<= 16 kHz` / `4.0–7.0 kHz` common band (`<= 0.875 × 8 kHz` Nyquist); Tier-B (`air_12khz_ridge_db`, `8–16 kHz`) and `JPC-frozen` gate on `min(native_sr_hz, archive_sr_hz)`.
9. **Anti-Goodhart Firewall, Independent Common-Band Sentinel (`sentinel_common_v6.joblib`), & Strictly Untrained Held-Out Sub-Score (RT-13 / RT-16 / RT-34)**:
   - `anti_goodhart_sentinel` (`excluded_from_training_target: true`) NEVER enters `v6_super_loss` or training targets.
   - `sentinel_common_v6.joblib` (HistGradientBoostingClassifier + calibrated LogisticRegression, seed `20260601`) is trained strictly on `<= 16 kHz / 4–7 kHz` cross-mechanism physiological interactions across LibriTTS-R + HiFi-TTS vs archived OSS TTS — **strictly ZERO Jenny and ZERO XSR in training** — giving EVERY engine (`16..48 kHz`) a sample-rate-fair `frozen_sentinel_p_human` audit score.
   - `heldout_composite_score` includes **ONLY strictly untrained terms** (`term_tile` 8-PC tile capture + `term_utmos` UTMOS22 + `term_wer` Whisper-large-v3-turbo WER, raw weight sum `0.38`, renormalized to `1.00`).
10. **Strict Formula Versioning (RT-26)**: Formula bumped to `xsr.hpl_v6_superloss/v3` (strict SHA-256 match enforced on every `waveform_measured` receipt).
11. **Zero-Leakage Jenny Split (RT-10 / RT-19)**: `real_human_jenny_l0_48k` uses strictly `locked_test_subsets.test_153_uids` (`splits_v6.json`, ZERO train clips).
12. **Modelled Economics Transparency (RT-21)**: Power & cloud cost columns are explicitly marked `Modelled Power (assumed W)` / `Modelled $/1M Chars` with `"economics_method": "modelled_assumed_platform_tdp_w"`.
13. **Comparable TTFA & Host Load Provenance (RT-31 / RT-32)**: Every receipt records BOTH `compute_ttfa_ms` and `audible_ttfa_ms = compute_ttfa_ms + lead_silence_ms_med` (measured by the identical `-40 dBFS` onset detector on every engine including XSR), plus optional `foreign_load_pct` & `speed_run_id`.

## Benchmark Term × `hvo6` Training Family Matrix (RT-34 / C-2 Transparency)

Rebalanced `/v3` pillars: **Vocoder Clock & Tiling Hygiene (`0.24`)**, **Speech-Authenticity Physiology (`0.48`)**, **Pinned Perceptual (`0.28`)** — exact sum `1.00`. Aligned 1:1 with `python/xsr/xsr/hvo6/production_loss.py` (`enforce_sentinel_split=True`, where sentinel sub-terms have `weight = 0.0` / zero gradient):

| `v6 Super-Loss` (`/v3`) Term | Pillar | Weight | In `heldout_composite_score`? | Trained by `hvo6` (`enforce_sentinel_split=True`)? | `hvo6` Family / Exact Active vs Sentinel (`w=0.0`) Status |
| --- | --- | :---: | :---: | :---: | --- |
| `term_tile` (4–7 kHz 8-PC tile capture) | Clock/Tile | `0.10` | **YES** (`26.3%` renorm) | **No** | Strictly held-out non-differentiable multi-hop PCA tiling test |
| `term_env_clock` (4–7 kHz 1 ms env prom) | Clock/Tile | `0.08` | No | **No (`w=0.0` sentinel)** | `F8/prominence` is a **frozen sentinel** (`weight = 0.0`, zero gradient under `enforce_sentinel_split=True`); excluded from `heldout` conservatively due to shared `F8` clock family |
| `term_cyc_clock` (4–7 kHz cyclic clock) | Clock/Tile | `0.06` | No | **Yes (active)** | `F8/clock/{240,480,960,1920}` (active) |
| `term_glottal_micro` (LPR kurt + Hilbert phase var + glottal asym + jitter/shimmer) | Physiology | `0.10` | No | **Partial (active + sentinel)** | `F1/lpc_phase_var`, `F1/glottal_asym`, `F1/cycle` are **active**; `F1/kurtosis` & `F1/cpp` are **frozen sentinels** (`weight = 0.0`) |
| `term_onset_sharp` (0.25 ms burst rise20 + 8 ms pre-echo) | Physiology | `0.08` | No | **Yes (active)** | `F3/onset_slope`, `F3/transport_ms`, `F3/vot_microjerk` (active); `F3/lag` is sentinel (`w=0.0`) |
| `term_pct_bandpass` (whitened 2–9 Hz / 9–28 Hz bandpass PCT manifold) | Physiology | `0.10` | No | **Partial (`F5/pct` & `F5/cov` sentinel `w=0.0`)** | `F5/pct` and `F5/cov` are **frozen sentinels** (`weight = 0.0`, zero gradient); `F5/lagged` and `F5/swd` are **active** coupled-dynamics terms |
| `term_psht` (2–4 kHz harmonicity PSHT, P10–P90 calibrated) | Physiology | `0.06` | No | **Yes (active)** | `F1/psht`, `F1/harmonic` (active) |
| `term_midband_sharp` (2–4 kHz cepstral sharpness, P10 floor) | Physiology | `0.06` | No | **Yes (active)** | `F4/envelope`, `F4/delta`, `F4/velo` (active); `F4/delta2` & `F4/subglottal` are sentinels (`w=0.0`) |
| `term_frication_air_mod` (4–7 kHz ERB frication + `>12.5 Hz` mod share) | Physiology | `0.08` | No | **Partial (active + sentinel)** | `F2/profile/{s,sh,breath}` & `F2/air/comod` are **active**; `F2/profile/diffuse`, `F2/air/air_slope_db_oct`, `F2/air/scint` are **frozen sentinels** (`weight = 0.0`) |
| `term_utmos` (UTMOS22-strong MOS) | Perceptual | `0.14` | **YES** (`36.8%` renorm) | **No** | Strictly held-out frozen neural MOS judge (`tarepan/SpeechMOS:v1.2.0`) |
| `term_wer` (Whisper-large-v3-turbo WER) | Perceptual | `0.14` | **YES** (`36.8%` renorm) | **No** | Strictly held-out frozen ASR intelligibility judge (`revision=0a363e91...`) |
| `anti_goodhart_sentinel` (`sentinel_common_v6` / `JPC-frozen`) | Firewall | `0.00` | Separate audit column | **No** | Strict Anti-Goodhart firewall; excluded from BOTH training and `v6_super_loss` |

## Validate & Recompile All Downstream Tables
```bash
python3 benchmarks/v6/validate_benchmarks.py --strict
```
