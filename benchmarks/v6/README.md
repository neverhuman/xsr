# XSR v6.0.0 Standardized TTS Benchmark Suite (`benchmarks/v6/`)

Single source of truth for cross-engine `v6 Super-Loss` physiological human-authenticity, intelligibility (`WER`), speed, power, and self-hosted cloud-cost benchmarks across real human corpora, open-source TTS systems, and the XSR Pure-Rust INT8 lineage.

## Directory Contract
- `schema/tts_benchmark_entry.v6.schema.json` — Strict Draft 2020-12 JSON Schema (`xsr.tts_benchmark_entry/v6`).
- `engines/<engine_id>.json` — Atomic, provenance-stamped per-system receipts (zero raw WAVs or checkpoints in git; every receipt carries `wav_manifest_sha256`, `host_tag`, and `scoring_mode`).
- `summary/leaderboard_v6_superloss.{json,csv,md}` — Auto-compiled leaderboard artifacts (never hand-edited).
- `validate_benchmarks.py` — Fail-closed schema + semantic + formula-recomputation validator and compiler that also emits `docs/paper/data/v6_{superloss_table,economics_table,superloss_macros}.tex` (LaTeX macro prefix `VSix`).

## Sample-Rate-Fair `v6 Super-Loss` (`xsr.hpl_v6_superloss/v1`)
To compare `16 kHz`–`48 kHz` TTS models fairly with zero sample-rate cheating and zero Goodhart leakage:
1. **Tier A (`tier_a_common_band`)**: Evaluated strictly inside shared common bands (`<= 8 kHz`):
   - Hop-agnostic cyclostationary & 8-PC tile clock sweeps (`{8.0, 10.0, 10.67, 11.61, 12.5, 13.33, 16.0, 20.0}` ms) + blind `60–250 Hz` 1 ms envelope prominence.
   - Midband `2–4 kHz` harmonic & formant clarity: `psht_periodicity_2_4k` and `midband_cepstral_sharpness` (dB std of liftered vocal-tract envelope).
   - 12-track Production Coupling Tensor distance (`pct_joint_coupling_dist`): instantaneous `C0` (`66` cross-mechanism pairs) + lag-1 causal `C1` (`144` co-articulation couplings) anchored against multi-corpus real-human speech.
   - Glottal LP-residual pulse authenticity (`glottal_lpr_kurtosis_dist`): 18th-order LPC residual excess kurtosis & crest distance at `16 kHz` common bandwidth.
   - Multi-pool ERB frication (`fric_erb_dist`), vocal-tract slope (`tract_slope_dist`), glottal closure `gci_r_med`, pause-grid flatness (`pause_grid_db`).
   - Perceptual & Intelligibility: `utmos22_mean` (`16 kHz` native) and Whisper `wer_pct` (now included directly in `v6 Super-Loss` so muddy/high-WER models cannot outrank clean intelligible speech).
2. **Tier B (`tier_b_studio_fullband`)**: Populated **only** when `native_sr_hz >= 32000` (`null` for `<= 24 kHz`), adding `air_12khz_ridge_db` (12 kHz air-band spectral ridge/shelf prominence), `8–12 kHz` & `12–16 kHz` (`>= 44.1 kHz`) tile capture/clock. Never enters `composite_score` so `<= 24 kHz` models remain 100% sample-rate fair.
3. **Anti-Goodhart Sentinel (`anti_goodhart_sentinel`)**: Strictly separated top-level evaluation object (`excluded_from_training_target: true`) housing `frozen_sentinel_p_human`, `jpc_frozen_p_human_mean`, and `jpc_frozen_p_human_median`. **NEVER** included in training targets or `v6 Super-Loss`.

### Composite Formula (`xsr.hpl_v6_superloss/v1`, Weights Sum to `1.00`, Real Human ≈ `0.01–0.07`)
```
L_v6_super =
    0.18 * max(0, (max_tile_8pc_hop_sweep_pct - 18.0) / 20.0)
  + 0.18 * max(0, (max_env_prom_db_60_250hz - 1.6) / 3.0)
  + 0.09 * max(0, (max_clock_s_hop_sweep - 0.018) / 0.028)
  + 0.12 * max(0, pct_joint_coupling_dist)
  + 0.07 * (
        0.55 * (max(0, 0.21 - psht_periodicity_2_4k) + max(0, psht_periodicity_2_4k - 0.39)) / 0.20
      + 0.45 * max(0, (3.40 - midband_cepstral_sharpness) / 1.40)
    )
  + 0.05 * max(0, glottal_lpr_kurtosis_dist)
  + 0.05 * max(0, fric_erb_dist)
  + 0.03 * max(0, tract_slope_dist)
  + 0.09 * max(0, (4.35 - utmos22_mean) / 0.80)
  + 0.14 * max(0, (wer_pct - 3.5) / 5.0)
```
Every term is published individually in `v6_super_loss.term_breakdown` for full scientific transparency.

## Real-Human Calibration Corpora
Three independent real-human corpora are calibrated on `/mnt/xbabe3-external/xsr/`:
1. **Jenny Studio L0 (`48 kHz`)** — studio single-speaker PCM/FLAC (`reach-vb/jenny_tts_dataset`).
2. **LibriTTS-R dev-clean (`24 kHz`)** — multi-speaker restored audiobooks (`openslr/libritts_r`).
3. **HiFi-TTS test-clean (`44.1 kHz`)** — multi-speaker clean studio recordings (`nvidia/hifi_tts`, cached at `/mnt/xbabe3-external/xsr/v2_studio/corpora/hifi_tts/`).

## Validate & Recompile All Downstream Tables
```bash
python3 benchmarks/v6/validate_benchmarks.py --strict
```
