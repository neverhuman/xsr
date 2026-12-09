# XSR v5.0.0 Standardized TTS Benchmark Suite (`benchmarks/v5/`)

Single source of truth for cross-engine `v5 Super-Loss` human-authenticity and speed benchmarks across real human audio, open-source TTS systems, and the XSR Pure-Rust INT8 lineage.

## Directory Contract
- `schema/tts_benchmark_entry.v5.schema.json` — Strict Draft 2020-12 JSON Schema (`xsr.tts_benchmark_entry/v5`).
- `engines/<engine_id>.json` — Atomic, provenance-stamped per-system receipts (zero raw WAVs or checkpoints in git; every receipt carries `wav_manifest_sha256`).
- `summary/leaderboard_v5_superloss.{json,csv,md}` — Auto-compiled leaderboard artifacts (never hand-edited).
- `validate_benchmarks.py` — Fail-closed validator and compiler that also emits `docs/paper/data/v5_superloss_{table,macros}.tex`.

## Sample-Rate-Fair `v5 Super-Loss` (`xsr.hpl_v5_superloss/v1`)
To compare `16 kHz`–`48 kHz` TTS models fairly with zero sample-rate cheating:
1. **Tier A (`tier_a_common_band_4_8k`)**: Evaluated strictly inside the shared `4–8 kHz` band with **hop-agnostic clock sweeps** (`60–250 Hz` 1 ms envelope line prominence + cyclostationary & 8-PC tile sweeps across standard vocoder hops `{8.0, 10.0, 10.67, 11.61, 12.5, 16.0}` ms), multi-pool ERB frication distance, vocal-tract spectral slope distance, glottal closure `GCI R`, pause-grid flatness, `UTMOS22` (`16 kHz` native), and `WER %`.
2. **Tier B (`tier_b_studio_fullband`)**: Populated **only** when `native_sr_hz >= 44100` (`null` otherwise), adding `8–12 kHz` & `12–16 kHz` tile capture/clock and 18-feature sealed hold-out `JPC-frozen P(human)`.

### Composite Formula (`composite_score`, Lower = More Human-Authentic, Real Human ≈ `0.0–0.15`)
```
L_v5_super =
    0.25 * max(0, (max_tile_8pc_hop_sweep_pct - 17.5) / 25.0)
  + 0.25 * max(0, (max_env_prom_db_60_250hz - 1.5) / 4.0)
  + 0.15 * max(0, (max_clock_s_hop_sweep - 0.016) / 0.030)
  + 0.12 * fric_erb_dist
  + 0.08 * tract_slope_dist
  + 0.15 * max(0, (4.35 - utmos22_mean) / 0.80)
```
Every sub-component is always published alongside `composite_score` for full scientific transparency.

## Validate & Recompile All Downstream Tables
```bash
python3 benchmarks/v5/validate_benchmarks.py --strict
```
