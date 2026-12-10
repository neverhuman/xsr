//! Pure-Rust port of the signal-measurement half of the v6 Super-Loss scorer
//! (formula `/v3`, oracle `scripts/eval_v6_competitor_superloss.py` @ 594ad86).
//!
//! The 11 signal inputs are `max_tile_8pc_hop_sweep_pct`,
//! `max_env_prom_db_60_250hz`, `max_clock_s_hop_sweep`, `glottal_micro_dist`,
//! `onset_rise20_ms_med`, `onset_pre_echo_db_med`, `pct_bandpass_dist`,
//! `psht_periodicity_2_4k`, `midband_cepstral_sharpness`, `fric_erb_dist` and
//! `mod_gt_12_5hz_share`.
//!
//! Layout:
//! * [`audio`] decodes WAV (own parser) and FLAC (`claxon`) like `soundfile`;
//! * [`resample`] is a trait plus a pure-Rust Kaiser-sinc implementation fitted
//!   to soxr HQ;
//! * [`tier48`] / [`tier16`] are the two per-clip stages, [`clip`] glues them;
//! * [`anchors`] holds the human anchor bank, its hash and the distances;
//! * [`engine`] aggregates clips into the engine profile and `tier_a`;
//! * [`bootstrap`] / [`rng`] reproduce the 200-draw clip bootstrap.
//!
//! Where the oracle silently drops or defaults (unreadable / too short / silent
//! clips, fallback clip selection, `0.0` stand-ins for missing statistics), the
//! port records the event: see [`error::Dropped`] and
//! [`engine::EngineResult::dropped`].  Not ported: pyworld glottal-closure
//! `gci_r`, the pause grid, the sentinel/JPC classifiers, the perceptual judges
//! and the anchor-bank *builder* (it needs the LibriTTS-R / HiFi-TTS corpora).
// Index loops mirror the oracle's NumPy indexing line for line (which is what
// makes the port auditable against it), so the style lint is allowed here.
#![allow(clippy::needless_range_loop)]

pub mod anchors;
pub mod audio;
pub mod bootstrap;
pub mod clip;
pub mod engine;
pub mod error;
pub mod fft;
pub mod linalg;
pub mod npcompat;
pub mod pyjson;
pub mod resample;
pub mod resample_params;
pub mod rng;
pub mod rowops;
pub mod sos;
mod sos_tables;
pub mod synth;
pub mod tier16;
pub mod tier48;
