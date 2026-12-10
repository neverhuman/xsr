//! Engine-level parity: each of the 11 inputs against the oracle's
//! `evaluate_engine_audio_v6` + `compute_human_distances_v3` output
//! (goldens in /mnt/xbabe3-external/xsr/v6_studio/claude/golden/engine).
//!
//! Three modes per engine, all reported:
//!  * `oracle-signals`: the DSP is fed the oracle's own soxr-resampled signals
//!    (`golden/resample/<engine>/<uid>.y{16,48}.f32`), isolating the port;
//!  * `rust-resampler`: the full pure-Rust pipeline, compared on the oracle's
//!    rounded outputs (one rounding unit allowed);
//!  * `unrounded`: the two Rust pipelines compared with output rounding off.
//!
//! Skips cleanly when the external audio / goldens are absent.

use super::common::*;
use serde_json::Value;
use std::path::PathBuf;
use xsr_metrics::anchors::{AnchorBank, AnchorSet};
use xsr_metrics::audio::decode_file;
use xsr_metrics::clip::{lead_silence_ms, measure_from_signals};
use xsr_metrics::engine::*;
use xsr_metrics::resample::KaiserSincResampler;

pub const INPUTS: [&str; 11] = [
    "max_tile_8pc_hop_sweep_pct",
    "max_env_prom_db_60_250hz",
    "max_clock_s_hop_sweep",
    "glottal_micro_dist",
    "onset_rise20_ms_med",
    "onset_pre_echo_db_med",
    "pct_bandpass_dist",
    "psht_periodicity_2_4k",
    "midband_cepstral_sharpness",
    "fric_erb_dist",
    "mod_gt_12_5hz_share",
];

fn env_dir(eid: &str) -> PathBuf {
    PathBuf::from(EXTERNAL_ROOT).join("bench_wavs").join(eid)
}

fn load_golden(eid: &str) -> Option<Value> {
    let p = PathBuf::from(GOLDEN_ROOT)
        .join("engine")
        .join(format!("{eid}.json"));
    serde_json::from_str(&std::fs::read_to_string(p).ok()?).ok()
}

fn bank() -> Option<AnchorBank> {
    let p = PathBuf::from(EXTERNAL_ROOT).join("refbank/human_ref_profiles_v6.json");
    AnchorBank::load(&p).ok()
}

/// Least-significant rounding unit the oracle applies to each input
/// (`round(x, n)`), used to describe quantisation-limited differences.
pub fn lsb(key: &str) -> f64 {
    match key {
        "max_tile_8pc_hop_sweep_pct" => 1e-2,
        "max_env_prom_db_60_250hz" | "midband_cepstral_sharpness" => 1e-3,
        "max_clock_s_hop_sweep" => 1e-5,
        _ => 1e-4,
    }
}

/// Compare the 11 inputs (prints every row, asserts afterwards) and return the
/// worst relative error.  `tol_rel` bounds the relative error; `lsb_ok` allows
/// a difference of one oracle rounding unit (quantisation flip).
pub fn compare_inputs(
    label: &str,
    got: &Value,
    want: &Value,
    tol: f64,
    lsb_ok: bool,
    w: &mut Worst,
) {
    let mut bad = Vec::new();
    for k in INPUTS {
        let g = got[k].as_f64().unwrap_or(f64::NAN);
        let o = want[k].as_f64().unwrap_or(f64::NAN);
        let e = rel(g, o);
        let flip = (g - o).abs() <= lsb(k) * 1.0001;
        w.rows.push((format!("{label}.{k}"), e));
        println!(
            "    {label:>16} {k:30} rust {g:>14.6} oracle {o:>14.6} rel {e:.2e}{}",
            if e > tol && flip {
                "  (one rounding unit)"
            } else {
                ""
            }
        );
        if !(e <= tol || (lsb_ok && flip)) {
            bad.push(format!("{k}: rust {g} oracle {o} rel {e:.3e}"));
        }
    }
    assert!(
        bad.is_empty(),
        "{label}: outside tolerance {tol:e}: {bad:?}"
    );
}

type Measured = Vec<Result<xsr_metrics::clip::ClipMeasure, xsr_metrics::error::DropReason>>;

/// Measure the engine's canonical clips from the oracle's resampled signals.
pub fn measure_oracle_signals(eid: &str) -> Option<(Vec<String>, Measured)> {
    let dir = env_dir(eid);
    let rs_dir = resample_dir(eid).unwrap_or_default();
    if !dir.is_dir() || !rs_dir.join("DONE").is_file() {
        eprintln!("SKIP {eid}: audio or resampled goldens absent");
        return None;
    }
    let all = discover_clips(&dir).ok()?;
    let paths = select_canonical_clips(&all, 100, Some(&dir), &canonical_ids());
    let mut results = Vec::new();
    let mut uids = Vec::new();
    for p in &paths {
        let uid = p
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_string();
        let d = match decode_file(p) {
            Ok(d) => d,
            Err(e) => {
                results.push(Err(xsr_metrics::error::DropReason::Unreadable(
                    e.to_string(),
                )));
                uids.push(uid);
                continue;
            }
        };
        // the oracle's soxr output where it resampled; pass-through otherwise
        let sq: Vec<f64> = d.samples.iter().map(|v| v * v).collect();
        let rms = (xsr_metrics::npcompat::np_mean(&sq) + 1e-16).sqrt();
        let yn: Vec<f64> = d.samples.iter().map(|v| v / rms * 0.1).collect();
        let y48 = if d.sr == 48000 {
            Some(d.samples.clone())
        } else {
            read_f32_le(&rs_dir.join(format!("{uid}.y48.f32")))
        };
        let y16 = if d.sr == 16000 {
            Some(yn)
        } else {
            read_f32_le(&rs_dir.join(format!("{uid}.y16.f32")))
        };
        let (Some(y48), Some(y16)) = (y48, y16) else {
            eprintln!("SKIP {eid}: missing resampled golden for {uid}");
            return None;
        };
        if d.samples.len() < (0.20 * f64::from(d.sr)) as usize {
            results.push(Err(xsr_metrics::error::DropReason::TooShort {
                samples: d.samples.len(),
                sr: d.sr,
            }));
        } else {
            results.push(Ok(measure_from_signals(
                d.sr,
                d.samples.len(),
                lead_silence_ms(&d.samples, d.sr),
                &y48,
                &y16,
            )));
        }
        uids.push(uid);
    }
    Some((uids, results))
}

pub fn anchor_set_for(eid: &str) -> Option<AnchorSet> {
    let bank = bank()?;
    AnchorSet::new(&bank, loco_corpus_for(eid).as_deref()).ok()
}

fn run_engine_oracle_signals(eid: &str, tol: f64) -> bool {
    let (Some(g), Some(set)) = (load_golden(eid), anchor_set_for(eid)) else {
        eprintln!("SKIP {eid}: golden or bank absent");
        return false;
    };
    let Some((uids, results)) = measure_oracle_signals(eid) else {
        return false;
    };
    let t0 = std::time::Instant::now();
    let r = assemble_engine(eid, uids, results, &set).expect("assemble");
    println!("{eid}: aggregation {:.1}s", t0.elapsed().as_secs_f64());
    let mut w = Worst::default();
    compare_inputs(
        &format!("{eid}/oracle-signals"),
        &r.tier_a_common_band(),
        &g["tier_a_common_band"],
        tol,
        false,
        &mut w,
    );
    w.report(&format!("{eid} oracle-signals"));
    assert_eq!(
        r.distances.anchor_set_sha256,
        g["dists"]["anchor_set_sha256"].as_str().unwrap_or("")
    );
    assert_eq!(r.n_utts as u64, g["n_utts"].as_u64().unwrap_or(0));
    true
}

fn run_engine_full(eid: &str, tol: f64) -> bool {
    let (Some(g), Some(bank)) = (load_golden(eid), bank()) else {
        eprintln!("SKIP {eid}: golden or bank absent");
        return false;
    };
    let dir = env_dir(eid);
    if !dir.is_dir() {
        eprintln!("SKIP {eid}: audio absent");
        return false;
    }
    let excl = loco_corpus_for(eid);
    let set = AnchorSet::new(&bank, excl.as_deref()).expect("anchors");
    let rs = KaiserSincResampler::new();
    let t0 = std::time::Instant::now();
    let r = evaluate_engine(
        eid,
        &dir,
        &EngineOptions {
            exclude_corpus: excl,
            ..Default::default()
        },
        &set,
        &rs,
    )
    .expect("engine");
    println!(
        "{eid}: rust full pipeline {:.1}s",
        t0.elapsed().as_secs_f64()
    );
    let mut w = Worst::default();
    compare_inputs(
        &format!("{eid}/rust-resampler"),
        &r.tier_a_common_band(),
        &g["tier_a_common_band"],
        tol,
        true,
        &mut w,
    );
    w.report(&format!("{eid} rust-resampler"));
    true
}

/// Resampler sensitivity without the oracle's output quantisation (bound
/// 5e-4: the measured worst is 3.0e-4, soxr's float32 accumulation noise
/// on small-valued inputs such as `onset_pre_echo_db_med`): the same
/// pipeline, rounding switched off, fed (a) the oracle's soxr signals and (b)
/// the pure-Rust resampler.  Relative difference per input.
fn run_unrounded(eid: &str, tol: f64) -> bool {
    let Some(set) = anchor_set_for(eid) else {
        eprintln!("SKIP {eid}: bank absent");
        return false;
    };
    let Some((uids, results)) = measure_oracle_signals(eid) else {
        return false;
    };
    xsr_metrics::npcompat::set_rounding(false);
    let a = assemble_engine(eid, uids, results, &set).expect("assemble oracle-signal engine");
    let dir = env_dir(eid);
    let rs = KaiserSincResampler::new();
    let b = evaluate_engine(
        eid,
        &dir,
        &EngineOptions {
            exclude_corpus: loco_corpus_for(eid),
            ..Default::default()
        },
        &set,
        &rs,
    );
    xsr_metrics::npcompat::set_rounding(true);
    let b = b.expect("rust-resampler engine");
    let (ja, jb) = (a.tier_a_common_band(), b.tier_a_common_band());
    let mut worst = 0.0f64;
    for k in INPUTS {
        let (x, y) = (
            ja[k].as_f64().unwrap_or(f64::NAN),
            jb[k].as_f64().unwrap_or(f64::NAN),
        );
        let e = rel(x, y);
        worst = worst.max(e);
        println!(
            "    {eid:>26} {k:30} soxr-signals {x:>14.8} rust-resampler {y:>14.8} rel {e:.2e}"
        );
    }
    println!("{eid}: worst unrounded relative difference {worst:.3e}");
    assert!(
        worst <= tol,
        "{eid}: unrounded input moved by {worst:e} > {tol:e}"
    );
    true
}

macro_rules! engine_tests {
    ($($name:ident => $eid:expr),* $(,)?) => {
        $(
            mod $name {
                #[test]
                fn oracle_signals_external() {
                    super::run_engine_oracle_signals($eid, 1e-4);
                }
                #[test]
                fn rust_resampler_external() {
                    // the oracle's own output rounding limits agreement to one unit
                    // in the last printed digit; see `unrounded_external` for the
                    // true sensitivity
                    super::run_engine_full($eid, 1e-4);
                }
                #[test]
                fn unrounded_external() {
                    super::run_unrounded($eid, 5e-4);
                }
            }
        )*
    };
}

engine_tests! {
    xsr_v5_48k => "xsr_v5_0_0_int8",
    kitten_nano_16k => "kitten_nano",
    piper_amy_22k => "piper_amy_medium",
    pocket_tts_24k => "pocket_tts",
    melotts_44k => "melotts",
    human_librittsr_24k => "real_human_librittsr_24k",
    human_jenny_48k => "real_human_jenny_l0_48k",
}
