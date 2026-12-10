//! Pure-Rust resampler vs python-soxr 1.1.0 HQ on real clips (needs the
//! `golden/resample/<engine>/*.f32` dumps; skips cleanly without them).

use super::common::*;
use std::path::PathBuf;
use xsr_metrics::audio::decode_file;
use xsr_metrics::engine::*;
use xsr_metrics::resample::{KaiserSincResampler, Resampler};

fn compare(rs: &dyn Resampler, tag: &str, eid: &str, max_clips: usize) -> Option<(f64, f64)> {
    let dir = PathBuf::from(EXTERNAL_ROOT).join("bench_wavs").join(eid);
    let gd = PathBuf::from(GOLDEN_ROOT).join("resample").join(eid);
    if !dir.is_dir() || !gd.join("DONE").is_file() {
        eprintln!("SKIP resampler {tag} {eid}: audio/goldens absent");
        return None;
    }
    let all = discover_clips(&dir).ok()?;
    let paths = select_canonical_clips(&all, 100, Some(&dir), &canonical_ids());
    let (mut worst_rel, mut worst_peak) = (0.0f64, 0.0f64);
    for p in paths.iter().take(max_clips) {
        let uid = p.file_stem().and_then(|s| s.to_str()).unwrap_or("");
        let d = decode_file(p).ok()?;
        let sq: Vec<f64> = d.samples.iter().map(|v| v * v).collect();
        let rms = (xsr_metrics::npcompat::np_mean(&sq) + 1e-16).sqrt();
        let yn: Vec<f64> = d.samples.iter().map(|v| v / rms * 0.1).collect();
        for (sr_out, name, src) in [(48000u32, "y48", &d.samples), (16000u32, "y16", &yn)] {
            if d.sr == sr_out {
                continue;
            }
            let want = read_f32_le(&gd.join(format!("{uid}.{name}.f32")))?;
            let got = rs.resample(src, d.sr, sr_out);
            assert_eq!(got.len(), want.len(), "{eid}/{uid} {name} length");
            let wrms = (want.iter().map(|v| v * v).sum::<f64>() / want.len() as f64).sqrt();
            let maxerr = got
                .iter()
                .zip(&want)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0, f64::max);
            let rmserr = (got
                .iter()
                .zip(&want)
                .map(|(a, b)| (a - b) * (a - b))
                .sum::<f64>()
                / want.len() as f64)
                .sqrt();
            worst_rel = worst_rel.max(rmserr / wrms);
            worst_peak = worst_peak.max(maxerr / wrms);
        }
    }
    println!("{tag:>9} {eid:28} resampled-signal rms err / rms = {worst_rel:.3e}, max abs err / rms = {worst_peak:.3e}");
    Some((worst_rel, worst_peak))
}

const ENGINES: [&str; 7] = [
    "xsr_v5_0_0_int8",
    "kitten_nano",
    "piper_amy_medium",
    "pocket_tts",
    "melotts",
    "real_human_librittsr_24k",
    "real_human_jenny_l0_48k",
];

#[test]
fn resampler_vs_soxr_external() {
    let tables = KaiserSincResampler::new();
    let analytic = KaiserSincResampler::analytic();
    for eid in ENGINES {
        if let Some((rel, _)) = compare(&tables, "tables", eid, 5) {
            assert!(rel < 1e-3, "{eid}: resampler rms error {rel:e}");
        }
        compare(&analytic, "analytic", eid, 5);
    }
}
