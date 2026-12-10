//! Per-clip parity on real audio.  Needs the external bench WAVs and the
//! oracle goldens under /mnt/xbabe3-external/xsr/v6_studio/claude/golden;
//! every test skips cleanly when they are absent (test names end in
//! `_external`).
//!
//! The 48 kHz and 16 kHz stages are fed the *oracle's own* resampled signals
//! so that these numbers measure the DSP port alone (plain float64 pipeline).

use super::common::*;
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::path::PathBuf;
use xsr_metrics::audio::decode_file;
use xsr_metrics::tier16::stage16;
use xsr_metrics::tier48::{stage48, CLOCK_HOPS_MS, TILE_HOPS_MS};

const TOL: f64 = 1e-6;

fn golden_available() -> bool {
    PathBuf::from(GOLDEN_ROOT).join("clips").is_dir()
}

#[test]
fn decode_and_stage_parity_on_real_clips_external() {
    if !golden_available() {
        eprintln!("SKIP decode_and_stage_parity_on_real_clips_external: golden dir absent");
        return;
    }
    let g = fixture("clip_golden.json");
    let mut w = Worst::default();
    let mut checked = 0;
    for (key, c) in g.as_object().into_iter().flatten() {
        let eid = c["engine"].as_str().unwrap_or("");
        let uid = c["uid"].as_str().unwrap_or("");
        let file = c["file"].as_str().unwrap_or("");
        let audio = PathBuf::from(EXTERNAL_ROOT)
            .join("bench_wavs")
            .join(eid)
            .join(file);
        let gd = PathBuf::from(GOLDEN_ROOT).join("clips").join(eid);
        let (Some(y48), Some(y16)) = (
            read_f64_le(&gd.join(format!("{uid}.y48.f64"))),
            read_f64_le(&gd.join(format!("{uid}.y16.f64"))),
        ) else {
            eprintln!("SKIP {key}: golden signals absent");
            continue;
        };
        if !audio.is_file() {
            eprintln!("SKIP {key}: audio absent");
            continue;
        }
        // decoded samples are bit-identical to soundfile's float64 read
        let d = decode_file(&audio).expect("decode");
        let bytes: Vec<u8> = d.samples.iter().flat_map(|v| v.to_le_bytes()).collect();
        assert_eq!(
            format!("{:x}", Sha256::digest(&bytes)),
            c["decoded_sha256"].as_str().unwrap_or(""),
            "{key}: decoded samples hash"
        );
        assert_eq!(d.sr as u64, c["sr"].as_u64().unwrap_or(0));

        let want = &c["worker"];
        let s48 = stage48(&y48);
        for (i, (label, _)) in CLOCK_HOPS_MS.iter().enumerate() {
            w.check(
                &format!("{key}.clk[{label}]"),
                s48.clk[i],
                want["clk_48"][*label].as_f64().unwrap_or(f64::NAN),
                TOL,
            );
        }
        let env: Vec<f64> = s48.env_seg.iter().map(|&v| f64::from(v)).collect();
        w.check_summary(&format!("{key}.env"), &env, &want["env_48_seg"], TOL);
        for (i, (label, _)) in TILE_HOPS_MS.iter().enumerate() {
            let t = &s48.tiles[i];
            assert_eq!(
                t.rows as u64,
                want["tiles_48"][*label]["rows"].as_u64().unwrap_or(0),
                "{key} tiles rows"
            );
            let dd: Vec<f64> = t.data.iter().map(|&v| f64::from(v)).collect();
            w.check_summary(
                &format!("{key}.tiles[{label}]"),
                &dd,
                &want["tiles_48"][*label],
                TOL,
            );
        }
        let ft = &want["fric_tract"];
        for (name, got) in [
            ("fric_hf", s48.fric.fric_hf),
            ("tract_tilt", s48.fric.tract_tilt),
            ("tract_sharp", s48.fric.tract_sharp),
            ("nasal_mean", s48.fric.nasal_mean),
            ("nasal_std", s48.fric.nasal_std),
            ("nasal_flux", s48.fric.nasal_flux),
        ] {
            match (got, ft.get(name).and_then(Value::as_f64)) {
                (Some(a), Some(b)) => w.check(&format!("{key}.{name}"), a, b, TOL),
                (None, None) => {}
                (a, b) => panic!("{key}.{name}: presence mismatch rust={a:?} oracle={b:?}"),
            }
        }

        let s16 = stage16(&y16);
        w.check_opt(&format!("{key}.psht"), s16.psht, &want["psht"], TOL);
        w.check_opt(&format!("{key}.mid_sh"), s16.mid_sh, &want["mid_sh"], TOL);
        w.check_opt(
            &format!("{key}.jitter"),
            s16.cycle_jitter_pct,
            &want["cycle_jitter_pct"],
            TOL,
        );
        w.check_opt(
            &format!("{key}.shimmer"),
            s16.cycle_shimmer_db,
            &want["cycle_shimmer_db"],
            TOL,
        );
        w.check_opt(
            &format!("{key}.mod"),
            s16.mod_gt_12_5hz,
            &want["mod_gt_12_5hz"],
            TOL,
        );
        w.check_summary(&format!("{key}.lpr_lk"), &s16.lpr_lk, &want["lpr_lk"], TOL);
        w.check_summary(
            &format!("{key}.lpr_pvar"),
            &s16.lpr_pvar,
            &want["lpr_pvar"],
            TOL,
        );
        w.check_summary(
            &format!("{key}.lpr_asym"),
            &s16.lpr_asym,
            &want["lpr_asym"],
            TOL,
        );
        w.check_summary(
            &format!("{key}.t_act"),
            &s16.t_act.data,
            &want["t_act"],
            TOL,
        );
        w.check_summary(
            &format!("{key}.bp_vs"),
            &s16.bp_vs.data,
            &want["bp_vs"],
            TOL,
        );
        let r20: Vec<f64> = want["onset_r20"]
            .as_array()
            .cloned()
            .unwrap_or_default()
            .iter()
            .filter_map(Value::as_f64)
            .collect();
        assert_eq!(s16.onset_r20.len(), r20.len(), "{key}: onset count");
        for (i, (a, b)) in s16.onset_r20.iter().zip(&r20).enumerate() {
            w.check(&format!("{key}.r20[{i}]"), *a, *b, TOL);
        }
        checked += 1;
    }
    w.report("real clips (oracle-resampled inputs)");
    w.report_by_measure("real clips (oracle-resampled inputs)");
    println!(
        "clips checked: {checked}, worst relative error {:.3e}",
        w.max()
    );
}
