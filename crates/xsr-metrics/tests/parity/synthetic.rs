//! Kernel parity on deterministic integer-generated signals: no external data.
//! Expected values come from `tests/fixtures/synthetic_golden.json`
//! (written by the oracle harness `tests/fixtures/oracle_dump.py`).

use super::common::*;
use serde_json::Value;
use xsr_metrics::synth::{synth_i16, to_f64};
use xsr_metrics::tier16::stage16;
use xsr_metrics::tier48::{stage48, TILE_HOPS_MS};

const TOL: f64 = 1e-6;

fn unit_rms(y: &[f64]) -> Vec<f64> {
    let sq: Vec<f64> = y.iter().map(|v| v * v).collect();
    let rms = (xsr_metrics::npcompat::np_mean(&sq) + 1e-16).sqrt();
    y.iter().map(|v| v / rms * 0.1).collect()
}

fn mat_rows(m: &xsr_metrics::tier16::Mat12) -> usize {
    m.rows()
}

fn check_stage16(w: &mut Worst, tag: &str, y: &[f64], want: &Value) {
    let s = stage16(&unit_rms(y));
    w.check_opt(&format!("{tag}.psht"), s.psht, &want["psht"], TOL);
    w.check_opt(&format!("{tag}.mid_sh"), s.mid_sh, &want["mid_sh"], TOL);
    w.check_opt(
        &format!("{tag}.jitter"),
        s.cycle_jitter_pct,
        &want["cycle_jitter_pct"],
        TOL,
    );
    w.check_opt(
        &format!("{tag}.shimmer"),
        s.cycle_shimmer_db,
        &want["cycle_shimmer_db"],
        TOL,
    );
    w.check_opt(
        &format!("{tag}.mod"),
        s.mod_gt_12_5hz,
        &want["mod_gt_12_5hz"],
        TOL,
    );
    w.check_summary(&format!("{tag}.lpr_lk"), &s.lpr_lk, &want["lpr_lk"], TOL);
    w.check_summary(&format!("{tag}.lpr_cr"), &s.lpr_cr, &want["lpr_cr"], TOL);
    w.check_summary(
        &format!("{tag}.lpr_pvar"),
        &s.lpr_pvar,
        &want["lpr_pvar"],
        TOL,
    );
    w.check_summary(
        &format!("{tag}.lpr_asym"),
        &s.lpr_asym,
        &want["lpr_asym"],
        TOL,
    );
    let r20: Vec<f64> = want["onset_r20"]
        .as_array()
        .cloned()
        .unwrap_or_default()
        .iter()
        .filter_map(Value::as_f64)
        .collect();
    let pre: Vec<f64> = want["onset_pre"]
        .as_array()
        .cloned()
        .unwrap_or_default()
        .iter()
        .filter_map(Value::as_f64)
        .collect();
    assert_eq!(s.onset_r20.len(), r20.len(), "{tag}: onset count");
    for (i, (a, b)) in s.onset_r20.iter().zip(&r20).enumerate() {
        w.check(&format!("{tag}.r20[{i}]"), *a, *b, TOL);
    }
    for (i, (a, b)) in s.onset_pre.iter().zip(&pre).enumerate() {
        w.check(&format!("{tag}.pre[{i}]"), *a, *b, TOL);
    }
    for (name, m) in [
        ("t_act", &s.t_act),
        ("t_prev", &s.t_prev),
        ("t_next", &s.t_next),
        ("bp_vs", &s.bp_vs),
        ("bp_vf", &s.bp_vf),
    ] {
        assert_eq!(
            mat_rows(m) as u64,
            want[name]["rows"].as_u64().unwrap_or(0),
            "{tag}.{name} rows"
        );
        w.check_summary(&format!("{tag}.{name}"), &m.data, &want[name], TOL);
    }
}

fn check_stage48(w: &mut Worst, tag: &str, y: &[f64], want: &Value) {
    let s = stage48(y);
    for (i, (label, _)) in xsr_metrics::tier48::CLOCK_HOPS_MS.iter().enumerate() {
        w.check(
            &format!("{tag}.clk[{label}]"),
            s.clk[i],
            want["clk_48"][*label].as_f64().unwrap_or(f64::NAN),
            TOL,
        );
    }
    let env: Vec<f64> = s.env_seg.iter().map(|&v| f64::from(v)).collect();
    w.check_summary(&format!("{tag}.env_seg"), &env, &want["env_48_seg"], TOL);
    for (i, (label, _)) in TILE_HOPS_MS.iter().enumerate() {
        let t = &s.tiles[i];
        assert_eq!(
            t.rows as u64,
            want["tiles_48"][*label]["rows"].as_u64().unwrap_or(0),
            "{tag}.tiles[{label}] rows"
        );
        let d: Vec<f64> = t.data.iter().map(|&v| f64::from(v)).collect();
        w.check_summary(
            &format!("{tag}.tiles[{label}]"),
            &d,
            &want["tiles_48"][*label],
            TOL,
        );
    }
    let ft = &want["fric_tract"];
    if let Some(v) = &s.fric.fric_shape {
        let exp: Vec<f64> = ft["fric_shape"]
            .as_array()
            .cloned()
            .unwrap_or_default()
            .iter()
            .filter_map(Value::as_f64)
            .collect();
        assert_eq!(v.len(), exp.len());
        for (i, (a, b)) in v.iter().zip(&exp).enumerate() {
            w.check(&format!("{tag}.fric_shape[{i}]"), *a, *b, 1e-6);
        }
    } else {
        assert!(
            ft.get("fric_shape").is_none(),
            "{tag}: oracle has fric_shape"
        );
    }
    for (name, got) in [
        ("fric_hf", s.fric.fric_hf),
        ("tract_tilt", s.fric.tract_tilt),
        ("tract_sharp", s.fric.tract_sharp),
        ("nasal_mean", s.fric.nasal_mean),
        ("nasal_std", s.fric.nasal_std),
        ("nasal_flux", s.fric.nasal_flux),
    ] {
        match (got, ft.get(name).and_then(Value::as_f64)) {
            (Some(a), Some(b)) => w.check(&format!("{tag}.{name}"), a, b, 1e-6),
            (None, None) => {}
            (a, b) => panic!("{tag}.{name}: presence mismatch rust={a:?} oracle={b:?}"),
        }
    }
    for (ki, k) in ["1", "2", "4", "8"].iter().enumerate() {
        match (
            s.fric.pool_stds[ki],
            ft["pool_stds"].get(*k).and_then(Value::as_f64),
        ) {
            (Some(a), Some(b)) => w.check(&format!("{tag}.pool{k}"), a, b, 1e-6),
            (None, None) => {}
            (a, b) => panic!("{tag}.pool{k}: presence mismatch rust={a:?} oracle={b:?}"),
        }
    }
    if let Some(c) = &s.fric.tract_cep {
        let exp: Vec<f64> = ft["tract_cep"]
            .as_array()
            .cloned()
            .unwrap_or_default()
            .iter()
            .filter_map(Value::as_f64)
            .collect();
        for (i, (a, b)) in c.iter().zip(&exp).enumerate() {
            w.check(&format!("{tag}.tract_cep[{i}]"), *a, *b, 1e-6);
        }
    }
}

#[test]
fn synthetic_signal_hashes_match_python() {
    let g = fixture("synthetic_golden.json");
    use sha2::{Digest, Sha256};
    for (name, kind, sr, secs, seed) in [
        ("sp16", 0, 16000, 4.0, 12345u64),
        ("sp48", 0, 48000, 4.0, 777),
        ("ck48", 1, 48000, 4.0, 4242),
        ("ck16", 1, 16000, 4.0, 99),
    ] {
        let x = synth_i16(kind, sr, secs, seed);
        let bytes: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();
        let h = format!("{:x}", Sha256::digest(&bytes));
        assert_eq!(
            h,
            g["signals"][name]["i16_sha256"].as_str().unwrap_or(""),
            "{name}"
        );
    }
}

#[test]
fn stage16_matches_oracle_on_synthetic_16k() {
    let g = fixture("synthetic_golden.json");
    let mut w = Worst::default();
    for (name, kind, seed) in [("sp16", 0, 12345u64), ("ck16", 1, 99)] {
        let y = to_f64(&synth_i16(kind, 16000, 4.0, seed));
        check_stage16(&mut w, name, &y, &g["signals"][name]["worker"]);
    }
    w.report("stage16 synthetic");
    w.report_by_measure("stage16 synthetic");
}

#[test]
fn stage48_matches_oracle_on_synthetic_48k() {
    let g = fixture("synthetic_golden.json");
    let mut w = Worst::default();
    for (name, kind, seed) in [("sp48", 0, 777u64), ("ck48", 1, 4242)] {
        let y = to_f64(&synth_i16(kind, 48000, 4.0, seed));
        check_stage48(&mut w, name, &y, &g["signals"][name]["worker"]);
    }
    w.report("stage48 synthetic");
    w.report_by_measure("stage48 synthetic");
}
