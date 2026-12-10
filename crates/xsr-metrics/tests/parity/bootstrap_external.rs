//! Bootstrap parity: the 200 per-draw input vectors of
//! `compute_bootstrap_ci_v6` (recorded by spying on `compute_v6_super_loss`)
//! against `bootstrap_draws`, fed with the oracle's resampled signals.
//! The oracle accumulates the tile Gram matrices in float32, so the tile
//! input is held to a looser 2e-5 relative bound; all others to 1e-6 (they
//! are float64 end to end).

use super::common::*;
use super::engine_external::{anchor_set_for, measure_oracle_signals};
use std::path::PathBuf;
use xsr_metrics::bootstrap::{bootstrap_draws, BOOTSTRAP_N_BOOT, BOOTSTRAP_SEED};

fn run(eid: &str) {
    let p = PathBuf::from(GOLDEN_ROOT)
        .join("engine")
        .join(format!("{eid}.boot.json"));
    let Some(want) = std::fs::read_to_string(&p)
        .ok()
        .and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok())
    else {
        eprintln!("SKIP bootstrap {eid}: golden absent");
        return;
    };
    let (Some(set), Some((_uids, results))) = (anchor_set_for(eid), measure_oracle_signals(eid))
    else {
        return;
    };
    let clips: Vec<_> = results.into_iter().filter_map(Result::ok).collect();
    let t0 = std::time::Instant::now();
    let draws = bootstrap_draws(&clips, &set, BOOTSTRAP_N_BOOT, BOOTSTRAP_SEED);
    println!(
        "{eid}: {} bootstrap draws in {:.1}s",
        draws.len(),
        t0.elapsed().as_secs_f64()
    );
    let wd = want["draws"].as_array().cloned().unwrap_or_default();
    assert_eq!(draws.len(), wd.len(), "draw count");
    let mut w = Worst::default();
    for (b, (d, o)) in draws.iter().zip(&wd).enumerate() {
        let tile_tol = 2e-5;
        w.check(
            &format!("draw{b}.tile"),
            d.max_tile_8pc_hop_sweep_pct,
            o["max_tile_8pc_hop_sweep_pct"].as_f64().unwrap_or(f64::NAN),
            tile_tol,
        );
        let t = 1e-6;
        w.check(
            &format!("draw{b}.env"),
            d.max_env_prom_db_60_250hz,
            o["max_env_prom_db_60_250hz"].as_f64().unwrap_or(f64::NAN),
            t,
        );
        w.check(
            &format!("draw{b}.clock"),
            d.max_clock_s_hop_sweep,
            o["max_clock_s_hop_sweep"].as_f64().unwrap_or(f64::NAN),
            t,
        );
        w.check(
            &format!("draw{b}.pct_bp"),
            d.pct_bandpass_dist,
            o["pct_bandpass_dist"].as_f64().unwrap_or(f64::NAN),
            t,
        );
        w.check(
            &format!("draw{b}.micro"),
            d.glottal_micro_dist,
            o["glottal_micro_dist"].as_f64().unwrap_or(f64::NAN),
            t,
        );
        w.check(
            &format!("draw{b}.fric"),
            d.fric_erb_dist,
            o["fric_erb_dist"].as_f64().unwrap_or(f64::NAN),
            t,
        );
        for (name, got, key) in [
            ("psht", d.psht_periodicity_2_4k, "psht_periodicity_2_4k"),
            (
                "msh",
                d.midband_cepstral_sharpness,
                "midband_cepstral_sharpness",
            ),
            ("r20", d.onset_rise20_ms_med, "onset_rise20_ms_med"),
            ("pre", d.onset_pre_echo_db_med, "onset_pre_echo_db_med"),
            ("mod", d.mod_gt_12_5hz_share, "mod_gt_12_5hz_share"),
        ] {
            w.check(
                &format!("draw{b}.{name}"),
                got.unwrap_or(f64::NAN),
                o[key].as_f64().unwrap_or(f64::NAN),
                t,
            );
        }
    }
    w.report(&format!("{eid} bootstrap draws"));
}

#[test]
fn kitten_nano_bootstrap_draws_external() {
    run("kitten_nano");
}

#[test]
fn librittsr_loco_bootstrap_draws_external() {
    run("real_human_librittsr_24k");
}
