//! `xsr-metrics <wav-dir> --anchors <bank.json>`: print the
//! `tier_a_common_band` object (the 11 signal inputs plus diagnostics) that the
//! benchmark receipts carry.  Diagnostics, drops and timings go to stderr.

use std::path::PathBuf;
use std::process::ExitCode;
use xsr_metrics::anchors::{AnchorBank, AnchorSet};
use xsr_metrics::bootstrap::{bootstrap_draws, BOOTSTRAP_N_BOOT, BOOTSTRAP_SEED};
use xsr_metrics::engine::{evaluate_engine, loco_corpus_for, EngineOptions};
use xsr_metrics::resample::KaiserSincResampler;

fn usage() -> ExitCode {
    eprintln!(
        "usage: xsr-metrics <wav-dir> --anchors <human_ref_profiles_v6.json> \\\n\
         \t[--engine-id ID] [--exclude-corpus librittsr|hifitts|none] [--max-clips N] [--workers N] \\\n\
         \t[--bootstrap] [--full] [--allow-unpinned-bank]\n\
         Prints the tier_a_common_band JSON object on stdout."
    );
    ExitCode::from(2)
}

fn main() -> ExitCode {
    let mut args = std::env::args().skip(1);
    let mut dir: Option<PathBuf> = None;
    let mut anchors: Option<PathBuf> = None;
    let mut engine_id: Option<String> = None;
    let mut exclude: Option<Option<String>> = None;
    let mut opts = EngineOptions::default();
    let mut do_boot = false;
    let mut unpinned = false;
    let mut full = false;
    while let Some(a) = args.next() {
        match a.as_str() {
            "--anchors" => anchors = args.next().map(PathBuf::from),
            "--engine-id" => engine_id = args.next(),
            "--exclude-corpus" => {
                exclude = args
                    .next()
                    .map(|v| if v == "none" { None } else { Some(v) });
            }
            "--max-clips" => {
                opts.max_clips = args.next().and_then(|v| v.parse().ok()).unwrap_or(100)
            }
            "--workers" => opts.workers = args.next().and_then(|v| v.parse().ok()).unwrap_or(8),
            "--bootstrap" => do_boot = true,
            "--full" => full = true,
            "--allow-unpinned-bank" => unpinned = true,
            "-h" | "--help" => return usage(),
            s if !s.starts_with('-') && dir.is_none() => dir = Some(PathBuf::from(s)),
            _ => return usage(),
        }
    }
    let (Some(dir), Some(anchors)) = (dir, anchors) else {
        return usage();
    };
    let id = engine_id.unwrap_or_else(|| {
        dir.file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("engine")
            .to_string()
    });
    opts.exclude_corpus = match exclude {
        Some(e) => e,
        None => loco_corpus_for(&id),
    };
    let t0 = std::time::Instant::now();
    let bank = match if unpinned {
        AnchorBank::load(&anchors)
    } else {
        AnchorBank::load_pinned(&anchors)
    } {
        Ok(b) => b,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::from(1);
        }
    };
    let set = match AnchorSet::new(&bank, opts.exclude_corpus.as_deref()) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::from(1);
        }
    };
    let rs = KaiserSincResampler::new();
    let res = match evaluate_engine(&id, &dir, &opts, &set, &rs) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::from(1);
        }
    };
    eprintln!(
        "{id}: n={} archive_sr={} total_audio={:.2}s anchors={} ({}), anchor_set_sha256={} [{:.1}s]",
        res.n_utts,
        res.archive_sr_hz,
        res.total_audio_sec,
        res.distances.n_anchor_speakers,
        res.distances.anchor_corpus_ids.join(","),
        res.distances.anchor_set_sha256,
        t0.elapsed().as_secs_f64()
    );
    for d in &res.dropped {
        eprintln!("dropped {}: {}", d.uid, d.reason);
    }
    let ta = res.tier_a_common_band();
    let mut out = ta.clone();
    if do_boot {
        let draws = bootstrap_draws(&res.clips, &set, BOOTSTRAP_N_BOOT, BOOTSTRAP_SEED);
        eprintln!(
            "bootstrap: {} draws [{:.1}s]",
            draws.len(),
            t0.elapsed().as_secs_f64()
        );
        if let Some(o) = out.as_object_mut() {
            let rows: Vec<serde_json::Value> = draws
                .iter()
                .map(|d| {
                    serde_json::json!({
                        "max_tile_8pc_hop_sweep_pct": d.max_tile_8pc_hop_sweep_pct,
                        "max_env_prom_db_60_250hz": d.max_env_prom_db_60_250hz,
                        "max_clock_s_hop_sweep": d.max_clock_s_hop_sweep,
                        "glottal_micro_dist": d.glottal_micro_dist,
                        "onset_rise20_ms_med": d.onset_rise20_ms_med,
                        "onset_pre_echo_db_med": d.onset_pre_echo_db_med,
                        "pct_bandpass_dist": d.pct_bandpass_dist,
                        "psht_periodicity_2_4k": d.psht_periodicity_2_4k,
                        "midband_cepstral_sharpness": d.midband_cepstral_sharpness,
                        "fric_erb_dist": d.fric_erb_dist,
                        "mod_gt_12_5hz_share": d.mod_gt_12_5hz_share,
                    })
                })
                .collect();
            o.insert("_bootstrap_draws".into(), serde_json::Value::Array(rows));
        }
    }
    let payload = if full {
        serde_json::json!({
            "engine_id": id,
            "n_utts": res.n_utts,
            "total_audio_sec": res.total_audio_sec,
            "archive_sr_hz": res.archive_sr_hz,
            "lead_silence_ms_med": res.lead_silence_ms_med,
            "anchor_set_sha256": res.distances.anchor_set_sha256,
            "anchor_corpus_ids": res.distances.anchor_corpus_ids,
            "n_anchor_speakers": res.distances.n_anchor_speakers,
            "dropped": res.dropped.iter().map(|d| serde_json::json!({"uid": d.uid, "reason": d.reason.to_string()})).collect::<Vec<_>>(),
            "tier_a_common_band": out,
        })
    } else {
        out
    };
    match serde_json::to_string_pretty(&payload) {
        Ok(s) => {
            println!("{s}");
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::from(1)
        }
    }
}
