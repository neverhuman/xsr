//! Engine-level aggregation over the canonical clips
//! (`evaluate_engine_audio_v6`, `_aggregate_fric_tract`,
//! `_pct_bandpass_vec_from_velocities`, `select_canonical_clips`).

use crate::anchors::{human_distances, AnchorSet, Distances, Profile};
use crate::audio::decode_file;
use crate::clip::{measure_clip, ClipMeasure};
use crate::error::{DropReason, Dropped, MetricsError};
use crate::linalg::gram;
use crate::npcompat::*;
use crate::resample::Resampler;
use crate::rowops::{col_means, col_stds};
use crate::tier16::Mat12;
use crate::tier48::{
    envelope_prominence, tile_8pc, EnvProm, FricTract, Tiles, CLOCK_HOPS_MS, TILE_HOPS_MS,
};
use serde_json::{json, Map, Value};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

/// Compiled-in copy of `benchmarks/v6/dev_clean100_cased_ids.txt` (594ad86).
pub const CANONICAL_IDS: &str = include_str!("dev_clean100_cased_ids.txt");

pub fn canonical_ids() -> Vec<String> {
    CANONICAL_IDS
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .map(String::from)
        .collect()
}

/// Files of an engine directory as the oracle's `discover_local_wav_sources`
/// sees them: `*.flac` if at least 5 exist, else `*.wav`.
pub fn discover_clips(dir: &Path) -> Result<Vec<PathBuf>, MetricsError> {
    let rd = std::fs::read_dir(dir).map_err(|e| MetricsError::Io {
        path: dir.to_path_buf(),
        source: e,
    })?;
    let mut flac = Vec::new();
    let mut wav = Vec::new();
    for ent in rd.flatten() {
        let p = ent.path();
        match p
            .extension()
            .and_then(|e| e.to_str())
            .map(str::to_ascii_lowercase)
            .as_deref()
        {
            Some("flac") => flac.push(p),
            Some("wav") => wav.push(p),
            _ => {}
        }
    }
    let mut v = if flac.len() >= 5 { flac } else { wav };
    v.sort();
    Ok(v)
}

/// `select_canonical_clips`.
pub fn select_canonical_clips(
    paths: &[PathBuf],
    max_clips: usize,
    wav_dir: Option<&Path>,
    canon_ids: &[String],
) -> Vec<PathBuf> {
    let stem = |p: &PathBuf| {
        p.file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_string()
    };
    let by_stem: std::collections::HashMap<String, &PathBuf> =
        paths.iter().map(|p| (stem(p), p)).collect();
    if let Some(d) = wav_dir {
        if let Ok(txt) = std::fs::read_to_string(d.join("uids.txt")) {
            let matched: Vec<PathBuf> = txt
                .lines()
                .map(str::trim)
                .filter(|l| !l.is_empty())
                .filter_map(|u| by_stem.get(u).map(|p| (*p).clone()))
                .collect();
            if !matched.is_empty() {
                return matched.into_iter().take(max_clips).collect();
            }
        }
    }
    if !canon_ids.is_empty() {
        let matched: Vec<PathBuf> = canon_ids
            .iter()
            .filter_map(|u| by_stem.get(u).map(|p| (*p).clone()))
            .collect();
        if matched.len() >= 10.min(paths.len()) {
            return matched.into_iter().take(max_clips).collect();
        }
    }
    let mut v = paths.to_vec();
    v.sort();
    v.truncate(max_clips);
    v
}

// ---------------------------------------------------------------------------
// aggregation
// ---------------------------------------------------------------------------

fn med_round(vals: &[f64], nd: usize) -> Option<f64> {
    if vals.is_empty() {
        None
    } else {
        Some(py_round(np_median(vals), nd))
    }
}

fn finite(v: impl Iterator<Item = f64>) -> Vec<f64> {
    v.filter(|x| x.is_finite()).collect()
}

fn concat_rows(ms: &[&Mat12]) -> Vec<f64> {
    ms.iter().flat_map(|m| m.data.iter().cloned()).collect()
}

/// `(X - mean) / (std + 1e-8)` column-standardised copy of a `rows x 12` matrix.
fn standardise12(x: &[f64], rows: usize) -> Vec<f64> {
    let mean = col_means(x, rows, 12);
    let sd = col_stds(x, rows, 12);
    let mut z = vec![0.0; x.len()];
    for r in 0..rows {
        for c in 0..12 {
            z[r * 12 + c] = (x[r * 12 + c] - mean[c]) / (sd[c] + 1e-8);
        }
    }
    z
}

fn triu12(m: &[f64]) -> Vec<f64> {
    let mut v = Vec::with_capacity(66);
    for i in 0..12 {
        for j in i + 1..12 {
            v.push(m[i * 12 + j]);
        }
    }
    v
}

/// `_pct_bandpass_vec_from_velocities` (156-dim, rounded to 5 decimals).
pub fn pct_bandpass_vec(vs_list: &[&Mat12], vf_list: &[&Mat12]) -> Vec<f64> {
    if vs_list.is_empty() || vf_list.is_empty() {
        return vec![0.0; 156];
    }
    let vs = concat_rows(vs_list);
    let vf = concat_rows(vf_list);
    let n = vs.len() / 12;
    if n < 8 || vf.len() != vs.len() {
        return vec![0.0; 156];
    }
    let (mu_s, mu_f) = (col_means(&vs, n, 12), col_means(&vf, n, 12));
    let sd_s: Vec<f64> = col_stds(&vs, n, 12).iter().map(|s| s + 1e-8).collect();
    let sd_f: Vec<f64> = col_stds(&vf, n, 12).iter().map(|s| s + 1e-8).collect();
    let mut zs = vec![0.0; n * 12];
    let mut zf = vec![0.0; n * 12];
    for r in 0..n {
        for c in 0..12 {
            zs[r * 12 + c] = (vs[r * 12 + c] - mu_s[c]) / sd_s[c];
            zf[r * 12 + c] = (vf[r * 12 + c] - mu_f[c]) / sd_f[c];
        }
    }
    let nf = n as f64;
    let cs: Vec<f64> = gram(&zs, n, 12)
        .iter()
        .map(|v| (v / nf).clamp(-1.0, 1.0))
        .collect();
    let cf: Vec<f64> = gram(&zf, n, 12)
        .iter()
        .map(|v| (v / nf).clamp(-1.0, 1.0))
        .collect();
    let prod: Vec<f64> = zs.iter().zip(&zf).map(|(a, b)| a * b).collect();
    let cross: Vec<f64> = col_means(&prod, n, 12)
        .iter()
        .map(|v| v.clamp(-1.0, 1.0))
        .collect();
    let e_ratio: Vec<f64> = (0..12)
        .map(|c| ((sd_f[c] + 1e-6) / (sd_s[c] + 1e-6)).ln())
        .collect();
    let mut vec = triu12(&cs);
    vec.extend(triu12(&cf));
    vec.extend(cross);
    vec.extend(e_ratio);
    vec.iter().map(|&x| py_round(x, 5)).collect()
}

/// Fields of `_aggregate_fric_tract`.
#[derive(Debug, Clone)]
pub struct FricAgg {
    pub fric_erb_shape: Vec<f64>,
    pub fric_pool_std_db: [f64; 4],
    pub fric_hf_ratio_db: f64,
    pub tract_tilt_db: f64,
    pub tract_sharpness: f64,
    pub tract_cep_mean: Vec<f64>,
    pub nasal_mean: f64,
    pub nasal_std: f64,
    pub nasal_flux_std: f64,
}

/// `_aggregate_fric_tract` (rounds exactly as the oracle does).
pub fn aggregate_fric_tract(clip_ft: &[&FricTract]) -> FricAgg {
    let nb = crate::tier48::erb_fb().1;
    let shape_rows: Vec<&Vec<f64>> = clip_ft
        .iter()
        .filter_map(|d| d.fric_shape.as_ref())
        .collect();
    let fric_shape: Vec<f64> = if shape_rows.is_empty() {
        vec![0.0; nb]
    } else {
        let flat: Vec<f64> = shape_rows.iter().flat_map(|r| r.iter().cloned()).collect();
        col_means(&flat, shape_rows.len(), nb)
            .iter()
            .map(|&x| py_round(x, 4))
            .collect()
    };
    let mut pools = [0.0; 4];
    for (k, slot) in pools.iter_mut().enumerate() {
        let v: Vec<f64> = clip_ft.iter().filter_map(|d| d.pool_stds[k]).collect();
        *slot = med_round(&v, 4).unwrap_or(0.0);
    }
    let collect = |f: fn(&FricTract) -> Option<f64>| -> Vec<f64> {
        clip_ft.iter().filter_map(|d| f(d)).collect()
    };
    let cep_rows: Vec<&Vec<f64>> = clip_ft
        .iter()
        .filter_map(|d| d.tract_cep.as_ref())
        .collect();
    let tract_cep_mean = if cep_rows.is_empty() {
        vec![0.0; 32]
    } else {
        let flat: Vec<f64> = cep_rows.iter().flat_map(|r| r.iter().cloned()).collect();
        col_means(&flat, cep_rows.len(), 32)
            .iter()
            .map(|&x| py_round(x, 5))
            .collect()
    };
    FricAgg {
        fric_erb_shape: fric_shape,
        fric_pool_std_db: pools,
        fric_hf_ratio_db: med_round(&collect(|d| d.fric_hf), 3).unwrap_or(-20.0),
        tract_tilt_db: med_round(&collect(|d| d.tract_tilt), 3).unwrap_or(0.0),
        tract_sharpness: med_round(&collect(|d| d.tract_sharp), 4).unwrap_or(0.0),
        tract_cep_mean,
        nasal_mean: med_round(&collect(|d| d.nasal_mean), 4).unwrap_or(0.0),
        nasal_std: med_round(&collect(|d| d.nasal_std), 4).unwrap_or(0.0),
        nasal_flux_std: med_round(&collect(|d| d.nasal_flux), 4).unwrap_or(0.0),
    }
}

/// The `tier_a` block of `evaluate_engine_audio_v6` (signal measurements and
/// diagnostics that fall out for free), before the human distances are merged.
#[derive(Debug, Clone)]
pub struct TierA {
    pub clock_s_10ms: f64,
    pub max_clock_s_hop_sweep: f64,
    pub worst_clock_hop_ms: f64,
    pub env_100hz_db: f64,
    pub env_200hz_db: f64,
    pub env_300hz_db: f64,
    pub max_env_prom_db_60_250hz: f64,
    pub peak_env_freq_hz: f64,
    pub tile_8pc_10ms_pct: f64,
    pub max_tile_8pc_hop_sweep_pct: f64,
    pub psht_periodicity_2_4k: Option<f64>,
    pub midband_cepstral_sharpness: Option<f64>,
    pub onset_rise20_ms_med: Option<f64>,
    pub onset_pre_echo_db_med: Option<f64>,
    pub lpc_phase_var_med: Option<f64>,
    pub glottal_asym_med: Option<f64>,
    pub cycle_jitter_pct_med: Option<f64>,
    pub cycle_shimmer_db_med: Option<f64>,
    pub mod_gt_12_5hz_share: Option<f64>,
}

/// Aggregated engine profile and tier-A block.
pub struct Aggregate {
    pub profile: Profile,
    pub tier_a: TierA,
}

/// Aggregate per-clip measurements exactly as `evaluate_engine_audio_v6` does.
pub fn aggregate(clips: &[ClipMeasure]) -> Aggregate {
    // clock sweep
    let mut clk_meds = [0.0; 8];
    for (i, m) in clk_meds.iter_mut().enumerate() {
        let v: Vec<f64> = clips.iter().map(|c| c.s48.clk[i]).collect();
        *m = py_round(np_median(&v), 5);
    }
    let mut best = 0;
    for i in 1..8 {
        if clk_meds[i] > clk_meds[best] {
            best = i;
        }
    }
    let psht_vals = finite(clips.iter().map(|c| c.s16.psht));
    let msh_vals = finite(clips.iter().map(|c| c.s16.mid_sh));
    let psht_med = if psht_vals.is_empty() {
        None
    } else {
        Some(py_round(np_median(&psht_vals).clamp(0.0, 1.0), 4))
    };
    let mid_sh_med = if msh_vals.is_empty() {
        None
    } else {
        Some(py_round(np_median(&msh_vals).max(0.0), 3))
    };

    let t_act: Vec<&Mat12> = clips
        .iter()
        .map(|c| &c.s16.t_act)
        .filter(|m| m.rows() > 0)
        .collect();
    let c0_triu = if t_act.is_empty() {
        vec![0.0; 66]
    } else {
        let x = concat_rows(&t_act);
        let n = x.len() / 12;
        let z = standardise12(&x, n);
        let c: Vec<f64> = gram(&z, n, 12)
            .iter()
            .map(|v| (v / n.max(1) as f64).clamp(-1.0, 1.0))
            .collect();
        triu12(&c).iter().map(|&v| py_round(v, 5)).collect()
    };
    let t_prev: Vec<&Mat12> = clips
        .iter()
        .map(|c| &c.s16.t_prev)
        .filter(|m| m.rows() > 0)
        .collect();
    let t_next: Vec<&Mat12> = clips
        .iter()
        .map(|c| &c.s16.t_next)
        .filter(|m| m.rows() > 0)
        .collect();
    let c1_flat = if !t_prev.is_empty() && !t_next.is_empty() {
        let xp = concat_rows(&t_prev);
        let xn = concat_rows(&t_next);
        let n = xp.len() / 12;
        let zp = standardise12(&xp, n);
        let nn = xn.len() / 12;
        let zn = standardise12(&xn, nn);
        let mut c = vec![0.0; 144];
        for r in 0..n.min(nn) {
            for i in 0..12 {
                for j in 0..12 {
                    c[i * 12 + j] += zp[r * 12 + i] * zn[r * 12 + j];
                }
            }
        }
        c.iter()
            .map(|v| py_round((v / n.max(1) as f64).clamp(-1.0, 1.0), 5))
            .collect()
    } else {
        vec![0.0; 144]
    };

    let cat = |f: fn(&ClipMeasure) -> &Vec<f64>| -> Vec<f64> {
        clips.iter().flat_map(|c| f(c).iter().cloned()).collect()
    };
    let lk = cat(|c| &c.s16.lpr_lk);
    let cr = cat(|c| &c.s16.lpr_cr);
    let lpr_vec = if !lk.is_empty() && !cr.is_empty() {
        let s = sorted(&lk);
        [
            py_round(np_median(&lk), 4),
            py_round(quantile_sorted(&s, 0.75) - quantile_sorted(&s, 0.25), 4),
            py_round(quantile_sorted(&s, 0.90), 4),
            py_round(np_median(&cr), 4),
        ]
    } else {
        [0.0; 4]
    };
    let med4 = |v: Vec<f64>| {
        if v.is_empty() {
            None
        } else {
            Some(py_round(np_median(&v), 4))
        }
    };
    let lpc_phase_var_med = med4(cat(|c| &c.s16.lpr_pvar));
    let glottal_asym_med = med4(cat(|c| &c.s16.lpr_asym));
    let onset_rise20_ms_med = med4(cat(|c| &c.s16.onset_r20));
    let onset_pre_echo_db_med = med4(cat(|c| &c.s16.onset_pre));
    let cycle_jitter_pct_med = med4(finite(clips.iter().map(|c| c.s16.cycle_jitter_pct)));
    let cycle_shimmer_db_med = med4(finite(clips.iter().map(|c| c.s16.cycle_shimmer_db)));
    let mod_vals = finite(clips.iter().map(|c| c.s16.mod_gt_12_5hz));
    let mod_share = if mod_vals.is_empty() {
        None
    } else {
        Some(py_round(np_median(&mod_vals).clamp(0.0, 1.0), 4))
    };

    let bp_vs: Vec<&Mat12> = clips
        .iter()
        .map(|c| &c.s16.bp_vs)
        .filter(|m| m.rows() > 0)
        .collect();
    let bp_vf: Vec<&Mat12> = clips
        .iter()
        .map(|c| &c.s16.bp_vf)
        .filter(|m| m.rows() > 0)
        .collect();
    let pct_bp_vec = pct_bandpass_vec(&bp_vs, &bp_vf);

    let segs: Vec<&[f32]> = clips.iter().map(|c| c.s48.env_seg.as_slice()).collect();
    let env: EnvProm = envelope_prominence(&segs);
    let mut tile_by_hop = [0.0; 5];
    for (h, slot) in tile_by_hop.iter_mut().enumerate() {
        let tl: Vec<&Tiles> = clips.iter().map(|c| &c.s48.tiles[h]).collect();
        *slot = py_round(tile_8pc(&tl).0, 2);
    }
    let mut best_t = 0;
    for h in 1..5 {
        if tile_by_hop[h] > tile_by_hop[best_t] {
            best_t = h;
        }
    }
    let fts: Vec<&FricTract> = clips.iter().map(|c| &c.s48.fric).collect();
    let fa = aggregate_fric_tract(&fts);
    let profile = Profile {
        fric_erb_shape: fa.fric_erb_shape,
        fric_pool_std_db: fa.fric_pool_std_db,
        fric_hf_ratio_db: fa.fric_hf_ratio_db,
        tract_tilt_db: fa.tract_tilt_db,
        tract_sharpness: fa.tract_sharpness,
        tract_cep_mean: fa.tract_cep_mean,
        nasal_mean: fa.nasal_mean,
        nasal_std: fa.nasal_std,
        nasal_flux_std: fa.nasal_flux_std,
        pct_c0_triu: c0_triu,
        pct_c1_flat: c1_flat,
        pct_bandpass_slow_fast: pct_bp_vec,
        lpr_vec,
        psht_periodicity_2_4k: psht_med,
        midband_cepstral_sharpness: mid_sh_med,
        onset_rise20_ms: onset_rise20_ms_med,
        onset_pre_echo_db: onset_pre_echo_db_med,
        lpc_phase_var: lpc_phase_var_med,
        glottal_asym: glottal_asym_med,
        cycle_jitter_pct: cycle_jitter_pct_med,
        cycle_shimmer_db: cycle_shimmer_db_med,
        mod_gt_12_5hz_share: mod_share,
    };
    let tier_a = TierA {
        clock_s_10ms: clk_meds[1],
        max_clock_s_hop_sweep: clk_meds[best],
        worst_clock_hop_ms: CLOCK_HOPS_MS[best].0.parse().unwrap_or(0.0),
        env_100hz_db: env.env_100hz_db,
        env_200hz_db: env.env_200hz_db,
        env_300hz_db: env.env_300hz_db,
        max_env_prom_db_60_250hz: env.max_env_prom_db,
        peak_env_freq_hz: env.peak_env_freq_hz,
        tile_8pc_10ms_pct: tile_by_hop[1],
        max_tile_8pc_hop_sweep_pct: tile_by_hop[best_t],
        psht_periodicity_2_4k: psht_med,
        midband_cepstral_sharpness: mid_sh_med,
        onset_rise20_ms_med,
        onset_pre_echo_db_med,
        lpc_phase_var_med,
        glottal_asym_med,
        cycle_jitter_pct_med,
        cycle_shimmer_db_med,
        mod_gt_12_5hz_share: mod_share,
    };
    let _ = TILE_HOPS_MS;
    Aggregate { profile, tier_a }
}

/// Full result for one engine directory.
pub struct EngineResult {
    pub engine_id: String,
    pub n_utts: usize,
    pub total_audio_sec: f64,
    pub lead_silence_ms_med: f64,
    pub archive_sr_hz: u32,
    pub selected_uids: Vec<String>,
    pub dropped: Vec<Dropped>,
    pub clips: Vec<ClipMeasure>,
    pub agg: Aggregate,
    pub distances: Distances,
}

impl EngineResult {
    /// The `tier_a_common_band` object: the 11 scorer inputs plus the
    /// diagnostics that fall out of the same pass.
    pub fn tier_a_common_band(&self) -> Value {
        let t = &self.agg.tier_a;
        let d = &self.distances;
        let mut m = Map::new();
        let mut put = |k: &str, v: Value| {
            m.insert(k.to_string(), v);
        };
        put(
            "max_tile_8pc_hop_sweep_pct",
            json!(t.max_tile_8pc_hop_sweep_pct),
        );
        put(
            "max_env_prom_db_60_250hz",
            json!(t.max_env_prom_db_60_250hz),
        );
        put("max_clock_s_hop_sweep", json!(t.max_clock_s_hop_sweep));
        put("glottal_micro_dist", json!(d.glottal_micro_dist));
        put("onset_rise20_ms_med", json!(t.onset_rise20_ms_med));
        put("onset_pre_echo_db_med", json!(t.onset_pre_echo_db_med));
        put("pct_bandpass_dist", json!(d.pct_bandpass_dist));
        put("psht_periodicity_2_4k", json!(t.psht_periodicity_2_4k));
        put(
            "midband_cepstral_sharpness",
            json!(t.midband_cepstral_sharpness),
        );
        put("fric_erb_dist", json!(d.fric_erb_dist));
        put("mod_gt_12_5hz_share", json!(t.mod_gt_12_5hz_share));
        // diagnostics
        put("clock_s_10ms", json!(t.clock_s_10ms));
        put("worst_clock_hop_ms", json!(t.worst_clock_hop_ms));
        put("env_100hz_db", json!(t.env_100hz_db));
        put("env_200hz_db", json!(t.env_200hz_db));
        put("env_300hz_db", json!(t.env_300hz_db));
        put("peak_env_freq_hz", json!(t.peak_env_freq_hz));
        put("tile_8pc_10ms_pct", json!(t.tile_8pc_10ms_pct));
        put("tract_slope_dist", json!(d.tract_slope_dist));
        put("pct_joint_coupling_dist", json!(d.pct_joint_coupling_dist));
        put(
            "glottal_lpr_kurtosis_dist",
            json!(d.glottal_lpr_kurtosis_dist),
        );
        put("lpc_phase_var_med", json!(t.lpc_phase_var_med));
        put("glottal_asym_med", json!(t.glottal_asym_med));
        put("cycle_jitter_pct_med", json!(t.cycle_jitter_pct_med));
        put("cycle_shimmer_db_med", json!(t.cycle_shimmer_db_med));
        Value::Object(m)
    }
}

/// Engine-level knobs.
pub struct EngineOptions {
    pub max_clips: usize,
    pub workers: usize,
    /// `Some("librittsr")` / `Some("hifitts")` for the human sets (LOCO).
    pub exclude_corpus: Option<String>,
}

impl Default for EngineOptions {
    fn default() -> Self {
        EngineOptions {
            max_clips: 100,
            workers: 8,
            exclude_corpus: None,
        }
    }
}

/// LOCO corpus implied by the engine id (oracle `_emit_engine`).
pub fn loco_corpus_for(engine_id: &str) -> Option<String> {
    match engine_id {
        "real_human_librittsr_24k" => Some("librittsr".into()),
        "real_human_hifitts_44k" => Some("hifitts".into()),
        _ => None,
    }
}

/// Measure many files in parallel; `Err` entries become the dropped list.
pub fn measure_files(
    paths: &[PathBuf],
    rs: &dyn Resampler,
    workers: usize,
) -> Vec<Result<ClipMeasure, DropReason>> {
    let n = paths.len();
    let next = AtomicUsize::new(0);
    let slots: Vec<std::sync::Mutex<Option<Result<ClipMeasure, DropReason>>>> =
        (0..n).map(|_| std::sync::Mutex::new(None)).collect();
    std::thread::scope(|s| {
        for _ in 0..workers.clamp(1, 8) {
            s.spawn(|| loop {
                let i = next.fetch_add(1, Ordering::SeqCst);
                if i >= n {
                    break;
                }
                let r = match decode_file(&paths[i]) {
                    Ok(d) => measure_clip(&d, rs),
                    Err(e) => Err(DropReason::Unreadable(e.to_string())),
                };
                if let Ok(mut g) = slots[i].lock() {
                    *g = Some(r);
                }
            });
        }
    });
    slots
        .into_iter()
        .map(|m| {
            m.into_inner()
                .ok()
                .flatten()
                .unwrap_or_else(|| Err(DropReason::Unreadable("worker panicked".into())))
        })
        .collect()
}

/// Build an [`EngineResult`] from per-clip results (kept separate so tests
/// can feed clips measured from oracle-resampled signals).
pub fn assemble_engine(
    engine_id: &str,
    selected_uids: Vec<String>,
    results: Vec<Result<ClipMeasure, DropReason>>,
    anchors: &AnchorSet,
) -> Result<EngineResult, MetricsError> {
    let mut clips = Vec::new();
    let mut dropped = Vec::new();
    for (uid, r) in selected_uids.iter().zip(results) {
        match r {
            Ok(c) => clips.push(c),
            Err(reason) => dropped.push(Dropped {
                uid: uid.clone(),
                reason,
            }),
        }
    }
    if clips.is_empty() {
        return Err(MetricsError::NoClips(format!(
            "All audio clips failed to load for {engine_id}"
        )));
    }
    let srs: Vec<f64> = clips.iter().map(|c| f64::from(c.sr_orig)).collect();
    let archive_sr_hz = np_median(&srs) as u32;
    let total = py_round(clips.iter().fold(0.0, |a, c| a + c.dur_s), 2); // Python builtin sum: sequential
    let lead = py_round(
        np_median(&clips.iter().map(|c| c.lead_silence_ms).collect::<Vec<_>>()),
        2,
    );
    let agg = aggregate(&clips);
    let distances = human_distances(&agg.profile, anchors);
    Ok(EngineResult {
        engine_id: engine_id.to_string(),
        n_utts: clips.len(),
        total_audio_sec: total,
        lead_silence_ms_med: lead,
        archive_sr_hz,
        selected_uids,
        dropped,
        clips,
        agg,
        distances,
    })
}

/// Score one engine directory.
pub fn evaluate_engine(
    engine_id: &str,
    dir: &Path,
    opts: &EngineOptions,
    anchors: &AnchorSet,
    rs: &dyn Resampler,
) -> Result<EngineResult, MetricsError> {
    let all = discover_clips(dir)?;
    let paths = select_canonical_clips(&all, opts.max_clips, Some(dir), &canonical_ids());
    if paths.is_empty() {
        return Err(MetricsError::NoClips(format!(
            "No audio files for engine {engine_id}"
        )));
    }
    let results = measure_files(&paths, rs, opts.workers);
    let uids = paths
        .iter()
        .map(|p| {
            p.file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("")
                .to_string()
        })
        .collect();
    assemble_engine(engine_id, uids, results, anchors)
}
