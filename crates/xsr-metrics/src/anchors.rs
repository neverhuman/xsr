//! Human anchor bank: loading, leave-one-corpus-out selection, anchor-set
//! hash and the quantile / whitened distances
//! (`compute_anchor_set_sha256`, `_build_whitened_pct_bandpass_metric`,
//! `_eval_whitened_pct_bandpass`, `compute_human_distances_v3`).

use crate::error::MetricsError;
use crate::linalg::{gram, inv};
use crate::npcompat::*;
use crate::pyjson::dumps_sorted_compact;
use serde_json::{Map, Value};
use sha2::{Digest, Sha256};
use std::path::Path;

/// One speaker (or one engine) profile: the quantities the distances use.
#[derive(Debug, Clone, Default)]
pub struct Profile {
    pub fric_erb_shape: Vec<f64>,
    /// keys "1", "2", "4", "8"
    pub fric_pool_std_db: [f64; 4],
    pub fric_hf_ratio_db: f64,
    pub tract_tilt_db: f64,
    pub tract_sharpness: f64,
    pub tract_cep_mean: Vec<f64>,
    pub nasal_mean: f64,
    pub nasal_std: f64,
    pub nasal_flux_std: f64,
    pub pct_c0_triu: Vec<f64>,
    pub pct_c1_flat: Vec<f64>,
    pub pct_bandpass_slow_fast: Vec<f64>,
    pub lpr_vec: [f64; 4],
    pub psht_periodicity_2_4k: Option<f64>,
    pub midband_cepstral_sharpness: Option<f64>,
    pub onset_rise20_ms: Option<f64>,
    pub onset_pre_echo_db: Option<f64>,
    pub lpc_phase_var: Option<f64>,
    pub glottal_asym: Option<f64>,
    pub cycle_jitter_pct: Option<f64>,
    pub cycle_shimmer_db: Option<f64>,
    pub mod_gt_12_5hz_share: Option<f64>,
}

fn vecf(v: &Value, key: &str) -> Result<Vec<f64>, MetricsError> {
    v.get(key)
        .and_then(Value::as_array)
        .map(|a| a.iter().filter_map(Value::as_f64).collect())
        .ok_or_else(|| MetricsError::Anchors(format!("missing array {key}")))
}
fn scal(v: &Value, key: &str) -> Result<f64, MetricsError> {
    v.get(key)
        .and_then(Value::as_f64)
        .ok_or_else(|| MetricsError::Anchors(format!("missing scalar {key}")))
}
fn opt(v: &Value, key: &str) -> Option<f64> {
    v.get(key).and_then(Value::as_f64)
}

impl Profile {
    /// Parse one `speakers[...]` entry of `human_ref_profiles_v6.json`.
    pub fn from_json(v: &Value) -> Result<Profile, MetricsError> {
        let pools = v
            .get("fric_pool_std_db")
            .ok_or_else(|| MetricsError::Anchors("missing fric_pool_std_db".into()))?;
        let mut fp = [0.0; 4];
        for (i, k) in ["1", "2", "4", "8"].iter().enumerate() {
            fp[i] = scal(pools, k)?;
        }
        let lv = vecf(v, "lpr_vec")?;
        if lv.len() != 4 {
            return Err(MetricsError::Anchors("lpr_vec must have 4 entries".into()));
        }
        Ok(Profile {
            fric_erb_shape: vecf(v, "fric_erb_shape")?,
            fric_pool_std_db: fp,
            fric_hf_ratio_db: scal(v, "fric_hf_ratio_db")?,
            tract_tilt_db: scal(v, "tract_tilt_db")?,
            tract_sharpness: scal(v, "tract_sharpness")?,
            tract_cep_mean: vecf(v, "tract_cep_mean")?,
            nasal_mean: scal(v, "nasal_mean")?,
            nasal_std: scal(v, "nasal_std")?,
            nasal_flux_std: scal(v, "nasal_flux_std")?,
            pct_c0_triu: vecf(v, "pct_c0_triu")?,
            pct_c1_flat: vecf(v, "pct_c1_flat")?,
            pct_bandpass_slow_fast: vecf(v, "pct_bandpass_slow_fast")?,
            lpr_vec: [lv[0], lv[1], lv[2], lv[3]],
            psht_periodicity_2_4k: opt(v, "psht_periodicity_2_4k"),
            midband_cepstral_sharpness: opt(v, "midband_cepstral_sharpness"),
            onset_rise20_ms: opt(v, "onset_rise20_ms"),
            onset_pre_echo_db: opt(v, "onset_pre_echo_db"),
            lpc_phase_var: opt(v, "lpc_phase_var"),
            glottal_asym: opt(v, "glottal_asym"),
            cycle_jitter_pct: opt(v, "cycle_jitter_pct"),
            cycle_shimmer_db: opt(v, "cycle_shimmer_db"),
            mod_gt_12_5hz_share: opt(v, "mod_gt_12_5hz_share"),
        })
    }
}

/// The full anchor bank (raw JSON kept for hashing).
pub struct AnchorBank {
    pub speakers: Map<String, Value>,
    pub file_sha256: String,
}

/// Pinned file hash of the frozen 40-speaker /v3 anchor bank (RT-41).
pub const V3_ANCHOR_BANK_FILE_SHA256: &str =
    "130edad77290ea9b1d545bff4acabf47276ddac770a3e1ca319053f428ef2411";
/// Pinned `anchor_set_sha256` over all 40 speakers (RT-41).
pub const V3_ANCHOR_BANK_FULL_SHA256: &str =
    "c1618c0f64b862d8fa7ebbc831b1244a95d8fbc10390eb162555b3bf6f8e3df2";

impl AnchorBank {
    /// Fail-closed loader mirroring the merged scorer's `load_pinned_anchor_bank`
    /// (RT-41): file hash, schema keys and full-set hash must all match.
    pub fn load_pinned(path: &Path) -> Result<AnchorBank, MetricsError> {
        let bank = Self::load(path)?;
        if bank.file_sha256 != V3_ANCHOR_BANK_FILE_SHA256 {
            return Err(MetricsError::Anchors(format!(
                "RT-41: anchor bank file SHA-256 mismatch: got {}, expected {V3_ANCHOR_BANK_FILE_SHA256}",
                bank.file_sha256
            )));
        }
        let set = bank.anchor_set_sha256(None);
        if set != V3_ANCHOR_BANK_FULL_SHA256 {
            return Err(MetricsError::Anchors(format!(
                "RT-41: anchor_set_sha256 mismatch: got {set}, expected {V3_ANCHOR_BANK_FULL_SHA256}"
            )));
        }
        Ok(bank)
    }

    /// Loader without the pin (any bank with the right protocol).
    pub fn load(path: &Path) -> Result<AnchorBank, MetricsError> {
        let bytes = std::fs::read(path).map_err(|e| MetricsError::Io {
            path: path.to_path_buf(),
            source: e,
        })?;
        let file_sha256 = format!("{:x}", Sha256::digest(&bytes));
        let v: Value = serde_json::from_slice(&bytes)
            .map_err(|e| MetricsError::Anchors(format!("json: {e}")))?;
        if v.get("anchor_protocol").and_then(Value::as_str) != Some("per_speaker_q05_q95_no_jenny")
        {
            return Err(MetricsError::Anchors(
                "anchor_protocol != per_speaker_q05_q95_no_jenny".into(),
            ));
        }
        for key in ["hinge_floors_4_7khz", "physiology_anchors_v3"] {
            if !v.get(key).is_some_and(Value::is_object) {
                return Err(MetricsError::Anchors(format!(
                    "anchor bank schema invalid: missing object {key}"
                )));
            }
        }
        let sp = v
            .get("speakers")
            .and_then(Value::as_object)
            .cloned()
            .ok_or_else(|| MetricsError::Anchors("missing speakers".into()))?;
        if sp.len() < 10 {
            return Err(MetricsError::Anchors(format!(
                "only {} speakers (oracle requires >= 10)",
                sp.len()
            )));
        }
        Ok(AnchorBank {
            speakers: sp,
            file_sha256,
        })
    }

    /// Anchor speakers after Jenny and leave-one-corpus-out exclusion, sorted
    /// by key (the oracle's `sorted(items)`).
    pub fn select(&self, exclude_corpus: Option<&str>) -> Vec<(&String, &Value)> {
        let mut v: Vec<(&String, &Value)> = self
            .speakers
            .iter()
            .filter(|(k, _)| {
                !k.to_lowercase().contains("jenny")
                    && exclude_corpus.is_none_or(|c| !k.starts_with(&format!("{c}:")))
            })
            .collect();
        v.sort_by(|a, b| a.0.cmp(b.0));
        v
    }

    /// `compute_anchor_set_sha256` over the selected anchors.
    pub fn anchor_set_sha256(&self, exclude_corpus: Option<&str>) -> String {
        let mut m = Map::new();
        for (k, v) in self.select(exclude_corpus) {
            m.insert(k.clone(), v.clone());
        }
        let s = dumps_sorted_compact(&Value::Object(m));
        format!("{:x}", Sha256::digest(s.as_bytes()))
    }
}

/// Result of `compute_human_distances_v3`.
#[derive(Debug, Clone)]
pub struct Distances {
    pub fric_erb_dist: f64,
    pub tract_slope_dist: f64,
    pub pct_joint_coupling_dist: f64,
    pub glottal_lpr_kurtosis_dist: f64,
    pub glottal_micro_dist: f64,
    pub pct_bandpass_dist: f64,
    pub anchor_corpus_ids: Vec<String>,
    pub n_anchor_speakers: usize,
    pub anchor_set_sha256: String,
}

/// Pre-parsed anchor profiles plus the whitened band-pass metric (cached
/// across bootstrap draws like the oracle's `_bp_metric_cache`).
pub struct AnchorSet {
    pub profiles: Vec<Profile>,
    pub corpus_ids: Vec<String>,
    pub sha256: String,
    bp: Option<BpMetric>,
}

struct BpMetric {
    q05: Vec<f64>,
    q95: Vec<f64>,
    sigma: Vec<f64>,
    sigma_inv: Vec<f64>,
    dim: usize,
}

fn col_quantile(rows: &[&[f64]], d: usize, q: f64) -> f64 {
    let col: Vec<f64> = rows.iter().map(|r| r[d]).collect();
    np_quantile(&col, q)
}

fn build_bp_metric(profiles: &[Profile]) -> Option<BpMetric> {
    let vecs: Vec<&[f64]> = profiles
        .iter()
        .filter(|p| !p.pct_bandpass_slow_fast.is_empty())
        .map(|p| p.pct_bandpass_slow_fast.as_slice())
        .collect();
    if vecs.len() < 3 {
        return None;
    }
    let n = vecs.len();
    let dim = vecs[0].len();
    let q05: Vec<f64> = (0..dim).map(|d| col_quantile(&vecs, d, 0.05)).collect();
    let q95: Vec<f64> = (0..dim).map(|d| col_quantile(&vecs, d, 0.95)).collect();
    let flat: Vec<f64> = vecs.iter().flat_map(|r| r.iter().cloned()).collect();
    let mu = crate::rowops::col_means(&flat, n, dim);
    let sd = crate::rowops::col_stds(&flat, n, dim);
    let sigma: Vec<f64> = sd.iter().map(|s| s.max(0.05)).collect();
    let mut z = vec![0.0; n * dim];
    for r in 0..n {
        for d in 0..dim {
            z[r * dim + d] = (flat[r * dim + d] - mu[d]) / sigma[d];
        }
    }
    let ch: Vec<f64> = gram(&z, n, dim)
        .iter()
        .map(|v| v / (n.saturating_sub(1)).max(1) as f64)
        .collect();
    let alpha = (10.0 / (n as f64 + 10.0)).clamp(0.35, 0.85);
    let mut sreg = vec![0.0; dim * dim];
    for i in 0..dim {
        for j in 0..dim {
            sreg[i * dim + j] = (1.0 - alpha) * ch[i * dim + j] + if i == j { alpha } else { 0.0 };
        }
    }
    let sigma_inv = inv(&sreg, dim)?;
    Some(BpMetric {
        q05,
        q95,
        sigma,
        sigma_inv,
        dim,
    })
}

impl AnchorSet {
    pub fn new(bank: &AnchorBank, exclude_corpus: Option<&str>) -> Result<AnchorSet, MetricsError> {
        let sel = bank.select(exclude_corpus);
        if sel.len() < 3 {
            return Err(MetricsError::Anchors(format!(
                "RT-11 requires >=3 anchor speakers after excluding {exclude_corpus:?} (got {})",
                sel.len()
            )));
        }
        let mut corpora: Vec<String> = sel
            .iter()
            .map(|(k, _)| k.split(':').next().unwrap_or("").to_string())
            .collect();
        corpora.sort();
        corpora.dedup();
        let profiles = sel
            .iter()
            .map(|(_, v)| Profile::from_json(v))
            .collect::<Result<Vec<_>, _>>()?;
        let bp = build_bp_metric(&profiles);
        Ok(AnchorSet {
            profiles,
            corpus_ids: corpora,
            sha256: bank.anchor_set_sha256(exclude_corpus),
            bp,
        })
    }
}

fn q_excess(val: f64, hvals: &[f64], scale: f64) -> f64 {
    let s = sorted(hvals);
    let lo = quantile_sorted(&s, 0.05);
    let hi = quantile_sorted(&s, 0.95);
    if val < lo {
        (lo - val) / scale.max(1e-6)
    } else if val > hi {
        (val - hi) / scale.max(1e-6)
    } else {
        0.0
    }
}

fn q_excess_iqr(val: Option<f64>, hvals: &[f64], min_scale: f64) -> f64 {
    let v = match val {
        Some(v) if v.is_finite() && hvals.len() >= 3 => v,
        _ => return 0.0,
    };
    let s = sorted(hvals);
    let lo = quantile_sorted(&s, 0.05);
    let hi = quantile_sorted(&s, 0.95);
    let iqr = quantile_sorted(&s, 0.75) - quantile_sorted(&s, 0.25);
    let scale = iqr.max(np_std(hvals)).max(min_scale);
    if v < lo {
        (lo - v) / scale
    } else if v > hi {
        (v - hi) / scale
    } else {
        0.0
    }
}

fn vec_q_excess(vec: &[f64], hvecs: &[&[f64]], scale: f64) -> f64 {
    let ex: Vec<f64> = (0..vec.len())
        .map(|d| {
            let col: Vec<f64> = hvecs.iter().map(|h| h[d]).collect();
            let s = sorted(&col);
            let lo = quantile_sorted(&s, 0.05);
            let hi = quantile_sorted(&s, 0.95);
            (lo - vec[d]).max(0.0) + (vec[d] - hi).max(0.0)
        })
        .collect();
    np_mean(&ex) / scale.max(1e-6)
}

fn eval_bp(vec: &[f64], m: &BpMetric) -> f64 {
    let z: Vec<f64> = (0..m.dim)
        .map(|d| (vec[d] - vec[d].clamp(m.q05[d], m.q95[d])) / m.sigma[d])
        .collect();
    let mut t = vec![0.0; m.dim];
    for i in 0..m.dim {
        let mut s = 0.0;
        for j in 0..m.dim {
            s += m.sigma_inv[i * m.dim + j] * z[j];
        }
        t[i] = s;
    }
    let prod: Vec<f64> = z.iter().zip(&t).map(|(a, b)| a * b).collect();
    let q_form = np_sum(&prod).max(0.0);
    py_round((q_form / m.dim as f64).sqrt(), 4)
}

/// `compute_human_distances_v3` for one engine profile.
pub fn human_distances(prof: &Profile, set: &AnchorSet) -> Distances {
    let hp = &set.profiles;
    let shapes: Vec<&[f64]> = hp.iter().map(|h| h.fric_erb_shape.as_slice()).collect();
    let d_shape = vec_q_excess(&prof.fric_erb_shape, &shapes, 2.5);
    let pools: Vec<f64> = (0..4)
        .map(|k| {
            let hv: Vec<f64> = hp.iter().map(|h| h.fric_pool_std_db[k]).collect();
            q_excess(prof.fric_pool_std_db[k], &hv, 1.5)
        })
        .collect();
    let d_pools = np_mean(&pools);
    let hv = |f: fn(&Profile) -> f64| -> Vec<f64> { hp.iter().map(f).collect() };
    let d_hf = q_excess(prof.fric_hf_ratio_db, &hv(|h| h.fric_hf_ratio_db), 3.5);
    let fric = py_round((0.45 * d_shape + 0.35 * d_pools + 0.20 * d_hf).max(0.0), 4);

    let d_tilt = q_excess(prof.tract_tilt_db, &hv(|h| h.tract_tilt_db), 4.0);
    let d_sharp = q_excess(prof.tract_sharpness, &hv(|h| h.tract_sharpness), 0.20);
    let ceps: Vec<&[f64]> = hp.iter().map(|h| h.tract_cep_mean.as_slice()).collect();
    let d_cep = vec_q_excess(&prof.tract_cep_mean, &ceps, 0.04);
    let d_nstd = q_excess(prof.nasal_std, &hv(|h| h.nasal_std), 0.30);
    let d_nflux = q_excess(prof.nasal_flux_std, &hv(|h| h.nasal_flux_std), 0.15);
    let tract = py_round(
        (0.25 * d_tilt + 0.25 * d_sharp + 0.20 * d_cep + 0.15 * d_nstd + 0.15 * d_nflux).max(0.0),
        4,
    );

    let c0: Vec<&[f64]> = hp.iter().map(|h| h.pct_c0_triu.as_slice()).collect();
    let c1: Vec<&[f64]> = hp.iter().map(|h| h.pct_c1_flat.as_slice()).collect();
    let d_c0 = vec_q_excess(&prof.pct_c0_triu, &c0, 0.05);
    let d_c1 = vec_q_excess(&prof.pct_c1_flat, &c1, 0.05);
    let pct = py_round((0.60 * d_c0 + 0.40 * d_c1).max(0.0), 4);

    let lprs: Vec<&[f64]> = hp.iter().map(|h| h.lpr_vec.as_slice()).collect();
    let lpr = py_round(vec_q_excess(&prof.lpr_vec, &lprs, 0.35).max(0.0), 4);

    let pct_bp = match (&set.bp, prof.pct_bandpass_slow_fast.is_empty()) {
        (Some(m), false) => eval_bp(&prof.pct_bandpass_slow_fast, m),
        _ => pct,
    };

    let mut micro = Vec::new();
    type Get = fn(&Profile) -> Option<f64>;
    let terms: [(Get, f64); 4] = [
        (|p| p.lpc_phase_var, 0.02),
        (|p| p.glottal_asym, 0.10),
        (|p| p.cycle_jitter_pct, 0.03),
        (|p| p.cycle_shimmer_db, 0.02),
    ];
    for (get, mscale) in terms {
        let h_vals: Vec<f64> = hp
            .iter()
            .filter_map(get)
            .filter(|v| v.is_finite())
            .collect();
        if h_vals.len() >= 3 && get(prof).is_some() {
            micro.push(q_excess_iqr(get(prof), &h_vals, mscale));
        }
    }
    let glottal_micro = if micro.is_empty() {
        lpr
    } else {
        py_round((0.40 * lpr + 0.60 * np_mean(&micro)).max(0.0), 4)
    };
    Distances {
        fric_erb_dist: fric,
        tract_slope_dist: tract,
        pct_joint_coupling_dist: pct,
        glottal_lpr_kurtosis_dist: lpr,
        glottal_micro_dist: glottal_micro,
        pct_bandpass_dist: pct_bp,
        anchor_corpus_ids: set.corpus_ids.clone(),
        n_anchor_speakers: hp.len(),
        anchor_set_sha256: set.sha256.clone(),
    }
}
