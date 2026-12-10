//! Clip-level bootstrap of the signal inputs (`compute_bootstrap_ci_v6`).
//!
//! The oracle redraws clips with `default_rng(20260601).integers(0, n,
//! (200, n))`, recomputes every input from per-clip sufficient statistics and
//! feeds each draw to the composite.  This module reproduces the draws and the
//! per-draw *inputs*; turning them into a composite CI is the formula crate's
//! job ([`percentile_ci`] implements the final `np.quantile` + `round(.,4)`
//! step).

use crate::anchors::{human_distances, AnchorSet, Profile};
use crate::clip::ClipMeasure;
use crate::engine::aggregate_fric_tract;
use crate::linalg::{eigh, gram};
use crate::npcompat::*;
use crate::rng::bootstrap_indices;
use crate::tier16::Mat12;
use crate::tier48::{envelope_prominence, FricTract, TILE_HOPS_MS};

pub const BOOTSTRAP_N_BOOT: usize = 200;
pub const BOOTSTRAP_SEED: u32 = 20260601;

/// Inputs of one bootstrap draw (`None` = the oracle's `None`).
#[derive(Debug, Clone)]
pub struct BootDraw {
    pub max_tile_8pc_hop_sweep_pct: f64,
    pub max_env_prom_db_60_250hz: f64,
    pub max_clock_s_hop_sweep: f64,
    pub pct_joint_coupling_dist: f64,
    pub pct_bandpass_dist: f64,
    pub psht_periodicity_2_4k: Option<f64>,
    pub midband_cepstral_sharpness: Option<f64>,
    pub glottal_lpr_kurtosis_dist: f64,
    pub glottal_micro_dist: f64,
    pub onset_rise20_ms_med: Option<f64>,
    pub onset_pre_echo_db_med: Option<f64>,
    pub fric_erb_dist: f64,
    pub tract_slope_dist: f64,
    pub mod_gt_12_5hz_share: Option<f64>,
}

/// `[round(q(0.025), 4), round(q(0.975), 4)]` of composite draws, `None` for
/// fewer than 20 valid draws (the oracle's rule).
pub fn percentile_ci(draws: &[f64]) -> Option<[f64; 2]> {
    if draws.len() < 20 {
        return None;
    }
    let s = sorted(draws);
    Some([
        py_round(quantile_sorted(&s, 0.025), 4),
        py_round(quantile_sorted(&s, 0.975), 4),
    ])
}

struct Suff12 {
    n: Vec<f64>,
    s: Vec<[f64; 12]>,
    g: Vec<Vec<f64>>, // 12x12 gram per clip
}

fn suff(ms: &[&Mat12]) -> Suff12 {
    let mut o = Suff12 {
        n: Vec::new(),
        s: Vec::new(),
        g: Vec::new(),
    };
    for m in ms {
        let r = m.rows();
        o.n.push(r as f64);
        let mut s = [0.0; 12];
        for i in 0..r {
            for c in 0..12 {
                s[c] += m.data[i * 12 + c];
            }
        }
        o.s.push(s);
        o.g.push(if r > 0 {
            gram(&m.data, r, 12)
        } else {
            vec![0.0; 144]
        });
    }
    o
}

fn clipped_corr(cov: &[f64], sd_a: &[f64], sd_b: &[f64]) -> Vec<f64> {
    let mut v = vec![0.0; 144];
    for i in 0..12 {
        for j in 0..12 {
            v[i * 12 + j] = (cov[i * 12 + j] / (sd_a[i] * sd_b[j])).clamp(-1.0, 1.0);
        }
    }
    v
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

/// Per-hop tile score of every draw: Gram-matrix identity of the oracle
/// (`sum(v8 * (C_ev @ v8))`), in float64.
fn boot_tile_scores(clips: &[ClipMeasure], idx: &[Vec<usize>], hop_i: usize) -> Vec<f64> {
    let n = clips.len();
    let half = (n / 2).max(1);
    let hop = TILE_HOPS_MS[hop_i].1;
    let grams: Vec<Vec<f64>> = clips
        .iter()
        .map(|c| {
            let t = &c.s48.tiles[hop_i];
            if t.rows == 0 {
                vec![0.0; hop * hop]
            } else {
                let d: Vec<f64> = t.data.iter().map(|&v| f64::from(v)).collect();
                gram(&d, t.rows, hop)
            }
        })
        .collect();
    let cnts: Vec<f64> = clips
        .iter()
        .map(|c| c.s48.tiles[hop_i].rows as f64)
        .collect();
    let nb = idx.len();
    let out = std::sync::Mutex::new(vec![0.0; nb]);
    let next = std::sync::atomic::AtomicUsize::new(0);
    std::thread::scope(|s| {
        for _ in 0..8 {
            s.spawn(|| loop {
                let b = next.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                if b >= nb {
                    break;
                }
                let mut wf = vec![0.0; n];
                let mut we = vec![0.0; n];
                for (k, &i) in idx[b].iter().enumerate() {
                    if k < half {
                        wf[i] += 1.0;
                    } else {
                        we[i] += 1.0;
                    }
                }
                let nf: f64 = wf.iter().zip(&cnts).map(|(w, c)| w * c).sum();
                let ne: f64 = we.iter().zip(&cnts).map(|(w, c)| w * c).sum();
                if nf <= 0.0 || ne <= 0.0 {
                    continue;
                }
                let mut cf = vec![0.0; hop * hop];
                let mut ce = vec![0.0; hop * hop];
                for i in 0..n {
                    if wf[i] != 0.0 {
                        for (a, g) in cf.iter_mut().zip(&grams[i]) {
                            *a += wf[i] * g;
                        }
                    }
                    if we[i] != 0.0 {
                        for (a, g) in ce.iter_mut().zip(&grams[i]) {
                            *a += we[i] * g;
                        }
                    }
                }
                for v in cf.iter_mut() {
                    *v /= nf;
                }
                for v in ce.iter_mut() {
                    *v /= ne;
                }
                let (_w, vecs) = eigh(&cf, hop);
                let mut tot = 0.0;
                for c in hop - 8..hop {
                    let col: Vec<f64> = (0..hop).map(|r| vecs[r * hop + c]).collect();
                    for r in 0..hop {
                        let mut s2 = 0.0;
                        for k in 0..hop {
                            s2 += ce[r * hop + k] * col[k];
                        }
                        tot += col[r] * s2;
                    }
                }
                if let Ok(mut g) = out.lock() {
                    g[b] = (tot * 100.0).clamp(0.0, 100.0);
                }
            });
        }
    });
    out.into_inner().unwrap_or_default()
}

/// All bootstrap draws for one engine.
pub fn bootstrap_draws(
    clips: &[ClipMeasure],
    anchors: &AnchorSet,
    n_boot: usize,
    seed: u32,
) -> Vec<BootDraw> {
    let n = clips.len();
    if n < 2 {
        return Vec::new();
    }
    let idx = bootstrap_indices(n, n_boot, seed);
    let tile_curves: Vec<Vec<f64>> = (0..TILE_HOPS_MS.len())
        .map(|h| boot_tile_scores(clips, &idx, h))
        .collect();

    let t_act = suff(&clips.iter().map(|c| &c.s16.t_act).collect::<Vec<_>>());
    let t_prev_m: Vec<&Mat12> = clips.iter().map(|c| &c.s16.t_prev).collect();
    let t_next_m: Vec<&Mat12> = clips.iter().map(|c| &c.s16.t_next).collect();
    let c1_n: Vec<f64> = t_prev_m
        .iter()
        .zip(&t_next_m)
        .map(|(p, q)| {
            if p.rows() > 0 && q.rows() == p.rows() {
                p.rows() as f64
            } else {
                0.0
            }
        })
        .collect();
    let mut c1_sp = vec![[0.0; 12]; n];
    let mut c1_sn = vec![[0.0; 12]; n];
    let mut c1_qp = vec![[0.0; 12]; n];
    let mut c1_qn = vec![[0.0; 12]; n];
    let mut c1_g = vec![vec![0.0; 144]; n];
    for i in 0..n {
        if c1_n[i] > 0.0 {
            let (p, q) = (t_prev_m[i], t_next_m[i]);
            for r in 0..p.rows() {
                for c in 0..12 {
                    let (a, b) = (p.data[r * 12 + c], q.data[r * 12 + c]);
                    c1_sp[i][c] += a;
                    c1_sn[i][c] += b;
                    c1_qp[i][c] += a * a;
                    c1_qn[i][c] += b * b;
                    for d in 0..12 {
                        c1_g[i][c * 12 + d] += a * q.data[r * 12 + d];
                    }
                }
            }
        }
    }
    // band-pass sufficient statistics
    let mut bp_n = vec![0.0; n];
    let mut bp_ss = vec![[0.0; 12]; n];
    let mut bp_sf = vec![[0.0; 12]; n];
    let mut bp_gss = vec![vec![0.0; 144]; n];
    let mut bp_gff = vec![vec![0.0; 144]; n];
    let mut bp_dsf = vec![[0.0; 12]; n];
    for (i, c) in clips.iter().enumerate() {
        let (vs, vf) = (&c.s16.bp_vs, &c.s16.bp_vf);
        if vs.rows() > 0 && vf.rows() == vs.rows() {
            bp_n[i] = vs.rows() as f64;
            bp_gss[i] = gram(&vs.data, vs.rows(), 12);
            bp_gff[i] = gram(&vf.data, vf.rows(), 12);
            for r in 0..vs.rows() {
                for k in 0..12 {
                    bp_ss[i][k] += vs.data[r * 12 + k];
                    bp_sf[i][k] += vf.data[r * 12 + k];
                    bp_dsf[i][k] += vs.data[r * 12 + k] * vf.data[r * 12 + k];
                }
            }
        }
    }

    let mut draws = Vec::with_capacity(n_boot);
    for (b, ix) in idx.iter().enumerate() {
        // clock
        let mut max_clk = f64::NEG_INFINITY;
        for h in 0..8 {
            let v: Vec<f64> = ix.iter().map(|&i| clips[i].s48.clk[h]).collect();
            max_clk = max_clk.max(np_median(&v));
        }
        let segs: Vec<&[f32]> = ix
            .iter()
            .map(|&i| clips[i].s48.env_seg.as_slice())
            .collect();
        let env_b = envelope_prominence(&segs).max_env_prom_db;
        let tile_b = tile_curves
            .iter()
            .map(|c| c[b])
            .fold(f64::NEG_INFINITY, f64::max);

        let med_clip = |f: fn(&ClipMeasure) -> f64| -> Option<f64> {
            let v: Vec<f64> = ix
                .iter()
                .map(|&i| f(&clips[i]))
                .filter(|x| x.is_finite())
                .collect();
            if v.is_empty() {
                None
            } else {
                Some(np_median(&v))
            }
        };
        let psht_b = med_clip(|c| c.s16.psht).map(|v| v.clamp(0.0, 1.0));
        let msh_b = med_clip(|c| c.s16.mid_sh).map(|v| v.max(0.0));
        let jit_b = med_clip(|c| c.s16.cycle_jitter_pct);
        let shim_b = med_clip(|c| c.s16.cycle_shimmer_db);
        let mod_b = med_clip(|c| c.s16.mod_gt_12_5hz).map(|v| v.clamp(0.0, 1.0));
        let cat = |f: fn(&ClipMeasure) -> &Vec<f64>| -> Vec<f64> {
            ix.iter()
                .flat_map(|&i| f(&clips[i]).iter().cloned())
                .collect()
        };
        let med_cat = |v: Vec<f64>| {
            if v.is_empty() {
                None
            } else {
                Some(np_median(&v))
            }
        };
        let r20_b = med_cat(cat(|c| &c.s16.onset_r20));
        let pre_b = med_cat(cat(|c| &c.s16.onset_pre));

        let fts: Vec<&FricTract> = ix.iter().map(|&i| &clips[i].s48.fric).collect();
        let fa = aggregate_fric_tract(&fts);

        // pct c0
        let n0: f64 = ix.iter().map(|&i| t_act.n[i]).sum();
        let pct_c0 = if n0 > 1.0 {
            let mut s0 = [0.0; 12];
            let mut g0 = vec![0.0; 144];
            for &i in ix {
                for c in 0..12 {
                    s0[c] += t_act.s[i][c];
                }
                for (a, g) in g0.iter_mut().zip(&t_act.g[i]) {
                    *a += g;
                }
            }
            let mu: Vec<f64> = s0.iter().map(|v| v / n0).collect();
            let mut cov = vec![0.0; 144];
            for i in 0..12 {
                for j in 0..12 {
                    cov[i * 12 + j] = g0[i * 12 + j] / n0 - mu[i] * mu[j];
                }
            }
            let sd: Vec<f64> = (0..12)
                .map(|i| cov[i * 13].max(0.0).sqrt() + 1e-8)
                .collect();
            triu12(&clipped_corr(&cov, &sd, &sd))
        } else {
            vec![0.0; 66]
        };
        let n1: f64 = ix.iter().map(|&i| c1_n[i]).sum();
        let pct_c1 = if n1 > 1.0 {
            let (mut sp, mut sn, mut qp, mut qn) = ([0.0; 12], [0.0; 12], [0.0; 12], [0.0; 12]);
            let mut g1 = vec![0.0; 144];
            for &i in ix {
                for c in 0..12 {
                    sp[c] += c1_sp[i][c];
                    sn[c] += c1_sn[i][c];
                    qp[c] += c1_qp[i][c];
                    qn[c] += c1_qn[i][c];
                }
                for (a, g) in g1.iter_mut().zip(&c1_g[i]) {
                    *a += g;
                }
            }
            let mup: Vec<f64> = sp.iter().map(|v| v / n1).collect();
            let mun: Vec<f64> = sn.iter().map(|v| v / n1).collect();
            let stdp: Vec<f64> = (0..12)
                .map(|c| (qp[c] / n1 - mup[c] * mup[c]).max(0.0).sqrt() + 1e-8)
                .collect();
            let stdn: Vec<f64> = (0..12)
                .map(|c| (qn[c] / n1 - mun[c] * mun[c]).max(0.0).sqrt() + 1e-8)
                .collect();
            let mut cov = vec![0.0; 144];
            for i in 0..12 {
                for j in 0..12 {
                    cov[i * 12 + j] = g1[i * 12 + j] / n1 - mup[i] * mun[j];
                }
            }
            clipped_corr(&cov, &stdp, &stdn)
        } else {
            vec![0.0; 144]
        };
        let nbp: f64 = ix.iter().map(|&i| bp_n[i]).sum();
        let pct_bp =
            if nbp > 1.0 {
                let (mut ss, mut sf, mut dsf) = ([0.0; 12], [0.0; 12], [0.0; 12]);
                let (mut gss, mut gff) = (vec![0.0; 144], vec![0.0; 144]);
                for &i in ix {
                    for c in 0..12 {
                        ss[c] += bp_ss[i][c];
                        sf[c] += bp_sf[i][c];
                        dsf[c] += bp_dsf[i][c];
                    }
                    for k in 0..144 {
                        gss[k] += bp_gss[i][k];
                        gff[k] += bp_gff[i][k];
                    }
                }
                let mus: Vec<f64> = ss.iter().map(|v| v / nbp).collect();
                let muf: Vec<f64> = sf.iter().map(|v| v / nbp).collect();
                let mut covs = vec![0.0; 144];
                let mut covf = vec![0.0; 144];
                for i in 0..12 {
                    for j in 0..12 {
                        covs[i * 12 + j] = gss[i * 12 + j] / nbp - mus[i] * mus[j];
                        covf[i * 12 + j] = gff[i * 12 + j] / nbp - muf[i] * muf[j];
                    }
                }
                let sds: Vec<f64> = (0..12)
                    .map(|i| covs[i * 13].max(0.0).sqrt() + 1e-8)
                    .collect();
                let sdf: Vec<f64> = (0..12)
                    .map(|i| covf[i * 13].max(0.0).sqrt() + 1e-8)
                    .collect();
                let cs = clipped_corr(&covs, &sds, &sds);
                let cf = clipped_corr(&covf, &sdf, &sdf);
                let mut v = triu12(&cs);
                v.extend(triu12(&cf));
                v.extend((0..12).map(|c| {
                    ((dsf[c] / nbp - mus[c] * muf[c]) / (sds[c] * sdf[c])).clamp(-1.0, 1.0)
                }));
                v.extend((0..12).map(|c| ((sdf[c] + 1e-6) / (sds[c] + 1e-6)).ln()));
                v
            } else {
                vec![0.0; 156]
            };
        let lk = cat(|c| &c.s16.lpr_lk);
        let cr = cat(|c| &c.s16.lpr_cr);
        let lpr_vec = if !lk.is_empty() && !cr.is_empty() {
            let s = sorted(&lk);
            [
                np_median(&lk),
                quantile_sorted(&s, 0.75) - quantile_sorted(&s, 0.25),
                quantile_sorted(&s, 0.90),
                np_median(&cr),
            ]
        } else {
            [0.0; 4]
        };
        let prof = Profile {
            fric_erb_shape: fa.fric_erb_shape,
            fric_pool_std_db: fa.fric_pool_std_db,
            fric_hf_ratio_db: fa.fric_hf_ratio_db,
            tract_tilt_db: fa.tract_tilt_db,
            tract_sharpness: fa.tract_sharpness,
            tract_cep_mean: fa.tract_cep_mean,
            nasal_mean: fa.nasal_mean,
            nasal_std: fa.nasal_std,
            nasal_flux_std: fa.nasal_flux_std,
            pct_c0_triu: pct_c0,
            pct_c1_flat: pct_c1,
            pct_bandpass_slow_fast: pct_bp,
            lpr_vec,
            lpc_phase_var: med_cat(cat(|c| &c.s16.lpr_pvar)),
            glottal_asym: med_cat(cat(|c| &c.s16.lpr_asym)),
            cycle_jitter_pct: jit_b,
            cycle_shimmer_db: shim_b,
            ..Profile::default()
        };
        let d = human_distances(&prof, anchors);
        draws.push(BootDraw {
            max_tile_8pc_hop_sweep_pct: tile_b,
            max_env_prom_db_60_250hz: env_b,
            max_clock_s_hop_sweep: max_clk,
            pct_joint_coupling_dist: d.pct_joint_coupling_dist,
            pct_bandpass_dist: d.pct_bandpass_dist,
            psht_periodicity_2_4k: psht_b,
            midband_cepstral_sharpness: msh_b,
            glottal_lpr_kurtosis_dist: d.glottal_lpr_kurtosis_dist,
            glottal_micro_dist: d.glottal_micro_dist,
            onset_rise20_ms_med: r20_b,
            onset_pre_echo_db_med: pre_b,
            fric_erb_dist: d.fric_erb_dist,
            tract_slope_dist: d.tract_slope_dist,
            mod_gt_12_5hz_share: mod_b,
        });
    }
    draws
}
