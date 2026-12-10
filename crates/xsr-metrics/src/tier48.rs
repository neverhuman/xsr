//! The 48 kHz half of the per-clip measurement: 4-7 kHz hop-sweep terms
//! (clock texture, 1 ms envelope, unit tiles) and the ERB frication /
//! vocal-tract statistics.  Ported from
//! `_clock_texture_score`, `_extract_top_unit_tiles`, `_env_seg_1ms`,
//! `_extract_fric_tract_clip` of the oracle (594ad86).

use crate::fft::{irfft, pow, rfft};
use crate::linalg::eigh;
use crate::npcompat::*;
use crate::rowops::*;
use crate::sos;
use std::f64::consts::PI;
use std::sync::OnceLock;

pub const SR: usize = 48_000;
pub const HOP_10MS: usize = 480;
pub const DEFAULT_LAGS: [usize; 8] = [0, 1, 3, 7, 17, 31, 61, 113];

/// `(label, samples)` of `CLOCK_HOPS_MS`.
pub const CLOCK_HOPS_MS: [(&str, usize); 8] = [
    ("8.0", 384),
    ("10.0", 480),
    ("10.67", 512),
    ("11.61", 557),
    ("12.5", 600),
    ("13.33", 640),
    ("16.0", 768),
    ("20.0", 960),
];
/// `(label, samples)` of `TILE_HOPS_MS`.
pub const TILE_HOPS_MS: [(&str, usize); 5] = [
    ("8.0", 384),
    ("10.0", 480),
    ("10.67", 512),
    ("11.61", 557),
    ("12.5", 600),
];

/// `_clock_texture_score`.
pub fn clock_texture_score(yb: &[f64], hop: usize, lags: &[usize], m_max: usize) -> f64 {
    let n = yb.len();
    if n < hop * 4 {
        return 0.0;
    }
    let d = sumsq(yb) + n as f64 * 1e-16;
    let mut total = 0.0;
    let pad = (hop - (n % hop)) % hop;
    let m_eff = m_max.min(hop / 2);
    let rows = (n + pad) / hop;
    for &lag in lags {
        let mut prod = vec![0.0; n + pad];
        if lag == 0 {
            for i in 0..n {
                prod[i] = yb[i] * yb[i];
            }
        } else if lag >= n {
            continue;
        } else {
            for i in lag..n {
                prod[i] = yb[i] * yb[i - lag];
            }
        }
        // reshape(-1, hop).sum(axis=0): sequential over rows
        let mut folded = vec![0.0; hop];
        for r in 0..rows {
            for c in 0..hop {
                folded[c] += prod[r * hop + c];
            }
        }
        let spec = rfft(&folded, hop);
        let p: Vec<f64> = spec[1..=m_eff]
            .iter()
            .map(|c| {
                let a = (c.re / d).hypot(c.im / d);
                a * a
            })
            .collect();
        total += np_sum(&p);
    }
    total / lags.len() as f64
}

/// Unit tiles of one clip/hop (float32 like the oracle).
#[derive(Debug, Clone, Default)]
pub struct Tiles {
    pub hop: usize,
    pub rows: usize,
    pub data: Vec<f32>,
}

/// `_extract_top_unit_tiles`.
pub fn extract_top_unit_tiles(yb: &[f64], hop: usize, top_q: f64) -> Tiles {
    let nt = yb.len() / hop;
    let empty = Tiles {
        hop,
        rows: 0,
        data: Vec::new(),
    };
    if nt < 5 {
        return empty;
    }
    let e: Vec<f64> = (0..nt)
        .map(|t| sumsq(&yb[t * hop..(t + 1) * hop]))
        .collect();
    let thr = np_quantile(&e, top_q);
    let cut = thr.max(1e-10);
    let mut data = Vec::new();
    let mut rows = 0;
    for t in 0..nt {
        if e[t] >= cut {
            let row = &yb[t * hop..(t + 1) * hop];
            let nrm = (sumsq(row) + 1e-16).sqrt();
            data.extend(row.iter().map(|&v| (v / nrm) as f32));
            rows += 1;
        }
    }
    if rows == 0 {
        return empty;
    }
    Tiles { hop, rows, data }
}

/// `_env_seg_1ms` (float32 result, empty if shorter than 256 ms).
pub fn env_seg_1ms(yb: &[f64]) -> Vec<f32> {
    let n_ms = yb.len() / 48;
    if n_ms < 256 {
        return Vec::new();
    }
    let env: Vec<f64> = (0..n_ms)
        .map(|i| {
            let sq: Vec<f64> = yb[i * 48..(i + 1) * 48].iter().map(|v| v * v).collect();
            (np_mean(&sq) + 1e-12).ln()
        })
        .collect();
    let m = np_mean(&env);
    env.iter().map(|&v| (v - m) as f32).collect()
}

/// scipy `detrend(type='linear')` on one segment.
fn detrend_linear(x: &mut [f64]) {
    let n = x.len();
    let nf = n as f64;
    let t: Vec<f64> = (1..=n).map(|i| i as f64 / nf).collect();
    let tm = np_mean(&t);
    let ym = np_mean(x);
    let mut sxy = 0.0;
    let mut sxx = 0.0;
    for i in 0..n {
        sxy += (t[i] - tm) * (x[i] - ym);
        sxx += (t[i] - tm) * (t[i] - tm);
    }
    let a = sxy / sxx;
    let b = ym - a * tm;
    for i in 0..n {
        x[i] -= a * t[i] + b;
    }
}

/// `scipy.signal.welch(x, fs, nperseg, noverlap=nperseg//2, detrend='linear')`
/// (Hann window, density scaling, one-sided, mean average).
pub fn welch_density(x: &[f64], fs: f64, nperseg: usize, noverlap: usize) -> (Vec<f64>, Vec<f64>) {
    let step = nperseg - noverlap;
    let nseg = (x.len() - noverlap) / step;
    let win = scipy_hann_periodic(nperseg);
    let wsum: f64 = np_sum(&win.iter().map(|w| w * w).collect::<Vec<_>>());
    let scale = 1.0 / (fs * wsum);
    let nfreq = nperseg / 2 + 1;
    let mut acc = vec![0.0; nfreq];
    for s in 0..nseg {
        let mut seg = x[s * step..s * step + nperseg].to_vec();
        detrend_linear(&mut seg);
        for (v, w) in seg.iter_mut().zip(&win) {
            *v *= w;
        }
        let sp = rfft(&seg, nperseg);
        for k in 0..nfreq {
            let mut p = pow(sp[k]) * scale;
            if nperseg % 2 == 0 {
                if k != 0 && k != nfreq - 1 {
                    p *= 2.0;
                }
            } else if k != 0 {
                p *= 2.0;
            }
            if s == 0 {
                acc[k] = p;
            } else {
                acc[k] += p;
            }
        }
    }
    for v in acc.iter_mut() {
        *v /= nseg as f64;
    }
    (rfftfreq(nperseg, 1.0 / fs), acc)
}

/// Result of `_envelope_prominence_from_segs`.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct EnvProm {
    pub env_100hz_db: f64,
    pub env_200hz_db: f64,
    pub env_300hz_db: f64,
    pub max_env_prom_db: f64,
    pub peak_env_freq_hz: f64,
}

/// `_envelope_prominence_from_segs`.
pub fn envelope_prominence(segs: &[&[f32]]) -> EnvProm {
    let valid: Vec<&&[f32]> = segs.iter().filter(|s| s.len() >= 256).collect();
    if valid.is_empty() {
        return EnvProm::default();
    }
    let cat: Vec<f64> = valid
        .iter()
        .flat_map(|s| s.iter().map(|&v| f64::from(v)))
        .collect();
    let nperseg = cat.len().min(4096);
    let (freqs, psd) = welch_density(&cat, 1000.0, nperseg, nperseg / 2);
    let psd_db: Vec<f64> = psd.iter().map(|p| 10.0 * (p + 1e-16).log10()).collect();
    let prom_at = |target: f64| -> f64 {
        let mut cmax = f64::NEG_INFINITY;
        let mut any_c = false;
        let mut sv = Vec::new();
        for (i, f) in freqs.iter().enumerate() {
            let d = (f - target).abs();
            if d <= 1.5 {
                any_c = true;
                cmax = cmax.max(psd_db[i]);
            }
            if (6.0..=15.0).contains(&d) {
                sv.push(psd_db[i]);
            }
        }
        if any_c && !sv.is_empty() {
            cmax - np_median(&sv)
        } else {
            0.0
        }
    };
    let (mut best_prom, mut best_freq) = (0.0f64, 0.0f64);
    for (idx, &f) in freqs.iter().enumerate() {
        if (60.0..=250.0).contains(&f) {
            let sv: Vec<f64> = freqs
                .iter()
                .enumerate()
                .filter(|(_, g)| {
                    let d = (*g - f).abs();
                    (6.0..=15.0).contains(&d)
                })
                .map(|(i, _)| psd_db[i])
                .collect();
            if !sv.is_empty() {
                let prom = psd_db[idx] - np_median(&sv);
                if prom > best_prom {
                    best_prom = prom;
                    best_freq = f;
                }
            }
        }
    }
    EnvProm {
        env_100hz_db: py_round(prom_at(100.0), 3),
        env_200hz_db: py_round(prom_at(200.0), 3),
        env_300hz_db: py_round(prom_at(300.0), 3),
        max_env_prom_db: py_round(best_prom, 3),
        peak_env_freq_hz: py_round(best_freq, 2),
    }
}

/// `_tile_8pc_from_clip_tiles`: returns `(score_pct, n_eval_rows)`.
pub fn tile_8pc(clip_tiles: &[&Tiles]) -> (f64, usize) {
    let half = (clip_tiles.len() / 2).max(1);
    let fit: Vec<&&Tiles> = clip_tiles
        .iter()
        .take(half)
        .filter(|t| t.rows > 0)
        .collect();
    let ev: Vec<&&Tiles> = clip_tiles
        .iter()
        .skip(half)
        .filter(|t| t.rows > 0)
        .collect();
    if fit.is_empty() || ev.is_empty() {
        return (0.0, 0);
    }
    let hop = fit[0].hop;
    let n_fit: usize = fit.iter().map(|t| t.rows).sum();
    let n_ev: usize = ev.iter().map(|t| t.rows).sum();
    // Gram of the fit tiles (float64 from float32 data)
    let mut g = vec![0.0; hop * hop];
    let mut row = vec![0.0f64; hop];
    for t in &fit {
        for r in 0..t.rows {
            for (d, s) in row.iter_mut().zip(&t.data[r * hop..(r + 1) * hop]) {
                *d = f64::from(*s);
            }
            for i in 0..hop {
                let ri = row[i];
                let gi = &mut g[i * hop..(i + 1) * hop];
                for j in i..hop {
                    gi[j] += ri * row[j];
                }
            }
        }
    }
    for i in 0..hop {
        for j in 0..i {
            g[i * hop + j] = g[j * hop + i];
        }
        for j in 0..hop {
            g[i * hop + j] /= n_fit.max(1) as f64;
        }
    }
    let (_w, v) = eigh(&g, hop);
    let top: Vec<usize> = (hop - 8..hop).collect();
    let mut energies = Vec::with_capacity(n_ev);
    for t in &ev {
        for r in 0..t.rows {
            for (d, s) in row.iter_mut().zip(&t.data[r * hop..(r + 1) * hop]) {
                *d = f64::from(*s);
            }
            let mut p = [0.0f64; 8];
            for (pi, &c) in top.iter().enumerate() {
                let mut s = 0.0;
                for k in 0..hop {
                    s += row[k] * v[k * hop + c];
                }
                p[pi] = s;
            }
            let sq: Vec<f64> = p.iter().map(|x| x * x).collect();
            energies.push(np_sum(&sq));
        }
    }
    ((np_mean(&energies) * 100.0).clamp(0.0, 100.0), n_ev)
}

// ---------------------------------------------------------------------------
// ERB filterbank (48 kHz, 2048-point) and fric/tract statistics
// ---------------------------------------------------------------------------

fn hz_to_erb(f: f64) -> f64 {
    21.4 * (1.0 + 0.00437 * f).log10()
}
fn erb_to_hz(e: f64) -> f64 {
    (10.0f64.powf(e / 21.4) - 1.0) / 0.00437
}

/// `_get_erb_fb()`: `(n_bins x 9)` row-major filterbank.
pub fn erb_fb() -> &'static (Vec<f64>, usize) {
    static FB: OnceLock<(Vec<f64>, usize)> = OnceLock::new();
    FB.get_or_init(|| {
        let n_fft = 2048;
        let (fmin, fmax) = (50.0, 23_500.0);
        let freqs = rfftfreq(n_fft, 1.0 / SR as f64);
        let mut centers: Vec<f64> = linspace(hz_to_erb(fmin), hz_to_erb(8000.0), 49)
            .iter()
            .take(48)
            .map(|&e| erb_to_hz(e))
            .collect();
        centers.extend(linspace(8000.0, 16000.0, 33).iter().take(32));
        centers.extend(linspace(16000.0, fmax, 17).iter().skip(1));
        let mut edges = vec![(20.0f64).max(fmin - 20.0)];
        edges.extend(&centers);
        edges.push((SR as f64 * 0.5).min(fmax + 400.0));
        let nb = freqs.len();
        let mut fb = vec![0.0; nb * centers.len()];
        for m in 0..centers.len() {
            let (fl, fc, fr) = (edges[m], edges[m + 1], edges[m + 2]);
            let mut w = vec![0.0; nb];
            for (k, f) in freqs.iter().enumerate() {
                let a = ((f - fl) / (fc - fl + 1e-6)).clamp(0.0, 1.0);
                let b = ((fr - f) / (fr - fc + 1e-6)).clamp(0.0, 1.0);
                w[k] = a.min(b);
            }
            let s = np_sum(&w);
            if s > 0.0 {
                for k in 0..nb {
                    fb[k * centers.len() + m] = w[k] / s;
                }
            }
        }
        let sel: Vec<usize> = (0..centers.len())
            .filter(|&m| centers[m] >= 4000.0 && centers[m] <= 7600.0)
            .collect();
        let ns = sel.len();
        let mut sub = vec![0.0; nb * ns];
        for (j, &m) in sel.iter().enumerate() {
            let mut col: Vec<f64> = (0..nb).map(|k| fb[k * centers.len() + m]).collect();
            // fb_sub.sum(axis=0) is an outer-axis (sequential) reduction
            let mut cs = 0.0;
            for v in &col {
                cs += v;
            }
            let den = cs.max(1e-8);
            for v in col.iter_mut() {
                *v /= den;
            }
            for k in 0..nb {
                sub[k * ns + j] = col[k];
            }
        }
        (sub, ns)
    })
}

/// Per-clip fric/tract statistics (`None` where the oracle omits the key).
#[derive(Debug, Clone, Default)]
pub struct FricTract {
    /// `fric_shape` (9 ERB bands)
    pub fric_shape: Option<Vec<f64>>,
    pub fric_hf: Option<f64>,
    /// `pool_stds[k]` for k in (1, 2, 4, 8)
    pub pool_stds: [Option<f64>; 4],
    pub tract_tilt: Option<f64>,
    pub tract_cep: Option<Vec<f64>>,
    pub tract_sharp: Option<f64>,
    pub nasal_mean: Option<f64>,
    pub nasal_std: Option<f64>,
    pub nasal_flux: Option<f64>,
    /// `true` when the oracle returned `{}` (clip too short or silent).
    pub empty: bool,
}

struct Range {
    lo: usize,
    hi: usize,
}

fn mask(freqs: &[f64], lo: f64, hi: f64) -> Range {
    let mut first = None;
    let mut last = 0;
    for (i, &f) in freqs.iter().enumerate() {
        if f >= lo && f <= hi {
            if first.is_none() {
                first = Some(i);
            }
            last = i;
        }
    }
    let lo_i = first.unwrap_or(0);
    Range {
        lo: lo_i,
        hi: last + 1,
    }
}

/// `_extract_fric_tract_clip`.
pub fn extract_fric_tract(y48: &[f64]) -> FricTract {
    let (fb, nb) = erb_fb();
    let nb = *nb;
    let (n_fft, hop, win) = (2048usize, 480usize, 1920usize);
    let mut out = FricTract::default();
    if y48.len() < win + hop * 8 {
        out.empty = true;
        return out;
    }
    let rms = (np_mean(&y48.iter().map(|v| v * v).collect::<Vec<_>>()) + 1e-16).sqrt();
    if rms < 1e-5 {
        out.empty = true;
        return out;
    }
    let yn: Vec<f64> = y48.iter().map(|v| v / rms * 0.1).collect();
    let hann = np_hanning(win);
    let freqs = rfftfreq(n_fft, 1.0 / SR as f64);
    let voice_m = mask(&freqs, 80.0, 3800.0);
    let low_m = mask(&freqs, 200.0, 1000.0);
    let mid_m = mask(&freqs, 1000.0, 3800.0);
    let p0_m = mask(&freqs, 200.0, 450.0);
    let p1_m = mask(&freqs, 850.0, 1250.0);
    let form_m = mask(&freqs, 200.0, 3800.0);
    let hi_m = mask(&freqs, 4000.0, 7600.0);
    let lo_fric_m = mask(&freqs, 80.0, 2000.0);
    let q_max = 32usize;
    let lifter: Vec<f64> = (1..=q_max)
        .map(|q| 0.5 * (1.0 + (PI * q as f64 / (q_max + 1) as f64).cos()))
        .collect();
    let mut full_lifter = vec![0.0; n_fft];
    for q in 0..q_max {
        full_lifter[1 + q] = lifter[q];
        full_lifter[n_fft - q_max + q] = lifter[q_max - 1 - q];
    }
    let eps = 1e-9;
    let n_frames = 1 + (yn.len() - win) / hop;
    let nf = freqs.len();
    let mut p = vec![0.0; n_frames * nf];
    let mut buf = vec![0.0; win];
    for t in 0..n_frames {
        for i in 0..win {
            buf[i] = yn[t * hop + i] * hann[i];
        }
        let sp = rfft(&buf, n_fft);
        for k in 0..nf {
            p[t * nf + k] = pow(sp[k]);
        }
    }
    let e_voice = row_means(&p, nf, voice_m.lo, voice_m.hi);
    let e_hi = row_means(&p, nf, hi_m.lo, hi_m.hi);
    let e_lo = row_means(&p, nf, lo_fric_m.lo, lo_fric_m.hi);
    let hf_ratio: Vec<f64> = (0..n_frames)
        .map(|t| (e_hi[t] + eps) / (e_lo[t] + e_hi[t] + eps))
        .collect();
    let q70 = np_quantile(&e_hi, 0.70);
    let active_hi: Vec<bool> = (0..n_frames)
        .map(|t| e_hi[t] > q70 && hf_ratio[t] > 0.08)
        .collect();
    // erb_p = P @ fb
    let mut erb_p = vec![0.0; n_frames * nb];
    for t in 0..n_frames {
        for j in 0..nb {
            let mut s = 0.0;
            for k in 0..nf {
                s += p[t * nf + k] * fb[k * nb + j];
            }
            erb_p[t * nb + j] = s;
        }
    }
    let n_active_hi = active_hi.iter().filter(|&&b| b).count();
    if n_active_hi >= 6 {
        let mut shape_rows = Vec::new();
        for t in 0..n_frames {
            if active_hi[t] {
                let lg: Vec<f64> = (0..nb)
                    .map(|j| 10.0 * (erb_p[t * nb + j] + eps).log10())
                    .collect();
                let m = np_mean(&lg);
                shape_rows.extend(lg.iter().map(|v| v - m));
            }
        }
        out.fric_shape = Some(col_means(&shape_rows, n_active_hi, nb));
        let hf: Vec<f64> = (0..n_frames)
            .filter(|&t| active_hi[t])
            .map(|t| 10.0 * (hf_ratio[t] + eps).log10())
            .collect();
        out.fric_hf = Some(np_median(&hf));
    }
    let active_any: Vec<bool> = (0..n_frames)
        .map(|t| (e_voice[t] + e_hi[t]) > 1e-7)
        .collect();
    let n_any = active_any.iter().filter(|&&b| b).count();
    if n_any >= 16 {
        let mut erb_act = Vec::with_capacity(n_any * nb);
        for t in 0..n_frames {
            if active_any[t] {
                erb_act.extend_from_slice(&erb_p[t * nb..(t + 1) * nb]);
            }
        }
        for (ki, &k) in [1usize, 2, 4, 8].iter().enumerate() {
            if n_any >= k * 3 {
                let (ep, rows) = if k == 1 {
                    (erb_act.clone(), n_any)
                } else {
                    let rows = n_any / k;
                    let mut ep = vec![0.0; rows * nb];
                    for r in 0..rows {
                        for j in 0..nb {
                            let mut s = erb_act[(r * k) * nb + j];
                            for u in 1..k {
                                s += erb_act[(r * k + u) * nb + j];
                            }
                            ep[r * nb + j] = s / k as f64;
                        }
                    }
                    (ep, rows)
                };
                let lg: Vec<f64> = ep.iter().map(|v| 10.0 * (v + eps).log10()).collect();
                let sd = col_stds(&lg, rows, nb);
                out.pool_stds[ki] = Some(np_mean(&sd));
            }
        }
    }
    let q35 = np_quantile(&e_voice, 0.35);
    let voiced: Vec<bool> = (0..n_frames)
        .map(|t| e_voice[t] > q35 && hf_ratio[t] < 0.20)
        .collect();
    let n_voiced = voiced.iter().filter(|&&b| b).count();
    if n_voiced >= 10 {
        let vt: Vec<usize> = (0..n_frames).filter(|&t| voiced[t]).collect();
        let mut tilts = Vec::with_capacity(n_voiced);
        let mut cep_acc = vec![0.0; q_max];
        let mut sharps = Vec::with_capacity(n_voiced);
        let mut half_log = vec![0.0; nf];
        for &t in &vt {
            let row = &p[t * nf..(t + 1) * nf];
            let lo_m = np_mean(&row[low_m.lo..low_m.hi]);
            let mi_m = np_mean(&row[mid_m.lo..mid_m.hi]);
            tilts.push(10.0 * ((lo_m + eps) / (mi_m + eps)).log10());
            for k in 0..nf {
                half_log[k] = 0.5 * (row[k] + eps).ln();
            }
            let spec: Vec<crate::fft::C64> = half_log
                .iter()
                .map(|&v| crate::fft::C64::new(v, 0.0))
                .collect();
            let cep = irfft(&spec, n_fft);
            for q in 0..q_max {
                cep_acc[q] += cep[1 + q] * lifter[q];
            }
            let lifted: Vec<f64> = cep.iter().zip(&full_lifter).map(|(c, l)| c * l).collect();
            let env = rfft(&lifted, n_fft);
            let envr: Vec<f64> = env[form_m.lo..form_m.hi].iter().map(|c| c.re).collect();
            sharps.push(np_std(&envr));
        }
        out.tract_tilt = Some(np_median(&tilts));
        out.tract_cep = Some(cep_acc.iter().map(|v| v / n_voiced as f64).collect());
        out.tract_sharp = Some(np_median(&sharps));
        let r_nasal: Vec<f64> = (0..n_frames)
            .map(|t| {
                let row = &p[t * nf..(t + 1) * nf];
                ((np_mean(&row[p0_m.lo..p0_m.hi]) + eps) / (np_mean(&row[p1_m.lo..p1_m.hi]) + eps))
                    .ln()
            })
            .collect();
        let rv: Vec<f64> = vt.iter().map(|&t| r_nasal[t]).collect();
        out.nasal_mean = Some(np_mean(&rv));
        out.nasal_std = Some(np_std(&rv));
        let vp: Vec<usize> = (0..n_frames - 1)
            .filter(|&t| voiced[t + 1] && voiced[t])
            .collect();
        if vp.len() >= 6 {
            let df: Vec<f64> = vp.iter().map(|&t| r_nasal[t + 1] - r_nasal[t]).collect();
            out.nasal_flux = Some(np_std(&df));
        }
    }
    out
}

/// Everything the oracle derives from the 48 kHz signal for one clip.
#[derive(Debug, Clone)]
pub struct Stage48 {
    pub clk: [f64; 8],
    pub env_seg: Vec<f32>,
    pub tiles: Vec<Tiles>,
    pub fric: FricTract,
}

/// 4-7 kHz band-pass the oracle uses (`_bandpass_sos(y48, 4000, 7000)`).
pub fn band_4_7k(y48: &[f64]) -> Vec<f64> {
    sos::bandpass_guarded(&sos::BP_4000_7000_48K, y48)
}

/// Run the 48 kHz stage on `y48` (the raw-level 48 kHz signal in the engine
/// path; the unit-RMS one in the anchor-bank path -- the caller decides).
pub fn stage48(y48: &[f64]) -> Stage48 {
    let yb = band_4_7k(y48);
    let mut clk = [0.0; 8];
    for (i, (_, hs)) in CLOCK_HOPS_MS.iter().enumerate() {
        clk[i] = clock_texture_score(&yb, *hs, &DEFAULT_LAGS, 32);
    }
    let env_seg = env_seg_1ms(&yb);
    let tiles = TILE_HOPS_MS
        .iter()
        .map(|(_, hs)| extract_top_unit_tiles(&yb, *hs, 0.80))
        .collect();
    let fric = extract_fric_tract(y48);
    Stage48 {
        clk,
        env_seg,
        tiles,
        fric,
    }
}
