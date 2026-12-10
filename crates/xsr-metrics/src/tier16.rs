//! The 16 kHz half of the per-clip measurement: onset sharpness, modulation
//! share, PSHT periodicity, mid-band cepstral sharpness, LPC-residual
//! statistics, cycle jitter/shimmer and the 12-track PCT features.
//! Ported from the inline body of `_analyze_clip_v6_worker` and from
//! `_extract_onset_sharpness_16k`, `_extract_mod_gt_12_5hz_share_16k`,
//! `_batch_lpc_residual_kurtosis`, `_extract_cycle_jitter_shimmer_16k`,
//! `_extract_pct_bandpass_velocities` (oracle 594ad86).

use crate::fft::{fft_inplace, ifft_inplace, irfft, pow, rfft, C64};
use crate::npcompat::*;
use crate::rowops::*;
use crate::sos;
use std::f64::consts::{LN_10, PI};

pub const SR16: usize = 16_000;

/// Row-major `rows x 12` matrix of PCT track features.
#[derive(Debug, Clone, Default)]
pub struct Mat12 {
    pub data: Vec<f64>,
}
impl Mat12 {
    pub fn rows(&self) -> usize {
        self.data.len() / 12
    }
}

/// Everything the oracle derives from the unit-RMS 16 kHz signal.
#[derive(Debug, Clone)]
pub struct Stage16 {
    pub psht: f64,
    pub mid_sh: f64,
    pub lpr_lk: Vec<f64>,
    pub lpr_cr: Vec<f64>,
    pub lpr_pvar: Vec<f64>,
    pub lpr_asym: Vec<f64>,
    pub onset_r20: Vec<f64>,
    pub onset_pre: Vec<f64>,
    pub cycle_jitter_pct: f64,
    pub cycle_shimmer_db: f64,
    pub mod_gt_12_5hz: f64,
    pub t_act: Mat12,
    pub t_prev: Mat12,
    pub t_next: Mat12,
    pub bp_vs: Mat12,
    pub bp_vf: Mat12,
}

fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x.clamp(-40.0, 40.0)).exp())
}

/// `_extract_onset_sharpness_16k` -> `(rise20_ms, pre_echo_db)` per onset.
pub fn onset_sharpness(y16: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let none = (Vec::new(), Vec::new());
    if y16.len() < (0.30 * SR16 as f64) as usize {
        return none;
    }
    let yb = sos::bandpass_guarded(&sos::BP_1500_7000_16K, y16);
    let win = 4usize;
    let pad_l = win / 2;
    let pad_r = win - 1 - pad_l;
    let n = yb.len();
    let sq: Vec<f64> = yb.iter().map(|v| v * v).collect();
    // np.pad(..., mode="reflect")
    let mut sq_pad = Vec::with_capacity(n + pad_l + pad_r);
    for i in (1..=pad_l).rev() {
        sq_pad.push(sq[i]);
    }
    sq_pad.extend_from_slice(&sq);
    for i in 1..=pad_r {
        sq_pad.push(sq[n - 1 - i]);
    }
    let mut cs = Vec::with_capacity(sq_pad.len() + 1);
    cs.push(0.0);
    let mut acc = 0.0;
    for v in &sq_pad {
        acc += v;
        cs.push(acc);
    }
    let e_fast: Vec<f64> = (0..cs.len() - win)
        .map(|i| (cs[i + win] - cs[i]) / win as f64)
        .collect();
    let l: Vec<f64> = e_fast
        .iter()
        .map(|&e| 10.0 * e.max(1e-14).log10())
        .collect();
    let step = 16usize;
    let n_ms = e_fast.len() / step;
    if n_ms < 120 {
        return none;
    }
    let l1: Vec<f64> = (0..n_ms)
        .map(|i| {
            10.0 * np_mean(&e_fast[i * step..(i + 1) * step])
                .max(1e-14)
                .log10()
        })
        .collect();
    let (closure_db, jump_db) = (-54.0, 26.0);
    let mut pos: Vec<usize> = Vec::new();
    let mut last: i64 = -1_000_000_000;
    for i in 60..n_ms.saturating_sub(40) {
        let clo = &l1[i - 45..i - 5];
        let med = np_median(clo);
        let cmax = clo.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let nmax = l1[i..i + 6]
            .iter()
            .cloned()
            .fold(f64::NEG_INFINITY, f64::max);
        if med < closure_db
            && cmax < med + 8.0
            && nmax > med + jump_db
            && l1[i - 1] < med + 12.0
            && med + 12.0 <= l1[i]
            && (i * step) as i64 - last >= 1600
        {
            pos.push(i * step);
            last = (i * step) as i64;
        }
    }
    if pos.is_empty() {
        return none;
    }
    let onsets: Vec<usize> = pos
        .into_iter()
        .filter(|&o| o > 800 && o + 340 < l.len())
        .collect();
    if onsets.is_empty() {
        return none;
    }
    let mut r20 = Vec::new();
    let mut pre = Vec::new();
    for &o in &onsets {
        let seg: Vec<f64> = (0..400).map(|k| l[o + k - 160]).collect();
        let floor = np_mean(&l[o - 720..o - 320]);
        let pre_echo = np_mean(&l[o - 192..o - 64]) - floor;
        let t26 = seg
            .iter()
            .position(|&v| v >= floor + 26.0)
            .unwrap_or(seg.len() - 17);
        let terms: Vec<f64> = seg
            .iter()
            .enumerate()
            .map(|(t, &v)| {
                let w = if t <= t26 + 16 { 1.0 } else { 0.0 };
                let lo = sigmoid((v - (floor + 6.0)) / 1.0);
                let hi = sigmoid((v - (floor + 26.0)) / 1.0);
                lo * (1.0 - hi) * w
            })
            .collect();
        r20.push(np_sum(&terms) / step as f64);
        pre.push(pre_echo);
    }
    (r20, pre)
}

fn mod_erb_fb() -> &'static Vec<f64> {
    static FB: std::sync::OnceLock<Vec<f64>> = std::sync::OnceLock::new();
    FB.get_or_init(|| {
        let n_fft = 160;
        let freqs = rfftfreq(n_fft, 1.0 / SR16 as f64);
        let h2e = |f: f64| 21.4 * (1.0 + 0.00437 * f).log10();
        let edges = linspace(h2e(4000.0), h2e(7000.0), 10);
        let nf = freqs.len();
        let mut fb = vec![0.0; nf * 8];
        for k in 0..8 {
            let (lo, ce, hi) = (edges[k], edges[k + 1], edges[k + 2]);
            let w: Vec<f64> = freqs
                .iter()
                .map(|&f| {
                    let e_f = h2e(f);
                    ((e_f - lo) / (ce - lo + 1e-8))
                        .min((hi - e_f) / (hi - ce + 1e-8))
                        .clamp(0.0, 1.0)
                })
                .collect();
            let sw = np_sum(&w);
            if sw > 0.0 {
                for i in 0..nf {
                    fb[i * 8 + k] = w[i] / sw;
                }
            }
        }
        fb
    })
}

/// `_extract_mod_gt_12_5hz_share_16k` (NaN when the oracle returns NaN).
pub fn mod_gt_12_5hz_share(y16: &[f64]) -> f64 {
    let (n_fft, hop) = (160usize, 40usize);
    if y16.len() < n_fft + hop * 64 {
        return f64::NAN;
    }
    let n_frames = 1 + (y16.len() - n_fft) / hop;
    let hann = hann_periodic(n_fft);
    let fb = mod_erb_fb();
    let nf = n_fft / 2 + 1;
    let mut s = vec![0.0; n_frames * 8];
    let mut buf = vec![0.0; n_fft];
    let mut p = vec![0.0; nf];
    for t in 0..n_frames {
        for i in 0..n_fft {
            buf[i] = y16[t * hop + i] * hann[i];
        }
        let sp = rfft(&buf, n_fft);
        for k in 0..nf {
            let a = sp[k].re.hypot(sp[k].im);
            p[k] = a * a;
        }
        for b in 0..8 {
            let mut e = 0.0;
            for k in 0..nf {
                e += p[k] * fb[k * 8 + b];
            }
            s[t * 8 + b] = 10.0 * (e + 1e-10).log10();
        }
    }
    let m = col_means(&s, n_frames, 8);
    for t in 0..n_frames {
        for b in 0..8 {
            s[t * 8 + b] -= m[b];
        }
    }
    let seg_len = n_frames.min(256);
    let seg_hop = (seg_len / 4).max(16);
    if n_frames < seg_len {
        return f64::NAN;
    }
    let n_seg = 1 + (n_frames - seg_len) / seg_hop;
    let w_seg = hann_periodic(seg_len);
    let nfm = seg_len / 2 + 1;
    let mut pm_acc = vec![0.0; nfm];
    for si in 0..n_seg {
        let blk_rows = &s[si * seg_hop * 8..(si * seg_hop + seg_len) * 8];
        let bm = col_means(blk_rows, seg_len, 8);
        let mut spec_pow = vec![[0.0f64; 8]; nfm];
        for b in 0..8 {
            let col: Vec<f64> = (0..seg_len)
                .map(|t| (blk_rows[t * 8 + b] - bm[b]) * w_seg[t])
                .collect();
            let sp = rfft(&col, seg_len);
            for k in 0..nfm {
                spec_pow[k][b] = sp[k].re * sp[k].re + sp[k].im * sp[k].im;
            }
        }
        for k in 0..nfm {
            pm_acc[k] += np_mean(&spec_pow[k]);
        }
    }
    let pm: Vec<f64> = pm_acc.iter().map(|v| v / n_seg as f64).collect();
    let fm = rfftfreq(seg_len, hop as f64 / SR16 as f64);
    let num: Vec<f64> = (0..nfm)
        .filter(|&k| fm[k] >= 12.5 && fm[k] < 60.0)
        .map(|k| pm[k])
        .collect();
    let den: Vec<f64> = (0..nfm)
        .filter(|&k| fm[k] >= 1.0 && fm[k] < 60.0)
        .map(|k| pm[k])
        .collect();
    let r = np_sum(&num) / (np_sum(&den) + 1e-12);
    r.clamp(0.0, 1.0)
}

/// Per-frame LPC-18 residual statistics
/// `(log1p_kurtosis, crest, hilbert_phase_var, glottal_asym)`.
pub fn lpc_residual_stats(y16: &[f64], win: usize, hop: usize, order: usize) -> [Vec<f64>; 4] {
    if y16.len() < win + hop {
        return [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
    }
    let mut yp = vec![0.0; y16.len()];
    yp[0] = y16[0];
    for i in 1..y16.len() {
        yp[i] = y16[i] - 0.97 * y16[i - 1];
    }
    let n_frames = 1 + (yp.len() - win) / hop;
    let hanw = np_hanning(win);
    let (mut lk, mut cr, mut pv, mut ga) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let resn = win - order;
    let mut hil_h = vec![0.0; resn];
    hil_h[0] = 1.0;
    if resn % 2 == 0 {
        hil_h[resn / 2] = 1.0;
        for v in hil_h.iter_mut().take(resn / 2).skip(1) {
            *v = 2.0;
        }
    } else {
        hil_h[0] = 1.0;
        for v in hil_h.iter_mut().take(resn.div_ceil(2)).skip(1) {
            *v = 2.0;
        }
    }
    for t in 0..n_frames {
        let f = &yp[t * hop..t * hop + win];
        let fw: Vec<f64> = f.iter().zip(&hanw).map(|(a, b)| a * b).collect();
        let spec = rfft(&fw, 1024);
        let pw: Vec<C64> = spec
            .iter()
            .map(|c| C64::new(c.re * c.re + c.im * c.im, 0.0))
            .collect();
        let rr = irfft(&pw, 1024);
        let mut r: Vec<f64> = rr[..=order].to_vec();
        r[0] = (r[0] * 1.0001).max(1e-12);
        let mut a = vec![0.0; order];
        let mut err = r[0];
        for m in 0..order {
            let k;
            if m == 0 {
                k = (-r[1] / err).clamp(-0.995, 0.995);
                a[0] = k;
            } else {
                let prod: Vec<f64> = (0..m).map(|j| a[j] * r[m - j]).collect();
                let acc = r[m + 1] + np_sum(&prod);
                k = (-acc / err.max(1e-14)).clamp(-0.995, 0.995);
                let a_prev: Vec<f64> = a[..m].to_vec();
                for j in 0..m {
                    a[j] = a_prev[j] + k * a_prev[m - 1 - j];
                }
                a[m] = k;
            }
            err = (err * (1.0 - k * k)).max(1e-14);
        }
        let mut res: Vec<f64> = f[order..].to_vec();
        for (m, am) in a.iter().enumerate() {
            let src = &f[order - 1 - m..win - 1 - m];
            for (rv, sv) in res.iter_mut().zip(src) {
                *rv += am * sv;
            }
        }
        let mean_r = np_mean(&res);
        let d: Vec<f64> = res.iter().map(|v| v - mean_r).collect();
        let d2: Vec<f64> = d.iter().map(|v| v * v).collect();
        let v = np_mean(&d2) + 1e-14;
        let sd = v.sqrt();
        let d4: Vec<f64> = d2.iter().map(|v| v * v).collect();
        let k_ex = np_mean(&d4) / (v * v) - 3.0;
        lk.push((k_ex.max(0.0)).ln_1p());
        let mx = res.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        cr.push(mx / sd);
        // analytic signal (scipy.signal.hilbert) of d
        let mut z: Vec<C64> = d.iter().map(|&v| C64::new(v, 0.0)).collect();
        fft_inplace(&mut z);
        for (c, h) in z.iter_mut().zip(&hil_h) {
            *c *= *h;
        }
        ifft_inplace(&mut z);
        let mut sre = Vec::with_capacity(resn - 1);
        let mut sim = Vec::with_capacity(resn - 1);
        let mut sw = Vec::with_capacity(resn - 1);
        for i in 1..resn {
            let prod = z[i] * z[i - 1].conj();
            let ab = prod.re.hypot(prod.im);
            let u = C64::new(prod.re / (ab + 1e-14), prod.im / (ab + 1e-14));
            let w = z[i].re.hypot(z[i].im) + 1e-12;
            sre.push(u.re * w);
            sim.push(u.im * w);
            sw.push(w);
        }
        let mag = np_sum(&sre).hypot(np_sum(&sim));
        pv.push((1.0 - mag / np_sum(&sw)).clamp(0.0, 1.0));
        let sk: Vec<f64> = d.iter().map(|v| (v / sd).powf(3.0)).collect();
        ga.push(np_mean(&sk).abs());
    }
    [lk, cr, pv, ga]
}

fn convolve_valid_sym(a: &[f64], kern: &[f64; 5]) -> Vec<f64> {
    (0..a.len() - 4)
        .map(|i| {
            let mut s = 0.0;
            for j in 0..5 {
                s += a[i + j] * kern[4 - j];
            }
            s
        })
        .collect()
}

/// `_extract_cycle_jitter_shimmer_16k` -> `(jitter_pct, shimmer_db)`.
pub fn cycle_jitter_shimmer(y16: &[f64], lags: &[usize], v_strong: &[bool]) -> (f64, f64) {
    let nan = (f64::NAN, f64::NAN);
    if y16.len() < 3200 || v_strong.iter().filter(|&&b| b).count() < 8 {
        return nan;
    }
    let y_lp = match sos::sosfiltfilt(&sos::LP_3000_16K_ORDER4, y16) {
        Ok(v) => v,
        Err(_) => return nan,
    };
    let (hop, t0) = (160.0f64, 320.0f64);
    let f0_frames: Vec<f64> = lags
        .iter()
        .map(|&l| SR16 as f64 / (l as f64).clamp(33.0, 267.0))
        .collect();
    let nfr = f0_frames.len() as i64;
    let n = y16.len();
    let mut ph = Vec::with_capacity(n);
    let mut acc = 0.0;
    let mut f_s = Vec::with_capacity(n);
    let mut v_s = Vec::with_capacity(n);
    for i in 0..n {
        let idx = (((i as f64 - t0) / hop).round_ties_even() as i64).clamp(0, nfr - 1) as usize;
        f_s.push(f0_frames[idx]);
        v_s.push(v_strong[idx]);
        acc += f0_frames[idx] / SR16 as f64;
        ph.push(acc);
    }
    let mut marks: Vec<usize> = (1..n)
        .filter(|&i| ph[i].floor() > ph[i - 1].floor() && v_s[i])
        .collect();
    if marks.len() < 16 {
        return nan;
    }
    let mut per0: Vec<f64> = marks.iter().map(|&m| SR16 as f64 / f_s[m]).collect();
    let med_per = np_median(&per0);
    let wc = (med_per.round_ties_even() as i64).min(280).max(24) as usize;
    let pmax = per0.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let lmax = (pmax * 1.25) as usize + 3;
    let keep: Vec<bool> = marks
        .iter()
        .map(|&m| m + wc + lmax + 2 < y_lp.len())
        .collect();
    marks = marks
        .iter()
        .zip(&keep)
        .filter(|(_, &k)| k)
        .map(|(&m, _)| m)
        .collect();
    per0 = per0
        .iter()
        .zip(&keep)
        .filter(|(_, &k)| k)
        .map(|(&p, _)| p)
        .collect();
    if marks.len() < 12 {
        return nan;
    }
    let nm = marks.len();
    let nfft = 1usize << ((2 * wc + lmax) as f64).log2().ceil() as u32;
    let mut c = vec![0.0; nm * lmax];
    for (r, &m) in marks.iter().enumerate() {
        let seg: Vec<f64> = (0..wc + lmax).map(|i| y_lp[m + i]).collect();
        let fr = rfft(&seg[..wc], nfft);
        let fs = rfft(&seg, nfft);
        let prod: Vec<C64> = fr.iter().zip(&fs).map(|(a, b)| a.conj() * b).collect();
        let cc = irfft(&prod, nfft);
        let mut cs = Vec::with_capacity(seg.len() + 1);
        cs.push(0.0);
        let mut a = 0.0;
        for v in &seg {
            a += v * v;
            cs.push(a);
        }
        let e0 = cs[wc] - cs[0];
        for l in 0..lmax {
            let el = cs[wc + l] - cs[l];
            c[r * lmax + l] = cc[l] / (e0 * el).max(1e-16).sqrt();
        }
    }
    let mut period = vec![0.0; nm];
    let mut bvals = vec![0.0; nm];
    for r in 0..nm {
        let mut best = 0usize;
        let mut bv = f64::NEG_INFINITY;
        for l in 0..lmax {
            let lf = l as f64;
            let ok = lf >= 0.8 * per0[r] && lf <= 1.25 * per0[r];
            let v = if ok { c[r * lmax + l] } else { -2.0 };
            if v > bv {
                bv = v;
                best = l;
            }
        }
        let k = best.clamp(1, lmax - 2);
        let (a, b, d) = (c[r * lmax + k - 1], c[r * lmax + k], c[r * lmax + k + 1]);
        let denom = a - 2.0 * b + d;
        let off = if denom.abs() > 1e-9 {
            0.5 * (a - d) / denom
        } else {
            0.0
        };
        period[r] = k as f64 + off.clamp(-0.5, 0.5);
        bvals[r] = b;
    }
    let amp_db: Vec<f64> = marks
        .iter()
        .map(|&m| {
            let sq: Vec<f64> = y16[m..m + wc].iter().map(|v| v * v).collect();
            20.0 * (np_mean(&sq) + 1e-12).sqrt().log10()
        })
        .collect();
    let contig: Vec<bool> = (0..nm - 1)
        .map(|i| ((marks[i + 1] - marks[i]) as f64) < 1.6 * per0[i])
        .collect();
    let ng = contig.len() - 3;
    let good: Vec<bool> = (0..ng)
        .map(|i| contig[i] && contig[i + 1] && contig[i + 2] && contig[i + 3] && bvals[i + 2] > 0.5)
        .collect();
    if good.iter().filter(|&&g| g).count() < 5 {
        return nan;
    }
    let kern = [
        3.0 / 35.0,
        -12.0 / 35.0,
        18.0 / 35.0,
        -12.0 / 35.0,
        3.0 / 35.0,
    ];
    // numpy divides the integer-valued kernel by 35 elementwise: replicate
    let kern = {
        let k0 = [3.0, -12.0, 18.0, -12.0, 3.0f64];
        let mut o = [0.0; 5];
        for i in 0..5 {
            o[i] = k0[i] / 35.0;
        }
        let _ = kern;
        o
    };
    let cv_p = convolve_valid_sym(&period, &kern);
    let cv_a = convolve_valid_sym(&amp_db, &kern);
    let rt: Vec<f64> = (0..ng)
        .filter(|&i| good[i])
        .map(|i| (cv_p[i] / period[i + 2].max(1.0)).abs())
        .collect();
    let ra: Vec<f64> = (0..ng)
        .filter(|&i| good[i])
        .map(|i| cv_a[i].abs())
        .collect();
    (100.0 * np_median(&rt), np_median(&ra))
}

/// `_extract_pct_bandpass_velocities`.
pub fn pct_bandpass_velocities(t12: &Mat12, act: &[bool]) -> (Mat12, Mat12) {
    let n = t12.rows();
    if n < 24 {
        return (Mat12::default(), Mat12::default());
    }
    let mut outs: Vec<Vec<f64>> = Vec::new();
    for sos_t in [&sos::PCT_SLOW_2_9HZ, &sos::PCT_FAST_9_28HZ] {
        let mut filt = vec![0.0; n * 12];
        for c in 0..12 {
            let col: Vec<f64> = (0..n).map(|r| t12.data[r * 12 + c]).collect();
            match sos::sosfiltfilt(sos_t, &col) {
                Ok(y) => {
                    for r in 0..n {
                        filt[r * 12 + c] = y[r];
                    }
                }
                Err(_) => return (Mat12::default(), Mat12::default()),
            }
        }
        outs.push(filt);
    }
    let act_v: Vec<bool> = (0..n - 1).map(|i| act[i + 1] && act[i]).collect();
    if act_v.iter().filter(|&&b| b).count() < 8 {
        return (Mat12::default(), Mat12::default());
    }
    let mut res = Vec::new();
    for filt in &outs {
        let mut v = Vec::new();
        for i in 0..n - 1 {
            if act_v[i] {
                for c in 0..12 {
                    v.push(filt[(i + 1) * 12 + c] - filt[i * 12 + c]);
                }
            }
        }
        res.push(Mat12 { data: v });
    }
    let f = res.pop().unwrap_or_default();
    let s = res.pop().unwrap_or_default();
    (s, f)
}

struct Masks {
    low: (usize, usize),
    mid1: (usize, usize),
    mid2: (usize, usize),
    fric: (usize, usize),
    voice: (usize, usize),
    tlo: (usize, usize),
    thi: (usize, usize),
    p0: (usize, usize),
    p1: (usize, usize),
    comm: (usize, usize),
}

fn range(freqs: &[f64], lo: f64, hi: f64) -> (usize, usize) {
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
    (first.unwrap_or(0), last + 1)
}

fn masks16(freqs: &[f64]) -> Masks {
    Masks {
        low: range(freqs, 80.0, 500.0),
        mid1: range(freqs, 500.0, 2000.0),
        mid2: range(freqs, 2000.0, 4000.0),
        fric: range(freqs, 4000.0, 7600.0),
        voice: range(freqs, 80.0, 3800.0),
        tlo: range(freqs, 200.0, 1000.0),
        thi: range(freqs, 1000.0, 3800.0),
        p0: range(freqs, 200.0, 450.0),
        p1: range(freqs, 850.0, 1250.0),
        comm: range(freqs, 80.0, 7600.0),
    }
}

fn argmax_first(v: &[f64]) -> usize {
    let mut best = 0;
    for (i, &x) in v.iter().enumerate() {
        if x > v[best] {
            best = i;
        }
    }
    best
}

/// Run the whole 16 kHz stage on the unit-RMS (`rms = 0.1`) 16 kHz signal.
pub fn stage16(y16: &[f64]) -> Stage16 {
    let (onset_r20, onset_pre) = onset_sharpness(y16);
    let mod_gt_12_5hz = mod_gt_12_5hz_share(y16);
    let mut out = Stage16 {
        psht: f64::NAN,
        mid_sh: f64::NAN,
        lpr_lk: Vec::new(),
        lpr_cr: Vec::new(),
        lpr_pvar: Vec::new(),
        lpr_asym: Vec::new(),
        onset_r20,
        onset_pre,
        cycle_jitter_pct: f64::NAN,
        cycle_shimmer_db: f64::NAN,
        mod_gt_12_5hz,
        t_act: Mat12::default(),
        t_prev: Mat12::default(),
        t_next: Mat12::default(),
        bp_vs: Mat12::default(),
        bp_vf: Mat12::default(),
    };
    let (n_fft, hop, win) = (1024usize, 160usize, 640usize);
    if y16.len() < win + hop * 10 {
        return out;
    }
    let hann = np_hanning(win);
    let freqs = rfftfreq(n_fft, 1.0 / SR16 as f64);
    let nf = freqs.len();
    let eps = 1e-9;
    let m = masks16(&freqs);
    let q_max = 24usize;
    let lifter: Vec<f64> = (1..=q_max)
        .map(|q| 0.5 * (1.0 + (PI * q as f64 / (q_max + 1) as f64).cos()))
        .collect();
    let mut full_lifter = vec![0.0; n_fft];
    for q in 0..q_max {
        full_lifter[1 + q] = lifter[q];
        full_lifter[n_fft - q_max + q] = lifter[q_max - 1 - q];
    }
    let n_frames = 1 + (y16.len() - win) / hop;
    let mut p = vec![0.0; n_frames * nf];
    let mut buf = vec![0.0; win];
    for t in 0..n_frames {
        for i in 0..win {
            buf[i] = y16[t * hop + i] * hann[i];
        }
        let sp = rfft(&buf, n_fft);
        for k in 0..nf {
            p[t * nf + k] = pow(sp[k]);
        }
    }
    let e_low = row_means(&p, nf, m.low.0, m.low.1);
    let e_mid1 = row_means(&p, nf, m.mid1.0, m.mid1.1);
    let e_mid2 = row_means(&p, nf, m.mid2.0, m.mid2.1);
    let e_fric = row_means(&p, nf, m.fric.0, m.fric.1);
    let e_voice = row_means(&p, nf, m.voice.0, m.voice.1);
    let hf_ratio: Vec<f64> = (0..n_frames)
        .map(|t| (e_fric[t] + eps) / (e_low[t] + e_mid1[t] + e_fric[t] + eps))
        .collect();
    let vf: Vec<f64> = (0..n_frames).map(|t| e_voice[t] + e_fric[t]).collect();
    let thr_act = np_quantile(&vf, 0.20).max(1e-7);
    let active: Vec<bool> = vf.iter().map(|&v| v > thr_act).collect();
    let q35 = np_quantile(&e_voice, 0.35);
    let voiced_mask: Vec<bool> = (0..n_frames)
        .map(|t| e_voice[t] > q35 && hf_ratio[t] < 0.25)
        .collect();

    let mut mid_sharp_f = vec![0.0; n_frames];
    let mut half_log = vec![C64::new(0.0, 0.0); nf];
    for t in 0..n_frames {
        for k in 0..nf {
            half_log[k] = C64::new(0.5 * (p[t * nf + k] + eps).ln(), 0.0);
        }
        let cep = irfft(&half_log, n_fft);
        let lifted: Vec<f64> = cep.iter().zip(&full_lifter).map(|(c, l)| c * l).collect();
        let env = rfft(&lifted, n_fft);
        let envm: Vec<f64> = env[m.mid2.0..m.mid2.1].iter().map(|c| c.re).collect();
        mid_sharp_f[t] = np_std(&envm) * (20.0 / LN_10);
    }
    let vs: Vec<f64> = (0..n_frames)
        .filter(|&t| voiced_mask[t])
        .map(|t| mid_sharp_f[t])
        .collect();
    if vs.len() >= 6 {
        out.mid_sh = np_median(&vs);
    }

    let y_lo = sos::bandpass_guarded(&sos::BP_80_1000_16K, y16);
    let y_mid = sos::bandpass_guarded(&sos::BP_2000_4000_16K, y16);
    let zcr: Vec<f64> = (0..n_frames)
        .map(|t| {
            let f = &y16[t * hop..t * hop + win];
            let cnt = (1..win).filter(|&i| f[i] * f[i - 1] < 0.0).count();
            cnt as f64 / (win - 1) as f64
        })
        .collect();
    let (lag_min, lag_max) = (40usize, 240usize);
    let mut f0_per = vec![0.0; n_frames];
    let mut lags = vec![0usize; n_frames];
    let mut mid_per = vec![0.0; n_frames];
    for t in 0..n_frames {
        let fl = &y_lo[t * hop..t * hop + win];
        let spl = rfft(fl, 2048);
        let pl: Vec<C64> = spl
            .iter()
            .map(|c| C64::new(c.re * c.re + c.im * c.im, 0.0))
            .collect();
        let acl = irfft(&pl, 2048);
        let r_sub: Vec<f64> = (lag_min..=lag_max)
            .map(|l| acl[l] / (acl[0] + 1e-14))
            .collect();
        let bo = argmax_first(&r_sub);
        f0_per[t] = r_sub[bo].clamp(0.0, 1.0);
        lags[t] = lag_min + bo;
        let fm = &y_mid[t * hop..t * hop + win];
        let spm = rfft(fm, 2048);
        let pm: Vec<C64> = spm
            .iter()
            .map(|c| C64::new(c.re * c.re + c.im * c.im, 0.0))
            .collect();
        let acm = irfft(&pm, 2048);
        let norm = acm[0] + 1e-14;
        let mut mx = f64::NEG_INFINITY;
        for d in [-1i64, 0, 1] {
            let idx = (lags[t] as i64 + d).clamp(lag_min as i64, lag_max as i64) as usize;
            mx = mx.max(acm[idx] / norm);
        }
        let win_corr = win as f64 / (win as f64 - lags[t] as f64).max(1.0);
        mid_per[t] = (mx * win_corr).clamp(0.0, 1.0);
    }
    let v_strong: Vec<bool> = (0..n_frames)
        .map(|t| voiced_mask[t] && f0_per[t] >= 0.45)
        .collect();
    let ps: Vec<f64> = (0..n_frames)
        .filter(|&t| v_strong[t])
        .map(|t| mid_per[t])
        .collect();
    if ps.len() >= 6 {
        out.psht = np_median(&ps);
    }
    let (jit, shim) = cycle_jitter_shimmer(y16, &lags, &v_strong);
    out.cycle_jitter_pct = jit;
    out.cycle_shimmer_db = shim;

    let [lk_f, cr_f, pvar_f, gasym_f] = lpc_residual_stats(y16, 400, 160, 18);
    let m_len = n_frames.min(lk_f.len());
    if m_len >= 12 {
        let vm: Vec<usize> = (0..m_len)
            .filter(|&t| v_strong[t] && lk_f[t] > 0.0)
            .collect();
        if vm.len() >= 6 {
            out.lpr_lk = vm.iter().map(|&t| lk_f[t]).collect();
            out.lpr_cr = vm.iter().map(|&t| cr_f[t]).collect();
            out.lpr_pvar = vm.iter().map(|&t| pvar_f[t]).collect();
            out.lpr_asym = vm.iter().map(|&t| gasym_f[t]).collect();
        }
        let ncomm = m.comm.1 - m.comm.0;
        let mut log_pc = vec![0.0; m_len * ncomm];
        for t in 0..m_len {
            for k in 0..ncomm {
                log_pc[t * ncomm + k] = (p[t * nf + m.comm.0 + k] + eps).ln();
            }
        }
        let mut flux = vec![0.0; m_len];
        for t in 1..m_len {
            let d2: Vec<f64> = (0..ncomm)
                .map(|k| {
                    let d = log_pc[t * ncomm + k] - log_pc[(t - 1) * ncomm + k];
                    d * d
                })
                .collect();
            flux[t] = np_mean(&d2).sqrt();
        }
        let mut t12 = Mat12 {
            data: vec![0.0; m_len * 12],
        };
        for t in 0..m_len {
            let row = &p[t * nf..(t + 1) * nf];
            let tilt = 10.0
                * ((np_mean(&row[m.tlo.0..m.tlo.1]) + eps)
                    / (np_mean(&row[m.thi.0..m.thi.1]) + eps))
                    .log10();
            let nasal = ((np_mean(&row[m.p0.0..m.p0.1]) + eps)
                / (np_mean(&row[m.p1.0..m.p1.1]) + eps))
                .ln();
            let r = &mut t12.data[t * 12..(t + 1) * 12];
            r[0] = (e_low[t] + eps).ln();
            r[1] = (e_mid1[t] + eps).ln();
            r[2] = (e_mid2[t] + eps).ln();
            r[3] = (e_fric[t] + eps).ln();
            r[4] = tilt;
            r[5] = nasal;
            r[6] = f0_per[t];
            r[7] = mid_per[t];
            r[8] = mid_sharp_f[t];
            r[9] = zcr[t];
            r[10] = lk_f[t];
            r[11] = flux[t];
        }
        let act = &active[..m_len];
        if act.iter().filter(|&&a| a).count() >= 12 {
            for t in 0..m_len {
                if act[t] {
                    out.t_act
                        .data
                        .extend_from_slice(&t12.data[t * 12..(t + 1) * 12]);
                }
            }
        }
        let both: Vec<bool> = (0..m_len - 1).map(|t| act[t + 1] && act[t]).collect();
        if both.iter().filter(|&&b| b).count() >= 8 {
            for t in 0..m_len - 1 {
                if both[t] {
                    out.t_prev
                        .data
                        .extend_from_slice(&t12.data[t * 12..(t + 1) * 12]);
                    out.t_next
                        .data
                        .extend_from_slice(&t12.data[(t + 1) * 12..(t + 2) * 12]);
                }
            }
        }
        let (bs, bf) = pct_bandpass_velocities(&t12, act);
        out.bp_vs = bs;
        out.bp_vf = bf;
    }
    out
}
