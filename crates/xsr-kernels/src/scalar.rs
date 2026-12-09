//! Portable scalar references for every kernel (0-ULP reference for INT8 and FMA ops).

use crate::quant::{PackedF32, PackedI8, KG, NR};

pub(crate) fn row_range(x: &[f32]) -> (f32, f32) {
    let (mut lo, mut hi) = (f32::INFINITY, f32::NEG_INFINITY);
    for &v in x {
        lo = lo.min(v);
        hi = hi.max(v);
    }
    (lo, hi)
}

pub(crate) fn row_params(lo: f32, hi: f32, qmax: f32) -> Option<(f32, f32, f32)> {
    if !lo.is_finite() || !hi.is_finite() {
        return None;
    }
    let c = 0.5 * (hi + lo);
    let span = hi - lo;
    if span <= 0.0 {
        return None;
    }
    let scale = span / (2.0 * qmax);
    let inv = (2.0 * qmax) / span;
    if !scale.is_finite() || !inv.is_finite() {
        return None;
    }
    Some((c, scale, inv))
}

pub(crate) fn finish_row(x: &[f32], out: &mut [i8], lo: f32, hi: f32, qmax: f32) -> (f32, f32) {
    out.fill(0);
    if !lo.is_finite() || !hi.is_finite() {
        return (0.0, 0.0);
    }
    let _ = (x, qmax);
    (0.0, 0.5 * (hi + lo))
}

pub fn quantize_row_with_range(
    x: &[f32],
    out: &mut [i8],
    lo: f32,
    hi: f32,
    qmax: f32,
) -> (f32, f32) {
    assert_eq!(x.len(), out.len());
    let Some((c, scale, inv)) = row_params(lo, hi, qmax) else {
        return finish_row(x, out, lo, hi, qmax);
    };
    for (o, &v) in out.iter_mut().zip(x) {
        *o = ((v - c) * inv).round_ties_even().clamp(-qmax, qmax) as i8;
    }
    (scale, c)
}

pub fn quantize_row(x: &[f32], out: &mut [i8], qmax: f32) -> (f32, f32) {
    assert_eq!(x.len(), out.len());
    let (lo, hi) = row_range(x);
    if x.iter().any(|v| v.is_nan()) {
        return finish_row(x, out, f32::NAN, f32::NAN, qmax);
    }
    quantize_row_with_range(x, out, lo, hi, qmax)
}

/// Fused single-row LayerNorm + per-row centered INT8 quantization (0-ULP twin of `layer_norm` + `quantize_row`).
pub fn layer_norm_quantize_row(
    x: &[f32],
    g: Option<&[f32]>,
    b: Option<&[f32]>,
    row_tmp: &mut [f32],
    out_q: &mut [i8],
    qmax: f32,
) -> (f32, f32) {
    let d = x.len();
    assert_eq!(row_tmp.len(), d);
    assert_eq!(out_q.len(), d);
    layer_norm(x, d, g, b, row_tmp);
    quantize_row(row_tmp, out_q, qmax)
}

/// Fused single-row LayerNorm + SiLU + per-row centered INT8 quantization (0-ULP exact).
pub fn layer_norm_silu_quantize_row(
    x: &[f32],
    g: Option<&[f32]>,
    b: Option<&[f32]>,
    row_tmp: &mut [f32],
    out_q: &mut [i8],
    qmax: f32,
) -> (f32, f32) {
    let d = x.len();
    assert_eq!(row_tmp.len(), d);
    assert_eq!(out_q.len(), d);
    layer_norm(x, d, g, b, row_tmp);
    silu_inplace(row_tmp);
    quantize_row(row_tmp, out_q, qmax)
}

/// Fused `x[i] = y_add[i].mul_add(alpha, x[i])` + `LayerNorm(x)` + `quantize_row` (0-ULP exact).
#[allow(clippy::too_many_arguments)]
pub fn add_layer_norm_quantize_row(
    x: &mut [f32],
    y_add: &[f32],
    alpha: f32,
    g: Option<&[f32]>,
    b: Option<&[f32]>,
    row_tmp: &mut [f32],
    out_q: &mut [i8],
    qmax: f32,
) -> (f32, f32) {
    add_scaled(x, y_add, alpha);
    layer_norm_quantize_row(x, g, b, row_tmp, out_q, qmax)
}

/// Fused single-row SiLU in-place + per-row centered INT8 quantization (0-ULP exact).
pub fn silu_quantize_row(x: &mut [f32], out_q: &mut [i8], qmax: f32) -> (f32, f32) {
    assert_eq!(x.len(), out_q.len());
    let (mut lo, mut hi) = (f32::INFINITY, f32::NEG_INFINITY);
    let mut has_nan = false;
    for v in x.iter_mut() {
        let y = *v / (1.0 + exp_approx(-*v));
        *v = y;
        if y.is_nan() {
            has_nan = true;
        }
        lo = lo.min(y);
        hi = hi.max(y);
    }
    if has_nan {
        return finish_row(x, out_q, f32::NAN, f32::NAN, qmax);
    }
    quantize_row_with_range(x, out_q, lo, hi, qmax)
}

/// Fused single-row ReLU² in-place + per-row centered INT8 quantization (0-ULP exact).
pub fn relu2_quantize_row(x: &mut [f32], out_q: &mut [i8], qmax: f32) -> (f32, f32) {
    assert_eq!(x.len(), out_q.len());
    let (mut lo, mut hi) = (f32::INFINITY, f32::NEG_INFINITY);
    let mut has_nan = false;
    for v in x.iter_mut() {
        let r = v.max(0.0);
        let y = r * r;
        *v = y;
        if y.is_nan() {
            has_nan = true;
        }
        lo = lo.min(y);
        hi = hi.max(y);
    }
    if has_nan {
        return finish_row(x, out_q, f32::NAN, f32::NAN, qmax);
    }
    quantize_row_with_range(x, out_q, lo, hi, qmax)
}

pub fn gemm_i8(w: &PackedI8, a: &[i8], sa: &[f32], ca: &[f32], rows: usize, out: &mut [f32]) {
    let (n, kp) = (w.n, w.kp);
    let groups = kp / KG;
    for p in 0..w.panels() {
        let panel = w.panel(p);
        let ncols = NR.min(n - p * NR);
        for r in 0..rows {
            let ar = &a[r * kp..(r + 1) * kp];
            let s_a = sa[r];
            let c_a = ca[r];
            let mut acc = [0i32; NR];
            for g in 0..groups {
                let a0 = i32::from(ar[4 * g]);
                let a1 = i32::from(ar[4 * g + 1]);
                let a2 = i32::from(ar[4 * g + 2]);
                let a3 = i32::from(ar[4 * g + 3]);
                let base = g * NR * KG;
                for (j, acc_j) in acc.iter_mut().enumerate().take(ncols) {
                    let off = base + j * KG;
                    *acc_j += a0 * i32::from(panel[off])
                        + a1 * i32::from(panel[off + 1])
                        + a2 * i32::from(panel[off + 2])
                        + a3 * i32::from(panel[off + 3]);
                }
            }
            for (j, &acc_j) in acc.iter().enumerate().take(ncols) {
                let col = p * NR + j;
                let prod_s = s_a * w.scale[col];
                let off_b = c_a.mul_add(w.wsum[col], w.bias[col]);
                out[r * n + col] = (acc_j as f32).mul_add(prod_s, off_b);
            }
        }
    }
}

pub fn gemm_f32(w: &PackedF32, x: &[f32], rows: usize, out: &mut [f32]) {
    let (n, k) = (w.n, w.k);
    for p in 0..w.panels() {
        let panel = w.panel(p);
        let ncols = NR.min(n - p * NR);
        for r in 0..rows {
            let xr = &x[r * k..(r + 1) * k];
            let mut acc = [0.0f32; NR];
            acc[..ncols].copy_from_slice(&w.bias[p * NR..p * NR + ncols]);
            for (kk, &xv) in xr.iter().enumerate() {
                let wrow = &panel[kk * NR..(kk + 1) * NR];
                for (acc_j, &wj) in acc.iter_mut().zip(wrow).take(ncols) {
                    *acc_j = xv.mul_add(wj, *acc_j);
                }
            }
            out[r * n + p * NR..r * n + p * NR + ncols].copy_from_slice(&acc[..ncols]);
        }
    }
}

pub(crate) const EXP_HI: f32 = 88.376_26;
pub(crate) const EXP_LO: f32 = -88.376_26;
pub(crate) const LOG2E: f32 = std::f32::consts::LOG2_E;
pub(crate) const LN2_HI: f32 = 0.693_359_4;
pub(crate) const LN2_LO: f32 = -2.121_944_4e-4;
pub(crate) const EXP_P: [f32; 6] = [
    1.987_569_1e-4,
    1.398_199_9e-3,
    8.333_452e-3,
    4.166_579_6e-2,
    1.666_666_5e-1,
    0.5,
];

#[inline]
pub fn exp_approx(x: f32) -> f32 {
    let x = x.clamp(EXP_LO, EXP_HI);
    let fx = (x * LOG2E).round_ties_even();
    let r = (-fx).mul_add(LN2_HI, x);
    let r = (-fx).mul_add(LN2_LO, r);
    let z = r * r;
    let mut y = EXP_P[0];
    for &c in &EXP_P[1..] {
        y = y.mul_add(r, c);
    }
    let y = y.mul_add(z, r) + 1.0;
    let e = ((fx as i32 + 127).clamp(0, 255) as u32) << 23;
    y * f32::from_bits(e)
}

#[inline]
pub fn reduce8(a: &[f32; 8]) -> f32 {
    ((a[0] + a[4]) + (a[2] + a[6])) + ((a[1] + a[5]) + (a[3] + a[7]))
}

pub fn layer_norm(x: &[f32], d: usize, g: Option<&[f32]>, b: Option<&[f32]>, out: &mut [f32]) {
    if d % 8 == 0 {
        for (xr, or) in x.chunks_exact(d).zip(out.chunks_exact_mut(d)) {
            let mut s = [0.0f32; 8];
            for ch in xr.chunks_exact(8) {
                for l in 0..8 {
                    s[l] += ch[l];
                }
            }
            let mean = reduce8(&s) / (d as f32);
            let mut q = [0.0f32; 8];
            for ch in xr.chunks_exact(8) {
                for l in 0..8 {
                    let c = ch[l] - mean;
                    q[l] = c.mul_add(c, q[l]);
                }
            }
            let inv_std = 1.0 / (reduce8(&q) / (d as f32) + 1e-5).sqrt();
            match (g, b) {
                (Some(gv), Some(bv)) => {
                    for i in 0..d {
                        or[i] = ((xr[i] - mean) * inv_std).mul_add(gv[i], bv[i]);
                    }
                }
                _ => {
                    for i in 0..d {
                        or[i] = (xr[i] - mean) * inv_std;
                    }
                }
            }
        }
        return;
    }
    let rows = x.len() / d;
    let inv_d = 1.0f64 / (d as f64);
    for r in 0..rows {
        let xr = &x[r * d..(r + 1) * d];
        let or = &mut out[r * d..(r + 1) * d];
        let mean = xr.iter().map(|&v| f64::from(v)).sum::<f64>() * inv_d;
        let var = xr
            .iter()
            .map(|&v| {
                let dv = f64::from(v) - mean;
                dv * dv
            })
            .sum::<f64>()
            * inv_d;
        let inv_std = (1.0 / (var + 1e-5).sqrt()) as f32;
        let mean32 = mean as f32;
        match (g, b) {
            (Some(gv), Some(bv)) => {
                for i in 0..d {
                    or[i] = ((xr[i] - mean32) * inv_std).mul_add(gv[i], bv[i]);
                }
            }
            _ => {
                for i in 0..d {
                    or[i] = (xr[i] - mean32) * inv_std;
                }
            }
        }
    }
}

pub fn add_scaled(x: &mut [f32], y: &[f32], alpha: f32) {
    for (xv, &yv) in x.iter_mut().zip(y) {
        *xv = yv.mul_add(alpha, *xv);
    }
}

pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len();
    let main = n - n % 16;
    let mut s0 = [0.0f32; 8];
    let mut s1 = [0.0f32; 8];
    let mut i = 0;
    while i < main {
        for l in 0..8 {
            s0[l] = a[i + l].mul_add(b[i + l], s0[l]);
            s1[l] = a[i + 8 + l].mul_add(b[i + 8 + l], s1[l]);
        }
        i += 16;
    }
    let mut s = [0.0f32; 8];
    for l in 0..8 {
        s[l] = s0[l] + s1[l];
    }
    let mut tail = 0.0f32;
    for j in main..n {
        tail = a[j].mul_add(b[j], tail);
    }
    reduce8(&s) + tail
}

/// Score one query `q (dh)` against a tile of 8 keys `kt (dh x 8)` scaled by `scale`.
/// Exact bit-identical twin of `x86_avx2::attention_scores_tile8`.
pub fn attention_scores_tile8(q: &[f32], kt: &[f32], scale: f32, out: &mut [f32; 8]) {
    let dh = q.len();
    let mut acc = [0.0f32; 8];
    for e in 0..dh {
        let qv = q[e];
        let row = &kt[e * 8..(e + 1) * 8];
        for l in 0..8 {
            acc[l] = qv.mul_add(row[l], acc[l]);
        }
    }
    for l in 0..8 {
        out[l] = acc[l] * scale;
    }
}

/// Accumulate attention value vectors `out += sum_ki (scores[ki] * inv_sum) * v_ring[slot]`
/// in exact sequential `ki` FMA order (0-ULP identical across scalar, AVX2, and NEON).
#[allow(clippy::too_many_arguments)]
pub fn attention_weighted_sum(
    scores: &[f32],
    inv_sum: f32,
    v_ring_layer: &[f32],
    k_start: usize,
    cap: usize,
    kv_dim: usize,
    kh_off: usize,
    out: &mut [f32],
) {
    let dh = out.len();
    let mut slot = k_start % cap;
    for &w_raw in scores {
        let wt = w_raw * inv_sum;
        let off = slot * kv_dim + kh_off;
        let vvec = &v_ring_layer[off..off + dh];
        for (o, &v) in out.iter_mut().zip(vvec) {
            *o = v.mul_add(wt, *o);
        }
        slot += 1;
        if slot == cap {
            slot = 0;
        }
    }
}

/// Portable 0-ULP `tanh(x)` built on `exp_approx` (identical to `xsr_audio::portable_math::tanh_portable`).
#[inline]
pub fn tanh_approx(x: f32) -> f32 {
    if x >= 10.0 {
        return 1.0;
    }
    if x <= -10.0 {
        return -1.0;
    }
    let e2 = exp_approx(2.0 * x);
    (e2 - 1.0) / (e2 + 1.0)
}

/// Apply FiLM modulation `x[t, c] = x[t, c] * (1.0 + 0.5 * tanh_approx(g[t, c])) + b[t, c]`
/// in strict unfused IEEE-754 order (0-ULP bit-identical across scalar, AVX2, and NEON).
pub fn apply_film_tanh(x: &mut [f32], gb: &[f32], d: usize) {
    let rows = x.len() / d;
    assert_eq!(x.len(), rows * d);
    assert_eq!(gb.len(), rows * 2 * d);
    for t in 0..rows {
        let g = &gb[t * 2 * d..t * 2 * d + d];
        let b = &gb[t * 2 * d + d..(t + 1) * 2 * d];
        let row = &mut x[t * d..(t + 1) * d];
        for c in 0..d {
            row[c] = row[c] * (1.0 + 0.5 * tanh_approx(g[c])) + b[c];
        }
    }
}

pub fn silu_inplace(x: &mut [f32]) {
    for v in x.iter_mut() {
        *v = *v / (1.0 + exp_approx(-*v));
    }
}

pub fn softmax_exp_inplace(scores: &mut [f32], max_val: f32) -> f32 {
    let mut sum_e = 0.0f32;
    for sc in scores.iter_mut() {
        let e = exp_approx(*sc - max_val);
        *sc = e;
        sum_e += e;
    }
    sum_e
}

pub fn relu2_inplace(x: &mut [f32]) {
    for v in x.iter_mut() {
        let r = v.max(0.0);
        *v = r * r;
    }
}

pub fn glu(x: &[f32], d: usize, out: &mut [f32]) {
    let rows = x.len() / (2 * d);
    for r in 0..rows {
        let a = &x[r * 2 * d..r * 2 * d + d];
        let b = &x[r * 2 * d + d..(r + 1) * 2 * d];
        let o = &mut out[r * d..(r + 1) * d];
        for i in 0..d {
            o[i] = a[i] * (1.0 / (1.0 + exp_approx(-b[i])));
        }
    }
}

/// Causal depthwise Conv1d for output row `frame_idx` in `cur`, using `hist` of length `(kernel-1)*d`.
/// Weight layout: `[kernel][d]` (tap-major, contiguous across channels for SIMD!).
#[allow(clippy::too_many_arguments)]
pub fn depthwise_conv_frame(
    out: &mut [f32],
    bias: &[f32],
    hist: &[f32],
    cur: &[f32],
    weight: &[f32],
    frame_idx: usize,
    kernel: usize,
    d: usize,
) {
    let km1 = kernel - 1;
    out.copy_from_slice(bias);
    for tap in 0..kernel {
        let src = if frame_idx + tap < km1 {
            let h_idx = frame_idx + tap;
            &hist[h_idx * d..(h_idx + 1) * d]
        } else {
            let c_idx = frame_idx + tap - km1;
            &cur[c_idx * d..(c_idx + 1) * d]
        };
        let wt = &weight[tap * d..(tap + 1) * d];
        for c in 0..d {
            out[c] = src[c].mul_add(wt[c], out[c]);
        }
    }
}

/// Causal dilated depthwise Conv1d for output row `frame_idx` in `cur`, using `hist` of length
/// `(kernel-1)*dilation*d`. Weight layout: `[kernel][d]` (tap-major).
/// Uses IEEE-754 unfused multiply-add to stay 0-ULP bit-identical with AVX2/NEON and v4.0.0.
#[allow(clippy::too_many_arguments)]
pub fn depthwise_conv_dilated_frame(
    out: &mut [f32],
    bias: &[f32],
    hist: &[f32],
    cur: &[f32],
    weight: &[f32],
    frame_idx: usize,
    kernel: usize,
    dilation: usize,
    d: usize,
) {
    let hist_len = (kernel - 1) * dilation;
    out.copy_from_slice(bias);
    for tap in 0..kernel {
        let pos = frame_idx + tap * dilation;
        let src = if pos < hist_len {
            &hist[pos * d..(pos + 1) * d]
        } else {
            let xi = pos - hist_len;
            &cur[xi * d..(xi + 1) * d]
        };
        let wt = &weight[tap * d..(tap + 1) * d];
        for c in 0..d {
            out[c] += src[c] * wt[c];
        }
    }
}

/// Chunk-local bounded lookahead dilated depthwise Conv1d (strict unfused mul+add = 0-ULP!).
#[allow(clippy::too_many_arguments)]
pub fn depthwise_conv_dilated_lookahead_rows(
    out: &mut [f32],
    bias: &[f32],
    hist: &[f32],
    cur: &[f32],
    weight: &[f32],
    rows: usize,
    kernel: usize,
    dilation: usize,
    lookahead: usize,
    d: usize,
) {
    let total_pad = (kernel - 1) * dilation;
    let la = lookahead.min(total_pad);
    let pad_l = total_pad - la;
    assert_eq!(hist.len(), pad_l * d);
    for i in 0..rows {
        let o = &mut out[i * d..(i + 1) * d];
        o.copy_from_slice(bias);
        for tap in 0..kernel {
            let pos = i + tap * dilation;
            if pos < pad_l {
                let src = &hist[pos * d..(pos + 1) * d];
                let wt = &weight[tap * d..(tap + 1) * d];
                for c in 0..d {
                    o[c] += src[c] * wt[c];
                }
            } else {
                let xi = pos - pad_l;
                if xi < rows {
                    let src = &cur[xi * d..(xi + 1) * d];
                    let wt = &weight[tap * d..(tap + 1) * d];
                    for c in 0..d {
                        o[c] += src[c] * wt[c];
                    }
                }
            }
        }
    }
}
