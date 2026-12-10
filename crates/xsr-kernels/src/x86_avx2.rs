//! x86-64 AVX2 + FMA kernels: bit-exact per-row centered INT8 GEMM (`vpmaddubsw` 4x16 tile),
//! AVX2 `quantize_row`, AVX2 FP32 GEMM, and vectorized `add_scaled`.

use std::arch::x86_64::*;

use crate::quant::{PackedF32, PackedI8, NR};
use crate::scalar;

const MR8: usize = 4;
const I8_PREFETCH: usize = 2048;

static HAS_AVX512_VNNI: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// RT-23: AVX-512 VNNI dispatch is opt-in via `XSR_ENABLE_VNNI=1` until 0-ULP verified on
/// real AVX-512 VNNI silicon (or Intel SDE `-spr`), keeping default x86 on 100%-tested AVX2.
#[inline]
pub(crate) fn vnni_env_enabled(val: Option<&str>) -> bool {
    matches!(val, Some("1"))
}

#[inline]
pub(crate) fn has_avx512_vnni() -> bool {
    let v = HAS_AVX512_VNNI.load(std::sync::atomic::Ordering::Relaxed);
    if v != 0 {
        return v == 2;
    }
    let opt_in = vnni_env_enabled(std::env::var("XSR_ENABLE_VNNI").ok().as_deref());
    let ok = opt_in
        && std::arch::is_x86_feature_detected!("avx512vnni")
        && std::arch::is_x86_feature_detected!("avx512vl")
        && std::arch::is_x86_feature_detected!("avx512bw")
        && std::arch::is_x86_feature_detected!("avx512f");
    HAS_AVX512_VNNI.store(if ok { 2 } else { 1 }, std::sync::atomic::Ordering::Relaxed);
    ok
}

pub(crate) fn quantize_row(x: &[f32], out: &mut [i8], qmax: f32) -> (f32, f32) {
    // SAFETY: Caller verified `Isa::Avx2Fma.is_available()`.
    unsafe { quantize_row_avx2(x, out, qmax) }
}

pub(crate) fn layer_norm_quantize_row(
    x: &[f32],
    g: Option<&[f32]>,
    b: Option<&[f32]>,
    row_tmp: &mut [f32],
    out_q: &mut [i8],
    qmax: f32,
) -> (f32, f32) {
    // SAFETY: Caller verified `Isa::Avx2Fma.is_available()`.
    unsafe { layer_norm_quantize_row_avx2(x, g, b, row_tmp, out_q, qmax) }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn add_layer_norm_quantize_row(
    x: &mut [f32],
    y_add: &[f32],
    alpha: f32,
    g: Option<&[f32]>,
    b: Option<&[f32]>,
    row_tmp: &mut [f32],
    out_q: &mut [i8],
    qmax: f32,
) -> (f32, f32) {
    // SAFETY: Caller verified `Isa::Avx2Fma.is_available()`.
    unsafe { add_layer_norm_quantize_row_avx2(x, y_add, alpha, g, b, row_tmp, out_q, qmax) }
}

pub(crate) fn layer_norm_silu_quantize_row(
    x: &[f32],
    g: Option<&[f32]>,
    b: Option<&[f32]>,
    row_tmp: &mut [f32],
    out_q: &mut [i8],
    qmax: f32,
) -> (f32, f32) {
    // SAFETY: Caller verified `Isa::Avx2Fma.is_available()`.
    unsafe { layer_norm_silu_quantize_row_avx2(x, g, b, row_tmp, out_q, qmax) }
}

pub(crate) fn silu_quantize_row(x: &mut [f32], out_q: &mut [i8], qmax: f32) -> (f32, f32) {
    // SAFETY: Caller verified `Isa::Avx2Fma.is_available()`.
    unsafe { silu_quantize_row_avx2(x, out_q, qmax) }
}

pub(crate) fn relu2_quantize_row(x: &mut [f32], out_q: &mut [i8], qmax: f32) -> (f32, f32) {
    // SAFETY: Caller verified `Isa::Avx2Fma.is_available()`.
    unsafe { relu2_quantize_row_avx2(x, out_q, qmax) }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn quantize_rows(
    x: &[f32],
    rows: usize,
    k: usize,
    kp: usize,
    out_q: &mut [i8],
    sa: &mut [f32],
    ca: &mut [f32],
    qmax: f32,
) {
    // SAFETY: Caller verified `Isa::Avx2Fma.is_available()`.
    unsafe { quantize_rows_avx2(x, rows, k, kp, out_q, sa, ca, qmax) }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn layer_norm_quantize_rows(
    x: &[f32],
    g: Option<&[f32]>,
    b: Option<&[f32]>,
    rows: usize,
    k: usize,
    kp: usize,
    row_tmp: &mut [f32],
    out_q: &mut [i8],
    sa: &mut [f32],
    ca: &mut [f32],
    qmax: f32,
) {
    // SAFETY: Caller verified `Isa::Avx2Fma.is_available()`.
    unsafe { layer_norm_quantize_rows_avx2(x, g, b, rows, k, kp, row_tmp, out_q, sa, ca, qmax) }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn add_layer_norm_quantize_rows(
    x: &mut [f32],
    y_add: &[f32],
    alpha: f32,
    g: Option<&[f32]>,
    b: Option<&[f32]>,
    rows: usize,
    k: usize,
    kp: usize,
    row_tmp: &mut [f32],
    out_q: &mut [i8],
    sa: &mut [f32],
    ca: &mut [f32],
    qmax: f32,
) {
    // SAFETY: Caller verified `Isa::Avx2Fma.is_available()`.
    unsafe {
        add_layer_norm_quantize_rows_avx2(
            x, y_add, alpha, g, b, rows, k, kp, row_tmp, out_q, sa, ca, qmax,
        )
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn layer_norm_silu_quantize_rows(
    x: &[f32],
    g: Option<&[f32]>,
    b: Option<&[f32]>,
    rows: usize,
    k: usize,
    kp: usize,
    row_tmp: &mut [f32],
    out_q: &mut [i8],
    sa: &mut [f32],
    ca: &mut [f32],
    qmax: f32,
) {
    // SAFETY: Caller verified `Isa::Avx2Fma.is_available()`.
    unsafe {
        layer_norm_silu_quantize_rows_avx2(x, g, b, rows, k, kp, row_tmp, out_q, sa, ca, qmax)
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn silu_quantize_rows(
    x: &mut [f32],
    rows: usize,
    k: usize,
    kp: usize,
    out_q: &mut [i8],
    sa: &mut [f32],
    ca: &mut [f32],
    qmax: f32,
) {
    // SAFETY: Caller verified `Isa::Avx2Fma.is_available()`.
    unsafe { silu_quantize_rows_avx2(x, rows, k, kp, out_q, sa, ca, qmax) }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn relu2_quantize_rows(
    x: &mut [f32],
    rows: usize,
    k: usize,
    kp: usize,
    out_q: &mut [i8],
    sa: &mut [f32],
    ca: &mut [f32],
    qmax: f32,
) {
    // SAFETY: Caller verified `Isa::Avx2Fma.is_available()`.
    unsafe { relu2_quantize_rows_avx2(x, rows, k, kp, out_q, sa, ca, qmax) }
}

#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx2,fma")]
fn quantize_rows_avx2(
    x: &[f32],
    rows: usize,
    k: usize,
    kp: usize,
    out_q: &mut [i8],
    sa: &mut [f32],
    ca: &mut [f32],
    qmax: f32,
) {
    for r in 0..rows {
        let dst = &mut out_q[r * kp..(r + 1) * kp];
        let (s, c) = quantize_row_avx2(&x[r * k..(r + 1) * k], &mut dst[..k], qmax);
        dst[k..].fill(0);
        sa[r] = s;
        ca[r] = c;
    }
}

#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx2,fma")]
fn layer_norm_quantize_rows_avx2(
    x: &[f32],
    g: Option<&[f32]>,
    b: Option<&[f32]>,
    rows: usize,
    k: usize,
    kp: usize,
    row_tmp: &mut [f32],
    out_q: &mut [i8],
    sa: &mut [f32],
    ca: &mut [f32],
    qmax: f32,
) {
    for r in 0..rows {
        let dst = &mut out_q[r * kp..(r + 1) * kp];
        let (s, c) = layer_norm_quantize_row_avx2(
            &x[r * k..(r + 1) * k],
            g,
            b,
            row_tmp,
            &mut dst[..k],
            qmax,
        );
        dst[k..].fill(0);
        sa[r] = s;
        ca[r] = c;
    }
}

#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx2,fma")]
fn add_layer_norm_quantize_rows_avx2(
    x: &mut [f32],
    y_add: &[f32],
    alpha: f32,
    g: Option<&[f32]>,
    b: Option<&[f32]>,
    rows: usize,
    k: usize,
    kp: usize,
    row_tmp: &mut [f32],
    out_q: &mut [i8],
    sa: &mut [f32],
    ca: &mut [f32],
    qmax: f32,
) {
    for r in 0..rows {
        let dst = &mut out_q[r * kp..(r + 1) * kp];
        let (s, c) = add_layer_norm_quantize_row_avx2(
            &mut x[r * k..(r + 1) * k],
            &y_add[r * k..(r + 1) * k],
            alpha,
            g,
            b,
            row_tmp,
            &mut dst[..k],
            qmax,
        );
        dst[k..].fill(0);
        sa[r] = s;
        ca[r] = c;
    }
}

#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx2,fma")]
fn layer_norm_silu_quantize_rows_avx2(
    x: &[f32],
    g: Option<&[f32]>,
    b: Option<&[f32]>,
    rows: usize,
    k: usize,
    kp: usize,
    row_tmp: &mut [f32],
    out_q: &mut [i8],
    sa: &mut [f32],
    ca: &mut [f32],
    qmax: f32,
) {
    for r in 0..rows {
        let dst = &mut out_q[r * kp..(r + 1) * kp];
        let (s, c) = layer_norm_silu_quantize_row_avx2(
            &x[r * k..(r + 1) * k],
            g,
            b,
            row_tmp,
            &mut dst[..k],
            qmax,
        );
        dst[k..].fill(0);
        sa[r] = s;
        ca[r] = c;
    }
}

#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx2,fma")]
fn silu_quantize_rows_avx2(
    x: &mut [f32],
    rows: usize,
    k: usize,
    kp: usize,
    out_q: &mut [i8],
    sa: &mut [f32],
    ca: &mut [f32],
    qmax: f32,
) {
    for r in 0..rows {
        let dst = &mut out_q[r * kp..(r + 1) * kp];
        let (s, c) = silu_quantize_row_avx2(&mut x[r * k..(r + 1) * k], &mut dst[..k], qmax);
        dst[k..].fill(0);
        sa[r] = s;
        ca[r] = c;
    }
}

#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx2,fma")]
fn relu2_quantize_rows_avx2(
    x: &mut [f32],
    rows: usize,
    k: usize,
    kp: usize,
    out_q: &mut [i8],
    sa: &mut [f32],
    ca: &mut [f32],
    qmax: f32,
) {
    for r in 0..rows {
        let dst = &mut out_q[r * kp..(r + 1) * kp];
        let (s, c) = relu2_quantize_row_avx2(&mut x[r * k..(r + 1) * k], &mut dst[..k], qmax);
        dst[k..].fill(0);
        sa[r] = s;
        ca[r] = c;
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn quantize_from_range_avx2(
    x: &[f32],
    out: &mut [i8],
    lo: __m256,
    hi: __m256,
    bad: __m256,
    tail_lo: f32,
    tail_hi: f32,
    tail_has_nan: bool,
    qmax: f32,
) -> (f32, f32) {
    let mut b8 = [0.0f32; 8];
    // SAFETY: 8-element stack buffer.
    unsafe { _mm256_storeu_ps(b8.as_mut_ptr(), bad) };
    if tail_has_nan || b8.iter().any(|v| v.is_nan()) {
        return scalar::finish_row(x, out, f32::NAN, f32::NAN, qmax);
    }
    let (mut l8, mut h8) = ([0.0f32; 8], [0.0f32; 8]);
    // SAFETY: 8-element stack buffers.
    unsafe {
        _mm256_storeu_ps(l8.as_mut_ptr(), lo);
        _mm256_storeu_ps(h8.as_mut_ptr(), hi);
    }
    let lo_s = l8.iter().fold(tail_lo, |a, &v| a.min(v));
    let hi_s = h8.iter().fold(tail_hi, |a, &v| a.max(v));
    let Some((c, scale, inv)) = scalar::row_params(lo_s, hi_s, qmax) else {
        return scalar::finish_row(x, out, lo_s, hi_s, qmax);
    };
    let qm = qmax as i32;
    let n = x.len();
    let (cv, iv) = (_mm256_set1_ps(c), _mm256_set1_ps(inv));
    let (qmv, nqmv) = (_mm256_set1_epi32(qm), _mm256_set1_epi32(-qm));
    let perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    let xp = x.as_ptr();
    let op = out.as_mut_ptr();
    let main32 = n - n % 32;
    let mut i = 0;
    while i < main32 {
        // SAFETY: i + 32 <= n.
        unsafe {
            let a = _mm256_packs_epi32(
                q8_ptr(xp.add(i), cv, iv, qmv, nqmv),
                q8_ptr(xp.add(i + 8), cv, iv, qmv, nqmv),
            );
            let b = _mm256_packs_epi32(
                q8_ptr(xp.add(i + 16), cv, iv, qmv, nqmv),
                q8_ptr(xp.add(i + 24), cv, iv, qmv, nqmv),
            );
            let p = _mm256_permutevar8x32_epi32(_mm256_packs_epi16(a, b), perm);
            _mm256_storeu_si256(op.add(i).cast(), p);
        }
        i += 32;
    }
    for (o, &v) in out[main32..].iter_mut().zip(&x[main32..]) {
        *o = ((v - c) * inv).round_ties_even().clamp(-qmax, qmax) as i8;
    }
    (scale, c)
}

#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn q8_ptr(xp: *const f32, c: __m256, iv: __m256, qmv: __m256i, nqmv: __m256i) -> __m256i {
    // SAFETY: caller guarantees `xp..xp+8` is valid to read.
    let v = unsafe { _mm256_loadu_ps(xp) };
    let r = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_sub_ps(v, c), iv));
    _mm256_min_epi32(_mm256_max_epi32(r, nqmv), qmv)
}

#[target_feature(enable = "avx2,fma")]
fn quantize_row_avx2(x: &[f32], out: &mut [i8], qmax: f32) -> (f32, f32) {
    assert_eq!(x.len(), out.len());
    let n = x.len();
    let main8 = n - n % 8;
    let (mut lo, mut hi) = (
        _mm256_set1_ps(f32::INFINITY),
        _mm256_set1_ps(f32::NEG_INFINITY),
    );
    let mut bad = _mm256_setzero_ps();
    let zero = _mm256_setzero_ps();
    let mut i = 0;
    while i < main8 {
        // SAFETY: i + 8 <= n.
        let v = unsafe { _mm256_loadu_ps(x.as_ptr().add(i)) };
        lo = _mm256_min_ps(lo, v);
        hi = _mm256_max_ps(hi, v);
        bad = _mm256_add_ps(bad, _mm256_mul_ps(v, zero));
        i += 8;
    }
    let (tl, th) = scalar::row_range(&x[main8..]);
    let tail_nan = x[main8..].iter().any(|v| v.is_nan());
    // SAFETY: AVX2+FMA enabled.
    unsafe { quantize_from_range_avx2(x, out, lo, hi, bad, tl, th, tail_nan, qmax) }
}

#[target_feature(enable = "avx2,fma")]
fn layer_norm_quantize_row_avx2(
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
    if d % 8 != 0 {
        return scalar::layer_norm_quantize_row(x, g, b, row_tmp, out_q, qmax);
    }
    let xp = x.as_ptr();
    let mut s = _mm256_setzero_ps();
    for i in (0..d).step_by(8) {
        // SAFETY: i + 8 <= d.
        s = _mm256_add_ps(s, unsafe { _mm256_loadu_ps(xp.add(i)) });
    }
    let mean = hsum(s) / (d as f32);
    let mv = _mm256_set1_ps(mean);
    let mut q = _mm256_setzero_ps();
    for i in (0..d).step_by(8) {
        // SAFETY: i + 8 <= d.
        let c = _mm256_sub_ps(unsafe { _mm256_loadu_ps(xp.add(i)) }, mv);
        q = _mm256_fmadd_ps(c, c, q);
    }
    let inv = _mm256_set1_ps(1.0 / (hsum(q) / (d as f32) + 1e-5).sqrt());
    let (mut lo, mut hi) = (
        _mm256_set1_ps(f32::INFINITY),
        _mm256_set1_ps(f32::NEG_INFINITY),
    );
    let mut bad = _mm256_setzero_ps();
    let zero = _mm256_setzero_ps();
    let tp = row_tmp.as_mut_ptr();
    match (g, b) {
        (Some(gv), Some(bv)) => {
            let gp = gv.as_ptr();
            let bp = bv.as_ptr();
            for i in (0..d).step_by(8) {
                // SAFETY: i + 8 <= d.
                unsafe {
                    let c = _mm256_sub_ps(_mm256_loadu_ps(xp.add(i)), mv);
                    let y = _mm256_fmadd_ps(
                        _mm256_mul_ps(c, inv),
                        _mm256_loadu_ps(gp.add(i)),
                        _mm256_loadu_ps(bp.add(i)),
                    );
                    _mm256_storeu_ps(tp.add(i), y);
                    lo = _mm256_min_ps(lo, y);
                    hi = _mm256_max_ps(hi, y);
                    bad = _mm256_add_ps(bad, _mm256_mul_ps(y, zero));
                }
            }
        }
        _ => {
            for i in (0..d).step_by(8) {
                // SAFETY: i + 8 <= d.
                unsafe {
                    let c = _mm256_sub_ps(_mm256_loadu_ps(xp.add(i)), mv);
                    let y = _mm256_mul_ps(c, inv);
                    _mm256_storeu_ps(tp.add(i), y);
                    lo = _mm256_min_ps(lo, y);
                    hi = _mm256_max_ps(hi, y);
                    bad = _mm256_add_ps(bad, _mm256_mul_ps(y, zero));
                }
            }
        }
    }
    // SAFETY: AVX2+FMA enabled; d % 8 == 0 so empty tail.
    unsafe {
        quantize_from_range_avx2(
            row_tmp,
            out_q,
            lo,
            hi,
            bad,
            f32::INFINITY,
            f32::NEG_INFINITY,
            false,
            qmax,
        )
    }
}

#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx2,fma")]
fn add_layer_norm_quantize_row_avx2(
    x: &mut [f32],
    y_add: &[f32],
    alpha: f32,
    g: Option<&[f32]>,
    b: Option<&[f32]>,
    row_tmp: &mut [f32],
    out_q: &mut [i8],
    qmax: f32,
) -> (f32, f32) {
    let d = x.len();
    assert_eq!(y_add.len(), d);
    assert_eq!(row_tmp.len(), d);
    assert_eq!(out_q.len(), d);
    if d % 8 != 0 {
        return scalar::add_layer_norm_quantize_row(x, y_add, alpha, g, b, row_tmp, out_q, qmax);
    }
    let xp = x.as_mut_ptr();
    let yp = y_add.as_ptr();
    let av = _mm256_set1_ps(alpha);
    let mut s = _mm256_setzero_ps();
    for i in (0..d).step_by(8) {
        // SAFETY: i + 8 <= d. Fuses `x += alpha * y` directly into the LayerNorm mean pass!
        unsafe {
            let xv = _mm256_fmadd_ps(_mm256_loadu_ps(yp.add(i)), av, _mm256_loadu_ps(xp.add(i)));
            _mm256_storeu_ps(xp.add(i), xv);
            s = _mm256_add_ps(s, xv);
        }
    }
    let mean = hsum(s) / (d as f32);
    let mv = _mm256_set1_ps(mean);
    let mut q = _mm256_setzero_ps();
    for i in (0..d).step_by(8) {
        // SAFETY: i + 8 <= d.
        let c = _mm256_sub_ps(unsafe { _mm256_loadu_ps(xp.add(i)) }, mv);
        q = _mm256_fmadd_ps(c, c, q);
    }
    let inv = _mm256_set1_ps(1.0 / (hsum(q) / (d as f32) + 1e-5).sqrt());
    let (mut lo, mut hi) = (
        _mm256_set1_ps(f32::INFINITY),
        _mm256_set1_ps(f32::NEG_INFINITY),
    );
    let mut bad = _mm256_setzero_ps();
    let zero = _mm256_setzero_ps();
    let tp = row_tmp.as_mut_ptr();
    match (g, b) {
        (Some(gv), Some(bv)) => {
            let gp = gv.as_ptr();
            let bp = bv.as_ptr();
            for i in (0..d).step_by(8) {
                // SAFETY: i + 8 <= d.
                unsafe {
                    let c = _mm256_sub_ps(_mm256_loadu_ps(xp.add(i)), mv);
                    let y = _mm256_fmadd_ps(
                        _mm256_mul_ps(c, inv),
                        _mm256_loadu_ps(gp.add(i)),
                        _mm256_loadu_ps(bp.add(i)),
                    );
                    _mm256_storeu_ps(tp.add(i), y);
                    lo = _mm256_min_ps(lo, y);
                    hi = _mm256_max_ps(hi, y);
                    bad = _mm256_add_ps(bad, _mm256_mul_ps(y, zero));
                }
            }
        }
        _ => {
            for i in (0..d).step_by(8) {
                // SAFETY: i + 8 <= d.
                unsafe {
                    let c = _mm256_sub_ps(_mm256_loadu_ps(xp.add(i)), mv);
                    let y = _mm256_mul_ps(c, inv);
                    _mm256_storeu_ps(tp.add(i), y);
                    lo = _mm256_min_ps(lo, y);
                    hi = _mm256_max_ps(hi, y);
                    bad = _mm256_add_ps(bad, _mm256_mul_ps(y, zero));
                }
            }
        }
    }
    // SAFETY: AVX2+FMA enabled; d % 8 == 0 so empty tail.
    unsafe {
        quantize_from_range_avx2(
            row_tmp,
            out_q,
            lo,
            hi,
            bad,
            f32::INFINITY,
            f32::NEG_INFINITY,
            false,
            qmax,
        )
    }
}

#[target_feature(enable = "avx2,fma")]
fn layer_norm_silu_quantize_row_avx2(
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
    if d % 8 != 0 {
        return scalar::layer_norm_silu_quantize_row(x, g, b, row_tmp, out_q, qmax);
    }
    let xp = x.as_ptr();
    let mut s = _mm256_setzero_ps();
    for i in (0..d).step_by(8) {
        // SAFETY: i + 8 <= d.
        s = _mm256_add_ps(s, unsafe { _mm256_loadu_ps(xp.add(i)) });
    }
    let mean = hsum(s) / (d as f32);
    let mv = _mm256_set1_ps(mean);
    let mut q = _mm256_setzero_ps();
    for i in (0..d).step_by(8) {
        // SAFETY: i + 8 <= d.
        let c = _mm256_sub_ps(unsafe { _mm256_loadu_ps(xp.add(i)) }, mv);
        q = _mm256_fmadd_ps(c, c, q);
    }
    let inv = _mm256_set1_ps(1.0 / (hsum(q) / (d as f32) + 1e-5).sqrt());
    let one = _mm256_set1_ps(1.0);
    let zero = _mm256_setzero_ps();
    let (mut lo, mut hi) = (
        _mm256_set1_ps(f32::INFINITY),
        _mm256_set1_ps(f32::NEG_INFINITY),
    );
    let mut bad = _mm256_setzero_ps();
    let tp = row_tmp.as_mut_ptr();
    match (g, b) {
        (Some(gv), Some(bv)) => {
            let gp = gv.as_ptr();
            let bp = bv.as_ptr();
            for i in (0..d).step_by(8) {
                // SAFETY: i + 8 <= d.
                unsafe {
                    let c = _mm256_sub_ps(_mm256_loadu_ps(xp.add(i)), mv);
                    let ln = _mm256_fmadd_ps(
                        _mm256_mul_ps(c, inv),
                        _mm256_loadu_ps(gp.add(i)),
                        _mm256_loadu_ps(bp.add(i)),
                    );
                    let y = _mm256_div_ps(ln, _mm256_add_ps(one, exp8(neg8(ln))));
                    _mm256_storeu_ps(tp.add(i), y);
                    lo = _mm256_min_ps(lo, y);
                    hi = _mm256_max_ps(hi, y);
                    bad = _mm256_add_ps(bad, _mm256_mul_ps(y, zero));
                }
            }
        }
        _ => {
            for i in (0..d).step_by(8) {
                // SAFETY: i + 8 <= d.
                unsafe {
                    let c = _mm256_sub_ps(_mm256_loadu_ps(xp.add(i)), mv);
                    let ln = _mm256_mul_ps(c, inv);
                    let y = _mm256_div_ps(ln, _mm256_add_ps(one, exp8(neg8(ln))));
                    _mm256_storeu_ps(tp.add(i), y);
                    lo = _mm256_min_ps(lo, y);
                    hi = _mm256_max_ps(hi, y);
                    bad = _mm256_add_ps(bad, _mm256_mul_ps(y, zero));
                }
            }
        }
    }
    // SAFETY: AVX2+FMA enabled; d % 8 == 0 so empty tail.
    unsafe {
        quantize_from_range_avx2(
            row_tmp,
            out_q,
            lo,
            hi,
            bad,
            f32::INFINITY,
            f32::NEG_INFINITY,
            false,
            qmax,
        )
    }
}

#[target_feature(enable = "avx2,fma")]
fn silu_quantize_row_avx2(x: &mut [f32], out_q: &mut [i8], qmax: f32) -> (f32, f32) {
    assert_eq!(x.len(), out_q.len());
    let n = x.len();
    let one = _mm256_set1_ps(1.0);
    let zero = _mm256_setzero_ps();
    let (mut lo0, mut lo1) = (_mm256_set1_ps(f32::INFINITY), _mm256_set1_ps(f32::INFINITY));
    let (mut hi0, mut hi1) = (
        _mm256_set1_ps(f32::NEG_INFINITY),
        _mm256_set1_ps(f32::NEG_INFINITY),
    );
    let (mut bad0, mut bad1) = (_mm256_setzero_ps(), _mm256_setzero_ps());
    let xp = x.as_mut_ptr();
    let main16 = n - n % 16;
    let main8 = n - n % 8;
    let mut i = 0;
    while i < main16 {
        // SAFETY: i + 16 <= n.
        unsafe {
            let v0 = _mm256_loadu_ps(xp.add(i));
            let v1 = _mm256_loadu_ps(xp.add(i + 8));
            let y0 = _mm256_div_ps(v0, _mm256_add_ps(one, exp8(neg8(v0))));
            let y1 = _mm256_div_ps(v1, _mm256_add_ps(one, exp8(neg8(v1))));
            _mm256_storeu_ps(xp.add(i), y0);
            _mm256_storeu_ps(xp.add(i + 8), y1);
            lo0 = _mm256_min_ps(lo0, y0);
            lo1 = _mm256_min_ps(lo1, y1);
            hi0 = _mm256_max_ps(hi0, y0);
            hi1 = _mm256_max_ps(hi1, y1);
            bad0 = _mm256_add_ps(bad0, _mm256_mul_ps(y0, zero));
            bad1 = _mm256_add_ps(bad1, _mm256_mul_ps(y1, zero));
        }
        i += 16;
    }
    let mut lo = _mm256_min_ps(lo0, lo1);
    let mut hi = _mm256_max_ps(hi0, hi1);
    let mut bad = _mm256_add_ps(bad0, bad1);
    if i < main8 {
        // SAFETY: i + 8 <= n.
        unsafe {
            let v = _mm256_loadu_ps(xp.add(i));
            let y = _mm256_div_ps(v, _mm256_add_ps(one, exp8(neg8(v))));
            _mm256_storeu_ps(xp.add(i), y);
            lo = _mm256_min_ps(lo, y);
            hi = _mm256_max_ps(hi, y);
            bad = _mm256_add_ps(bad, _mm256_mul_ps(y, zero));
        }
        i += 8;
    }
    let (mut tl, mut th) = (f32::INFINITY, f32::NEG_INFINITY);
    let mut tail_nan = false;
    for v in &mut x[i..] {
        let y = *v / (1.0 + scalar::exp_approx(-*v));
        *v = y;
        if y.is_nan() {
            tail_nan = true;
        }
        tl = tl.min(y);
        th = th.max(y);
    }
    // SAFETY: AVX2+FMA enabled.
    unsafe { quantize_from_range_avx2(x, out_q, lo, hi, bad, tl, th, tail_nan, qmax) }
}

#[target_feature(enable = "avx2,fma")]
fn relu2_quantize_row_avx2(x: &mut [f32], out_q: &mut [i8], qmax: f32) -> (f32, f32) {
    assert_eq!(x.len(), out_q.len());
    let n = x.len();
    let zero = _mm256_setzero_ps();
    let (mut lo, mut hi) = (
        _mm256_set1_ps(f32::INFINITY),
        _mm256_set1_ps(f32::NEG_INFINITY),
    );
    let mut bad = _mm256_setzero_ps();
    let xp = x.as_mut_ptr();
    let main8 = n - n % 8;
    let mut i = 0;
    while i < main8 {
        // SAFETY: i + 8 <= n.
        unsafe {
            let v = _mm256_loadu_ps(xp.add(i));
            let r = _mm256_max_ps(v, zero);
            let y = _mm256_mul_ps(r, r);
            _mm256_storeu_ps(xp.add(i), y);
            lo = _mm256_min_ps(lo, y);
            hi = _mm256_max_ps(hi, y);
            bad = _mm256_add_ps(bad, _mm256_mul_ps(y, zero));
        }
        i += 8;
    }
    let (mut tl, mut th) = (f32::INFINITY, f32::NEG_INFINITY);
    let mut tail_nan = false;
    for v in &mut x[main8..] {
        let r = v.max(0.0);
        let y = r * r;
        *v = y;
        if y.is_nan() {
            tail_nan = true;
        }
        tl = tl.min(y);
        th = th.max(y);
    }
    // SAFETY: AVX2+FMA enabled.
    unsafe { quantize_from_range_avx2(x, out_q, lo, hi, bad, tl, th, tail_nan, qmax) }
}

pub(crate) fn gemm_i8(
    w: &PackedI8,
    a: &[i8],
    sa: &[f32],
    ca: &[f32],
    rows: usize,
    out: &mut [f32],
) {
    if has_avx512_vnni() {
        // SAFETY: AVX-512F + VL + BW + VNNI verified at runtime.
        unsafe { gemm_i8_avx512vnni(w, a, sa, ca, rows, out) };
        return;
    }
    // SAFETY: Caller verified `Isa::Avx2Fma.is_available()`.
    unsafe { gemm_i8_avx2(w, a, sa, ca, rows, out) }
}

#[target_feature(enable = "avx2,fma,avx512f,avx512vl,avx512bw,avx512vnni")]
fn gemm_i8_avx512vnni(
    w: &PackedI8,
    a: &[i8],
    sa: &[f32],
    ca: &[f32],
    rows: usize,
    out: &mut [f32],
) {
    let (n, kp) = (w.n, w.kp);
    assert!(rows > 0 && a.len() >= rows * kp && out.len() >= rows * n);
    for p in 0..w.panels() {
        let panel = w.panel(p);
        let sw = &w.scale[p * NR..(p + 1) * NR];
        let ws = &w.wsum[p * NR..(p + 1) * NR];
        let bias = &w.bias[p * NR..(p + 1) * NR];
        let ncols = NR.min(n - p * NR);
        let mut r = 0;
        while r < rows {
            let rem = rows - r;
            let m = if rem >= 8 {
                8
            } else if rem >= 6 {
                6
            } else if rem >= 4 {
                4
            } else {
                rem
            };
            let ar = &a[r * kp..(r + m) * kp];
            let sr = &sa[r..r + m];
            let cr = &ca[r..r + m];
            let os = &mut out[r * n + p * NR..];
            match m {
                8 => tile_i8_vnni::<8>(ar, kp, panel, sw, ws, bias, sr, cr, os, n, ncols),
                6 => tile_i8_vnni::<6>(ar, kp, panel, sw, ws, bias, sr, cr, os, n, ncols),
                4 => tile_i8_vnni::<4>(ar, kp, panel, sw, ws, bias, sr, cr, os, n, ncols),
                3 => tile_i8_vnni::<3>(ar, kp, panel, sw, ws, bias, sr, cr, os, n, ncols),
                2 => tile_i8_vnni::<2>(ar, kp, panel, sw, ws, bias, sr, cr, os, n, ncols),
                _ => tile_i8_vnni::<1>(ar, kp, panel, sw, ws, bias, sr, cr, os, n, ncols),
            }
            r += m;
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx2,fma,avx512f,avx512vl,avx512bw,avx512vnni")]
fn tile_i8_vnni<const M: usize>(
    a: &[i8],
    kp: usize,
    panel: &[i8],
    sw: &[f32],
    wsum: &[f32],
    bias: &[f32],
    sa: &[f32],
    ca: &[f32],
    out: &mut [f32],
    ldo: usize,
    ncols: usize,
) {
    assert!(kp % 4 == 0 && a.len() >= M * kp && panel.len() >= kp * NR);
    assert!(sw.len() >= NR && wsum.len() >= NR && bias.len() >= NR && ncols <= NR);
    // 32 YMM registers available under AVX-512VL -> 8x16 = 16 acc + 2 w + 3 temp = 21 regs (0 spills!).
    // `vpdpbusd(acc, abs(a), sign(w, a))` is 0-ULP bit-identical to scalar i32 accumulation.
    let mut acc = [[_mm256_setzero_si256(); 2]; M];
    let ap = a.as_ptr();
    let wp = panel.as_ptr();
    let groups = kp / 4;
    for g in 0..groups {
        _mm_prefetch::<_MM_HINT_T0>(wp.wrapping_add(g * 64 + I8_PREFETCH).cast());
        // SAFETY: g * 64 + 64 <= kp * 16 <= panel.len().
        let (w0, w1) = unsafe {
            (
                _mm256_loadu_si256(wp.add(g * 64).cast()),
                _mm256_loadu_si256(wp.add(g * 64 + 32).cast()),
            )
        };
        for (m, acc_m) in acc.iter_mut().enumerate() {
            // SAFETY: m * kp + 4*g + 4 <= M * kp <= a.len().
            let a4 = unsafe { std::ptr::read_unaligned(ap.add(m * kp + 4 * g).cast::<i32>()) };
            let av = _mm256_set1_epi32(a4);
            let aa = _mm256_abs_epi8(av);
            #[allow(clippy::incompatible_msrv)]
            // needs rustc >= 1.89; workspace rust-version (1.85) is stale, toolchain is pinned to 1.95
            {
                acc_m[0] = _mm256_dpbusd_epi32(acc_m[0], aa, _mm256_sign_epi8(w0, av));
                acc_m[1] = _mm256_dpbusd_epi32(acc_m[1], aa, _mm256_sign_epi8(w1, av));
            }
        }
    }
    // SAFETY: sw, wsum, bias have >= 16 floats.
    let (sw0, sw1, ws0, ws1, b0, b1) = unsafe {
        (
            _mm256_loadu_ps(sw.as_ptr()),
            _mm256_loadu_ps(sw.as_ptr().add(8)),
            _mm256_loadu_ps(wsum.as_ptr()),
            _mm256_loadu_ps(wsum.as_ptr().add(8)),
            _mm256_loadu_ps(bias.as_ptr()),
            _mm256_loadu_ps(bias.as_ptr().add(8)),
        )
    };
    for m in 0..M {
        let sa_v = _mm256_set1_ps(sa[m]);
        let ca_v = _mm256_set1_ps(ca[m]);
        let y0 = _mm256_fmadd_ps(
            _mm256_cvtepi32_ps(acc[m][0]),
            _mm256_mul_ps(sa_v, sw0),
            _mm256_fmadd_ps(ca_v, ws0, b0),
        );
        let y1 = _mm256_fmadd_ps(
            _mm256_cvtepi32_ps(acc[m][1]),
            _mm256_mul_ps(sa_v, sw1),
            _mm256_fmadd_ps(ca_v, ws1, b1),
        );
        let dst = &mut out[m * ldo..m * ldo + ncols];
        if ncols == NR {
            // SAFETY: ncols == 16.
            unsafe {
                _mm256_storeu_ps(dst.as_mut_ptr(), y0);
                _mm256_storeu_ps(dst.as_mut_ptr().add(8), y1);
            }
        } else {
            let mut tmp = [0.0f32; NR];
            // SAFETY: 16-element stack buffer.
            unsafe {
                _mm256_storeu_ps(tmp.as_mut_ptr(), y0);
                _mm256_storeu_ps(tmp.as_mut_ptr().add(8), y1);
            }
            dst.copy_from_slice(&tmp[..ncols]);
        }
    }
}

#[target_feature(enable = "avx2,fma")]
fn gemm_i8_avx2(w: &PackedI8, a: &[i8], sa: &[f32], ca: &[f32], rows: usize, out: &mut [f32]) {
    let (n, kp) = (w.n, w.kp);
    assert!(rows > 0 && a.len() >= rows * kp && out.len() >= rows * n);
    for p in 0..w.panels() {
        let panel = w.panel(p);
        let sw = &w.scale[p * NR..(p + 1) * NR];
        let ws = &w.wsum[p * NR..(p + 1) * NR];
        let bias = &w.bias[p * NR..(p + 1) * NR];
        let ncols = NR.min(n - p * NR);
        let mut r = 0;
        while r < rows {
            let m = (rows - r).min(MR8);
            let ar = &a[r * kp..(r + m) * kp];
            let sr = &sa[r..r + m];
            let cr = &ca[r..r + m];
            let os = &mut out[r * n + p * NR..];
            match m {
                4 => tile_i8::<4>(ar, kp, panel, sw, ws, bias, sr, cr, os, n, ncols),
                3 => tile_i8::<3>(ar, kp, panel, sw, ws, bias, sr, cr, os, n, ncols),
                2 => tile_i8::<2>(ar, kp, panel, sw, ws, bias, sr, cr, os, n, ncols),
                _ => tile_i8::<1>(ar, kp, panel, sw, ws, bias, sr, cr, os, n, ncols),
            }
            r += m;
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx2,fma")]
fn tile_i8<const M: usize>(
    a: &[i8],
    kp: usize,
    panel: &[i8],
    sw: &[f32],
    wsum: &[f32],
    bias: &[f32],
    sa: &[f32],
    ca: &[f32],
    out: &mut [f32],
    ldo: usize,
    ncols: usize,
) {
    assert!(kp % 4 == 0 && a.len() >= M * kp && panel.len() >= kp * NR);
    assert!(sw.len() >= NR && wsum.len() >= NR && bias.len() >= NR && ncols <= NR);
    let ones = _mm256_set1_epi16(1);
    let mut acc = [[_mm256_setzero_si256(); 2]; M];
    let ap = a.as_ptr();
    let wp = panel.as_ptr();
    let mut ap_rows = [ap; M];
    for (m, ptr) in ap_rows.iter_mut().enumerate() {
        // SAFETY: m * kp <= M * kp <= a.len().
        *ptr = unsafe { ap.add(m * kp) };
    }
    let groups = kp / 4;
    for g in 0..groups {
        if g & 1 == 0 {
            _mm_prefetch::<_MM_HINT_T0>(wp.wrapping_add(g * 64 + I8_PREFETCH).cast());
        }
        // SAFETY: g * 64 + 64 <= kp * 16 <= panel.len().
        let (w0, w1) = unsafe {
            (
                _mm256_loadu_si256(wp.add(g * 64).cast()),
                _mm256_loadu_si256(wp.add(g * 64 + 32).cast()),
            )
        };
        let goff = 4 * g;
        for (m, acc_m) in acc.iter_mut().enumerate() {
            // SAFETY: goff + 4 <= kp.
            let a4 = unsafe { std::ptr::read_unaligned(ap_rows[m].add(goff).cast::<i32>()) };
            let av = _mm256_set1_epi32(a4);
            let aa = _mm256_abs_epi8(av);
            // Zero-saturation guarantee: |aa|<=127, |w|<=127 -> pair sum <= 32,258 < 32,767.
            let p0 = _mm256_maddubs_epi16(aa, _mm256_sign_epi8(w0, av));
            let p1 = _mm256_maddubs_epi16(aa, _mm256_sign_epi8(w1, av));
            acc_m[0] = _mm256_add_epi32(acc_m[0], _mm256_madd_epi16(p0, ones));
            acc_m[1] = _mm256_add_epi32(acc_m[1], _mm256_madd_epi16(p1, ones));
        }
    }
    // SAFETY: sw, wsum, bias have >= 16 floats.
    let (sw0, sw1, ws0, ws1, b0, b1) = unsafe {
        (
            _mm256_loadu_ps(sw.as_ptr()),
            _mm256_loadu_ps(sw.as_ptr().add(8)),
            _mm256_loadu_ps(wsum.as_ptr()),
            _mm256_loadu_ps(wsum.as_ptr().add(8)),
            _mm256_loadu_ps(bias.as_ptr()),
            _mm256_loadu_ps(bias.as_ptr().add(8)),
        )
    };
    for m in 0..M {
        let sa_v = _mm256_set1_ps(sa[m]);
        let ca_v = _mm256_set1_ps(ca[m]);
        let y0 = _mm256_fmadd_ps(
            _mm256_cvtepi32_ps(acc[m][0]),
            _mm256_mul_ps(sa_v, sw0),
            _mm256_fmadd_ps(ca_v, ws0, b0),
        );
        let y1 = _mm256_fmadd_ps(
            _mm256_cvtepi32_ps(acc[m][1]),
            _mm256_mul_ps(sa_v, sw1),
            _mm256_fmadd_ps(ca_v, ws1, b1),
        );
        let dst = &mut out[m * ldo..m * ldo + ncols];
        if ncols == NR {
            // SAFETY: ncols == 16.
            unsafe {
                _mm256_storeu_ps(dst.as_mut_ptr(), y0);
                _mm256_storeu_ps(dst.as_mut_ptr().add(8), y1);
            }
        } else {
            let mut tmp = [0.0f32; NR];
            // SAFETY: 16-element stack buffer.
            unsafe {
                _mm256_storeu_ps(tmp.as_mut_ptr(), y0);
                _mm256_storeu_ps(tmp.as_mut_ptr().add(8), y1);
            }
            dst.copy_from_slice(&tmp[..ncols]);
        }
    }
}

pub(crate) fn gemm_f32(w: &PackedF32, x: &[f32], rows: usize, out: &mut [f32]) {
    // SAFETY: Caller verified `Isa::Avx2Fma.is_available()`.
    unsafe { gemm_f32_avx2(w, x, rows, out) }
}

#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx2,fma")]
fn tile_f32_avx2<const M: usize>(
    x: &[f32],
    k: usize,
    panel: &[f32],
    b0: __m256,
    b1: __m256,
    out: &mut [f32],
    ldo: usize,
    ncols: usize,
) {
    assert!(x.len() >= M * k && panel.len() >= k * NR);
    let mut acc = [[b0, b1]; M];
    let xp = x.as_ptr();
    let mut xp_rows = [xp; M];
    for (m, ptr) in xp_rows.iter_mut().enumerate() {
        // SAFETY: m * k <= M * k <= x.len().
        *ptr = unsafe { xp.add(m * k) };
    }
    let wp = panel.as_ptr();
    for kk in 0..k {
        // SAFETY: kk * 16 + 16 <= panel.len().
        let (w0, w1) = unsafe {
            (
                _mm256_loadu_ps(wp.add(kk * NR)),
                _mm256_loadu_ps(wp.add(kk * NR + 8)),
            )
        };
        for (m, acc_m) in acc.iter_mut().enumerate() {
            // SAFETY: kk < k.
            let vm = _mm256_set1_ps(unsafe { *xp_rows[m].add(kk) });
            acc_m[0] = _mm256_fmadd_ps(vm, w0, acc_m[0]);
            acc_m[1] = _mm256_fmadd_ps(vm, w1, acc_m[1]);
        }
    }
    for (m, acc_m) in acc.iter().enumerate() {
        let dst = &mut out[m * ldo..m * ldo + ncols];
        if ncols == NR {
            // SAFETY: ncols == 16.
            unsafe {
                _mm256_storeu_ps(dst.as_mut_ptr(), acc_m[0]);
                _mm256_storeu_ps(dst.as_mut_ptr().add(8), acc_m[1]);
            }
        } else {
            let mut tmp = [0.0f32; NR];
            // SAFETY: 16-element stack buffer.
            unsafe {
                _mm256_storeu_ps(tmp.as_mut_ptr(), acc_m[0]);
                _mm256_storeu_ps(tmp.as_mut_ptr().add(8), acc_m[1]);
            }
            dst.copy_from_slice(&tmp[..ncols]);
        }
    }
}

#[target_feature(enable = "avx2,fma")]
fn gemm_f32_avx2(w: &PackedF32, x: &[f32], rows: usize, out: &mut [f32]) {
    let (n, k) = (w.n, w.k);
    for p in 0..w.panels() {
        let panel = w.panel(p);
        let ncols = NR.min(n - p * NR);
        // SAFETY: w.bias has panels * NR floats.
        let (b0, b1) = unsafe {
            (
                _mm256_loadu_ps(w.bias.as_ptr().add(p * NR)),
                _mm256_loadu_ps(w.bias.as_ptr().add(p * NR + 8)),
            )
        };
        let mut r = 0usize;
        // 6x16 register-blocked AVX2+FMA main loop + 4/3/2/1 register-blocked tails (0-ULP exact!).
        while r + 6 <= rows {
            let xr = &x[r * k..(r + 6) * k];
            let os = &mut out[r * n + p * NR..];
            tile_f32_avx2::<6>(xr, k, panel, b0, b1, os, n, ncols);
            r += 6;
        }
        let rem = rows - r;
        if rem > 0 {
            let xr = &x[r * k..(r + rem) * k];
            let os = &mut out[r * n + p * NR..];
            match rem {
                5 => tile_f32_avx2::<5>(xr, k, panel, b0, b1, os, n, ncols),
                4 => tile_f32_avx2::<4>(xr, k, panel, b0, b1, os, n, ncols),
                3 => tile_f32_avx2::<3>(xr, k, panel, b0, b1, os, n, ncols),
                2 => tile_f32_avx2::<2>(xr, k, panel, b0, b1, os, n, ncols),
                _ => tile_f32_avx2::<1>(xr, k, panel, b0, b1, os, n, ncols),
            }
        }
    }
}

pub(crate) fn add_scaled(x: &mut [f32], y: &[f32], alpha: f32) {
    // SAFETY: Caller verified `Isa::Avx2Fma.is_available()`.
    unsafe { add_scaled_avx2(x, y, alpha) }
}

#[target_feature(enable = "avx2,fma")]
fn add_scaled_avx2(x: &mut [f32], y: &[f32], alpha: f32) {
    let n = x.len().min(y.len());
    let av = _mm256_set1_ps(alpha);
    let main = n - n % 8;
    let mut i = 0;
    while i < main {
        // SAFETY: i + 8 <= n.
        unsafe {
            let xv = _mm256_loadu_ps(x.as_ptr().add(i));
            let yv = _mm256_loadu_ps(y.as_ptr().add(i));
            _mm256_storeu_ps(x.as_mut_ptr().add(i), _mm256_fmadd_ps(yv, av, xv));
        }
        i += 8;
    }
    for j in main..n {
        x[j] = y[j].mul_add(alpha, x[j]);
    }
}

#[target_feature(enable = "avx2,fma")]
fn hsum(v: __m256) -> f32 {
    // Exact lane order matching scalar::reduce8: ((l0+l4)+(l2+l6))+((l1+l5)+(l3+l7))
    let lo = _mm256_castps256_ps128(v);
    let hi = _mm256_extractf128_ps::<1>(v);
    let sum4 = _mm_add_ps(lo, hi); // [l0+l4, l1+l5, l2+l6, l3+l7]
    let shuf = _mm_movehl_ps(sum4, sum4); // [l2+l6, l3+l7, ...]
    let sum2 = _mm_add_ps(sum4, shuf); // [(l0+l4)+(l2+l6), (l1+l5)+(l3+l7), ...]
    let hi1 = _mm_shuffle_ps::<0b01>(sum2, sum2);
    _mm_cvtss_f32(_mm_add_ss(sum2, hi1))
}

#[target_feature(enable = "avx2,fma")]
fn exp8(x: __m256) -> __m256 {
    let x = _mm256_min_ps(
        _mm256_max_ps(x, _mm256_set1_ps(scalar::EXP_LO)),
        _mm256_set1_ps(scalar::EXP_HI),
    );
    let fx = _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(_mm256_mul_ps(
        x,
        _mm256_set1_ps(scalar::LOG2E),
    ));
    let r = _mm256_fnmadd_ps(fx, _mm256_set1_ps(scalar::LN2_HI), x);
    let r = _mm256_fnmadd_ps(fx, _mm256_set1_ps(scalar::LN2_LO), r);
    let z = _mm256_mul_ps(r, r);
    let mut y = _mm256_set1_ps(scalar::EXP_P[0]);
    for &c in &scalar::EXP_P[1..] {
        y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(c));
    }
    let y = _mm256_add_ps(_mm256_fmadd_ps(y, z, r), _mm256_set1_ps(1.0));
    let e = _mm256_add_epi32(_mm256_cvtps_epi32(fx), _mm256_set1_epi32(127));
    let e = _mm256_min_epi32(
        _mm256_max_epi32(e, _mm256_setzero_si256()),
        _mm256_set1_epi32(255),
    );
    _mm256_mul_ps(y, _mm256_castsi256_ps(_mm256_slli_epi32::<23>(e)))
}

#[target_feature(enable = "avx2,fma")]
fn neg8(x: __m256) -> __m256 {
    _mm256_xor_ps(x, _mm256_set1_ps(-0.0))
}

pub(crate) fn silu_inplace(x: &mut [f32]) {
    // SAFETY: Caller verified `Isa::Avx2Fma.is_available()`.
    unsafe { silu_avx2(x) }
}

pub(crate) fn softmax_exp_inplace(scores: &mut [f32], max_val: f32) -> f32 {
    // SAFETY: Caller verified `Isa::Avx2Fma.is_available()`.
    unsafe { softmax_exp_avx2(scores, max_val) }
}

#[target_feature(enable = "avx2,fma")]
fn softmax_exp_avx2(scores: &mut [f32], max_val: f32) -> f32 {
    let n = scores.len();
    let mv = _mm256_set1_ps(max_val);
    let sp = scores.as_mut_ptr();
    let main16 = n - n % 16;
    let main8 = n - n % 8;
    let mut i = 0usize;
    while i < main16 {
        // SAFETY: i + 16 <= n.
        unsafe {
            let v0 = _mm256_sub_ps(_mm256_loadu_ps(sp.add(i)), mv);
            let v1 = _mm256_sub_ps(_mm256_loadu_ps(sp.add(i + 8)), mv);
            _mm256_storeu_ps(sp.add(i), exp8(v0));
            _mm256_storeu_ps(sp.add(i + 8), exp8(v1));
        }
        i += 16;
    }
    if i < main8 {
        // SAFETY: i + 8 <= n.
        unsafe {
            let v = _mm256_sub_ps(_mm256_loadu_ps(sp.add(i)), mv);
            _mm256_storeu_ps(sp.add(i), exp8(v));
        }
        i += 8;
    }
    for sc in &mut scores[i..] {
        *sc = scalar::exp_approx(*sc - max_val);
    }
    // Exact left-to-right f32 accumulation matches scalar 0-ULP!
    let mut sum_e = 0.0f32;
    for &e in scores.iter() {
        sum_e += e;
    }
    sum_e
}

#[target_feature(enable = "avx2,fma")]
fn silu_avx2(x: &mut [f32]) {
    let one = _mm256_set1_ps(1.0);
    let mut chunks16 = x.chunks_exact_mut(16);
    for c in &mut chunks16 {
        // SAFETY: c.len() == 16.
        unsafe {
            let v0 = _mm256_loadu_ps(c.as_ptr());
            let v1 = _mm256_loadu_ps(c.as_ptr().add(8));
            let y0 = _mm256_div_ps(v0, _mm256_add_ps(one, exp8(neg8(v0))));
            let y1 = _mm256_div_ps(v1, _mm256_add_ps(one, exp8(neg8(v1))));
            _mm256_storeu_ps(c.as_mut_ptr(), y0);
            _mm256_storeu_ps(c.as_mut_ptr().add(8), y1);
        }
    }
    let mut chunks8 = chunks16.into_remainder().chunks_exact_mut(8);
    for c in &mut chunks8 {
        // SAFETY: c.len() == 8.
        unsafe {
            let v = _mm256_loadu_ps(c.as_ptr());
            let y = _mm256_div_ps(v, _mm256_add_ps(one, exp8(neg8(v))));
            _mm256_storeu_ps(c.as_mut_ptr(), y);
        }
    }
    scalar::silu_inplace(chunks8.into_remainder());
}

pub(crate) fn glu(a: &[f32], d: usize, out: &mut [f32]) {
    // SAFETY: Caller verified `Isa::Avx2Fma.is_available()`.
    unsafe { glu_avx2(a, d, out) }
}

#[target_feature(enable = "avx2,fma")]
fn glu_avx2(a: &[f32], d: usize, out: &mut [f32]) {
    let one = _mm256_set1_ps(1.0);
    let main = d - d % 8;
    for (ar, or) in a.chunks_exact(2 * d).zip(out.chunks_exact_mut(d)) {
        let mut c = 0;
        while c < main {
            // SAFETY: c + 8 <= d.
            unsafe {
                let v = _mm256_loadu_ps(ar.as_ptr().add(c));
                let g = _mm256_loadu_ps(ar.as_ptr().add(d + c));
                let s = _mm256_div_ps(one, _mm256_add_ps(one, exp8(neg8(g))));
                _mm256_storeu_ps(or.as_mut_ptr().add(c), _mm256_mul_ps(v, s));
            }
            c += 8;
        }
        for c in main..d {
            or[c] = ar[c] * (1.0 / (1.0 + scalar::exp_approx(-ar[d + c])));
        }
    }
}

pub(crate) fn apply_film_tanh(x: &mut [f32], gb: &[f32], d: usize) {
    // SAFETY: Caller verified `Isa::Avx2Fma.is_available()`.
    unsafe { apply_film_tanh_avx2(x, gb, d) }
}

#[inline]
#[target_feature(enable = "avx2,fma")]
fn tanh8_avx2(x: __m256) -> __m256 {
    let one = _mm256_set1_ps(1.0);
    let neg_one = _mm256_set1_ps(-1.0);
    let ten = _mm256_set1_ps(10.0);
    let neg_ten = _mm256_set1_ps(-10.0);
    let e2 = exp8(_mm256_add_ps(x, x));
    let t = _mm256_div_ps(_mm256_sub_ps(e2, one), _mm256_add_ps(e2, one));
    let t = _mm256_blendv_ps(t, neg_one, _mm256_cmp_ps::<_CMP_LE_OQ>(x, neg_ten));
    _mm256_blendv_ps(t, one, _mm256_cmp_ps::<_CMP_GE_OQ>(x, ten))
}

#[target_feature(enable = "avx2,fma")]
fn apply_film_tanh_avx2(x: &mut [f32], gb: &[f32], d: usize) {
    let rows = x.len() / d;
    assert_eq!(x.len(), rows * d);
    assert_eq!(gb.len(), rows * 2 * d);
    let one = _mm256_set1_ps(1.0);
    let half = _mm256_set1_ps(0.5);
    let main = d - d % 8;
    for t in 0..rows {
        let gp = unsafe { gb.as_ptr().add(t * 2 * d) };
        let bp = unsafe { gb.as_ptr().add(t * 2 * d + d) };
        let xp = unsafe { x.as_mut_ptr().add(t * d) };
        let mut c = 0usize;
        while c < main {
            // SAFETY: c + 8 <= d; strict unfused mul+add matches scalar 0-ULP!
            unsafe {
                let g = _mm256_loadu_ps(gp.add(c));
                let b = _mm256_loadu_ps(bp.add(c));
                let r = _mm256_loadu_ps(xp.add(c));
                let s = _mm256_add_ps(one, _mm256_mul_ps(half, tanh8_avx2(g)));
                _mm256_storeu_ps(xp.add(c), _mm256_add_ps(_mm256_mul_ps(r, s), b));
            }
            c += 8;
        }
        while c < d {
            // SAFETY: c < d.
            unsafe {
                let g = *gp.add(c);
                let b = *bp.add(c);
                let r = *xp.add(c);
                *xp.add(c) = r * (1.0 + 0.5 * scalar::tanh_approx(g)) + b;
            }
            c += 1;
        }
    }
}

pub(crate) fn layer_norm(
    x: &[f32],
    d: usize,
    g: Option<&[f32]>,
    b: Option<&[f32]>,
    out: &mut [f32],
) {
    // SAFETY: Caller verified `Isa::Avx2Fma.is_available()`.
    unsafe { layer_norm_avx2(x, d, g, b, out) }
}

#[target_feature(enable = "avx2,fma")]
fn layer_norm_avx2(x: &[f32], d: usize, g: Option<&[f32]>, b: Option<&[f32]>, out: &mut [f32]) {
    if d % 8 != 0 {
        scalar::layer_norm(x, d, g, b, out);
        return;
    }
    for (xr, or) in x.chunks_exact(d).zip(out.chunks_exact_mut(d)) {
        let mut s = _mm256_setzero_ps();
        for i in (0..d).step_by(8) {
            // SAFETY: i + 8 <= d.
            s = _mm256_add_ps(s, unsafe { _mm256_loadu_ps(xr.as_ptr().add(i)) });
        }
        let mean = hsum(s) / (d as f32);
        let mv = _mm256_set1_ps(mean);
        let mut q = _mm256_setzero_ps();
        for i in (0..d).step_by(8) {
            // SAFETY: i + 8 <= d.
            let c = _mm256_sub_ps(unsafe { _mm256_loadu_ps(xr.as_ptr().add(i)) }, mv);
            q = _mm256_fmadd_ps(c, c, q);
        }
        let inv = _mm256_set1_ps(1.0 / (hsum(q) / (d as f32) + 1e-5).sqrt());
        match (g, b) {
            (Some(gv), Some(bv)) => {
                for i in (0..d).step_by(8) {
                    // SAFETY: i + 8 <= d.
                    unsafe {
                        let c = _mm256_sub_ps(_mm256_loadu_ps(xr.as_ptr().add(i)), mv);
                        let y = _mm256_fmadd_ps(
                            _mm256_mul_ps(c, inv),
                            _mm256_loadu_ps(gv.as_ptr().add(i)),
                            _mm256_loadu_ps(bv.as_ptr().add(i)),
                        );
                        _mm256_storeu_ps(or.as_mut_ptr().add(i), y);
                    }
                }
            }
            _ => {
                for i in (0..d).step_by(8) {
                    // SAFETY: i + 8 <= d.
                    unsafe {
                        let c = _mm256_sub_ps(_mm256_loadu_ps(xr.as_ptr().add(i)), mv);
                        _mm256_storeu_ps(or.as_mut_ptr().add(i), _mm256_mul_ps(c, inv));
                    }
                }
            }
        }
    }
}

pub(crate) fn dot(a: &[f32], b: &[f32]) -> f32 {
    // SAFETY: Caller verified `Isa::Avx2Fma.is_available()`.
    unsafe { dot_avx2(a, b) }
}

#[target_feature(enable = "avx2,fma")]
fn dot_avx2(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    let n = a.len();
    let main = n - n % 16;
    let (mut s0, mut s1) = (_mm256_setzero_ps(), _mm256_setzero_ps());
    let mut i = 0;
    while i < main {
        // SAFETY: i + 16 <= n.
        unsafe {
            s0 = _mm256_fmadd_ps(
                _mm256_loadu_ps(a.as_ptr().add(i)),
                _mm256_loadu_ps(b.as_ptr().add(i)),
                s0,
            );
            s1 = _mm256_fmadd_ps(
                _mm256_loadu_ps(a.as_ptr().add(i + 8)),
                _mm256_loadu_ps(b.as_ptr().add(i + 8)),
                s1,
            );
        }
        i += 16;
    }
    let mut tail = 0.0f32;
    for j in main..n {
        tail = a[j].mul_add(b[j], tail);
    }
    hsum(_mm256_add_ps(s0, s1)) + tail
}

pub(crate) fn attention_scores_tile8(q: &[f32], kt: &[f32], scale: f32, out: &mut [f32; 8]) {
    // SAFETY: Caller verified `Isa::Avx2Fma.is_available()`.
    unsafe { attention_scores_tile8_avx2(q, kt, scale, out) }
}

#[target_feature(enable = "avx2,fma")]
fn attention_scores_tile8_avx2(q: &[f32], kt: &[f32], scale: f32, out: &mut [f32; 8]) {
    let dh = q.len();
    assert!(kt.len() >= dh * 8);
    let mut acc = _mm256_setzero_ps();
    for (e, &qv) in q.iter().enumerate() {
        let q_b = _mm256_set1_ps(qv);
        // SAFETY: e * 8 + 8 <= dh * 8 <= kt.len().
        let kv = unsafe { _mm256_loadu_ps(kt.as_ptr().add(e * 8)) };
        acc = _mm256_fmadd_ps(q_b, kv, acc);
    }
    let scaled = _mm256_mul_ps(acc, _mm256_set1_ps(scale));
    // SAFETY: out holds 8 floats.
    unsafe { _mm256_storeu_ps(out.as_mut_ptr(), scaled) };
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn attention_weighted_sum(
    scores: &[f32],
    inv_sum: f32,
    v_ring_layer: &[f32],
    k_start: usize,
    cap: usize,
    kv_dim: usize,
    kh_off: usize,
    out: &mut [f32],
) {
    // SAFETY: Caller verified `Isa::Avx2Fma.is_available()`.
    unsafe {
        attention_weighted_sum_avx2(
            scores,
            inv_sum,
            v_ring_layer,
            k_start,
            cap,
            kv_dim,
            kh_off,
            out,
        )
    }
}

#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx2,fma")]
fn attention_weighted_sum_avx2(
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
    assert!(cap > 0 && kh_off + dh <= kv_dim && v_ring_layer.len() >= cap * kv_dim);
    let mut slot = k_start % cap;
    let vp_base = v_ring_layer.as_ptr();
    if dh == 64 {
        let op = out.as_mut_ptr();
        // SAFETY: out.len() == 64.
        let (mut a0, mut a1, mut a2, mut a3, mut a4, mut a5, mut a6, mut a7) = unsafe {
            (
                _mm256_loadu_ps(op),
                _mm256_loadu_ps(op.add(8)),
                _mm256_loadu_ps(op.add(16)),
                _mm256_loadu_ps(op.add(24)),
                _mm256_loadu_ps(op.add(32)),
                _mm256_loadu_ps(op.add(40)),
                _mm256_loadu_ps(op.add(48)),
                _mm256_loadu_ps(op.add(56)),
            )
        };
        for &w_raw in scores {
            let wt = _mm256_set1_ps(w_raw * inv_sum);
            // SAFETY: slot < cap and kh_off + 64 <= kv_dim.
            unsafe {
                let vp = vp_base.add(slot * kv_dim + kh_off);
                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(vp), wt, a0);
                a1 = _mm256_fmadd_ps(_mm256_loadu_ps(vp.add(8)), wt, a1);
                a2 = _mm256_fmadd_ps(_mm256_loadu_ps(vp.add(16)), wt, a2);
                a3 = _mm256_fmadd_ps(_mm256_loadu_ps(vp.add(24)), wt, a3);
                a4 = _mm256_fmadd_ps(_mm256_loadu_ps(vp.add(32)), wt, a4);
                a5 = _mm256_fmadd_ps(_mm256_loadu_ps(vp.add(40)), wt, a5);
                a6 = _mm256_fmadd_ps(_mm256_loadu_ps(vp.add(48)), wt, a6);
                a7 = _mm256_fmadd_ps(_mm256_loadu_ps(vp.add(56)), wt, a7);
            }
            slot += 1;
            if slot == cap {
                slot = 0;
            }
        }
        // SAFETY: out.len() == 64.
        unsafe {
            _mm256_storeu_ps(op, a0);
            _mm256_storeu_ps(op.add(8), a1);
            _mm256_storeu_ps(op.add(16), a2);
            _mm256_storeu_ps(op.add(24), a3);
            _mm256_storeu_ps(op.add(32), a4);
            _mm256_storeu_ps(op.add(40), a5);
            _mm256_storeu_ps(op.add(48), a6);
            _mm256_storeu_ps(op.add(56), a7);
        }
        return;
    }
    for &w_raw in scores {
        let wt = w_raw * inv_sum;
        let off = slot * kv_dim + kh_off;
        add_scaled_avx2(out, &v_ring_layer[off..off + dh], wt);
        slot += 1;
        if slot == cap {
            slot = 0;
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn depthwise_conv_rows(
    out: &mut [f32],
    bias: &[f32],
    hist: &[f32],
    cur: &[f32],
    weight: &[f32],
    rows: usize,
    kernel: usize,
    d: usize,
) {
    // SAFETY: Caller verified `Isa::Avx2Fma.is_available()`.
    unsafe { dw_conv_rows_avx2(out, bias, hist, cur, weight, rows, kernel, d) }
}

#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx2,fma")]
fn dw_conv_rows_avx2(
    out: &mut [f32],
    bias: &[f32],
    hist: &[f32],
    cur: &[f32],
    weight: &[f32],
    rows: usize,
    kernel: usize,
    d: usize,
) {
    if rows == 0 {
        return;
    }
    let km1 = kernel - 1;
    assert!(out.len() >= rows * d && cur.len() >= rows * d && bias.len() == d);
    assert!(weight.len() >= kernel * d && hist.len() >= km1 * d);
    // Weight-stationary 8-wide AVX2 path for k=7 (Vocos ConvNeXt): keeps all 7 taps of weights +
    // bias resident in 8 YMM regs across all `rows` frames (0-ULP exact!).
    if kernel == 7 && d % 8 == 0 && rows >= 8 {
        let bp = bias.as_ptr();
        let wp = weight.as_ptr();
        let hp = hist.as_ptr();
        let cp = cur.as_ptr();
        let op = out.as_mut_ptr();
        let mut c = 0usize;
        while c < d {
            unsafe {
                let b0 = _mm256_loadu_ps(bp.add(c));
                let w0 = _mm256_loadu_ps(wp.add(c));
                let w1 = _mm256_loadu_ps(wp.add(d + c));
                let w2 = _mm256_loadu_ps(wp.add(2 * d + c));
                let w3 = _mm256_loadu_ps(wp.add(3 * d + c));
                let w4 = _mm256_loadu_ps(wp.add(4 * d + c));
                let w5 = _mm256_loadu_ps(wp.add(5 * d + c));
                let w6 = _mm256_loadu_ps(wp.add(6 * d + c));
                for i in 0..6 {
                    let s = |tap: usize| -> *const f32 {
                        if i + tap < 6 {
                            hp.add((i + tap) * d + c)
                        } else {
                            cp.add((i + tap - 6) * d + c)
                        }
                    };
                    let mut o0 = _mm256_fmadd_ps(_mm256_loadu_ps(s(0)), w0, b0);
                    o0 = _mm256_fmadd_ps(_mm256_loadu_ps(s(1)), w1, o0);
                    o0 = _mm256_fmadd_ps(_mm256_loadu_ps(s(2)), w2, o0);
                    o0 = _mm256_fmadd_ps(_mm256_loadu_ps(s(3)), w3, o0);
                    o0 = _mm256_fmadd_ps(_mm256_loadu_ps(s(4)), w4, o0);
                    o0 = _mm256_fmadd_ps(_mm256_loadu_ps(s(5)), w5, o0);
                    o0 = _mm256_fmadd_ps(_mm256_loadu_ps(s(6)), w6, o0);
                    _mm256_storeu_ps(op.add(i * d + c), o0);
                }
                let mut x0 = _mm256_loadu_ps(cp.add(c));
                let mut x1 = _mm256_loadu_ps(cp.add(d + c));
                let mut x2 = _mm256_loadu_ps(cp.add(2 * d + c));
                let mut x3 = _mm256_loadu_ps(cp.add(3 * d + c));
                let mut x4 = _mm256_loadu_ps(cp.add(4 * d + c));
                let mut x5 = _mm256_loadu_ps(cp.add(5 * d + c));
                for i in 6..rows {
                    let x6 = _mm256_loadu_ps(cp.add(i * d + c));
                    let mut o0 = _mm256_fmadd_ps(x0, w0, b0);
                    o0 = _mm256_fmadd_ps(x1, w1, o0);
                    o0 = _mm256_fmadd_ps(x2, w2, o0);
                    o0 = _mm256_fmadd_ps(x3, w3, o0);
                    o0 = _mm256_fmadd_ps(x4, w4, o0);
                    o0 = _mm256_fmadd_ps(x5, w5, o0);
                    o0 = _mm256_fmadd_ps(x6, w6, o0);
                    _mm256_storeu_ps(op.add(i * d + c), o0);
                    x0 = x1;
                    x1 = x2;
                    x2 = x3;
                    x3 = x4;
                    x4 = x5;
                    x5 = x6;
                }
            }
            c += 8;
        }
        return;
    }
    for i in 0..rows {
        dw_conv_avx2(
            &mut out[i * d..(i + 1) * d],
            bias,
            hist,
            cur,
            weight,
            i,
            kernel,
            d,
        );
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn depthwise_conv_frame(
    out: &mut [f32],
    bias: &[f32],
    hist: &[f32],
    cur: &[f32],
    weight: &[f32],
    frame_idx: usize,
    kernel: usize,
    d: usize,
) {
    // SAFETY: Caller verified `Isa::Avx2Fma.is_available()`.
    unsafe { dw_conv_avx2(out, bias, hist, cur, weight, frame_idx, kernel, d) }
}

#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx2,fma")]
fn dw_conv_avx2(
    out: &mut [f32],
    bias: &[f32],
    hist: &[f32],
    cur: &[f32],
    weight: &[f32],
    frame_idx: usize,
    kernel: usize,
    d: usize,
) {
    assert_eq!(out.len(), d);
    assert_eq!(bias.len(), d);
    assert!(weight.len() >= kernel * d);
    let km1 = kernel - 1;
    assert!(hist.len() >= km1 * d);

    if kernel <= 16 {
        let mut src_ptrs = [std::ptr::null::<f32>(); 16];
        for (tap, slot) in src_ptrs.iter_mut().enumerate().take(kernel) {
            if frame_idx + tap < km1 {
                let off = (frame_idx + tap) * d;
                assert!(off + d <= hist.len());
                // SAFETY: bounds checked above.
                *slot = unsafe { hist.as_ptr().add(off) };
            } else {
                let off = (frame_idx + tap - km1) * d;
                assert!(off + d <= cur.len());
                // SAFETY: bounds checked above.
                *slot = unsafe { cur.as_ptr().add(off) };
            }
        }
        let mut c = 0usize;
        while c + 16 <= d {
            // SAFETY: c + 16 <= d.
            unsafe {
                let mut o0 = _mm256_loadu_ps(bias.as_ptr().add(c));
                let mut o1 = _mm256_loadu_ps(bias.as_ptr().add(c + 8));
                for (tap, &sp) in src_ptrs.iter().enumerate().take(kernel) {
                    let wp = weight.as_ptr().add(tap * d);
                    o0 =
                        _mm256_fmadd_ps(_mm256_loadu_ps(sp.add(c)), _mm256_loadu_ps(wp.add(c)), o0);
                    o1 = _mm256_fmadd_ps(
                        _mm256_loadu_ps(sp.add(c + 8)),
                        _mm256_loadu_ps(wp.add(c + 8)),
                        o1,
                    );
                }
                _mm256_storeu_ps(out.as_mut_ptr().add(c), o0);
                _mm256_storeu_ps(out.as_mut_ptr().add(c + 8), o1);
            }
            c += 16;
        }
        while c + 8 <= d {
            // SAFETY: c + 8 <= d.
            unsafe {
                let mut o0 = _mm256_loadu_ps(bias.as_ptr().add(c));
                for (tap, &sp) in src_ptrs.iter().enumerate().take(kernel) {
                    let wp = weight.as_ptr().add(tap * d);
                    o0 =
                        _mm256_fmadd_ps(_mm256_loadu_ps(sp.add(c)), _mm256_loadu_ps(wp.add(c)), o0);
                }
                _mm256_storeu_ps(out.as_mut_ptr().add(c), o0);
            }
            c += 8;
        }
        while c < d {
            let mut acc = bias[c];
            for (tap, &sp) in src_ptrs.iter().enumerate().take(kernel) {
                let sv = unsafe { *sp.add(c) };
                acc = sv.mul_add(weight[tap * d + c], acc);
            }
            out[c] = acc;
            c += 1;
        }
        return;
    }

    out.copy_from_slice(bias);
    let main = d - d % 8;
    for tap in 0..kernel {
        let src = if frame_idx + tap < km1 {
            let h_idx = frame_idx + tap;
            &hist[h_idx * d..(h_idx + 1) * d]
        } else {
            let c_idx = frame_idx + tap - km1;
            &cur[c_idx * d..(c_idx + 1) * d]
        };
        let wt = &weight[tap * d..(tap + 1) * d];
        let mut c = 0;
        while c < main {
            // SAFETY: c + 8 <= d.
            unsafe {
                let sv = _mm256_loadu_ps(src.as_ptr().add(c));
                let wv = _mm256_loadu_ps(wt.as_ptr().add(c));
                let ov = _mm256_loadu_ps(out.as_ptr().add(c));
                _mm256_storeu_ps(out.as_mut_ptr().add(c), _mm256_fmadd_ps(sv, wv, ov));
            }
            c += 8;
        }
        for c in main..d {
            out[c] = src[c].mul_add(wt[c], out[c]);
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn depthwise_conv_dilated_frame(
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
    // SAFETY: Caller verified `Isa::Avx2Fma.is_available()`.
    unsafe { dw_conv_dilated_avx2(out, bias, hist, cur, weight, frame_idx, kernel, dilation, d) }
}

#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx2")]
fn dw_conv_dilated_avx2(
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
    assert_eq!(out.len(), d);
    assert_eq!(bias.len(), d);
    assert!(weight.len() >= kernel * d);
    let hist_len = (kernel - 1) * dilation;
    assert!(hist.len() >= hist_len * d);

    // Fast register-resident path for common small kernels (e.g. FlowMelRefiner k=5):
    // loads bias once, accumulates all `kernel` taps in 2x8=16-wide YMM registers using
    // strict unfused IEEE-754 mul+add (0-ULP bit-identical to scalar!), stores out once.
    if kernel <= 16 {
        let mut src_ptrs = [std::ptr::null::<f32>(); 16];
        for (tap, slot) in src_ptrs.iter_mut().enumerate().take(kernel) {
            let pos = frame_idx + tap * dilation;
            if pos < hist_len {
                let off = pos * d;
                assert!(off + d <= hist.len());
                // SAFETY: bounds checked immediately above.
                *slot = unsafe { hist.as_ptr().add(off) };
            } else {
                let off = (pos - hist_len) * d;
                assert!(off + d <= cur.len());
                // SAFETY: bounds checked immediately above.
                *slot = unsafe { cur.as_ptr().add(off) };
            }
        }
        let mut c = 0usize;
        while c + 16 <= d {
            // SAFETY: c + 16 <= d and every src_ptr / weight / bias / out has >= d elements.
            unsafe {
                let mut o0 = _mm256_loadu_ps(bias.as_ptr().add(c));
                let mut o1 = _mm256_loadu_ps(bias.as_ptr().add(c + 8));
                for (tap, &sp) in src_ptrs.iter().enumerate().take(kernel) {
                    let wp = weight.as_ptr().add(tap * d);
                    let p0 = _mm256_mul_ps(_mm256_loadu_ps(sp.add(c)), _mm256_loadu_ps(wp.add(c)));
                    let p1 = _mm256_mul_ps(
                        _mm256_loadu_ps(sp.add(c + 8)),
                        _mm256_loadu_ps(wp.add(c + 8)),
                    );
                    o0 = _mm256_add_ps(o0, p0);
                    o1 = _mm256_add_ps(o1, p1);
                }
                _mm256_storeu_ps(out.as_mut_ptr().add(c), o0);
                _mm256_storeu_ps(out.as_mut_ptr().add(c + 8), o1);
            }
            c += 16;
        }
        while c + 8 <= d {
            // SAFETY: c + 8 <= d.
            unsafe {
                let mut o0 = _mm256_loadu_ps(bias.as_ptr().add(c));
                for (tap, &sp) in src_ptrs.iter().enumerate().take(kernel) {
                    let wp = weight.as_ptr().add(tap * d);
                    let p0 = _mm256_mul_ps(_mm256_loadu_ps(sp.add(c)), _mm256_loadu_ps(wp.add(c)));
                    o0 = _mm256_add_ps(o0, p0);
                }
                _mm256_storeu_ps(out.as_mut_ptr().add(c), o0);
            }
            c += 8;
        }
        while c < d {
            let mut acc = bias[c];
            for (tap, &sp) in src_ptrs.iter().enumerate().take(kernel) {
                // SAFETY: c < d and bounds verified above.
                let sv = unsafe { *sp.add(c) };
                acc += sv * weight[tap * d + c];
            }
            out[c] = acc;
            c += 1;
        }
        return;
    }

    out.copy_from_slice(bias);
    let main = d - d % 8;
    for tap in 0..kernel {
        let pos = frame_idx + tap * dilation;
        let src = if pos < hist_len {
            &hist[pos * d..(pos + 1) * d]
        } else {
            let xi = pos - hist_len;
            &cur[xi * d..(xi + 1) * d]
        };
        let wt = &weight[tap * d..(tap + 1) * d];
        let mut c = 0;
        while c < main {
            // SAFETY: c + 8 <= d.
            unsafe {
                let sv = _mm256_loadu_ps(src.as_ptr().add(c));
                let wv = _mm256_loadu_ps(wt.as_ptr().add(c));
                let ov = _mm256_loadu_ps(out.as_ptr().add(c));
                _mm256_storeu_ps(
                    out.as_mut_ptr().add(c),
                    _mm256_add_ps(ov, _mm256_mul_ps(sv, wv)),
                );
            }
            c += 8;
        }
        for c in main..d {
            out[c] += src[c] * wt[c];
        }
    }
}

/// 16-wide AVX2 chunk-local bounded lookahead dilated depthwise Conv1d (strict unfused mul+add = 0-ULP!).
#[allow(clippy::too_many_arguments)]
pub(crate) fn depthwise_conv_dilated_lookahead_rows(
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
    // SAFETY: Caller verified `Isa::Avx2Fma.is_available()`.
    unsafe {
        dw_conv_dilated_lookahead_avx2(
            out, bias, hist, cur, weight, rows, kernel, dilation, lookahead, d,
        )
    }
}

#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx2")]
fn dw_conv_dilated_lookahead_avx2(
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
    assert_eq!(bias.len(), d);
    assert!(weight.len() >= kernel * d && out.len() >= rows * d && cur.len() >= rows * d);
    let total_pad = (kernel - 1) * dilation;
    let la = lookahead.min(total_pad);
    let pad_l = total_pad - la;
    assert_eq!(hist.len(), pad_l * d);
    if kernel <= 16 {
        let mut src_ptrs = [std::ptr::null::<f32>(); 16];
        let mut w_ptrs = [std::ptr::null::<f32>(); 16];
        for i in 0..rows {
            let mut n_active = 0usize;
            for tap in 0..kernel {
                let pos = i + tap * dilation;
                if pos < pad_l {
                    src_ptrs[n_active] = unsafe { hist.as_ptr().add(pos * d) };
                    w_ptrs[n_active] = unsafe { weight.as_ptr().add(tap * d) };
                    n_active += 1;
                } else {
                    let xi = pos - pad_l;
                    if xi < rows {
                        src_ptrs[n_active] = unsafe { cur.as_ptr().add(xi * d) };
                        w_ptrs[n_active] = unsafe { weight.as_ptr().add(tap * d) };
                        n_active += 1;
                    }
                }
            }
            let op = unsafe { out.as_mut_ptr().add(i * d) };
            let bp = bias.as_ptr();
            let mut c = 0usize;
            while c + 16 <= d {
                unsafe {
                    let mut o0 = _mm256_loadu_ps(bp.add(c));
                    let mut o1 = _mm256_loadu_ps(bp.add(c + 8));
                    for t in 0..n_active {
                        let sp = src_ptrs[t];
                        let wp = w_ptrs[t];
                        let p0 =
                            _mm256_mul_ps(_mm256_loadu_ps(sp.add(c)), _mm256_loadu_ps(wp.add(c)));
                        let p1 = _mm256_mul_ps(
                            _mm256_loadu_ps(sp.add(c + 8)),
                            _mm256_loadu_ps(wp.add(c + 8)),
                        );
                        o0 = _mm256_add_ps(o0, p0);
                        o1 = _mm256_add_ps(o1, p1);
                    }
                    _mm256_storeu_ps(op.add(c), o0);
                    _mm256_storeu_ps(op.add(c + 8), o1);
                }
                c += 16;
            }
            while c + 8 <= d {
                unsafe {
                    let mut o0 = _mm256_loadu_ps(bp.add(c));
                    for t in 0..n_active {
                        let sp = src_ptrs[t];
                        let wp = w_ptrs[t];
                        let p0 =
                            _mm256_mul_ps(_mm256_loadu_ps(sp.add(c)), _mm256_loadu_ps(wp.add(c)));
                        o0 = _mm256_add_ps(o0, p0);
                    }
                    _mm256_storeu_ps(op.add(c), o0);
                }
                c += 8;
            }
            while c < d {
                let mut acc = bias[c];
                for t in 0..n_active {
                    acc += unsafe { *src_ptrs[t].add(c) * *w_ptrs[t].add(c) };
                }
                unsafe { *op.add(c) = acc };
                c += 1;
            }
        }
        return;
    }
    scalar::depthwise_conv_dilated_lookahead_rows(
        out, bias, hist, cur, weight, rows, kernel, dilation, lookahead, d,
    );
}
