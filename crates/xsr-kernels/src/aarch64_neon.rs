//! ARM64 NEON + DotProd (`sdot`) kernels: 0-ULP bit-identical to `scalar` and `x86_avx2`!
//!
//! - Uses stable inline-asm `sdot` (`4x16` INT8 micro-tile) when `dotprod` is available
//!   (Apple M1/M2/M3/M4, Neoverse N1/V1/V2, Cortex-A76+), with exact fallback otherwise.
//! - Uses identical 8-lane reduction tree `((l0+l4)+(l2+l6))+((l1+l5)+(l3+l7))`, identical FMA
//!   order, and identical `exp_approx` polynomial so end-to-end TTS PCM16 WAVs are 100% SHA-256
//!   byte-identical between x86-64 AVX2 and Apple Silicon ARM64 NEON.

use std::arch::aarch64::*;
use std::arch::asm;

use crate::quant::{PackedF32, PackedI8, NR};
use crate::scalar;

const MR8: usize = 6;

#[inline]
#[target_feature(enable = "neon,dotprod")]
fn sdot_s32(mut acc: int32x4_t, a: int8x16_t, b: int8x16_t) -> int32x4_t {
    // SAFETY: Caller verified `dotprod`; pure register instruction with no memory access.
    unsafe {
        asm!(
            "sdot {acc:v}.4s, {a:v}.16b, {b:v}.16b",
            acc = inout(vreg) acc,
            a = in(vreg) a,
            b = in(vreg) b,
            options(pure, nomem, nostack),
        );
    }
    acc
}

#[inline]
#[target_feature(enable = "neon,dotprod")]
fn sdot_lane_s32<const LANE: i32>(mut acc: int32x4_t, w: int8x16_t, a: int8x16_t) -> int32x4_t {
    // SAFETY: Caller verified `dotprod`; ARM64 indexed `sdot` requires `a` in v0..v15 (`vreg_low16`).
    unsafe {
        match LANE {
            0 => asm!(
                "sdot {acc:v}.4s, {w:v}.16b, {a:v}.4b[0]",
                acc = inout(vreg) acc,
                w = in(vreg) w,
                a = in(vreg_low16) a,
                options(pure, nomem, nostack),
            ),
            1 => asm!(
                "sdot {acc:v}.4s, {w:v}.16b, {a:v}.4b[1]",
                acc = inout(vreg) acc,
                w = in(vreg) w,
                a = in(vreg_low16) a,
                options(pure, nomem, nostack),
            ),
            2 => asm!(
                "sdot {acc:v}.4s, {w:v}.16b, {a:v}.4b[2]",
                acc = inout(vreg) acc,
                w = in(vreg) w,
                a = in(vreg_low16) a,
                options(pure, nomem, nostack),
            ),
            _ => asm!(
                "sdot {acc:v}.4s, {w:v}.16b, {a:v}.4b[3]",
                acc = inout(vreg) acc,
                w = in(vreg) w,
                a = in(vreg_low16) a,
                options(pure, nomem, nostack),
            ),
        }
    }
    acc
}

pub(crate) fn quantize_row(x: &[f32], out: &mut [i8], qmax: f32) -> (f32, f32) {
    // SAFETY: NEON is mandatory on aarch64.
    unsafe { quantize_row_neon(x, out, qmax) }
}

pub(crate) fn layer_norm_quantize_row(
    x: &[f32],
    g: Option<&[f32]>,
    b: Option<&[f32]>,
    row_tmp: &mut [f32],
    out_q: &mut [i8],
    qmax: f32,
) -> (f32, f32) {
    // SAFETY: NEON is mandatory on aarch64.
    unsafe { layer_norm_quantize_row_neon(x, g, b, row_tmp, out_q, qmax) }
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
    // SAFETY: NEON is mandatory on aarch64.
    unsafe { add_layer_norm_quantize_row_neon(x, y_add, alpha, g, b, row_tmp, out_q, qmax) }
}

pub(crate) fn layer_norm_silu_quantize_row(
    x: &[f32],
    g: Option<&[f32]>,
    b: Option<&[f32]>,
    row_tmp: &mut [f32],
    out_q: &mut [i8],
    qmax: f32,
) -> (f32, f32) {
    // SAFETY: NEON is mandatory on aarch64.
    unsafe { layer_norm_silu_quantize_row_neon(x, g, b, row_tmp, out_q, qmax) }
}

pub(crate) fn silu_quantize_row(x: &mut [f32], out_q: &mut [i8], qmax: f32) -> (f32, f32) {
    // SAFETY: NEON is mandatory on aarch64.
    unsafe { silu_quantize_row_neon(x, out_q, qmax) }
}

pub(crate) fn relu2_quantize_row(x: &mut [f32], out_q: &mut [i8], qmax: f32) -> (f32, f32) {
    // SAFETY: NEON is mandatory on aarch64.
    unsafe { relu2_quantize_row_neon(x, out_q, qmax) }
}

#[inline]
#[target_feature(enable = "neon")]
unsafe fn quantize_from_range_neon(
    x: &[f32],
    out: &mut [i8],
    lo: float32x4_t,
    hi: float32x4_t,
    bad: float32x4_t,
    tail_lo: f32,
    tail_hi: f32,
    tail_has_nan: bool,
    qmax: f32,
) -> (f32, f32) {
    let mut b4 = [0.0f32; 4];
    // SAFETY: 4-element stack buffer.
    unsafe { vst1q_f32(b4.as_mut_ptr(), bad) };
    if tail_has_nan || b4.iter().any(|v| v.is_nan()) {
        return scalar::finish_row(x, out, f32::NAN, f32::NAN, qmax);
    }
    let (mut l4, mut h4) = ([0.0f32; 4], [0.0f32; 4]);
    // SAFETY: 4-element stack buffers.
    unsafe {
        vst1q_f32(l4.as_mut_ptr(), lo);
        vst1q_f32(h4.as_mut_ptr(), hi);
    }
    let lo_s = l4.iter().fold(tail_lo, |a, &v| a.min(v));
    let hi_s = h4.iter().fold(tail_hi, |a, &v| a.max(v));
    let Some((c, scale, inv)) = scalar::row_params(lo_s, hi_s, qmax) else {
        return scalar::finish_row(x, out, lo_s, hi_s, qmax);
    };
    let qm = qmax as i32;
    let n = x.len();
    let main16 = n - n % 16;
    let (cv, iv) = (vdupq_n_f32(c), vdupq_n_f32(inv));
    let (qmv, nqmv) = (vdupq_n_s32(qm), vdupq_n_s32(-qm));
    let xp = x.as_ptr();
    let op = out.as_mut_ptr();
    let mut i = 0;
    while i < main16 {
        // SAFETY: i + 16 <= n.
        unsafe {
            let a0 = vqmovn_s32(q4_neon_ptr(xp.add(i), cv, iv, qmv, nqmv));
            let a1 = vqmovn_s32(q4_neon_ptr(xp.add(i + 4), cv, iv, qmv, nqmv));
            let a2 = vqmovn_s32(q4_neon_ptr(xp.add(i + 8), cv, iv, qmv, nqmv));
            let a3 = vqmovn_s32(q4_neon_ptr(xp.add(i + 12), cv, iv, qmv, nqmv));
            let lo8 = vqmovn_s16(vcombine_s16(a0, a1));
            let hi8 = vqmovn_s16(vcombine_s16(a2, a3));
            vst1q_s8(op.add(i), vcombine_s8(lo8, hi8));
        }
        i += 16;
    }
    for (o, &v) in out[main16..].iter_mut().zip(&x[main16..]) {
        *o = ((v - c) * inv).round_ties_even().clamp(-qmax, qmax) as i8;
    }
    (scale, c)
}

#[target_feature(enable = "neon")]
fn layer_norm_quantize_row_neon(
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
    let (mut s0, mut s1) = (vdupq_n_f32(0.0), vdupq_n_f32(0.0));
    for i in (0..d).step_by(8) {
        // SAFETY: i + 8 <= d.
        unsafe {
            s0 = vaddq_f32(s0, vld1q_f32(xp.add(i)));
            s1 = vaddq_f32(s1, vld1q_f32(xp.add(i + 4)));
        }
    }
    let mean = hsum8(s0, s1) / (d as f32);
    let mv = vdupq_n_f32(mean);
    let (mut q0, mut q1) = (vdupq_n_f32(0.0), vdupq_n_f32(0.0));
    for i in (0..d).step_by(8) {
        // SAFETY: i + 8 <= d.
        unsafe {
            let c0 = vsubq_f32(vld1q_f32(xp.add(i)), mv);
            let c1 = vsubq_f32(vld1q_f32(xp.add(i + 4)), mv);
            q0 = vfmaq_f32(q0, c0, c0);
            q1 = vfmaq_f32(q1, c1, c1);
        }
    }
    let inv = vdupq_n_f32(1.0 / (hsum8(q0, q1) / (d as f32) + 1e-5).sqrt());
    let zero = vdupq_n_f32(0.0);
    let (mut lo0, mut lo1) = (vdupq_n_f32(f32::INFINITY), vdupq_n_f32(f32::INFINITY));
    let (mut hi0, mut hi1) = (
        vdupq_n_f32(f32::NEG_INFINITY),
        vdupq_n_f32(f32::NEG_INFINITY),
    );
    let (mut bad0, mut bad1) = (vdupq_n_f32(0.0), vdupq_n_f32(0.0));
    let tp = row_tmp.as_mut_ptr();
    match (g, b) {
        (Some(gv), Some(bv)) => {
            let gp = gv.as_ptr();
            let bp = bv.as_ptr();
            for i in (0..d).step_by(8) {
                // SAFETY: i + 8 <= d.
                unsafe {
                    let c0 = vsubq_f32(vld1q_f32(xp.add(i)), mv);
                    let c1 = vsubq_f32(vld1q_f32(xp.add(i + 4)), mv);
                    let y0 = vfmaq_f32(
                        vld1q_f32(bp.add(i)),
                        vmulq_f32(c0, inv),
                        vld1q_f32(gp.add(i)),
                    );
                    let y1 = vfmaq_f32(
                        vld1q_f32(bp.add(i + 4)),
                        vmulq_f32(c1, inv),
                        vld1q_f32(gp.add(i + 4)),
                    );
                    vst1q_f32(tp.add(i), y0);
                    vst1q_f32(tp.add(i + 4), y1);
                    lo0 = vminq_f32(lo0, y0);
                    lo1 = vminq_f32(lo1, y1);
                    hi0 = vmaxq_f32(hi0, y0);
                    hi1 = vmaxq_f32(hi1, y1);
                    bad0 = vaddq_f32(bad0, vmulq_f32(y0, zero));
                    bad1 = vaddq_f32(bad1, vmulq_f32(y1, zero));
                }
            }
        }
        _ => {
            for i in (0..d).step_by(8) {
                // SAFETY: i + 8 <= d.
                unsafe {
                    let c0 = vsubq_f32(vld1q_f32(xp.add(i)), mv);
                    let c1 = vsubq_f32(vld1q_f32(xp.add(i + 4)), mv);
                    let y0 = vmulq_f32(c0, inv);
                    let y1 = vmulq_f32(c1, inv);
                    vst1q_f32(tp.add(i), y0);
                    vst1q_f32(tp.add(i + 4), y1);
                    lo0 = vminq_f32(lo0, y0);
                    lo1 = vminq_f32(lo1, y1);
                    hi0 = vmaxq_f32(hi0, y0);
                    hi1 = vmaxq_f32(hi1, y1);
                    bad0 = vaddq_f32(bad0, vmulq_f32(y0, zero));
                    bad1 = vaddq_f32(bad1, vmulq_f32(y1, zero));
                }
            }
        }
    }
    unsafe {
        quantize_from_range_neon(
            row_tmp,
            out_q,
            vminq_f32(lo0, lo1),
            vmaxq_f32(hi0, hi1),
            vaddq_f32(bad0, bad1),
            f32::INFINITY,
            f32::NEG_INFINITY,
            false,
            qmax,
        )
    }
}

#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "neon")]
fn add_layer_norm_quantize_row_neon(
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
    let av = vdupq_n_f32(alpha);
    let (mut s0, mut s1) = (vdupq_n_f32(0.0), vdupq_n_f32(0.0));
    for i in (0..d).step_by(8) {
        // SAFETY: i + 8 <= d. Fuses `x += alpha * y` directly into the LayerNorm mean pass!
        unsafe {
            let x0 = vfmaq_f32(vld1q_f32(xp.add(i)), vld1q_f32(yp.add(i)), av);
            let x1 = vfmaq_f32(vld1q_f32(xp.add(i + 4)), vld1q_f32(yp.add(i + 4)), av);
            vst1q_f32(xp.add(i), x0);
            vst1q_f32(xp.add(i + 4), x1);
            s0 = vaddq_f32(s0, x0);
            s1 = vaddq_f32(s1, x1);
        }
    }
    let mean = hsum8(s0, s1) / (d as f32);
    let mv = vdupq_n_f32(mean);
    let (mut q0, mut q1) = (vdupq_n_f32(0.0), vdupq_n_f32(0.0));
    for i in (0..d).step_by(8) {
        // SAFETY: i + 8 <= d.
        unsafe {
            let c0 = vsubq_f32(vld1q_f32(xp.add(i)), mv);
            let c1 = vsubq_f32(vld1q_f32(xp.add(i + 4)), mv);
            q0 = vfmaq_f32(q0, c0, c0);
            q1 = vfmaq_f32(q1, c1, c1);
        }
    }
    let inv = vdupq_n_f32(1.0 / (hsum8(q0, q1) / (d as f32) + 1e-5).sqrt());
    let zero = vdupq_n_f32(0.0);
    let (mut lo0, mut lo1) = (vdupq_n_f32(f32::INFINITY), vdupq_n_f32(f32::INFINITY));
    let (mut hi0, mut hi1) = (
        vdupq_n_f32(f32::NEG_INFINITY),
        vdupq_n_f32(f32::NEG_INFINITY),
    );
    let mut bad = vdupq_n_f32(0.0);
    let tp = row_tmp.as_mut_ptr();
    match (g, b) {
        (Some(gv), Some(bv)) => {
            let gp = gv.as_ptr();
            let bp = bv.as_ptr();
            for i in (0..d).step_by(8) {
                // SAFETY: i + 8 <= d.
                unsafe {
                    let c0 = vsubq_f32(vld1q_f32(xp.add(i)), mv);
                    let c1 = vsubq_f32(vld1q_f32(xp.add(i + 4)), mv);
                    let y0 = vfmaq_f32(
                        vld1q_f32(bp.add(i)),
                        vmulq_f32(c0, inv),
                        vld1q_f32(gp.add(i)),
                    );
                    let y1 = vfmaq_f32(
                        vld1q_f32(bp.add(i + 4)),
                        vmulq_f32(c1, inv),
                        vld1q_f32(gp.add(i + 4)),
                    );
                    vst1q_f32(tp.add(i), y0);
                    vst1q_f32(tp.add(i + 4), y1);
                    lo0 = vminq_f32(lo0, y0);
                    lo1 = vminq_f32(lo1, y1);
                    hi0 = vmaxq_f32(hi0, y0);
                    hi1 = vmaxq_f32(hi1, y1);
                    bad = vaddq_f32(bad, vmulq_f32(vaddq_f32(y0, y1), zero));
                }
            }
        }
        _ => {
            for i in (0..d).step_by(8) {
                // SAFETY: i + 8 <= d.
                unsafe {
                    let c0 = vsubq_f32(vld1q_f32(xp.add(i)), mv);
                    let c1 = vsubq_f32(vld1q_f32(xp.add(i + 4)), mv);
                    let y0 = vmulq_f32(c0, inv);
                    let y1 = vmulq_f32(c1, inv);
                    vst1q_f32(tp.add(i), y0);
                    vst1q_f32(tp.add(i + 4), y1);
                    lo0 = vminq_f32(lo0, y0);
                    lo1 = vminq_f32(lo1, y1);
                    hi0 = vmaxq_f32(hi0, y0);
                    hi1 = vmaxq_f32(hi1, y1);
                    bad = vaddq_f32(bad, vmulq_f32(vaddq_f32(y0, y1), zero));
                }
            }
        }
    }
    unsafe {
        quantize_from_range_neon(
            row_tmp,
            out_q,
            vminq_f32(lo0, lo1),
            vmaxq_f32(hi0, hi1),
            bad,
            f32::INFINITY,
            f32::NEG_INFINITY,
            false,
            qmax,
        )
    }
}

#[target_feature(enable = "neon")]
fn layer_norm_silu_quantize_row_neon(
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
    let (mut s0, mut s1) = (vdupq_n_f32(0.0), vdupq_n_f32(0.0));
    for i in (0..d).step_by(8) {
        // SAFETY: i + 8 <= d.
        unsafe {
            s0 = vaddq_f32(s0, vld1q_f32(xp.add(i)));
            s1 = vaddq_f32(s1, vld1q_f32(xp.add(i + 4)));
        }
    }
    let mean = hsum8(s0, s1) / (d as f32);
    let mv = vdupq_n_f32(mean);
    let (mut q0, mut q1) = (vdupq_n_f32(0.0), vdupq_n_f32(0.0));
    for i in (0..d).step_by(8) {
        // SAFETY: i + 8 <= d.
        unsafe {
            let c0 = vsubq_f32(vld1q_f32(xp.add(i)), mv);
            let c1 = vsubq_f32(vld1q_f32(xp.add(i + 4)), mv);
            q0 = vfmaq_f32(q0, c0, c0);
            q1 = vfmaq_f32(q1, c1, c1);
        }
    }
    let inv = vdupq_n_f32(1.0 / (hsum8(q0, q1) / (d as f32) + 1e-5).sqrt());
    let one = vdupq_n_f32(1.0);
    let zero = vdupq_n_f32(0.0);
    let (mut lo0, mut lo1) = (vdupq_n_f32(f32::INFINITY), vdupq_n_f32(f32::INFINITY));
    let (mut hi0, mut hi1) = (
        vdupq_n_f32(f32::NEG_INFINITY),
        vdupq_n_f32(f32::NEG_INFINITY),
    );
    let (mut bad0, mut bad1) = (vdupq_n_f32(0.0), vdupq_n_f32(0.0));
    let tp = row_tmp.as_mut_ptr();
    for i in (0..d).step_by(8) {
        // SAFETY: i + 8 <= d.
        unsafe {
            let c0 = vsubq_f32(vld1q_f32(xp.add(i)), mv);
            let c1 = vsubq_f32(vld1q_f32(xp.add(i + 4)), mv);
            let (ln0, ln1) = match (g, b) {
                (Some(gv), Some(bv)) => (
                    vfmaq_f32(
                        vld1q_f32(bv.as_ptr().add(i)),
                        vmulq_f32(c0, inv),
                        vld1q_f32(gv.as_ptr().add(i)),
                    ),
                    vfmaq_f32(
                        vld1q_f32(bv.as_ptr().add(i + 4)),
                        vmulq_f32(c1, inv),
                        vld1q_f32(gv.as_ptr().add(i + 4)),
                    ),
                ),
                _ => (vmulq_f32(c0, inv), vmulq_f32(c1, inv)),
            };
            let y0 = vdivq_f32(ln0, vaddq_f32(one, exp4(vnegq_f32(ln0))));
            let y1 = vdivq_f32(ln1, vaddq_f32(one, exp4(vnegq_f32(ln1))));
            vst1q_f32(tp.add(i), y0);
            vst1q_f32(tp.add(i + 4), y1);
            lo0 = vminq_f32(lo0, y0);
            lo1 = vminq_f32(lo1, y1);
            hi0 = vmaxq_f32(hi0, y0);
            hi1 = vmaxq_f32(hi1, y1);
            bad0 = vaddq_f32(bad0, vmulq_f32(y0, zero));
            bad1 = vaddq_f32(bad1, vmulq_f32(y1, zero));
        }
    }
    unsafe {
        quantize_from_range_neon(
            row_tmp,
            out_q,
            vminq_f32(lo0, lo1),
            vmaxq_f32(hi0, hi1),
            vaddq_f32(bad0, bad1),
            f32::INFINITY,
            f32::NEG_INFINITY,
            false,
            qmax,
        )
    }
}

#[target_feature(enable = "neon")]
fn silu_quantize_row_neon(x: &mut [f32], out_q: &mut [i8], qmax: f32) -> (f32, f32) {
    assert_eq!(x.len(), out_q.len());
    let n = x.len();
    let one = vdupq_n_f32(1.0);
    let zero = vdupq_n_f32(0.0);
    let (mut lo0, mut lo1, mut lo2, mut lo3) = (
        vdupq_n_f32(f32::INFINITY),
        vdupq_n_f32(f32::INFINITY),
        vdupq_n_f32(f32::INFINITY),
        vdupq_n_f32(f32::INFINITY),
    );
    let (mut hi0, mut hi1, mut hi2, mut hi3) = (
        vdupq_n_f32(f32::NEG_INFINITY),
        vdupq_n_f32(f32::NEG_INFINITY),
        vdupq_n_f32(f32::NEG_INFINITY),
        vdupq_n_f32(f32::NEG_INFINITY),
    );
    let (mut bad0, mut bad1) = (vdupq_n_f32(0.0), vdupq_n_f32(0.0));
    let xp = x.as_mut_ptr();
    let main16 = n - n % 16;
    let main4 = n - n % 4;
    let mut i = 0;
    while i < main16 {
        // SAFETY: i + 16 <= n.
        unsafe {
            let v0 = vld1q_f32(xp.add(i));
            let v1 = vld1q_f32(xp.add(i + 4));
            let v2 = vld1q_f32(xp.add(i + 8));
            let v3 = vld1q_f32(xp.add(i + 12));
            let (e0, e1, e2, e3) =
                exp4_x4(vnegq_f32(v0), vnegq_f32(v1), vnegq_f32(v2), vnegq_f32(v3));
            let y0 = vdivq_f32(v0, vaddq_f32(one, e0));
            let y1 = vdivq_f32(v1, vaddq_f32(one, e1));
            let y2 = vdivq_f32(v2, vaddq_f32(one, e2));
            let y3 = vdivq_f32(v3, vaddq_f32(one, e3));
            vst1q_f32(xp.add(i), y0);
            vst1q_f32(xp.add(i + 4), y1);
            vst1q_f32(xp.add(i + 8), y2);
            vst1q_f32(xp.add(i + 12), y3);
            lo0 = vminq_f32(lo0, y0);
            lo1 = vminq_f32(lo1, y1);
            lo2 = vminq_f32(lo2, y2);
            lo3 = vminq_f32(lo3, y3);
            hi0 = vmaxq_f32(hi0, y0);
            hi1 = vmaxq_f32(hi1, y1);
            hi2 = vmaxq_f32(hi2, y2);
            hi3 = vmaxq_f32(hi3, y3);
            bad0 = vaddq_f32(bad0, vmulq_f32(vaddq_f32(y0, y1), zero));
            bad1 = vaddq_f32(bad1, vmulq_f32(vaddq_f32(y2, y3), zero));
        }
        i += 16;
    }
    let mut lo = vminq_f32(vminq_f32(lo0, lo1), vminq_f32(lo2, lo3));
    let mut hi = vmaxq_f32(vmaxq_f32(hi0, hi1), vmaxq_f32(hi2, hi3));
    let mut bad = vaddq_f32(bad0, bad1);
    while i < main4 {
        // SAFETY: i + 4 <= n.
        unsafe {
            let v = vld1q_f32(xp.add(i));
            let y = vdivq_f32(v, vaddq_f32(one, exp4(vnegq_f32(v))));
            vst1q_f32(xp.add(i), y);
            lo = vminq_f32(lo, y);
            hi = vmaxq_f32(hi, y);
            bad = vaddq_f32(bad, vmulq_f32(y, zero));
        }
        i += 4;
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
    unsafe { quantize_from_range_neon(x, out_q, lo, hi, bad, tl, th, tail_nan, qmax) }
}

#[target_feature(enable = "neon")]
fn relu2_quantize_row_neon(x: &mut [f32], out_q: &mut [i8], qmax: f32) -> (f32, f32) {
    assert_eq!(x.len(), out_q.len());
    let n = x.len();
    let zero = vdupq_n_f32(0.0);
    let (mut lo, mut hi) = (vdupq_n_f32(f32::INFINITY), vdupq_n_f32(f32::NEG_INFINITY));
    let mut bad = vdupq_n_f32(0.0);
    let xp = x.as_mut_ptr();
    let main4 = n - n % 4;
    let mut i = 0;
    while i < main4 {
        // SAFETY: i + 4 <= n.
        unsafe {
            let v = vld1q_f32(xp.add(i));
            let r = vmaxq_f32(v, zero);
            let y = vmulq_f32(r, r);
            vst1q_f32(xp.add(i), y);
            lo = vminq_f32(lo, y);
            hi = vmaxq_f32(hi, y);
            bad = vaddq_f32(bad, vmulq_f32(y, zero));
        }
        i += 4;
    }
    let (mut tl, mut th) = (f32::INFINITY, f32::NEG_INFINITY);
    let mut tail_nan = false;
    for v in &mut x[main4..] {
        let r = v.max(0.0);
        let y = r * r;
        *v = y;
        if y.is_nan() {
            tail_nan = true;
        }
        tl = tl.min(y);
        th = th.max(y);
    }
    unsafe { quantize_from_range_neon(x, out_q, lo, hi, bad, tl, th, tail_nan, qmax) }
}

#[inline]
#[target_feature(enable = "neon")]
unsafe fn q4_neon_ptr(
    xp: *const f32,
    cv: float32x4_t,
    iv: float32x4_t,
    qm: int32x4_t,
    nqm: int32x4_t,
) -> int32x4_t {
    // SAFETY: caller guarantees `xp..xp+4` is valid to read.
    let v = unsafe { vld1q_f32(xp) };
    let r = vcvtnq_s32_f32(vmulq_f32(vsubq_f32(v, cv), iv));
    vminq_s32(vmaxq_s32(r, nqm), qm)
}

#[target_feature(enable = "neon")]
fn quantize_row_neon(x: &[f32], out: &mut [i8], qmax: f32) -> (f32, f32) {
    let qm = qmax as i32;
    assert_eq!(x.len(), out.len());
    let n = x.len();
    let xp = x.as_ptr();
    let main16 = n - n % 16;
    let main4 = n - n % 4;
    let (mut lo0, mut lo1, mut lo2, mut lo3) = (
        vdupq_n_f32(f32::INFINITY),
        vdupq_n_f32(f32::INFINITY),
        vdupq_n_f32(f32::INFINITY),
        vdupq_n_f32(f32::INFINITY),
    );
    let (mut hi0, mut hi1, mut hi2, mut hi3) = (
        vdupq_n_f32(f32::NEG_INFINITY),
        vdupq_n_f32(f32::NEG_INFINITY),
        vdupq_n_f32(f32::NEG_INFINITY),
        vdupq_n_f32(f32::NEG_INFINITY),
    );
    let (mut bad0, mut bad1) = (vdupq_n_f32(0.0), vdupq_n_f32(0.0));
    let zero = vdupq_n_f32(0.0);
    let mut i = 0;
    while i < main16 {
        // SAFETY: i + 16 <= n.
        unsafe {
            let v0 = vld1q_f32(xp.add(i));
            let v1 = vld1q_f32(xp.add(i + 4));
            let v2 = vld1q_f32(xp.add(i + 8));
            let v3 = vld1q_f32(xp.add(i + 12));
            lo0 = vminq_f32(lo0, v0);
            lo1 = vminq_f32(lo1, v1);
            lo2 = vminq_f32(lo2, v2);
            lo3 = vminq_f32(lo3, v3);
            hi0 = vmaxq_f32(hi0, v0);
            hi1 = vmaxq_f32(hi1, v1);
            hi2 = vmaxq_f32(hi2, v2);
            hi3 = vmaxq_f32(hi3, v3);
            bad0 = vaddq_f32(bad0, vmulq_f32(vaddq_f32(v0, v1), zero));
            bad1 = vaddq_f32(bad1, vmulq_f32(vaddq_f32(v2, v3), zero));
        }
        i += 16;
    }
    let mut lo = vminq_f32(vminq_f32(lo0, lo1), vminq_f32(lo2, lo3));
    let mut hi = vmaxq_f32(vmaxq_f32(hi0, hi1), vmaxq_f32(hi2, hi3));
    let mut bad = vaddq_f32(bad0, bad1);
    while i < main4 {
        // SAFETY: i + 4 <= n.
        let v = unsafe { vld1q_f32(xp.add(i)) };
        lo = vminq_f32(lo, v);
        hi = vmaxq_f32(hi, v);
        bad = vaddq_f32(bad, vmulq_f32(v, zero));
        i += 4;
    }
    let mut b4 = [0.0f32; 4];
    // SAFETY: 4-element stack buffer.
    unsafe { vst1q_f32(b4.as_mut_ptr(), bad) };
    if b4.iter().any(|v| v.is_nan()) {
        return scalar::finish_row(x, out, f32::NAN, f32::NAN, qmax);
    }
    let (mut l4, mut h4) = ([0.0f32; 4], [0.0f32; 4]);
    // SAFETY: 4-element stack buffers.
    unsafe {
        vst1q_f32(l4.as_mut_ptr(), lo);
        vst1q_f32(h4.as_mut_ptr(), hi);
    }
    let (tl, th) = scalar::row_range(&x[main4..]);
    let lo_s = l4.iter().fold(tl, |a, &v| a.min(v));
    let hi_s = h4.iter().fold(th, |a, &v| a.max(v));
    let Some((c, scale, inv)) = scalar::row_params(lo_s, hi_s, qmax) else {
        return scalar::finish_row(x, out, lo_s, hi_s, qmax);
    };
    let (cv, iv) = (vdupq_n_f32(c), vdupq_n_f32(inv));
    let (qmv, nqmv) = (vdupq_n_s32(qm), vdupq_n_s32(-qm));
    let op = out.as_mut_ptr();
    let mut i = 0;
    while i < main16 {
        // SAFETY: i + 16 <= n.
        unsafe {
            let a0 = vqmovn_s32(q4_neon_ptr(xp.add(i), cv, iv, qmv, nqmv));
            let a1 = vqmovn_s32(q4_neon_ptr(xp.add(i + 4), cv, iv, qmv, nqmv));
            let a2 = vqmovn_s32(q4_neon_ptr(xp.add(i + 8), cv, iv, qmv, nqmv));
            let a3 = vqmovn_s32(q4_neon_ptr(xp.add(i + 12), cv, iv, qmv, nqmv));
            let lo8 = vqmovn_s16(vcombine_s16(a0, a1));
            let hi8 = vqmovn_s16(vcombine_s16(a2, a3));
            vst1q_s8(op.add(i), vcombine_s8(lo8, hi8));
        }
        i += 16;
    }
    for (o, &v) in out[main16..].iter_mut().zip(&x[main16..]) {
        *o = ((v - c) * inv).round_ties_even().clamp(-qmax, qmax) as i8;
    }
    (scale, c)
}

#[inline]
#[target_feature(enable = "neon,i8mm")]
fn smmla_s32(mut acc: int32x4_t, a: int8x16_t, b: int8x16_t) -> int32x4_t {
    // SAFETY: Caller verified `i8mm`; pure register instruction with no memory access.
    // Computes 2x2 int32 matrix product of a (2x8 i8) and b^T (2x8 i8):
    //   acc[0] += dot(a[0..8],  b[0..8]),   acc[1] += dot(a[0..8],  b[8..16])
    //   acc[2] += dot(a[8..16], b[0..8]),   acc[3] += dot(a[8..16], b[8..16])
    unsafe {
        asm!(
            "smmla {acc:v}.4s, {a:v}.16b, {b:v}.16b",
            acc = inout(vreg) acc,
            a = in(vreg) a,
            b = in(vreg) b,
            options(pure, nomem, nostack),
        );
    }
    acc
}

pub(crate) fn gemm_i8(
    w: &PackedI8,
    a: &[i8],
    sa: &[f32],
    ca: &[f32],
    rows: usize,
    out: &mut [f32],
) {
    if rows >= 2 && !w.data_i8mm.is_empty() && std::arch::is_aarch64_feature_detected!("i8mm") {
        // SAFETY: `i8mm` detected at runtime and `data_i8mm` populated.
        unsafe { gemm_i8_i8mm(w, a, sa, ca, rows, out) };
    } else if std::arch::is_aarch64_feature_detected!("dotprod") {
        // SAFETY: `dotprod` detected at runtime.
        unsafe { gemm_i8_dotprod(w, a, sa, ca, rows, out) };
    } else {
        scalar::gemm_i8(w, a, sa, ca, rows, out);
    }
}

#[target_feature(enable = "neon,dotprod,i8mm")]
fn gemm_i8_i8mm(w: &PackedI8, a: &[i8], sa: &[f32], ca: &[f32], rows: usize, out: &mut [f32]) {
    let (n, kp, kp8) = (w.n, w.kp, w.kp8);
    assert!(rows > 0 && a.len() >= rows * kp && out.len() >= rows * n);
    for p in 0..w.panels() {
        let panel8 = w.panel_i8mm(p);
        let sw = &w.scale[p * NR..(p + 1) * NR];
        let ws = &w.wsum[p * NR..(p + 1) * NR];
        let bias = &w.bias[p * NR..(p + 1) * NR];
        let ncols = NR.min(n - p * NR);
        let mut r = 0usize;
        while r + 2 <= rows {
            let rem = rows - r;
            // 6-row SMMLA tile (3 row-pairs x 8 col-pairs = 24 acc + 3 a + 4 w = 31 regs, 0 spills!)
            // when rem >= 12 or rem == 6 or rem == 7; balanced 4-row SMMLA tile for rem == 8..11 or 4..5.
            let m = if rem >= 12 || rem == 6 || rem == 7 {
                6
            } else if rem >= 4 {
                4
            } else {
                2
            };
            let ar = &a[r * kp..(r + m) * kp];
            let sr = &sa[r..r + m];
            let cr = &ca[r..r + m];
            let os = &mut out[r * n + p * NR..];
            match m {
                6 => tile_i8_i8mm::<3, 6>(ar, kp, kp8, panel8, sw, ws, bias, sr, cr, os, n, ncols),
                4 => tile_i8_i8mm::<2, 4>(ar, kp, kp8, panel8, sw, ws, bias, sr, cr, os, n, ncols),
                _ => tile_i8_i8mm::<1, 2>(ar, kp, kp8, panel8, sw, ws, bias, sr, cr, os, n, ncols),
            }
            r += m;
        }
        if r < rows {
            let panel4 = w.panel(p);
            let ar = &a[r * kp..(r + 1) * kp];
            let sr = &sa[r..r + 1];
            let cr = &ca[r..r + 1];
            let os = &mut out[r * n + p * NR..];
            tile_i8_dotprod::<1>(ar, kp, panel4, sw, ws, bias, sr, cr, os, n, ncols);
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "neon,i8mm")]
fn tile_i8_i8mm<const MP: usize, const M: usize>(
    a: &[i8],
    kp: usize,
    kp8: usize,
    panel8: &[i8],
    sw: &[f32],
    wsum: &[f32],
    bias: &[f32],
    sa: &[f32],
    ca: &[f32],
    out: &mut [f32],
    ldo: usize,
    ncols: usize,
) {
    debug_assert_eq!(2 * MP, M);
    assert!(kp % 4 == 0 && a.len() >= M * kp && panel8.len() >= kp8 * NR);
    assert!(sw.len() >= NR && wsum.len() >= NR && bias.len() >= NR && ncols <= NR);
    // 8 col-pairs (16 cols) per row-pair -> MP * 8 int32x4_t accumulators (24 regs for MP=3!).
    let mut acc = [[vdupq_n_s32(0); 8]; MP];
    let ap = a.as_ptr();
    let wp = panel8.as_ptr();
    let full_g8 = kp / 8;
    for g8 in 0..full_g8 {
        let mut av = [vdupq_n_s8(0); MP];
        for (mp, slot) in av.iter_mut().enumerate() {
            // SAFETY: (2*mp + 1) * kp + 8*g8 + 8 <= M * kp <= a.len().
            *slot = unsafe {
                let lo = vld1_s8(ap.add((2 * mp) * kp + 8 * g8));
                let hi = vld1_s8(ap.add((2 * mp + 1) * kp + 8 * g8));
                vcombine_s8(lo, hi)
            };
        }
        // SAFETY: g8 * 128 + 128 <= kp8 * 16 <= panel8.len().
        let base = unsafe { wp.add(g8 * 128) };
        let (w0, w1, w2, w3) = unsafe {
            (
                vld1q_s8(base),
                vld1q_s8(base.add(16)),
                vld1q_s8(base.add(32)),
                vld1q_s8(base.add(48)),
            )
        };
        for mp in 0..MP {
            let am = av[mp];
            acc[mp][0] = smmla_s32(acc[mp][0], am, w0);
            acc[mp][1] = smmla_s32(acc[mp][1], am, w1);
            acc[mp][2] = smmla_s32(acc[mp][2], am, w2);
            acc[mp][3] = smmla_s32(acc[mp][3], am, w3);
        }
        let (w4, w5, w6, w7) = unsafe {
            (
                vld1q_s8(base.add(64)),
                vld1q_s8(base.add(80)),
                vld1q_s8(base.add(96)),
                vld1q_s8(base.add(112)),
            )
        };
        for mp in 0..MP {
            let am = av[mp];
            acc[mp][4] = smmla_s32(acc[mp][4], am, w4);
            acc[mp][5] = smmla_s32(acc[mp][5], am, w5);
            acc[mp][6] = smmla_s32(acc[mp][6], am, w6);
            acc[mp][7] = smmla_s32(acc[mp][7], am, w7);
        }
    }
    if kp % 8 != 0 {
        // Final 4-byte K tail (weights bytes 4..8 and 12..16 are pre-zeroed in `panel8`).
        let tail_off = full_g8 * 8;
        let base = unsafe { wp.add(full_g8 * 128) };
        let mut av = [vdupq_n_s8(0); MP];
        for (mp, slot) in av.iter_mut().enumerate() {
            // SAFETY: (2*mp + 1) * kp + tail_off + 4 <= M * kp <= a.len().
            *slot = unsafe {
                let lo = u64::from(std::ptr::read_unaligned(
                    ap.add((2 * mp) * kp + tail_off).cast::<u32>(),
                ));
                let hi = u64::from(std::ptr::read_unaligned(
                    ap.add((2 * mp + 1) * kp + tail_off).cast::<u32>(),
                ));
                vreinterpretq_s8_u64(vcombine_u64(vcreate_u64(lo), vcreate_u64(hi)))
            };
        }
        let (w0, w1, w2, w3) = unsafe {
            (
                vld1q_s8(base),
                vld1q_s8(base.add(16)),
                vld1q_s8(base.add(32)),
                vld1q_s8(base.add(48)),
            )
        };
        for mp in 0..MP {
            let am = av[mp];
            acc[mp][0] = smmla_s32(acc[mp][0], am, w0);
            acc[mp][1] = smmla_s32(acc[mp][1], am, w1);
            acc[mp][2] = smmla_s32(acc[mp][2], am, w2);
            acc[mp][3] = smmla_s32(acc[mp][3], am, w3);
        }
        let (w4, w5, w6, w7) = unsafe {
            (
                vld1q_s8(base.add(64)),
                vld1q_s8(base.add(80)),
                vld1q_s8(base.add(96)),
                vld1q_s8(base.add(112)),
            )
        };
        for mp in 0..MP {
            let am = av[mp];
            acc[mp][4] = smmla_s32(acc[mp][4], am, w4);
            acc[mp][5] = smmla_s32(acc[mp][5], am, w5);
            acc[mp][6] = smmla_s32(acc[mp][6], am, w6);
            acc[mp][7] = smmla_s32(acc[mp][7], am, w7);
        }
    }
    // Unswizzle 2x2 int32 blocks into standard row-major 4x4 int32x4_t via single-cycle uzp1/uzp2!
    let mut rows_acc = [[vdupq_n_s32(0); 4]; M];
    for mp in 0..MP {
        let c = &acc[mp];
        for q in 0..4 {
            let a64 = vreinterpretq_s64_s32(c[2 * q]);
            let b64 = vreinterpretq_s64_s32(c[2 * q + 1]);
            rows_acc[2 * mp][q] = vreinterpretq_s32_s64(vuzp1q_s64(a64, b64));
            rows_acc[2 * mp + 1][q] = vreinterpretq_s32_s64(vuzp2q_s64(a64, b64));
        }
    }
    store_i8_epilogue::<M>(&rows_acc, sw, wsum, bias, sa, ca, out, ldo, ncols);
}

#[target_feature(enable = "neon,dotprod")]
fn gemm_i8_dotprod(w: &PackedI8, a: &[i8], sa: &[f32], ca: &[f32], rows: usize, out: &mut [f32]) {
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
            // Use 6-row tiles when rem >= 12 or rem == 6 (25-31% lower weight bandwidth on M3!),
            // and balanced 4-row tiles for rem == 8 or rem == 4..5.
            let m = if rem >= 12 || rem == 6 {
                MR8
            } else {
                rem.min(4)
            };
            let ar = &a[r * kp..(r + m) * kp];
            let sr = &sa[r..r + m];
            let cr = &ca[r..r + m];
            let os = &mut out[r * n + p * NR..];
            match m {
                6 => tile_i8_dotprod_6(ar, kp, panel, sw, ws, bias, sr, cr, os, n, ncols),
                4 => tile_i8_dotprod::<4>(ar, kp, panel, sw, ws, bias, sr, cr, os, n, ncols),
                3 => tile_i8_dotprod::<3>(ar, kp, panel, sw, ws, bias, sr, cr, os, n, ncols),
                2 => tile_i8_dotprod::<2>(ar, kp, panel, sw, ws, bias, sr, cr, os, n, ncols),
                _ => tile_i8_dotprod::<1>(ar, kp, panel, sw, ws, bias, sr, cr, os, n, ncols),
            }
            r += m;
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "neon,dotprod")]
fn tile_i8_dotprod_6(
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
    assert!(kp % 4 == 0 && a.len() >= 6 * kp && panel.len() >= kp * NR);
    assert!(sw.len() >= NR && wsum.len() >= NR && bias.len() >= NR && ncols <= NR);
    let mut acc = [[vdupq_n_s32(0); 4]; 6];
    let ap = a.as_ptr();
    let wp = panel.as_ptr();
    let groups = kp / 4;
    let g4_end = groups - groups % 4;
    let mut g = 0usize;
    while g < g4_end {
        // Load 16 bytes (4 K-groups) for all 6 rows directly into NEON registers (0 GPR->SIMD dup!).
        // SAFETY: 6*kp <= a.len() and 4*g + 16 <= kp.
        let (a0, a1, a2, a3, a4, a5) = unsafe {
            (
                vld1q_s8(ap.add(4 * g)),
                vld1q_s8(ap.add(kp + 4 * g)),
                vld1q_s8(ap.add(2 * kp + 4 * g)),
                vld1q_s8(ap.add(3 * kp + 4 * g)),
                vld1q_s8(ap.add(4 * kp + 4 * g)),
                vld1q_s8(ap.add(5 * kp + 4 * g)),
            )
        };
        macro_rules! step_lane {
            ($lane:literal, $g_off:expr) => {{
                let base = unsafe { wp.add(($g_off) * 64) };
                // Split weight loads into 2+2 registers so 24 acc + 6 a + 2 w = 32 NEON regs (0 spills!).
                let (w0, w1) = unsafe { (vld1q_s8(base), vld1q_s8(base.add(16))) };
                acc[0][0] = sdot_lane_s32::<$lane>(acc[0][0], w0, a0);
                acc[0][1] = sdot_lane_s32::<$lane>(acc[0][1], w1, a0);
                acc[1][0] = sdot_lane_s32::<$lane>(acc[1][0], w0, a1);
                acc[1][1] = sdot_lane_s32::<$lane>(acc[1][1], w1, a1);
                acc[2][0] = sdot_lane_s32::<$lane>(acc[2][0], w0, a2);
                acc[2][1] = sdot_lane_s32::<$lane>(acc[2][1], w1, a2);
                acc[3][0] = sdot_lane_s32::<$lane>(acc[3][0], w0, a3);
                acc[3][1] = sdot_lane_s32::<$lane>(acc[3][1], w1, a3);
                acc[4][0] = sdot_lane_s32::<$lane>(acc[4][0], w0, a4);
                acc[4][1] = sdot_lane_s32::<$lane>(acc[4][1], w1, a4);
                acc[5][0] = sdot_lane_s32::<$lane>(acc[5][0], w0, a5);
                acc[5][1] = sdot_lane_s32::<$lane>(acc[5][1], w1, a5);
                let (w2, w3) = unsafe { (vld1q_s8(base.add(32)), vld1q_s8(base.add(48))) };
                acc[0][2] = sdot_lane_s32::<$lane>(acc[0][2], w2, a0);
                acc[0][3] = sdot_lane_s32::<$lane>(acc[0][3], w3, a0);
                acc[1][2] = sdot_lane_s32::<$lane>(acc[1][2], w2, a1);
                acc[1][3] = sdot_lane_s32::<$lane>(acc[1][3], w3, a1);
                acc[2][2] = sdot_lane_s32::<$lane>(acc[2][2], w2, a2);
                acc[2][3] = sdot_lane_s32::<$lane>(acc[2][3], w3, a2);
                acc[3][2] = sdot_lane_s32::<$lane>(acc[3][2], w2, a3);
                acc[3][3] = sdot_lane_s32::<$lane>(acc[3][3], w3, a3);
                acc[4][2] = sdot_lane_s32::<$lane>(acc[4][2], w2, a4);
                acc[4][3] = sdot_lane_s32::<$lane>(acc[4][3], w3, a4);
                acc[5][2] = sdot_lane_s32::<$lane>(acc[5][2], w2, a5);
                acc[5][3] = sdot_lane_s32::<$lane>(acc[5][3], w3, a5);
            }};
        }
        step_lane!(0, g);
        step_lane!(1, g + 1);
        step_lane!(2, g + 2);
        step_lane!(3, g + 3);
        g += 4;
    }
    while g < groups {
        // SAFETY: g * 64 + 64 <= kp * 16 <= panel.len().
        let (w0, w1, w2, w3) = unsafe {
            let base = wp.add(g * 64);
            (
                vld1q_s8(base),
                vld1q_s8(base.add(16)),
                vld1q_s8(base.add(32)),
                vld1q_s8(base.add(48)),
            )
        };
        for (m, acc_m) in acc.iter_mut().enumerate() {
            // SAFETY: m * kp + 4*g + 4 <= 6 * kp <= a.len().
            let a4 = unsafe { std::ptr::read_unaligned(ap.add(m * kp + 4 * g).cast::<i32>()) };
            let av = vreinterpretq_s8_s32(vdupq_n_s32(a4));
            acc_m[0] = sdot_s32(acc_m[0], av, w0);
            acc_m[1] = sdot_s32(acc_m[1], av, w1);
            acc_m[2] = sdot_s32(acc_m[2], av, w2);
            acc_m[3] = sdot_s32(acc_m[3], av, w3);
        }
        g += 1;
    }
    store_i8_epilogue::<6>(&acc, sw, wsum, bias, sa, ca, out, ldo, ncols);
}

#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "neon,dotprod")]
fn tile_i8_dotprod<const M: usize>(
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
    let mut acc = [[vdupq_n_s32(0); 4]; M];
    let ap = a.as_ptr();
    let wp = panel.as_ptr();
    let groups = kp / 4;
    let g4_end = groups - groups % 4;
    let mut g = 0usize;
    while g < g4_end {
        let mut a_vecs = [vdupq_n_s8(0); M];
        for (m, av) in a_vecs.iter_mut().enumerate() {
            // SAFETY: m * kp + 4*g + 16 <= M * kp <= a.len().
            *av = unsafe { vld1q_s8(ap.add(m * kp + 4 * g)) };
        }
        macro_rules! step_lane_m {
            ($lane:literal, $g_off:expr) => {{
                let (w0, w1, w2, w3) = unsafe {
                    let base = wp.add(($g_off) * 64);
                    (
                        vld1q_s8(base),
                        vld1q_s8(base.add(16)),
                        vld1q_s8(base.add(32)),
                        vld1q_s8(base.add(48)),
                    )
                };
                for m in 0..M {
                    let av = a_vecs[m];
                    acc[m][0] = sdot_lane_s32::<$lane>(acc[m][0], w0, av);
                    acc[m][1] = sdot_lane_s32::<$lane>(acc[m][1], w1, av);
                    acc[m][2] = sdot_lane_s32::<$lane>(acc[m][2], w2, av);
                    acc[m][3] = sdot_lane_s32::<$lane>(acc[m][3], w3, av);
                }
            }};
        }
        step_lane_m!(0, g);
        step_lane_m!(1, g + 1);
        step_lane_m!(2, g + 2);
        step_lane_m!(3, g + 3);
        g += 4;
    }
    while g < groups {
        // SAFETY: g * 64 + 64 <= kp * 16 <= panel.len().
        let (w0, w1, w2, w3) = unsafe {
            let base = wp.add(g * 64);
            (
                vld1q_s8(base),
                vld1q_s8(base.add(16)),
                vld1q_s8(base.add(32)),
                vld1q_s8(base.add(48)),
            )
        };
        for (m, acc_m) in acc.iter_mut().enumerate() {
            // SAFETY: m * kp + 4*g + 4 <= M * kp <= a.len().
            let a4 = unsafe { std::ptr::read_unaligned(ap.add(m * kp + 4 * g).cast::<i32>()) };
            let av = vreinterpretq_s8_s32(vdupq_n_s32(a4));
            acc_m[0] = sdot_s32(acc_m[0], av, w0);
            acc_m[1] = sdot_s32(acc_m[1], av, w1);
            acc_m[2] = sdot_s32(acc_m[2], av, w2);
            acc_m[3] = sdot_s32(acc_m[3], av, w3);
        }
        g += 1;
    }
    store_i8_epilogue::<M>(&acc, sw, wsum, bias, sa, ca, out, ldo, ncols);
}

#[inline]
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "neon")]
fn store_i8_epilogue<const M: usize>(
    acc: &[[int32x4_t; 4]; M],
    sw: &[f32],
    wsum: &[f32],
    bias: &[f32],
    sa: &[f32],
    ca: &[f32],
    out: &mut [f32],
    ldo: usize,
    ncols: usize,
) {
    // SAFETY: sw, wsum, bias have >= 16 floats.
    let (sw0, sw1, sw2, sw3, ws0, ws1, ws2, ws3, b0, b1, b2, b3) = unsafe {
        (
            vld1q_f32(sw.as_ptr()),
            vld1q_f32(sw.as_ptr().add(4)),
            vld1q_f32(sw.as_ptr().add(8)),
            vld1q_f32(sw.as_ptr().add(12)),
            vld1q_f32(wsum.as_ptr()),
            vld1q_f32(wsum.as_ptr().add(4)),
            vld1q_f32(wsum.as_ptr().add(8)),
            vld1q_f32(wsum.as_ptr().add(12)),
            vld1q_f32(bias.as_ptr()),
            vld1q_f32(bias.as_ptr().add(4)),
            vld1q_f32(bias.as_ptr().add(8)),
            vld1q_f32(bias.as_ptr().add(12)),
        )
    };

    for m in 0..M {
        let sa_v = vdupq_n_f32(sa[m]);
        let ca_v = vdupq_n_f32(ca[m]);
        let y0 = vfmaq_f32(
            vfmaq_f32(b0, ca_v, ws0),
            vcvtq_f32_s32(acc[m][0]),
            vmulq_f32(sa_v, sw0),
        );
        let y1 = vfmaq_f32(
            vfmaq_f32(b1, ca_v, ws1),
            vcvtq_f32_s32(acc[m][1]),
            vmulq_f32(sa_v, sw1),
        );
        let y2 = vfmaq_f32(
            vfmaq_f32(b2, ca_v, ws2),
            vcvtq_f32_s32(acc[m][2]),
            vmulq_f32(sa_v, sw2),
        );
        let y3 = vfmaq_f32(
            vfmaq_f32(b3, ca_v, ws3),
            vcvtq_f32_s32(acc[m][3]),
            vmulq_f32(sa_v, sw3),
        );
        let dst = &mut out[m * ldo..m * ldo + ncols];
        if ncols == NR {
            // SAFETY: ncols == 16.
            unsafe {
                vst1q_f32(dst.as_mut_ptr(), y0);
                vst1q_f32(dst.as_mut_ptr().add(4), y1);
                vst1q_f32(dst.as_mut_ptr().add(8), y2);
                vst1q_f32(dst.as_mut_ptr().add(12), y3);
            }
        } else {
            let mut tmp = [0.0f32; NR];
            // SAFETY: 16-element stack buffer.
            unsafe {
                vst1q_f32(tmp.as_mut_ptr(), y0);
                vst1q_f32(tmp.as_mut_ptr().add(4), y1);
                vst1q_f32(tmp.as_mut_ptr().add(8), y2);
                vst1q_f32(tmp.as_mut_ptr().add(12), y3);
            }
            dst.copy_from_slice(&tmp[..ncols]);
        }
    }
}

pub(crate) fn gemm_f32(w: &PackedF32, x: &[f32], rows: usize, out: &mut [f32]) {
    // SAFETY: NEON is mandatory on aarch64.
    unsafe { gemm_f32_neon(w, x, rows, out) }
}

#[target_feature(enable = "neon")]
fn gemm_f32_neon(w: &PackedF32, x: &[f32], rows: usize, out: &mut [f32]) {
    let (n, k) = (w.n, w.k);
    assert!(x.len() >= rows * k && out.len() >= rows * n);
    for p in 0..w.panels() {
        let panel = w.panel(p);
        let ncols = NR.min(n - p * NR);
        // SAFETY: w.bias has panels * NR floats.
        let b = unsafe {
            let bp = w.bias.as_ptr().add(p * NR);
            [
                vld1q_f32(bp),
                vld1q_f32(bp.add(4)),
                vld1q_f32(bp.add(8)),
                vld1q_f32(bp.add(12)),
            ]
        };
        let mut r = 0usize;
        while r < rows {
            let rem = rows - r;
            let m = if rem >= 12 || rem == 6 { 6 } else { rem.min(4) };
            let xr = &x[r * k..(r + m) * k];
            let os = &mut out[r * n + p * NR..];
            match m {
                6 => tile_f32_neon_6(xr, k, panel, b, os, n, ncols),
                4 => tile_f32_neon::<4>(xr, k, panel, b, os, n, ncols),
                3 => tile_f32_neon::<3>(xr, k, panel, b, os, n, ncols),
                2 => tile_f32_neon::<2>(xr, k, panel, b, os, n, ncols),
                _ => tile_f32_neon::<1>(xr, k, panel, b, os, n, ncols),
            }
            r += m;
        }
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "neon")]
fn store_f32_epilogue<const M: usize>(
    acc: &[[float32x4_t; 4]; M],
    out: &mut [f32],
    ldo: usize,
    ncols: usize,
) {
    for (dr, c) in acc.iter().enumerate() {
        let dst = &mut out[dr * ldo..dr * ldo + ncols];
        if ncols == NR {
            // SAFETY: ncols == 16.
            unsafe {
                vst1q_f32(dst.as_mut_ptr(), c[0]);
                vst1q_f32(dst.as_mut_ptr().add(4), c[1]);
                vst1q_f32(dst.as_mut_ptr().add(8), c[2]);
                vst1q_f32(dst.as_mut_ptr().add(12), c[3]);
            }
        } else {
            let mut tmp = [0.0f32; NR];
            // SAFETY: 16-element stack buffer.
            unsafe {
                vst1q_f32(tmp.as_mut_ptr(), c[0]);
                vst1q_f32(tmp.as_mut_ptr().add(4), c[1]);
                vst1q_f32(tmp.as_mut_ptr().add(8), c[2]);
                vst1q_f32(tmp.as_mut_ptr().add(12), c[3]);
            }
            dst.copy_from_slice(&tmp[..ncols]);
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "neon")]
fn tile_f32_neon_6(
    x: &[f32],
    k: usize,
    panel: &[f32],
    b: [float32x4_t; 4],
    out: &mut [f32],
    ldo: usize,
    ncols: usize,
) {
    assert!(x.len() >= 6 * k && panel.len() >= k * NR);
    let mut acc = [b; 6];
    let xp = x.as_ptr();
    let wp = panel.as_ptr();
    let k4 = k - k % 4;
    let mut kk = 0usize;
    while kk < k4 {
        // Load 4 K-elements per row once (4x fewer loads, 0 vdupq_n_f32 via vfmaq_laneq_f32!).
        // SAFETY: 6 * k <= x.len() and kk + 4 <= k.
        let (x0, x1, x2, x3, x4, x5) = unsafe {
            (
                vld1q_f32(xp.add(kk)),
                vld1q_f32(xp.add(k + kk)),
                vld1q_f32(xp.add(2 * k + kk)),
                vld1q_f32(xp.add(3 * k + kk)),
                vld1q_f32(xp.add(4 * k + kk)),
                vld1q_f32(xp.add(5 * k + kk)),
            )
        };
        macro_rules! step_f32_6 {
            ($lane:literal, $k_off:expr) => {{
                let wbase = unsafe { wp.add(($k_off) * NR) };
                let (w0, w1) = unsafe { (vld1q_f32(wbase), vld1q_f32(wbase.add(4))) };
                acc[0][0] = vfmaq_laneq_f32::<$lane>(acc[0][0], w0, x0);
                acc[0][1] = vfmaq_laneq_f32::<$lane>(acc[0][1], w1, x0);
                acc[1][0] = vfmaq_laneq_f32::<$lane>(acc[1][0], w0, x1);
                acc[1][1] = vfmaq_laneq_f32::<$lane>(acc[1][1], w1, x1);
                acc[2][0] = vfmaq_laneq_f32::<$lane>(acc[2][0], w0, x2);
                acc[2][1] = vfmaq_laneq_f32::<$lane>(acc[2][1], w1, x2);
                acc[3][0] = vfmaq_laneq_f32::<$lane>(acc[3][0], w0, x3);
                acc[3][1] = vfmaq_laneq_f32::<$lane>(acc[3][1], w1, x3);
                acc[4][0] = vfmaq_laneq_f32::<$lane>(acc[4][0], w0, x4);
                acc[4][1] = vfmaq_laneq_f32::<$lane>(acc[4][1], w1, x4);
                acc[5][0] = vfmaq_laneq_f32::<$lane>(acc[5][0], w0, x5);
                acc[5][1] = vfmaq_laneq_f32::<$lane>(acc[5][1], w1, x5);
                let (w2, w3) = unsafe { (vld1q_f32(wbase.add(8)), vld1q_f32(wbase.add(12))) };
                acc[0][2] = vfmaq_laneq_f32::<$lane>(acc[0][2], w2, x0);
                acc[0][3] = vfmaq_laneq_f32::<$lane>(acc[0][3], w3, x0);
                acc[1][2] = vfmaq_laneq_f32::<$lane>(acc[1][2], w2, x1);
                acc[1][3] = vfmaq_laneq_f32::<$lane>(acc[1][3], w3, x1);
                acc[2][2] = vfmaq_laneq_f32::<$lane>(acc[2][2], w2, x2);
                acc[2][3] = vfmaq_laneq_f32::<$lane>(acc[2][3], w3, x2);
                acc[3][2] = vfmaq_laneq_f32::<$lane>(acc[3][2], w2, x3);
                acc[3][3] = vfmaq_laneq_f32::<$lane>(acc[3][3], w3, x3);
                acc[4][2] = vfmaq_laneq_f32::<$lane>(acc[4][2], w2, x4);
                acc[4][3] = vfmaq_laneq_f32::<$lane>(acc[4][3], w3, x4);
                acc[5][2] = vfmaq_laneq_f32::<$lane>(acc[5][2], w2, x5);
                acc[5][3] = vfmaq_laneq_f32::<$lane>(acc[5][3], w3, x5);
            }};
        }
        step_f32_6!(0, kk);
        step_f32_6!(1, kk + 1);
        step_f32_6!(2, kk + 2);
        step_f32_6!(3, kk + 3);
        kk += 4;
    }
    while kk < k {
        let (w0, w1, w2, w3) = unsafe {
            let wbase = wp.add(kk * NR);
            (
                vld1q_f32(wbase),
                vld1q_f32(wbase.add(4)),
                vld1q_f32(wbase.add(8)),
                vld1q_f32(wbase.add(12)),
            )
        };
        for m in 0..6 {
            let v = vdupq_n_f32(unsafe { *xp.add(m * k + kk) });
            acc[m][0] = vfmaq_f32(acc[m][0], v, w0);
            acc[m][1] = vfmaq_f32(acc[m][1], v, w1);
            acc[m][2] = vfmaq_f32(acc[m][2], v, w2);
            acc[m][3] = vfmaq_f32(acc[m][3], v, w3);
        }
        kk += 1;
    }
    store_f32_epilogue::<6>(&acc, out, ldo, ncols);
}

#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "neon")]
fn tile_f32_neon<const M: usize>(
    x: &[f32],
    k: usize,
    panel: &[f32],
    b: [float32x4_t; 4],
    out: &mut [f32],
    ldo: usize,
    ncols: usize,
) {
    assert!(x.len() >= M * k && panel.len() >= k * NR);
    let mut acc = [b; M];
    let xp = x.as_ptr();
    let wp = panel.as_ptr();
    let k4 = k - k % 4;
    let mut kk = 0usize;
    while kk < k4 {
        let mut xv = [vdupq_n_f32(0.0); M];
        for (m, dst) in xv.iter_mut().enumerate() {
            // SAFETY: m * k + kk + 4 <= M * k <= x.len().
            *dst = unsafe { vld1q_f32(xp.add(m * k + kk)) };
        }
        macro_rules! step_f32_m {
            ($lane:literal, $k_off:expr) => {{
                let (w0, w1, w2, w3) = unsafe {
                    let wbase = wp.add(($k_off) * NR);
                    (
                        vld1q_f32(wbase),
                        vld1q_f32(wbase.add(4)),
                        vld1q_f32(wbase.add(8)),
                        vld1q_f32(wbase.add(12)),
                    )
                };
                for m in 0..M {
                    let v = xv[m];
                    acc[m][0] = vfmaq_laneq_f32::<$lane>(acc[m][0], w0, v);
                    acc[m][1] = vfmaq_laneq_f32::<$lane>(acc[m][1], w1, v);
                    acc[m][2] = vfmaq_laneq_f32::<$lane>(acc[m][2], w2, v);
                    acc[m][3] = vfmaq_laneq_f32::<$lane>(acc[m][3], w3, v);
                }
            }};
        }
        step_f32_m!(0, kk);
        step_f32_m!(1, kk + 1);
        step_f32_m!(2, kk + 2);
        step_f32_m!(3, kk + 3);
        kk += 4;
    }
    while kk < k {
        let (w0, w1, w2, w3) = unsafe {
            let wbase = wp.add(kk * NR);
            (
                vld1q_f32(wbase),
                vld1q_f32(wbase.add(4)),
                vld1q_f32(wbase.add(8)),
                vld1q_f32(wbase.add(12)),
            )
        };
        for m in 0..M {
            let v = vdupq_n_f32(unsafe { *xp.add(m * k + kk) });
            acc[m][0] = vfmaq_f32(acc[m][0], v, w0);
            acc[m][1] = vfmaq_f32(acc[m][1], v, w1);
            acc[m][2] = vfmaq_f32(acc[m][2], v, w2);
            acc[m][3] = vfmaq_f32(acc[m][3], v, w3);
        }
        kk += 1;
    }
    store_f32_epilogue::<M>(&acc, out, ldo, ncols);
}

pub(crate) fn add_scaled(x: &mut [f32], y: &[f32], alpha: f32) {
    // SAFETY: NEON is mandatory on aarch64.
    unsafe { add_scaled_neon(x, y, alpha) }
}

#[target_feature(enable = "neon")]
fn add_scaled_neon(x: &mut [f32], y: &[f32], alpha: f32) {
    let n = x.len().min(y.len());
    let av = vdupq_n_f32(alpha);
    let xp = x.as_mut_ptr();
    let yp = y.as_ptr();
    let main16 = n - n % 16;
    let main4 = n - n % 4;
    let mut i = 0;
    while i < main16 {
        // SAFETY: i + 16 <= n.
        unsafe {
            let x0 = vld1q_f32(xp.add(i));
            let x1 = vld1q_f32(xp.add(i + 4));
            let x2 = vld1q_f32(xp.add(i + 8));
            let x3 = vld1q_f32(xp.add(i + 12));
            let y0 = vld1q_f32(yp.add(i));
            let y1 = vld1q_f32(yp.add(i + 4));
            let y2 = vld1q_f32(yp.add(i + 8));
            let y3 = vld1q_f32(yp.add(i + 12));
            vst1q_f32(xp.add(i), vfmaq_f32(x0, y0, av));
            vst1q_f32(xp.add(i + 4), vfmaq_f32(x1, y1, av));
            vst1q_f32(xp.add(i + 8), vfmaq_f32(x2, y2, av));
            vst1q_f32(xp.add(i + 12), vfmaq_f32(x3, y3, av));
        }
        i += 16;
    }
    while i < main4 {
        // SAFETY: i + 4 <= n.
        unsafe {
            let xv = vld1q_f32(xp.add(i));
            let yv = vld1q_f32(yp.add(i));
            vst1q_f32(xp.add(i), vfmaq_f32(xv, yv, av));
        }
        i += 4;
    }
    for j in main4..n {
        x[j] = y[j].mul_add(alpha, x[j]);
    }
}

#[inline]
#[target_feature(enable = "neon")]
fn hsum8(lo: float32x4_t, hi: float32x4_t) -> f32 {
    // Exact tree order matching scalar::reduce8 and x86_avx2::hsum:
    // ((a[0]+a[4]) + (a[2]+a[6])) + ((a[1]+a[5]) + (a[3]+a[7]))
    let sum4 = vaddq_f32(lo, hi);
    let s0 = vgetq_lane_f32::<0>(sum4);
    let s1 = vgetq_lane_f32::<1>(sum4);
    let s2 = vgetq_lane_f32::<2>(sum4);
    let s3 = vgetq_lane_f32::<3>(sum4);
    (s0 + s2) + (s1 + s3)
}

#[inline]
#[target_feature(enable = "neon")]
fn exp4(x: float32x4_t) -> float32x4_t {
    let x = vminq_f32(
        vmaxq_f32(x, vdupq_n_f32(scalar::EXP_LO)),
        vdupq_n_f32(scalar::EXP_HI),
    );
    let fx = vrndnq_f32(vmulq_f32(x, vdupq_n_f32(scalar::LOG2E)));
    let r = vfmsq_f32(x, fx, vdupq_n_f32(scalar::LN2_HI));
    let r = vfmsq_f32(r, fx, vdupq_n_f32(scalar::LN2_LO));
    let z = vmulq_f32(r, r);
    let mut y = vdupq_n_f32(scalar::EXP_P[0]);
    for &c in &scalar::EXP_P[1..] {
        y = vfmaq_f32(vdupq_n_f32(c), y, r);
    }
    let y = vaddq_f32(vfmaq_f32(r, y, z), vdupq_n_f32(1.0));
    let e = vaddq_s32(vcvtnq_s32_f32(fx), vdupq_n_s32(127));
    let e = vminq_s32(vmaxq_s32(e, vdupq_n_s32(0)), vdupq_n_s32(255));
    let pow2 = vreinterpretq_f32_s32(vshlq_n_s32::<23>(e));
    vmulq_f32(y, pow2)
}

/// Interleaved 4-vector `exp4` (16 floats in parallel) hoisting all constants into registers
/// and filling all 4 NEON FP pipes on Apple M3 with zero Horner dependency stalls (0-ULP exact!).
#[inline]
#[target_feature(enable = "neon")]
fn exp4_x4(
    x0: float32x4_t,
    x1: float32x4_t,
    x2: float32x4_t,
    x3: float32x4_t,
) -> (float32x4_t, float32x4_t, float32x4_t, float32x4_t) {
    let lo = vdupq_n_f32(scalar::EXP_LO);
    let hi = vdupq_n_f32(scalar::EXP_HI);
    let log2e = vdupq_n_f32(scalar::LOG2E);
    let ln2_hi = vdupq_n_f32(scalar::LN2_HI);
    let ln2_lo = vdupq_n_f32(scalar::LN2_LO);

    let x0 = vminq_f32(vmaxq_f32(x0, lo), hi);
    let x1 = vminq_f32(vmaxq_f32(x1, lo), hi);
    let x2 = vminq_f32(vmaxq_f32(x2, lo), hi);
    let x3 = vminq_f32(vmaxq_f32(x3, lo), hi);

    let fx0 = vrndnq_f32(vmulq_f32(x0, log2e));
    let fx1 = vrndnq_f32(vmulq_f32(x1, log2e));
    let fx2 = vrndnq_f32(vmulq_f32(x2, log2e));
    let fx3 = vrndnq_f32(vmulq_f32(x3, log2e));

    let r0 = vfmsq_f32(vfmsq_f32(x0, fx0, ln2_hi), fx0, ln2_lo);
    let r1 = vfmsq_f32(vfmsq_f32(x1, fx1, ln2_hi), fx1, ln2_lo);
    let r2 = vfmsq_f32(vfmsq_f32(x2, fx2, ln2_hi), fx2, ln2_lo);
    let r3 = vfmsq_f32(vfmsq_f32(x3, fx3, ln2_hi), fx3, ln2_lo);

    let z0 = vmulq_f32(r0, r0);
    let z1 = vmulq_f32(r1, r1);
    let z2 = vmulq_f32(r2, r2);
    let z3 = vmulq_f32(r3, r3);

    let p0 = vdupq_n_f32(scalar::EXP_P[0]);
    let (mut y0, mut y1, mut y2, mut y3) = (p0, p0, p0, p0);
    for &c in &scalar::EXP_P[1..] {
        let cv = vdupq_n_f32(c);
        y0 = vfmaq_f32(cv, y0, r0);
        y1 = vfmaq_f32(cv, y1, r1);
        y2 = vfmaq_f32(cv, y2, r2);
        y3 = vfmaq_f32(cv, y3, r3);
    }

    let one = vdupq_n_f32(1.0);
    let y0 = vaddq_f32(vfmaq_f32(r0, y0, z0), one);
    let y1 = vaddq_f32(vfmaq_f32(r1, y1, z1), one);
    let y2 = vaddq_f32(vfmaq_f32(r2, y2, z2), one);
    let y3 = vaddq_f32(vfmaq_f32(r3, y3, z3), one);

    let bias = vdupq_n_s32(127);
    let zero_i = vdupq_n_s32(0);
    let max_i = vdupq_n_s32(255);
    let e0 = vminq_s32(
        vmaxq_s32(vaddq_s32(vcvtnq_s32_f32(fx0), bias), zero_i),
        max_i,
    );
    let e1 = vminq_s32(
        vmaxq_s32(vaddq_s32(vcvtnq_s32_f32(fx1), bias), zero_i),
        max_i,
    );
    let e2 = vminq_s32(
        vmaxq_s32(vaddq_s32(vcvtnq_s32_f32(fx2), bias), zero_i),
        max_i,
    );
    let e3 = vminq_s32(
        vmaxq_s32(vaddq_s32(vcvtnq_s32_f32(fx3), bias), zero_i),
        max_i,
    );

    let p2_0 = vreinterpretq_f32_s32(vshlq_n_s32::<23>(e0));
    let p2_1 = vreinterpretq_f32_s32(vshlq_n_s32::<23>(e1));
    let p2_2 = vreinterpretq_f32_s32(vshlq_n_s32::<23>(e2));
    let p2_3 = vreinterpretq_f32_s32(vshlq_n_s32::<23>(e3));
    (
        vmulq_f32(y0, p2_0),
        vmulq_f32(y1, p2_1),
        vmulq_f32(y2, p2_2),
        vmulq_f32(y3, p2_3),
    )
}

pub(crate) fn silu_inplace(x: &mut [f32]) {
    // SAFETY: NEON is mandatory on aarch64.
    unsafe { silu_neon(x) }
}

pub(crate) fn softmax_exp_inplace(scores: &mut [f32], max_val: f32) -> f32 {
    // SAFETY: NEON is mandatory on aarch64.
    unsafe { softmax_exp_neon(scores, max_val) }
}

#[target_feature(enable = "neon")]
fn softmax_exp_neon(scores: &mut [f32], max_val: f32) -> f32 {
    let n = scores.len();
    let mv = vdupq_n_f32(max_val);
    let sp = scores.as_mut_ptr();
    let main16 = n - n % 16;
    let main4 = n - n % 4;
    let mut i = 0usize;
    while i < main16 {
        // SAFETY: i + 16 <= n.
        unsafe {
            let v0 = vsubq_f32(vld1q_f32(sp.add(i)), mv);
            let v1 = vsubq_f32(vld1q_f32(sp.add(i + 4)), mv);
            let v2 = vsubq_f32(vld1q_f32(sp.add(i + 8)), mv);
            let v3 = vsubq_f32(vld1q_f32(sp.add(i + 12)), mv);
            let (e0, e1, e2, e3) = exp4_x4(v0, v1, v2, v3);
            vst1q_f32(sp.add(i), e0);
            vst1q_f32(sp.add(i + 4), e1);
            vst1q_f32(sp.add(i + 8), e2);
            vst1q_f32(sp.add(i + 12), e3);
        }
        i += 16;
    }
    while i < main4 {
        // SAFETY: i + 4 <= n.
        unsafe {
            let v = vsubq_f32(vld1q_f32(sp.add(i)), mv);
            vst1q_f32(sp.add(i), exp4(v));
        }
        i += 4;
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

#[target_feature(enable = "neon")]
fn silu_neon(x: &mut [f32]) {
    let one = vdupq_n_f32(1.0);
    let mut chunks16 = x.chunks_exact_mut(16);
    for c in &mut chunks16 {
        // SAFETY: c.len() == 16; interleaved 4-vector exp4_x4 saturates all 4 FP pipes!
        unsafe {
            let p = c.as_mut_ptr();
            let v0 = vld1q_f32(p);
            let v1 = vld1q_f32(p.add(4));
            let v2 = vld1q_f32(p.add(8));
            let v3 = vld1q_f32(p.add(12));
            let (e0, e1, e2, e3) =
                exp4_x4(vnegq_f32(v0), vnegq_f32(v1), vnegq_f32(v2), vnegq_f32(v3));
            let y0 = vdivq_f32(v0, vaddq_f32(one, e0));
            let y1 = vdivq_f32(v1, vaddq_f32(one, e1));
            let y2 = vdivq_f32(v2, vaddq_f32(one, e2));
            let y3 = vdivq_f32(v3, vaddq_f32(one, e3));
            vst1q_f32(p, y0);
            vst1q_f32(p.add(4), y1);
            vst1q_f32(p.add(8), y2);
            vst1q_f32(p.add(12), y3);
        }
    }
    let mut chunks4 = chunks16.into_remainder().chunks_exact_mut(4);
    for c in &mut chunks4 {
        // SAFETY: c.len() == 4.
        unsafe {
            let v = vld1q_f32(c.as_ptr());
            let y = vdivq_f32(v, vaddq_f32(one, exp4(vnegq_f32(v))));
            vst1q_f32(c.as_mut_ptr(), y);
        }
    }
    scalar::silu_inplace(chunks4.into_remainder());
}

pub(crate) fn glu(a: &[f32], d: usize, out: &mut [f32]) {
    // SAFETY: NEON is mandatory on aarch64.
    unsafe { glu_neon(a, d, out) }
}

#[target_feature(enable = "neon")]
fn glu_neon(a: &[f32], d: usize, out: &mut [f32]) {
    let one = vdupq_n_f32(1.0);
    let main16 = d - d % 16;
    let main4 = d - d % 4;
    for (ar, or) in a.chunks_exact(2 * d).zip(out.chunks_exact_mut(d)) {
        let ap = ar.as_ptr();
        let op = or.as_mut_ptr();
        let mut c = 0;
        while c < main16 {
            // SAFETY: c + 16 <= d.
            unsafe {
                let v0 = vld1q_f32(ap.add(c));
                let v1 = vld1q_f32(ap.add(c + 4));
                let v2 = vld1q_f32(ap.add(c + 8));
                let v3 = vld1q_f32(ap.add(c + 12));
                let g0 = vld1q_f32(ap.add(d + c));
                let g1 = vld1q_f32(ap.add(d + c + 4));
                let g2 = vld1q_f32(ap.add(d + c + 8));
                let g3 = vld1q_f32(ap.add(d + c + 12));
                let (e0, e1, e2, e3) =
                    exp4_x4(vnegq_f32(g0), vnegq_f32(g1), vnegq_f32(g2), vnegq_f32(g3));
                let s0 = vdivq_f32(one, vaddq_f32(one, e0));
                let s1 = vdivq_f32(one, vaddq_f32(one, e1));
                let s2 = vdivq_f32(one, vaddq_f32(one, e2));
                let s3 = vdivq_f32(one, vaddq_f32(one, e3));
                vst1q_f32(op.add(c), vmulq_f32(v0, s0));
                vst1q_f32(op.add(c + 4), vmulq_f32(v1, s1));
                vst1q_f32(op.add(c + 8), vmulq_f32(v2, s2));
                vst1q_f32(op.add(c + 12), vmulq_f32(v3, s3));
            }
            c += 16;
        }
        while c < main4 {
            // SAFETY: c + 4 <= d.
            unsafe {
                let v = vld1q_f32(ap.add(c));
                let g = vld1q_f32(ap.add(d + c));
                let s = vdivq_f32(one, vaddq_f32(one, exp4(vnegq_f32(g))));
                vst1q_f32(op.add(c), vmulq_f32(v, s));
            }
            c += 4;
        }
        for c in main4..d {
            or[c] = ar[c] * (1.0 / (1.0 + scalar::exp_approx(-ar[d + c])));
        }
    }
}

pub(crate) fn apply_film_tanh(x: &mut [f32], gb: &[f32], d: usize) {
    // SAFETY: NEON is mandatory on aarch64.
    unsafe { apply_film_tanh_neon(x, gb, d) }
}

#[inline]
#[target_feature(enable = "neon")]
fn tanh4_neon(x: float32x4_t) -> float32x4_t {
    let one = vdupq_n_f32(1.0);
    let neg_one = vdupq_n_f32(-1.0);
    let ten = vdupq_n_f32(10.0);
    let neg_ten = vdupq_n_f32(-10.0);
    let e2 = exp4(vaddq_f32(x, x));
    let t = vdivq_f32(vsubq_f32(e2, one), vaddq_f32(e2, one));
    let t = vbslq_f32(vcleq_f32(x, neg_ten), neg_one, t);
    vbslq_f32(vcgeq_f32(x, ten), one, t)
}

#[target_feature(enable = "neon")]
fn apply_film_tanh_neon(x: &mut [f32], gb: &[f32], d: usize) {
    let rows = x.len() / d;
    assert_eq!(x.len(), rows * d);
    assert_eq!(gb.len(), rows * 2 * d);
    let one = vdupq_n_f32(1.0);
    let half = vdupq_n_f32(0.5);
    let main8 = d - d % 8;
    let main4 = d - d % 4;
    for t in 0..rows {
        let gp = unsafe { gb.as_ptr().add(t * 2 * d) };
        let bp = unsafe { gb.as_ptr().add(t * 2 * d + d) };
        let xp = unsafe { x.as_mut_ptr().add(t * d) };
        let mut c = 0usize;
        while c < main8 {
            // SAFETY: c + 8 <= d; strict unfused mul+add matches scalar 0-ULP!
            unsafe {
                let g0 = vld1q_f32(gp.add(c));
                let g1 = vld1q_f32(gp.add(c + 4));
                let b0 = vld1q_f32(bp.add(c));
                let b1 = vld1q_f32(bp.add(c + 4));
                let r0 = vld1q_f32(xp.add(c));
                let r1 = vld1q_f32(xp.add(c + 4));
                let s0 = vaddq_f32(one, vmulq_f32(half, tanh4_neon(g0)));
                let s1 = vaddq_f32(one, vmulq_f32(half, tanh4_neon(g1)));
                vst1q_f32(xp.add(c), vaddq_f32(vmulq_f32(r0, s0), b0));
                vst1q_f32(xp.add(c + 4), vaddq_f32(vmulq_f32(r1, s1), b1));
            }
            c += 8;
        }
        while c < main4 {
            // SAFETY: c + 4 <= d.
            unsafe {
                let g0 = vld1q_f32(gp.add(c));
                let b0 = vld1q_f32(bp.add(c));
                let r0 = vld1q_f32(xp.add(c));
                let s0 = vaddq_f32(one, vmulq_f32(half, tanh4_neon(g0)));
                vst1q_f32(xp.add(c), vaddq_f32(vmulq_f32(r0, s0), b0));
            }
            c += 4;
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
    // SAFETY: NEON is mandatory on aarch64.
    unsafe { layer_norm_neon(x, d, g, b, out) }
}

#[target_feature(enable = "neon")]
fn layer_norm_neon(x: &[f32], d: usize, g: Option<&[f32]>, b: Option<&[f32]>, out: &mut [f32]) {
    if d % 8 != 0 {
        scalar::layer_norm(x, d, g, b, out);
        return;
    }
    for (xr, or) in x.chunks_exact(d).zip(out.chunks_exact_mut(d)) {
        let (mut s0, mut s1) = (vdupq_n_f32(0.0), vdupq_n_f32(0.0));
        for i in (0..d).step_by(8) {
            // SAFETY: i + 8 <= d.
            unsafe {
                s0 = vaddq_f32(s0, vld1q_f32(xr.as_ptr().add(i)));
                s1 = vaddq_f32(s1, vld1q_f32(xr.as_ptr().add(i + 4)));
            }
        }
        let mean = hsum8(s0, s1) / (d as f32);
        let mv = vdupq_n_f32(mean);
        let (mut q0, mut q1) = (vdupq_n_f32(0.0), vdupq_n_f32(0.0));
        for i in (0..d).step_by(8) {
            // SAFETY: i + 8 <= d.
            unsafe {
                let c0 = vsubq_f32(vld1q_f32(xr.as_ptr().add(i)), mv);
                let c1 = vsubq_f32(vld1q_f32(xr.as_ptr().add(i + 4)), mv);
                q0 = vfmaq_f32(q0, c0, c0);
                q1 = vfmaq_f32(q1, c1, c1);
            }
        }
        let inv = vdupq_n_f32(1.0 / (hsum8(q0, q1) / (d as f32) + 1e-5).sqrt());
        match (g, b) {
            (Some(gv), Some(bv)) => {
                let main16 = d - d % 16;
                let mut i = 0;
                while i < main16 {
                    // SAFETY: i + 16 <= d.
                    unsafe {
                        let c0 = vsubq_f32(vld1q_f32(xr.as_ptr().add(i)), mv);
                        let c1 = vsubq_f32(vld1q_f32(xr.as_ptr().add(i + 4)), mv);
                        let c2 = vsubq_f32(vld1q_f32(xr.as_ptr().add(i + 8)), mv);
                        let c3 = vsubq_f32(vld1q_f32(xr.as_ptr().add(i + 12)), mv);
                        let y0 = vfmaq_f32(
                            vld1q_f32(bv.as_ptr().add(i)),
                            vmulq_f32(c0, inv),
                            vld1q_f32(gv.as_ptr().add(i)),
                        );
                        let y1 = vfmaq_f32(
                            vld1q_f32(bv.as_ptr().add(i + 4)),
                            vmulq_f32(c1, inv),
                            vld1q_f32(gv.as_ptr().add(i + 4)),
                        );
                        let y2 = vfmaq_f32(
                            vld1q_f32(bv.as_ptr().add(i + 8)),
                            vmulq_f32(c2, inv),
                            vld1q_f32(gv.as_ptr().add(i + 8)),
                        );
                        let y3 = vfmaq_f32(
                            vld1q_f32(bv.as_ptr().add(i + 12)),
                            vmulq_f32(c3, inv),
                            vld1q_f32(gv.as_ptr().add(i + 12)),
                        );
                        vst1q_f32(or.as_mut_ptr().add(i), y0);
                        vst1q_f32(or.as_mut_ptr().add(i + 4), y1);
                        vst1q_f32(or.as_mut_ptr().add(i + 8), y2);
                        vst1q_f32(or.as_mut_ptr().add(i + 12), y3);
                    }
                    i += 16;
                }
                while i < d {
                    // SAFETY: i + 4 <= d (since d % 8 == 0).
                    unsafe {
                        let c = vsubq_f32(vld1q_f32(xr.as_ptr().add(i)), mv);
                        let y = vfmaq_f32(
                            vld1q_f32(bv.as_ptr().add(i)),
                            vmulq_f32(c, inv),
                            vld1q_f32(gv.as_ptr().add(i)),
                        );
                        vst1q_f32(or.as_mut_ptr().add(i), y);
                    }
                    i += 4;
                }
            }
            _ => {
                for i in (0..d).step_by(8) {
                    // SAFETY: i + 8 <= d.
                    unsafe {
                        let c0 = vsubq_f32(vld1q_f32(xr.as_ptr().add(i)), mv);
                        let c1 = vsubq_f32(vld1q_f32(xr.as_ptr().add(i + 4)), mv);
                        vst1q_f32(or.as_mut_ptr().add(i), vmulq_f32(c0, inv));
                        vst1q_f32(or.as_mut_ptr().add(i + 4), vmulq_f32(c1, inv));
                    }
                }
            }
        }
    }
}

pub(crate) fn dot(a: &[f32], b: &[f32]) -> f32 {
    // SAFETY: NEON is mandatory on aarch64.
    unsafe { dot_neon(a, b) }
}

#[target_feature(enable = "neon")]
fn dot_neon(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    let n = a.len();
    let main = n - n % 16;
    let (mut s0_lo, mut s0_hi) = (vdupq_n_f32(0.0), vdupq_n_f32(0.0));
    let (mut s1_lo, mut s1_hi) = (vdupq_n_f32(0.0), vdupq_n_f32(0.0));
    let mut i = 0;
    while i < main {
        // SAFETY: i + 16 <= n.
        unsafe {
            s0_lo = vfmaq_f32(
                s0_lo,
                vld1q_f32(a.as_ptr().add(i)),
                vld1q_f32(b.as_ptr().add(i)),
            );
            s0_hi = vfmaq_f32(
                s0_hi,
                vld1q_f32(a.as_ptr().add(i + 4)),
                vld1q_f32(b.as_ptr().add(i + 4)),
            );
            s1_lo = vfmaq_f32(
                s1_lo,
                vld1q_f32(a.as_ptr().add(i + 8)),
                vld1q_f32(b.as_ptr().add(i + 8)),
            );
            s1_hi = vfmaq_f32(
                s1_hi,
                vld1q_f32(a.as_ptr().add(i + 12)),
                vld1q_f32(b.as_ptr().add(i + 12)),
            );
        }
        i += 16;
    }
    let mut tail = 0.0f32;
    for j in main..n {
        tail = a[j].mul_add(b[j], tail);
    }
    hsum8(vaddq_f32(s0_lo, s1_lo), vaddq_f32(s0_hi, s1_hi)) + tail
}

pub(crate) fn attention_scores_tile8(q: &[f32], kt: &[f32], scale: f32, out: &mut [f32; 8]) {
    // SAFETY: NEON is mandatory on aarch64.
    unsafe { attention_scores_tile8_neon(q, kt, scale, out) }
}

#[target_feature(enable = "neon")]
fn attention_scores_tile8_neon(q: &[f32], kt: &[f32], scale: f32, out: &mut [f32; 8]) {
    let dh = q.len();
    assert!(kt.len() >= dh * 8);
    let (mut acc0, mut acc1) = (vdupq_n_f32(0.0), vdupq_n_f32(0.0));
    let qp = q.as_ptr();
    let ktp = kt.as_ptr();
    let dh4 = dh - dh % 4;
    let mut e = 0usize;
    while e < dh4 {
        // SAFETY: e + 4 <= dh and (e + 4) * 8 <= kt.len().
        unsafe {
            let qv = vld1q_f32(qp.add(e));
            let kp0 = ktp.add(e * 8);
            acc0 = vfmaq_laneq_f32::<0>(acc0, vld1q_f32(kp0), qv);
            acc1 = vfmaq_laneq_f32::<0>(acc1, vld1q_f32(kp0.add(4)), qv);
            let kp1 = kp0.add(8);
            acc0 = vfmaq_laneq_f32::<1>(acc0, vld1q_f32(kp1), qv);
            acc1 = vfmaq_laneq_f32::<1>(acc1, vld1q_f32(kp1.add(4)), qv);
            let kp2 = kp0.add(16);
            acc0 = vfmaq_laneq_f32::<2>(acc0, vld1q_f32(kp2), qv);
            acc1 = vfmaq_laneq_f32::<2>(acc1, vld1q_f32(kp2.add(4)), qv);
            let kp3 = kp0.add(24);
            acc0 = vfmaq_laneq_f32::<3>(acc0, vld1q_f32(kp3), qv);
            acc1 = vfmaq_laneq_f32::<3>(acc1, vld1q_f32(kp3.add(4)), qv);
        }
        e += 4;
    }
    while e < dh {
        let q_b = vdupq_n_f32(q[e]);
        // SAFETY: e * 8 + 8 <= dh * 8 <= kt.len().
        unsafe {
            let kp = ktp.add(e * 8);
            acc0 = vfmaq_f32(acc0, q_b, vld1q_f32(kp));
            acc1 = vfmaq_f32(acc1, q_b, vld1q_f32(kp.add(4)));
        }
        e += 1;
    }
    let sv = vdupq_n_f32(scale);
    // SAFETY: out holds 8 floats.
    unsafe {
        vst1q_f32(out.as_mut_ptr(), vmulq_f32(acc0, sv));
        vst1q_f32(out.as_mut_ptr().add(4), vmulq_f32(acc1, sv));
    }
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
    // SAFETY: NEON is mandatory on aarch64.
    unsafe {
        attention_weighted_sum_neon(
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
#[target_feature(enable = "neon")]
fn attention_weighted_sum_neon(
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
        // Keep all 64 head-dim accumulators resident in 16 NEON Q registers across all `ki`!
        let op = out.as_mut_ptr();
        // SAFETY: out.len() == 64.
        let (
            mut a0,
            mut a1,
            mut a2,
            mut a3,
            mut a4,
            mut a5,
            mut a6,
            mut a7,
            mut a8,
            mut a9,
            mut a10,
            mut a11,
            mut a12,
            mut a13,
            mut a14,
            mut a15,
        ) = unsafe {
            (
                vld1q_f32(op),
                vld1q_f32(op.add(4)),
                vld1q_f32(op.add(8)),
                vld1q_f32(op.add(12)),
                vld1q_f32(op.add(16)),
                vld1q_f32(op.add(20)),
                vld1q_f32(op.add(24)),
                vld1q_f32(op.add(28)),
                vld1q_f32(op.add(32)),
                vld1q_f32(op.add(36)),
                vld1q_f32(op.add(40)),
                vld1q_f32(op.add(44)),
                vld1q_f32(op.add(48)),
                vld1q_f32(op.add(52)),
                vld1q_f32(op.add(56)),
                vld1q_f32(op.add(60)),
            )
        };
        for &w_raw in scores {
            let wt = vdupq_n_f32(w_raw * inv_sum);
            // SAFETY: slot < cap and kh_off + 64 <= kv_dim.
            unsafe {
                let vp = vp_base.add(slot * kv_dim + kh_off);
                a0 = vfmaq_f32(a0, vld1q_f32(vp), wt);
                a1 = vfmaq_f32(a1, vld1q_f32(vp.add(4)), wt);
                a2 = vfmaq_f32(a2, vld1q_f32(vp.add(8)), wt);
                a3 = vfmaq_f32(a3, vld1q_f32(vp.add(12)), wt);
                a4 = vfmaq_f32(a4, vld1q_f32(vp.add(16)), wt);
                a5 = vfmaq_f32(a5, vld1q_f32(vp.add(20)), wt);
                a6 = vfmaq_f32(a6, vld1q_f32(vp.add(24)), wt);
                a7 = vfmaq_f32(a7, vld1q_f32(vp.add(28)), wt);
                a8 = vfmaq_f32(a8, vld1q_f32(vp.add(32)), wt);
                a9 = vfmaq_f32(a9, vld1q_f32(vp.add(36)), wt);
                a10 = vfmaq_f32(a10, vld1q_f32(vp.add(40)), wt);
                a11 = vfmaq_f32(a11, vld1q_f32(vp.add(44)), wt);
                a12 = vfmaq_f32(a12, vld1q_f32(vp.add(48)), wt);
                a13 = vfmaq_f32(a13, vld1q_f32(vp.add(52)), wt);
                a14 = vfmaq_f32(a14, vld1q_f32(vp.add(56)), wt);
                a15 = vfmaq_f32(a15, vld1q_f32(vp.add(60)), wt);
            }
            slot += 1;
            if slot == cap {
                slot = 0;
            }
        }
        // SAFETY: out.len() == 64.
        unsafe {
            vst1q_f32(op, a0);
            vst1q_f32(op.add(4), a1);
            vst1q_f32(op.add(8), a2);
            vst1q_f32(op.add(12), a3);
            vst1q_f32(op.add(16), a4);
            vst1q_f32(op.add(20), a5);
            vst1q_f32(op.add(24), a6);
            vst1q_f32(op.add(28), a7);
            vst1q_f32(op.add(32), a8);
            vst1q_f32(op.add(36), a9);
            vst1q_f32(op.add(40), a10);
            vst1q_f32(op.add(44), a11);
            vst1q_f32(op.add(48), a12);
            vst1q_f32(op.add(52), a13);
            vst1q_f32(op.add(56), a14);
            vst1q_f32(op.add(60), a15);
        }
        return;
    }
    for &w_raw in scores {
        let wt = w_raw * inv_sum;
        let off = slot * kv_dim + kh_off;
        add_scaled_neon(out, &v_ring_layer[off..off + dh], wt);
        slot += 1;
        if slot == cap {
            slot = 0;
        }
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
    // SAFETY: NEON is mandatory on aarch64.
    unsafe { dw_conv_neon(out, bias, hist, cur, weight, frame_idx, kernel, d) }
}

#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "neon")]
fn dw_conv_neon(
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

    // Register-resident tap-inner accumulation (loads bias once, stores out once, exact FMA order!).
    if kernel <= 16 {
        let mut src_ptrs = [std::ptr::null::<f32>(); 16];
        for (tap, slot) in src_ptrs.iter_mut().enumerate().take(kernel) {
            if frame_idx + tap < km1 {
                let off = (frame_idx + tap) * d;
                assert!(off + d <= hist.len());
                *slot = unsafe { hist.as_ptr().add(off) };
            } else {
                let off = (frame_idx + tap - km1) * d;
                assert!(off + d <= cur.len());
                *slot = unsafe { cur.as_ptr().add(off) };
            }
        }
        let mut c = 0usize;
        while c + 16 <= d {
            unsafe {
                let mut o0 = vld1q_f32(bias.as_ptr().add(c));
                let mut o1 = vld1q_f32(bias.as_ptr().add(c + 4));
                let mut o2 = vld1q_f32(bias.as_ptr().add(c + 8));
                let mut o3 = vld1q_f32(bias.as_ptr().add(c + 12));
                for (tap, &sp) in src_ptrs.iter().enumerate().take(kernel) {
                    let wp = weight.as_ptr().add(tap * d);
                    o0 = vfmaq_f32(o0, vld1q_f32(sp.add(c)), vld1q_f32(wp.add(c)));
                    o1 = vfmaq_f32(o1, vld1q_f32(sp.add(c + 4)), vld1q_f32(wp.add(c + 4)));
                    o2 = vfmaq_f32(o2, vld1q_f32(sp.add(c + 8)), vld1q_f32(wp.add(c + 8)));
                    o3 = vfmaq_f32(o3, vld1q_f32(sp.add(c + 12)), vld1q_f32(wp.add(c + 12)));
                }
                vst1q_f32(out.as_mut_ptr().add(c), o0);
                vst1q_f32(out.as_mut_ptr().add(c + 4), o1);
                vst1q_f32(out.as_mut_ptr().add(c + 8), o2);
                vst1q_f32(out.as_mut_ptr().add(c + 12), o3);
            }
            c += 16;
        }
        while c + 4 <= d {
            unsafe {
                let mut o0 = vld1q_f32(bias.as_ptr().add(c));
                for (tap, &sp) in src_ptrs.iter().enumerate().take(kernel) {
                    let wp = weight.as_ptr().add(tap * d);
                    o0 = vfmaq_f32(o0, vld1q_f32(sp.add(c)), vld1q_f32(wp.add(c)));
                }
                vst1q_f32(out.as_mut_ptr().add(c), o0);
            }
            c += 4;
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
    let main = d - d % 4;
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
            // SAFETY: c + 4 <= d.
            unsafe {
                let sv = vld1q_f32(src.as_ptr().add(c));
                let wv = vld1q_f32(wt.as_ptr().add(c));
                let ov = vld1q_f32(out.as_ptr().add(c));
                vst1q_f32(out.as_mut_ptr().add(c), vfmaq_f32(ov, sv, wv));
            }
            c += 4;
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
    // SAFETY: NEON is mandatory on aarch64.
    unsafe { dw_conv_dilated_neon(out, bias, hist, cur, weight, frame_idx, kernel, dilation, d) }
}

#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "neon")]
fn dw_conv_dilated_neon(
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

    if kernel <= 16 {
        let mut src_ptrs = [std::ptr::null::<f32>(); 16];
        for (tap, slot) in src_ptrs.iter_mut().enumerate().take(kernel) {
            let pos = frame_idx + tap * dilation;
            if pos < hist_len {
                let off = pos * d;
                assert!(off + d <= hist.len());
                *slot = unsafe { hist.as_ptr().add(off) };
            } else {
                let off = (pos - hist_len) * d;
                assert!(off + d <= cur.len());
                *slot = unsafe { cur.as_ptr().add(off) };
            }
        }
        let mut c = 0usize;
        while c + 8 <= d {
            unsafe {
                let mut o0 = vld1q_f32(bias.as_ptr().add(c));
                let mut o1 = vld1q_f32(bias.as_ptr().add(c + 4));
                for (tap, &sp) in src_ptrs.iter().enumerate().take(kernel) {
                    let wp = weight.as_ptr().add(tap * d);
                    let p0 = vmulq_f32(vld1q_f32(sp.add(c)), vld1q_f32(wp.add(c)));
                    let p1 = vmulq_f32(vld1q_f32(sp.add(c + 4)), vld1q_f32(wp.add(c + 4)));
                    o0 = vaddq_f32(o0, p0);
                    o1 = vaddq_f32(o1, p1);
                }
                vst1q_f32(out.as_mut_ptr().add(c), o0);
                vst1q_f32(out.as_mut_ptr().add(c + 4), o1);
            }
            c += 8;
        }
        while c + 4 <= d {
            unsafe {
                let mut o0 = vld1q_f32(bias.as_ptr().add(c));
                for (tap, &sp) in src_ptrs.iter().enumerate().take(kernel) {
                    let wp = weight.as_ptr().add(tap * d);
                    let p0 = vmulq_f32(vld1q_f32(sp.add(c)), vld1q_f32(wp.add(c)));
                    o0 = vaddq_f32(o0, p0);
                }
                vst1q_f32(out.as_mut_ptr().add(c), o0);
            }
            c += 4;
        }
        while c < d {
            let mut acc = bias[c];
            for (tap, &sp) in src_ptrs.iter().enumerate().take(kernel) {
                let sv = unsafe { *sp.add(c) };
                acc += sv * weight[tap * d + c];
            }
            out[c] = acc;
            c += 1;
        }
        return;
    }

    out.copy_from_slice(bias);
    let main = d - d % 4;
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
            unsafe {
                let sv = vld1q_f32(src.as_ptr().add(c));
                let wv = vld1q_f32(wt.as_ptr().add(c));
                let ov = vld1q_f32(out.as_ptr().add(c));
                vst1q_f32(out.as_mut_ptr().add(c), vaddq_f32(ov, vmulq_f32(sv, wv)));
            }
            c += 4;
        }
        for c in main..d {
            out[c] += src[c] * wt[c];
        }
    }
}
