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

const MR8: usize = 4;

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

pub(crate) fn quantize_row(x: &[f32], out: &mut [i8], qmax: f32) -> (f32, f32) {
    // SAFETY: NEON is mandatory on aarch64.
    unsafe { quantize_row_neon(x, out, qmax) }
}

#[inline]
#[target_feature(enable = "neon")]
fn q4_neon(x: &[f32], i: usize, cv: float32x4_t, iv: float32x4_t, qm: i32) -> int32x4_t {
    assert!(i + 4 <= x.len());
    // SAFETY: bounds asserted above.
    let v = unsafe { vld1q_f32(x.as_ptr().add(i)) };
    let r = vcvtnq_s32_f32(vmulq_f32(vsubq_f32(v, cv), iv));
    vminq_s32(vmaxq_s32(r, vdupq_n_s32(-qm)), vdupq_n_s32(qm))
}

#[target_feature(enable = "neon")]
fn quantize_row_neon(x: &[f32], out: &mut [i8], qmax: f32) -> (f32, f32) {
    let qm = qmax as i32;
    assert_eq!(x.len(), out.len());
    let n = x.len();
    let main4 = n - n % 4;
    let mut lo = vdupq_n_f32(f32::INFINITY);
    let mut hi = vdupq_n_f32(f32::NEG_INFINITY);
    let mut bad = vdupq_n_f32(0.0);
    let zero = vdupq_n_f32(0.0);
    let mut i = 0;
    while i < main4 {
        // SAFETY: i + 4 <= n.
        let v = unsafe { vld1q_f32(x.as_ptr().add(i)) };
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
    let main16 = n - n % 16;
    let mut i = 0;
    while i < main16 {
        let a0 = vqmovn_s32(q4_neon(x, i, cv, iv, qm));
        let a1 = vqmovn_s32(q4_neon(x, i + 4, cv, iv, qm));
        let a2 = vqmovn_s32(q4_neon(x, i + 8, cv, iv, qm));
        let a3 = vqmovn_s32(q4_neon(x, i + 12, cv, iv, qm));
        let lo8 = vqmovn_s16(vcombine_s16(a0, a1));
        let hi8 = vqmovn_s16(vcombine_s16(a2, a3));
        // SAFETY: i + 16 <= n.
        unsafe { vst1q_s8(out.as_mut_ptr().add(i), vcombine_s8(lo8, hi8)) };
        i += 16;
    }
    for (o, &v) in out[main16..].iter_mut().zip(&x[main16..]) {
        *o = ((v - c) * inv).round_ties_even().clamp(-qmax, qmax) as i8;
    }
    (scale, c)
}

pub(crate) fn gemm_i8(
    w: &PackedI8,
    a: &[i8],
    sa: &[f32],
    ca: &[f32],
    rows: usize,
    out: &mut [f32],
) {
    if std::arch::is_aarch64_feature_detected!("dotprod") {
        // SAFETY: `dotprod` detected at runtime.
        unsafe { gemm_i8_dotprod(w, a, sa, ca, rows, out) };
    } else {
        scalar::gemm_i8(w, a, sa, ca, rows, out);
    }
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
            let m = (rows - r).min(MR8);
            let ar = &a[r * kp..(r + m) * kp];
            let sr = &sa[r..r + m];
            let cr = &ca[r..r + m];
            let os = &mut out[r * n + p * NR..];
            match m {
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
    for g in 0..groups {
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
    }
    store_i8_epilogue::<M>(&acc, sw, wsum, bias, sa, ca, out, ldo, ncols);
}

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
    for p in 0..w.panels() {
        let panel = w.panel(p);
        let ncols = NR.min(n - p * NR);
        // SAFETY: w.bias has panels * NR floats.
        let (b0, b1, b2, b3) = unsafe {
            let bp = w.bias.as_ptr().add(p * NR);
            (
                vld1q_f32(bp),
                vld1q_f32(bp.add(4)),
                vld1q_f32(bp.add(8)),
                vld1q_f32(bp.add(12)),
            )
        };
        let mut r = 0usize;
        // 4x16 register-blocked NEON microkernel (16 Q accumulators, 4x lower weight bandwidth,
        // 0-ULP bit-identical to 1-row loop because every (r, col) runs the exact same k=0..K FMAs).
        while r + 4 <= rows {
            let (mut a00, mut a01, mut a02, mut a03) = (b0, b1, b2, b3);
            let (mut a10, mut a11, mut a12, mut a13) = (b0, b1, b2, b3);
            let (mut a20, mut a21, mut a22, mut a23) = (b0, b1, b2, b3);
            let (mut a30, mut a31, mut a32, mut a33) = (b0, b1, b2, b3);
            let x0 = &x[r * k..(r + 1) * k];
            let x1 = &x[(r + 1) * k..(r + 2) * k];
            let x2 = &x[(r + 2) * k..(r + 3) * k];
            let x3 = &x[(r + 3) * k..(r + 4) * k];
            for kk in 0..k {
                let (w0, w1, w2, w3) = unsafe {
                    let wp = panel.as_ptr().add(kk * NR);
                    (
                        vld1q_f32(wp),
                        vld1q_f32(wp.add(4)),
                        vld1q_f32(wp.add(8)),
                        vld1q_f32(wp.add(12)),
                    )
                };
                let v0 = vdupq_n_f32(x0[kk]);
                a00 = vfmaq_f32(a00, v0, w0);
                a01 = vfmaq_f32(a01, v0, w1);
                a02 = vfmaq_f32(a02, v0, w2);
                a03 = vfmaq_f32(a03, v0, w3);
                let v1 = vdupq_n_f32(x1[kk]);
                a10 = vfmaq_f32(a10, v1, w0);
                a11 = vfmaq_f32(a11, v1, w1);
                a12 = vfmaq_f32(a12, v1, w2);
                a13 = vfmaq_f32(a13, v1, w3);
                let v2 = vdupq_n_f32(x2[kk]);
                a20 = vfmaq_f32(a20, v2, w0);
                a21 = vfmaq_f32(a21, v2, w1);
                a22 = vfmaq_f32(a22, v2, w2);
                a23 = vfmaq_f32(a23, v2, w3);
                let v3 = vdupq_n_f32(x3[kk]);
                a30 = vfmaq_f32(a30, v3, w0);
                a31 = vfmaq_f32(a31, v3, w1);
                a32 = vfmaq_f32(a32, v3, w2);
                a33 = vfmaq_f32(a33, v3, w3);
            }
            let accs = [
                (a00, a01, a02, a03),
                (a10, a11, a12, a13),
                (a20, a21, a22, a23),
                (a30, a31, a32, a33),
            ];
            for (dr, &(c0, c1, c2, c3)) in accs.iter().enumerate() {
                let dst = &mut out[(r + dr) * n + p * NR..(r + dr) * n + p * NR + ncols];
                if ncols == NR {
                    unsafe {
                        vst1q_f32(dst.as_mut_ptr(), c0);
                        vst1q_f32(dst.as_mut_ptr().add(4), c1);
                        vst1q_f32(dst.as_mut_ptr().add(8), c2);
                        vst1q_f32(dst.as_mut_ptr().add(12), c3);
                    }
                } else {
                    let mut tmp = [0.0f32; NR];
                    unsafe {
                        vst1q_f32(tmp.as_mut_ptr(), c0);
                        vst1q_f32(tmp.as_mut_ptr().add(4), c1);
                        vst1q_f32(tmp.as_mut_ptr().add(8), c2);
                        vst1q_f32(tmp.as_mut_ptr().add(12), c3);
                    }
                    dst.copy_from_slice(&tmp[..ncols]);
                }
            }
            r += 4;
        }
        while r < rows {
            let xr = &x[r * k..(r + 1) * k];
            let (mut a0, mut a1, mut a2, mut a3) = (b0, b1, b2, b3);
            for (kk, &xv) in xr.iter().enumerate() {
                let xv_v = vdupq_n_f32(xv);
                // SAFETY: kk * 16 + 16 <= panel.len().
                let (w0, w1, w2, w3) = unsafe {
                    let wp = panel.as_ptr().add(kk * NR);
                    (
                        vld1q_f32(wp),
                        vld1q_f32(wp.add(4)),
                        vld1q_f32(wp.add(8)),
                        vld1q_f32(wp.add(12)),
                    )
                };
                a0 = vfmaq_f32(a0, xv_v, w0);
                a1 = vfmaq_f32(a1, xv_v, w1);
                a2 = vfmaq_f32(a2, xv_v, w2);
                a3 = vfmaq_f32(a3, xv_v, w3);
            }
            let dst = &mut out[r * n + p * NR..r * n + p * NR + ncols];
            if ncols == NR {
                // SAFETY: ncols == 16.
                unsafe {
                    vst1q_f32(dst.as_mut_ptr(), a0);
                    vst1q_f32(dst.as_mut_ptr().add(4), a1);
                    vst1q_f32(dst.as_mut_ptr().add(8), a2);
                    vst1q_f32(dst.as_mut_ptr().add(12), a3);
                }
            } else {
                let mut tmp = [0.0f32; NR];
                // SAFETY: 16-element stack buffer.
                unsafe {
                    vst1q_f32(tmp.as_mut_ptr(), a0);
                    vst1q_f32(tmp.as_mut_ptr().add(4), a1);
                    vst1q_f32(tmp.as_mut_ptr().add(8), a2);
                    vst1q_f32(tmp.as_mut_ptr().add(12), a3);
                }
                dst.copy_from_slice(&tmp[..ncols]);
            }
            r += 1;
        }
    }
}

pub(crate) fn add_scaled(x: &mut [f32], y: &[f32], alpha: f32) {
    // SAFETY: NEON is mandatory on aarch64.
    unsafe { add_scaled_neon(x, y, alpha) }
}

#[target_feature(enable = "neon")]
fn add_scaled_neon(x: &mut [f32], y: &[f32], alpha: f32) {
    let n = x.len().min(y.len());
    let av = vdupq_n_f32(alpha);
    let main = n - n % 4;
    let mut i = 0;
    while i < main {
        // SAFETY: i + 4 <= n.
        unsafe {
            let xv = vld1q_f32(x.as_ptr().add(i));
            let yv = vld1q_f32(y.as_ptr().add(i));
            vst1q_f32(x.as_mut_ptr().add(i), vfmaq_f32(xv, yv, av));
        }
        i += 4;
    }
    for j in main..n {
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

pub(crate) fn silu_inplace(x: &mut [f32]) {
    // SAFETY: NEON is mandatory on aarch64.
    unsafe { silu_neon(x) }
}

#[target_feature(enable = "neon")]
fn silu_neon(x: &mut [f32]) {
    let one = vdupq_n_f32(1.0);
    let mut chunks = x.chunks_exact_mut(4);
    for c in &mut chunks {
        // SAFETY: c.len() == 4.
        unsafe {
            let v = vld1q_f32(c.as_ptr());
            let y = vdivq_f32(v, vaddq_f32(one, exp4(vnegq_f32(v))));
            vst1q_f32(c.as_mut_ptr(), y);
        }
    }
    scalar::silu_inplace(chunks.into_remainder());
}

pub(crate) fn glu(a: &[f32], d: usize, out: &mut [f32]) {
    // SAFETY: NEON is mandatory on aarch64.
    unsafe { glu_neon(a, d, out) }
}

#[target_feature(enable = "neon")]
fn glu_neon(a: &[f32], d: usize, out: &mut [f32]) {
    let one = vdupq_n_f32(1.0);
    let main = d - d % 4;
    for (ar, or) in a.chunks_exact(2 * d).zip(out.chunks_exact_mut(d)) {
        let mut c = 0;
        while c < main {
            // SAFETY: c + 4 <= d.
            unsafe {
                let v = vld1q_f32(ar.as_ptr().add(c));
                let g = vld1q_f32(ar.as_ptr().add(d + c));
                let s = vdivq_f32(one, vaddq_f32(one, exp4(vnegq_f32(g))));
                vst1q_f32(or.as_mut_ptr().add(c), vmulq_f32(v, s));
            }
            c += 4;
        }
        for c in main..d {
            or[c] = ar[c] * (1.0 / (1.0 + scalar::exp_approx(-ar[d + c])));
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
                for i in (0..d).step_by(4) {
                    // SAFETY: i + 4 <= d.
                    unsafe {
                        let c = vsubq_f32(vld1q_f32(xr.as_ptr().add(i)), mv);
                        let y = vfmaq_f32(
                            vld1q_f32(bv.as_ptr().add(i)),
                            vmulq_f32(c, inv),
                            vld1q_f32(gv.as_ptr().add(i)),
                        );
                        vst1q_f32(or.as_mut_ptr().add(i), y);
                    }
                }
            }
            _ => {
                for i in (0..d).step_by(4) {
                    // SAFETY: i + 4 <= d.
                    unsafe {
                        let c = vsubq_f32(vld1q_f32(xr.as_ptr().add(i)), mv);
                        vst1q_f32(or.as_mut_ptr().add(i), vmulq_f32(c, inv));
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
    for (e, &qv) in q.iter().enumerate() {
        let q_b = vdupq_n_f32(qv);
        // SAFETY: e * 8 + 8 <= dh * 8 <= kt.len().
        unsafe {
            let kp = kt.as_ptr().add(e * 8);
            acc0 = vfmaq_f32(acc0, q_b, vld1q_f32(kp));
            acc1 = vfmaq_f32(acc1, q_b, vld1q_f32(kp.add(4)));
        }
    }
    let sv = vdupq_n_f32(scale);
    // SAFETY: out holds 8 floats.
    unsafe {
        vst1q_f32(out.as_mut_ptr(), vmulq_f32(acc0, sv));
        vst1q_f32(out.as_mut_ptr().add(4), vmulq_f32(acc1, sv));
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
    let km1 = kernel - 1;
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
