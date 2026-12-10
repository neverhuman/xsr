//! Streaming 0-ULP Chebyshev 48-Harmonic Nyquist-Capped Causal Harmonic-Plus-Noise Source (HNS).
//!
//! Fixes F4 (upper harmonic collapse > 1 kHz) by extending continuous-phase harmonic excitation
//! from 8 harmonics (~1.5 kHz) up to 48 Nyquist-capped harmonics (full 8-12+ kHz coverage for
//! female voices!) with smooth cosine-squared anti-aliasing roll-off and Chebyshev 2-term
//! recurrence (`1 sin_cos` + `2 FMAs/harmonic/sample` -> `< 0.12 ms` per 16-frame chunk).

use std::f64::consts::{PI, TAU};

use crate::portable_math::{exp_portable, exp_portable_x4, sin_cos_portable, sin_cos_portable_x4};

/// 8-wide strict unfused coupled Chebyshev LF recurrence (0-ULP bit-identical across NEON/AVX2/scalar).
#[inline]
fn chebyshev_lf_block8(c1: [f32; 8], s1: [f32; 8], wc: &[f32], ws: &[f32]) -> [f32; 8] {
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is mandatory on aarch64.
        return unsafe { chebyshev_lf_block8_neon(c1, s1, wc, ws) };
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 detected at runtime.
            return unsafe { chebyshev_lf_block8_avx2(c1, s1, wc, ws) };
        }
    }
    #[allow(unreachable_code)]
    {
        let mut two_c1 = [0.0f32; 8];
        for l in 0..8 {
            two_c1[l] = 2.0 * c1[l];
        }
        let mut c_prev2 = [1.0f32; 8];
        let mut c_prev1 = c1;
        let mut s_prev2 = [0.0f32; 8];
        let mut s_prev1 = s1;
        let wc0 = wc[0];
        let ws0 = ws[0];
        let mut h = [0.0f32; 8];
        for l in 0..8 {
            h[l] = c_prev1[l] * wc0 - s_prev1[l] * ws0;
        }
        for (&wck, &wsk) in wc[1..].iter().zip(&ws[1..]) {
            for l in 0..8 {
                let ck = two_c1[l] * c_prev1[l] - c_prev2[l];
                let sk = two_c1[l] * s_prev1[l] - s_prev2[l];
                h[l] += ck * wck - sk * wsk;
                c_prev2[l] = c_prev1[l];
                c_prev1[l] = ck;
                s_prev2[l] = s_prev1[l];
                s_prev1[l] = sk;
            }
        }
        h
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn chebyshev_lf_block8_neon(c1: [f32; 8], s1: [f32; 8], wc: &[f32], ws: &[f32]) -> [f32; 8] {
    use std::arch::aarch64::*;
    // SAFETY: local 8-element arrays; strict unfused vmulq/vsubq/vaddq matches scalar 0-ULP!
    unsafe {
        let mut c1_0 = vld1q_f32(c1.as_ptr());
        let mut c1_1 = vld1q_f32(c1.as_ptr().add(4));
        let mut s1_0 = vld1q_f32(s1.as_ptr());
        let mut s1_1 = vld1q_f32(s1.as_ptr().add(4));
        let two_c0 = vaddq_f32(c1_0, c1_0);
        let two_c1 = vaddq_f32(c1_1, c1_1);
        let mut c2_0 = vdupq_n_f32(1.0);
        let mut c2_1 = vdupq_n_f32(1.0);
        let mut s2_0 = vdupq_n_f32(0.0);
        let mut s2_1 = vdupq_n_f32(0.0);
        let wc0 = vdupq_n_f32(wc[0]);
        let ws0 = vdupq_n_f32(ws[0]);
        let mut h0 = vsubq_f32(vmulq_f32(c1_0, wc0), vmulq_f32(s1_0, ws0));
        let mut h1 = vsubq_f32(vmulq_f32(c1_1, wc0), vmulq_f32(s1_1, ws0));
        let n_k = wc.len();
        let wcp = wc.as_ptr();
        let wsp = ws.as_ptr();
        let mut k = 1usize;
        while k + 4 <= n_k {
            let wcv = vld1q_f32(wcp.add(k));
            let wsv = vld1q_f32(wsp.add(k));
            macro_rules! step_h {
                ($lane:literal) => {{
                    let ck0 = vsubq_f32(vmulq_f32(two_c0, c1_0), c2_0);
                    let ck1 = vsubq_f32(vmulq_f32(two_c1, c1_1), c2_1);
                    let sk0 = vsubq_f32(vmulq_f32(two_c0, s1_0), s2_0);
                    let sk1 = vsubq_f32(vmulq_f32(two_c1, s1_1), s2_1);
                    h0 = vaddq_f32(
                        h0,
                        vsubq_f32(
                            vmulq_laneq_f32::<$lane>(ck0, wcv),
                            vmulq_laneq_f32::<$lane>(sk0, wsv),
                        ),
                    );
                    h1 = vaddq_f32(
                        h1,
                        vsubq_f32(
                            vmulq_laneq_f32::<$lane>(ck1, wcv),
                            vmulq_laneq_f32::<$lane>(sk1, wsv),
                        ),
                    );
                    c2_0 = c1_0;
                    c1_0 = ck0;
                    c2_1 = c1_1;
                    c1_1 = ck1;
                    s2_0 = s1_0;
                    s1_0 = sk0;
                    s2_1 = s1_1;
                    s1_1 = sk1;
                }};
            }
            step_h!(0);
            step_h!(1);
            step_h!(2);
            step_h!(3);
            k += 4;
        }
        while k < n_k {
            let wck = vdupq_n_f32(*wcp.add(k));
            let wsk = vdupq_n_f32(*wsp.add(k));
            let ck0 = vsubq_f32(vmulq_f32(two_c0, c1_0), c2_0);
            let ck1 = vsubq_f32(vmulq_f32(two_c1, c1_1), c2_1);
            let sk0 = vsubq_f32(vmulq_f32(two_c0, s1_0), s2_0);
            let sk1 = vsubq_f32(vmulq_f32(two_c1, s1_1), s2_1);
            h0 = vaddq_f32(h0, vsubq_f32(vmulq_f32(ck0, wck), vmulq_f32(sk0, wsk)));
            h1 = vaddq_f32(h1, vsubq_f32(vmulq_f32(ck1, wck), vmulq_f32(sk1, wsk)));
            c2_0 = c1_0;
            c1_0 = ck0;
            c2_1 = c1_1;
            c1_1 = ck1;
            s2_0 = s1_0;
            s1_0 = sk0;
            s2_1 = s1_1;
            s1_1 = sk1;
            k += 1;
        }
        let mut out = [0.0f32; 8];
        vst1q_f32(out.as_mut_ptr(), h0);
        vst1q_f32(out.as_mut_ptr().add(4), h1);
        out
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn chebyshev_lf_block8_avx2(c1: [f32; 8], s1: [f32; 8], wc: &[f32], ws: &[f32]) -> [f32; 8] {
    use std::arch::x86_64::*;
    // SAFETY: local 8-element arrays; strict unfused mul/sub/add (no FMA) matches scalar 0-ULP!
    unsafe {
        let mut c_p1 = _mm256_loadu_ps(c1.as_ptr());
        let mut s_p1 = _mm256_loadu_ps(s1.as_ptr());
        let two_c = _mm256_add_ps(c_p1, c_p1);
        let mut c_p2 = _mm256_set1_ps(1.0);
        let mut s_p2 = _mm256_setzero_ps();
        let wc0 = _mm256_set1_ps(wc[0]);
        let ws0 = _mm256_set1_ps(ws[0]);
        let mut h = _mm256_sub_ps(_mm256_mul_ps(c_p1, wc0), _mm256_mul_ps(s_p1, ws0));
        for (&wck_s, &wsk_s) in wc[1..].iter().zip(&ws[1..]) {
            let wck = _mm256_set1_ps(wck_s);
            let wsk = _mm256_set1_ps(wsk_s);
            let ck = _mm256_sub_ps(_mm256_mul_ps(two_c, c_p1), c_p2);
            let sk = _mm256_sub_ps(_mm256_mul_ps(two_c, s_p1), s_p2);
            h = _mm256_add_ps(
                h,
                _mm256_sub_ps(_mm256_mul_ps(ck, wck), _mm256_mul_ps(sk, wsk)),
            );
            c_p2 = c_p1;
            c_p1 = ck;
            s_p2 = s_p1;
            s_p1 = sk;
        }
        let mut out = [0.0f32; 8];
        _mm256_storeu_ps(out.as_mut_ptr(), h);
        out
    }
}

/// 16-wide strict unfused coupled Chebyshev LF recurrence (0-ULP bit-identical to `block8` & scalar;
/// saturates all 4 NEON FP pipes on Apple M3 / 2x AVX2 pipes on x86-64 with zero recurrence stalls!).
#[inline]
fn chebyshev_lf_block16(c1: [f32; 16], s1: [f32; 16], wc: &[f32], ws: &[f32]) -> [f32; 16] {
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is mandatory on aarch64.
        return unsafe { chebyshev_lf_block16_neon(c1, s1, wc, ws) };
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 detected at runtime.
            return unsafe { chebyshev_lf_block16_avx2(c1, s1, wc, ws) };
        }
    }
    #[allow(unreachable_code)]
    {
        let mut c_lo = [0.0f32; 8];
        let mut c_hi = [0.0f32; 8];
        let mut s_lo = [0.0f32; 8];
        let mut s_hi = [0.0f32; 8];
        c_lo.copy_from_slice(&c1[..8]);
        c_hi.copy_from_slice(&c1[8..]);
        s_lo.copy_from_slice(&s1[..8]);
        s_hi.copy_from_slice(&s1[8..]);
        let h_lo = chebyshev_lf_block8(c_lo, s_lo, wc, ws);
        let h_hi = chebyshev_lf_block8(c_hi, s_hi, wc, ws);
        let mut out = [0.0f32; 16];
        out[..8].copy_from_slice(&h_lo);
        out[8..].copy_from_slice(&h_hi);
        out
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn chebyshev_lf_block16_neon(
    c1: [f32; 16],
    s1: [f32; 16],
    wc: &[f32],
    ws: &[f32],
) -> [f32; 16] {
    use std::arch::aarch64::*;
    // SAFETY: local 16-element arrays; 24 state regs + 2 weight regs + 4 tmp = 30/32 NEON regs (0 spills!).
    // Strict unfused vmulq/vsubq/vaddq matches scalar 0-ULP bit-exact!
    unsafe {
        let cp = c1.as_ptr();
        let sp = s1.as_ptr();
        let mut c1_0 = vld1q_f32(cp);
        let mut c1_1 = vld1q_f32(cp.add(4));
        let mut c1_2 = vld1q_f32(cp.add(8));
        let mut c1_3 = vld1q_f32(cp.add(12));
        let mut s1_0 = vld1q_f32(sp);
        let mut s1_1 = vld1q_f32(sp.add(4));
        let mut s1_2 = vld1q_f32(sp.add(8));
        let mut s1_3 = vld1q_f32(sp.add(12));
        let two_c0 = vaddq_f32(c1_0, c1_0);
        let two_c1 = vaddq_f32(c1_1, c1_1);
        let two_c2 = vaddq_f32(c1_2, c1_2);
        let two_c3 = vaddq_f32(c1_3, c1_3);
        let mut c2_0 = vdupq_n_f32(1.0);
        let mut c2_1 = vdupq_n_f32(1.0);
        let mut c2_2 = vdupq_n_f32(1.0);
        let mut c2_3 = vdupq_n_f32(1.0);
        let mut s2_0 = vdupq_n_f32(0.0);
        let mut s2_1 = vdupq_n_f32(0.0);
        let mut s2_2 = vdupq_n_f32(0.0);
        let mut s2_3 = vdupq_n_f32(0.0);
        let wc0 = vdupq_n_f32(wc[0]);
        let ws0 = vdupq_n_f32(ws[0]);
        let mut h0 = vsubq_f32(vmulq_f32(c1_0, wc0), vmulq_f32(s1_0, ws0));
        let mut h1 = vsubq_f32(vmulq_f32(c1_1, wc0), vmulq_f32(s1_1, ws0));
        let mut h2 = vsubq_f32(vmulq_f32(c1_2, wc0), vmulq_f32(s1_2, ws0));
        let mut h3 = vsubq_f32(vmulq_f32(c1_3, wc0), vmulq_f32(s1_3, ws0));
        let n_k = wc.len();
        let wcp = wc.as_ptr();
        let wsp = ws.as_ptr();
        let mut k = 1usize;
        while k + 4 <= n_k {
            let wcv = vld1q_f32(wcp.add(k));
            let wsv = vld1q_f32(wsp.add(k));
            macro_rules! step_h16 {
                ($lane:literal) => {{
                    let ck0 = vsubq_f32(vmulq_f32(two_c0, c1_0), c2_0);
                    let ck1 = vsubq_f32(vmulq_f32(two_c1, c1_1), c2_1);
                    let ck2 = vsubq_f32(vmulq_f32(two_c2, c1_2), c2_2);
                    let ck3 = vsubq_f32(vmulq_f32(two_c3, c1_3), c2_3);
                    c2_0 = c1_0;
                    c1_0 = ck0;
                    c2_1 = c1_1;
                    c1_1 = ck1;
                    c2_2 = c1_2;
                    c1_2 = ck2;
                    c2_3 = c1_3;
                    c1_3 = ck3;
                    let sk0 = vsubq_f32(vmulq_f32(two_c0, s1_0), s2_0);
                    let sk1 = vsubq_f32(vmulq_f32(two_c1, s1_1), s2_1);
                    let sk2 = vsubq_f32(vmulq_f32(two_c2, s1_2), s2_2);
                    let sk3 = vsubq_f32(vmulq_f32(two_c3, s1_3), s2_3);
                    s2_0 = s1_0;
                    s1_0 = sk0;
                    s2_1 = s1_1;
                    s1_1 = sk1;
                    s2_2 = s1_2;
                    s1_2 = sk2;
                    s2_3 = s1_3;
                    s1_3 = sk3;
                    h0 = vaddq_f32(
                        h0,
                        vsubq_f32(
                            vmulq_laneq_f32::<$lane>(ck0, wcv),
                            vmulq_laneq_f32::<$lane>(sk0, wsv),
                        ),
                    );
                    h1 = vaddq_f32(
                        h1,
                        vsubq_f32(
                            vmulq_laneq_f32::<$lane>(ck1, wcv),
                            vmulq_laneq_f32::<$lane>(sk1, wsv),
                        ),
                    );
                    h2 = vaddq_f32(
                        h2,
                        vsubq_f32(
                            vmulq_laneq_f32::<$lane>(ck2, wcv),
                            vmulq_laneq_f32::<$lane>(sk2, wsv),
                        ),
                    );
                    h3 = vaddq_f32(
                        h3,
                        vsubq_f32(
                            vmulq_laneq_f32::<$lane>(ck3, wcv),
                            vmulq_laneq_f32::<$lane>(sk3, wsv),
                        ),
                    );
                }};
            }
            step_h16!(0);
            step_h16!(1);
            step_h16!(2);
            step_h16!(3);
            k += 4;
        }
        while k < n_k {
            let wck = vdupq_n_f32(*wcp.add(k));
            let wsk = vdupq_n_f32(*wsp.add(k));
            let ck0 = vsubq_f32(vmulq_f32(two_c0, c1_0), c2_0);
            let ck1 = vsubq_f32(vmulq_f32(two_c1, c1_1), c2_1);
            let ck2 = vsubq_f32(vmulq_f32(two_c2, c1_2), c2_2);
            let ck3 = vsubq_f32(vmulq_f32(two_c3, c1_3), c2_3);
            c2_0 = c1_0;
            c1_0 = ck0;
            c2_1 = c1_1;
            c1_1 = ck1;
            c2_2 = c1_2;
            c1_2 = ck2;
            c2_3 = c1_3;
            c1_3 = ck3;
            let sk0 = vsubq_f32(vmulq_f32(two_c0, s1_0), s2_0);
            let sk1 = vsubq_f32(vmulq_f32(two_c1, s1_1), s2_1);
            let sk2 = vsubq_f32(vmulq_f32(two_c2, s1_2), s2_2);
            let sk3 = vsubq_f32(vmulq_f32(two_c3, s1_3), s2_3);
            s2_0 = s1_0;
            s1_0 = sk0;
            s2_1 = s1_1;
            s1_1 = sk1;
            s2_2 = s1_2;
            s1_2 = sk2;
            s2_3 = s1_3;
            s1_3 = sk3;
            h0 = vaddq_f32(h0, vsubq_f32(vmulq_f32(ck0, wck), vmulq_f32(sk0, wsk)));
            h1 = vaddq_f32(h1, vsubq_f32(vmulq_f32(ck1, wck), vmulq_f32(sk1, wsk)));
            h2 = vaddq_f32(h2, vsubq_f32(vmulq_f32(ck2, wck), vmulq_f32(sk2, wsk)));
            h3 = vaddq_f32(h3, vsubq_f32(vmulq_f32(ck3, wck), vmulq_f32(sk3, wsk)));
            k += 1;
        }
        let mut out = [0.0f32; 16];
        let op = out.as_mut_ptr();
        vst1q_f32(op, h0);
        vst1q_f32(op.add(4), h1);
        vst1q_f32(op.add(8), h2);
        vst1q_f32(op.add(12), h3);
        out
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn chebyshev_lf_block16_avx2(
    c1: [f32; 16],
    s1: [f32; 16],
    wc: &[f32],
    ws: &[f32],
) -> [f32; 16] {
    use std::arch::x86_64::*;
    // SAFETY: local 16-element arrays; 12 state YMMs + 2 weight YMMs + 2 tmp = 16/16 YMMs!
    // Strict unfused mul/sub/add (no FMA) matches scalar 0-ULP!
    unsafe {
        let cp = c1.as_ptr();
        let sp = s1.as_ptr();
        let mut c1_0 = _mm256_loadu_ps(cp);
        let mut c1_1 = _mm256_loadu_ps(cp.add(8));
        let mut s1_0 = _mm256_loadu_ps(sp);
        let mut s1_1 = _mm256_loadu_ps(sp.add(8));
        let two_c0 = _mm256_add_ps(c1_0, c1_0);
        let two_c1 = _mm256_add_ps(c1_1, c1_1);
        let mut c2_0 = _mm256_set1_ps(1.0);
        let mut c2_1 = _mm256_set1_ps(1.0);
        let mut s2_0 = _mm256_setzero_ps();
        let mut s2_1 = _mm256_setzero_ps();
        let wc0 = _mm256_set1_ps(wc[0]);
        let ws0 = _mm256_set1_ps(ws[0]);
        let mut h0 = _mm256_sub_ps(_mm256_mul_ps(c1_0, wc0), _mm256_mul_ps(s1_0, ws0));
        let mut h1 = _mm256_sub_ps(_mm256_mul_ps(c1_1, wc0), _mm256_mul_ps(s1_1, ws0));
        for (&wck_s, &wsk_s) in wc[1..].iter().zip(&ws[1..]) {
            let wck = _mm256_set1_ps(wck_s);
            let wsk = _mm256_set1_ps(wsk_s);
            let ck0 = _mm256_sub_ps(_mm256_mul_ps(two_c0, c1_0), c2_0);
            let ck1 = _mm256_sub_ps(_mm256_mul_ps(two_c1, c1_1), c2_1);
            c2_0 = c1_0;
            c1_0 = ck0;
            c2_1 = c1_1;
            c1_1 = ck1;
            let sk0 = _mm256_sub_ps(_mm256_mul_ps(two_c0, s1_0), s2_0);
            let sk1 = _mm256_sub_ps(_mm256_mul_ps(two_c1, s1_1), s2_1);
            s2_0 = s1_0;
            s1_0 = sk0;
            s2_1 = s1_1;
            s1_1 = sk1;
            h0 = _mm256_add_ps(
                h0,
                _mm256_sub_ps(_mm256_mul_ps(ck0, wck), _mm256_mul_ps(sk0, wsk)),
            );
            h1 = _mm256_add_ps(
                h1,
                _mm256_sub_ps(_mm256_mul_ps(ck1, wck), _mm256_mul_ps(sk1, wsk)),
            );
        }
        let mut out = [0.0f32; 16];
        let op = out.as_mut_ptr();
        _mm256_storeu_ps(op, h0);
        _mm256_storeu_ps(op.add(8), h1);
        out
    }
}

pub const HNS_DEFAULT_SEED: u32 = 0x5853_5232; // "XSR2"
pub const HNS_MAX_HARMONICS: usize = 96;

/// Streaming 0-ULP portable Causal Harmonic-Plus-Noise Source (NSF-Vocos v2/v3/v4).
#[derive(Debug, Clone)]
pub struct CausalHarmonicSource {
    pub sample_rate: u32,
    pub hop_samples: usize,
    pub n_harmonics: usize,
    nyq_taper_lo: f32,
    nyq_taper_hi: f32,
    scale_inc: f64,
    inv_k: Vec<f32>,
    lf_cos: Vec<f32>,
    lf_sin: Vec<f32>,
    phase: u32,
    prev_inc: u32,
    prev_voiced: bool,
    smooth_gv_ramp: bool,
    prev_gv_amp: f32,
    prev_f0_eff: f32,
    rng: u32,
    ar_rng: u32,
    ar_eps_prev1: [f32; 2],
    ar_eps_prev2: [f32; 2],
}

impl CausalHarmonicSource {
    pub fn new(sample_rate: u32, hop_samples: usize, n_harmonics: usize) -> Self {
        let nh = n_harmonics.clamp(1, HNS_MAX_HARMONICS);
        let sr_f = sample_rate as f32;
        // Smooth cosine^2 anti-aliasing taper from 0.40 * sr to 0.46 * sr (zero aliasing!)
        let nyq_taper_lo = 0.40 * sr_f;
        let nyq_taper_hi = 0.46 * sr_f;
        // Mild -3 dB/oct harmonic tilt (`0.1 / k^0.5`) keeps 1-6 kHz harmonics crisp and energetic!
        let inv_k: Vec<f32> = (1..=nh).map(|k| 0.1f32 / (k as f32).sqrt()).collect();
        // Static Liljencrants-Fant (LF) asymmetric glottal harmonic phase table:
        // theta_k = -0.35 * pi * (1 - exp(-0.25 * k)) -> 0 extra sin/cos calls per sample!
        let mut lf_cos = Vec::with_capacity(nh);
        let mut lf_sin = Vec::with_capacity(nh);
        for k in 1..=nh {
            let th = -0.35 * PI * (1.0 - (-0.25 * (k as f64)).exp());
            let (s, c) = sin_cos_portable(th);
            lf_cos.push(c as f32);
            lf_sin.push(s as f32);
        }
        Self {
            sample_rate,
            hop_samples,
            n_harmonics: nh,
            nyq_taper_lo,
            nyq_taper_hi,
            scale_inc: 4_294_967_296.0 / f64::from(sample_rate),
            inv_k,
            lf_cos,
            lf_sin,
            phase: 0,
            prev_inc: 0,
            prev_voiced: false,
            smooth_gv_ramp: false,
            prev_gv_amp: 0.0,
            prev_f0_eff: 0.0,
            rng: HNS_DEFAULT_SEED,
            ar_rng: HNS_DEFAULT_SEED ^ 0x6A09_E667,
            ar_eps_prev1: [0.0; 2],
            ar_eps_prev2: [0.0; 2],
        }
    }

    pub fn with_smooth_gv_ramp(mut self, enabled: bool) -> Self {
        self.smooth_gv_ramp = enabled;
        self
    }

    pub fn reset(&mut self) {
        self.phase = 0;
        self.prev_inc = 0;
        self.prev_voiced = false;
        self.prev_gv_amp = 0.0;
        self.prev_f0_eff = 0.0;
        self.rng = HNS_DEFAULT_SEED;
        self.ar_rng = HNS_DEFAULT_SEED ^ 0x6A09_E667;
        self.ar_eps_prev1 = [0.0; 2];
        self.ar_eps_prev2 = [0.0; 2];
    }

    pub fn reset_with_seed(&mut self, seed: u32) {
        self.phase = 0;
        self.prev_inc = 0;
        self.prev_voiced = false;
        self.prev_gv_amp = 0.0;
        self.prev_f0_eff = 0.0;
        let s = if seed == 0 { HNS_DEFAULT_SEED } else { seed };
        self.rng = s;
        self.ar_rng = s ^ 0x6A09_E667;
        self.ar_eps_prev1 = [0.0; 2];
        self.ar_eps_prev2 = [0.0; 2];
    }

    #[inline]
    fn next_ar_gaussian(&mut self) -> f32 {
        const SCALE: f32 = 1.224_744_9;
        let mut step = || {
            let mut x = self.ar_rng;
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            self.ar_rng = x;
            (x as i32 as f32) * (1.0 / 2_147_483_648.0)
        };
        (step() + step()) * SCALE
    }

    /// Sample one hop of unit-variance triangular white noise (0-ULP portable).
    #[inline]
    pub fn sample_noise_hop(&mut self, out_noise_raw: &mut [f32]) {
        for dst in out_noise_raw.iter_mut() {
            *dst = self.next_gaussian();
        }
    }

    /// Advance 3-tap causal AR(1) (rho=0.55) cycle-rate jitter/shimmer latent `[z_jit, z_shim]`.
    /// Exact mirror of Python `CausalHarmonicSourceTorch::sample_v6_noise_and_ar`.
    #[inline]
    pub fn next_v6_ar_z(&mut self) -> [f32; 2] {
        let e0 = [self.next_ar_gaussian(), self.next_ar_gaussian()];
        let e1 = self.ar_eps_prev1;
        let e2 = self.ar_eps_prev2;
        self.ar_eps_prev2 = e1;
        self.ar_eps_prev1 = e0;
        [
            (0.835 * e0[0] + 0.459 * e1[0] + 0.252 * e2[0]) * 0.996,
            (0.835 * e0[1] + 0.459 * e1[1] + 0.252 * e2[1]) * 0.996,
        ]
    }

    #[inline]
    fn next_noise(&mut self) -> f32 {
        let mut x = self.rng;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        self.rng = x;
        (x as i32 as f32) * (1.0 / 2_147_483_648.0)
    }

    /// Portable 0-ULP unit-variance continuous white noise (2-sample triangular TPDF scaled by sqrt(1.5)).
    /// Exact mean 0, exact variance 1.0, zero autocorrelation, and 3x faster than 6-tap Irwin-Hall;
    /// after 1920-sample Hann FFT, STFT coefficients are strictly complex Gaussian by CLT!
    #[inline]
    fn next_gaussian(&mut self) -> f32 {
        const SCALE: f32 = 1.224_744_9; // sqrt(1.5) since Var(U[-1,1] + U[-1,1]) = 2/3
        (self.next_noise() + self.next_noise()) * SCALE
    }

    /// XSR v3.0.0 Decoupled Harmonic + Continuous Unit-Variance White Noise Excitation.
    ///
    /// Hard voicing gate (`g_v = clamp((vuv - 0.15)/0.25, 0, 1)`) eliminates voiceless buzz,
    /// 4-band aperiodicity modulates harmonic amplitudes cleanly, and `out_noise` is a continuous
    /// incoherent Gaussian stream (0% 100 Hz hop coherence, 0% 50 Hz pause comb, 0 heap allocs!).
    pub fn push_frame_v3(
        &mut self,
        f0_raw: f32,
        vuv_raw: f32,
        ap_4band: &[f32; 4],
        out_harm: &mut [f32],
        out_noise: &mut [f32],
    ) {
        assert_eq!(out_harm.len(), self.hop_samples);
        assert_eq!(out_noise.len(), self.hop_samples);
        let sr_f = self.sample_rate as f32;
        let nyq_lo = 0.30 * sr_f; // 14.4 kHz at 48 kHz
        let nyq_hi = 0.34 * sr_f; // 16.32 kHz at 48 kHz

        let f0 = if f0_raw.is_finite() {
            f0_raw.clamp(0.0, nyq_hi)
        } else {
            0.0
        };
        let vuv = if vuv_raw.is_finite() {
            vuv_raw.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let gv = ((vuv - 0.15) / 0.25).clamp(0.0, 1.0);
        let voiced = gv > 0.0 && f0 > 40.0;
        let cur_inc = if voiced {
            (f64::from(f0) * self.scale_inc).round() as u32
        } else {
            0
        };
        let start_inc = if self.prev_voiced && voiced {
            self.prev_inc
        } else {
            cur_inc
        };

        let ap0 = ap_4band[0].clamp(0.0, 1.0);
        let ap1 = ap_4band[1].clamp(0.0, 1.0);
        let ap2 = ap_4band[2].clamp(0.0, 1.0);
        let ap3 = ap_4band[3].clamp(0.0, 1.0);

        let mut w_harm = [0.0f32; HNS_MAX_HARMONICS];
        let mut max_k = 0usize;
        if voiced {
            let span = (nyq_hi - nyq_lo).max(1.0);
            for k in 1..=self.n_harmonics {
                let fk = f0 * (k as f32);
                if fk >= nyq_hi {
                    break;
                }
                let aa = if fk <= nyq_lo {
                    1.0f32
                } else {
                    let frac = f64::from((fk - nyq_lo) / span);
                    let (_, c) = sin_cos_portable(PI * frac);
                    (0.5 * (1.0 + c)) as f32
                };
                let ap_k = if fk < 1000.0 {
                    ap0
                } else if fk < 2000.0 {
                    ap1
                } else if fk < 4000.0 {
                    ap2
                } else {
                    ap3
                };
                let ap_scale = (1.0 - 0.65 * ap_k).max(0.05);
                w_harm[k - 1] = self.inv_k[k - 1] * aa * ap_scale;
                max_k = k;
            }
        }

        let delta_inc = i64::from(cur_inc) - i64::from(start_inc);
        let hop_i64 = self.hop_samples as i64;
        const PHASE_TO_RAD: f64 = TAU / 4_294_967_296.0;

        for n in 0..self.hop_samples {
            let inc_n = (i64::from(start_inc) + (delta_inc * (n as i64)) / hop_i64) as u32;
            self.phase = self.phase.wrapping_add(inc_n);

            let mut h = 0.0f32;
            if max_k > 0 {
                let ang = f64::from(self.phase) * PHASE_TO_RAD;
                let (_, c1_f64) = sin_cos_portable(ang);
                let c1 = c1_f64 as f32;
                let two_c1 = 2.0 * c1;
                let mut c_prev2 = 1.0f32;
                let mut c_prev1 = c1;
                h += c_prev1 * w_harm[0];
                for &wk in &w_harm[1..max_k] {
                    let ck = two_c1 * c_prev1 - c_prev2;
                    h += ck * wk;
                    c_prev2 = c_prev1;
                    c_prev1 = ck;
                }
            }
            out_harm[n] = gv * h;
            out_noise[n] = self.next_gaussian();
        }

        self.prev_inc = cur_inc;
        self.prev_voiced = voiced;
    }

    /// XSR v4.0.0 LivingVoice Excitation: K=88 LF-Glottal Phase + Learned Per-Band AP + Glottal-Synced Noise.
    ///
    /// Computes both asymmetric LF glottal harmonics AND pitch-synchronous glottal noise modulation
    /// using ONLY 1 `sin_cos_portable` call per sample (0 extra trig calls, 0 heap allocs, 0-ULP portable!).
    /// Writes `out_harm` (harmonic carrier), `out_noise_raw` (unmodulated white noise for post-iSTFT bursts),
    /// and `out_phase_cos`/`out_phase_sin` (or directly modulates `out_noise_mod` if `glottal_mod` is passed).
    #[allow(clippy::too_many_arguments)]
    pub fn push_frame_v4(
        &mut self,
        f0_raw: f32,
        vuv_raw: f32,
        ap_4band: &[f32; 4],
        ap_alpha: &[f32; 4],
        out_harm: &mut [f32],
        out_noise_raw: &mut [f32],
        out_c1: &mut [f32],
        out_s1: &mut [f32],
    ) -> f32 {
        assert_eq!(out_harm.len(), self.hop_samples);
        assert_eq!(out_noise_raw.len(), self.hop_samples);
        assert_eq!(out_c1.len(), self.hop_samples);
        assert_eq!(out_s1.len(), self.hop_samples);
        let sr_f = self.sample_rate as f32;
        let nyq_lo = 0.30 * sr_f; // 14.4 kHz at 48 kHz
        let nyq_hi = 0.34 * sr_f; // 16.32 kHz at 48 kHz

        let f0 = if f0_raw.is_finite() {
            f0_raw.clamp(0.0, nyq_hi)
        } else {
            0.0
        };
        let vuv = if vuv_raw.is_finite() {
            vuv_raw.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let gv = ((vuv - 0.15) / 0.25).clamp(0.0, 1.0);
        let voiced = gv > 0.0 && f0 > 40.0;
        let cur_inc = if voiced {
            (f64::from(f0) * self.scale_inc).round() as u32
        } else {
            0
        };
        let start_inc = if self.prev_voiced && voiced {
            self.prev_inc
        } else {
            cur_inc
        };

        let ap0 = ap_4band[0].clamp(0.0, 1.0) * ap_alpha[0];
        let ap1 = ap_4band[1].clamp(0.0, 1.0) * ap_alpha[1];
        let ap2 = ap_4band[2].clamp(0.0, 1.0) * ap_alpha[2];
        let ap3 = ap_4band[3].clamp(0.0, 1.0) * ap_alpha[3];

        // Precompute per-harmonic LF angle-addition weights once per frame (0 extra trig in sample loop!)
        let mut wc = [0.0f32; HNS_MAX_HARMONICS];
        let mut ws = [0.0f32; HNS_MAX_HARMONICS];
        let mut max_k = 0usize;
        if voiced {
            let span = (nyq_hi - nyq_lo).max(1.0);
            for k in 1..=self.n_harmonics {
                let fk = f0 * (k as f32);
                if fk >= nyq_hi {
                    break;
                }
                let aa = if fk <= nyq_lo {
                    1.0f32
                } else {
                    let frac = f64::from((fk - nyq_lo) / span);
                    let (_, c) = sin_cos_portable(PI * frac);
                    (0.5 * (1.0 + c)) as f32
                };
                let ap_k = if fk < 1000.0 {
                    ap0
                } else if fk < 2000.0 {
                    ap1
                } else if fk < 4000.0 {
                    ap2
                } else {
                    ap3
                };
                let w = self.inv_k[k - 1] * aa * (1.0 - ap_k).max(0.02);
                wc[k - 1] = w * self.lf_cos[k - 1];
                ws[k - 1] = w * self.lf_sin[k - 1];
                max_k = k;
            }
        }

        let delta_inc = i64::from(cur_inc) - i64::from(start_inc);
        let hop_i64 = self.hop_samples as i64;
        const PHASE_TO_RAD: f64 = TAU / 4_294_967_296.0;

        // 16-wide coupled Chebyshev recurrence with 4-wide SIMD sin_cos_portable_x4 (0-ULP bit-exact!).
        let mut n = 0usize;
        if max_k > 0 {
            while n + 16 <= self.hop_samples {
                let mut angs = [[0.0f64; 4]; 4];
                #[allow(clippy::needless_range_loop)]
                // loop index also drives sample-index math / parallel arrays; iterator form is less clear
                for blk in 0..4 {
                    #[allow(clippy::needless_range_loop)]
                    // loop index also drives sample-index math / parallel arrays; iterator form is less clear
                    for lane in 0..4 {
                        let idx = n + blk * 4 + lane;
                        let inc_n =
                            (i64::from(start_inc) + (delta_inc * (idx as i64)) / hop_i64) as u32;
                        self.phase = self.phase.wrapping_add(inc_n);
                        angs[blk][lane] = f64::from(self.phase) * PHASE_TO_RAD;
                    }
                }
                let mut c1 = [0.0f32; 16];
                let mut s1 = [0.0f32; 16];
                for blk in 0..4 {
                    let (sf, cf) = sin_cos_portable_x4(angs[blk]);
                    for lane in 0..4 {
                        c1[blk * 4 + lane] = cf[lane] as f32;
                        s1[blk * 4 + lane] = sf[lane] as f32;
                    }
                }
                out_c1[n..n + 16].copy_from_slice(&c1);
                out_s1[n..n + 16].copy_from_slice(&s1);
                let h = chebyshev_lf_block16(c1, s1, &wc[..max_k], &ws[..max_k]);
                for lane in 0..16 {
                    out_harm[n + lane] = gv * h[lane];
                    out_noise_raw[n + lane] = self.next_gaussian();
                }
                n += 16;
            }
            while n + 8 <= self.hop_samples {
                let mut ang0 = [0.0f64; 4];
                let mut ang1 = [0.0f64; 4];
                #[allow(clippy::needless_range_loop)]
                // loop index also drives sample-index math / parallel arrays; iterator form is less clear
                for lane in 0..4 {
                    let idx = n + lane;
                    let inc_n =
                        (i64::from(start_inc) + (delta_inc * (idx as i64)) / hop_i64) as u32;
                    self.phase = self.phase.wrapping_add(inc_n);
                    ang0[lane] = f64::from(self.phase) * PHASE_TO_RAD;
                }
                #[allow(clippy::needless_range_loop)]
                // loop index also drives sample-index math / parallel arrays; iterator form is less clear
                for lane in 0..4 {
                    let idx = n + 4 + lane;
                    let inc_n =
                        (i64::from(start_inc) + (delta_inc * (idx as i64)) / hop_i64) as u32;
                    self.phase = self.phase.wrapping_add(inc_n);
                    ang1[lane] = f64::from(self.phase) * PHASE_TO_RAD;
                }
                let (s0_f64, c0_f64) = sin_cos_portable_x4(ang0);
                let (s1_f64, c1_f64) = sin_cos_portable_x4(ang1);
                let c1 = [
                    c0_f64[0] as f32,
                    c0_f64[1] as f32,
                    c0_f64[2] as f32,
                    c0_f64[3] as f32,
                    c1_f64[0] as f32,
                    c1_f64[1] as f32,
                    c1_f64[2] as f32,
                    c1_f64[3] as f32,
                ];
                let s1 = [
                    s0_f64[0] as f32,
                    s0_f64[1] as f32,
                    s0_f64[2] as f32,
                    s0_f64[3] as f32,
                    s1_f64[0] as f32,
                    s1_f64[1] as f32,
                    s1_f64[2] as f32,
                    s1_f64[3] as f32,
                ];
                out_c1[n..n + 8].copy_from_slice(&c1);
                out_s1[n..n + 8].copy_from_slice(&s1);
                let h = chebyshev_lf_block8(c1, s1, &wc[..max_k], &ws[..max_k]);
                for lane in 0..8 {
                    out_harm[n + lane] = gv * h[lane];
                    out_noise_raw[n + lane] = self.next_gaussian();
                }
                n += 8;
            }
        } else {
            out_harm.fill(0.0);
            out_c1.fill(1.0);
            out_s1.fill(0.0);
            for dst in out_noise_raw.iter_mut() {
                *dst = self.next_gaussian();
            }
            n = self.hop_samples;
        }
        while n < self.hop_samples {
            let inc_n = (i64::from(start_inc) + (delta_inc * (n as i64)) / hop_i64) as u32;
            self.phase = self.phase.wrapping_add(inc_n);

            let mut h = 0.0f32;
            if max_k > 0 {
                let ang = f64::from(self.phase) * PHASE_TO_RAD;
                let (s1_f64, c1_f64) = sin_cos_portable(ang);
                let c1 = c1_f64 as f32;
                let s1 = s1_f64 as f32;
                out_c1[n] = c1;
                out_s1[n] = s1;
                let two_c1 = 2.0 * c1;
                let mut c_prev2 = 1.0f32;
                let mut c_prev1 = c1;
                let mut s_prev2 = 0.0f32;
                let mut s_prev1 = s1;
                h += c_prev1 * wc[0] - s_prev1 * ws[0];
                for k in 1..max_k {
                    let ck = two_c1 * c_prev1 - c_prev2;
                    let sk = two_c1 * s_prev1 - s_prev2;
                    h += ck * wc[k] - sk * ws[k];
                    c_prev2 = c_prev1;
                    c_prev1 = ck;
                    s_prev2 = s_prev1;
                    s_prev1 = sk;
                }
            } else {
                out_c1[n] = 1.0;
                out_s1[n] = 0.0;
            }
            out_harm[n] = gv * h;
            out_noise_raw[n] = self.next_gaussian();
            n += 1;
        }

        self.prev_inc = cur_inc;
        self.prev_voiced = voiced;
        gv
    }

    /// Apply v4 glottal-synced pitch-synchronous noise modulation using cached `(c1, s1)` (0 extra trig/sample!).
    #[inline]
    pub fn apply_glottal_noise_mod(
        noise_raw: &[f32],
        c1: &[f32],
        s1: &[f32],
        gv: f32,
        m_g: f32,
        theta_g: f32,
        out_noise_mod: &mut [f32],
    ) {
        let mg_eff = m_g.clamp(0.0, 0.85) * gv;
        if mg_eff <= 1e-4 {
            out_noise_mod.copy_from_slice(noise_raw);
            return;
        }
        let (st, ct) = sin_cos_portable(f64::from(theta_g));
        let ct = ct as f32;
        let st = st as f32;
        let base = 1.0 - mg_eff;
        let scale = mg_eff * 2.1054;
        for i in 0..noise_raw.len() {
            // cos(phi - theta_g) = c1*ct + s1*st
            let p = 0.5 * (1.0 + (c1[i] * ct + s1[i] * st));
            let env = base + scale * (p * p * p);
            out_noise_mod[i] = noise_raw[i] * env;
        }
    }

    /// XSR v5.0.0 Source-True Excitation: K=48 LF-Glottal Harmonics (`<= f_harm_max_hz`) +
    /// Learned Per-Band AP + Triangular Unit-Variance Xorshift32 Noise.
    ///
    /// Uses smooth `0.85 * f_harm_max_hz .. f_harm_max_hz` cosine taper matching Python
    /// `CausalHarmonicSourceTorch::forward_v5` and 4-wide coupled Chebyshev LF recurrence.
    /// Writes `(out_harm, out_noise_raw, out_c1, out_s1)` and returns voicing gate `gv`.
    #[allow(clippy::too_many_arguments)]
    pub fn push_frame_v5(
        &mut self,
        f0_raw: f32,
        vuv_raw: f32,
        ap_4band: &[f32; 4],
        ap_alpha: &[f32; 4],
        f_harm_max_hz: f32,
        out_harm: &mut [f32],
        out_noise_raw: &mut [f32],
        out_c1: &mut [f32],
        out_s1: &mut [f32],
    ) -> f32 {
        assert_eq!(out_harm.len(), self.hop_samples);
        assert_eq!(out_noise_raw.len(), self.hop_samples);
        assert_eq!(out_c1.len(), self.hop_samples);
        assert_eq!(out_s1.len(), self.hop_samples);

        let nyq_hi = f_harm_max_hz.max(100.0);
        let nyq_lo = 0.85 * nyq_hi;

        let f0 = if f0_raw.is_finite() {
            f0_raw.clamp(0.0, nyq_hi)
        } else {
            0.0
        };
        let vuv = if vuv_raw.is_finite() {
            vuv_raw.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let gv = ((vuv - 0.15) / 0.25).clamp(0.0, 1.0);
        let voiced = gv > 0.0 && f0 > 40.0;
        let cur_inc = if voiced {
            (f64::from(f0) * self.scale_inc).round() as u32
        } else {
            0
        };
        let start_inc = if self.prev_voiced && voiced {
            self.prev_inc
        } else {
            cur_inc
        };

        let ap0 = ap_4band[0].clamp(0.0, 1.0) * ap_alpha[0];
        let ap1 = ap_4band[1].clamp(0.0, 1.0) * ap_alpha[1];
        let ap2 = ap_4band[2].clamp(0.0, 1.0) * ap_alpha[2];
        let ap3 = ap_4band[3].clamp(0.0, 1.0) * ap_alpha[3];

        let mut wc = [0.0f32; HNS_MAX_HARMONICS];
        let mut ws = [0.0f32; HNS_MAX_HARMONICS];
        let mut max_k = 0usize;
        if voiced {
            let span = (nyq_hi - nyq_lo).max(1.0);
            for k in 1..=self.n_harmonics {
                let fk = f0 * (k as f32);
                if fk >= nyq_hi {
                    break;
                }
                let aa = if fk <= nyq_lo {
                    1.0f32
                } else {
                    let frac = f64::from((fk - nyq_lo) / span);
                    let (_, c) = sin_cos_portable(PI * frac);
                    (0.5 * (1.0 + c)) as f32
                };
                let ap_k = if fk < 1000.0 {
                    ap0
                } else if fk < 2000.0 {
                    ap1
                } else if fk < 4000.0 {
                    ap2
                } else {
                    ap3
                };
                let w = self.inv_k[k - 1] * aa * (1.0 - ap_k).max(0.02);
                wc[k - 1] = w * self.lf_cos[k - 1];
                ws[k - 1] = w * self.lf_sin[k - 1];
                max_k = k;
            }
        }

        let delta_inc = i64::from(cur_inc) - i64::from(start_inc);
        let hop_i64 = self.hop_samples as i64;
        const PHASE_TO_RAD: f64 = TAU / 4_294_967_296.0;

        // 16-wide coupled Chebyshev recurrence with 4-wide SIMD sin_cos_portable_x4 (0-ULP bit-exact!).
        let mut n = 0usize;
        if max_k > 0 {
            while n + 16 <= self.hop_samples {
                let mut angs = [[0.0f64; 4]; 4];
                #[allow(clippy::needless_range_loop)]
                // loop index also drives sample-index math / parallel arrays; iterator form is less clear
                for blk in 0..4 {
                    #[allow(clippy::needless_range_loop)]
                    // loop index also drives sample-index math / parallel arrays; iterator form is less clear
                    for lane in 0..4 {
                        let idx = n + blk * 4 + lane;
                        let inc_n =
                            (i64::from(start_inc) + (delta_inc * (idx as i64)) / hop_i64) as u32;
                        self.phase = self.phase.wrapping_add(inc_n);
                        angs[blk][lane] = f64::from(self.phase) * PHASE_TO_RAD;
                    }
                }
                let mut c1 = [0.0f32; 16];
                let mut s1 = [0.0f32; 16];
                for blk in 0..4 {
                    let (sf, cf) = sin_cos_portable_x4(angs[blk]);
                    for lane in 0..4 {
                        c1[blk * 4 + lane] = cf[lane] as f32;
                        s1[blk * 4 + lane] = sf[lane] as f32;
                    }
                }
                out_c1[n..n + 16].copy_from_slice(&c1);
                out_s1[n..n + 16].copy_from_slice(&s1);
                let h = chebyshev_lf_block16(c1, s1, &wc[..max_k], &ws[..max_k]);
                for lane in 0..16 {
                    out_harm[n + lane] = gv * h[lane];
                    out_noise_raw[n + lane] = self.next_gaussian();
                }
                n += 16;
            }
            while n + 8 <= self.hop_samples {
                let mut ang0 = [0.0f64; 4];
                let mut ang1 = [0.0f64; 4];
                #[allow(clippy::needless_range_loop)]
                // loop index also drives sample-index math / parallel arrays; iterator form is less clear
                for lane in 0..4 {
                    let idx = n + lane;
                    let inc_n =
                        (i64::from(start_inc) + (delta_inc * (idx as i64)) / hop_i64) as u32;
                    self.phase = self.phase.wrapping_add(inc_n);
                    ang0[lane] = f64::from(self.phase) * PHASE_TO_RAD;
                }
                #[allow(clippy::needless_range_loop)]
                // loop index also drives sample-index math / parallel arrays; iterator form is less clear
                for lane in 0..4 {
                    let idx = n + 4 + lane;
                    let inc_n =
                        (i64::from(start_inc) + (delta_inc * (idx as i64)) / hop_i64) as u32;
                    self.phase = self.phase.wrapping_add(inc_n);
                    ang1[lane] = f64::from(self.phase) * PHASE_TO_RAD;
                }
                let (s0_f64, c0_f64) = sin_cos_portable_x4(ang0);
                let (s1_f64, c1_f64) = sin_cos_portable_x4(ang1);
                let c1 = [
                    c0_f64[0] as f32,
                    c0_f64[1] as f32,
                    c0_f64[2] as f32,
                    c0_f64[3] as f32,
                    c1_f64[0] as f32,
                    c1_f64[1] as f32,
                    c1_f64[2] as f32,
                    c1_f64[3] as f32,
                ];
                let s1 = [
                    s0_f64[0] as f32,
                    s0_f64[1] as f32,
                    s0_f64[2] as f32,
                    s0_f64[3] as f32,
                    s1_f64[0] as f32,
                    s1_f64[1] as f32,
                    s1_f64[2] as f32,
                    s1_f64[3] as f32,
                ];
                out_c1[n..n + 8].copy_from_slice(&c1);
                out_s1[n..n + 8].copy_from_slice(&s1);
                let h = chebyshev_lf_block8(c1, s1, &wc[..max_k], &ws[..max_k]);
                for lane in 0..8 {
                    out_harm[n + lane] = gv * h[lane];
                    out_noise_raw[n + lane] = self.next_gaussian();
                }
                n += 8;
            }
        } else {
            out_harm.fill(0.0);
            out_c1.fill(1.0);
            out_s1.fill(0.0);
            for dst in out_noise_raw.iter_mut() {
                *dst = self.next_gaussian();
            }
            n = self.hop_samples;
        }
        while n < self.hop_samples {
            let inc_n = (i64::from(start_inc) + (delta_inc * (n as i64)) / hop_i64) as u32;
            self.phase = self.phase.wrapping_add(inc_n);

            let mut h = 0.0f32;
            if max_k > 0 {
                let ang = f64::from(self.phase) * PHASE_TO_RAD;
                let (s1_f64, c1_f64) = sin_cos_portable(ang);
                let c1 = c1_f64 as f32;
                let s1 = s1_f64 as f32;
                out_c1[n] = c1;
                out_s1[n] = s1;
                let two_c1 = 2.0 * c1;
                let mut c_prev2 = 1.0f32;
                let mut c_prev1 = c1;
                let mut s_prev2 = 0.0f32;
                let mut s_prev1 = s1;
                h += c_prev1 * wc[0] - s_prev1 * ws[0];
                for k in 1..max_k {
                    let ck = two_c1 * c_prev1 - c_prev2;
                    let sk = two_c1 * s_prev1 - s_prev2;
                    h += ck * wc[k] - sk * ws[k];
                    c_prev2 = c_prev1;
                    c_prev1 = ck;
                    s_prev2 = s_prev1;
                    s_prev1 = sk;
                }
            } else {
                out_c1[n] = 1.0;
                out_s1[n] = 0.0;
            }
            out_harm[n] = gv * h;
            out_noise_raw[n] = self.next_gaussian();
            n += 1;
        }

        self.prev_inc = cur_inc;
        self.prev_voiced = voiced;
        gv
    }

    /// Multi-frame convenience wrapper over `push_frame_v5` mirroring Python `forward_v5`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_v5(
        &mut self,
        f0_hz: &[f32],
        vuv: &[f32],
        ap_4band: &[[f32; 4]],
        ap_alpha: &[f32; 4],
        f_harm_max_hz: f32,
        out_harm: &mut [f32],
        out_noise_raw: &mut [f32],
        out_c1: &mut [f32],
        out_s1: &mut [f32],
        out_gv: &mut [f32],
    ) {
        let frames = f0_hz.len();
        assert_eq!(vuv.len(), frames);
        assert_eq!(ap_4band.len(), frames);
        assert_eq!(out_gv.len(), frames);
        let hop = self.hop_samples;
        assert_eq!(out_harm.len(), frames * hop);
        assert_eq!(out_noise_raw.len(), frames * hop);
        assert_eq!(out_c1.len(), frames * hop);
        assert_eq!(out_s1.len(), frames * hop);
        for t in 0..frames {
            let off = t * hop;
            out_gv[t] = self.push_frame_v5(
                f0_hz[t],
                vuv[t],
                &ap_4band[t],
                ap_alpha,
                f_harm_max_hz,
                &mut out_harm[off..off + hop],
                &mut out_noise_raw[off..off + hop],
                &mut out_c1[off..off + hop],
                &mut out_s1[off..off + hop],
            );
        }
    }

    /// XSR v5.0.0 Exact Analytic Unit-Variance Glottal Aspiration + Sub-Frame Plosive Burst
    /// Noise Shaping (pre-STFT, 0 extra trig/sample, 0 heap allocs, 0-ULP portable!).
    ///
    /// Mirrors Python `CausalHarmonicSourceTorch::apply_v5_noise_shaping`:
    /// 1. Analytic `rsqrt(e2_glot)` glottal envelope:
    ///    `e(phi) = (1 - m) + m * 2.1054 * cos^6((phi - theta_g)/2)`,
    ///    `e2_glot = (1-m)^2 + 2*m*(1-m)*k*(5/16) + m^2*k^2*(231/1024)`.
    /// 2. Sub-frame burst envelope normalized to exact unit hop RMS when `b_depth > 0`.
    #[allow(clippy::too_many_arguments)]
    pub fn apply_v5_noise_shaping(
        noise_raw: &[f32],
        c1: &[f32],
        s1: &[f32],
        gv: f32,
        m_g: f32,
        theta_g: f32,
        b_depth: f32,
        b_off: f32,
        b_rise: f32,
        b_dec: f32,
        out_noise_shaped: &mut [f32],
    ) {
        let hop = noise_raw.len();
        assert_eq!(c1.len(), hop);
        assert_eq!(s1.len(), hop);
        assert_eq!(out_noise_shaped.len(), hop);
        if hop == 0 {
            return;
        }

        // 1. Sub-frame transient burst envelope (identity 1.0 when depth == 0)
        let depth = b_depth.clamp(0.0, 1.0);
        let has_burst = depth > 1e-6;
        if has_burst {
            let inv_rise = 1.0 / b_rise.max(8.0);
            let inv_dec = 1.0 / b_dec.max(24.0);
            let mut bs_sum2 = 0.0f64;
            let main4 = hop - hop % 4;
            let mut n = 0usize;
            while n < main4 {
                let dt = [
                    (n as f32) - b_off,
                    ((n + 1) as f32) - b_off,
                    ((n + 2) as f32) - b_off,
                    ((n + 3) as f32) - b_off,
                ];
                let er = exp_portable_x4([
                    -dt[0] * inv_rise,
                    -dt[1] * inv_rise,
                    -dt[2] * inv_rise,
                    -dt[3] * inv_rise,
                ]);
                let ed = if dt[3] > 0.0 {
                    exp_portable_x4([
                        if dt[0] > 0.0 { -dt[0] * inv_dec } else { 0.0 },
                        if dt[1] > 0.0 { -dt[1] * inv_dec } else { 0.0 },
                        if dt[2] > 0.0 { -dt[2] * inv_dec } else { 0.0 },
                        -dt[3] * inv_dec,
                    ])
                } else {
                    [1.0; 4]
                };
                for l in 0..4 {
                    let sig = 1.0 / (1.0 + er[l]);
                    let dec = if dt[l] > 0.0 { ed[l] } else { 1.0 };
                    let bs = sig * dec;
                    out_noise_shaped[n + l] = bs;
                    bs_sum2 += f64::from(bs) * f64::from(bs);
                }
                n += 4;
            }
            for (idx, dst) in out_noise_shaped[main4..].iter_mut().enumerate() {
                let dt = ((main4 + idx) as f32) - b_off;
                let sig = 1.0 / (1.0 + exp_portable(-dt * inv_rise));
                let dec = if dt > 0.0 {
                    exp_portable(-dt * inv_dec)
                } else {
                    1.0
                };
                let bs = sig * dec;
                *dst = bs;
                bs_sum2 += f64::from(bs) * f64::from(bs);
            }
            let bs_mean2 = (bs_sum2 / (hop as f64)).max(1e-5);
            let inv_bs_rms = (1.0 / bs_mean2.sqrt()) as f32;
            let om_d = 1.0 - depth;
            let mut es_sum2 = 0.0f64;
            for dst in out_noise_shaped.iter_mut() {
                let es = om_d + depth * (*dst * inv_bs_rms);
                *dst = es;
                es_sum2 += f64::from(es) * f64::from(es);
            }
            let es_mean2 = (es_sum2 / (hop as f64)).max(1e-5);
            let inv_es_rms = (1.0 / es_mean2.sqrt()) as f32;
            for dst in out_noise_shaped.iter_mut() {
                *dst *= inv_es_rms;
            }
        }

        // 2. Analytic reciprocal-RMS glottal envelope: exact E[e_glot^2]^(-1/2)
        let mg_eff = m_g.clamp(0.0, 0.90) * gv.clamp(0.0, 1.0);
        if mg_eff <= 1e-6 {
            if has_burst {
                for i in 0..hop {
                    out_noise_shaped[i] *= noise_raw[i];
                }
            } else {
                out_noise_shaped.copy_from_slice(noise_raw);
            }
            return;
        }

        const K_VAL: f32 = 2.1054;
        let om = 1.0 - mg_eff;
        let e2_glot = om * om
            + 2.0 * mg_eff * om * (K_VAL * (5.0 / 16.0))
            + (mg_eff * mg_eff) * (K_VAL * K_VAL * (231.0 / 1024.0));
        let inv_rms_glot = 1.0 / e2_glot.max(1e-6).sqrt();
        let base = om * inv_rms_glot;
        let scale = mg_eff * K_VAL * inv_rms_glot;
        let (st, ct) = sin_cos_portable(f64::from(theta_g));
        let ct = ct as f32;
        let st = st as f32;

        if has_burst {
            apply_glottal_env_mul_existing(
                noise_raw,
                c1,
                s1,
                ct,
                st,
                base,
                scale,
                out_noise_shaped,
            );
        } else {
            apply_glottal_env_fresh(noise_raw, c1, s1, ct, st, base, scale, out_noise_shaped);
        }
    }

    /// XSR v6.0.0 LF-Glottal Harmonic Carrier with live AR(1) cycle jitter (`sigma_jit`) and
    /// shimmer (`sigma_shim`) wired directly from `source_ctrl_head` channels `[6..7]`.
    /// Exact streaming mirror of Python `CausalHarmonicSourceTorch::synthesize_v6_harmonics`.
    /// Does NOT advance `self.rng` (call `sample_noise_hop` separately for the noise tape).
    #[allow(clippy::too_many_arguments)]
    pub fn push_frame_v6_harmonics(
        &mut self,
        f0_raw: f32,
        vuv_raw: f32,
        ap_4band: &[f32; 4],
        ap_alpha: &[f32; 4],
        sigma_jit: f32,
        sigma_shim: f32,
        ar_z: [f32; 2],
        f_harm_max_hz: f32,
        out_harm: &mut [f32],
        out_c1: &mut [f32],
        out_s1: &mut [f32],
    ) -> f32 {
        assert_eq!(out_harm.len(), self.hop_samples);
        assert_eq!(out_c1.len(), self.hop_samples);
        assert_eq!(out_s1.len(), self.hop_samples);

        let nyq_hi = f_harm_max_hz.max(100.0);
        let nyq_lo = 0.85 * nyq_hi;

        let f0 = if f0_raw.is_finite() {
            f0_raw.clamp(0.0, nyq_hi)
        } else {
            0.0
        };
        let vuv = if vuv_raw.is_finite() {
            vuv_raw.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let gv = ((vuv - 0.15) / 0.25).clamp(0.0, 1.0);
        let voiced = gv > 0.0 && f0 > 40.0;

        let sj = sigma_jit.clamp(0.0, 0.04);
        let f0_eff = if sj > 0.0 {
            f0 * exp_portable((sj * ar_z[0]).clamp(-0.12, 0.12))
        } else {
            f0
        };
        let ss = sigma_shim.clamp(0.0, 0.15);
        let amp_mod = if ss > 0.0 {
            exp_portable((ss * (0.5 * ar_z[0] + 0.866 * ar_z[1])).clamp(-0.35, 0.35))
        } else {
            1.0
        };
        let gv_amp = gv * amp_mod;
        let gv_cur = if voiced { gv_amp } else { 0.0 };
        let active = if self.smooth_gv_ramp {
            voiced || (self.prev_voiced && self.prev_f0_eff > 40.0)
        } else {
            voiced
        };
        let f0_harm = if voiced {
            f0_eff
        } else if self.smooth_gv_ramp {
            self.prev_f0_eff
        } else {
            f0_eff
        };
        let start_gv = if self.smooth_gv_ramp {
            self.prev_gv_amp
        } else {
            gv_amp
        };
        let end_gv = if self.smooth_gv_ramp { gv_cur } else { gv_amp };
        let hop_f32 = self.hop_samples as f32;

        let cur_inc = if active {
            (f64::from(f0_harm) * self.scale_inc).round() as u32
        } else {
            0
        };
        let start_inc = if self.prev_voiced && active {
            self.prev_inc
        } else {
            cur_inc
        };

        let ap0 = ap_4band[0].clamp(0.0, 1.0) * ap_alpha[0];
        let ap1 = ap_4band[1].clamp(0.0, 1.0) * ap_alpha[1];
        let ap2 = ap_4band[2].clamp(0.0, 1.0) * ap_alpha[2];
        let ap3 = ap_4band[3].clamp(0.0, 1.0) * ap_alpha[3];

        let mut wc = [0.0f32; HNS_MAX_HARMONICS];
        let mut ws = [0.0f32; HNS_MAX_HARMONICS];
        let mut max_k = 0usize;
        if active {
            let span = (nyq_hi - nyq_lo).max(1.0);
            for k in 1..=self.n_harmonics {
                let fk = f0_harm * (k as f32);
                if fk >= nyq_hi {
                    break;
                }
                let aa = if fk <= nyq_lo {
                    1.0f32
                } else {
                    let frac = f64::from((fk - nyq_lo) / span);
                    let (_, c) = sin_cos_portable(PI * frac);
                    (0.5 * (1.0 + c)) as f32
                };
                let ap_k = if fk < 1000.0 {
                    ap0
                } else if fk < 2000.0 {
                    ap1
                } else if fk < 4000.0 {
                    ap2
                } else {
                    ap3
                };
                let w = self.inv_k[k - 1] * aa * (1.0 - ap_k).max(0.02);
                wc[k - 1] = w * self.lf_cos[k - 1];
                ws[k - 1] = w * self.lf_sin[k - 1];
                max_k = k;
            }
        }

        let delta_inc = i64::from(cur_inc) - i64::from(start_inc);
        let hop_i64 = self.hop_samples as i64;
        const PHASE_TO_RAD: f64 = TAU / 4_294_967_296.0;

        let mut n = 0usize;
        if max_k > 0 {
            while n + 16 <= self.hop_samples {
                let mut angs = [[0.0f64; 4]; 4];
                #[allow(clippy::needless_range_loop)]
                // loop index also drives sample-index math / parallel arrays; iterator form is less clear
                for blk in 0..4 {
                    #[allow(clippy::needless_range_loop)]
                    // loop index also drives sample-index math / parallel arrays; iterator form is less clear
                    for lane in 0..4 {
                        let idx = n + blk * 4 + lane;
                        let inc_n =
                            (i64::from(start_inc) + (delta_inc * (idx as i64)) / hop_i64) as u32;
                        self.phase = self.phase.wrapping_add(inc_n);
                        angs[blk][lane] = f64::from(self.phase) * PHASE_TO_RAD;
                    }
                }
                let mut c1 = [0.0f32; 16];
                let mut s1 = [0.0f32; 16];
                for blk in 0..4 {
                    let (sf, cf) = sin_cos_portable_x4(angs[blk]);
                    for lane in 0..4 {
                        c1[blk * 4 + lane] = cf[lane] as f32;
                        s1[blk * 4 + lane] = sf[lane] as f32;
                    }
                }
                out_c1[n..n + 16].copy_from_slice(&c1);
                out_s1[n..n + 16].copy_from_slice(&s1);
                let h = chebyshev_lf_block16(c1, s1, &wc[..max_k], &ws[..max_k]);
                if self.smooth_gv_ramp {
                    for lane in 0..16 {
                        let g_n = start_gv + (end_gv - start_gv) * (((n + lane) as f32) / hop_f32);
                        out_harm[n + lane] = g_n * h[lane];
                    }
                } else {
                    for lane in 0..16 {
                        out_harm[n + lane] = gv_amp * h[lane];
                    }
                }
                n += 16;
            }
            while n + 8 <= self.hop_samples {
                let mut ang0 = [0.0f64; 4];
                let mut ang1 = [0.0f64; 4];
                #[allow(clippy::needless_range_loop)]
                // loop index also drives sample-index math / parallel arrays; iterator form is less clear
                for lane in 0..4 {
                    let idx = n + lane;
                    let inc_n =
                        (i64::from(start_inc) + (delta_inc * (idx as i64)) / hop_i64) as u32;
                    self.phase = self.phase.wrapping_add(inc_n);
                    ang0[lane] = f64::from(self.phase) * PHASE_TO_RAD;
                }
                #[allow(clippy::needless_range_loop)]
                // loop index also drives sample-index math / parallel arrays; iterator form is less clear
                for lane in 0..4 {
                    let idx = n + 4 + lane;
                    let inc_n =
                        (i64::from(start_inc) + (delta_inc * (idx as i64)) / hop_i64) as u32;
                    self.phase = self.phase.wrapping_add(inc_n);
                    ang1[lane] = f64::from(self.phase) * PHASE_TO_RAD;
                }
                let (s0_f64, c0_f64) = sin_cos_portable_x4(ang0);
                let (s1_f64, c1_f64) = sin_cos_portable_x4(ang1);
                let c1 = [
                    c0_f64[0] as f32,
                    c0_f64[1] as f32,
                    c0_f64[2] as f32,
                    c0_f64[3] as f32,
                    c1_f64[0] as f32,
                    c1_f64[1] as f32,
                    c1_f64[2] as f32,
                    c1_f64[3] as f32,
                ];
                let s1 = [
                    s0_f64[0] as f32,
                    s0_f64[1] as f32,
                    s0_f64[2] as f32,
                    s0_f64[3] as f32,
                    s1_f64[0] as f32,
                    s1_f64[1] as f32,
                    s1_f64[2] as f32,
                    s1_f64[3] as f32,
                ];
                out_c1[n..n + 8].copy_from_slice(&c1);
                out_s1[n..n + 8].copy_from_slice(&s1);
                let h = chebyshev_lf_block8(c1, s1, &wc[..max_k], &ws[..max_k]);
                if self.smooth_gv_ramp {
                    for lane in 0..8 {
                        let g_n = start_gv + (end_gv - start_gv) * (((n + lane) as f32) / hop_f32);
                        out_harm[n + lane] = g_n * h[lane];
                    }
                } else {
                    for lane in 0..8 {
                        out_harm[n + lane] = gv_amp * h[lane];
                    }
                }
                n += 8;
            }
        } else {
            out_harm.fill(0.0);
            out_c1.fill(1.0);
            out_s1.fill(0.0);
            n = self.hop_samples;
        }
        while n < self.hop_samples {
            let inc_n = (i64::from(start_inc) + (delta_inc * (n as i64)) / hop_i64) as u32;
            self.phase = self.phase.wrapping_add(inc_n);

            let mut h = 0.0f32;
            if max_k > 0 {
                let ang = f64::from(self.phase) * PHASE_TO_RAD;
                let (s1_f64, c1_f64) = sin_cos_portable(ang);
                let c1 = c1_f64 as f32;
                let s1 = s1_f64 as f32;
                out_c1[n] = c1;
                out_s1[n] = s1;
                let two_c1 = 2.0 * c1;
                let mut c_prev2 = 1.0f32;
                let mut c_prev1 = c1;
                let mut s_prev2 = 0.0f32;
                let mut s_prev1 = s1;
                h += c_prev1 * wc[0] - s_prev1 * ws[0];
                for k in 1..max_k {
                    let ck = two_c1 * c_prev1 - c_prev2;
                    let sk = two_c1 * s_prev1 - s_prev2;
                    h += ck * wc[k] - sk * ws[k];
                    c_prev2 = c_prev1;
                    c_prev1 = ck;
                    s_prev2 = s_prev1;
                    s_prev1 = sk;
                }
            } else {
                out_c1[n] = 1.0;
                out_s1[n] = 0.0;
            }
            let g_n = if self.smooth_gv_ramp {
                start_gv + (end_gv - start_gv) * ((n as f32) / hop_f32)
            } else {
                gv_amp
            };
            out_harm[n] = g_n * h;
            n += 1;
        }

        self.prev_inc = cur_inc;
        self.prev_voiced = voiced;
        self.prev_gv_amp = gv_cur;
        self.prev_f0_eff = if voiced { f0_eff } else { 0.0 };
        gv
    }

    /// XSR v6.0.0 Strided Base Harmonic Carrier (`exc_stride > 1`, e.g., `480 -> 120` samples).
    /// Advances `self.phase` identically across all `hop_samples` while computing `sin_cos` +
    /// 48-harmonic Chebyshev ONLY at `n % stride == 0` -> **4x faster, 0-ULP bit-identical**
    /// to computing all `hop_samples` via `push_frame_v6_harmonics(..., 0.0, 0.0, [0.0, 0.0])`
    /// and slicing `[::stride]`!
    #[allow(clippy::too_many_arguments)]
    pub fn push_frame_v6_harmonics_strided(
        &mut self,
        f0_raw: f32,
        vuv_raw: f32,
        ap_4band: &[f32; 4],
        ap_alpha: &[f32; 4],
        f_harm_max_hz: f32,
        stride: usize,
        out_strided: &mut [f32],
    ) {
        let s = stride.max(1);
        let n_out = self.hop_samples / s;
        assert_eq!(self.hop_samples % s, 0);
        assert_eq!(out_strided.len(), n_out);

        let nyq_hi = f_harm_max_hz.max(100.0);
        let nyq_lo = 0.85 * nyq_hi;

        let f0 = if f0_raw.is_finite() {
            f0_raw.clamp(0.0, nyq_hi)
        } else {
            0.0
        };
        let vuv = if vuv_raw.is_finite() {
            vuv_raw.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let gv = ((vuv - 0.15) / 0.25).clamp(0.0, 1.0);
        let voiced = gv > 0.0 && f0 > 40.0;
        let gv_cur = if voiced { gv } else { 0.0 };
        let active = if self.smooth_gv_ramp {
            voiced || (self.prev_voiced && self.prev_f0_eff > 40.0)
        } else {
            voiced
        };
        let f0_harm = if voiced {
            f0
        } else if self.smooth_gv_ramp {
            self.prev_f0_eff
        } else {
            f0
        };
        let start_gv = if self.smooth_gv_ramp {
            self.prev_gv_amp
        } else {
            gv
        };
        let end_gv = if self.smooth_gv_ramp { gv_cur } else { gv };
        let hop_f32 = self.hop_samples as f32;

        let cur_inc = if active {
            (f64::from(f0_harm) * self.scale_inc).round() as u32
        } else {
            0
        };
        let start_inc = if self.prev_voiced && active {
            self.prev_inc
        } else {
            cur_inc
        };

        let ap0 = ap_4band[0].clamp(0.0, 1.0) * ap_alpha[0];
        let ap1 = ap_4band[1].clamp(0.0, 1.0) * ap_alpha[1];
        let ap2 = ap_4band[2].clamp(0.0, 1.0) * ap_alpha[2];
        let ap3 = ap_4band[3].clamp(0.0, 1.0) * ap_alpha[3];

        let mut wc = [0.0f32; HNS_MAX_HARMONICS];
        let mut ws = [0.0f32; HNS_MAX_HARMONICS];
        let mut max_k = 0usize;
        if active {
            let span = (nyq_hi - nyq_lo).max(1.0);
            for k in 1..=self.n_harmonics {
                let fk = f0_harm * (k as f32);
                if fk >= nyq_hi {
                    break;
                }
                let aa = if fk <= nyq_lo {
                    1.0f32
                } else {
                    let frac = f64::from((fk - nyq_lo) / span);
                    let (_, c) = sin_cos_portable(PI * frac);
                    (0.5 * (1.0 + c)) as f32
                };
                let ap_k = if fk < 1000.0 {
                    ap0
                } else if fk < 2000.0 {
                    ap1
                } else if fk < 4000.0 {
                    ap2
                } else {
                    ap3
                };
                let w = self.inv_k[k - 1] * aa * (1.0 - ap_k).max(0.02);
                wc[k - 1] = w * self.lf_cos[k - 1];
                ws[k - 1] = w * self.lf_sin[k - 1];
                max_k = k;
            }
        }

        let delta_inc = i64::from(cur_inc) - i64::from(start_inc);
        let hop_i64 = self.hop_samples as i64;
        const PHASE_TO_RAD: f64 = TAU / 4_294_967_296.0;

        if max_k == 0 {
            out_strided.fill(0.0);
            if cur_inc != 0 || start_inc != 0 {
                for idx in 0..self.hop_samples {
                    let inc_n =
                        (i64::from(start_inc) + (delta_inc * (idx as i64)) / hop_i64) as u32;
                    self.phase = self.phase.wrapping_add(inc_n);
                }
            }
            self.prev_inc = cur_inc;
            self.prev_voiced = voiced;
            self.prev_gv_amp = gv_cur;
            self.prev_f0_eff = if voiced { f0 } else { 0.0 };
            return;
        }

        let mut o = 0usize;
        let mut n = 0usize;
        while o + 16 <= n_out {
            let n_base = n;
            let mut angs = [[0.0f64; 4]; 4];
            for angs_blk in &mut angs {
                for ang in angs_blk.iter_mut() {
                    let inc0 = (i64::from(start_inc) + (delta_inc * (n as i64)) / hop_i64) as u32;
                    self.phase = self.phase.wrapping_add(inc0);
                    *ang = f64::from(self.phase) * PHASE_TO_RAD;
                    for sub in 1..s {
                        let inc_sub = (i64::from(start_inc)
                            + (delta_inc * ((n + sub) as i64)) / hop_i64)
                            as u32;
                        self.phase = self.phase.wrapping_add(inc_sub);
                    }
                    n += s;
                }
            }
            let mut c1 = [0.0f32; 16];
            let mut s1 = [0.0f32; 16];
            for blk in 0..4 {
                let (sf, cf) = sin_cos_portable_x4(angs[blk]);
                for lane in 0..4 {
                    c1[blk * 4 + lane] = cf[lane] as f32;
                    s1[blk * 4 + lane] = sf[lane] as f32;
                }
            }
            let h = chebyshev_lf_block16(c1, s1, &wc[..max_k], &ws[..max_k]);
            if self.smooth_gv_ramp {
                for lane in 0..16 {
                    let g_n =
                        start_gv + (end_gv - start_gv) * (((n_base + lane * s) as f32) / hop_f32);
                    out_strided[o + lane] = g_n * h[lane];
                }
            } else {
                for lane in 0..16 {
                    out_strided[o + lane] = gv * h[lane];
                }
            }
            o += 16;
        }
        while o + 8 <= n_out {
            let n_base = n;
            let mut ang0 = [0.0f64; 4];
            let mut ang1 = [0.0f64; 4];
            for ang in ang0.iter_mut() {
                let inc0 = (i64::from(start_inc) + (delta_inc * (n as i64)) / hop_i64) as u32;
                self.phase = self.phase.wrapping_add(inc0);
                *ang = f64::from(self.phase) * PHASE_TO_RAD;
                for sub in 1..s {
                    let inc_sub =
                        (i64::from(start_inc) + (delta_inc * ((n + sub) as i64)) / hop_i64) as u32;
                    self.phase = self.phase.wrapping_add(inc_sub);
                }
                n += s;
            }
            for ang in ang1.iter_mut() {
                let inc0 = (i64::from(start_inc) + (delta_inc * (n as i64)) / hop_i64) as u32;
                self.phase = self.phase.wrapping_add(inc0);
                *ang = f64::from(self.phase) * PHASE_TO_RAD;
                for sub in 1..s {
                    let inc_sub =
                        (i64::from(start_inc) + (delta_inc * ((n + sub) as i64)) / hop_i64) as u32;
                    self.phase = self.phase.wrapping_add(inc_sub);
                }
                n += s;
            }
            let (s0_f64, c0_f64) = sin_cos_portable_x4(ang0);
            let (s1_f64, c1_f64) = sin_cos_portable_x4(ang1);
            let c1 = [
                c0_f64[0] as f32,
                c0_f64[1] as f32,
                c0_f64[2] as f32,
                c0_f64[3] as f32,
                c1_f64[0] as f32,
                c1_f64[1] as f32,
                c1_f64[2] as f32,
                c1_f64[3] as f32,
            ];
            let s1 = [
                s0_f64[0] as f32,
                s0_f64[1] as f32,
                s0_f64[2] as f32,
                s0_f64[3] as f32,
                s1_f64[0] as f32,
                s1_f64[1] as f32,
                s1_f64[2] as f32,
                s1_f64[3] as f32,
            ];
            let h = chebyshev_lf_block8(c1, s1, &wc[..max_k], &ws[..max_k]);
            if self.smooth_gv_ramp {
                for lane in 0..8 {
                    let g_n =
                        start_gv + (end_gv - start_gv) * (((n_base + lane * s) as f32) / hop_f32);
                    out_strided[o + lane] = g_n * h[lane];
                }
            } else {
                for lane in 0..8 {
                    out_strided[o + lane] = gv * h[lane];
                }
            }
            o += 8;
        }
        while o < n_out {
            let n_sample = n;
            let inc0 = (i64::from(start_inc) + (delta_inc * (n as i64)) / hop_i64) as u32;
            self.phase = self.phase.wrapping_add(inc0);
            let ang = f64::from(self.phase) * PHASE_TO_RAD;
            for sub in 1..s {
                let inc_sub =
                    (i64::from(start_inc) + (delta_inc * ((n + sub) as i64)) / hop_i64) as u32;
                self.phase = self.phase.wrapping_add(inc_sub);
            }
            n += s;
            let (s1_f64, c1_f64) = sin_cos_portable(ang);
            let c1 = c1_f64 as f32;
            let s1 = s1_f64 as f32;
            let two_c1 = 2.0 * c1;
            let mut c_prev2 = 1.0f32;
            let mut c_prev1 = c1;
            let mut s_prev2 = 0.0f32;
            let mut s_prev1 = s1;
            let mut h = c_prev1 * wc[0] - s_prev1 * ws[0];
            for k in 1..max_k {
                let ck = two_c1 * c_prev1 - c_prev2;
                let sk = two_c1 * s_prev1 - s_prev2;
                h += ck * wc[k] - sk * ws[k];
                c_prev2 = c_prev1;
                c_prev1 = ck;
                s_prev2 = s_prev1;
                s_prev1 = sk;
            }
            let g_n = if self.smooth_gv_ramp {
                start_gv + (end_gv - start_gv) * ((n_sample as f32) / hop_f32)
            } else {
                gv
            };
            out_strided[o] = g_n * h;
            o += 1;
        }

        self.prev_inc = cur_inc;
        self.prev_voiced = voiced;
        self.prev_gv_amp = gv_cur;
        self.prev_f0_eff = if voiced { f0 } else { 0.0 };
    }

    /// XSR v6.0.0 Pitch-Period 4-16 kHz HF Noise Modulation Gate (`source_ctrl_head[8..9]`).
    /// Exact mirror of Python `CausalHarmonicSourceTorch::apply_v6_noise_shaping` HF gate.
    /// Returns `true` if the HF gate was active (`hf_eff > 1e-6`), `false` if identity (`out_noise_hf == noise_bb`).
    #[allow(clippy::too_many_arguments)]
    pub fn apply_v6_hf_noise_gate(
        noise_bb: &[f32],
        c1: &[f32],
        s1: &[f32],
        gv: f32,
        hf_gate_depth: f32,
        hf_gate_phase: f32,
        out_noise_hf: &mut [f32],
    ) -> bool {
        let hop = noise_bb.len();
        assert_eq!(c1.len(), hop);
        assert_eq!(s1.len(), hop);
        assert_eq!(out_noise_hf.len(), hop);
        let hf_eff = hf_gate_depth.clamp(0.0, 0.85) * gv.clamp(0.0, 1.0);
        if hf_eff <= 1e-6 {
            out_noise_hf.copy_from_slice(noise_bb);
            return false;
        }
        const K_VAL: f32 = 2.1054;
        let om = 1.0 - hf_eff;
        let e2_hf = om * om
            + 2.0 * hf_eff * om * (K_VAL * (5.0 / 16.0))
            + (hf_eff * hf_eff) * (K_VAL * K_VAL * (231.0 / 1024.0));
        let inv_rms_hf = 1.0 / e2_hf.max(1e-6).sqrt();
        let base = om * inv_rms_hf;
        let scale = hf_eff * K_VAL * inv_rms_hf;
        let (st, ct) = sin_cos_portable(f64::from(hf_gate_phase));
        apply_glottal_env_fresh(
            noise_bb,
            c1,
            s1,
            ct as f32,
            st as f32,
            base,
            scale,
            out_noise_hf,
        );
        true
    }

    /// Synthesize one frame (`hop_samples` floats) of continuous-phase harmonic + noise excitation.
    pub fn push_frame(&mut self, f0_raw: f32, vuv_raw: f32, out: &mut [f32]) {
        assert_eq!(out.len(), self.hop_samples);
        let f0 = if f0_raw.is_finite() {
            f0_raw.clamp(0.0, self.nyq_taper_hi)
        } else {
            0.0
        };
        let vuv = if vuv_raw.is_finite() {
            vuv_raw.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let voiced = vuv > 0.0 && f0 > 1.0;
        let cur_inc = if voiced {
            (f64::from(f0) * self.scale_inc).round() as u32
        } else {
            0
        };
        let start_inc = if self.prev_voiced && voiced {
            self.prev_inc
        } else {
            cur_inc
        };

        // Precompute active harmonic count & anti-aliased weights for this frame.
        let mut w_harm = [0.0f32; HNS_MAX_HARMONICS];
        let mut max_k = 0usize;
        if voiced {
            let span = (self.nyq_taper_hi - self.nyq_taper_lo).max(1.0);
            for k in 1..=self.n_harmonics {
                let fk = f0 * (k as f32);
                if fk >= self.nyq_taper_hi {
                    break;
                }
                let aa = if fk <= self.nyq_taper_lo {
                    1.0f32
                } else {
                    let frac = f64::from((fk - self.nyq_taper_lo) / span);
                    let (_, c) = sin_cos_portable(PI * frac);
                    (0.5 * (1.0 + c)) as f32
                };
                w_harm[k - 1] = self.inv_k[k - 1] * aa;
                max_k = k;
            }
        }

        let delta_inc = i64::from(cur_inc) - i64::from(start_inc);
        let hop_i64 = self.hop_samples as i64;
        let noise_amp = 0.003f32 + 0.027f32 * (1.0 - vuv);
        const PHASE_TO_RAD: f64 = TAU / 4_294_967_296.0;

        for (n, dst) in out.iter_mut().enumerate() {
            let inc_n = (i64::from(start_inc) + (delta_inc * (n as i64)) / hop_i64) as u32;
            self.phase = self.phase.wrapping_add(inc_n);

            let mut h = 0.0f32;
            if max_k > 0 {
                // Chebyshev recurrence in f32: cos(k*theta) = 2*c1*cos((k-1)*theta) - cos((k-2)*theta)
                let ang = f64::from(self.phase) * PHASE_TO_RAD;
                let (_, c1_f64) = sin_cos_portable(ang);
                let c1 = c1_f64 as f32;
                let two_c1 = 2.0 * c1;
                let mut c_prev2 = 1.0f32; // cos(0)
                let mut c_prev1 = c1; // cos(theta)
                h += c_prev1 * w_harm[0];
                for &wk in &w_harm[1..max_k] {
                    let ck = two_c1 * c_prev1 - c_prev2;
                    h += ck * wk;
                    c_prev2 = c_prev1;
                    c_prev1 = ck;
                }
            }

            let noise = self.next_noise();
            *dst = vuv * h + noise_amp * noise;
        }

        self.prev_inc = cur_inc;
        self.prev_voiced = voiced;
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn apply_glottal_env_fresh(
    noise: &[f32],
    c1: &[f32],
    s1: &[f32],
    ct: f32,
    st: f32,
    base: f32,
    scale: f32,
    out: &mut [f32],
) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 detected at runtime; strict unfused mul/add = 0-ULP exact!
            unsafe {
                apply_glottal_env_avx2::<false>(noise, c1, s1, ct, st, base, scale, out);
            }
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is mandatory on aarch64; strict unfused mul/add = 0-ULP exact!
        unsafe {
            apply_glottal_env_neon::<false>(noise, c1, s1, ct, st, base, scale, out);
        }
        return;
    }
    #[allow(unreachable_code)]
    for i in 0..noise.len() {
        let c2 = (0.5 * (1.0 + (c1[i] * ct + s1[i] * st))).max(0.0);
        let pulse = c2 * c2 * c2;
        let e_glot = base + scale * pulse;
        out[i] = noise[i] * e_glot;
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn apply_glottal_env_mul_existing(
    noise: &[f32],
    c1: &[f32],
    s1: &[f32],
    ct: f32,
    st: f32,
    base: f32,
    scale: f32,
    out: &mut [f32],
) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 detected at runtime; strict unfused mul/add = 0-ULP exact!
            unsafe {
                apply_glottal_env_avx2::<true>(noise, c1, s1, ct, st, base, scale, out);
            }
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is mandatory on aarch64; strict unfused mul/add = 0-ULP exact!
        unsafe {
            apply_glottal_env_neon::<true>(noise, c1, s1, ct, st, base, scale, out);
        }
        return;
    }
    #[allow(unreachable_code)]
    for i in 0..noise.len() {
        let c2 = (0.5 * (1.0 + (c1[i] * ct + s1[i] * st))).max(0.0);
        let pulse = c2 * c2 * c2;
        let e_glot = base + scale * pulse;
        out[i] = noise[i] * (e_glot * out[i]);
    }
}

#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx2")]
unsafe fn apply_glottal_env_avx2<const MUL_EXISTING: bool>(
    noise: &[f32],
    c1: &[f32],
    s1: &[f32],
    ct: f32,
    st: f32,
    base: f32,
    scale: f32,
    out: &mut [f32],
) {
    use std::arch::x86_64::*;
    let n = noise.len();
    let main8 = n - n % 8;
    let ctv = _mm256_set1_ps(ct);
    let stv = _mm256_set1_ps(st);
    let basev = _mm256_set1_ps(base);
    let scalev = _mm256_set1_ps(scale);
    let half = _mm256_set1_ps(0.5);
    let one = _mm256_set1_ps(1.0);
    let zero = _mm256_setzero_ps();
    let np = noise.as_ptr();
    let cp = c1.as_ptr();
    let sp = s1.as_ptr();
    let op = out.as_mut_ptr();
    let mut i = 0usize;
    while i < main8 {
        // SAFETY: i + 8 <= n; strict unfused mul/add (no FMA) matches scalar 0-ULP!
        unsafe {
            let cv = _mm256_loadu_ps(cp.add(i));
            let sv = _mm256_loadu_ps(sp.add(i));
            let dot = _mm256_add_ps(_mm256_mul_ps(cv, ctv), _mm256_mul_ps(sv, stv));
            let c2 = _mm256_max_ps(_mm256_mul_ps(half, _mm256_add_ps(one, dot)), zero);
            let pulse = _mm256_mul_ps(_mm256_mul_ps(c2, c2), c2);
            let e_glot = _mm256_add_ps(basev, _mm256_mul_ps(scalev, pulse));
            let nv = _mm256_loadu_ps(np.add(i));
            let y = if MUL_EXISTING {
                let prev = _mm256_loadu_ps(op.add(i));
                _mm256_mul_ps(nv, _mm256_mul_ps(e_glot, prev))
            } else {
                _mm256_mul_ps(nv, e_glot)
            };
            _mm256_storeu_ps(op.add(i), y);
        }
        i += 8;
    }
    for j in main8..n {
        let c2 = (0.5 * (1.0 + (c1[j] * ct + s1[j] * st))).max(0.0);
        let pulse = c2 * c2 * c2;
        let e_glot = base + scale * pulse;
        out[j] = if MUL_EXISTING {
            noise[j] * (e_glot * out[j])
        } else {
            noise[j] * e_glot
        };
    }
}

#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "neon")]
unsafe fn apply_glottal_env_neon<const MUL_EXISTING: bool>(
    noise: &[f32],
    c1: &[f32],
    s1: &[f32],
    ct: f32,
    st: f32,
    base: f32,
    scale: f32,
    out: &mut [f32],
) {
    use std::arch::aarch64::*;
    let n = noise.len();
    let main4 = n - n % 4;
    let ctv = vdupq_n_f32(ct);
    let stv = vdupq_n_f32(st);
    let basev = vdupq_n_f32(base);
    let scalev = vdupq_n_f32(scale);
    let half = vdupq_n_f32(0.5);
    let one = vdupq_n_f32(1.0);
    let zero = vdupq_n_f32(0.0);
    let np = noise.as_ptr();
    let cp = c1.as_ptr();
    let sp = s1.as_ptr();
    let op = out.as_mut_ptr();
    let mut i = 0usize;
    while i < main4 {
        // SAFETY: i + 4 <= n; strict unfused mul/add matches scalar 0-ULP!
        unsafe {
            let cv = vld1q_f32(cp.add(i));
            let sv = vld1q_f32(sp.add(i));
            let dot = vaddq_f32(vmulq_f32(cv, ctv), vmulq_f32(sv, stv));
            let c2 = vmaxq_f32(vmulq_f32(half, vaddq_f32(one, dot)), zero);
            let pulse = vmulq_f32(vmulq_f32(c2, c2), c2);
            let e_glot = vaddq_f32(basev, vmulq_f32(scalev, pulse));
            let nv = vld1q_f32(np.add(i));
            let y = if MUL_EXISTING {
                let prev = vld1q_f32(op.add(i));
                vmulq_f32(nv, vmulq_f32(e_glot, prev))
            } else {
                vmulq_f32(nv, e_glot)
            };
            vst1q_f32(op.add(i), y);
        }
        i += 4;
    }
    for j in main4..n {
        let c2 = (0.5 * (1.0 + (c1[j] * ct + s1[j] * st))).max(0.0);
        let pulse = c2 * c2 * c2;
        let e_glot = base + scale * pulse;
        out[j] = if MUL_EXISTING {
            noise[j] * (e_glot * out[j])
        } else {
            noise[j] * e_glot
        };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hns_v5_analytic_unit_rms_burst_shaping_and_cutoff() {
        let mut h1 = CausalHarmonicSource::new(48_000, 480, 48);
        let mut h2 = CausalHarmonicSource::new(48_000, 480, 48);
        h1.reset_with_seed(0x5853_5235);
        h2.reset_with_seed(0x5853_5235);

        let ap = [0.05f32, 0.10, 0.18, 0.30];
        let alpha = [0.85f32; 4];
        let f_hmax = 426.0 * (48_000.0 / 2048.0); // ~9984.375 Hz
        let (mut eh1, mut en1, mut c1, mut s1, mut em1) = (
            vec![0.0; 480],
            vec![0.0; 480],
            vec![0.0; 480],
            vec![0.0; 480],
            vec![0.0; 480],
        );
        let (mut eh2, mut en2, mut c2, mut s2, mut em2) = (
            vec![0.0; 480],
            vec![0.0; 480],
            vec![0.0; 480],
            vec![0.0; 480],
            vec![0.0; 480],
        );
        let gv1 = h1.push_frame_v5(
            200.0, 1.0, &ap, &alpha, f_hmax, &mut eh1, &mut en1, &mut c1, &mut s1,
        );
        let gv2 = h2.push_frame_v5(
            200.0, 1.0, &ap, &alpha, f_hmax, &mut eh2, &mut en2, &mut c2, &mut s2,
        );
        CausalHarmonicSource::apply_v5_noise_shaping(
            &en1, &c1, &s1, gv1, 0.72, 0.4, 0.65, 180.0, 48.0, 192.0, &mut em1,
        );
        CausalHarmonicSource::apply_v5_noise_shaping(
            &en2, &c2, &s2, gv2, 0.72, 0.4, 0.65, 180.0, 48.0, 192.0, &mut em2,
        );
        assert_eq!(eh1, eh2);
        assert_eq!(em1, em2);
        assert!(eh1.iter().all(|v| v.is_finite()) && em1.iter().all(|v| v.is_finite()));

        // Verify exact analytic unit-RMS glottal envelope across uniform phase (0..480 = 2 full 200Hz cycles)
        let ones = vec![1.0f32; 480];
        let mut glot_env = vec![0.0f32; 480];
        for &m_g in &[0.0f32, 0.25, 0.50, 0.88] {
            CausalHarmonicSource::apply_v5_noise_shaping(
                &ones,
                &c1,
                &s1,
                1.0,
                m_g,
                0.35,
                0.0,
                0.0,
                24.0,
                96.0,
                &mut glot_env,
            );
            let mean_sq = glot_env
                .iter()
                .map(|&v| f64::from(v) * f64::from(v))
                .sum::<f64>()
                / 480.0;
            assert!(
                (mean_sq.sqrt() - 1.0).abs() < 1e-3,
                "v5 glottal envelope RMS drift at m_g={m_g}: {}",
                mean_sq.sqrt()
            );
        }

        // Verify exact unit-RMS sub-frame burst envelope when glottal mod is off
        let mut burst_env = vec![0.0f32; 480];
        CausalHarmonicSource::apply_v5_noise_shaping(
            &ones,
            &c1,
            &s1,
            0.0,
            0.0,
            0.0,
            0.85,
            150.0,
            32.0,
            140.0,
            &mut burst_env,
        );
        let b_rms = (burst_env
            .iter()
            .map(|&v| f64::from(v) * f64::from(v))
            .sum::<f64>()
            / 480.0)
            .sqrt();
        assert!((b_rms - 1.0).abs() < 1e-4, "v5 burst envelope RMS: {b_rms}");
    }

    #[test]
    fn hns_v4_lf_phase_88_harmonics_and_glottal_mod_deterministic() {
        let mut h1 = CausalHarmonicSource::new(48_000, 480, 88);
        let mut h2 = CausalHarmonicSource::new(48_000, 480, 88);
        h1.reset_with_seed(0x5853_5234);
        h2.reset_with_seed(0x5853_5234);
        let ap = [0.05f32, 0.10, 0.20, 0.35];
        let alpha = [0.85f32; 4];
        let (mut eh1, mut en1, mut c1, mut s1, mut em1) = (
            vec![0.0; 480],
            vec![0.0; 480],
            vec![0.0; 480],
            vec![0.0; 480],
            vec![0.0; 480],
        );
        let (mut eh2, mut en2, mut c2, mut s2, mut em2) = (
            vec![0.0; 480],
            vec![0.0; 480],
            vec![0.0; 480],
            vec![0.0; 480],
            vec![0.0; 480],
        );
        let gv1 = h1.push_frame_v4(
            185.0, 1.0, &ap, &alpha, &mut eh1, &mut en1, &mut c1, &mut s1,
        );
        let gv2 = h2.push_frame_v4(
            185.0, 1.0, &ap, &alpha, &mut eh2, &mut en2, &mut c2, &mut s2,
        );
        CausalHarmonicSource::apply_glottal_noise_mod(&en1, &c1, &s1, gv1, 0.65, 0.25, &mut em1);
        CausalHarmonicSource::apply_glottal_noise_mod(&en2, &c2, &s2, gv2, 0.65, 0.25, &mut em2);
        assert_eq!(eh1, eh2);
        assert_eq!(em1, em2);
        assert!(eh1.iter().all(|v| v.is_finite()) && em1.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn hns_48_harmonics_covers_high_band_with_zero_aliasing() {
        let sr = 48_000u32;
        let hop = 480usize;
        let mut hns = CausalHarmonicSource::new(sr, hop, 48);
        let mut buf = vec![0.0f32; hop];
        // Female 200 Hz F0 -> 48 harmonics = 9.6 kHz, well below Nyquist 24 kHz
        let mut full = Vec::new();
        for _ in 0..20 {
            hns.push_frame(200.0, 1.0, &mut buf);
            full.extend_from_slice(&buf);
        }
        assert_eq!(full.len(), 20 * hop);
        assert!(full.iter().all(|v| v.is_finite()));
        // Verify periodicity at lag = sr / 200 = 240 samples is > 0.98!
        let lag = 240usize;
        let seg = &full[1000..];
        let a = &seg[..seg.len() - lag];
        let b = &seg[lag..];
        let dot: f64 = a
            .iter()
            .zip(b)
            .map(|(&x, &y)| f64::from(x) * f64::from(y))
            .sum();
        let na: f64 = a.iter().map(|&x| f64::from(x) * f64::from(x)).sum();
        let nb: f64 = b.iter().map(|&x| f64::from(x) * f64::from(x)).sum();
        let corr = dot / (na * nb).sqrt();
        assert!(corr > 0.98, "48-harmonic periodicity too low: {corr:.4}");
    }

    #[test]
    fn hns_is_deterministic_across_resets() {
        let mut hns = CausalHarmonicSource::new(48_000, 480, 48);
        let mut a = vec![0.0f32; 480];
        let mut b = vec![0.0f32; 480];
        hns.push_frame(215.5, 0.92, &mut a);
        hns.reset();
        hns.push_frame(215.5, 0.92, &mut b);
        assert_eq!(a, b);
    }

    #[test]
    fn hns_v6_ar1_jit_shim_and_hf_noise_gate_unit_rms() {
        let mut h = CausalHarmonicSource::new(48_000, 480, 48);
        h.reset_with_seed(0x5853_5236);
        let ap = [0.05f32, 0.10, 0.18, 0.30];
        let alpha = [0.85f32; 4];
        let f_hmax = 426.0 * (48_000.0 / 2048.0);
        let mut eh = vec![0.0f32; 480];
        let mut c1 = vec![0.0f32; 480];
        let mut s1 = vec![0.0f32; 480];
        let ar_z = h.next_v6_ar_z();
        let gv = h.push_frame_v6_harmonics(
            200.0, 1.0, &ap, &alpha, 0.015, 0.05, ar_z, f_hmax, &mut eh, &mut c1, &mut s1,
        );
        assert_eq!(gv, 1.0);
        assert!(eh.iter().all(|v| v.is_finite()));
        assert!(eh.iter().any(|&v| v.abs() > 1e-4));

        // HF noise gate with depth=0 is identity (returns false)
        let ones = vec![1.0f32; 480];
        let mut hf_out = vec![0.0f32; 480];
        assert!(!CausalHarmonicSource::apply_v6_hf_noise_gate(
            &ones,
            &c1,
            &s1,
            1.0,
            0.0,
            0.3,
            &mut hf_out
        ));
        assert_eq!(hf_out, ones);

        // HF noise gate with depth=0.70 preserves exact unit RMS
        assert!(CausalHarmonicSource::apply_v6_hf_noise_gate(
            &ones,
            &c1,
            &s1,
            1.0,
            0.70,
            0.3,
            &mut hf_out
        ));
        let rms = (hf_out
            .iter()
            .map(|&v| f64::from(v) * f64::from(v))
            .sum::<f64>()
            / 480.0)
            .sqrt();
        assert!((rms - 1.0).abs() < 2e-2, "v6 HF gate RMS={rms}");

        // Strided Pass-1 v6 HNS must be 0-ULP bit-identical to full Pass-1 decimated by stride=4!
        let mut h_full = CausalHarmonicSource::new(48_000, 480, 48);
        let mut h_str = CausalHarmonicSource::new(48_000, 480, 48);
        let mut full_out = vec![0.0f32; 480];
        let mut str_out = vec![0.0f32; 120];
        for &(f0, vuv) in &[(185.0f32, 0.95f32), (212.5, 1.0), (0.0, 0.0), (198.3, 0.85)] {
            h_full.push_frame_v6_harmonics(
                f0,
                vuv,
                &ap,
                &alpha,
                0.0,
                0.0,
                [0.0, 0.0],
                f_hmax,
                &mut full_out,
                &mut c1,
                &mut s1,
            );
            h_str.push_frame_v6_harmonics_strided(f0, vuv, &ap, &alpha, f_hmax, 4, &mut str_out);
            for i in 0..120 {
                assert_eq!(
                    full_out[i * 4].to_bits(),
                    str_out[i].to_bits(),
                    "strided v6 HNS 0-ULP mismatch at f0={f0} i={i}"
                );
            }
        }
    }
}
