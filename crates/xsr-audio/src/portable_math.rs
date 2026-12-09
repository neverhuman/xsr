//! Pure IEEE-754 unfused floating-point math mirroring JSR `ultra-frontend/src/portable_math.rs`,
//! with 0-ULP bit-identical ARM64 NEON and x86-64 AVX2 vectorization.

use std::f64::consts::FRAC_PI_2;

const PI_2_HI: f64 = 1.570_796_326_734_125_6_f64;
const PI_2_LO: f64 = 6.077_100_506_506_192e-11_f64;

const S1: f64 = -1.0 / 6.0;
const S2: f64 = 1.0 / 120.0;
const S3: f64 = -1.0 / 5_040.0;
const S4: f64 = 1.0 / 362_880.0;
const S5: f64 = -1.0 / 39_916_800.0;
const S6: f64 = 1.0 / 6_227_020_800.0;
const S7: f64 = -1.0 / 1_307_674_368_000.0;

const C1: f64 = -0.5;
const C2: f64 = 1.0 / 24.0;
const C3: f64 = -1.0 / 720.0;
const C4: f64 = 1.0 / 40_320.0;
const C5: f64 = -1.0 / 3_628_800.0;
const C6: f64 = 1.0 / 479_001_600.0;
const C7: f64 = -1.0 / 87_178_291_200.0;

/// Deterministic `(sin(x), cos(x))` in unfused IEEE-754 `f64` (zero `libm`).
#[inline]
pub fn sin_cos_portable(x: f64) -> (f64, f64) {
    let q = (x / FRAC_PI_2).round();
    let k = (q as i64).rem_euclid(4);
    let r = (x - q * PI_2_HI) - q * PI_2_LO;
    let r2 = r * r;

    let s =
        r * (1.0 + r2 * (S1 + r2 * (S2 + r2 * (S3 + r2 * (S4 + r2 * (S5 + r2 * (S6 + r2 * S7)))))));

    let c = 1.0 + r2 * (C1 + r2 * (C2 + r2 * (C3 + r2 * (C4 + r2 * (C5 + r2 * (C6 + r2 * C7))))));

    match k {
        0 => (s, c),
        1 => (c, -s),
        2 => (-s, -c),
        _ => (-c, s),
    }
}

/// 4-wide 0-ULP bit-identical `(sin(x), cos(x))` using strict unfused IEEE-754 SIMD.
#[inline]
pub fn sin_cos_portable_x4(x: [f64; 4]) -> ([f64; 4], [f64; 4]) {
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is mandatory on aarch64.
        return unsafe { sin_cos_portable_x4_neon(x) };
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 detected at runtime.
            return unsafe { sin_cos_portable_x4_avx2(x) };
        }
    }
    #[allow(unreachable_code)]
    {
        let (s0, c0) = sin_cos_portable(x[0]);
        let (s1, c1) = sin_cos_portable(x[1]);
        let (s2, c2) = sin_cos_portable(x[2]);
        let (s3, c3) = sin_cos_portable(x[3]);
        ([s0, s1, s2, s3], [c0, c1, c2, c3])
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn sin_cos_portable_x4_neon(x: [f64; 4]) -> ([f64; 4], [f64; 4]) {
    use std::arch::aarch64::*;
    // SAFETY: local 4-element arrays; strict unfused vmulq_f64 + vaddq_f64 matches scalar 0-ULP.
    unsafe {
        let x0 = vld1q_f64(x.as_ptr());
        let x1 = vld1q_f64(x.as_ptr().add(2));
        let half_pi = vdupq_n_f64(FRAC_PI_2);
        // vrndaq_f64 = round ties away from zero, bit-identical to Rust f64::round().
        let q0 = vrndaq_f64(vdivq_f64(x0, half_pi));
        let q1 = vrndaq_f64(vdivq_f64(x1, half_pi));

        let hi = vdupq_n_f64(PI_2_HI);
        let lo = vdupq_n_f64(PI_2_LO);
        let r0 = vsubq_f64(vsubq_f64(x0, vmulq_f64(q0, hi)), vmulq_f64(q0, lo));
        let r1 = vsubq_f64(vsubq_f64(x1, vmulq_f64(q1, hi)), vmulq_f64(q1, lo));
        let r2_0 = vmulq_f64(r0, r0);
        let r2_1 = vmulq_f64(r1, r1);

        let one = vdupq_n_f64(1.0);
        let mut s0 = vaddq_f64(vdupq_n_f64(S6), vmulq_f64(r2_0, vdupq_n_f64(S7)));
        let mut s1 = vaddq_f64(vdupq_n_f64(S6), vmulq_f64(r2_1, vdupq_n_f64(S7)));
        let mut c0 = vaddq_f64(vdupq_n_f64(C6), vmulq_f64(r2_0, vdupq_n_f64(C7)));
        let mut c1 = vaddq_f64(vdupq_n_f64(C6), vmulq_f64(r2_1, vdupq_n_f64(C7)));

        macro_rules! horner {
            ($sk:expr, $ck:expr) => {
                s0 = vaddq_f64(vdupq_n_f64($sk), vmulq_f64(r2_0, s0));
                s1 = vaddq_f64(vdupq_n_f64($sk), vmulq_f64(r2_1, s1));
                c0 = vaddq_f64(vdupq_n_f64($ck), vmulq_f64(r2_0, c0));
                c1 = vaddq_f64(vdupq_n_f64($ck), vmulq_f64(r2_1, c1));
            };
        }
        horner!(S5, C5);
        horner!(S4, C4);
        horner!(S3, C3);
        horner!(S2, C2);
        horner!(S1, C1);

        s0 = vmulq_f64(r0, vaddq_f64(one, vmulq_f64(r2_0, s0)));
        s1 = vmulq_f64(r1, vaddq_f64(one, vmulq_f64(r2_1, s1)));
        c0 = vaddq_f64(one, vmulq_f64(r2_0, c0));
        c1 = vaddq_f64(one, vmulq_f64(r2_1, c1));

        let mut sv = [0.0f64; 4];
        let mut cv = [0.0f64; 4];
        let mut qv = [0.0f64; 4];
        vst1q_f64(sv.as_mut_ptr(), s0);
        vst1q_f64(sv.as_mut_ptr().add(2), s1);
        vst1q_f64(cv.as_mut_ptr(), c0);
        vst1q_f64(cv.as_mut_ptr().add(2), c1);
        vst1q_f64(qv.as_mut_ptr(), q0);
        vst1q_f64(qv.as_mut_ptr().add(2), q1);

        let mut out_s = [0.0f64; 4];
        let mut out_c = [0.0f64; 4];
        for i in 0..4 {
            let k = (qv[i] as i64) & 3;
            let (si, ci) = (sv[i], cv[i]);
            let (rs, rc) = match k {
                0 => (si, ci),
                1 => (ci, -si),
                2 => (-si, -ci),
                _ => (-ci, si),
            };
            out_s[i] = rs;
            out_c[i] = rc;
        }
        (out_s, out_c)
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn sin_cos_portable_x4_avx2(x: [f64; 4]) -> ([f64; 4], [f64; 4]) {
    use std::arch::x86_64::*;
    let qv = [
        (x[0] / FRAC_PI_2).round(),
        (x[1] / FRAC_PI_2).round(),
        (x[2] / FRAC_PI_2).round(),
        (x[3] / FRAC_PI_2).round(),
    ];
    // SAFETY: local 4-element arrays; strict unfused mul+add (no FMA) matches scalar 0-ULP.
    unsafe {
        let xv = _mm256_loadu_pd(x.as_ptr());
        let q = _mm256_loadu_pd(qv.as_ptr());
        let r = _mm256_sub_pd(
            _mm256_sub_pd(xv, _mm256_mul_pd(q, _mm256_set1_pd(PI_2_HI))),
            _mm256_mul_pd(q, _mm256_set1_pd(PI_2_LO)),
        );
        let r2 = _mm256_mul_pd(r, r);
        let one = _mm256_set1_pd(1.0);

        let mut s = _mm256_add_pd(_mm256_set1_pd(S6), _mm256_mul_pd(r2, _mm256_set1_pd(S7)));
        let mut c = _mm256_add_pd(_mm256_set1_pd(C6), _mm256_mul_pd(r2, _mm256_set1_pd(C7)));
        for &(sk, ck) in &[(S5, C5), (S4, C4), (S3, C3), (S2, C2), (S1, C1)] {
            s = _mm256_add_pd(_mm256_set1_pd(sk), _mm256_mul_pd(r2, s));
            c = _mm256_add_pd(_mm256_set1_pd(ck), _mm256_mul_pd(r2, c));
        }
        s = _mm256_mul_pd(r, _mm256_add_pd(one, _mm256_mul_pd(r2, s)));
        c = _mm256_add_pd(one, _mm256_mul_pd(r2, c));

        let mut sv = [0.0f64; 4];
        let mut cv = [0.0f64; 4];
        _mm256_storeu_pd(sv.as_mut_ptr(), s);
        _mm256_storeu_pd(cv.as_mut_ptr(), c);
        let mut out_s = [0.0f64; 4];
        let mut out_c = [0.0f64; 4];
        for i in 0..4 {
            let k = (qv[i] as i64) & 3;
            let (si, ci) = (sv[i], cv[i]);
            let (rs, rc) = match k {
                0 => (si, ci),
                1 => (ci, -si),
                2 => (-si, -ci),
                _ => (-ci, si),
            };
            out_s[i] = rs;
            out_c[i] = rc;
        }
        (out_s, out_c)
    }
}

pub fn build_portable_fft_twiddles<const N: usize>() -> ([f64; N], [f64; N]) {
    let mut tw_re = [0.0f64; N];
    let mut tw_im = [0.0f64; N];
    let mut len = 2usize;
    while len <= N {
        let half = len / 2;
        for k in 0..half {
            let ang = -2.0 * std::f64::consts::PI * (k as f64) / (len as f64);
            let (s, c) = sin_cos_portable(ang);
            tw_re[half + k] = c;
            tw_im[half + k] = s;
        }
        len <<= 1;
    }
    (tw_re, tw_im)
}

pub fn build_portable_fft_bitrev<const N: usize>() -> Vec<(u16, u16)> {
    let mut pairs = Vec::with_capacity(N / 2);
    let mut j = 0usize;
    for i in 1..N {
        let mut bit = N >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            pairs.push((i as u16, j as u16));
        }
    }
    pairs
}

#[cfg(any(test, not(any(target_arch = "aarch64", target_arch = "x86_64"))))]
pub(crate) fn fft_in_place_portable_scalar<const N: usize>(
    re: &mut [f64; N],
    im: &mut [f64; N],
    tw_re: &[f64; N],
    tw_im: &[f64; N],
    bitrev: &[(u16, u16)],
) {
    for &(i, j) in bitrev {
        let (iu, ju) = (i as usize, j as usize);
        re.swap(iu, ju);
        im.swap(iu, ju);
    }
    let mut len = 2usize;
    while len <= N {
        let half = len / 2;
        let tw_r = &tw_re[half..half + half];
        let tw_i = &tw_im[half..half + half];
        let mut start = 0usize;
        while start < N {
            for k in 0..half {
                let w_re = tw_r[k];
                let w_im = tw_i[k];
                let a = start + k;
                let b = a + half;
                let u_re = re[a];
                let u_im = im[a];
                let b_re = re[b];
                let b_im = im[b];
                let v_re = b_re * w_re - b_im * w_im;
                let v_im = b_re * w_im + b_im * w_re;
                re[a] = u_re + v_re;
                im[a] = u_im + v_im;
                re[b] = u_re - v_re;
                im[b] = u_im - v_im;
            }
            start += len;
        }
        len <<= 1;
    }
}

pub fn fft_in_place_portable_with_bitrev<const N: usize>(
    re: &mut [f64; N],
    im: &mut [f64; N],
    tw_re: &[f64; N],
    tw_im: &[f64; N],
    bitrev: &[(u16, u16)],
) {
    #[cfg(target_arch = "aarch64")]
    {
        if N >= 16 && N.is_power_of_two() {
            // SAFETY: NEON is mandatory on aarch64.
            unsafe { fft_in_place_neon::<N>(re, im, tw_re, tw_im, bitrev) };
            return;
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if N >= 16 && N.is_power_of_two() && std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 detected at runtime.
            unsafe { fft_in_place_avx2::<N>(re, im, tw_re, tw_im, bitrev) };
            return;
        }
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        fft_in_place_portable_scalar(re, im, tw_re, tw_im, bitrev);
    }
    #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
    {
        for &(i, j) in bitrev {
            let (iu, ju) = (i as usize, j as usize);
            re.swap(iu, ju);
            im.swap(iu, ju);
        }
        let mut len = 2usize;
        while len <= N {
            let half = len / 2;
            let tw_r = &tw_re[half..half + half];
            let tw_i = &tw_im[half..half + half];
            let mut start = 0usize;
            while start < N {
                for k in 0..half {
                    let w_re = tw_r[k];
                    let w_im = tw_i[k];
                    let a = start + k;
                    let b = a + half;
                    let u_re = re[a];
                    let u_im = im[a];
                    let b_re = re[b];
                    let b_im = im[b];
                    let v_re = b_re * w_re - b_im * w_im;
                    let v_im = b_re * w_im + b_im * w_re;
                    re[a] = u_re + v_re;
                    im[a] = u_im + v_im;
                    re[b] = u_re - v_re;
                    im[b] = u_im - v_im;
                }
                start += len;
            }
            len <<= 1;
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn fft_in_place_neon<const N: usize>(
    re: &mut [f64; N],
    im: &mut [f64; N],
    tw_re: &[f64; N],
    tw_im: &[f64; N],
    bitrev: &[(u16, u16)],
) {
    use std::arch::aarch64::*;
    let rp = re.as_mut_ptr();
    let ip = im.as_mut_ptr();
    // Bit-reversal permutation (bounds checked by debug_assert + check against N)
    for &(i, j) in bitrev {
        let (iu, ju) = (i as usize, j as usize);
        if iu < N && ju < N {
            // SAFETY: iu < N && ju < N.
            unsafe {
                std::ptr::swap(rp.add(iu), rp.add(ju));
                std::ptr::swap(ip.add(iu), ip.add(ju));
            }
        }
    }

    // Stage len=2 (half=1, w=(1,0) exact since ang=0.0): 2-wide NEON deinterleaved butterflies!
    let mut start = 0usize;
    while start < N {
        // SAFETY: start + 4 <= N (N >= 16 power of two).
        unsafe {
            let r2 = vld2q_f64(rp.add(start)); // .0 = [re[0], re[2]], .1 = [re[1], re[3]]
            let i2 = vld2q_f64(ip.add(start)); // .0 = [im[0], im[2]], .1 = [im[1], im[3]]
            vst2q_f64(
                rp.add(start),
                float64x2x2_t(vaddq_f64(r2.0, r2.1), vsubq_f64(r2.0, r2.1)),
            );
            vst2q_f64(
                ip.add(start),
                float64x2x2_t(vaddq_f64(i2.0, i2.1), vsubq_f64(i2.0, i2.1)),
            );
        }
        start += 4;
    }

    // Helper macro for interleaved 4-wide (2x float64x2_t) strict unfused NEON complex butterfly!
    // Interleaving 2 independent pairs hides M3's FP64 mul->add latency across all 4 FP pipes (0-ULP exact!).
    macro_rules! bfly4_neon {
        ($a0:expr, $b0:expr, $wr0:expr, $wi0:expr, $a1:expr, $b1:expr, $wr1:expr, $wi1:expr) => {{
            let ur0 = vld1q_f64(rp.add($a0));
            let ur1 = vld1q_f64(rp.add($a1));
            let ui0 = vld1q_f64(ip.add($a0));
            let ui1 = vld1q_f64(ip.add($a1));
            let br0 = vld1q_f64(rp.add($b0));
            let br1 = vld1q_f64(rp.add($b1));
            let bi0 = vld1q_f64(ip.add($b0));
            let bi1 = vld1q_f64(ip.add($b1));
            let pr0 = vmulq_f64(br0, $wr0);
            let pr1 = vmulq_f64(br1, $wr1);
            let qr0 = vmulq_f64(bi0, $wi0);
            let qr1 = vmulq_f64(bi1, $wi1);
            let pi0 = vmulq_f64(br0, $wi0);
            let pi1 = vmulq_f64(br1, $wi1);
            let qi0 = vmulq_f64(bi0, $wr0);
            let qi1 = vmulq_f64(bi1, $wr1);
            let vr0 = vsubq_f64(pr0, qr0);
            let vr1 = vsubq_f64(pr1, qr1);
            let vi0 = vaddq_f64(pi0, qi0);
            let vi1 = vaddq_f64(pi1, qi1);
            vst1q_f64(rp.add($a0), vaddq_f64(ur0, vr0));
            vst1q_f64(rp.add($a1), vaddq_f64(ur1, vr1));
            vst1q_f64(ip.add($a0), vaddq_f64(ui0, vi0));
            vst1q_f64(ip.add($a1), vaddq_f64(ui1, vi1));
            vst1q_f64(rp.add($b0), vsubq_f64(ur0, vr0));
            vst1q_f64(rp.add($b1), vsubq_f64(ur1, vr1));
            vst1q_f64(ip.add($b0), vsubq_f64(ui0, vi0));
            vst1q_f64(ip.add($b1), vsubq_f64(ui1, vi1));
        }};
    }

    // Stage len=4 (half=2): hoist exact twiddles tw_re[2..4], tw_im[2..4], process 2 blocks/iter!
    unsafe {
        let wr = vld1q_f64(tw_re.as_ptr().add(2));
        let wi = vld1q_f64(tw_im.as_ptr().add(2));
        let mut s = 0usize;
        while s < N {
            bfly4_neon!(s, s + 2, wr, wi, s + 4, s + 6, wr, wi);
            s += 8;
        }
    }

    // Stage len=8 (half=4): hoist all 4 twiddles into registers outside the `start` loop!
    unsafe {
        let wr0 = vld1q_f64(tw_re.as_ptr().add(4));
        let wr1 = vld1q_f64(tw_re.as_ptr().add(6));
        let wi0 = vld1q_f64(tw_im.as_ptr().add(4));
        let wi1 = vld1q_f64(tw_im.as_ptr().add(6));
        let mut s = 0usize;
        while s < N {
            bfly4_neon!(s, s + 4, wr0, wi0, s + 2, s + 6, wr1, wi1);
            s += 8;
        }
    }

    // Stage len=16 (half=8): hoist all 8 twiddles into registers outside the `start` loop!
    unsafe {
        let wr0 = vld1q_f64(tw_re.as_ptr().add(8));
        let wr1 = vld1q_f64(tw_re.as_ptr().add(10));
        let wr2 = vld1q_f64(tw_re.as_ptr().add(12));
        let wr3 = vld1q_f64(tw_re.as_ptr().add(14));
        let wi0 = vld1q_f64(tw_im.as_ptr().add(8));
        let wi1 = vld1q_f64(tw_im.as_ptr().add(10));
        let wi2 = vld1q_f64(tw_im.as_ptr().add(12));
        let wi3 = vld1q_f64(tw_im.as_ptr().add(14));
        let mut s = 0usize;
        while s < N {
            bfly4_neon!(s, s + 8, wr0, wi0, s + 2, s + 10, wr1, wi1);
            bfly4_neon!(s + 4, s + 12, wr2, wi2, s + 6, s + 14, wr3, wi3);
            s += 16;
        }
    }

    // Stages len = 32..=N (half >= 16, multiple of 4): 4-wide interleaved NEON!
    let mut len = 32usize;
    while len <= N {
        let half = len / 2;
        let trp = unsafe { tw_re.as_ptr().add(half) };
        let tip = unsafe { tw_im.as_ptr().add(half) };
        let mut s = 0usize;
        while s < N {
            let mut k = 0usize;
            while k < half {
                // SAFETY: s + k + half + 4 <= N and k + 4 <= half.
                unsafe {
                    let wr0 = vld1q_f64(trp.add(k));
                    let wi0 = vld1q_f64(tip.add(k));
                    let wr1 = vld1q_f64(trp.add(k + 2));
                    let wi1 = vld1q_f64(tip.add(k + 2));
                    let a0 = s + k;
                    let b0 = a0 + half;
                    bfly4_neon!(a0, b0, wr0, wi0, a0 + 2, b0 + 2, wr1, wi1);
                }
                k += 4;
            }
            s += len;
        }
        len <<= 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn fft_in_place_avx2<const N: usize>(
    re: &mut [f64; N],
    im: &mut [f64; N],
    tw_re: &[f64; N],
    tw_im: &[f64; N],
    bitrev: &[(u16, u16)],
) {
    use std::arch::x86_64::*;
    let rp = re.as_mut_ptr();
    let ip = im.as_mut_ptr();
    for &(i, j) in bitrev {
        let (iu, ju) = (i as usize, j as usize);
        if iu < N && ju < N {
            // SAFETY: iu < N && ju < N.
            unsafe {
                std::ptr::swap(rp.add(iu), rp.add(ju));
                std::ptr::swap(ip.add(iu), ip.add(ju));
            }
        }
    }

    // Stage len=2 (half=1, w=(1,0) exact since ang=0.0): 4-wide AVX2 deinterleaved butterflies!
    let mut start = 0usize;
    while start < N {
        // SAFETY: start + 4 <= N (N >= 16 power of two); strict unfused add/sub = 0-ULP exact!
        unsafe {
            let rv = _mm256_loadu_pd(rp.add(start)); // [r0, r1, r2, r3]
            let iv = _mm256_loadu_pd(ip.add(start)); // [i0, i1, i2, i3]
            let r_even = _mm256_unpacklo_pd(rv, rv); // [r0, r0, r2, r2]
            let r_odd = _mm256_unpackhi_pd(rv, rv); // [r1, r1, r3, r3]
            let i_even = _mm256_unpacklo_pd(iv, iv);
            let i_odd = _mm256_unpackhi_pd(iv, iv);
            // addsub: lane0 = even - odd, lane1 = even + odd; negate odd to get [even+odd, even-odd]
            let r_add = _mm256_add_pd(r_even, r_odd);
            let r_sub = _mm256_sub_pd(r_even, r_odd);
            let i_add = _mm256_add_pd(i_even, i_odd);
            let i_sub = _mm256_sub_pd(i_even, i_odd);
            _mm256_storeu_pd(rp.add(start), _mm256_blend_pd::<0b1010>(r_add, r_sub));
            _mm256_storeu_pd(ip.add(start), _mm256_blend_pd::<0b1010>(i_add, i_sub));
        }
        start += 4;
    }

    // Stage len=4 (half=2): hoist exact twiddles tw_re[2..4], tw_im[2..4] broadcast into YMM (2 blocks/iter, 0-ULP!).
    unsafe {
        let wr_128 = _mm_loadu_pd(tw_re.as_ptr().add(2));
        let wi_128 = _mm_loadu_pd(tw_im.as_ptr().add(2));
        let wr = _mm256_set_m128d(wr_128, wr_128);
        let wi = _mm256_set_m128d(wi_128, wi_128);
        let mut s = 0usize;
        while s < N {
            // Load two blocks [s..s+4] and [s+4..s+8], pack u=[s..s+2, s+4..s+6] and b=[s+2..s+4, s+6..s+8]
            let ur = _mm256_set_m128d(_mm_loadu_pd(rp.add(s + 4)), _mm_loadu_pd(rp.add(s)));
            let ui = _mm256_set_m128d(_mm_loadu_pd(ip.add(s + 4)), _mm_loadu_pd(ip.add(s)));
            let br = _mm256_set_m128d(_mm_loadu_pd(rp.add(s + 6)), _mm_loadu_pd(rp.add(s + 2)));
            let bi = _mm256_set_m128d(_mm_loadu_pd(ip.add(s + 6)), _mm_loadu_pd(ip.add(s + 2)));
            let vr = _mm256_sub_pd(_mm256_mul_pd(br, wr), _mm256_mul_pd(bi, wi));
            let vi = _mm256_add_pd(_mm256_mul_pd(br, wi), _mm256_mul_pd(bi, wr));
            let ar = _mm256_add_pd(ur, vr);
            let ai = _mm256_add_pd(ui, vi);
            let dr = _mm256_sub_pd(ur, vr);
            let di = _mm256_sub_pd(ui, vi);
            _mm_storeu_pd(rp.add(s), _mm256_castpd256_pd128(ar));
            _mm_storeu_pd(rp.add(s + 2), _mm256_castpd256_pd128(dr));
            _mm_storeu_pd(rp.add(s + 4), _mm256_extractf128_pd::<1>(ar));
            _mm_storeu_pd(rp.add(s + 6), _mm256_extractf128_pd::<1>(dr));
            _mm_storeu_pd(ip.add(s), _mm256_castpd256_pd128(ai));
            _mm_storeu_pd(ip.add(s + 2), _mm256_castpd256_pd128(di));
            _mm_storeu_pd(ip.add(s + 4), _mm256_extractf128_pd::<1>(ai));
            _mm_storeu_pd(ip.add(s + 6), _mm256_extractf128_pd::<1>(di));
            s += 8;
        }
    }

    // 4-wide strict unfused AVX2 complex butterfly (no FMA -> 0-ULP bit-identical to scalar!).
    macro_rules! bfly4_avx2 {
        ($a_off:expr, $b_off:expr, $wr:expr, $wi:expr) => {{
            let ur = _mm256_loadu_pd(rp.add($a_off));
            let ui = _mm256_loadu_pd(ip.add($a_off));
            let br = _mm256_loadu_pd(rp.add($b_off));
            let bi = _mm256_loadu_pd(ip.add($b_off));
            let vr = _mm256_sub_pd(_mm256_mul_pd(br, $wr), _mm256_mul_pd(bi, $wi));
            let vi = _mm256_add_pd(_mm256_mul_pd(br, $wi), _mm256_mul_pd(bi, $wr));
            _mm256_storeu_pd(rp.add($a_off), _mm256_add_pd(ur, vr));
            _mm256_storeu_pd(ip.add($a_off), _mm256_add_pd(ui, vi));
            _mm256_storeu_pd(rp.add($b_off), _mm256_sub_pd(ur, vr));
            _mm256_storeu_pd(ip.add($b_off), _mm256_sub_pd(ui, vi));
        }};
    }

    // Stage len=8 (half=4): hoist single YMM twiddle pair outside loop.
    unsafe {
        let wr = _mm256_loadu_pd(tw_re.as_ptr().add(4));
        let wi = _mm256_loadu_pd(tw_im.as_ptr().add(4));
        let mut s = 0usize;
        while s < N {
            bfly4_avx2!(s, s + 4, wr, wi);
            s += 8;
        }
    }

    // Stage len=16 (half=8): hoist two YMM twiddle pairs outside loop.
    unsafe {
        let wr0 = _mm256_loadu_pd(tw_re.as_ptr().add(8));
        let wr1 = _mm256_loadu_pd(tw_re.as_ptr().add(12));
        let wi0 = _mm256_loadu_pd(tw_im.as_ptr().add(8));
        let wi1 = _mm256_loadu_pd(tw_im.as_ptr().add(12));
        let mut s = 0usize;
        while s < N {
            bfly4_avx2!(s, s + 8, wr0, wi0);
            bfly4_avx2!(s + 4, s + 12, wr1, wi1);
            s += 16;
        }
    }

    // Stages len = 32..=N (half >= 16, multiple of 8).
    let mut len = 32usize;
    while len <= N {
        let half = len / 2;
        let trp = unsafe { tw_re.as_ptr().add(half) };
        let tip = unsafe { tw_im.as_ptr().add(half) };
        let mut s = 0usize;
        while s < N {
            let mut k = 0usize;
            while k < half {
                // SAFETY: s + k + half + 8 <= N and k + 8 <= half.
                unsafe {
                    let wr0 = _mm256_loadu_pd(trp.add(k));
                    let wi0 = _mm256_loadu_pd(tip.add(k));
                    let wr1 = _mm256_loadu_pd(trp.add(k + 4));
                    let wi1 = _mm256_loadu_pd(tip.add(k + 4));
                    let a0 = s + k;
                    let b0 = a0 + half;
                    bfly4_avx2!(a0, b0, wr0, wi0);
                    bfly4_avx2!(a0 + 4, b0 + 4, wr1, wi1);
                }
                k += 8;
            }
            s += len;
        }
        len <<= 1;
    }
}

/// Portable 0-ULP deterministic `exp(x)` matching `xsr_kernels::scalar::exp_approx` (zero libm).
#[inline]
pub fn exp_portable(x: f32) -> f32 {
    const EXP_HI: f32 = 88.376_26;
    const EXP_LO: f32 = -88.376_26;
    const LOG2E: f32 = std::f32::consts::LOG2_E;
    const LN2_HI: f32 = 0.693_359_4;
    const LN2_LO: f32 = -2.121_944_4e-4;
    const EXP_P: [f32; 6] = [
        1.987_569_1e-4,
        1.398_199_9e-3,
        8.333_452e-3,
        4.166_579_6e-2,
        1.666_666_5e-1,
        0.5,
    ];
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

/// 4-wide 0-ULP deterministic `exp(x)` matching `exp_portable` bit-for-bit across NEON/AVX2/scalar.
#[inline]
pub fn exp_portable_x4(x: [f32; 4]) -> [f32; 4] {
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is mandatory on aarch64.
        return unsafe { exp_portable_x4_neon(x) };
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: AVX2+FMA detected at runtime.
            return unsafe { exp_portable_x4_fma(x) };
        }
    }
    #[allow(unreachable_code)]
    [
        exp_portable(x[0]),
        exp_portable(x[1]),
        exp_portable(x[2]),
        exp_portable(x[3]),
    ]
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn exp_portable_x4_neon(x: [f32; 4]) -> [f32; 4] {
    use std::arch::aarch64::*;
    const EXP_HI: f32 = 88.376_26;
    const EXP_LO: f32 = -88.376_26;
    const LOG2E: f32 = std::f32::consts::LOG2_E;
    const LN2_HI: f32 = 0.693_359_4;
    const LN2_LO: f32 = -2.121_944_4e-4;
    const EXP_P: [f32; 6] = [
        1.987_569_1e-4,
        1.398_199_9e-3,
        8.333_452e-3,
        4.166_579_6e-2,
        1.666_666_5e-1,
        0.5,
    ];
    unsafe {
        let xv = vld1q_f32(x.as_ptr());
        let xv = vminq_f32(vmaxq_f32(xv, vdupq_n_f32(EXP_LO)), vdupq_n_f32(EXP_HI));
        let fx = vrndnq_f32(vmulq_f32(xv, vdupq_n_f32(LOG2E)));
        let r = vfmsq_f32(xv, fx, vdupq_n_f32(LN2_HI));
        let r = vfmsq_f32(r, fx, vdupq_n_f32(LN2_LO));
        let z = vmulq_f32(r, r);
        let mut y = vdupq_n_f32(EXP_P[0]);
        for &c in &EXP_P[1..] {
            y = vfmaq_f32(vdupq_n_f32(c), y, r);
        }
        let y = vaddq_f32(vfmaq_f32(r, y, z), vdupq_n_f32(1.0));
        let e = vaddq_s32(vcvtnq_s32_f32(fx), vdupq_n_s32(127));
        let e = vminq_s32(vmaxq_s32(e, vdupq_n_s32(0)), vdupq_n_s32(255));
        let pow2 = vreinterpretq_f32_s32(vshlq_n_s32::<23>(e));
        let mut out = [0.0f32; 4];
        vst1q_f32(out.as_mut_ptr(), vmulq_f32(y, pow2));
        out
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn exp_portable_x4_fma(x: [f32; 4]) -> [f32; 4] {
    use std::arch::x86_64::*;
    const EXP_HI: f32 = 88.376_26;
    const EXP_LO: f32 = -88.376_26;
    const LOG2E: f32 = std::f32::consts::LOG2_E;
    const LN2_HI: f32 = 0.693_359_4;
    const LN2_LO: f32 = -2.121_944_4e-4;
    const EXP_P: [f32; 6] = [
        1.987_569_1e-4,
        1.398_199_9e-3,
        8.333_452e-3,
        4.166_579_6e-2,
        1.666_666_5e-1,
        0.5,
    ];
    unsafe {
        let xv = _mm_loadu_ps(x.as_ptr());
        let xv = _mm_min_ps(_mm_max_ps(xv, _mm_set1_ps(EXP_LO)), _mm_set1_ps(EXP_HI));
        let fx = _mm_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(_mm_mul_ps(
            xv,
            _mm_set1_ps(LOG2E),
        ));
        let r = _mm_fnmadd_ps(fx, _mm_set1_ps(LN2_HI), xv);
        let r = _mm_fnmadd_ps(fx, _mm_set1_ps(LN2_LO), r);
        let z = _mm_mul_ps(r, r);
        let mut y = _mm_set1_ps(EXP_P[0]);
        for &c in &EXP_P[1..] {
            y = _mm_fmadd_ps(y, r, _mm_set1_ps(c));
        }
        let y = _mm_add_ps(_mm_fmadd_ps(y, z, r), _mm_set1_ps(1.0));
        let e = _mm_add_epi32(_mm_cvtps_epi32(fx), _mm_set1_epi32(127));
        let e = _mm_min_epi32(_mm_max_epi32(e, _mm_setzero_si128()), _mm_set1_epi32(255));
        let mut out = [0.0f32; 4];
        _mm_storeu_ps(
            out.as_mut_ptr(),
            _mm_mul_ps(y, _mm_castsi128_ps(_mm_slli_epi32::<23>(e))),
        );
        out
    }
}

/// Portable 0-ULP deterministic `tanh(x)` built on `exp_portable` (zero libm).
#[inline]
pub fn tanh_portable(x: f32) -> f32 {
    if x >= 10.0 {
        return 1.0;
    }
    if x <= -10.0 {
        return -1.0;
    }
    let e2 = exp_portable(2.0 * x);
    (e2 - 1.0) / (e2 + 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn simd_sin_cos_exp_and_fft_are_0ulp_identical_to_scalar() {
        // Test sin_cos_portable_x4 across all 4 quadrants + halfway angles
        for i in -200..200 {
            let x = [
                (i as f64) * 0.137,
                (i as f64) * 0.785_398_163_397_448_3, // multiples of pi/4 (halfway rounding!)
                (i as f64) * 1.570_796_326_794_896_6,
                (i as f64) * 0.031_415_926_5 + 10.0,
            ];
            let (sv, cv) = sin_cos_portable_x4(x);
            for lane in 0..4 {
                let (ss, cs) = sin_cos_portable(x[lane]);
                assert_eq!(
                    sv[lane].to_bits(),
                    ss.to_bits(),
                    "sin mismatch i={i} lane={lane}"
                );
                assert_eq!(
                    cv[lane].to_bits(),
                    cs.to_bits(),
                    "cos mismatch i={i} lane={lane}"
                );
            }
        }

        // Test exp_portable_x4
        for i in -100..100 {
            let x = [
                (i as f32) * 0.17,
                (i as f32) * -0.91,
                (i as f32) * 1.5,
                (i as f32) * 0.0123,
            ];
            let ev = exp_portable_x4(x);
            for lane in 0..4 {
                let es = exp_portable(x[lane]);
                assert_eq!(
                    ev[lane].to_bits(),
                    es.to_bits(),
                    "exp mismatch i={i} lane={lane}"
                );
            }
        }

        // Test FFT 0-ULP bit identity for N=512, 1024, 2048
        macro_rules! check_fft {
            ($n:literal) => {{
                let (tw_re, tw_im) = build_portable_fft_twiddles::<$n>();
                let bitrev = build_portable_fft_bitrev::<$n>();
                let mut re_s = [0.0f64; $n];
                let mut im_s = [0.0f64; $n];
                for i in 0..$n {
                    re_s[i] = ((i * 37 + 13) % 997) as f64 / 498.5 - 1.0;
                    im_s[i] = ((i * 53 + 7) % 883) as f64 / 441.5 - 1.0;
                }
                let mut re_v = re_s;
                let mut im_v = im_s;
                fft_in_place_portable_scalar(&mut re_s, &mut im_s, &tw_re, &tw_im, &bitrev);
                fft_in_place_portable_with_bitrev(&mut re_v, &mut im_v, &tw_re, &tw_im, &bitrev);
                for i in 0..$n {
                    assert_eq!(
                        re_s[i].to_bits(),
                        re_v[i].to_bits(),
                        "FFT N={} re mismatch at {i}",
                        $n
                    );
                    assert_eq!(
                        im_s[i].to_bits(),
                        im_v[i].to_bits(),
                        "FFT N={} im mismatch at {i}",
                        $n
                    );
                }
            }};
        }
        check_fft!(512);
        check_fft!(1024);
        check_fft!(2048);
    }
}
