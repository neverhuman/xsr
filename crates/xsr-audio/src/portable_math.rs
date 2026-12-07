//! Pure IEEE-754 unfused floating-point math mirroring JSR `ultra-frontend/src/portable_math.rs`.

use std::f64::consts::FRAC_PI_2;

const PI_2_HI: f64 = 1.570_796_326_734_125_6_f64;
const PI_2_LO: f64 = 6.077_100_506_506_192e-11_f64;

/// Deterministic `(sin(x), cos(x))` in unfused IEEE-754 `f64` (zero `libm`).
#[inline]
pub fn sin_cos_portable(x: f64) -> (f64, f64) {
    let q = (x / FRAC_PI_2).round();
    let k = (q as i64).rem_euclid(4);
    let r = (x - q * PI_2_HI) - q * PI_2_LO;
    let r2 = r * r;

    let s = r
        * (1.0
            + r2 * (-1.0 / 6.0
                + r2 * (1.0 / 120.0
                    + r2 * (-1.0 / 5_040.0
                        + r2 * (1.0 / 362_880.0
                            + r2 * (-1.0 / 39_916_800.0
                                + r2 * (1.0 / 6_227_020_800.0
                                    + r2 * (-1.0 / 1_307_674_368_000.0))))))));

    let c = 1.0
        + r2 * (-0.5
            + r2 * (1.0 / 24.0
                + r2 * (-1.0 / 720.0
                    + r2 * (1.0 / 40_320.0
                        + r2 * (-1.0 / 3_628_800.0
                            + r2 * (1.0 / 479_001_600.0 + r2 * (-1.0 / 87_178_291_200.0)))))));

    match k {
        0 => (s, c),
        1 => (c, -s),
        2 => (-s, -c),
        _ => (-c, s),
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

pub fn fft_in_place_portable_with_bitrev<const N: usize>(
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
