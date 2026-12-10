//! Kernel parameters per `(sr_in, sr_out)` pair, fitted to python-soxr 1.1.0
//! `quality="HQ"` impulse responses (see `tests/fixtures/fit_resampler.py`).

use crate::resample::Kernel;

/// Fitted kernel for a rate pair; a generic design for unknown pairs.
pub fn kernel_for(sr_in: u32, sr_out: u32) -> Kernel {
    for &(i, o, fc, beta, half, a) in FITS {
        if i == sr_in && o == sr_out {
            return Kernel { fc, beta, half, a };
        }
    }
    let ratio = f64::from(sr_out) / f64::from(sr_in);
    let scale = if ratio < 1.0 { ratio } else { 1.0 };
    Kernel {
        fc: 0.95687 * scale,
        beta: 14.0,
        half: 100.0 / scale,
        a: 1.0,
    }
}

/// `(sr_in, sr_out, fc, beta, half, a)`
const FITS: &[(u32, u32, f64, f64, f64, f64)] = &[
    (
        16000,
        48000,
        0.95687183,
        13.04017881,
        96.83387409,
        0.9999999,
    ),
    (24000, 48000, 0.95687183, 13.0401036, 97.2502599, 0.99999992),
    (
        22050,
        48000,
        0.95683955,
        15.87559183,
        109.82586596,
        0.99991718,
    ),
    (
        44100,
        48000,
        0.95683947,
        15.88230855,
        109.84857827,
        0.99991697,
    ),
    (
        48000,
        16000,
        0.31895728,
        13.04021408,
        290.50198508,
        1.00000001,
    ),
    (
        24000,
        16000,
        0.63791455,
        13.04005889,
        145.25011421,
        1.00000001,
    ),
    (
        22050,
        16000,
        0.69430979,
        15.67345437,
        149.71700957,
        0.99986545,
    ),
    (
        44100,
        16000,
        0.34715489,
        15.67381272,
        299.4374595,
        0.99986544,
    ),
];

/// Measured soxr kernels for the pairs where the analytic form is not exact.
pub struct GridKernel {
    pub sr_in: u32,
    pub sr_out: u32,
    /// Samples per input sample (= reduced output rate).
    pub l: usize,
    /// `h(k / l)` for `k >= 0` (the kernel is even).
    pub half: Vec<f32>,
}

fn parse_tables(b: &[u8]) -> Vec<GridKernel> {
    let rd = |o: usize| u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]]);
    let mut v = Vec::new();
    let mut p = 0;
    while p + 16 <= b.len() {
        let (a, o, l, c) = (rd(p), rd(p + 4), rd(p + 8) as usize, rd(p + 12) as usize);
        p += 16;
        if p + 4 * c > b.len() {
            break;
        }
        let half = (0..c)
            .map(|i| {
                f32::from_le_bytes([
                    b[p + 4 * i],
                    b[p + 4 * i + 1],
                    b[p + 4 * i + 2],
                    b[p + 4 * i + 3],
                ])
            })
            .collect();
        p += 4 * c;
        v.push(GridKernel {
            sr_in: a,
            sr_out: o,
            l,
            half,
        });
    }
    v
}

/// Measured kernel for `(sr_in, sr_out)` if one is embedded.
pub fn grid_kernel(sr_in: u32, sr_out: u32) -> Option<&'static GridKernel> {
    static T: std::sync::OnceLock<Vec<GridKernel>> = std::sync::OnceLock::new();
    T.get_or_init(|| parse_tables(include_bytes!("resample_kernels.bin")))
        .iter()
        .find(|k| k.sr_in == sr_in && k.sr_out == sr_out)
}
