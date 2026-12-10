//! Sample-rate conversion behind a small trait, so a libsoxr-backed
//! implementation can be slotted in later.
//!
//! The default implementation, [`KaiserSincResampler`], evaluates the
//! windowed-sinc kernel that python-soxr's `quality="HQ"` converges to for the
//! rate pairs the benchmark uses.  Kernel parameters (cut-off, Kaiser beta,
//! half-length) were fitted to the response soxr produces for a unit impulse
//! (a black-box measurement; no soxr code is used).  See `resample_params`.

use std::collections::HashMap;
use std::sync::Mutex;

/// Rational sample-rate converter.
pub trait Resampler: Sync {
    /// Resample `x` from `sr_in` to `sr_out` (no group delay; output length
    /// `round(len * sr_out / sr_in)`).
    fn resample(&self, x: &[f64], sr_in: u32, sr_out: u32) -> Vec<f64>;
}

/// Kernel description in input-sample units:
/// `h(t) = a * fc * sinc(fc t) * I0(beta sqrt(1-(t/half)^2)) / I0(beta)`.
#[derive(Debug, Clone, Copy)]
pub struct Kernel {
    pub fc: f64,
    pub beta: f64,
    pub half: f64,
    pub a: f64,
}

fn bessel_i0(x: f64) -> f64 {
    let y = x * x / 4.0;
    let mut term = 1.0;
    let mut sum = 1.0;
    let mut k = 1.0;
    while term > sum * 1e-17 {
        term *= y / (k * k);
        sum += term;
        k += 1.0;
    }
    sum
}

impl Kernel {
    pub fn eval(&self, t: f64) -> f64 {
        let r = t / self.half;
        if r.abs() >= 1.0 {
            return 0.0;
        }
        let x = self.fc * t;
        let s = if x == 0.0 {
            1.0
        } else {
            (std::f64::consts::PI * x).sin() / (std::f64::consts::PI * x)
        };
        self.a * self.fc * s * bessel_i0(self.beta * (1.0 - r * r).sqrt()) / bessel_i0(self.beta)
    }
}

fn gcd(a: u64, b: u64) -> u64 {
    if b == 0 {
        a
    } else {
        gcd(b, a % b)
    }
}

struct PhaseTable {
    in_p: usize,
    out_p: usize,
    kk: usize,
    base: Vec<i64>,
    w: Vec<f64>,
}

/// Pure-Rust windowed-sinc polyphase resampler.
pub struct KaiserSincResampler {
    cache: Mutex<HashMap<(u32, u32), std::sync::Arc<PhaseTable>>>,
    use_tables: bool,
}

impl Default for KaiserSincResampler {
    fn default() -> Self {
        Self::new()
    }
}

impl KaiserSincResampler {
    /// Uses the embedded measured kernels where available (best fidelity).
    pub fn new() -> Self {
        KaiserSincResampler {
            cache: Mutex::default(),
            use_tables: true,
        }
    }

    /// Analytic Kaiser-sinc fits only (no embedded tables).
    pub fn analytic() -> Self {
        KaiserSincResampler {
            cache: Mutex::default(),
            use_tables: false,
        }
    }

    fn table(&self, sr_in: u32, sr_out: u32) -> std::sync::Arc<PhaseTable> {
        let mut c = self.cache.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(t) = c.get(&(sr_in, sr_out)) {
            return t.clone();
        }
        let g = gcd(u64::from(sr_in), u64::from(sr_out));
        let in_p = (u64::from(sr_in) / g) as usize;
        let out_p = (u64::from(sr_out) / g) as usize;
        let grid = if self.use_tables {
            crate::resample_params::grid_kernel(sr_in, sr_out).filter(|g| g.l == out_p)
        } else {
            None
        };
        let k = crate::resample_params::kernel_for(sr_in, sr_out);
        let half_len = match grid {
            Some(g) => g.half.len() as f64 / g.l as f64,
            None => k.half,
        };
        let kk = half_len.ceil() as usize + 1;
        let width = 2 * kk + 2;
        let mut base = Vec::with_capacity(out_p);
        let mut w = vec![0.0; out_p * width];
        for j in 0..out_p {
            let num = j * in_p;
            let k0 = (num / out_p) as i64;
            let f_num = (num % out_p) as i64;
            base.push(k0);
            for (ui, u) in (-(kk as i64)..=(kk as i64 + 1)).enumerate() {
                w[j * width + ui] = match grid {
                    Some(g) => {
                        let idx = (f_num - u * out_p as i64).unsigned_abs() as usize;
                        g.half.get(idx).map_or(0.0, |&v| f64::from(v))
                    }
                    None => k.eval(f_num as f64 / out_p as f64 - u as f64),
                };
            }
        }
        let t = std::sync::Arc::new(PhaseTable {
            in_p,
            out_p,
            kk,
            base,
            w,
        });
        c.insert((sr_in, sr_out), t.clone());
        t
    }
}

impl Resampler for KaiserSincResampler {
    fn resample(&self, x: &[f64], sr_in: u32, sr_out: u32) -> Vec<f64> {
        if sr_in == sr_out {
            return x.to_vec();
        }
        let n_out = (x.len() as f64 * f64::from(sr_out) / f64::from(sr_in) + 0.5).floor() as usize;
        let t = self.table(sr_in, sr_out);
        let width = 2 * t.kk + 2;
        let n = x.len() as i64;
        let mut out = vec![0.0; n_out];
        for (m, o) in out.iter_mut().enumerate() {
            let q = m / t.out_p;
            let j = m % t.out_p;
            let k_lo = (q * t.in_p) as i64 + t.base[j] - t.kk as i64;
            let w = &t.w[j * width..(j + 1) * width];
            let mut s = 0.0;
            if k_lo >= 0 && k_lo + width as i64 <= n {
                let xs = &x[k_lo as usize..k_lo as usize + width];
                for (a, b) in xs.iter().zip(w) {
                    s += a * b;
                }
            } else {
                for (ui, wv) in w.iter().enumerate() {
                    let k = k_lo + ui as i64;
                    if k >= 0 && k < n {
                        s += x[k as usize] * wv;
                    }
                }
            }
            *o = s;
        }
        out
    }
}
