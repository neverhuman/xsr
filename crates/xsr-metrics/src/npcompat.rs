//! Bit-faithful reproductions of the NumPy 1.26 reductions the oracle relies on.
//!
//! * `np.sum` over a contiguous float64 vector is *pairwise* (8 accumulators
//!   per 128-element block, recursive halving above that) and, for more than
//!   8192 elements, the iterator hands it 8192-element chunks that are then
//!   added sequentially.  All three behaviours were verified empirically
//!   against numpy 1.26.4 (see the `np_sum` fixture test).
//! * `np.quantile` (default `linear` method) uses virtual index `(n-1)*q` and
//!   the two-sided `_lerp`.
//! * `np.median` is the mean of the two middle elements for even `n`.

use std::f64::consts::PI;

const PW_BLOCK: usize = 128;
const NP_CHUNK: usize = 8192;

fn pairwise(a: &[f64]) -> f64 {
    let n = a.len();
    if n < 8 {
        let mut res = 0.0;
        for &v in a {
            res += v;
        }
        res
    } else if n <= PW_BLOCK {
        let mut r = [a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7]];
        let mut i = 8;
        while i < n - (n % 8) {
            for (j, rj) in r.iter_mut().enumerate() {
                *rj += a[i + j];
            }
            i += 8;
        }
        let mut res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        while i < n {
            res += a[i];
            i += 1;
        }
        res
    } else {
        let mut n2 = n / 2;
        n2 -= n2 % 8;
        pairwise(&a[..n2]) + pairwise(&a[n2..])
    }
}

/// `np.sum(x)` for a contiguous float64 vector.
pub fn np_sum(a: &[f64]) -> f64 {
    if a.is_empty() {
        return 0.0;
    }
    let mut chunks = a.chunks(NP_CHUNK);
    let mut s = pairwise(chunks.next().unwrap_or(&[]));
    for c in chunks {
        s += pairwise(c);
    }
    s
}

/// `np.mean(x)` (1-D).
pub fn np_mean(a: &[f64]) -> f64 {
    np_sum(a) / a.len() as f64
}

/// `np.std(x)` (ddof = 0, 1-D), numpy's `_var` algorithm.
pub fn np_std(a: &[f64]) -> f64 {
    let m = np_mean(a);
    let d: Vec<f64> = a.iter().map(|&v| (v - m) * (v - m)).collect();
    (np_sum(&d) / a.len() as f64).sqrt()
}

/// Sort ascending; NaNs are not expected (callers filter) and sort last.
pub fn sorted(a: &[f64]) -> Vec<f64> {
    let mut v = a.to_vec();
    v.sort_by(|x, y| x.total_cmp(y));
    v
}

/// `np.median` of a non-empty slice.
pub fn np_median(a: &[f64]) -> f64 {
    let v = sorted(a);
    let n = v.len();
    if n % 2 == 1 {
        v[n / 2]
    } else {
        (v[n / 2 - 1] + v[n / 2]) / 2.0
    }
}

/// `np.quantile(x, q)` on pre-sorted data (default `linear` method).
pub fn quantile_sorted(v: &[f64], q: f64) -> f64 {
    let n = v.len();
    let virt = (n as f64 - 1.0) * q;
    if virt >= n as f64 - 1.0 {
        return v[n - 1];
    }
    let prev = virt.floor();
    let t = virt - prev;
    let a = v[prev as usize];
    let b = v[prev as usize + 1];
    let diff = b - a;
    if t >= 0.5 {
        b - diff * (1.0 - t)
    } else {
        a + diff * t
    }
}

/// `np.quantile(x, q)`.
pub fn np_quantile(a: &[f64], q: f64) -> f64 {
    quantile_sorted(&sorted(a), q)
}

/// `np.hanning(m)` (symmetric), exactly as numpy computes it.
pub fn np_hanning(m: usize) -> Vec<f64> {
    if m == 0 {
        return Vec::new();
    }
    if m == 1 {
        return vec![1.0];
    }
    let mm = m as f64;
    (0..m)
        .map(|i| {
            let n = (1.0 - mm) + 2.0 * i as f64;
            0.5 + 0.5 * (PI * n / (mm - 1.0)).cos()
        })
        .collect()
}

/// `np.hanning(m + 1)[:-1]` (the periodic Hann used by the oracle's STFTs).
pub fn hann_periodic(m: usize) -> Vec<f64> {
    let mut w = np_hanning(m + 1);
    w.pop();
    w
}

/// `scipy.signal.get_window('hann', m)` (periodic, `fftbins=True`), which is
/// computed as `0.5 - 0.5*cos(2*pi*k/m)` (general cosine window).
pub fn scipy_hann_periodic(m: usize) -> Vec<f64> {
    let fac = linspace(-PI, PI, m + 1);
    (0..m).map(|i| 0.5 * 1.0 + 0.5 * fac[i].cos()).collect()
}

/// `np.rfftfreq(n, d)`.
pub fn rfftfreq(n: usize, d: f64) -> Vec<f64> {
    let val = 1.0 / (n as f64 * d);
    (0..=n / 2).map(|i| i as f64 * val).collect()
}

/// `np.linspace(a, b, num)` (endpoint included).
pub fn linspace(a: f64, b: f64, num: usize) -> Vec<f64> {
    if num == 1 {
        return vec![a];
    }
    let div = (num - 1) as f64;
    let step = (b - a) / div;
    let mut v: Vec<f64> = (0..num).map(|i| i as f64 * step + a).collect();
    v[num - 1] = b;
    v
}

thread_local! {
    static ROUNDING: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
}

/// Diagnostics only: switch the oracle's `round(.., n)` calls on or off for the
/// *current thread*, to measure input sensitivity without the 3-5 decimal
/// quantisation (default: on, as the oracle does).
pub fn set_rounding(on: bool) {
    ROUNDING.with(|r| r.set(on));
}

/// Python `round(x, nd)` (correctly rounded decimal, ties to even on the exact
/// binary value, which is what CPython does).
pub fn py_round(x: f64, nd: usize) -> f64 {
    if !x.is_finite() || !ROUNDING.with(std::cell::Cell::get) {
        return x;
    }
    format!("{x:.nd$}").parse().unwrap_or(x)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quantile_basic() {
        let v = [1.0, 2.0, 3.0, 4.0];
        assert_eq!(np_quantile(&v, 0.5), 2.5);
        assert_eq!(np_quantile(&v, 0.0), 1.0);
        assert_eq!(np_quantile(&v, 1.0), 4.0);
    }

    #[test]
    fn py_round_half_even_on_exact_value() {
        assert_eq!(py_round(2.675, 2), 2.67); // 2.675 is below the tie in binary
        assert_eq!(py_round(0.5, 0), 0.0);
        assert_eq!(py_round(1.0000049, 5), 1.00000);
    }
}
