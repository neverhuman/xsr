//! `scipy.signal.sosfiltfilt` (odd padding, `sosfilt_zi` initial conditions)
//! and the fixed second-order-section tables the oracle uses.

use crate::sos_tables as t;

pub type Sos = [[f64; 6]];

/// `lfilter_zi(b, a)` for one second-order section (`a[0] == 1`).
fn lfilter_zi_2nd(b: &[f64; 3], a: &[f64; 3]) -> [f64; 2] {
    // scipy: IminusA = I - companion(a).T ; B = b[1:] - a[1:] * b[0]
    // companion(a) = [[-a1, -a2], [1, 0]] (a normalised by a0)
    let a0 = a[0];
    let (a1, a2) = (a[1] / a0, a[2] / a0);
    let (b0, b1, b2) = (b[0] / a0, b[1] / a0, b[2] / a0);
    // companion.T = [[-a1, 1], [-a2, 0]]
    let m = [[1.0 + a1, -1.0], [a2, 1.0]];
    let rhs = [b1 - a1 * b0, b2 - a2 * b0];
    let det = m[0][0] * m[1][1] - m[0][1] * m[1][0];
    [
        (rhs[0] * m[1][1] - m[0][1] * rhs[1]) / det,
        (m[0][0] * rhs[1] - m[1][0] * rhs[0]) / det,
    ]
}

/// `scipy.signal.sosfilt_zi(sos)`.
pub fn sosfilt_zi(sos: &Sos) -> Vec<[f64; 2]> {
    let mut zi = Vec::with_capacity(sos.len());
    let mut scale = 1.0;
    for s in sos {
        let b = [s[0], s[1], s[2]];
        let a = [s[3], s[4], s[5]];
        let z = lfilter_zi_2nd(&b, &a);
        zi.push([scale * z[0], scale * z[1]]);
        scale *= (b[0] + b[1] + b[2]) / (a[0] + a[1] + a[2]);
    }
    zi
}

/// `sosfilt` with initial state `zi` (modified in place), direct form II
/// transposed, section by section over the whole signal like scipy.
pub fn sosfilt(sos: &Sos, x: &[f64], zi: &mut [[f64; 2]]) -> Vec<f64> {
    let mut y = x.to_vec();
    for (s, z) in sos.iter().zip(zi.iter_mut()) {
        let (b0, b1, b2, a1, a2) = (s[0], s[1], s[2], s[4], s[5]);
        let (mut z0, mut z1) = (z[0], z[1]);
        for v in y.iter_mut() {
            let xi = *v;
            let xn = b0 * xi + z0;
            z0 = b1 * xi - a1 * xn + z1;
            z1 = b2 * xi - a2 * xn;
            *v = xn;
        }
        z[0] = z0;
        z[1] = z1;
    }
    y
}

fn odd_ext(x: &[f64], n: usize) -> Vec<f64> {
    let len = x.len();
    let mut out = Vec::with_capacity(len + 2 * n);
    let left0 = x[0];
    for i in (1..=n).rev() {
        out.push(2.0 * left0 - x[i]);
    }
    out.extend_from_slice(x);
    let right0 = x[len - 1];
    for i in 1..=n {
        out.push(2.0 * right0 - x[len - 1 - i]);
    }
    out
}

/// Error returned when the signal is too short for the padding
/// (scipy raises `ValueError`; the oracle guards before calling).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TooShort;

/// `scipy.signal.sosfiltfilt(sos, x)` for a 1-D signal.
pub fn sosfiltfilt(sos: &Sos, x: &[f64]) -> Result<Vec<f64>, TooShort> {
    let zeros_b2 = sos.iter().filter(|s| s[2] == 0.0).count();
    let zeros_a2 = sos.iter().filter(|s| s[5] == 0.0).count();
    let ntaps = 2 * sos.len() + 1 - zeros_b2.min(zeros_a2);
    let edge = ntaps * 3;
    if x.len() <= edge {
        return Err(TooShort);
    }
    let ext = odd_ext(x, edge);
    let zi0 = sosfilt_zi(sos);
    let x0 = ext[0];
    let mut zi: Vec<[f64; 2]> = zi0.iter().map(|z| [z[0] * x0, z[1] * x0]).collect();
    let mut y = sosfilt(sos, &ext, &mut zi);
    let y0 = y[y.len() - 1];
    let mut zi: Vec<[f64; 2]> = zi0.iter().map(|z| [z[0] * y0, z[1] * y0]).collect();
    y.reverse();
    let mut y = sosfilt(sos, &y, &mut zi);
    y.reverse();
    Ok(y[edge..y.len() - edge].to_vec())
}

/// The oracle's `_bandpass_sos` wrapper: zeros when the clip is too short for
/// its own guard (`len < 3*(n_sections*6+1)`).
pub fn bandpass_guarded(sos: &Sos, y: &[f64]) -> Vec<f64> {
    if y.len() < 3 * (sos.len() * 6 + 1) {
        return vec![0.0; y.len()];
    }
    sosfiltfilt(sos, y).unwrap_or_else(|_| vec![0.0; y.len()])
}

pub use t::*;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dc_is_preserved_by_lowpass() {
        let x = vec![1.0; 200];
        let y = sosfiltfilt(&t::LP_3000_16K_ORDER4, &x).expect("long enough");
        for v in y {
            assert!((v - 1.0).abs() < 1e-12);
        }
    }
}
