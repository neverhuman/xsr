//! Row/column reductions that reproduce numpy's summation order for the
//! array shapes the oracle uses.

use crate::npcompat::{np_mean, np_sum};

/// `a[:, lo..hi].mean(axis=1)` for a row-major matrix (pairwise per row).
pub fn row_means(m: &[f64], cols: usize, lo: usize, hi: usize) -> Vec<f64> {
    m.chunks_exact(cols).map(|r| np_mean(&r[lo..hi])).collect()
}

/// `x.mean(axis=0)` on a row-major `rows x cols` matrix (numpy adds rows
/// sequentially for an outer-axis reduction).
pub fn col_means(m: &[f64], rows: usize, cols: usize) -> Vec<f64> {
    let mut acc = vec![0.0; cols];
    for r in 0..rows {
        for c in 0..cols {
            acc[c] += m[r * cols + c];
        }
    }
    acc.iter().map(|v| v / rows as f64).collect()
}

/// `x.std(axis=0)` (ddof=0) on a row-major matrix, sequential outer reduction.
pub fn col_stds(m: &[f64], rows: usize, cols: usize) -> Vec<f64> {
    let mean = col_means(m, rows, cols);
    let mut acc = vec![0.0; cols];
    for r in 0..rows {
        for c in 0..cols {
            let d = m[r * cols + c] - mean[c];
            acc[c] += d * d;
        }
    }
    acc.iter().map(|v| (v / rows as f64).sqrt()).collect()
}

/// `np.sum(x * x)` helper.
pub fn sumsq(x: &[f64]) -> f64 {
    let sq: Vec<f64> = x.iter().map(|v| v * v).collect();
    np_sum(&sq)
}
