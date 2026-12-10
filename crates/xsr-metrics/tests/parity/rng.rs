//! `np.random.default_rng(20260601).integers(0, n, size=(200, n))` is
//! reproduced bit for bit (sha256 of the int64 little-endian matrix).

use super::common::fixture;
use sha2::{Digest, Sha256};
use xsr_metrics::rng::bootstrap_indices;

#[test]
fn bootstrap_index_matrix_matches_numpy() {
    let g = fixture("bootstrap_indices.json");
    for n in [100usize, 153] {
        let idx = bootstrap_indices(n, 200, 20260601);
        let mut bytes = Vec::with_capacity(200 * n * 8);
        for row in &idx {
            for &v in row {
                bytes.extend_from_slice(&(v as i64).to_le_bytes());
            }
        }
        let h = format!("{:x}", Sha256::digest(&bytes));
        let want = g[n.to_string()]["sha256_i64_le"].as_str().unwrap_or("");
        assert_eq!(h, want, "index matrix sha256 for n={n}");
        let head: Vec<usize> = g[n.to_string()]["first_row_head"]
            .as_array()
            .map(|a| {
                a.iter()
                    .filter_map(|v| v.as_u64())
                    .map(|v| v as usize)
                    .collect()
            })
            .unwrap_or_default();
        assert_eq!(&idx[0][..10], head.as_slice());
    }
}
