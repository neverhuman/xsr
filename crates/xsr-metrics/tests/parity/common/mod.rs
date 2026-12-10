//! Shared helpers for the parity tests.
#![allow(dead_code)]

use serde_json::Value;
use std::path::PathBuf;

pub const EXTERNAL_ROOT: &str = "/mnt/xbabe3-external/xsr/v6_studio";
pub const GOLDEN_ROOT: &str = "/mnt/xbabe3-external/xsr/v6_studio/claude/golden";

pub fn fixture(name: &str) -> Value {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name);
    let s = std::fs::read_to_string(&p).unwrap_or_else(|e| panic!("read {}: {e}", p.display()));
    serde_json::from_str(&s).unwrap_or_else(|e| panic!("parse {}: {e}", p.display()))
}

/// Relative error with an absolute floor so that exact zeros compare sanely.
pub fn rel(a: f64, b: f64) -> f64 {
    let d = (a - b).abs();
    if d == 0.0 {
        0.0
    } else {
        d / b.abs().max(a.abs()).max(1e-12)
    }
}

/// Tracks the worst relative error seen, per label.
#[derive(Default)]
pub struct Worst {
    pub rows: Vec<(String, f64)>,
}

impl Worst {
    pub fn check(&mut self, label: &str, got: f64, want: f64, tol: f64) {
        let e = rel(got, want);
        self.rows.push((label.to_string(), e));
        assert!(
            e <= tol,
            "{label}: got {got:e}, want {want:e}, rel err {e:e} > {tol:e}"
        );
    }
    pub fn check_opt(&mut self, label: &str, got: f64, want: &Value, tol: f64) {
        match want.as_f64() {
            Some(w) => self.check(label, got, w, tol),
            None => assert!(got.is_nan(), "{label}: oracle gave null/NaN but got {got}"),
        }
    }
    /// Compare a `{n,l1,l2sq,head,tail}` summary from the oracle against data.
    pub fn check_summary(&mut self, label: &str, data: &[f64], want: &Value, tol: f64) {
        let n = want["n"].as_u64().unwrap_or(0) as usize;
        assert_eq!(data.len(), n, "{label}: length");
        if n == 0 {
            return;
        }
        let l1: f64 = data.iter().map(|v| v.abs()).sum();
        let l2: f64 = data.iter().map(|v| v * v).sum();
        self.check(
            &format!("{label}.l1"),
            l1,
            want["l1"].as_f64().unwrap_or(0.0),
            tol,
        );
        self.check(
            &format!("{label}.l2sq"),
            l2,
            want["l2sq"].as_f64().unwrap_or(0.0),
            tol,
        );
        for (i, w) in want["head"].as_array().into_iter().flatten().enumerate() {
            self.check(
                &format!("{label}.head{i}"),
                data[i],
                w.as_f64().unwrap_or(0.0),
                tol.max(1e-9),
            );
        }
    }
    pub fn max(&self) -> f64 {
        self.rows.iter().map(|r| r.1).fold(0.0, f64::max)
    }
    pub fn report(&self, title: &str) {
        let mut v = self.rows.clone();
        v.sort_by(|a, b| b.1.total_cmp(&a.1));
        println!("== {title}: worst relative errors");
        for (l, e) in v.iter().take(8) {
            println!("   {e:.3e}  {l}");
        }
    }
}

pub fn read_f64_le(path: &std::path::Path) -> Option<Vec<f64>> {
    let b = std::fs::read(path).ok()?;
    Some(
        b.chunks_exact(8)
            .map(|c| f64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]))
            .collect(),
    )
}

pub fn read_f32_le(path: &std::path::Path) -> Option<Vec<f64>> {
    let b = std::fs::read(path).ok()?;
    Some(
        b.chunks_exact(4)
            .map(|c| f64::from(f32::from_le_bytes([c[0], c[1], c[2], c[3]])))
            .collect(),
    )
}
