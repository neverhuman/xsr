//! JSR-exact per-row centered INT8 (`PackedI8`) and FP32 (`PackedF32`) weight packing.

use crate::{gemm_f32, gemm_i8, quantize_row, Isa};
use xsr_core::XsrError;

/// Output columns per packed weight panel (two 8-lane AVX2 registers).
pub const NR: usize = 16;
/// K padding multiple (`vpmaddubsw` + `vpmaddwd` group).
pub const KG: usize = 4;
/// Maximum K guaranteed never to overflow int32 accumulator (`|a|<=127, |w|<=127`).
pub const MAX_K: usize = (i32::MAX as usize) / (128 * 127) / KG * KG;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Precision {
    F32,
    Int8,
}

#[derive(Debug, Clone)]
pub struct PackedF32 {
    pub(crate) n: usize,
    pub(crate) k: usize,
    pub(crate) data: Vec<f32>, // [panel][k][NR]
    pub(crate) bias: Vec<f32>, // [panels * NR]
}

impl PackedF32 {
    pub fn pack(w: &[f32], n: usize, k: usize, bias: Option<&[f32]>) -> Self {
        assert_eq!(w.len(), n * k);
        let panels = n.div_ceil(NR);
        let mut data = vec![0.0f32; panels * k * NR];
        for row in 0..n {
            let (p, j) = (row / NR, row % NR);
            let wr = &w[row * k..(row + 1) * k];
            for (kk, &v) in wr.iter().enumerate() {
                data[(p * k + kk) * NR + j] = v;
            }
        }
        let mut b = vec![0.0f32; panels * NR];
        if let Some(bias) = bias {
            assert_eq!(bias.len(), n);
            b[..n].copy_from_slice(bias);
        }
        Self {
            n,
            k,
            data,
            bias: b,
        }
    }

    pub fn n(&self) -> usize {
        self.n
    }
    pub fn k(&self) -> usize {
        self.k
    }
    pub fn panels(&self) -> usize {
        self.n.div_ceil(NR)
    }
    pub fn panel(&self, p: usize) -> &[f32] {
        &self.data[p * self.k * NR..(p + 1) * self.k * NR]
    }
}

#[derive(Debug, Clone)]
pub struct PackedI8 {
    pub(crate) n: usize,
    pub(crate) k: usize,
    pub(crate) kp: usize,
    pub(crate) data: Vec<i8>, // [panel][kp/4][NR][4]
    pub(crate) scale: Vec<f32>,
    pub(crate) wsum: Vec<f32>,
    pub(crate) bias: Vec<f32>,
}

impl PackedI8 {
    pub fn quantize(w: &[f32], n: usize, k: usize, bias: Option<&[f32]>) -> Self {
        assert!(n > 0 && k > 0 && k <= MAX_K && w.len() == n * k);
        let kp = k.div_ceil(KG) * KG;
        let panels = n.div_ceil(NR);
        let mut data = vec![0i8; panels * kp * NR];
        let mut scale = vec![0.0f32; panels * NR];
        let mut wsum = vec![0.0f32; panels * NR];
        for row in 0..n {
            let wr = &w[row * k..(row + 1) * k];
            let mx = wr.iter().fold(0.0f32, |a, &v| a.max(v.abs()));
            let s = mx / 127.0;
            scale[row] = s;
            let inv = if mx > 0.0 { 127.0 / mx } else { 0.0 };
            let (p, j) = (row / NR, row % NR);
            let mut qsum = 0i64;
            for (kk, &v) in wr.iter().enumerate() {
                let q = (v * inv).round_ties_even().clamp(-127.0, 127.0) as i8;
                data[((p * (kp / KG) + kk / KG) * NR + j) * KG + kk % KG] = q;
                qsum += i64::from(q);
            }
            wsum[row] = qsum as f32 * s;
        }
        let mut b = vec![0.0f32; panels * NR];
        if let Some(bias) = bias {
            assert_eq!(bias.len(), n);
            b[..n].copy_from_slice(bias);
        }
        Self {
            n,
            k,
            kp,
            data,
            scale,
            wsum,
            bias: b,
        }
    }

    pub fn from_parts(
        n: usize,
        k: usize,
        data: Vec<i8>,
        scale: Vec<f32>,
        wsum: Vec<f32>,
        bias: &[f32],
    ) -> Result<Self, XsrError> {
        let kp = k.div_ceil(KG) * KG;
        let panels = n.div_ceil(NR);
        if n == 0
            || k == 0
            || k > MAX_K
            || bias.len() != n
            || data.len() != panels * kp * NR
            || scale.len() != panels * NR
            || wsum.len() != panels * NR
            || data.contains(&i8::MIN)
        {
            return Err(XsrError::Shape(format!(
                "invalid PackedI8 parts for {n}x{k}"
            )));
        }
        let mut b = vec![0.0f32; panels * NR];
        b[..n].copy_from_slice(bias);
        Ok(Self {
            n,
            k,
            kp,
            data,
            scale,
            wsum,
            bias: b,
        })
    }

    pub fn n(&self) -> usize {
        self.n
    }
    pub fn k(&self) -> usize {
        self.k
    }
    pub fn kp(&self) -> usize {
        self.kp
    }
    pub fn panels(&self) -> usize {
        self.n.div_ceil(NR)
    }
    pub fn panel(&self, p: usize) -> &[i8] {
        &self.data[p * self.kp * NR..(p + 1) * self.kp * NR]
    }
    pub fn data(&self) -> &[i8] {
        &self.data
    }
    pub fn scale(&self) -> &[f32] {
        &self.scale
    }
    pub fn wsum(&self) -> &[f32] {
        &self.wsum
    }
    pub fn bias_raw(&self) -> &[f32] {
        &self.bias[..self.n]
    }
}

#[derive(Debug, Clone)]
pub struct Linear {
    pub f: Option<PackedF32>,
    pub q: Option<PackedI8>,
    n: usize,
    k: usize,
}

impl Linear {
    pub fn from_f32(w: &[f32], n: usize, k: usize, bias: Option<&[f32]>, quantize: bool) -> Self {
        if quantize {
            Self {
                f: None,
                q: Some(PackedI8::quantize(w, n, k, bias)),
                n,
                k,
            }
        } else {
            Self {
                f: Some(PackedF32::pack(w, n, k, bias)),
                q: None,
                n,
                k,
            }
        }
    }

    pub fn from_i8(q: PackedI8) -> Self {
        let (n, k) = (q.n, q.k);
        Self {
            f: None,
            q: Some(q),
            n,
            k,
        }
    }

    pub fn n(&self) -> usize {
        self.n
    }
    pub fn k(&self) -> usize {
        self.k
    }
}

#[derive(Debug, Default)]
pub struct QuantScratch {
    pub a: Vec<i8>,
    pub sa: Vec<f32>,
    pub ca: Vec<f32>,
}

impl QuantScratch {
    pub fn run_linear(&mut self, isa: Isa, lin: &Linear, x: &[f32], rows: usize, out: &mut [f32]) {
        if rows == 0 {
            return;
        }
        if let Some(p) = &lin.q {
            let kp = p.kp;
            let k = p.k;
            if self.a.len() < rows * kp {
                self.a.resize(rows * kp, 0);
            }
            if self.sa.len() < rows {
                self.sa.resize(rows, 0.0);
                self.ca.resize(rows, 0.0);
            }
            for r in 0..rows {
                let dst = &mut self.a[r * kp..(r + 1) * kp];
                let (s, c) = quantize_row(isa, &x[r * k..(r + 1) * k], &mut dst[..k]);
                dst[k..].fill(0);
                self.sa[r] = s;
                self.ca[r] = c;
            }
            gemm_i8(
                isa,
                p,
                &self.a[..rows * kp],
                &self.sa[..rows],
                &self.ca[..rows],
                rows,
                out,
            );
        } else if let Some(f) = &lin.f {
            gemm_f32(isa, f, x, rows, out);
        } else {
            unreachable!("Linear has neither F32 nor Int8 weights");
        }
    }
}
