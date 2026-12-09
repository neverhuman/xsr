//! JSR-exact per-row centered INT8 (`PackedI8`) and FP32 (`PackedF32`) weight packing.

use crate::{
    add_layer_norm_quantize_row, add_scaled, gemm_f32, gemm_i8, layer_norm,
    layer_norm_quantize_row, layer_norm_silu_quantize_row, quantize_row, relu2_inplace,
    relu2_quantize_row, silu_inplace, silu_quantize_row, Isa,
};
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
    #[cfg(target_arch = "aarch64")]
    pub(crate) kp8: usize,
    #[cfg(target_arch = "aarch64")]
    pub(crate) data_i8mm: Vec<i8>, // [panel][kp8/8][NR/2][2][8] (populated when ARMv8.6 i8mm available)
    pub(crate) scale: Vec<f32>,
    pub(crate) wsum: Vec<f32>,
    pub(crate) bias: Vec<f32>,
}

#[cfg(target_arch = "aarch64")]
fn build_i8mm_panels(data: &[i8], panels: usize, kp: usize) -> (usize, Vec<i8>) {
    if !std::arch::is_aarch64_feature_detected!("i8mm") {
        return (0, Vec::new());
    }
    let g4_total = kp / KG;
    let kp8 = kp.div_ceil(8) * 8;
    let g8_total = kp8 / 8;
    let mut out = vec![0i8; panels * kp8 * NR];
    for p in 0..panels {
        let src_p = &data[p * kp * NR..(p + 1) * kp * NR];
        let dst_p = &mut out[p * kp8 * NR..(p + 1) * kp8 * NR];
        for g8 in 0..g8_total {
            let g4_lo = 2 * g8;
            let g4_hi = g4_lo + 1;
            let has_hi = g4_hi < g4_total;
            for cp in 0..(NR / 2) {
                let j0 = 2 * cp;
                let j1 = j0 + 1;
                let d_off = (g8 * (NR / 2) + cp) * 16;
                let s_lo0 = (g4_lo * NR + j0) * 4;
                let s_lo1 = (g4_lo * NR + j1) * 4;
                dst_p[d_off..d_off + 4].copy_from_slice(&src_p[s_lo0..s_lo0 + 4]);
                dst_p[d_off + 8..d_off + 12].copy_from_slice(&src_p[s_lo1..s_lo1 + 4]);
                if has_hi {
                    let s_hi0 = (g4_hi * NR + j0) * 4;
                    let s_hi1 = (g4_hi * NR + j1) * 4;
                    dst_p[d_off + 4..d_off + 8].copy_from_slice(&src_p[s_hi0..s_hi0 + 4]);
                    dst_p[d_off + 12..d_off + 16].copy_from_slice(&src_p[s_hi1..s_hi1 + 4]);
                }
            }
        }
    }
    (kp8, out)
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
        #[cfg(target_arch = "aarch64")]
        let (kp8, data_i8mm) = build_i8mm_panels(&data, panels, kp);
        Self {
            n,
            k,
            kp,
            data,
            #[cfg(target_arch = "aarch64")]
            kp8,
            #[cfg(target_arch = "aarch64")]
            data_i8mm,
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
        #[cfg(target_arch = "aarch64")]
        let (kp8, data_i8mm) = build_i8mm_panels(&data, panels, kp);
        Ok(Self {
            n,
            k,
            kp,
            data,
            #[cfg(target_arch = "aarch64")]
            kp8,
            #[cfg(target_arch = "aarch64")]
            data_i8mm,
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
    #[cfg(target_arch = "aarch64")]
    pub(crate) fn panel_i8mm(&self, p: usize) -> &[i8] {
        &self.data_i8mm[p * self.kp8 * NR..(p + 1) * self.kp8 * NR]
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
    pub row_tmp: Vec<f32>,
    pub f32_tmp: Vec<f32>,
}

impl QuantScratch {
    #[inline]
    fn ensure_i8_bufs(&mut self, rows: usize, kp: usize) {
        if self.a.len() < rows * kp {
            self.a.resize(rows * kp, 0);
        }
        if self.sa.len() < rows {
            self.sa.resize(rows, 0.0);
            self.ca.resize(rows, 0.0);
        }
    }

    pub fn run_linear(&mut self, isa: Isa, lin: &Linear, x: &[f32], rows: usize, out: &mut [f32]) {
        if rows == 0 {
            return;
        }
        if let Some(p) = &lin.q {
            let kp = p.kp;
            let k = p.k;
            self.ensure_i8_bufs(rows, kp);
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

    /// Fused `LayerNorm(x) -> Linear` (eliminates full-tensor LN write + min/max scan for INT8, 0-ULP exact).
    #[allow(clippy::too_many_arguments)]
    pub fn run_norm_linear(
        &mut self,
        isa: Isa,
        lin: &Linear,
        x: &[f32],
        g: Option<&[f32]>,
        b: Option<&[f32]>,
        rows: usize,
        out: &mut [f32],
    ) {
        if rows == 0 {
            return;
        }
        if let Some(p) = &lin.q {
            let kp = p.kp;
            let k = p.k;
            self.ensure_i8_bufs(rows, kp);
            if self.row_tmp.len() < k {
                self.row_tmp.resize(k, 0.0);
            }
            let row_tmp = &mut self.row_tmp[..k];
            for r in 0..rows {
                let dst = &mut self.a[r * kp..(r + 1) * kp];
                let (s, c) = layer_norm_quantize_row(
                    isa,
                    &x[r * k..(r + 1) * k],
                    g,
                    b,
                    row_tmp,
                    &mut dst[..k],
                );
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
            let k = f.k;
            if self.f32_tmp.len() < rows * k {
                self.f32_tmp.resize(rows * k, 0.0);
            }
            let ln = &mut self.f32_tmp[..rows * k];
            layer_norm(isa, x, k, g, b, ln);
            gemm_f32(isa, f, ln, rows, out);
        } else {
            unreachable!("Linear has neither F32 nor Int8 weights");
        }
    }

    /// Fused `x += alpha * y; LayerNorm(x) -> Linear` per row in L1 cache (0-ULP exact).
    #[allow(clippy::too_many_arguments)]
    pub fn run_add_norm_linear(
        &mut self,
        isa: Isa,
        lin: &Linear,
        x: &mut [f32],
        y_add: &[f32],
        alpha: f32,
        g: Option<&[f32]>,
        b: Option<&[f32]>,
        rows: usize,
        out: &mut [f32],
    ) {
        if rows == 0 {
            return;
        }
        if let Some(p) = &lin.q {
            let kp = p.kp;
            let k = p.k;
            self.ensure_i8_bufs(rows, kp);
            if self.row_tmp.len() < k {
                self.row_tmp.resize(k, 0.0);
            }
            let row_tmp = &mut self.row_tmp[..k];
            for r in 0..rows {
                let xr = &mut x[r * k..(r + 1) * k];
                let dst = &mut self.a[r * kp..(r + 1) * kp];
                let (s, c) = add_layer_norm_quantize_row(
                    isa,
                    xr,
                    &y_add[r * k..(r + 1) * k],
                    alpha,
                    g,
                    b,
                    row_tmp,
                    &mut dst[..k],
                );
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
            let k = f.k;
            if self.f32_tmp.len() < rows * k {
                self.f32_tmp.resize(rows * k, 0.0);
            }
            let ln = &mut self.f32_tmp[..rows * k];
            for r in 0..rows {
                let xr = &mut x[r * k..(r + 1) * k];
                add_scaled(isa, xr, &y_add[r * k..(r + 1) * k], alpha);
                layer_norm(isa, xr, k, g, b, &mut ln[r * k..(r + 1) * k]);
            }
            gemm_f32(isa, f, ln, rows, out);
        } else {
            unreachable!("Linear has neither F32 nor Int8 weights");
        }
    }

    /// Fused `SiLU(LayerNorm(x)) -> Linear` per row in L1 cache (0-ULP exact).
    #[allow(clippy::too_many_arguments)]
    pub fn run_norm_silu_linear(
        &mut self,
        isa: Isa,
        lin: &Linear,
        x: &[f32],
        g: Option<&[f32]>,
        b: Option<&[f32]>,
        rows: usize,
        out: &mut [f32],
    ) {
        if rows == 0 {
            return;
        }
        if let Some(p) = &lin.q {
            let kp = p.kp;
            let k = p.k;
            self.ensure_i8_bufs(rows, kp);
            if self.row_tmp.len() < k {
                self.row_tmp.resize(k, 0.0);
            }
            let row_tmp = &mut self.row_tmp[..k];
            for r in 0..rows {
                let dst = &mut self.a[r * kp..(r + 1) * kp];
                let (s, c) = layer_norm_silu_quantize_row(
                    isa,
                    &x[r * k..(r + 1) * k],
                    g,
                    b,
                    row_tmp,
                    &mut dst[..k],
                );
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
            let k = f.k;
            if self.f32_tmp.len() < rows * k {
                self.f32_tmp.resize(rows * k, 0.0);
            }
            let ln = &mut self.f32_tmp[..rows * k];
            layer_norm(isa, x, k, g, b, ln);
            silu_inplace(isa, ln);
            gemm_f32(isa, f, ln, rows, out);
        } else {
            unreachable!("Linear has neither F32 nor Int8 weights");
        }
    }

    /// Fused `SiLU(x) -> Linear` per row in L1 cache (eliminates redundant min/max pass, 0-ULP exact).
    pub fn run_silu_linear(
        &mut self,
        isa: Isa,
        lin: &Linear,
        x: &mut [f32],
        rows: usize,
        out: &mut [f32],
    ) {
        if rows == 0 {
            return;
        }
        if let Some(p) = &lin.q {
            let kp = p.kp;
            let k = p.k;
            self.ensure_i8_bufs(rows, kp);
            for r in 0..rows {
                let dst = &mut self.a[r * kp..(r + 1) * kp];
                let (s, c) = silu_quantize_row(isa, &mut x[r * k..(r + 1) * k], &mut dst[..k]);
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
            let k = f.k;
            silu_inplace(isa, &mut x[..rows * k]);
            gemm_f32(isa, f, x, rows, out);
        } else {
            unreachable!("Linear has neither F32 nor Int8 weights");
        }
    }

    /// Fused `ReLU²(x) -> Linear` per row in L1 cache (0-ULP exact).
    pub fn run_relu2_linear(
        &mut self,
        isa: Isa,
        lin: &Linear,
        x: &mut [f32],
        rows: usize,
        out: &mut [f32],
    ) {
        if rows == 0 {
            return;
        }
        if let Some(p) = &lin.q {
            let kp = p.kp;
            let k = p.k;
            self.ensure_i8_bufs(rows, kp);
            for r in 0..rows {
                let dst = &mut self.a[r * kp..(r + 1) * kp];
                let (s, c) = relu2_quantize_row(isa, &mut x[r * k..(r + 1) * k], &mut dst[..k]);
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
            let k = f.k;
            relu2_inplace(isa, &mut x[..rows * k]);
            gemm_f32(isa, f, x, rows, out);
        } else {
            unreachable!("Linear has neither F32 nor Int8 weights");
        }
    }
}
