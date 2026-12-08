//! Pure-Rust SIMD & scalar kernels mirroring JSR/Isosyll's bit-exact integer engine.
//!
//! - Per-row centered INT8 GEMM (`|x_q|, |w_q| <= 127`, zero-saturation `vpmaddubsw` / `sdot` /
//!   scalar int32 accumulation -> 0-ULP identical across ISAs and batch sizes).
//! - Fused residual + LayerNorm, SiLU, ReLU², GLU, causal depthwise Conv1d, RoPE tables.

#[cfg(target_arch = "aarch64")]
mod aarch64_neon;
pub mod quant;
pub mod scalar;
#[cfg(target_arch = "x86_64")]
mod x86_avx2;

pub use quant::{Linear, PackedF32, PackedI8, Precision, QuantScratch, KG, MAX_K, NR};

/// Keys per tiled attention key cache block (8 lanes = 1 AVX2 YMM register).
pub const KT_TILE: usize = 8;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Isa {
    Scalar,
    Avx2Fma,
    Neon,
}

impl Isa {
    pub fn is_available(self) -> bool {
        match self {
            Isa::Scalar => true,
            #[cfg(target_arch = "x86_64")]
            Isa::Avx2Fma => {
                std::arch::is_x86_feature_detected!("avx2")
                    && std::arch::is_x86_feature_detected!("fma")
            }
            #[cfg(not(target_arch = "x86_64"))]
            Isa::Avx2Fma => false,
            Isa::Neon => cfg!(target_arch = "aarch64"),
        }
    }

    pub fn detect() -> Isa {
        if Isa::Avx2Fma.is_available() {
            Isa::Avx2Fma
        } else if Isa::Neon.is_available() {
            Isa::Neon
        } else {
            Isa::Scalar
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Isa::Scalar => "scalar",
            Isa::Avx2Fma => "avx2fma",
            Isa::Neon => "neon",
        }
    }
}

pub fn quantize_row(isa: Isa, x: &[f32], out: &mut [i8]) -> (f32, f32) {
    #[cfg(target_arch = "x86_64")]
    if isa == Isa::Avx2Fma {
        return x86_avx2::quantize_row(x, out, 127.0);
    }
    #[cfg(target_arch = "aarch64")]
    if isa == Isa::Neon {
        return aarch64_neon::quantize_row(x, out, 127.0);
    }
    let _ = isa;
    scalar::quantize_row(x, out, 127.0)
}

pub fn gemm_i8(
    isa: Isa,
    w: &PackedI8,
    a: &[i8],
    sa: &[f32],
    ca: &[f32],
    rows: usize,
    out: &mut [f32],
) {
    #[cfg(target_arch = "x86_64")]
    if isa == Isa::Avx2Fma {
        x86_avx2::gemm_i8(w, a, sa, ca, rows, out);
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if isa == Isa::Neon {
        aarch64_neon::gemm_i8(w, a, sa, ca, rows, out);
        return;
    }
    let _ = isa;
    scalar::gemm_i8(w, a, sa, ca, rows, out);
}

pub fn gemm_f32(isa: Isa, w: &PackedF32, x: &[f32], rows: usize, out: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if isa == Isa::Avx2Fma {
        x86_avx2::gemm_f32(w, x, rows, out);
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if isa == Isa::Neon {
        aarch64_neon::gemm_f32(w, x, rows, out);
        return;
    }
    let _ = isa;
    scalar::gemm_f32(w, x, rows, out);
}

pub fn layer_norm(
    isa: Isa,
    x: &[f32],
    d: usize,
    g: Option<&[f32]>,
    b: Option<&[f32]>,
    out: &mut [f32],
) {
    #[cfg(target_arch = "x86_64")]
    if isa == Isa::Avx2Fma {
        x86_avx2::layer_norm(x, d, g, b, out);
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if isa == Isa::Neon {
        aarch64_neon::layer_norm(x, d, g, b, out);
        return;
    }
    let _ = isa;
    scalar::layer_norm(x, d, g, b, out);
}

pub fn add_scaled(isa: Isa, x: &mut [f32], y: &[f32], alpha: f32) {
    #[cfg(target_arch = "x86_64")]
    if isa == Isa::Avx2Fma {
        x86_avx2::add_scaled(x, y, alpha);
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if isa == Isa::Neon {
        aarch64_neon::add_scaled(x, y, alpha);
        return;
    }
    let _ = isa;
    scalar::add_scaled(x, y, alpha);
}

pub fn dot(isa: Isa, a: &[f32], b: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if isa == Isa::Avx2Fma {
        return x86_avx2::dot(a, b);
    }
    #[cfg(target_arch = "aarch64")]
    if isa == Isa::Neon {
        return aarch64_neon::dot(a, b);
    }
    let _ = isa;
    scalar::dot(a, b)
}

pub fn attention_scores_tile8(isa: Isa, q: &[f32], kt: &[f32], scale: f32, out: &mut [f32; 8]) {
    #[cfg(target_arch = "x86_64")]
    if isa == Isa::Avx2Fma {
        x86_avx2::attention_scores_tile8(q, kt, scale, out);
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if isa == Isa::Neon {
        aarch64_neon::attention_scores_tile8(q, kt, scale, out);
        return;
    }
    let _ = isa;
    scalar::attention_scores_tile8(q, kt, scale, out);
}

pub fn silu_inplace(isa: Isa, x: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if isa == Isa::Avx2Fma {
        x86_avx2::silu_inplace(x);
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if isa == Isa::Neon {
        aarch64_neon::silu_inplace(x);
        return;
    }
    let _ = isa;
    scalar::silu_inplace(x);
}

pub fn relu2_inplace(isa: Isa, x: &mut [f32]) {
    let _ = isa;
    scalar::relu2_inplace(x);
}

pub fn glu(isa: Isa, x: &[f32], d: usize, out: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if isa == Isa::Avx2Fma {
        x86_avx2::glu(x, d, out);
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if isa == Isa::Neon {
        aarch64_neon::glu(x, d, out);
        return;
    }
    let _ = isa;
    scalar::glu(x, d, out);
}

#[allow(clippy::too_many_arguments)]
pub fn depthwise_conv_frame(
    isa: Isa,
    out: &mut [f32],
    bias: &[f32],
    hist: &[f32],
    cur: &[f32],
    weight: &[f32],
    frame_idx: usize,
    kernel: usize,
    d: usize,
) {
    #[cfg(target_arch = "x86_64")]
    if isa == Isa::Avx2Fma {
        x86_avx2::depthwise_conv_frame(out, bias, hist, cur, weight, frame_idx, kernel, d);
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if isa == Isa::Neon {
        aarch64_neon::depthwise_conv_frame(out, bias, hist, cur, weight, frame_idx, kernel, d);
        return;
    }
    let _ = isa;
    scalar::depthwise_conv_frame(out, bias, hist, cur, weight, frame_idx, kernel, d);
}

#[allow(clippy::too_many_arguments)]
pub fn depthwise_conv_dilated_frame(
    isa: Isa,
    out: &mut [f32],
    bias: &[f32],
    hist: &[f32],
    cur: &[f32],
    weight: &[f32],
    frame_idx: usize,
    kernel: usize,
    dilation: usize,
    d: usize,
) {
    #[cfg(target_arch = "x86_64")]
    if isa == Isa::Avx2Fma {
        x86_avx2::depthwise_conv_dilated_frame(
            out, bias, hist, cur, weight, frame_idx, kernel, dilation, d,
        );
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if isa == Isa::Neon {
        aarch64_neon::depthwise_conv_dilated_frame(
            out, bias, hist, cur, weight, frame_idx, kernel, dilation, d,
        );
        return;
    }
    let _ = isa;
    scalar::depthwise_conv_dilated_frame(
        out, bias, hist, cur, weight, frame_idx, kernel, dilation, d,
    );
}

/// Double-precision RoPE table `[cos(dh/2) | sin(dh/2)]` per position `[pos0..pos0+n)` (matches JSR v4.2.0).
pub fn build_rope_table(pos0: usize, n: usize, dh: usize, out: &mut Vec<f32>) {
    let half = dh / 2;
    out.clear();
    out.resize(n * dh, 0.0);
    let mut inv = vec![0.0f64; half];
    for (f, dst) in inv.iter_mut().enumerate() {
        *dst = 1.0 / 10000.0_f64.powf((2 * f) as f64 / dh as f64);
    }
    for i in 0..n {
        let pos = (pos0 + i) as f64;
        let base = i * dh;
        for f in 0..half {
            let ang = pos * inv[f];
            out[base + f] = ang.cos() as f32;
            out[base + half + f] = ang.sin() as f32;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn active_simd_and_scalar_are_bit_identical() {
        let isa = Isa::detect();
        if isa == Isa::Scalar {
            return;
        }
        let (rows, k, n) = (13, 384, 512);
        let w_f32: Vec<f32> = (0..n * k)
            .map(|i| (((i * 73 + 17) % 1009) as f32 / 504.5) - 1.0)
            .collect();
        let bias: Vec<f32> = (0..n).map(|i| (i as f32) * 0.001 - 0.25).collect();
        let packed = PackedI8::quantize(&w_f32, n, k, Some(&bias));
        let x: Vec<f32> = (0..rows * k)
            .map(|i| (((i * 37 + 11) % 521) as f32 / 130.0) - 1.5)
            .collect();

        let mut qa_s = vec![0i8; rows * packed.kp()];
        let mut sa_s = vec![0.0f32; rows];
        let mut ca_s = vec![0.0f32; rows];
        let mut qa_v = vec![0i8; rows * packed.kp()];
        let mut sa_v = vec![0.0f32; rows];
        let mut ca_v = vec![0.0f32; rows];
        for r in 0..rows {
            let (s1, c1) = quantize_row(
                Isa::Scalar,
                &x[r * k..(r + 1) * k],
                &mut qa_s[r * packed.kp()..r * packed.kp() + k],
            );
            let (s2, c2) = quantize_row(
                isa,
                &x[r * k..(r + 1) * k],
                &mut qa_v[r * packed.kp()..r * packed.kp() + k],
            );
            assert_eq!(s1.to_bits(), s2.to_bits());
            assert_eq!(c1.to_bits(), c2.to_bits());
            sa_s[r] = s1;
            ca_s[r] = c1;
            sa_v[r] = s2;
            ca_v[r] = c2;
        }
        assert_eq!(qa_s, qa_v);

        let mut out_s = vec![0.0f32; rows * n];
        let mut out_v = vec![0.0f32; rows * n];
        gemm_i8(Isa::Scalar, &packed, &qa_s, &sa_s, &ca_s, rows, &mut out_s);
        gemm_i8(isa, &packed, &qa_v, &sa_v, &ca_v, rows, &mut out_v);
        for (i, (&a, &b)) in out_s.iter().zip(&out_v).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "i8 gemm bit mismatch ({}) at idx {i}: {a} vs {b}",
                isa.name()
            );
        }

        // Also check LayerNorm, SiLU, GLU, dot, attention_scores_tile8 for 0-ULP parity!
        let mut ln_s = vec![0.0f32; rows * k];
        let mut ln_v = vec![0.0f32; rows * k];
        layer_norm(
            Isa::Scalar,
            &x,
            k,
            Some(&bias[..k]),
            Some(&bias[..k]),
            &mut ln_s,
        );
        layer_norm(isa, &x, k, Some(&bias[..k]), Some(&bias[..k]), &mut ln_v);
        for (i, (&a, &b)) in ln_s.iter().zip(&ln_v).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "layer_norm bit mismatch at {i}");
        }

        let mut si_s = x.clone();
        let mut si_v = x.clone();
        silu_inplace(Isa::Scalar, &mut si_s);
        silu_inplace(isa, &mut si_v);
        for (i, (&a, &b)) in si_s.iter().zip(&si_v).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "silu bit mismatch at {i}");
        }

        let d1 = dot(Isa::Scalar, &x[..k], &w_f32[..k]);
        let d2 = dot(isa, &x[..k], &w_f32[..k]);
        assert_eq!(d1.to_bits(), d2.to_bits(), "dot bit mismatch");

        let mut att_s = [0.0f32; 8];
        let mut att_v = [0.0f32; 8];
        attention_scores_tile8(Isa::Scalar, &x[..64], &w_f32[..64 * 8], 0.125, &mut att_s);
        attention_scores_tile8(isa, &x[..64], &w_f32[..64 * 8], 0.125, &mut att_v);
        for l in 0..8 {
            assert_eq!(
                att_s[l].to_bits(),
                att_v[l].to_bits(),
                "att_tile8 bit mismatch at {l}"
            );
        }

        // Verify dilated causal depthwise Conv1d (d=192 + non-multiple tail d=197, dilations 2 & 4)
        for &(d_dw, dil) in &[(192usize, 2usize), (192, 4), (197, 2), (197, 4)] {
            let k_dw = 5usize;
            let hist_len = (k_dw - 1) * dil;
            let dw_rows = 11usize;
            let dw_hist: Vec<f32> = (0..hist_len * d_dw)
                .map(|i| (((i * 29 + 7) % 401) as f32 / 200.0) - 1.0)
                .collect();
            let dw_cur: Vec<f32> = (0..dw_rows * d_dw)
                .map(|i| (((i * 53 + 19) % 613) as f32 / 306.0) - 1.0)
                .collect();
            let dw_w: Vec<f32> = (0..k_dw * d_dw)
                .map(|i| (((i * 41 + 3) % 251) as f32 / 125.0) - 1.0)
                .collect();
            let dw_b: Vec<f32> = (0..d_dw).map(|i| (i as f32) * 0.002 - 0.1).collect();
            let mut o_s = vec![0.0f32; d_dw];
            let mut o_v = vec![0.0f32; d_dw];
            for fi in 0..dw_rows {
                depthwise_conv_dilated_frame(
                    Isa::Scalar,
                    &mut o_s,
                    &dw_b,
                    &dw_hist,
                    &dw_cur,
                    &dw_w,
                    fi,
                    k_dw,
                    dil,
                    d_dw,
                );
                depthwise_conv_dilated_frame(
                    isa, &mut o_v, &dw_b, &dw_hist, &dw_cur, &dw_w, fi, k_dw, dil, d_dw,
                );
                for c in 0..d_dw {
                    assert_eq!(
                        o_s[c].to_bits(),
                        o_v[c].to_bits(),
                        "dw_dilated bit mismatch (d={d_dw}, dil={dil}, fi={fi}, c={c}): {} vs {}",
                        o_s[c],
                        o_v[c]
                    );
                }
            }
        }
    }
}
