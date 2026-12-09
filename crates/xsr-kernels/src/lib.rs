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

    pub fn detect_native() -> Isa {
        if Isa::Avx2Fma.is_available() {
            Isa::Avx2Fma
        } else if Isa::Neon.is_available() {
            Isa::Neon
        } else {
            Isa::Scalar
        }
    }

    pub fn detect_with_override(env_isa: Option<&str>) -> Isa {
        if let Some(raw) = env_isa {
            match raw.trim().to_ascii_lowercase().as_str() {
                "scalar" => return Isa::Scalar,
                "avx2" | "avx2fma" if Isa::Avx2Fma.is_available() => return Isa::Avx2Fma,
                "neon" if Isa::Neon.is_available() => return Isa::Neon,
                _ => {}
            }
        }
        Self::detect_native()
    }

    pub fn detect() -> Isa {
        Self::detect_with_override(std::env::var("XSR_ISA").ok().as_deref())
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

pub fn layer_norm_quantize_row(
    isa: Isa,
    x: &[f32],
    g: Option<&[f32]>,
    b: Option<&[f32]>,
    row_tmp: &mut [f32],
    out_q: &mut [i8],
) -> (f32, f32) {
    #[cfg(target_arch = "x86_64")]
    if isa == Isa::Avx2Fma {
        return x86_avx2::layer_norm_quantize_row(x, g, b, row_tmp, out_q, 127.0);
    }
    #[cfg(target_arch = "aarch64")]
    if isa == Isa::Neon {
        return aarch64_neon::layer_norm_quantize_row(x, g, b, row_tmp, out_q, 127.0);
    }
    let _ = isa;
    scalar::layer_norm_quantize_row(x, g, b, row_tmp, out_q, 127.0)
}

#[allow(clippy::too_many_arguments)]
pub fn add_layer_norm_quantize_row(
    isa: Isa,
    x: &mut [f32],
    y_add: &[f32],
    alpha: f32,
    g: Option<&[f32]>,
    b: Option<&[f32]>,
    row_tmp: &mut [f32],
    out_q: &mut [i8],
) -> (f32, f32) {
    #[cfg(target_arch = "x86_64")]
    if isa == Isa::Avx2Fma {
        return x86_avx2::add_layer_norm_quantize_row(x, y_add, alpha, g, b, row_tmp, out_q, 127.0);
    }
    #[cfg(target_arch = "aarch64")]
    if isa == Isa::Neon {
        return aarch64_neon::add_layer_norm_quantize_row(
            x, y_add, alpha, g, b, row_tmp, out_q, 127.0,
        );
    }
    let _ = isa;
    scalar::add_layer_norm_quantize_row(x, y_add, alpha, g, b, row_tmp, out_q, 127.0)
}

pub fn layer_norm_silu_quantize_row(
    isa: Isa,
    x: &[f32],
    g: Option<&[f32]>,
    b: Option<&[f32]>,
    row_tmp: &mut [f32],
    out_q: &mut [i8],
) -> (f32, f32) {
    #[cfg(target_arch = "x86_64")]
    if isa == Isa::Avx2Fma {
        return x86_avx2::layer_norm_silu_quantize_row(x, g, b, row_tmp, out_q, 127.0);
    }
    #[cfg(target_arch = "aarch64")]
    if isa == Isa::Neon {
        return aarch64_neon::layer_norm_silu_quantize_row(x, g, b, row_tmp, out_q, 127.0);
    }
    let _ = isa;
    scalar::layer_norm_silu_quantize_row(x, g, b, row_tmp, out_q, 127.0)
}

pub fn silu_quantize_row(isa: Isa, x: &mut [f32], out_q: &mut [i8]) -> (f32, f32) {
    #[cfg(target_arch = "x86_64")]
    if isa == Isa::Avx2Fma {
        return x86_avx2::silu_quantize_row(x, out_q, 127.0);
    }
    #[cfg(target_arch = "aarch64")]
    if isa == Isa::Neon {
        return aarch64_neon::silu_quantize_row(x, out_q, 127.0);
    }
    let _ = isa;
    scalar::silu_quantize_row(x, out_q, 127.0)
}

pub fn relu2_quantize_row(isa: Isa, x: &mut [f32], out_q: &mut [i8]) -> (f32, f32) {
    #[cfg(target_arch = "x86_64")]
    if isa == Isa::Avx2Fma {
        return x86_avx2::relu2_quantize_row(x, out_q, 127.0);
    }
    #[cfg(target_arch = "aarch64")]
    if isa == Isa::Neon {
        return aarch64_neon::relu2_quantize_row(x, out_q, 127.0);
    }
    let _ = isa;
    scalar::relu2_quantize_row(x, out_q, 127.0)
}

#[allow(clippy::too_many_arguments)]
pub fn quantize_rows(
    isa: Isa,
    x: &[f32],
    rows: usize,
    k: usize,
    kp: usize,
    out_q: &mut [i8],
    sa: &mut [f32],
    ca: &mut [f32],
) {
    #[cfg(target_arch = "x86_64")]
    if isa == Isa::Avx2Fma {
        x86_avx2::quantize_rows(x, rows, k, kp, out_q, sa, ca, 127.0);
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if isa == Isa::Neon {
        aarch64_neon::quantize_rows(x, rows, k, kp, out_q, sa, ca, 127.0);
        return;
    }
    let _ = isa;
    for r in 0..rows {
        let dst = &mut out_q[r * kp..(r + 1) * kp];
        let (s, c) = scalar::quantize_row(&x[r * k..(r + 1) * k], &mut dst[..k], 127.0);
        dst[k..].fill(0);
        sa[r] = s;
        ca[r] = c;
    }
}

#[allow(clippy::too_many_arguments)]
pub fn layer_norm_quantize_rows(
    isa: Isa,
    x: &[f32],
    g: Option<&[f32]>,
    b: Option<&[f32]>,
    rows: usize,
    k: usize,
    kp: usize,
    row_tmp: &mut [f32],
    out_q: &mut [i8],
    sa: &mut [f32],
    ca: &mut [f32],
) {
    #[cfg(target_arch = "x86_64")]
    if isa == Isa::Avx2Fma {
        x86_avx2::layer_norm_quantize_rows(x, g, b, rows, k, kp, row_tmp, out_q, sa, ca, 127.0);
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if isa == Isa::Neon {
        aarch64_neon::layer_norm_quantize_rows(x, g, b, rows, k, kp, row_tmp, out_q, sa, ca, 127.0);
        return;
    }
    let _ = isa;
    for r in 0..rows {
        let dst = &mut out_q[r * kp..(r + 1) * kp];
        let (s, c) = scalar::layer_norm_quantize_row(
            &x[r * k..(r + 1) * k],
            g,
            b,
            row_tmp,
            &mut dst[..k],
            127.0,
        );
        dst[k..].fill(0);
        sa[r] = s;
        ca[r] = c;
    }
}

#[allow(clippy::too_many_arguments)]
pub fn add_layer_norm_quantize_rows(
    isa: Isa,
    x: &mut [f32],
    y_add: &[f32],
    alpha: f32,
    g: Option<&[f32]>,
    b: Option<&[f32]>,
    rows: usize,
    k: usize,
    kp: usize,
    row_tmp: &mut [f32],
    out_q: &mut [i8],
    sa: &mut [f32],
    ca: &mut [f32],
) {
    #[cfg(target_arch = "x86_64")]
    if isa == Isa::Avx2Fma {
        x86_avx2::add_layer_norm_quantize_rows(
            x, y_add, alpha, g, b, rows, k, kp, row_tmp, out_q, sa, ca, 127.0,
        );
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if isa == Isa::Neon {
        aarch64_neon::add_layer_norm_quantize_rows(
            x, y_add, alpha, g, b, rows, k, kp, row_tmp, out_q, sa, ca, 127.0,
        );
        return;
    }
    let _ = isa;
    for r in 0..rows {
        let dst = &mut out_q[r * kp..(r + 1) * kp];
        let (s, c) = scalar::add_layer_norm_quantize_row(
            &mut x[r * k..(r + 1) * k],
            &y_add[r * k..(r + 1) * k],
            alpha,
            g,
            b,
            row_tmp,
            &mut dst[..k],
            127.0,
        );
        dst[k..].fill(0);
        sa[r] = s;
        ca[r] = c;
    }
}

#[allow(clippy::too_many_arguments)]
pub fn layer_norm_silu_quantize_rows(
    isa: Isa,
    x: &[f32],
    g: Option<&[f32]>,
    b: Option<&[f32]>,
    rows: usize,
    k: usize,
    kp: usize,
    row_tmp: &mut [f32],
    out_q: &mut [i8],
    sa: &mut [f32],
    ca: &mut [f32],
) {
    #[cfg(target_arch = "x86_64")]
    if isa == Isa::Avx2Fma {
        x86_avx2::layer_norm_silu_quantize_rows(
            x, g, b, rows, k, kp, row_tmp, out_q, sa, ca, 127.0,
        );
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if isa == Isa::Neon {
        aarch64_neon::layer_norm_silu_quantize_rows(
            x, g, b, rows, k, kp, row_tmp, out_q, sa, ca, 127.0,
        );
        return;
    }
    let _ = isa;
    for r in 0..rows {
        let dst = &mut out_q[r * kp..(r + 1) * kp];
        let (s, c) = scalar::layer_norm_silu_quantize_row(
            &x[r * k..(r + 1) * k],
            g,
            b,
            row_tmp,
            &mut dst[..k],
            127.0,
        );
        dst[k..].fill(0);
        sa[r] = s;
        ca[r] = c;
    }
}

#[allow(clippy::too_many_arguments)]
pub fn silu_quantize_rows(
    isa: Isa,
    x: &mut [f32],
    rows: usize,
    k: usize,
    kp: usize,
    out_q: &mut [i8],
    sa: &mut [f32],
    ca: &mut [f32],
) {
    #[cfg(target_arch = "x86_64")]
    if isa == Isa::Avx2Fma {
        x86_avx2::silu_quantize_rows(x, rows, k, kp, out_q, sa, ca, 127.0);
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if isa == Isa::Neon {
        aarch64_neon::silu_quantize_rows(x, rows, k, kp, out_q, sa, ca, 127.0);
        return;
    }
    let _ = isa;
    for r in 0..rows {
        let dst = &mut out_q[r * kp..(r + 1) * kp];
        let (s, c) = scalar::silu_quantize_row(&mut x[r * k..(r + 1) * k], &mut dst[..k], 127.0);
        dst[k..].fill(0);
        sa[r] = s;
        ca[r] = c;
    }
}

#[allow(clippy::too_many_arguments)]
pub fn relu2_quantize_rows(
    isa: Isa,
    x: &mut [f32],
    rows: usize,
    k: usize,
    kp: usize,
    out_q: &mut [i8],
    sa: &mut [f32],
    ca: &mut [f32],
) {
    #[cfg(target_arch = "x86_64")]
    if isa == Isa::Avx2Fma {
        x86_avx2::relu2_quantize_rows(x, rows, k, kp, out_q, sa, ca, 127.0);
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if isa == Isa::Neon {
        aarch64_neon::relu2_quantize_rows(x, rows, k, kp, out_q, sa, ca, 127.0);
        return;
    }
    let _ = isa;
    for r in 0..rows {
        let dst = &mut out_q[r * kp..(r + 1) * kp];
        let (s, c) = scalar::relu2_quantize_row(&mut x[r * k..(r + 1) * k], &mut dst[..k], 127.0);
        dst[k..].fill(0);
        sa[r] = s;
        ca[r] = c;
    }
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

#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_i8_with_pack(
    isa: Isa,
    w: &PackedI8,
    a: &[i8],
    sa: &[f32],
    ca: &[f32],
    rows: usize,
    out: &mut [f32],
    a_pack: &mut Vec<i8>,
) {
    if isa == Isa::Neon {
        aarch64_neon::gemm_i8_with_pack(w, a, sa, ca, rows, out, a_pack);
        return;
    }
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

#[allow(clippy::too_many_arguments)]
pub fn attention_weighted_sum(
    isa: Isa,
    scores: &[f32],
    inv_sum: f32,
    v_ring_layer: &[f32],
    k_start: usize,
    cap: usize,
    kv_dim: usize,
    kh_off: usize,
    out: &mut [f32],
) {
    #[cfg(target_arch = "x86_64")]
    if isa == Isa::Avx2Fma {
        x86_avx2::attention_weighted_sum(
            scores,
            inv_sum,
            v_ring_layer,
            k_start,
            cap,
            kv_dim,
            kh_off,
            out,
        );
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if isa == Isa::Neon {
        aarch64_neon::attention_weighted_sum(
            scores,
            inv_sum,
            v_ring_layer,
            k_start,
            cap,
            kv_dim,
            kh_off,
            out,
        );
        return;
    }
    let _ = isa;
    scalar::attention_weighted_sum(
        scores,
        inv_sum,
        v_ring_layer,
        k_start,
        cap,
        kv_dim,
        kh_off,
        out,
    );
}

pub fn apply_film_tanh(isa: Isa, x: &mut [f32], gb: &[f32], d: usize) {
    #[cfg(target_arch = "x86_64")]
    if isa == Isa::Avx2Fma {
        x86_avx2::apply_film_tanh(x, gb, d);
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if isa == Isa::Neon {
        aarch64_neon::apply_film_tanh(x, gb, d);
        return;
    }
    let _ = isa;
    scalar::apply_film_tanh(x, gb, d);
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

/// 0-ULP SIMD `scores[i] = exp_approx(scores[i] - max_val)` returning exact left-to-right sum.
pub fn softmax_exp_inplace(isa: Isa, scores: &mut [f32], max_val: f32) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if isa == Isa::Avx2Fma {
        return x86_avx2::softmax_exp_inplace(scores, max_val);
    }
    #[cfg(target_arch = "aarch64")]
    if isa == Isa::Neon {
        return aarch64_neon::softmax_exp_inplace(scores, max_val);
    }
    let _ = isa;
    scalar::softmax_exp_inplace(scores, max_val)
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
pub fn depthwise_conv_rows(
    isa: Isa,
    out: &mut [f32],
    bias: &[f32],
    hist: &[f32],
    cur: &[f32],
    weight: &[f32],
    rows: usize,
    kernel: usize,
    d: usize,
) {
    #[cfg(target_arch = "x86_64")]
    if isa == Isa::Avx2Fma {
        x86_avx2::depthwise_conv_rows(out, bias, hist, cur, weight, rows, kernel, d);
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if isa == Isa::Neon {
        aarch64_neon::depthwise_conv_rows(out, bias, hist, cur, weight, rows, kernel, d);
        return;
    }
    for i in 0..rows {
        scalar::depthwise_conv_frame(
            &mut out[i * d..(i + 1) * d],
            bias,
            hist,
            cur,
            weight,
            i,
            kernel,
            d,
        );
    }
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

/// Chunk-local bounded lookahead dilated depthwise Conv1d over `rows` frames (strict unfused = 0-ULP!).
#[allow(clippy::too_many_arguments)]
pub fn depthwise_conv_dilated_lookahead_rows(
    isa: Isa,
    out: &mut [f32],
    bias: &[f32],
    hist: &[f32],
    cur: &[f32],
    weight: &[f32],
    rows: usize,
    kernel: usize,
    dilation: usize,
    lookahead: usize,
    d: usize,
) {
    #[cfg(target_arch = "x86_64")]
    if isa == Isa::Avx2Fma {
        x86_avx2::depthwise_conv_dilated_lookahead_rows(
            out, bias, hist, cur, weight, rows, kernel, dilation, lookahead, d,
        );
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if isa == Isa::Neon {
        aarch64_neon::depthwise_conv_dilated_lookahead_rows(
            out, bias, hist, cur, weight, rows, kernel, dilation, lookahead, d,
        );
        return;
    }
    let _ = isa;
    scalar::depthwise_conv_dilated_lookahead_rows(
        out, bias, hist, cur, weight, rows, kernel, dilation, lookahead, d,
    );
}

/// Precompute double-precision RoPE inverse frequencies `1 / 10000^(2f / dh)` once per trunk.
pub fn build_rope_inv_freq(dh: usize) -> Vec<f64> {
    let half = dh / 2;
    let mut inv = vec![0.0f64; half];
    for (f, dst) in inv.iter_mut().enumerate() {
        *dst = 1.0 / 10000.0_f64.powf((2 * f) as f64 / dh as f64);
    }
    inv
}

/// Double-precision RoPE table `[cos(dh/2) | sin(dh/2)]` per position `[pos0..pos0+n)` using
/// precomputed `inv_freq` (0 heap allocations, 0 `powf` calls per chunk, 0-ULP identical).
pub fn build_rope_table_with_inv_freq(pos0: usize, n: usize, inv_freq: &[f64], out: &mut Vec<f32>) {
    let half = inv_freq.len();
    let dh = half * 2;
    out.clear();
    out.resize(n * dh, 0.0);
    for i in 0..n {
        let pos = (pos0 + i) as f64;
        let base = i * dh;
        for f in 0..half {
            let ang = pos * inv_freq[f];
            out[base + f] = ang.cos() as f32;
            out[base + half + f] = ang.sin() as f32;
        }
    }
}

/// Double-precision RoPE table `[cos(dh/2) | sin(dh/2)]` per position `[pos0..pos0+n)` (matches JSR v4.2.0).
pub fn build_rope_table(pos0: usize, n: usize, dh: usize, out: &mut Vec<f32>) {
    let inv = build_rope_inv_freq(dh);
    build_rope_table_with_inv_freq(pos0, n, &inv, out);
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

        // Also verify i8 GEMM with kp % 8 == 4 tail (e.g. k=93 -> kp=96? k=92 -> kp=92) across rows 1..=16!
        let (k_odd, n_odd) = (91usize, 37usize); // kp = 92 (92 % 8 == 4!)
        let w_odd: Vec<f32> = (0..n_odd * k_odd)
            .map(|i| (((i * 67 + 23) % 809) as f32 / 404.5) - 1.0)
            .collect();
        let b_odd: Vec<f32> = (0..n_odd).map(|i| (i as f32) * 0.01 - 0.2).collect();
        let p_odd = PackedI8::quantize(&w_odd, n_odd, k_odd, Some(&b_odd));
        let max_r = 16usize;
        let x_odd: Vec<f32> = (0..max_r * k_odd)
            .map(|i| (((i * 41 + 13) % 503) as f32 / 125.0) - 2.0)
            .collect();
        let mut qa_o = vec![0i8; max_r * p_odd.kp()];
        let mut sa_o = vec![0.0f32; max_r];
        let mut ca_o = vec![0.0f32; max_r];
        for r in 0..max_r {
            let (s, c) = quantize_row(
                isa,
                &x_odd[r * k_odd..(r + 1) * k_odd],
                &mut qa_o[r * p_odd.kp()..r * p_odd.kp() + k_odd],
            );
            sa_o[r] = s;
            ca_o[r] = c;
        }
        for &r_test in &[1usize, 2, 3, 4, 5, 6, 7, 8, 9, 13, 16] {
            let mut os = vec![0.0f32; r_test * n_odd];
            let mut ov = vec![0.0f32; r_test * n_odd];
            gemm_i8(
                Isa::Scalar,
                &p_odd,
                &qa_o[..r_test * p_odd.kp()],
                &sa_o[..r_test],
                &ca_o[..r_test],
                r_test,
                &mut os,
            );
            gemm_i8(
                isa,
                &p_odd,
                &qa_o[..r_test * p_odd.kp()],
                &sa_o[..r_test],
                &ca_o[..r_test],
                r_test,
                &mut ov,
            );
            for (i, (&a, &b)) in os.iter().zip(&ov).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "i8 gemm tail mismatch (r={r_test}) at {i}"
                );
            }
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

        // Verify FP32 GEMM across tile sizes (1, 2, 3, 4, 6, 8, 13)
        let packed_f = PackedF32::pack(&w_f32[..128 * 96], 128, 96, Some(&bias[..128]));
        for &r_test in &[1usize, 2, 3, 4, 6, 8, 13] {
            let mut of_s = vec![0.0f32; r_test * 128];
            let mut of_v = vec![0.0f32; r_test * 128];
            gemm_f32(Isa::Scalar, &packed_f, &x[..r_test * 96], r_test, &mut of_s);
            gemm_f32(isa, &packed_f, &x[..r_test * 96], r_test, &mut of_v);
            for (i, (&a, &b)) in of_s.iter().zip(&of_v).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "gemm_f32 mismatch (r={r_test}) at {i}"
                );
            }
        }

        // Verify attention_weighted_sum (dh=64 with ring wrap)
        let cap = 16usize;
        let kv_dim = 128usize;
        let dh = 64usize;
        let v_ring: Vec<f32> = (0..cap * kv_dim)
            .map(|i| (((i * 31 + 5) % 257) as f32 / 128.0) - 1.0)
            .collect();
        let scores: Vec<f32> = (0..13).map(|i| 0.05 + (i as f32) * 0.03).collect();
        let mut aws_s = vec![0.0f32; dh];
        let mut aws_v = vec![0.0f32; dh];
        attention_weighted_sum(
            Isa::Scalar,
            &scores,
            0.25,
            &v_ring,
            11,
            cap,
            kv_dim,
            64,
            &mut aws_s,
        );
        attention_weighted_sum(isa, &scores, 0.25, &v_ring, 11, cap, kv_dim, 64, &mut aws_v);
        for i in 0..dh {
            assert_eq!(
                aws_s[i].to_bits(),
                aws_v[i].to_bits(),
                "attention_weighted_sum mismatch at {i}"
            );
        }

        // Verify apply_film_tanh (including saturation bounds >= 10 and <= -10, plus tail d=197)
        for &d_f in &[192usize, 197] {
            let r_f = 5usize;
            let mut fx_s: Vec<f32> = (0..r_f * d_f).map(|i| ((i as f32) * 0.017).sin()).collect();
            let mut fx_v = fx_s.clone();
            let gb: Vec<f32> = (0..r_f * 2 * d_f)
                .map(|i| match i % 7 {
                    0 => 12.5,
                    1 => -11.0,
                    _ => (((i * 43 + 9) % 401) as f32 / 40.0) - 5.0,
                })
                .collect();
            apply_film_tanh(Isa::Scalar, &mut fx_s, &gb, d_f);
            apply_film_tanh(isa, &mut fx_v, &gb, d_f);
            for i in 0..r_f * d_f {
                assert_eq!(
                    fx_s[i].to_bits(),
                    fx_v[i].to_bits(),
                    "apply_film_tanh mismatch (d={d_f}) at {i}"
                );
            }
        }

        // Verify non-dilated causal depthwise Conv1d (k=7, k=15, d=256 and tail d=259)
        for &(d_dw, k_dw) in &[(256usize, 7usize), (384, 15), (259, 7)] {
            let km1 = k_dw - 1;
            let dw_rows = 9usize;
            let dw_hist: Vec<f32> = (0..km1 * d_dw)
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
                depthwise_conv_frame(
                    Isa::Scalar,
                    &mut o_s,
                    &dw_b,
                    &dw_hist,
                    &dw_cur,
                    &dw_w,
                    fi,
                    k_dw,
                    d_dw,
                );
                depthwise_conv_frame(
                    isa, &mut o_v, &dw_b, &dw_hist, &dw_cur, &dw_w, fi, k_dw, d_dw,
                );
                for c in 0..d_dw {
                    assert_eq!(
                        o_s[c].to_bits(),
                        o_v[c].to_bits(),
                        "dw_conv mismatch (d={d_dw}, k={k_dw}, fi={fi}, c={c})"
                    );
                }
            }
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

    #[test]
    fn fused_quantization_kernels_are_0ulp_identical_to_unfused_and_scalar() {
        let isa = Isa::detect();
        for &d in &[192usize, 256, 320, 384, 768, 1152, 1536, 259] {
            let rows = 7usize;
            let x: Vec<f32> = (0..rows * d)
                .map(|i| (((i * 47 + 13) % 701) as f32 / 175.0) - 2.0)
                .collect();
            let g: Vec<f32> = (0..d).map(|i| 0.5 + (i as f32) * 0.001).collect();
            let b: Vec<f32> = (0..d).map(|i| -0.3 + (i as f32) * 0.0007).collect();

            // 1. layer_norm_quantize_row vs layer_norm + quantize_row
            let mut ln_ref = vec![0.0f32; rows * d];
            layer_norm(Isa::Scalar, &x, d, Some(&g), Some(&b), &mut ln_ref);
            let mut tmp_s = vec![0.0f32; d];
            let mut tmp_v = vec![0.0f32; d];
            for r in 0..rows {
                let xr = &x[r * d..(r + 1) * d];
                let mut q_ref = vec![0i8; d];
                let (s_ref, c_ref) =
                    quantize_row(Isa::Scalar, &ln_ref[r * d..(r + 1) * d], &mut q_ref);

                let mut q_s = vec![0i8; d];
                let (ss, cs) = layer_norm_quantize_row(
                    Isa::Scalar,
                    xr,
                    Some(&g),
                    Some(&b),
                    &mut tmp_s,
                    &mut q_s,
                );
                let mut q_v = vec![0i8; d];
                let (sv, cv) =
                    layer_norm_quantize_row(isa, xr, Some(&g), Some(&b), &mut tmp_v, &mut q_v);

                assert_eq!(q_ref, q_s, "ln_quant scalar mismatch d={d} r={r}");
                assert_eq!(s_ref.to_bits(), ss.to_bits());
                assert_eq!(c_ref.to_bits(), cs.to_bits());
                assert_eq!(q_ref, q_v, "ln_quant simd mismatch d={d} r={r}");
                assert_eq!(s_ref.to_bits(), sv.to_bits());
                assert_eq!(c_ref.to_bits(), cv.to_bits());
            }

            // 2. layer_norm_silu_quantize_row vs layer_norm + silu_inplace + quantize_row
            let mut lns_ref = ln_ref.clone();
            silu_inplace(Isa::Scalar, &mut lns_ref);
            for r in 0..rows {
                let xr = &x[r * d..(r + 1) * d];
                let mut q_ref = vec![0i8; d];
                let (s_ref, c_ref) =
                    quantize_row(Isa::Scalar, &lns_ref[r * d..(r + 1) * d], &mut q_ref);

                let mut q_s = vec![0i8; d];
                let (ss, cs) = layer_norm_silu_quantize_row(
                    Isa::Scalar,
                    xr,
                    Some(&g),
                    Some(&b),
                    &mut tmp_s,
                    &mut q_s,
                );
                let mut q_v = vec![0i8; d];
                let (sv, cv) =
                    layer_norm_silu_quantize_row(isa, xr, Some(&g), Some(&b), &mut tmp_v, &mut q_v);

                assert_eq!(q_ref, q_s, "ln_silu_quant scalar mismatch d={d} r={r}");
                assert_eq!(s_ref.to_bits(), ss.to_bits());
                assert_eq!(c_ref.to_bits(), cs.to_bits());
                assert_eq!(q_ref, q_v, "ln_silu_quant simd mismatch d={d} r={r}");
                assert_eq!(s_ref.to_bits(), sv.to_bits());
                assert_eq!(c_ref.to_bits(), cv.to_bits());
            }

            // 3. silu_quantize_row vs silu_inplace + quantize_row
            let mut si_ref = x.clone();
            silu_inplace(Isa::Scalar, &mut si_ref);
            let mut si_s = x.clone();
            let mut si_v = x.clone();
            for r in 0..rows {
                let mut q_ref = vec![0i8; d];
                let (s_ref, c_ref) =
                    quantize_row(Isa::Scalar, &si_ref[r * d..(r + 1) * d], &mut q_ref);
                let mut q_s = vec![0i8; d];
                let (ss, cs) =
                    silu_quantize_row(Isa::Scalar, &mut si_s[r * d..(r + 1) * d], &mut q_s);
                let mut q_v = vec![0i8; d];
                let (sv, cv) = silu_quantize_row(isa, &mut si_v[r * d..(r + 1) * d], &mut q_v);
                assert_eq!(q_ref, q_s, "silu_quant scalar mismatch d={d} r={r}");
                assert_eq!(s_ref.to_bits(), ss.to_bits());
                assert_eq!(c_ref.to_bits(), cs.to_bits());
                assert_eq!(q_ref, q_v, "silu_quant simd mismatch d={d} r={r}");
                assert_eq!(s_ref.to_bits(), sv.to_bits());
                assert_eq!(c_ref.to_bits(), cv.to_bits());
            }
        }

        // 4. End-to-end QuantScratch fused run_norm_linear / run_silu_linear vs unfused
        let (rows, k, n) = (16usize, 384usize, 320usize);
        let w_f32: Vec<f32> = (0..n * k)
            .map(|i| (((i * 59 + 19) % 997) as f32 / 498.5) - 1.0)
            .collect();
        let bias: Vec<f32> = (0..n).map(|i| (i as f32) * 0.002 - 0.1).collect();
        let g: Vec<f32> = (0..k).map(|i| 0.7 + (i as f32) * 0.0005).collect();
        let b: Vec<f32> = (0..k).map(|i| -0.15 + (i as f32) * 0.0004).collect();
        let x: Vec<f32> = (0..rows * k)
            .map(|i| (((i * 43 + 7) % 509) as f32 / 127.0) - 2.0)
            .collect();
        for quant in [true, false] {
            let lin = Linear::from_f32(&w_f32, n, k, Some(&bias), quant);
            let mut qs = QuantScratch::default();
            let mut ln = vec![0.0f32; rows * k];
            layer_norm(isa, &x, k, Some(&g), Some(&b), &mut ln);
            let mut out_unfused = vec![0.0f32; rows * n];
            qs.run_linear(isa, &lin, &ln, rows, &mut out_unfused);
            let mut out_fused = vec![0.0f32; rows * n];
            qs.run_norm_linear(isa, &lin, &x, Some(&g), Some(&b), rows, &mut out_fused);
            for i in 0..rows * n {
                assert_eq!(
                    out_unfused[i].to_bits(),
                    out_fused[i].to_bits(),
                    "run_norm_linear mismatch quant={quant} i={i}"
                );
            }

            let mut x_u = x.clone();
            silu_inplace(isa, &mut x_u);
            qs.run_linear(isa, &lin, &x_u, rows, &mut out_unfused);
            let mut x_f = x.clone();
            qs.run_silu_linear(isa, &lin, &mut x_f, rows, &mut out_fused);
            for i in 0..rows * n {
                assert_eq!(
                    out_unfused[i].to_bits(),
                    out_fused[i].to_bits(),
                    "run_silu_linear mismatch quant={quant} i={i}"
                );
            }
        }

        // 5. RoPE precomputed inv_freq parity
        let mut r1 = Vec::new();
        let mut r2 = Vec::new();
        build_rope_table(42, 16, 64, &mut r1);
        let inv = build_rope_inv_freq(64);
        build_rope_table_with_inv_freq(42, 16, &inv, &mut r2);
        assert_eq!(r1.len(), r2.len());
        for (a, b) in r1.iter().zip(&r2) {
            assert_eq!(a.to_bits(), b.to_bits());
        }

        // 6. softmax_exp_inplace 0-ULP parity across arbitrary lengths
        for len in [1usize, 7, 8, 15, 16, 31, 64, 79, 80] {
            let src: Vec<f32> = (0..len)
                .map(|i| (((i * 37 + 13) % 211) as f32 / 25.0) - 4.0)
                .collect();
            let mx = src.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut s_ref = src.clone();
            let mut s_simd = src.clone();
            let sum_ref = softmax_exp_inplace(Isa::Scalar, &mut s_ref, mx);
            let sum_simd = softmax_exp_inplace(isa, &mut s_simd, mx);
            assert_eq!(
                sum_ref.to_bits(),
                sum_simd.to_bits(),
                "softmax sum mismatch len={len}"
            );
            for i in 0..len {
                assert_eq!(
                    s_ref[i].to_bits(),
                    s_simd[i].to_bits(),
                    "softmax elem mismatch len={len} i={i}"
                );
            }
        }

        // 7. Chunk-local lookahead dilated depthwise Conv1d 0-ULP parity (v6 FlowMelRefiner block 0)
        for &(d_dw, dil, la) in &[(256usize, 1usize, 1usize), (192, 2, 1), (259, 1, 1)] {
            let k_dw = 5usize;
            let total_pad = (k_dw - 1) * dil;
            let pad_l = total_pad - la;
            let dw_rows = 17usize;
            let dw_hist: Vec<f32> = (0..pad_l * d_dw)
                .map(|i| (((i * 29 + 7) % 401) as f32 / 200.0) - 1.0)
                .collect();
            let dw_cur: Vec<f32> = (0..dw_rows * d_dw)
                .map(|i| (((i * 53 + 19) % 613) as f32 / 306.0) - 1.0)
                .collect();
            let dw_w: Vec<f32> = (0..k_dw * d_dw)
                .map(|i| (((i * 41 + 3) % 251) as f32 / 125.0) - 1.0)
                .collect();
            let dw_b: Vec<f32> = (0..d_dw).map(|i| (i as f32) * 0.002 - 0.1).collect();
            let mut o_s = vec![0.0f32; dw_rows * d_dw];
            let mut o_v = vec![0.0f32; dw_rows * d_dw];
            depthwise_conv_dilated_lookahead_rows(
                Isa::Scalar,
                &mut o_s,
                &dw_b,
                &dw_hist,
                &dw_cur,
                &dw_w,
                dw_rows,
                k_dw,
                dil,
                la,
                d_dw,
            );
            depthwise_conv_dilated_lookahead_rows(
                isa, &mut o_v, &dw_b, &dw_hist, &dw_cur, &dw_w, dw_rows, k_dw, dil, la, d_dw,
            );
            for i in 0..dw_rows * d_dw {
                assert_eq!(
                    o_s[i].to_bits(),
                    o_v[i].to_bits(),
                    "dw_dilated_lookahead mismatch d={d_dw} dil={dil} la={la} i={i}"
                );
            }
        }
    }

    #[test]
    fn isa_env_override_and_vnni_default_off_gate() {
        assert_eq!(Isa::detect_with_override(Some("scalar")), Isa::Scalar);
        assert_eq!(Isa::detect_with_override(Some("SCALAR")), Isa::Scalar);
        assert_eq!(Isa::detect_with_override(None), Isa::detect_native());
        assert_eq!(
            Isa::detect_with_override(Some("auto")),
            Isa::detect_native()
        );
        if Isa::Avx2Fma.is_available() {
            assert_eq!(Isa::detect_with_override(Some("avx2")), Isa::Avx2Fma);
            assert_eq!(Isa::detect_with_override(Some("avx2fma")), Isa::Avx2Fma);
        }
        if Isa::Neon.is_available() {
            assert_eq!(Isa::detect_with_override(Some("neon")), Isa::Neon);
        }
        #[cfg(target_arch = "x86_64")]
        {
            assert!(!x86_avx2::vnni_env_enabled(None));
            assert!(!x86_avx2::vnni_env_enabled(Some("0")));
            assert!(!x86_avx2::vnni_env_enabled(Some("true")));
            assert!(x86_avx2::vnni_env_enabled(Some("1")));
            if std::env::var("XSR_ENABLE_VNNI").ok().as_deref() != Some("1") {
                assert!(
                    !x86_avx2::has_avx512_vnni(),
                    "RT-23: AVX-512 VNNI must be default-off unless XSR_ENABLE_VNNI=1"
                );
            }
        }
    }
}
