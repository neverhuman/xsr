//! Streaming & offline execution of JSR-mirror Dense / Multirate RoPE Conformer trunks
//! with `KT_TILE = 8` tiled key ring cache for 8-wide AVX2 attention scoring.

use xsr_core::manifest::ConformerArch;
use xsr_kernels::{
    add_scaled, attention_scores_tile8, attention_weighted_sum, build_rope_inv_freq,
    build_rope_table_with_inv_freq, depthwise_conv_frame, glu, layer_norm, softmax_exp_inplace,
    Isa, QuantScratch, KT_TILE,
};

use crate::layers::{ConformerBlockW, ConformerTrunkW, Norm};

#[derive(Debug, Default)]
pub struct ConformerWorkspace {
    pub x: Vec<f32>,
    pub ln: Vec<f32>,
    pub h: Vec<f32>,
    pub h2: Vec<f32>,
    pub y: Vec<f32>,
    pub skip: Vec<f32>,
    pub pair_in: Vec<f32>,
    pub rope25: Vec<f32>,
    pub rope12: Vec<f32>,
    pub scores: Vec<f32>,
    pub q: QuantScratch,
}

fn grow(v: &mut Vec<f32>, n: usize) -> &mut [f32] {
    if v.len() < n {
        v.resize(n, 0.0);
    }
    &mut v[..n]
}

fn apply_norm(isa: Isa, nm: &Norm, x: &[f32], d: usize, out: &mut [f32]) {
    layer_norm(isa, x, d, nm.g.as_deref(), nm.b.as_deref(), out);
}

/// Persistent per-rate-group streaming cache with `KT_TILE = 8` tiled key ring + causal DW-Conv ring.
#[derive(Debug, Clone)]
pub struct GroupCache {
    pub n_layers: usize,
    pub kvh: usize,
    pub dh: usize,
    pub d: usize,
    pub km1: usize,
    pub left: usize,
    /// Tiled keys: `[layer][kv_head][tile][dh][KT_TILE]`, `n_tiles = ring_cap / KT_TILE`.
    pub kt_ring: Vec<f32>,
    /// Values: `[layer][slot][kvh * dh]`.
    pub v_ring: Vec<f32>,
    pub ring_cap: usize,
    pub n_tiles: usize,
    pub kv_len: usize,
    pub pos: usize,
    pub conv_hist: Vec<f32>, // [layer][km1 * d]
}

impl GroupCache {
    pub fn new(n_layers: usize, c: &ConformerArch, left: usize, max_chunk: usize) -> Self {
        let kvh = c.effective_kv_heads();
        let dh = c.head_dim();
        let d = c.d_model;
        let km1 = c.conv_kernel - 1;
        let n_tiles = (left + max_chunk.max(1)).div_ceil(KT_TILE).max(1);
        let ring_cap = n_tiles * KT_TILE;
        Self {
            n_layers,
            kvh,
            dh,
            d,
            km1,
            left,
            kt_ring: vec![0.0; n_layers * kvh * n_tiles * dh * KT_TILE],
            v_ring: vec![0.0; n_layers * ring_cap * kvh * dh],
            ring_cap,
            n_tiles,
            kv_len: 0,
            pos: 0,
            conv_hist: vec![0.0; n_layers * km1 * d],
        }
    }

    #[inline]
    fn kt_tile_offset(&self, li: usize, kh: usize, tile: usize) -> usize {
        (((li * self.kvh + kh) * self.n_tiles) + tile) * self.dh * KT_TILE
    }
}

#[derive(Debug, Clone)]
pub struct TrunkState {
    pub g25: GroupCache,
    pub g12: Option<GroupCache>,
    pub spk_gamma: Vec<f32>,
    pub spk_beta: Vec<f32>,
    pub rope_inv_freq: Vec<f64>,
}

impl TrunkState {
    pub fn new(w: &ConformerTrunkW, isa: Isa, spk: Option<&[f32]>, max_chunk: usize) -> Self {
        let c = &w.cfg;
        let n25 = w.lower.len() + w.final_blocks.len();
        let g25 = GroupCache::new(n25, c, c.left_context, max_chunk);
        let g12 = if !w.mid.is_empty() {
            Some(GroupCache::new(
                w.mid.len(),
                c,
                c.left_context / 2,
                max_chunk.div_ceil(2),
            ))
        } else {
            None
        };
        let mut spk_gamma = Vec::new();
        let mut spk_beta = Vec::new();
        if let (Some(film), Some(s)) = (&w.spk_film, spk) {
            let mut gb = vec![0.0f32; 2 * c.d_model];
            let mut q = QuantScratch::default();
            q.run_linear(isa, film, s, 1, &mut gb);
            spk_gamma = gb[..c.d_model].to_vec();
            spk_beta = gb[c.d_model..].to_vec();
        }
        let rope_inv_freq = build_rope_inv_freq(c.head_dim());
        Self {
            g25,
            g12,
            spk_gamma,
            spk_beta,
            rope_inv_freq,
        }
    }
}

fn apply_rope_vec(v: &mut [f32], cos: &[f32], sin: &[f32]) {
    let half = cos.len();
    for f in 0..half {
        let x1 = v[2 * f];
        let x2 = v[2 * f + 1];
        v[2 * f] = x1 * cos[f] - x2 * sin[f];
        v[2 * f + 1] = x1 * sin[f] + x2 * cos[f];
    }
}

fn rms_norm_scale(v: &mut [f32], scale: &[f32]) {
    let mean_sq = v.iter().map(|&x| x * x).sum::<f32>() / (v.len() as f32);
    let inv = 1.0 / (mean_sq + 1e-6).sqrt();
    for (x, &s) in v.iter_mut().zip(scale) {
        *x = *x * inv * s;
    }
}

#[allow(clippy::too_many_arguments)]
fn run_block_streaming(
    isa: Isa,
    c: &ConformerArch,
    b: &ConformerBlockW,
    li: usize,
    cache: &mut GroupCache,
    ws: &mut ConformerWorkspace,
    rows: usize,
    rope: &[f32],
) {
    let d = c.d_model;
    let is_relu2 = c.ffn_act == "relu2";

    // FFN 1 (fused LN->quantize and SiLU/ReLU²->quantize in L1, 0-ULP exact!)
    {
        let h = grow(&mut ws.h, rows * b.ff1_w1.n());
        ws.q.run_norm_linear(
            isa,
            &b.ff1_w1,
            &ws.x[..rows * d],
            b.ff1_norm.g.as_deref(),
            b.ff1_norm.b.as_deref(),
            rows,
            h,
        );
        let y = grow(&mut ws.y, rows * d);
        if is_relu2 {
            ws.q.run_relu2_linear(isa, &b.ff1_w2, h, rows, y);
        } else {
            ws.q.run_silu_linear(isa, &b.ff1_w2, h, rows, y);
        }
    }

    // Chunked RoPE GQA Attention (KT_TILE = 8 tiled keys)
    {
        let qkv_dim = b.qkv.n();
        let qkv = grow(&mut ws.h, rows * qkv_dim);
        ws.q.run_add_norm_linear(
            isa,
            &b.qkv,
            &mut ws.x[..rows * d],
            &ws.y[..rows * d],
            0.5,
            b.att_norm.g.as_deref(),
            b.att_norm.b.as_deref(),
            rows,
            qkv,
        );

        let nh = c.n_heads;
        let kvh = c.effective_kv_heads();
        let dh = c.head_dim();
        let half = dh / 2;
        let q_dim = nh * dh;
        let kv_dim = kvh * dh;
        let rep = nh / kvh;
        let inv_sqrt_dh = 1.0 / (dh as f32).sqrt();

        let cap = cache.ring_cap;
        let v_base = li * cap * kv_dim;
        for r in 0..rows {
            let slot = (cache.pos + r) % cap;
            let tile = slot / KT_TILE;
            let lane = slot % KT_TILE;
            let row_qkv = &mut qkv[r * qkv_dim..(r + 1) * qkv_dim];
            let cos = &rope[r * dh..r * dh + half];
            let sin = &rope[r * dh + half..(r + 1) * dh];
            for h in 0..nh {
                let qh = &mut row_qkv[h * dh..(h + 1) * dh];
                if let Some(qs) = &b.q_scale {
                    rms_norm_scale(qh, &qs[h * dh..(h + 1) * dh]);
                }
                apply_rope_vec(qh, cos, sin);
            }
            for kh in 0..kvh {
                let kh_slice = &mut row_qkv[q_dim + kh * dh..q_dim + (kh + 1) * dh];
                if let Some(ks) = &b.k_scale {
                    rms_norm_scale(kh_slice, &ks[kh * dh..(kh + 1) * dh]);
                }
                apply_rope_vec(kh_slice, cos, sin);
                let toff = cache.kt_tile_offset(li, kh, tile);
                for (e, &kv) in kh_slice.iter().enumerate() {
                    cache.kt_ring[toff + e * KT_TILE + lane] = kv;
                }
            }
            cache.v_ring[v_base + slot * kv_dim..v_base + (slot + 1) * kv_dim]
                .copy_from_slice(&row_qkv[q_dim + kv_dim..q_dim + 2 * kv_dim]);
        }

        let past = cache.kv_len.min(cache.left);
        let nk = past + rows;
        let k_start = cache.pos - past;
        let att_out = grow(&mut ws.h2, rows * d);
        att_out.fill(0.0);
        let scores = grow(&mut ws.scores, nk);

        let v_layer = &cache.v_ring[v_base..v_base + cap * kv_dim];
        let slot0 = k_start % cap;
        for r in 0..rows {
            let row_q = &qkv[r * qkv_dim..r * qkv_dim + q_dim];
            let out_r = &mut att_out[r * d..(r + 1) * d];
            for h in 0..nh {
                let kh = h / rep;
                let qh = &row_q[h * dh..(h + 1) * dh];
                let mut mx = f32::NEG_INFINITY;
                let mut ki = 0usize;
                let mut slot = slot0;
                while ki < nk {
                    let tile = slot / KT_TILE;
                    let lane = slot % KT_TILE;
                    let toff = cache.kt_tile_offset(li, kh, tile);
                    if lane == 0 && ki + KT_TILE <= nk {
                        let mut s8 = [0.0f32; KT_TILE];
                        attention_scores_tile8(
                            isa,
                            qh,
                            &cache.kt_ring[toff..toff + dh * KT_TILE],
                            inv_sqrt_dh,
                            &mut s8,
                        );
                        for l in 0..KT_TILE {
                            scores[ki + l] = s8[l];
                            if s8[l] > mx {
                                mx = s8[l];
                            }
                        }
                        ki += KT_TILE;
                        slot += KT_TILE;
                        if slot == cap {
                            slot = 0;
                        }
                    } else {
                        let mut acc = 0.0f32;
                        for (e, &qv) in qh.iter().enumerate() {
                            acc = qv.mul_add(cache.kt_ring[toff + e * KT_TILE + lane], acc);
                        }
                        let s = acc * inv_sqrt_dh;
                        scores[ki] = s;
                        if s > mx {
                            mx = s;
                        }
                        ki += 1;
                        slot += 1;
                        if slot == cap {
                            slot = 0;
                        }
                    }
                }
                let sum_e = softmax_exp_inplace(isa, &mut scores[..nk], mx);
                let inv_sum = 1.0 / sum_e.max(1e-12);
                let oh = &mut out_r[h * dh..(h + 1) * dh];
                attention_weighted_sum(
                    isa,
                    &scores[..nk],
                    inv_sum,
                    v_layer,
                    k_start,
                    cap,
                    kv_dim,
                    kh * dh,
                    oh,
                );
            }
        }
        let y = grow(&mut ws.y, rows * d);
        ws.q.run_linear(isa, &b.att_out, att_out, rows, y);
    }

    // Causal Convolution Module (fused add+LN->quantize and LN+SiLU->quantize in L1!)
    {
        let p1 = grow(&mut ws.h, rows * 2 * d);
        ws.q.run_add_norm_linear(
            isa,
            &b.pw1,
            &mut ws.x[..rows * d],
            &ws.y[..rows * d],
            1.0,
            b.conv_norm.g.as_deref(),
            b.conv_norm.b.as_deref(),
            rows,
            p1,
        );
        let g = grow(&mut ws.h2, rows * d);
        glu(isa, p1, d, g);

        let km1 = b.dw.k - 1;
        let hist = &mut cache.conv_hist[li * km1 * d..(li + 1) * km1 * d];
        let dw_out = grow(&mut ws.ln, rows * d);
        for i in 0..rows {
            let o = &mut dw_out[i * d..(i + 1) * d];
            depthwise_conv_frame(isa, o, &b.dw.b, hist, g, &b.dw.w, i, b.dw.k, d);
        }
        if rows >= km1 {
            hist.copy_from_slice(&g[(rows - km1) * d..rows * d]);
        } else if rows > 0 {
            hist.copy_within(rows * d..km1 * d, 0);
            hist[(km1 - rows) * d..km1 * d].copy_from_slice(g);
        }
        let y2 = grow(&mut ws.y, rows * d);
        ws.q.run_norm_silu_linear(
            isa,
            &b.pw2,
            dw_out,
            b.dnorm.g.as_deref(),
            b.dnorm.b.as_deref(),
            rows,
            y2,
        );
    }

    // FFN 2 (fused add+LN->quantize and SiLU/ReLU²->quantize in L1!)
    {
        let h = grow(&mut ws.h, rows * b.ff2_w1.n());
        ws.q.run_add_norm_linear(
            isa,
            &b.ff2_w1,
            &mut ws.x[..rows * d],
            &ws.y[..rows * d],
            1.0,
            b.ff2_norm.g.as_deref(),
            b.ff2_norm.b.as_deref(),
            rows,
            h,
        );
        let y = grow(&mut ws.y, rows * d);
        if is_relu2 {
            ws.q.run_relu2_linear(isa, &b.ff2_w2, h, rows, y);
        } else {
            ws.q.run_silu_linear(isa, &b.ff2_w2, h, rows, y);
        }
        add_scaled(isa, &mut ws.x[..rows * d], y, 0.5);
    }
}

/// Execute one chunk (`rows` frames) through a Dense or Multirate Conformer trunk, updating `state`.
pub fn run_trunk_chunk(
    isa: Isa,
    w: &ConformerTrunkW,
    state: &mut TrunkState,
    ws: &mut ConformerWorkspace,
    input: &[f32],
    rows: usize,
    out: &mut [f32],
) {
    let c = &w.cfg;
    let d = c.d_model;
    assert_eq!(input.len(), rows * d);
    assert_eq!(out.len(), rows * d);

    let x = grow(&mut ws.x, rows * d);
    x.copy_from_slice(input);
    if !state.spk_gamma.is_empty() {
        for r in 0..rows {
            let xr = &mut x[r * d..(r + 1) * d];
            for (i, v) in xr.iter_mut().enumerate().take(d) {
                *v = *v * (1.0 + state.spk_gamma[i]) + state.spk_beta[i];
            }
        }
    }

    let mut rope25 = std::mem::take(&mut ws.rope25);
    build_rope_table_with_inv_freq(state.g25.pos, rows, &state.rope_inv_freq, &mut rope25);

    for (li, blk) in w.lower.iter().enumerate() {
        run_block_streaming(isa, c, blk, li, &mut state.g25, ws, rows, &rope25);
    }

    if let (Some(pair), Some(restore), Some(g12)) = (&w.pair, &w.restore, &mut state.g12) {
        let skip = grow(&mut ws.skip, rows * d);
        skip.copy_from_slice(&ws.x[..rows * d]);

        let mrows = rows.div_ceil(2);
        let pin = grow(&mut ws.pair_in, mrows * 2 * d);
        pin.fill(0.0);
        pin[..rows * d].copy_from_slice(&ws.x[..rows * d]);

        let xm = grow(&mut ws.x, mrows.max(rows) * d);
        ws.q.run_linear(isa, pair, pin, mrows, &mut xm[..mrows * d]);

        let mut rope12 = std::mem::take(&mut ws.rope12);
        build_rope_table_with_inv_freq(g12.pos, mrows, &state.rope_inv_freq, &mut rope12);
        for (li, blk) in w.mid.iter().enumerate() {
            run_block_streaming(isa, c, blk, li, g12, ws, mrows, &rope12);
        }
        g12.pos += mrows;
        g12.kv_len = (g12.kv_len + mrows).min(g12.left);
        ws.rope12 = rope12;

        let rest = grow(&mut ws.y, mrows * 2 * d);
        ws.q.run_linear(isa, restore, &ws.x[..mrows * d], mrows, rest);
        let x25 = grow(&mut ws.x, rows * d);
        for i in 0..rows * d {
            x25[i] = rest[i] + ws.skip[i];
        }
        let lower_n = w.lower.len();
        for (idx, blk) in w.final_blocks.iter().enumerate() {
            run_block_streaming(
                isa,
                c,
                blk,
                lower_n + idx,
                &mut state.g25,
                ws,
                rows,
                &rope25,
            );
        }
    }

    state.g25.pos += rows;
    state.g25.kv_len = (state.g25.kv_len + rows).min(state.g25.left);
    ws.rope25 = rope25;

    apply_norm(isa, &w.final_norm, &ws.x[..rows * d], d, out);
}

/// Convenience helper for full-utterance non-chunked trunk pass.
pub fn run_trunk_full(
    isa: Isa,
    w: &ConformerTrunkW,
    ws: &mut ConformerWorkspace,
    input: &[f32],
    rows: usize,
    spk: Option<&[f32]>,
    out: &mut [f32],
) {
    let mut state = TrunkState::new(w, isa, spk, rows.max(1));
    run_trunk_chunk(isa, w, &mut state, ws, input, rows, out);
}
