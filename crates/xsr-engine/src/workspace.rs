//! Reusable zero-allocation streaming workspace for `XsrStream`.
//!
//! All temporary buffers grow on demand and are reused across chunks, giving **0 heap allocations**
//! in steady-state streaming synthesis (matching JSR's `EncWorkspace` zero-alloc discipline).

use crate::conformer::ConformerWorkspace;

/// Zero-allocation scratch buffers for `run_bidir_clause_enc` (reused across clauses).
#[derive(Debug, Default)]
pub struct BidirClauseScratch {
    pub x: Vec<f32>,
    pub xn: Vec<f32>,
    pub qkv: Vec<f32>,
    pub ctx: Vec<f32>,
    pub ao: Vec<f32>,
    pub ff_h: Vec<f32>,
    pub ff_o: Vec<f32>,
    pub scores: Vec<f32>,
    pub delta: Vec<f32>,
}

/// Zero-allocation scratch buffers for `run_flow_block_stream` (reused across Euler steps).
#[derive(Debug, Default)]
pub struct FlowBlockScratch {
    pub dw_out: Vec<f32>,
    pub ln_out: Vec<f32>,
    pub h_out: Vec<f32>,
    pub y_out: Vec<f32>,
}

/// Zero-allocation scratch buffers for `clause_plan_flow` and `dur_flow` inside `encode_text_chunk`.
#[derive(Debug, Default)]
pub struct TextFlowScratch {
    pub cond_h: Vec<f32>,
    pub state: Vec<f32>,
    pub f_in: Vec<f32>,
    pub h: Vec<f32>,
    pub ln: Vec<f32>,
    pub vel: Vec<f32>,
    pub film_gb: Vec<f32>,
}

#[derive(Debug, Default)]
pub struct StreamWorkspace {
    pub conf: ConformerWorkspace,
    pub col: Vec<f32>,
    pub bidir: BidirClauseScratch,
    pub flow_blk: FlowBlockScratch,
    pub txt_flow: TextFlowScratch,

    // Text encoder & duration predictor scratch
    pub txt_emb: Vec<f32>,
    pub txt_h: Vec<f32>,
    pub dur_b1: Vec<f32>,
    pub dur_b2: Vec<f32>,
    pub log_dur: Vec<f32>,
    pub phone_durations: Vec<usize>,
    pub exp100: Vec<f32>,
    pub x25_new: Vec<f32>,

    // Prosody & decoder chunk scratch
    pub pros_a: Vec<f32>,
    pub pros_b: Vec<f32>,
    pub pros12: Vec<f32>,
    pub pros_emb: Vec<f32>,
    pub dec_in: Vec<f32>,
    pub dec_out: Vec<f32>,

    // Upsampling stem & PostNet scratch
    pub up1: Vec<f32>,
    pub up1_dw: Vec<f32>,
    pub up1_n: Vec<f32>,
    pub up2: Vec<f32>,
    pub up2_dw: Vec<f32>,
    pub up2_n: Vec<f32>,
    pub mel_norm: Vec<f32>,
    pub mel_raw: Vec<f32>,
    pub post_a: Vec<f32>,
    pub post_b: Vec<f32>,

    // FlowMelRefiner scratch (zero alloc per chunk)
    pub flow_cond: Vec<f32>,
    pub flow_in: Vec<f32>,
    pub flow_x: Vec<f32>,
    pub flow_dw: Vec<f32>,
    pub flow_ln: Vec<f32>,
    pub flow_film: Vec<f32>,
    pub flow_h: Vec<f32>,
    pub flow_y: Vec<f32>,
    pub flow_vel: Vec<f32>,
    pub acoustic_film: Vec<f32>,

    // Vocos, HNS & Post-Processor scratch
    pub voc_in: Vec<f32>,
    pub exc_batch: Vec<f32>,
    pub exc_feat: Vec<f32>,
    pub exc_proj: Vec<f32>,
    pub vx_raw: Vec<f32>,
    pub vx: Vec<f32>,
    pub vx_next: Vec<f32>,
    pub v_dw: Vec<f32>,
    pub v_ln: Vec<f32>,
    pub v_h: Vec<f32>,
    pub v_y: Vec<f32>,
    pub v_fin: Vec<f32>,
    pub spec: Vec<f32>,
    pub v4_glottal_mod: Vec<f32>,
    pub v4_burst_params: Vec<f32>,
    pub v4_noise_mod_tmp: Vec<f32>,
    pub v4_burst_tmp: Vec<f32>,
    pub v4_g_sm_tmp: Vec<f32>,
    pub v5_source_ctrl: Vec<f32>,
    pub v6_sub_env_params: Vec<f32>,
    pub v6_harm_tmp: Vec<f32>,
    pub v6_c1_tmp: Vec<f32>,
    pub v6_s1_tmp: Vec<f32>,
    pub v6_noise_hf_tmp: Vec<f32>,
    pub pcm_f32: Vec<f32>,
    pub post_f32: Vec<f32>,
}

#[inline]
pub fn grow_f32(v: &mut Vec<f32>, n: usize) -> &mut [f32] {
    if v.len() < n {
        v.resize(n, 0.0);
    }
    &mut v[..n]
}
