//! High-level `XsrEngine` & dual-streaming `XsrStream` executing the complete reverse-JSR
//! TTS flow in pure Rust with:
//! - Incremental LLM text-in (`push_text` / `finish_text`) via causal `TextEncoder` + `DurationPred`
//! - Adaptive Chunk Schedule (`[4, 8, 16]` = 160 ms -> 320 ms -> 640 ms) for low TTFA + peak RT
//! - Zero-alloc steady-state `StreamWorkspace` (0 heap allocations per audio chunk)
//! - `KT_TILE = 8` tiled KV attention + 0-ULP per-row centered INT8 GEMM + portable 512-pt IRFFT OLA.

use std::collections::VecDeque;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use serde::{Deserialize, Serialize};
use xsr_audio::portable_math::{exp_portable, sin_cos_portable, tanh_portable};
use xsr_audio::{
    energy_onset_ms, BroadcastPostProcessor, CausalHarmonicSource, HilbertLogmTables,
    PortableIstft, PortableIstft512,
};
use xsr_core::XsrError;
use xsr_kernels::{
    add_scaled, apply_film_tanh, depthwise_conv_dilated_frame, depthwise_conv_rows, dot,
    layer_norm, silu_inplace, Isa, Precision, QuantScratch,
};
use xsr_text::{
    IncrementalTextBuffer, LexiconG2P, BREATH_ID, BREATH_SOFT_ID, B_COLON_ID, B_COMMA_ID,
    B_ELLIPSIS_ID, B_PARAGRAPH_ID, B_SEMI_ID, CONTRAST_ID, EMPH_ID, EOS_ID, EXCLAMATION_ID,
    LIST_ITEM_ID, PROSODY_VOCAB_SIZE, PT_DECL_ID, PT_UNK_ID, QUESTION_ID, QUOTE_CLOSE_ID,
    QUOTE_OPEN_ID, SIL_ID, SP_LONG_ID, SP_SHORT_ID, SYMBOLS, V3_VOCAB_SIZE, V4_VOCAB_SIZE,
    VOCAB_SIZE,
};

#[inline]
fn is_elastic_pause(pid: usize) -> bool {
    pid == SIL_ID || pid == SP_SHORT_ID || pid == SP_LONG_ID || pid >= VOCAB_SIZE
}

#[inline]
fn is_elastic_vowel(pid: usize) -> bool {
    SYMBOLS
        .get(pid)
        .and_then(|s| s.as_bytes().last().copied())
        .is_some_and(|b| matches!(b, b'0' | b'1' | b'2'))
}

#[inline]
fn is_zero_dur_structural(ac: &xsr_core::manifest::AcousticArch, pid: usize) -> bool {
    ((ac.v3_textplan || ac.v4_textplan) && (PT_DECL_ID..=PT_UNK_ID).contains(&pid))
        || (ac.v4_textplan && matches!(pid, QUOTE_OPEN_ID | QUOTE_CLOSE_ID | EMPH_ID | CONTRAST_ID))
}

/// v6 boundary-class ID matching Python `XsrAcousticModel::_apply_elastic_dur_scale`:
/// 0=consonant, 1=vowel, 2=comma_short, 3=sentence_long, 4=paragraph, 5=breath_sil.
#[inline]
fn elastic_class_v6(pid: usize) -> usize {
    if matches!(
        pid,
        SP_SHORT_ID | B_COMMA_ID | B_SEMI_ID | B_COLON_ID | LIST_ITEM_ID
    ) {
        2
    } else if matches!(
        pid,
        SP_LONG_ID | QUESTION_ID | EXCLAMATION_ID | B_ELLIPSIS_ID
    ) {
        3
    } else if pid == B_PARAGRAPH_ID {
        4
    } else if matches!(pid, BREATH_ID | BREATH_SOFT_ID | SIL_ID) || pid >= VOCAB_SIZE {
        5
    } else if is_elastic_vowel(pid) {
        1
    } else {
        0
    }
}

/// Minimum allowed intuitive speaking speed multiplier (`0.50` = half speed / 2× slower).
pub const MIN_SPEED: f32 = 0.50;
/// Maximum allowed intuitive speaking speed multiplier (`2.00` = double speed / 2× faster).
pub const MAX_SPEED: f32 = 2.00;

/// Convert intuitive speaking speed (`1.25` = 25% faster) to internal `dur_scale` (`1.0 / speed`).
pub fn speed_to_dur_scale(speed: f32) -> Result<f32, XsrError> {
    if !speed.is_finite() || !(MIN_SPEED..=MAX_SPEED).contains(&speed) {
        return Err(XsrError::Shape(format!(
            "speed must be within [{MIN_SPEED:.2}, {MAX_SPEED:.2}], got {speed}"
        )));
    }
    Ok(1.0 / speed)
}

/// Convert internal `dur_scale` back to intuitive speaking speed (`1.0 / dur_scale`).
#[inline]
pub fn dur_scale_to_speed(dur_scale: f32) -> f32 {
    if dur_scale.is_finite() && dur_scale > 0.0 {
        1.0 / dur_scale
    } else {
        1.0
    }
}

use crate::conformer::{run_trunk_chunk, run_trunk_full, TrunkState};
use crate::layers::{Conv1d, DwConv1d, Norm, XsrModel};
use crate::workspace::{grow_f32, BidirClauseScratch, FlowBlockScratch, StreamWorkspace};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChunkSchedule {
    /// Sequence of 25 Hz chunk sizes; last entry repeats for all remaining chunks.
    /// `0` means full-utterance offline batch.
    pub steps: Vec<usize>,
}

impl ChunkSchedule {
    /// Adaptive horizon ramp: `chunk 0 = 4` (160 ms, ultra-low TTFA), `chunk 1 = 8` (320 ms,
    /// full `4x16` mid-block AVX2 saturation), `chunk 2+ = 16` (640 ms, offline throughput & prosody).
    pub fn adaptive_default() -> Self {
        Self {
            steps: vec![4, 8, 16],
        }
    }

    pub fn fixed(chunk25: usize) -> Self {
        Self {
            steps: vec![chunk25],
        }
    }

    pub fn offline() -> Self {
        Self { steps: vec![0] }
    }

    pub fn parse(spec: &str) -> Result<Self, String> {
        let mut steps = Vec::new();
        for part in spec.split(',') {
            let v: usize = part
                .trim()
                .parse()
                .map_err(|e| format!("bad chunk schedule entry '{part}': {e}"))?;
            steps.push(v);
        }
        if steps.is_empty() {
            return Err("chunk schedule cannot be empty".into());
        }
        Ok(Self { steps })
    }

    #[inline]
    pub fn chunk_at(&self, idx: usize) -> usize {
        self.steps[idx.min(self.steps.len() - 1)]
    }

    #[inline]
    pub fn max_step(&self) -> usize {
        self.steps.iter().copied().max().unwrap_or(4).max(1)
    }

    #[inline]
    pub fn is_offline(&self) -> bool {
        self.steps.len() == 1 && self.steps[0] == 0
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WordTimestamp {
    pub word: String,
    pub start_ms: f64,
    pub end_ms: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SpeechTimestamps {
    pub text: String,
    pub sample_rate: u32,
    pub duration_ms: f64,
    pub lead_silence_ms: f64,
    pub words: Vec<WordTimestamp>,
}

#[inline]
fn round_tenth_ms(v: f64) -> f64 {
    (v * 10.0).round() / 10.0
}

/// Convert surface-word phoneme spans and per-phoneme 100 Hz durations into millisecond timestamps.
pub fn align_word_timestamps(
    text: &str,
    spans: &[xsr_text::WordPhoneSpan],
    duration_trace: &[(usize, usize)],
    sample_rate: u32,
    hop_samples: usize,
    win_samples: usize,
    pcm: &[i16],
) -> SpeechTimestamps {
    let pad_l_samples = win_samples.saturating_sub(hop_samples) / 2;
    align_word_timestamps_with_pad_l(
        text,
        spans,
        duration_trace,
        sample_rate,
        hop_samples,
        pad_l_samples,
        pcm,
    )
}

#[allow(clippy::too_many_arguments)]
fn align_word_timestamps_with_pad_l(
    text: &str,
    spans: &[xsr_text::WordPhoneSpan],
    duration_trace: &[(usize, usize)],
    sample_rate: u32,
    hop_samples: usize,
    pad_l_samples: usize,
    pcm: &[i16],
) -> SpeechTimestamps {
    let sr = f64::from(sample_rate.max(1));
    let frame_ms = (hop_samples as f64) * 1000.0 / sr;
    let pad_l_ms = (pad_l_samples as f64) * 1000.0 / sr;
    let raw_duration_ms = (pcm.len() as f64) * 1000.0 / sr;
    let duration_ms = round_tenth_ms(raw_duration_ms);

    let mut cum_frames = Vec::with_capacity(duration_trace.len() + 1);
    cum_frames.push(0usize);
    let mut acc = 0usize;
    for &(_, d) in duration_trace {
        acc += d;
        cum_frames.push(acc);
    }
    let max_idx = duration_trace.len();

    let mut words = Vec::with_capacity(spans.len());
    let mut idx = 0usize;
    let mut prev_end_ms = 0.0f64;
    while idx < spans.len() {
        let p0 = spans[idx].phone_start.min(max_idx);
        let p1 = spans[idx].phone_end.min(max_idx).max(p0);
        let mut grp_end = idx + 1;
        while grp_end < spans.len()
            && spans[grp_end].phone_start == spans[idx].phone_start
            && spans[grp_end].phone_end == spans[idx].phone_end
        {
            grp_end += 1;
        }
        let grp_start_ms =
            (pad_l_ms + (cum_frames[p0] as f64) * frame_ms).clamp(prev_end_ms, raw_duration_ms);
        let grp_end_ms =
            (pad_l_ms + (cum_frames[p1] as f64) * frame_ms).clamp(grp_start_ms, raw_duration_ms);

        let grp_len = grp_end - idx;
        if grp_len == 1 {
            let start_ms = round_tenth_ms(grp_start_ms).min(duration_ms);
            let end_ms = round_tenth_ms(grp_end_ms).clamp(start_ms, duration_ms);
            words.push(WordTimestamp {
                word: spans[idx].word.clone(),
                start_ms,
                end_ms,
            });
            prev_end_ms = grp_end_ms;
        } else {
            let weights: Vec<f64> = spans[idx..grp_end]
                .iter()
                .map(|s| s.word.chars().count().max(1) as f64)
                .collect();
            let total_w: f64 = weights.iter().sum();
            let span_ms = (grp_end_ms - grp_start_ms).max(0.0);
            let mut cur_w = 0.0f64;
            for (offset, sp) in spans[idx..grp_end].iter().enumerate() {
                let next_w = cur_w + weights[offset];
                let s_raw = grp_start_ms + span_ms * (cur_w / total_w);
                let e_raw = if offset + 1 == grp_len {
                    grp_end_ms
                } else {
                    grp_start_ms + span_ms * (next_w / total_w)
                };
                let start_ms =
                    round_tenth_ms(s_raw).clamp(round_tenth_ms(prev_end_ms), duration_ms);
                let end_ms = round_tenth_ms(e_raw).clamp(start_ms, duration_ms);
                words.push(WordTimestamp {
                    word: sp.word.clone(),
                    start_ms,
                    end_ms,
                });
                cur_w = next_w;
            }
            prev_end_ms = grp_end_ms;
        }
        idx = grp_end;
    }

    let lead_silence_ms = energy_onset_ms(pcm, sample_rate)
        .map(round_tenth_ms)
        .unwrap_or_else(|| words.first().map_or(0.0, |w| w.start_ms));

    SpeechTimestamps {
        text: text.to_string(),
        sample_rate,
        duration_ms,
        lead_silence_ms,
        words,
    }
}

#[derive(Debug, Clone, Default)]
pub struct SynthTimings {
    pub text_ms: f64,
    pub acoustic_ms: f64,
    pub vocos_ms: f64,
    pub istft_ms: f64,
    pub total_ms: f64,
    pub ttfa_ms: f64,
    pub audio_s: f64,
    pub rtf_speed: f64,
}

#[derive(Debug, Clone)]
pub struct SynthOutput {
    pub pcm: Vec<i16>,
    pub mel_raw: Vec<f32>,
    pub n_mel_frames: usize,
    pub timings: SynthTimings,
}

#[derive(Debug, Clone)]
pub struct ChunkOutput {
    pub chunk_idx: usize,
    pub chunk_frames_25: usize,
    pub pcm: Vec<i16>,
    pub mel_raw: Vec<f32>,
    pub acoustic_ms: f64,
    pub vocos_ms: f64,
    pub istft_ms: f64,
}

#[derive(Debug, Clone)]
pub struct XsrEngine {
    pub model: Arc<XsrModel>,
    pub g2p: Arc<LexiconG2P>,
    pub isa: Isa,
    pub precision: Precision,
}

fn apply_norm(isa: Isa, nm: &Norm, x: &[f32], d: usize, out: &mut [f32]) {
    layer_norm(isa, x, d, nm.g.as_deref(), nm.b.as_deref(), out);
}

fn run_conv1d_centered(
    isa: Isa,
    conv: &Conv1d,
    x: &[f32],
    rows: usize,
    col: &mut Vec<f32>,
    out: &mut [f32],
    q: &mut QuantScratch,
) {
    let pad = conv.k / 2;
    let k_in = conv.c_in * conv.k;
    let col_s = grow_f32(col, rows * k_in);
    col_s.fill(0.0);
    for t in 0..rows {
        let dst = &mut col_s[t * k_in..(t + 1) * k_in];
        for tap in 0..conv.k {
            let src_t = t as isize + tap as isize - pad as isize;
            if src_t >= 0 && (src_t as usize) < rows {
                let src = &x[src_t as usize * conv.c_in..(src_t as usize + 1) * conv.c_in];
                for c in 0..conv.c_in {
                    dst[c * conv.k + tap] = src[c];
                }
            }
        }
    }
    q.run_linear(isa, &conv.lin, col_s, rows, out);
}

#[allow(clippy::too_many_arguments)]
fn run_conv1d_causal_stream(
    isa: Isa,
    conv: &Conv1d,
    x: &[f32],
    rows: usize,
    hist: &mut [f32],
    col: &mut Vec<f32>,
    out: &mut [f32],
    q: &mut QuantScratch,
) {
    let km1 = conv.k - 1;
    let k = conv.k;
    let c_in = conv.c_in;
    let k_in = c_in * k;
    let col_s = grow_f32(col, rows * k_in);
    if k <= 8 {
        let mut srcs: [&[f32]; 8] = [&[]; 8];
        for t in 0..rows {
            let dst = &mut col_s[t * k_in..(t + 1) * k_in];
            for (tap, slot) in srcs.iter_mut().enumerate().take(k) {
                *slot = if t + tap < km1 {
                    let hi = t + tap;
                    &hist[hi * c_in..(hi + 1) * c_in]
                } else {
                    let ci = t + tap - km1;
                    &x[ci * c_in..(ci + 1) * c_in]
                };
            }
            for c in 0..c_in {
                let d_base = c * k;
                for (tap, src) in srcs.iter().enumerate().take(k) {
                    dst[d_base + tap] = src[c];
                }
            }
        }
    } else {
        for t in 0..rows {
            let dst = &mut col_s[t * k_in..(t + 1) * k_in];
            for tap in 0..k {
                let src = if t + tap < km1 {
                    let hi = t + tap;
                    &hist[hi * c_in..(hi + 1) * c_in]
                } else {
                    let ci = t + tap - km1;
                    &x[ci * c_in..(ci + 1) * c_in]
                };
                for c in 0..c_in {
                    dst[c * k + tap] = src[c];
                }
            }
        }
    }
    q.run_linear(isa, &conv.lin, col_s, rows, out);
    if rows >= km1 {
        hist.copy_from_slice(&x[(rows - km1) * conv.c_in..rows * conv.c_in]);
    } else if rows > 0 {
        hist.copy_within(rows * conv.c_in..km1 * conv.c_in, 0);
        hist[(km1 - rows) * conv.c_in..km1 * conv.c_in].copy_from_slice(x);
    }
}

fn run_dw_causal_stream(
    isa: Isa,
    dw: &DwConv1d,
    x: &[f32],
    rows: usize,
    hist: &mut [f32],
    out: &mut [f32],
) {
    let km1 = dw.k - 1;
    depthwise_conv_rows(isa, out, &dw.b, hist, x, &dw.w, rows, dw.k, dw.d);
    if rows >= km1 {
        hist.copy_from_slice(&x[(rows - km1) * dw.d..rows * dw.d]);
    } else if rows > 0 {
        hist.copy_within(rows * dw.d..km1 * dw.d, 0);
        hist[(km1 - rows) * dw.d..km1 * dw.d].copy_from_slice(x);
    }
}

fn run_dw_dilated_causal_stream(
    isa: Isa,
    dw: &DwConv1d,
    dilation: usize,
    x: &[f32],
    rows: usize,
    hist: &mut [f32],
    out: &mut [f32],
) {
    if dilation <= 1 {
        run_dw_causal_stream(isa, dw, x, rows, hist, out);
        return;
    }
    let d = dw.d;
    let k = dw.k;
    let hist_len = (k - 1) * dilation;
    for i in 0..rows {
        depthwise_conv_dilated_frame(
            isa,
            &mut out[i * d..(i + 1) * d],
            &dw.b,
            hist,
            x,
            &dw.w,
            i,
            k,
            dilation,
            d,
        );
    }
    if rows >= hist_len {
        hist.copy_from_slice(&x[(rows - hist_len) * d..rows * d]);
    } else if rows > 0 {
        hist.copy_within(rows * d..hist_len * d, 0);
        hist[(hist_len - rows) * d..hist_len * d].copy_from_slice(x);
    }
}

/// Chunk-local bounded lookahead dilated depthwise Conv1d (used by v6 `FlowMelRefiner` block 0
/// with `refiner_lookahead=1` -> `pad_l = (k-1)*dilation - lookahead`, `pad_r = lookahead`,
/// padding right edge of the current chunk with 0 = 0 ms extra cross-chunk TTFA!).
#[allow(clippy::too_many_arguments)]
fn run_dw_dilated_lookahead_stream(
    isa: Isa,
    dw: &DwConv1d,
    dilation: usize,
    lookahead: usize,
    x: &[f32],
    rows: usize,
    hist: &mut [f32],
    out: &mut [f32],
) {
    if lookahead == 0 {
        run_dw_dilated_causal_stream(isa, dw, dilation, x, rows, hist, out);
        return;
    }
    let d = dw.d;
    let k = dw.k;
    let total_pad = (k - 1) * dilation;
    let la = lookahead.min(total_pad);
    let pad_l = total_pad - la;
    assert_eq!(hist.len(), pad_l * d);
    xsr_kernels::depthwise_conv_dilated_lookahead_rows(
        isa, out, &dw.b, hist, x, &dw.w, rows, k, dilation, la, d,
    );
    if pad_l > 0 {
        if rows >= pad_l {
            hist.copy_from_slice(&x[(rows - pad_l) * d..rows * d]);
        } else if rows > 0 {
            hist.copy_within(rows * d..pad_l * d, 0);
            hist[(pad_l - rows) * d..pad_l * d].copy_from_slice(x);
        }
    }
}

fn run_bidir_clause_enc(
    isa: Isa,
    enc: &crate::layers::BidirClauseEncW,
    h_txt: &mut [f32],
    u: usize,
    ws: &mut BidirClauseScratch,
    q: &mut QuantScratch,
) {
    if u == 0 {
        return;
    }
    let d_in = h_txt.len() / u;
    let dm = enc.d_mid;
    let nh = enc.n_heads;
    let hd = dm / nh;
    let scale = 1.0f32 / (hd as f32).sqrt();

    let x = grow_f32(&mut ws.x, u * dm);
    q.run_linear(isa, &enc.in_proj, h_txt, u, x);
    let xn = grow_f32(&mut ws.xn, u * dm);
    let qkv = grow_f32(&mut ws.qkv, u * 3 * dm);
    let ctx = grow_f32(&mut ws.ctx, u * dm);
    let ao = grow_f32(&mut ws.ao, u * dm);
    let ff_h = grow_f32(&mut ws.ff_h, u * 2 * dm);
    let ff_o = grow_f32(&mut ws.ff_o, u * dm);
    let scores = grow_f32(&mut ws.scores, u);

    for blk in &enc.blocks {
        apply_norm(isa, &blk.ln1, x, dm, xn);
        q.run_linear(isa, &blk.attn_in_proj, xn, u, qkv);
        ctx.fill(0.0);
        for h in 0..nh {
            let h_off = h * hd;
            for i in 0..u {
                let qi = &qkv[i * 3 * dm + h_off..i * 3 * dm + h_off + hd];
                let mut max_s = f32::NEG_INFINITY;
                for j in 0..u {
                    let kj = &qkv[j * 3 * dm + dm + h_off..j * 3 * dm + dm + h_off + hd];
                    let s = dot(isa, qi, kj) * scale;
                    scores[j] = s;
                    if s > max_s {
                        max_s = s;
                    }
                }
                let mut sum_e = 0.0f32;
                for s in &mut scores[..u] {
                    let e = exp_portable(*s - max_s);
                    *s = e;
                    sum_e += e;
                }
                let inv_sum = 1.0 / sum_e.max(1e-12);
                let dst = &mut ctx[i * dm + h_off..i * dm + h_off + hd];
                for j in 0..u {
                    let w = scores[j] * inv_sum;
                    let vj = &qkv[j * 3 * dm + 2 * dm + h_off..j * 3 * dm + 2 * dm + h_off + hd];
                    add_scaled(isa, dst, vj, w);
                }
            }
        }
        q.run_linear(isa, &blk.attn_out_proj, ctx, u, ao);
        add_scaled(isa, x, ao, 1.0);

        apply_norm(isa, &blk.ln2, x, dm, xn);
        q.run_linear(isa, &blk.ff1, xn, u, ff_h);
        silu_inplace(isa, ff_h);
        q.run_linear(isa, &blk.ff2, ff_h, u, ff_o);
        add_scaled(isa, x, ff_o, 1.0);
    }

    apply_norm(isa, &enc.out_norm, x, dm, xn);
    let delta = grow_f32(&mut ws.delta, u * d_in);
    q.run_linear(isa, &enc.out_proj, xn, u, delta);
    add_scaled(isa, h_txt, delta, 1.0);
}

#[inline]
fn run_v4_burst_frame_min(
    bp19: &[f32],
    noise_raw_hop: &[f32],
    g_sil: f32,
    hop: usize,
    sr: u32,
    min_gate: f32,
    out_burst: &mut [f32],
) {
    let b_gate = (1.0 / (1.0 + exp_portable(-bp19[0]))) * g_sil;
    if b_gate < min_gate {
        out_burst.fill(0.0);
        return;
    }
    let b_off = (1.0 / (1.0 + exp_portable(-bp19[1]))) * (hop.saturating_sub(24) as f32);
    let b_dec = ((1.0 + 7.0 / (1.0 + exp_portable(-bp19[2]))) * (sr as f32 / 1000.0)).max(24.0);
    let inv_dec = 1.0 / b_dec;
    let mut fir = [0.0f32; 16];
    for i in 0..16 {
        fir[i] = tanh_portable(bp19[3 + i]) * 0.15;
    }
    #[allow(clippy::needless_range_loop)]
    // index also used for offset math / parallel slices; iterator form is less clear
    for n in 0..hop {
        let mut shaped = 0.0f32;
        #[allow(clippy::needless_range_loop)]
        // index also used for offset math / parallel slices; iterator form is less clear
        for tap in 0..16 {
            // Matches F.pad(exc_noise_raw, (15, 0)).unfold(-1, 16, 1): index (n + tap - 15)
            let idx = n + tap;
            if idx >= 15 {
                shaped += noise_raw_hop[idx - 15] * fir[tap];
            }
        }
        let dt_s = (n as f32) - b_off;
        let onset = 1.0 / (1.0 + exp_portable(-dt_s * 0.5));
        let decay = if dt_s > 0.0 {
            exp_portable(-dt_s * inv_dec)
        } else {
            1.0
        };
        out_burst[n] = b_gate * onset * decay * shaped;
    }
}

#[inline]
fn run_v4_burst_frame(
    bp19: &[f32],
    noise_raw_hop: &[f32],
    g_sil: f32,
    hop: usize,
    sr: u32,
    out_burst: &mut [f32],
) {
    run_v4_burst_frame_min(bp19, noise_raw_hop, g_sil, hop, sr, 0.01, out_burst);
}

#[inline]
fn run_v6_burst_frame(
    bp19: &[f32],
    noise_raw_hop: &[f32],
    g_sil: f32,
    hop: usize,
    sr: u32,
    out_burst: &mut [f32],
) {
    let raw_g = 1.0 / (1.0 + exp_portable(-bp19[0]));
    let b_gate = ((raw_g - 0.05).max(0.0) * (1.0 / 0.95)) * g_sil;
    if b_gate <= 0.0 {
        out_burst.fill(0.0);
        return;
    }
    let b_off = (1.0 / (1.0 + exp_portable(-bp19[1]))) * (hop.saturating_sub(24) as f32);
    let b_dec = ((1.0 + 7.0 / (1.0 + exp_portable(-bp19[2]))) * (sr as f32 / 1000.0)).max(24.0);
    let inv_dec = 1.0 / b_dec;
    let mut fir = [0.0f32; 16];
    for i in 0..16 {
        fir[i] = tanh_portable(bp19[3 + i]) * 0.15;
    }
    #[allow(clippy::needless_range_loop)]
    for n in 0..hop {
        let mut shaped = 0.0f32;
        #[allow(clippy::needless_range_loop)]
        for tap in 0..16 {
            let idx = n + tap;
            if idx >= 15 {
                shaped += noise_raw_hop[idx - 15] * fir[tap];
            }
        }
        let dt_s = (n as f32) - b_off;
        let onset = 1.0 / (1.0 + exp_portable(-dt_s * 0.5));
        let decay = if dt_s > 0.0 {
            exp_portable(-dt_s * inv_dec)
        } else {
            1.0
        };
        out_burst[n] = b_gate * onset * decay * shaped;
    }
}

fn next_flow_gaussian(rng: &mut u32) -> f32 {
    const INV_SQRT2: f32 = std::f32::consts::FRAC_1_SQRT_2;
    let mut sum = 0.0f32;
    for _ in 0..6 {
        let mut x = *rng;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        *rng = x;
        sum += (x as i32 as f32) * (1.0 / 2_147_483_648.0);
    }
    sum * INV_SQRT2
}

#[allow(clippy::too_many_arguments)]
fn run_flow_block_stream(
    isa: Isa,
    blk: &crate::layers::FlowBlockW,
    x: &mut [f32],
    rows: usize,
    hist: &mut [f32],
    ws: &mut FlowBlockScratch,
    q: &mut QuantScratch,
) {
    let df = blk.dw.d;
    let dw_out = grow_f32(&mut ws.dw_out, rows * df);
    let h_out = grow_f32(&mut ws.h_out, rows * 2 * df);
    let y_out = grow_f32(&mut ws.y_out, rows * df);
    run_dw_causal_stream(isa, &blk.dw, x, rows, hist, dw_out);
    q.run_norm_linear(
        isa,
        &blk.pw1,
        dw_out,
        blk.norm.g.as_deref(),
        blk.norm.b.as_deref(),
        rows,
        h_out,
    );
    q.run_silu_linear(isa, &blk.pw2, h_out, rows, y_out);
    add_scaled(isa, x, y_out, 1.0);
}

/// Dual-streaming synthesis state (`push_text` -> incremental TextEnc/Dur/LR -> zero-alloc
/// adaptive-chunk AcousticDecoder -> CausalUpStem -> PostNet -> XsrVocos -> PortableIstft512).
/// Per-frame source parameters queued from HNS excitation to v6 synthesis:
/// `(f0_hz, vuv_t, ap4, ar_z, g_sil)`.
type V6FrameParams = (f32, f32, [f32; 4], [f32; 2], f32);

pub struct XsrStream {
    engine: XsrEngine,
    speaker: usize,
    dur_scale: f32,
    dur_err_carry: f32,
    max_lead_sil_frames: usize,
    seen_speech_phone: bool,
    schedule: ChunkSchedule,
    chunk_idx: usize,
    text_chunk: usize,
    prosody_temp: f32,
    flow_rng_plan: u32,
    flow_rng_dur: u32,
    flow_rng_pros: u32,
    flow_rng_mel: u32,
    flow_rng_breath: u32,

    // Incremental text & length-regulator state
    text_buf: IncrementalTextBuffer,
    first_commit_at: Option<Instant>,
    phone_queue: VecDeque<usize>,
    txt_state: TrunkState,
    clause_plan_h: Vec<[Vec<f32>; 2]>,
    dur_h1: Vec<f32>,
    dur_h2: Vec<f32>,
    dur_flow_h: Vec<[Vec<f32>; 2]>,
    lr_carry_100: Vec<f32>, // 0..3 leftover 100 Hz slots of width (d_txt + 2)
    x25_queue: Vec<f32>,    // packed 25 Hz frames awaiting acoustic decode
    x25_head: usize,        // frame index already consumed from x25_queue
    len_100_total: usize,
    frames_100_emitted: usize,
    text_finished: bool,
    audio_finished: bool,

    // Acoustic decoder & vocoder streaming state
    dec_state: TrunkState,
    pros_h1: Vec<f32>,
    pros_h2: Vec<f32>,
    pros_flow_h: Vec<Vec<Vec<f32>>>,
    prev_lf0_z_100: f32,
    has_prev_lf0_100: bool,
    up_h1: Vec<f32>,
    up_h2: Vec<f32>,
    flow_dw_h: Vec<Vec<Vec<f32>>>,
    post_h: Vec<Vec<f32>>,
    voc_in_h: Vec<f32>,
    voc_la_primed: usize,
    voc_dw_h: Vec<Vec<f32>>,
    voc_blk_la_primed: Vec<bool>,
    voc_blk_res_delay: Vec<Vec<f32>>,
    hns: Option<CausalHarmonicSource>,
    v6_hns_synth: Option<CausalHarmonicSource>,
    exc_queue: VecDeque<Vec<f32>>,
    exc_noise_queue: VecDeque<Vec<f32>>,
    exc_win_ring: Vec<f32>,
    erb_table: Vec<(usize, usize, f32)>,
    v3_pending_specs_flat: Vec<f32>,
    v3_exc_harm_hist: Vec<f32>,
    v3_exc_noise_hist: Vec<f32>,
    // v4/v5/v6 LivingVoice & Source-True vocoder zero-alloc flat streaming queues
    v4_exc_harm_flat: Vec<f32>,
    v4_exc_harm_head: usize,
    v6_exc_mid_flat: Vec<f32>,
    v6_exc_mid_head: usize,
    v4_exc_noise_flat: Vec<f32>,
    v4_exc_noise_head: usize,
    v4_exc_c1_flat: Vec<f32>,
    v4_exc_c1_head: usize,
    v4_exc_s1_flat: Vec<f32>,
    v4_exc_s1_head: usize,
    v4_frame_meta_queue: VecDeque<(f32, f32, f32)>, // (gv, vuv_t, g_sil)
    v6_frame_params_queue: VecDeque<V6FrameParams>,
    v6_exc_noise_hf_hist: Vec<f32>,
    v6_hf_active_spans: VecDeque<(usize, usize)>,
    v6_hf_pushed_samples: usize,
    v6_hf_win_start: usize,
    v6_hf_band_mask: Vec<f64>,
    v6_cep_lifter: Vec<f32>,
    v6_hilbert_tables: Option<HilbertLogmTables>,
    v6_hilbert_has_prev: bool,
    v6_hilbert_prev_lm: Vec<f32>,
    v6_hilbert_prev_ph: Vec<f32>,
    v6_hilbert_prev_g: Vec<f32>,
    v6_hilbert_cur_lm: Vec<f32>,
    v6_hilbert_cur_ph: Vec<f32>,
    v6_sub_env_ring: VecDeque<f32>,
    v6_sub_env_prev: f32,
    v4_pending_g_erb: Vec<f32>,       // flat [N_pending * n_erb]
    v4_pending_meta: Vec<(f32, f32)>, // (vuv_t, g_sil)
    v4_prev_g_erb: Vec<f32>,          // last emitted frame's g_erb (len n_erb)
    v4_has_prev_g_erb: bool,
    v4_burst_ring: VecDeque<f32>,
    // v5 Source-True precomputed ERB inverse weight sums & causal chunk-0 fade-in state
    v5_erb_inv_w_sum: Vec<f64>,
    v5_fade_in_samples: usize,
    v5_samples_emitted: usize,
    istft: PortableIstft,
    post_proc: Option<BroadcastPostProcessor>,
    ws: StreamWorkspace,
    pub text_ms: f64,
    vocoder_profile: Option<VocoderProfile>,
    duration_trace: Option<Vec<(usize, usize)>>,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct VocoderProfile {
    pub input_pack_ms: f64,
    pub spectral_head_ms: f64,
}

impl XsrStream {
    pub fn enable_profiling(&mut self) {
        self.vocoder_profile = Some(VocoderProfile::default());
    }

    pub fn vocoder_profile(&self) -> Option<VocoderProfile> {
        self.vocoder_profile
    }

    pub fn enable_duration_trace(&mut self) {
        self.duration_trace = Some(Vec::new());
    }

    pub fn duration_trace(&self) -> Option<&[(usize, usize)]> {
        self.duration_trace.as_deref()
    }

    /// Compute word-level timestamps in milliseconds from the recorded `duration_trace` and PCM.
    /// Requires [`Self::enable_duration_trace`] to have been called before pushing text.
    pub fn word_timestamps(&self, text: &str, pcm: &[i16]) -> Result<SpeechTimestamps, XsrError> {
        let trace = self.duration_trace.as_deref().ok_or_else(|| {
            XsrError::Format(
                "duration trace not enabled; call enable_duration_trace() first".into(),
            )
        })?;
        let br = self.text_buf.effective_breath_rate(&self.engine.g2p);
        let (_, spans) = self.engine.g2p.encode_with_word_spans(text, true, br);
        let vc = &self.engine.model.arch.vocos;
        let pad_l_samples = vc
            .effective_win_samples()
            .saturating_sub(vc.effective_istft_hop())
            / 2;
        Ok(align_word_timestamps_with_pad_l(
            text,
            &spans,
            trace,
            vc.effective_sample_rate(),
            vc.effective_hop_samples(),
            pad_l_samples,
            pcm,
        ))
    }

    pub fn set_seed(&mut self, seed: u32) {
        let s = if seed == 0 { 0x5853_5233 } else { seed };
        self.flow_rng_plan = s.wrapping_add(0x3C6E_F372);
        self.flow_rng_dur = s;
        self.flow_rng_pros = s.wrapping_add(0x9E37_79B9);
        self.flow_rng_mel = s.wrapping_add(0x7F4A_7C15);
        self.flow_rng_breath = s.wrapping_add(0xB504_F333);
        if let Some(hns) = &mut self.hns {
            hns.reset_with_seed(s.wrapping_add(0x517C_C1B7));
        }
        if let Some(hns6) = &mut self.v6_hns_synth {
            hns6.reset_with_seed(s.wrapping_add(0x517C_C1B7));
        }
    }

    pub fn set_prosody_temp(&mut self, temp: f32) {
        if temp.is_finite() {
            self.prosody_temp = temp.clamp(0.0, 1.5);
        }
    }

    pub fn set_breath_rate(&mut self, rate: f32) {
        self.text_buf.set_breath_rate(rate);
    }

    /// Push v4 4-component LivingVoice frames with 3-tap quiet-frame ERB smoothing & aligned post-iSTFT bursts.
    fn drain_v4_four_comp_frames(&mut self, flush: bool) {
        let vc = &self.engine.model.arch.vocos;
        let hop = vc.effective_hop_samples();
        let win_len = vc.effective_win_samples();
        let pad_r = (win_len - hop) - (win_len - hop) / 2;
        let hb = vc.effective_harm_bins();
        let n_erb = vc.effective_n_erb_noise();
        let spec_stride = 4 * hb + n_erb;
        if flush {
            self.v3_exc_harm_hist
                .resize(self.v3_exc_harm_hist.len() + pad_r, 0.0);
            self.v3_exc_noise_hist
                .resize(self.v3_exc_noise_hist.len() + pad_r, 0.0);
        }
        let mut h_off = 0usize;
        let mut s_off = 0usize;
        let total_specs = self.v3_pending_specs_flat.len() / spec_stride;
        if self.ws.v4_g_sm_tmp.len() < n_erb {
            self.ws.v4_g_sm_tmp.resize(n_erb, 0.0);
        }
        while s_off < total_specs && (self.v3_exc_harm_hist.len() - h_off) >= win_len {
            // Wait for 1-frame right neighbor for exact 3-tap quiet-frame smoothing unless flushing
            // or disabled via `no_quiet_smooth`.
            if !vc.no_quiet_smooth && !flush && s_off + 1 >= total_specs {
                break;
            }
            let cur_g = &self.v4_pending_g_erb[s_off * n_erb..(s_off + 1) * n_erb];
            let (vuv_t, g_sil) = self.v4_pending_meta[s_off];
            if !vc.no_quiet_smooth && vuv_t < 0.15 {
                let prev_g = if s_off > 0 {
                    &self.v4_pending_g_erb[(s_off - 1) * n_erb..s_off * n_erb]
                } else if self.v4_has_prev_g_erb {
                    &self.v4_prev_g_erb[..n_erb]
                } else {
                    cur_g
                };
                let next_g = if s_off + 1 < total_specs {
                    &self.v4_pending_g_erb[(s_off + 1) * n_erb..(s_off + 2) * n_erb]
                } else {
                    cur_g
                };
                for e in 0..n_erb {
                    self.ws.v4_g_sm_tmp[e] = 0.15 * prev_g[e] + 0.70 * cur_g[e] + 0.15 * next_g[e];
                }
            } else {
                self.ws.v4_g_sm_tmp[..n_erb].copy_from_slice(cur_g);
            }
            let spec_row =
                &self.v3_pending_specs_flat[s_off * spec_stride..(s_off + 1) * spec_stride];
            let pcm_start = self.ws.pcm_f32.len();
            self.istft.push_four_comp_v4_f32(
                spec_row,
                &self.v3_exc_harm_hist[h_off..h_off + win_len],
                &self.v3_exc_noise_hist[h_off..h_off + win_len],
                hb,
                &self.erb_table,
                g_sil,
                &self.ws.v4_g_sm_tmp[..n_erb],
                &mut self.ws.pcm_f32,
            );
            // Add sample-aligned post-iSTFT sparse plosive burst
            let pcm_end = self.ws.pcm_f32.len();
            for s in &mut self.ws.pcm_f32[pcm_start..pcm_end] {
                if let Some(b) = self.v4_burst_ring.pop_front() {
                    *s += b;
                }
            }
            h_off += hop;
            s_off += 1;
        }
        if s_off > 0 {
            let last_start = (s_off - 1) * n_erb;
            self.v4_prev_g_erb.resize(n_erb, 0.0);
            self.v4_prev_g_erb
                .copy_from_slice(&self.v4_pending_g_erb[last_start..last_start + n_erb]);
            self.v4_has_prev_g_erb = true;
            self.v3_pending_specs_flat.drain(..s_off * spec_stride);
            self.v4_pending_g_erb.drain(..s_off * n_erb);
            self.v4_pending_meta.drain(..s_off);
        }
        if h_off > 0 {
            self.v3_exc_harm_hist.drain(..h_off);
            self.v3_exc_noise_hist.drain(..h_off);
        }
    }

    /// Push v5 Source-True frames (`Z = H_h * E_harm + G_erb96_energy_norm * E_noise_shaped`),
    /// with ZERO quiet-frame smoothing wait, ZERO deterministic T, and ZERO post-iSTFT bursts.
    fn drain_v5_source_true_frames(&mut self, flush: bool) {
        let vc = &self.engine.model.arch.vocos;
        let istft_hop = vc.effective_istft_hop();
        let win_len = vc.effective_win_samples();
        let pad_r = (win_len - istft_hop) - (win_len - istft_hop) / 2;
        let hb = vc.effective_harm_bins();
        let n_erb = vc.effective_n_erb_noise();
        let spec_stride = 2 * hb + n_erb;
        if flush {
            self.v3_exc_harm_hist
                .resize(self.v3_exc_harm_hist.len() + pad_r, 0.0);
            self.v3_exc_noise_hist
                .resize(self.v3_exc_noise_hist.len() + pad_r, 0.0);
        }
        let mut h_off = 0usize;
        let mut s_off = 0usize;
        let total_specs = self.v3_pending_specs_flat.len() / spec_stride;
        let room_floor = &self.engine.model.vocos.room_floor;
        while s_off < total_specs && (self.v3_exc_harm_hist.len() - h_off) >= win_len {
            let spec_row =
                &self.v3_pending_specs_flat[s_off * spec_stride..(s_off + 1) * spec_stride];
            self.istft.push_source_true_v5_f32(
                spec_row,
                &self.v3_exc_harm_hist[h_off..h_off + win_len],
                &self.v3_exc_noise_hist[h_off..h_off + win_len],
                hb,
                &self.erb_table,
                &self.v5_erb_inv_w_sum,
                room_floor,
                &mut self.ws.pcm_f32,
            );
            h_off += istft_hop;
            s_off += 1;
        }
        if h_off > 0 {
            self.v3_exc_harm_hist.drain(..h_off);
            self.v3_exc_noise_hist.drain(..h_off);
        }
        if s_off > 0 {
            self.v3_pending_specs_flat.drain(..s_off * spec_stride);
        }
    }

    /// Causal 8 ms raised-cosine chunk-0 fade-in for `source_true_v5` bundles without `post_proc`.
    #[inline]
    fn apply_v5_chunk0_fade_in(&mut self) {
        if self.v5_fade_in_samples <= 1 || self.v5_samples_emitted >= self.v5_fade_in_samples {
            self.v5_samples_emitted += self.ws.pcm_f32.len();
            return;
        }
        let denom = (self.v5_fade_in_samples - 1) as f64;
        for s in self.ws.pcm_f32.iter_mut() {
            if self.v5_samples_emitted < self.v5_fade_in_samples {
                let frac = (self.v5_samples_emitted as f64) / denom;
                let (_, c) = sin_cos_portable(std::f64::consts::PI * frac);
                *s *= (0.5 * (1.0 - c)) as f32;
            }
            self.v5_samples_emitted += 1;
        }
    }

    /// Push one v3 centered-STFT 3-component frame (zero-alloc ring cursor, pad_l = 720, pad_r = 720).
    fn drain_v3_three_comp_frames(&mut self, flush: bool) {
        let vc = &self.engine.model.arch.vocos;
        let hop = vc.effective_hop_samples();
        let win_len = vc.effective_win_samples();
        let pad_r = (win_len - hop) - (win_len - hop) / 2;
        let hb = vc.effective_harm_bins();
        let spec_stride = 4 * hb + vc.effective_n_erb_noise();
        if flush {
            self.v3_exc_harm_hist
                .resize(self.v3_exc_harm_hist.len() + pad_r, 0.0);
            self.v3_exc_noise_hist
                .resize(self.v3_exc_noise_hist.len() + pad_r, 0.0);
        }
        let mut h_off = 0usize;
        let mut s_off = 0usize;
        let total_specs = self.v3_pending_specs_flat.len() / spec_stride;
        while s_off < total_specs && (self.v3_exc_harm_hist.len() - h_off) >= win_len {
            let spec_row =
                &self.v3_pending_specs_flat[s_off * spec_stride..(s_off + 1) * spec_stride];
            self.istft.push_three_comp_v3_f32(
                spec_row,
                &self.v3_exc_harm_hist[h_off..h_off + win_len],
                &self.v3_exc_noise_hist[h_off..h_off + win_len],
                hb,
                &self.erb_table,
                &mut self.ws.pcm_f32,
            );
            h_off += hop;
            s_off += 1;
        }
        if h_off > 0 {
            self.v3_exc_harm_hist.drain(..h_off);
            self.v3_exc_noise_hist.drain(..h_off);
        }
        if s_off > 0 {
            self.v3_pending_specs_flat.drain(..s_off * spec_stride);
        }
    }

    /// Push v6 Source-True frames with 128 smooth tempered-ERB bands, live AR(1) jit/shim,
    /// and optional 4-16 kHz pitch-period HF noise gate (`source_ctrl_head[8..9]`).
    fn drain_v6_source_true_frames(&mut self, flush: bool) {
        let vc = &self.engine.model.arch.vocos;
        let istft_hop = vc.effective_istft_hop();
        let win_len = vc.effective_win_samples();
        let pad_r = (win_len - istft_hop) - (win_len - istft_hop) / 2;
        let hb = vc.effective_harm_bins();
        let cep_orders = vc.effective_cepstral_orders();
        let spec_stride = vc.spec_sub_stride();
        if flush {
            self.v3_exc_harm_hist
                .resize(self.v3_exc_harm_hist.len() + pad_r, 0.0);
            self.v3_exc_noise_hist
                .resize(self.v3_exc_noise_hist.len() + pad_r, 0.0);
            if cep_orders == 0 {
                self.v6_exc_noise_hf_hist
                    .resize(self.v6_exc_noise_hf_hist.len() + pad_r, 0.0);
            }
        }
        let mut h_off = 0usize;
        let mut s_off = 0usize;
        let total_specs = self.v3_pending_specs_flat.len() / spec_stride;
        let room_floor = &self.engine.model.vocos.room_floor;
        while s_off < total_specs && (self.v3_exc_harm_hist.len() - h_off) >= win_len {
            let spec_row =
                &self.v3_pending_specs_flat[s_off * spec_stride..(s_off + 1) * spec_stride];
            let noise_win = &self.v3_exc_noise_hist[h_off..h_off + win_len];
            let pcm_start = self.ws.pcm_f32.len();
            if vc.is_hilbert_logm_v1() {
                self.istft.push_source_true_v6_hilbert_logm_f32(
                    spec_row,
                    &self.v3_exc_harm_hist[h_off..h_off + win_len],
                    noise_win,
                    hb,
                    &self.erb_table,
                    &self.v5_erb_inv_w_sum,
                    room_floor,
                    &mut self.ws.pcm_f32,
                );
            } else if cep_orders > 0 {
                self.istft.push_source_true_v6_cepstral_f32(
                    spec_row,
                    &self.v3_exc_harm_hist[h_off..h_off + win_len],
                    noise_win,
                    &self.v6_cep_lifter,
                    hb,
                    &self.erb_table,
                    &self.v5_erb_inv_w_sum,
                    room_floor,
                    &mut self.ws.pcm_f32,
                );
            } else {
                let win_start = self.v6_hf_win_start;
                while let Some(&(_, end_s)) = self.v6_hf_active_spans.front() {
                    if end_s <= win_start {
                        self.v6_hf_active_spans.pop_front();
                    } else {
                        break;
                    }
                }
                let hf_win = if h_off + win_len <= self.v6_exc_noise_hf_hist.len()
                    && self
                        .v6_hf_active_spans
                        .front()
                        .is_some_and(|&(start_s, _)| start_s < win_start + win_len)
                {
                    Some(&self.v6_exc_noise_hf_hist[h_off..h_off + win_len])
                } else {
                    None
                };
                self.istft.push_source_true_v6_f32(
                    spec_row,
                    &self.v3_exc_harm_hist[h_off..h_off + win_len],
                    noise_win,
                    hf_win,
                    &self.v6_hf_band_mask,
                    hb,
                    &self.erb_table,
                    &self.v5_erb_inv_w_sum,
                    room_floor,
                    &mut self.ws.pcm_f32,
                );
            }
            let pcm_end = self.ws.pcm_f32.len();
            if vc.has_sub_frame_gate() {
                for s in &mut self.ws.pcm_f32[pcm_start..pcm_end] {
                    if let Some(g) = self.v6_sub_env_ring.pop_front() {
                        *s *= g;
                    }
                }
            }
            if vc.has_v6_burst_head() {
                for s in &mut self.ws.pcm_f32[pcm_start..pcm_end] {
                    if let Some(b) = self.v4_burst_ring.pop_front() {
                        *s += b;
                    }
                }
            }
            h_off += istft_hop;
            self.v6_hf_win_start += istft_hop;
            s_off += 1;
        }
        if h_off > 0 {
            self.v3_exc_harm_hist.drain(..h_off);
            self.v3_exc_noise_hist.drain(..h_off);
            let hf_drain = h_off.min(self.v6_exc_noise_hf_hist.len());
            self.v6_exc_noise_hf_hist.drain(..hf_drain);
        }
        if s_off > 0 {
            self.v3_pending_specs_flat.drain(..s_off * spec_stride);
        }
    }

    /// Run Vocos `in_conv` + `exc_in` + ConvNeXt trunk (supporting both causal blocks and v6
    /// 1-frame lookahead blocks with frame-aligned `exc_mid`) + `final_norm` + spectral/source heads.
    /// Reads `emit_in` frames from `self.ws.voc_in[in_offset * voc_channels ..]` and returns the
    /// number of emitted spectral frames `emit_out` written into `self.ws.spec` (and source heads).
    fn run_vocos_trunk_and_heads(
        &mut self,
        in_offset: usize,
        emit_in: usize,
        done_now: bool,
    ) -> usize {
        let m = &self.engine.model;
        let vc = &m.arch.vocos;
        let isa = self.engine.isa;
        let voc_channels = vc.input_channels();
        let d_voc = vc.d_model;
        let hop = vc.effective_hop_samples();
        let is_v6 = vc.is_source_true_v6();
        let is_v5 = vc.is_source_true_v5();
        let is_v4 = vc.is_four_comp_v4();
        let spec_stride = vc.head_out_dim();

        let any_blk_primed = self.voc_blk_la_primed.iter().any(|&p| p);
        if emit_in == 0 && !(done_now && any_blk_primed) {
            return 0;
        }

        let exc_stride = vc.effective_exc_stride();
        let exc_dim = hop / exc_stride;
        let has_blk_la = vc.effective_lookahead_blocks() > 0;

        if emit_in > 0 {
            let vx_raw = grow_f32(&mut self.ws.vx_raw, emit_in * d_voc);
            run_conv1d_causal_stream(
                isa,
                &m.vocos.in_conv,
                &self.ws.voc_in[in_offset * voc_channels..(in_offset + emit_in) * voc_channels],
                emit_in,
                &mut self.voc_in_h,
                &mut self.ws.col,
                vx_raw,
                &mut self.ws.conf.q,
            );
            if vc.use_hns {
                if is_v6 && exc_stride > 1 {
                    let ef = grow_f32(&mut self.ws.exc_feat, emit_in * exc_dim);
                    let need = emit_in * exc_dim;
                    let avail = self
                        .v4_exc_harm_flat
                        .len()
                        .saturating_sub(self.v4_exc_harm_head);
                    let take = avail.min(need);
                    if take > 0 {
                        ef[..take].copy_from_slice(
                            &self.v4_exc_harm_flat
                                [self.v4_exc_harm_head..self.v4_exc_harm_head + take],
                        );
                        self.v4_exc_harm_head += take;
                    }
                    if take < need {
                        ef[take..need].fill(0.0);
                    }
                    if self.v4_exc_harm_head > 0 {
                        if self.v4_exc_harm_head == self.v4_exc_harm_flat.len() {
                            self.v4_exc_harm_flat.clear();
                            self.v4_exc_harm_head = 0;
                        } else if self.v4_exc_harm_head >= 16 * exc_dim {
                            self.v4_exc_harm_flat.drain(..self.v4_exc_harm_head);
                            self.v4_exc_harm_head = 0;
                        }
                    }
                } else {
                    let exc_b = grow_f32(&mut self.ws.exc_batch, emit_in * hop);
                    for t in 0..emit_in {
                        if is_v4 || is_v5 {
                            if self.v4_exc_harm_head + hop <= self.v4_exc_harm_flat.len() {
                                exc_b[t * hop..(t + 1) * hop].copy_from_slice(
                                    &self.v4_exc_harm_flat
                                        [self.v4_exc_harm_head..self.v4_exc_harm_head + hop],
                                );
                                self.v4_exc_harm_head += hop;
                            } else {
                                exc_b[t * hop..(t + 1) * hop].fill(0.0);
                            }
                        } else if let Some(patch) = self.exc_queue.pop_front() {
                            exc_b[t * hop..(t + 1) * hop].copy_from_slice(&patch);
                        } else {
                            exc_b[t * hop..(t + 1) * hop].fill(0.0);
                        }
                    }
                    if (is_v4 || is_v5) && self.v4_exc_harm_head > 0 {
                        if self.v4_exc_harm_head == self.v4_exc_harm_flat.len() {
                            self.v4_exc_harm_flat.clear();
                            self.v4_exc_harm_head = 0;
                        } else if self.v4_exc_harm_head >= 16 * hop {
                            self.v4_exc_harm_flat.drain(..self.v4_exc_harm_head);
                            self.v4_exc_harm_head = 0;
                        }
                    }
                    if exc_stride > 1 {
                        let ef = grow_f32(&mut self.ws.exc_feat, emit_in * exc_dim);
                        let eb = &self.ws.exc_batch[..emit_in * hop];
                        for t in 0..emit_in {
                            let src = &eb[t * hop..(t + 1) * hop];
                            let dst = &mut ef[t * exc_dim..(t + 1) * exc_dim];
                            for i in 0..exc_dim {
                                dst[i] = src[i * exc_stride];
                            }
                        }
                    }
                }
                let exc_in_slice = if exc_stride > 1 {
                    &self.ws.exc_feat[..emit_in * exc_dim]
                } else {
                    &self.ws.exc_batch[..emit_in * hop]
                };
                if has_blk_la && m.vocos.exc_mid.is_some() {
                    self.v6_exc_mid_flat.extend_from_slice(exc_in_slice);
                }
                if let Some(exc_in) = &m.vocos.exc_in {
                    let ep = grow_f32(&mut self.ws.exc_proj, emit_in * d_voc);
                    self.ws
                        .conf
                        .q
                        .run_linear(isa, exc_in, exc_in_slice, emit_in, ep);
                    add_scaled(isa, &mut self.ws.vx_raw[..emit_in * d_voc], ep, 1.0);
                }
            }
            let vx = grow_f32(&mut self.ws.vx, emit_in * d_voc);
            apply_norm(
                isa,
                &m.vocos.in_norm,
                &self.ws.vx_raw[..emit_in * d_voc],
                d_voc,
                vx,
            );
        }

        let mut cur_t = emit_in;
        let exc_mid_idx = m.vocos.blocks.len() / 2;
        for (bi, blk) in m.vocos.blocks.iter().enumerate() {
            if blk.lookahead == 0 {
                if cur_t > 0 {
                    let v_dw = grow_f32(&mut self.ws.v_dw, cur_t * d_voc);
                    let v_h = grow_f32(&mut self.ws.v_h, cur_t * d_voc * vc.ffn_mult);
                    let v_y = grow_f32(&mut self.ws.v_y, cur_t * d_voc);
                    run_dw_causal_stream(
                        isa,
                        &blk.dw,
                        &self.ws.vx[..cur_t * d_voc],
                        cur_t,
                        &mut self.voc_dw_h[bi],
                        v_dw,
                    );
                    self.ws.conf.q.run_norm_linear(
                        isa,
                        &blk.pw1,
                        v_dw,
                        blk.norm.g.as_deref(),
                        blk.norm.b.as_deref(),
                        cur_t,
                        v_h,
                    );
                    self.ws
                        .conf
                        .q
                        .run_silu_linear(isa, &blk.pw2, v_h, cur_t, v_y);
                    add_scaled(isa, &mut self.ws.vx[..cur_t * d_voc], v_y, 1.0);
                }
            } else {
                debug_assert_eq!(blk.lookahead, 1);
                let km1 = blk.dw.k - 1;
                let (out_t, dw_off) = if !self.voc_blk_la_primed[bi] {
                    if cur_t == 0 {
                        (0usize, 0usize)
                    } else {
                        // Prime dw history & delayed residual with the very first frame `vx[0]`.
                        let h = &mut self.voc_dw_h[bi];
                        if km1 > 1 {
                            h.copy_within(d_voc..km1 * d_voc, 0);
                        }
                        h[(km1 - 1) * d_voc..km1 * d_voc].copy_from_slice(&self.ws.vx[..d_voc]);
                        self.voc_blk_res_delay[bi][..d_voc].copy_from_slice(&self.ws.vx[..d_voc]);
                        self.voc_blk_la_primed[bi] = true;

                        let rem = cur_t - 1;
                        let flush_zero = usize::from(done_now);
                        let out_t = rem + flush_zero;
                        if out_t > 0 {
                            let res = grow_f32(&mut self.ws.vx_next, out_t * d_voc);
                            res[..out_t * d_voc].copy_from_slice(&self.ws.vx[..out_t * d_voc]);
                            if flush_zero == 0 {
                                self.voc_blk_res_delay[bi][..d_voc].copy_from_slice(
                                    &self.ws.vx[(cur_t - 1) * d_voc..cur_t * d_voc],
                                );
                            } else {
                                self.voc_blk_la_primed[bi] = false;
                                let vx_ext = grow_f32(&mut self.ws.vx, (cur_t + 1) * d_voc);
                                vx_ext[cur_t * d_voc..(cur_t + 1) * d_voc].fill(0.0);
                            }
                        }
                        (out_t, d_voc)
                    }
                } else {
                    let flush_zero = usize::from(done_now);
                    let out_t = cur_t + flush_zero;
                    if out_t > 0 {
                        let res = grow_f32(&mut self.ws.vx_next, out_t * d_voc);
                        res[..d_voc].copy_from_slice(&self.voc_blk_res_delay[bi][..d_voc]);
                        if out_t > 1 {
                            res[d_voc..out_t * d_voc]
                                .copy_from_slice(&self.ws.vx[..(out_t - 1) * d_voc]);
                        }
                        if flush_zero == 0 {
                            self.voc_blk_res_delay[bi][..d_voc]
                                .copy_from_slice(&self.ws.vx[(cur_t - 1) * d_voc..cur_t * d_voc]);
                        } else {
                            self.voc_blk_la_primed[bi] = false;
                            let vx_ext = grow_f32(&mut self.ws.vx, (cur_t + 1) * d_voc);
                            vx_ext[cur_t * d_voc..(cur_t + 1) * d_voc].fill(0.0);
                        }
                    }
                    (out_t, 0usize)
                };
                if out_t > 0 {
                    let v_dw = grow_f32(&mut self.ws.v_dw, out_t * d_voc);
                    let v_h = grow_f32(&mut self.ws.v_h, out_t * d_voc * vc.ffn_mult);
                    let v_y = grow_f32(&mut self.ws.v_y, out_t * d_voc);
                    run_dw_causal_stream(
                        isa,
                        &blk.dw,
                        &self.ws.vx[dw_off..dw_off + out_t * d_voc],
                        out_t,
                        &mut self.voc_dw_h[bi],
                        v_dw,
                    );
                    self.ws.conf.q.run_norm_linear(
                        isa,
                        &blk.pw1,
                        v_dw,
                        blk.norm.g.as_deref(),
                        blk.norm.b.as_deref(),
                        out_t,
                        v_h,
                    );
                    self.ws
                        .conf
                        .q
                        .run_silu_linear(isa, &blk.pw2, v_h, out_t, v_y);
                    add_scaled(isa, &mut self.ws.vx_next[..out_t * d_voc], v_y, 1.0);
                    std::mem::swap(&mut self.ws.vx, &mut self.ws.vx_next);
                }
                cur_t = out_t;
            }
            if vc.use_hns && cur_t > 0 && (bi + 1) == exc_mid_idx {
                if let Some(exc_mid) = &m.vocos.exc_mid {
                    let ep = grow_f32(&mut self.ws.exc_proj, cur_t * d_voc);
                    if has_blk_la {
                        let need = cur_t * exc_dim;
                        let ef = grow_f32(&mut self.ws.exc_feat, need);
                        let avail_mid = self
                            .v6_exc_mid_flat
                            .len()
                            .saturating_sub(self.v6_exc_mid_head);
                        let take = need.min(avail_mid);
                        if take > 0 {
                            ef[..take].copy_from_slice(
                                &self.v6_exc_mid_flat
                                    [self.v6_exc_mid_head..self.v6_exc_mid_head + take],
                            );
                            self.v6_exc_mid_head += take;
                        }
                        if take < need {
                            ef[take..need].fill(0.0);
                        }
                        if self.v6_exc_mid_head == self.v6_exc_mid_flat.len() {
                            self.v6_exc_mid_flat.clear();
                            self.v6_exc_mid_head = 0;
                        } else if self.v6_exc_mid_head >= 16 * exc_dim {
                            self.v6_exc_mid_flat.drain(..self.v6_exc_mid_head);
                            self.v6_exc_mid_head = 0;
                        }
                        self.ws.conf.q.run_linear(
                            isa,
                            exc_mid,
                            &self.ws.exc_feat[..need],
                            cur_t,
                            ep,
                        );
                    } else {
                        let exc_mid_slice = if exc_stride > 1 {
                            &self.ws.exc_feat[..cur_t * exc_dim]
                        } else {
                            &self.ws.exc_batch[..cur_t * hop]
                        };
                        self.ws
                            .conf
                            .q
                            .run_linear(isa, exc_mid, exc_mid_slice, cur_t, ep);
                    }
                    add_scaled(isa, &mut self.ws.vx[..cur_t * d_voc], ep, 1.0);
                }
            }
        }

        if cur_t == 0 {
            return 0;
        }

        let v_fin = grow_f32(&mut self.ws.v_fin, cur_t * d_voc);
        apply_norm(
            isa,
            &m.vocos.final_norm,
            &self.ws.vx[..cur_t * d_voc],
            d_voc,
            v_fin,
        );
        let spec = grow_f32(&mut self.ws.spec, cur_t * spec_stride);
        let head_start = self.vocoder_profile.as_ref().map(|_| Instant::now());
        self.ws
            .conf
            .q
            .run_linear(isa, &m.vocos.head, v_fin, cur_t, spec);
        if is_v5 {
            if let Some(sch) = &m.vocos.source_ctrl_head {
                let sc_ch = if is_v6 { 10 } else { 8 };
                let sc = grow_f32(&mut self.ws.v5_source_ctrl, cur_t * sc_ch);
                self.ws
                    .conf
                    .q
                    .run_linear(isa, sch, &self.ws.v_fin[..cur_t * d_voc], cur_t, sc);
            }
            if let Some(seh) = &m.vocos.sub_env_head {
                let se = grow_f32(&mut self.ws.v6_sub_env_params, cur_t * 4);
                self.ws
                    .conf
                    .q
                    .run_linear(isa, seh, &self.ws.v_fin[..cur_t * d_voc], cur_t, se);
            }
            if let Some(bh) = &m.vocos.burst_head {
                let bp = grow_f32(&mut self.ws.v4_burst_params, cur_t * 19);
                self.ws
                    .conf
                    .q
                    .run_linear(isa, bh, &self.ws.v_fin[..cur_t * d_voc], cur_t, bp);
            }
        } else if is_v4 {
            if let Some(gmh) = &m.vocos.glottal_mod_head {
                let gm = grow_f32(&mut self.ws.v4_glottal_mod, cur_t * 2);
                self.ws
                    .conf
                    .q
                    .run_linear(isa, gmh, &self.ws.v_fin[..cur_t * d_voc], cur_t, gm);
            }
            if let Some(bh) = &m.vocos.burst_head {
                let bp = grow_f32(&mut self.ws.v4_burst_params, cur_t * 19);
                self.ws
                    .conf
                    .q
                    .run_linear(isa, bh, &self.ws.v_fin[..cur_t * d_voc], cur_t, bp);
            }
        }
        if let (Some(profile), Some(start)) = (&mut self.vocoder_profile, head_start) {
            profile.spectral_head_ms += start.elapsed().as_secs_f64() * 1000.0;
        }
        cur_t
    }

    /// Run post-head source shaping, iSTFT/OLA synthesis, and optional `done_now` flush into `self.ws.pcm_f32`.
    fn synthesize_vocos_frames(&mut self, emit_out: usize, done_now: bool) {
        let m = &self.engine.model;
        let vc = &m.arch.vocos;
        let hop = vc.effective_hop_samples();
        let win_len = vc.effective_win_samples();
        let sr = vc.effective_sample_rate();
        let sr_khz = sr as f32 / 1000.0;
        let hb = vc.effective_harm_bins();
        let n_erb = vc.effective_n_erb_noise();
        let is_v6 = vc.is_source_true_v6();
        let has_sub_gate = vc.has_sub_frame_gate();
        let has_v6_burst = vc.has_v6_burst_head();
        let is_v5 = vc.is_source_true_v5();
        let is_v4 = vc.is_four_comp_v4();
        let is_v3 = vc.is_three_comp_v3();
        let is_spec_res = vc.is_hns_spectral_residual();
        let cep_orders = vc.effective_cepstral_orders();
        let spec_stride = vc.head_out_dim();
        let f_hmax_v5 = if is_v5 {
            ((hb.saturating_sub(1)) as f32) * (sr as f32 / vc.effective_fft_size() as f32)
        } else {
            0.0
        };

        self.ws.pcm_f32.clear();
        if is_v4 || is_v5 {
            if self.ws.v4_noise_mod_tmp.len() < hop {
                self.ws.v4_noise_mod_tmp.resize(hop, 0.0);
            }
            if is_v6 {
                if self.ws.v6_harm_tmp.len() < hop {
                    self.ws.v6_harm_tmp.resize(hop, 0.0);
                }
                if self.ws.v6_c1_tmp.len() < hop {
                    self.ws.v6_c1_tmp.resize(hop, 0.0);
                }
                if self.ws.v6_s1_tmp.len() < hop {
                    self.ws.v6_s1_tmp.resize(hop, 0.0);
                }
                if self.ws.v6_noise_hf_tmp.len() < hop {
                    self.ws.v6_noise_hf_tmp.resize(hop, 0.0);
                }
            }
            if (is_v4 || has_v6_burst) && self.ws.v4_burst_tmp.len() < hop {
                self.ws.v4_burst_tmp.resize(hop, 0.0);
            }
        }

        for t in 0..emit_out {
            if is_v6 {
                let sc_r = &self.ws.v5_source_ctrl[t * 10..(t + 1) * 10];
                let sig = |x: f32| 1.0 / (1.0 + exp_portable(-x));
                let m_g = 0.88 * sig(sc_r[0]);
                let theta_g = std::f32::consts::PI * tanh_portable(sc_r[1]);
                let b_depth = sig(sc_r[2]);
                let b_off = sig(sc_r[3]) * (hop.saturating_sub(24) as f32);
                let b_rise = (0.5 + 3.5 * sig(sc_r[4])) * sr_khz;
                let b_dec = (1.0 + 9.0 * sig(sc_r[5])) * sr_khz;
                let sigma_jit = 0.04 * sig(sc_r[6]);
                let sigma_shim = 0.15 * sig(sc_r[7]);
                let hf_gate_depth = if has_sub_gate {
                    0.85 * ((sig(sc_r[8]) - 0.06).max(0.0) * (1.0 / 0.94))
                } else {
                    0.85 * sig(sc_r[8])
                };
                let hf_gate_phase = std::f32::consts::PI * tanh_portable(sc_r[9]);

                let (f0_hz, vuv_t, ap4, ar_z, g_sil) = self
                    .v6_frame_params_queue
                    .pop_front()
                    .unwrap_or((0.0, 0.0, [0.0; 4], [0.0; 2], 1.0));
                let gv_v6 = if let Some(hns6) = &mut self.v6_hns_synth {
                    hns6.push_frame_v6_harmonics(
                        f0_hz,
                        vuv_t,
                        &ap4,
                        &m.vocos.ap_alpha,
                        sigma_jit,
                        sigma_shim,
                        ar_z,
                        f_hmax_v5,
                        &mut self.ws.v6_harm_tmp[..hop],
                        &mut self.ws.v6_c1_tmp[..hop],
                        &mut self.ws.v6_s1_tmp[..hop],
                    )
                } else {
                    self.ws.v6_harm_tmp[..hop].fill(0.0);
                    self.ws.v6_c1_tmp[..hop].fill(1.0);
                    self.ws.v6_s1_tmp[..hop].fill(0.0);
                    0.0
                };
                self.v3_exc_harm_hist
                    .extend_from_slice(&self.ws.v6_harm_tmp[..hop]);

                let has_n = self.v4_exc_noise_head + hop <= self.v4_exc_noise_flat.len();
                if has_n {
                    let nr = &self.v4_exc_noise_flat
                        [self.v4_exc_noise_head..self.v4_exc_noise_head + hop];
                    CausalHarmonicSource::apply_v5_noise_shaping(
                        nr,
                        &self.ws.v6_c1_tmp[..hop],
                        &self.ws.v6_s1_tmp[..hop],
                        gv_v6,
                        m_g,
                        theta_g,
                        b_depth,
                        b_off,
                        b_rise,
                        b_dec,
                        &mut self.ws.v4_noise_mod_tmp[..hop],
                    );
                    if cep_orders == 0 {
                        let hf_active = CausalHarmonicSource::apply_v6_hf_noise_gate(
                            &self.ws.v4_noise_mod_tmp[..hop],
                            &self.ws.v6_c1_tmp[..hop],
                            &self.ws.v6_s1_tmp[..hop],
                            gv_v6,
                            hf_gate_depth,
                            hf_gate_phase,
                            &mut self.ws.v6_noise_hf_tmp[..hop],
                        );
                        if hf_active {
                            let s0 = self.v6_hf_pushed_samples;
                            self.v6_hf_active_spans.push_back((s0, s0 + hop));
                        }
                    }
                    if has_v6_burst {
                        run_v6_burst_frame(
                            &self.ws.v4_burst_params[t * 19..(t + 1) * 19],
                            nr,
                            g_sil,
                            hop,
                            sr,
                            &mut self.ws.v4_burst_tmp[..hop],
                        );
                        self.v4_burst_ring
                            .extend(self.ws.v4_burst_tmp[..hop].iter().copied());
                    }
                    self.v4_exc_noise_head += hop;
                } else {
                    self.ws.v4_noise_mod_tmp[..hop].fill(0.0);
                    self.ws.v6_noise_hf_tmp[..hop].fill(0.0);
                    if has_v6_burst {
                        self.ws.v4_burst_tmp[..hop].fill(0.0);
                        self.v4_burst_ring
                            .extend(self.ws.v4_burst_tmp[..hop].iter().copied());
                    }
                }
                if has_sub_gate {
                    let se_r = &self.ws.v6_sub_env_params[t * 4..(t + 1) * 4];
                    let sub_hop = hop / 4;
                    let inv_sub = 1.0 / (sub_hop as f32);
                    let mut prev = self.v6_sub_env_prev;
                    for &logit in se_r {
                        let cur = 2.0 / (1.0 + exp_portable(-logit));
                        let diff = cur - prev;
                        for m_i in 0..sub_hop {
                            let alpha = ((m_i + 1) as f32) * inv_sub;
                            self.v6_sub_env_ring.push_back(prev + diff * alpha);
                        }
                        prev = cur;
                    }
                    self.v6_sub_env_prev = prev;
                }
                self.v6_hf_pushed_samples += hop;
                self.v3_exc_noise_hist
                    .extend_from_slice(&self.ws.v4_noise_mod_tmp[..hop]);
                if cep_orders == 0 {
                    self.v6_exc_noise_hf_hist
                        .extend_from_slice(&self.ws.v6_noise_hf_tmp[..hop]);
                }
                if let Some(ref tables) = self.v6_hilbert_tables {
                    let row = &self.ws.spec[t * spec_stride..(t + 1) * spec_stride];
                    for (dst, &v) in self.v6_hilbert_cur_lm.iter_mut().zip(&row[..hb]) {
                        *dst = v.clamp(-9.0, 5.0);
                    }
                    tables.compute_phase(&self.v6_hilbert_cur_lm, &mut self.v6_hilbert_cur_ph);
                    let cur_g = &row[hb..hb + n_erb];
                    if !self.v6_hilbert_has_prev {
                        self.v6_hilbert_prev_lm
                            .copy_from_slice(&self.v6_hilbert_cur_lm);
                        self.v6_hilbert_prev_ph
                            .copy_from_slice(&self.v6_hilbert_cur_ph);
                        self.v6_hilbert_prev_g.copy_from_slice(cur_g);
                        self.v6_hilbert_has_prev = true;
                    }
                    if vc.effective_stft_sub_hops() == 2 {
                        for (&p, &c) in self.v6_hilbert_prev_lm.iter().zip(&self.v6_hilbert_cur_lm)
                        {
                            self.v3_pending_specs_flat.push(0.5 * (p + c));
                        }
                        for (&p, &c) in self.v6_hilbert_prev_ph.iter().zip(&self.v6_hilbert_cur_ph)
                        {
                            self.v3_pending_specs_flat.push(0.5 * (p + c));
                        }
                        for (&p, &c) in self.v6_hilbert_prev_g.iter().zip(cur_g) {
                            self.v3_pending_specs_flat.push(0.5 * (p + c));
                        }
                    }
                    self.v3_pending_specs_flat
                        .extend_from_slice(&self.v6_hilbert_cur_lm);
                    self.v3_pending_specs_flat
                        .extend_from_slice(&self.v6_hilbert_cur_ph);
                    self.v3_pending_specs_flat.extend_from_slice(cur_g);
                    self.v6_hilbert_prev_lm
                        .copy_from_slice(&self.v6_hilbert_cur_lm);
                    self.v6_hilbert_prev_ph
                        .copy_from_slice(&self.v6_hilbert_cur_ph);
                    self.v6_hilbert_prev_g.copy_from_slice(cur_g);
                } else {
                    self.v3_pending_specs_flat
                        .extend_from_slice(&self.ws.spec[t * spec_stride..(t + 1) * spec_stride]);
                }
            } else if is_v5 {
                self.v3_exc_harm_hist
                    .extend_from_slice(&self.ws.exc_batch[t * hop..(t + 1) * hop]);
                let has_n = self.v4_exc_noise_head + hop <= self.v4_exc_noise_flat.len();
                let has_c = self.v4_exc_c1_head + hop <= self.v4_exc_c1_flat.len();
                let has_s = self.v4_exc_s1_head + hop <= self.v4_exc_s1_flat.len();
                let (gv, _vuv_t, _g_sil) = self
                    .v4_frame_meta_queue
                    .pop_front()
                    .unwrap_or((0.0, 0.0, 0.0));
                let sc_r = &self.ws.v5_source_ctrl[t * 8..(t + 1) * 8];
                let sig = |x: f32| 1.0 / (1.0 + exp_portable(-x));
                let m_g = 0.88 * sig(sc_r[0]);
                let theta_g = std::f32::consts::PI * tanh_portable(sc_r[1]);
                let b_depth = sig(sc_r[2]);
                let b_off = sig(sc_r[3]) * (hop.saturating_sub(24) as f32);
                let b_rise = (0.5 + 3.5 * sig(sc_r[4])) * sr_khz;
                let b_dec = (1.0 + 9.0 * sig(sc_r[5])) * sr_khz;
                if has_n && has_c && has_s {
                    let nr = &self.v4_exc_noise_flat
                        [self.v4_exc_noise_head..self.v4_exc_noise_head + hop];
                    let c1 = &self.v4_exc_c1_flat[self.v4_exc_c1_head..self.v4_exc_c1_head + hop];
                    let s1 = &self.v4_exc_s1_flat[self.v4_exc_s1_head..self.v4_exc_s1_head + hop];
                    CausalHarmonicSource::apply_v5_noise_shaping(
                        nr,
                        c1,
                        s1,
                        gv,
                        m_g,
                        theta_g,
                        b_depth,
                        b_off,
                        b_rise,
                        b_dec,
                        &mut self.ws.v4_noise_mod_tmp[..hop],
                    );
                    self.v4_exc_noise_head += hop;
                    self.v4_exc_c1_head += hop;
                    self.v4_exc_s1_head += hop;
                } else {
                    self.ws.v4_noise_mod_tmp[..hop].fill(0.0);
                }
                self.v3_exc_noise_hist
                    .extend_from_slice(&self.ws.v4_noise_mod_tmp[..hop]);
                self.v3_pending_specs_flat
                    .extend_from_slice(&self.ws.spec[t * spec_stride..(t + 1) * spec_stride]);
            } else if is_v4 {
                self.v3_exc_harm_hist
                    .extend_from_slice(&self.ws.exc_batch[t * hop..(t + 1) * hop]);
                let has_n = self.v4_exc_noise_head + hop <= self.v4_exc_noise_flat.len();
                let has_c = self.v4_exc_c1_head + hop <= self.v4_exc_c1_flat.len();
                let has_s = self.v4_exc_s1_head + hop <= self.v4_exc_s1_flat.len();
                let (gv, vuv_t, g_sil) = self
                    .v4_frame_meta_queue
                    .pop_front()
                    .unwrap_or((0.0, 0.0, 0.0));
                let gm_r = &self.ws.v4_glottal_mod[t * 2..t * 2 + 2];
                let m_g = 0.85 / (1.0 + exp_portable(-gm_r[0]));
                let theta_g = std::f32::consts::PI * tanh_portable(gm_r[1]);
                if has_n && has_c && has_s {
                    let nr = &self.v4_exc_noise_flat
                        [self.v4_exc_noise_head..self.v4_exc_noise_head + hop];
                    let c1 = &self.v4_exc_c1_flat[self.v4_exc_c1_head..self.v4_exc_c1_head + hop];
                    let s1 = &self.v4_exc_s1_flat[self.v4_exc_s1_head..self.v4_exc_s1_head + hop];
                    CausalHarmonicSource::apply_glottal_noise_mod(
                        nr,
                        c1,
                        s1,
                        gv,
                        m_g,
                        theta_g,
                        &mut self.ws.v4_noise_mod_tmp[..hop],
                    );
                    run_v4_burst_frame(
                        &self.ws.v4_burst_params[t * 19..(t + 1) * 19],
                        nr,
                        g_sil,
                        hop,
                        sr,
                        &mut self.ws.v4_burst_tmp[..hop],
                    );
                    self.v4_exc_noise_head += hop;
                    self.v4_exc_c1_head += hop;
                    self.v4_exc_s1_head += hop;
                } else {
                    self.ws.v4_noise_mod_tmp[..hop].fill(0.0);
                    self.ws.v4_burst_tmp[..hop].fill(0.0);
                }
                self.v3_exc_noise_hist
                    .extend_from_slice(&self.ws.v4_noise_mod_tmp[..hop]);
                let spec_row = &self.ws.spec[t * spec_stride..(t + 1) * spec_stride];
                self.v3_pending_specs_flat.extend_from_slice(spec_row);
                let g_raw = &spec_row[4 * hb..4 * hb + n_erb];
                #[allow(clippy::needless_range_loop)]
                // index also used for offset math / parallel slices; iterator form is less clear
                for e in 0..n_erb {
                    let x = g_raw[e] - 2.0;
                    let sp = if x > 20.0 {
                        x
                    } else if x < -20.0 {
                        exp_portable(x)
                    } else {
                        (1.0 + exp_portable(x)).ln()
                    };
                    self.v4_pending_g_erb
                        .push(0.30 * sp + m.vocos.room_floor[e]);
                }
                self.v4_pending_meta.push((vuv_t, g_sil));
                self.v4_burst_ring
                    .extend(self.ws.v4_burst_tmp[..hop].iter().copied());
            } else if is_v3 {
                self.v3_exc_harm_hist
                    .extend_from_slice(&self.ws.exc_batch[t * hop..(t + 1) * hop]);
                if let Some(np) = self.exc_noise_queue.pop_front() {
                    self.v3_exc_noise_hist.extend_from_slice(&np);
                } else {
                    self.v3_exc_noise_hist
                        .resize(self.v3_exc_noise_hist.len() + hop, 0.0);
                }
                self.v3_pending_specs_flat
                    .extend_from_slice(&self.ws.spec[t * spec_stride..(t + 1) * spec_stride]);
            } else if is_spec_res {
                self.exc_win_ring.copy_within(hop..win_len, 0);
                self.exc_win_ring[win_len - hop..win_len]
                    .copy_from_slice(&self.ws.exc_batch[t * hop..(t + 1) * hop]);
                self.istft.push_hns_residual_head_f32(
                    &self.ws.spec[t * spec_stride..(t + 1) * spec_stride],
                    &self.exc_win_ring,
                    &mut self.ws.pcm_f32,
                );
            } else {
                self.istft.push_head_f32(
                    &self.ws.spec[t * spec_stride..(t + 1) * spec_stride],
                    &mut self.ws.pcm_f32,
                );
            }
        }
        if is_v4 || is_v5 {
            if self.v4_exc_noise_head == self.v4_exc_noise_flat.len() {
                self.v4_exc_noise_flat.clear();
                self.v4_exc_noise_head = 0;
                self.v4_exc_c1_flat.clear();
                self.v4_exc_c1_head = 0;
                self.v4_exc_s1_flat.clear();
                self.v4_exc_s1_head = 0;
            } else if self.v4_exc_noise_head >= 16 * hop {
                self.v4_exc_noise_flat.drain(..self.v4_exc_noise_head);
                self.v4_exc_noise_head = 0;
                self.v4_exc_c1_flat.drain(..self.v4_exc_c1_head);
                self.v4_exc_c1_head = 0;
                self.v4_exc_s1_flat.drain(..self.v4_exc_s1_head);
                self.v4_exc_s1_head = 0;
            }
            if is_v6 {
                self.drain_v6_source_true_frames(done_now);
            } else if is_v5 {
                self.drain_v5_source_true_frames(done_now);
            } else {
                self.drain_v4_four_comp_frames(done_now);
            }
        } else if is_v3 {
            self.drain_v3_three_comp_frames(done_now);
        }
        if done_now {
            let tail_start = self.ws.pcm_f32.len();
            self.istft.flush_f32(&mut self.ws.pcm_f32);
            if has_sub_gate {
                for s in &mut self.ws.pcm_f32[tail_start..] {
                    if let Some(g) = self.v6_sub_env_ring.pop_front() {
                        *s *= g;
                    } else {
                        break;
                    }
                }
            }
            if is_v4 || has_v6_burst {
                for s in &mut self.ws.pcm_f32[tail_start..] {
                    if let Some(b) = self.v4_burst_ring.pop_front() {
                        *s += b;
                    } else {
                        break;
                    }
                }
            }
            self.audio_finished = true;
        }
    }

    /// Cap leading `<SIL>` duration in milliseconds (`0` = uncapped exact `v1.0.0` parity).
    /// Setting e.g. `30` collapses real-world audible onset from ~315 ms down to ~40 ms while
    /// preserving a 30 ms acoustic runway for quiet fricatives and plosives.
    pub fn set_max_lead_sil_ms(&mut self, max_ms: usize) {
        if max_ms == 0 {
            self.max_lead_sil_frames = 0;
        } else {
            let vc = &self.engine.model.arch.vocos;
            let frame_ms = 1000.0 * (vc.effective_hop_samples() as f64)
                / f64::from(vc.effective_sample_rate());
            self.max_lead_sil_frames = ((max_ms as f64) / frame_ms).round().max(1.0) as usize;
        }
    }

    pub fn is_finished(&self) -> bool {
        self.audio_finished
    }

    pub fn ready_frames_25(&self) -> usize {
        let d_dec = self.engine.model.arch.acoustic.decoder.d_model;
        (self.x25_queue.len() / d_dec).saturating_sub(self.x25_head)
    }

    pub fn first_commit_at(&self) -> Option<Instant> {
        self.first_commit_at
    }

    fn record_text_commit(&mut self, ids: &[usize]) {
        if self.first_commit_at.is_none() && ids.iter().any(|&id| id != SIL_ID) {
            self.first_commit_at = Some(Instant::now());
        }
    }

    /// Push a streaming UTF-8 text delta (e.g. LLM token). Encodes committed phoneme chunks immediately
    /// when dual-streaming (`text_chunk > 0` and `causal_dur_pred == true`).
    pub fn push_text(&mut self, delta: &str) -> Result<(), XsrError> {
        let t0 = Instant::now();
        let ids = self.text_buf.push(delta, &self.engine.g2p);
        self.record_text_commit(&ids);
        self.push_phones_inner(&ids, false)?;
        self.text_ms += t0.elapsed().as_secs_f64() * 1000.0;
        Ok(())
    }

    /// Push raw phoneme IDs directly (useful for parity tests or custom G2P).
    pub fn push_phones(&mut self, ids: &[usize]) -> Result<(), XsrError> {
        let t0 = Instant::now();
        self.push_phones_inner(ids, false)?;
        self.text_ms += t0.elapsed().as_secs_f64() * 1000.0;
        Ok(())
    }

    /// Signal end of input text; flushes trailing word, remaining phoneme chunk, and 0..3 LR carry frames.
    pub fn finish_text(&mut self) -> Result<(), XsrError> {
        if self.text_finished {
            return Ok(());
        }
        let t0 = Instant::now();
        let tail = self.text_buf.finish(&self.engine.g2p);
        self.record_text_commit(&tail);
        self.push_phones_inner(&tail, true)?;
        self.flush_lr_carry();
        self.text_finished = true;
        self.text_ms += t0.elapsed().as_secs_f64() * 1000.0;
        Ok(())
    }

    /// Signal end of raw phoneme input (without running `IncrementalTextBuffer::finish`).
    pub fn finish_phones(&mut self) -> Result<(), XsrError> {
        if self.text_finished {
            return Ok(());
        }
        let t0 = Instant::now();
        self.push_phones_inner(&[], true)?;
        self.flush_lr_carry();
        self.text_finished = true;
        self.text_ms += t0.elapsed().as_secs_f64() * 1000.0;
        Ok(())
    }

    fn push_phones_inner(&mut self, ids: &[usize], flush: bool) -> Result<(), XsrError> {
        let vocab = self.engine.model.arch.acoustic.vocab_size;
        for &pid in ids {
            if pid >= vocab {
                return Err(XsrError::Shape(format!("phone id {pid} >= {vocab}")));
            }
            self.phone_queue.push_back(pid);
        }
        let m = &self.engine.model;
        let ac = &m.arch.acoustic;
        let can_stream_text = self.text_chunk > 0 && ac.causal_dur_pred;
        if ac.use_bidir_clause_enc && can_stream_text {
            // Split strictly at clause prefix tokens (`PT_DECL_ID..=PT_UNK_ID`) so `--text`,
            // `--stdin`, and `--stdin-deltas` execute IDENTICAL clause chunks (0-ULP SHA-256 parity!).
            if !self.phone_queue.is_empty() && (!ids.is_empty() || flush) {
                let all: Vec<usize> = self.phone_queue.drain(..).collect();
                let mut c_start = 0usize;
                for i in 1..all.len() {
                    if (PT_DECL_ID..=PT_UNK_ID).contains(&all[i]) && !(i == 1 && all[0] == SIL_ID) {
                        self.encode_text_chunk(&all[c_start..i], true);
                        c_start = i;
                    }
                }
                if c_start < all.len() {
                    self.encode_text_chunk(&all[c_start..], true);
                }
            }
        } else if can_stream_text {
            while self.phone_queue.len() >= self.text_chunk {
                let chunk: Vec<usize> = self.phone_queue.drain(..self.text_chunk).collect();
                self.encode_text_chunk(&chunk, true);
            }
            if flush && !self.phone_queue.is_empty() {
                let rem: Vec<usize> = self.phone_queue.drain(..).collect();
                self.encode_text_chunk(&rem, true);
            }
        } else if flush && !self.phone_queue.is_empty() {
            let all: Vec<usize> = self.phone_queue.drain(..).collect();
            self.encode_text_chunk(&all, false);
        }
        Ok(())
    }

    fn encode_text_chunk(&mut self, phones: &[usize], causal: bool) {
        let u = phones.len();
        if u == 0 {
            return;
        }
        let m = &self.engine.model;
        let isa = self.engine.isa;
        let ac = &m.arch.acoustic;
        let d_txt = ac.text_enc.d_model;
        let d_dec = ac.decoder.d_model;
        let spk = &m.spk_emb[self.speaker * ac.d_spk..(self.speaker + 1) * ac.d_spk];

        let emb = grow_f32(&mut self.ws.txt_emb, u * d_txt);
        for (i, &pid) in phones.iter().enumerate() {
            emb[i * d_txt..(i + 1) * d_txt]
                .copy_from_slice(&m.phone_emb[pid * d_txt..(pid + 1) * d_txt]);
        }
        let _ = grow_f32(&mut self.ws.txt_h, u * d_txt);
        if causal {
            // CRITICAL P0 FIX: Slice into `<= text_chunk` (16) sub-chunks so `txt_state` KV ring
            // buffer (cap = left_context + text_chunk) NEVER wraps over live past keys/values!
            let max_step = self.text_chunk.max(1);
            let mut off = 0usize;
            while off < u {
                let step = (u - off).min(max_step);
                run_trunk_chunk(
                    isa,
                    &m.text_enc,
                    &mut self.txt_state,
                    &mut self.ws.conf,
                    &self.ws.txt_emb[off * d_txt..(off + step) * d_txt],
                    step,
                    &mut self.ws.txt_h[off * d_txt..(off + step) * d_txt],
                );
                off += step;
            }
        } else {
            run_trunk_full(
                isa,
                &m.text_enc,
                &mut self.ws.conf,
                &self.ws.txt_emb[..u * d_txt],
                u,
                Some(spk),
                &mut self.ws.txt_h[..u * d_txt],
            );
        }

        // v4 Strictly Clause-Block-Diagonal Bidirectional Context Encoder (matches Python 1:1!)
        if let Some(bce) = &m.bidir_clause_enc {
            let mut c_start = 0usize;
            #[allow(clippy::needless_range_loop)]
            // index also used for offset math / parallel slices; iterator form is less clear
            for i in 1..u {
                if (PT_DECL_ID..=PT_UNK_ID).contains(&phones[i]) {
                    run_bidir_clause_enc(
                        isa,
                        bce,
                        &mut self.ws.txt_h[c_start * d_txt..i * d_txt],
                        i - c_start,
                        &mut self.ws.bidir,
                        &mut self.ws.conf.q,
                    );
                    c_start = i;
                }
            }
            if c_start < u {
                run_bidir_clause_enc(
                    isa,
                    bce,
                    &mut self.ws.txt_h[c_start * d_txt..u * d_txt],
                    u - c_start,
                    &mut self.ws.bidir,
                    &mut self.ws.conf.q,
                );
            }
        }

        // v5 Rate-Aware Elastic text conditioning (bias=False, exact 0.0 identity at speed=1.0!)
        if let Some(rp) = &m.rate_txt_proj {
            if (self.dur_scale - 1.0).abs() > 1e-6 {
                let log_speed = -(self.dur_scale.max(0.25)).ln();
                let ht = &mut self.ws.txt_h[..u * d_txt];
                for i in 0..u {
                    add_scaled(isa, &mut ht[i * d_txt..(i + 1) * d_txt], rp, log_speed);
                }
            }
        }

        // v4 2-Step Clause-Level Prosody Plan OT-CFM + FiLM into h_txt
        if let Some(cpf) = &m.clause_plan_flow {
            let pd = cpf.plan_dim;
            let df = cpf.d_flow;
            let cond_h = grow_f32(&mut self.ws.txt_flow.cond_h, u * df);
            self.ws
                .conf
                .q
                .run_linear(isa, &cpf.cond_proj, &self.ws.txt_h[..u * d_txt], u, cond_h);
            let z_plan = grow_f32(&mut self.ws.txt_flow.state, u * pd);
            for v in z_plan.iter_mut() {
                *v = next_flow_gaussian(&mut self.flow_rng_plan) * self.prosody_temp;
            }
            let dt = 1.0f32 / (cpf.steps as f32);
            let in_dim = pd + 2;
            let f_in = grow_f32(&mut self.ws.txt_flow.f_in, u * in_dim);
            let h = grow_f32(&mut self.ws.txt_flow.h, u * df);
            let ln = grow_f32(&mut self.ws.txt_flow.ln, u * df);
            let vel = grow_f32(&mut self.ws.txt_flow.vel, u * pd);
            for s in 0..cpf.steps {
                let tv = (s as f32) * dt;
                let omt = 1.0 - tv;
                for i in 0..u {
                    let dst = &mut f_in[i * in_dim..(i + 1) * in_dim];
                    dst[..pd].copy_from_slice(&z_plan[i * pd..(i + 1) * pd]);
                    dst[pd] = tv;
                    dst[pd + 1] = omt;
                }
                self.ws.conf.q.run_linear(isa, &cpf.in_proj, f_in, u, h);
                add_scaled(isa, h, cond_h, 1.0);
                run_flow_block_stream(
                    isa,
                    &cpf.blk1,
                    h,
                    u,
                    &mut self.clause_plan_h[s][0],
                    &mut self.ws.flow_blk,
                    &mut self.ws.conf.q,
                );
                run_flow_block_stream(
                    isa,
                    &cpf.blk2,
                    h,
                    u,
                    &mut self.clause_plan_h[s][1],
                    &mut self.ws.flow_blk,
                    &mut self.ws.conf.q,
                );
                apply_norm(isa, &cpf.norm, h, df, ln);
                self.ws.conf.q.run_linear(isa, &cpf.out_proj, ln, u, vel);
                add_scaled(isa, z_plan, vel, dt);
            }
            let gb = grow_f32(&mut self.ws.txt_flow.film_gb, u * 2 * d_txt);
            self.ws.conf.q.run_linear(isa, &cpf.film, z_plan, u, gb);
            apply_film_tanh(isa, &mut self.ws.txt_h[..u * d_txt], gb, d_txt);
        }

        // v6 4-dim stochastic breath-timbre conditioning injected ONLY at BREATH_ID / BREATH_SOFT_ID
        if let Some(btp) = &m.breath_timbre_proj {
            let bdim = ac.breath_timbre_dim;
            if bdim > 0 {
                let ht = &mut self.ws.txt_h[..u * d_txt];
                let mut z = [0.0f32; 16];
                let bd = bdim.min(16);
                for (i, &pid) in phones.iter().enumerate() {
                    if pid == BREATH_ID || pid == BREATH_SOFT_ID {
                        for v in z.iter_mut().take(bd) {
                            *v = next_flow_gaussian(&mut self.flow_rng_breath) * self.prosody_temp;
                        }
                        let row = &mut ht[i * d_txt..(i + 1) * d_txt];
                        #[allow(clippy::needless_range_loop)]
                        // index also used for offset math / parallel slices; iterator form is less clear
                        for c in 0..d_txt {
                            let mut acc = 0.0f32;
                            let w_off = c * bdim;
                            for (j, &zj) in z.iter().enumerate().take(bd) {
                                acc += btp[w_off + j] * zj;
                            }
                            row[c] += acc;
                        }
                    }
                }
            }
        }

        // Duration Predictor: v3/v4 Seeded OT-CFM TokenDurationFlow (4 Euler steps, <0.25 ms) OR legacy MLP.
        let log_dur = grow_f32(&mut self.ws.log_dur, u);
        if let Some(df) = &m.dur_flow {
            let d_f = df.d_flow;
            let cond_h = grow_f32(&mut self.ws.txt_flow.cond_h, u * d_f);
            self.ws
                .conf
                .q
                .run_linear(isa, &df.cond_proj, &self.ws.txt_h[..u * d_txt], u, cond_h);
            let x_d = grow_f32(&mut self.ws.txt_flow.state, u);
            let dur_temp = if ac.v4_textplan {
                0.40 * self.prosody_temp
            } else {
                self.prosody_temp
            };
            for v in x_d.iter_mut() {
                *v = next_flow_gaussian(&mut self.flow_rng_dur) * dur_temp;
            }
            let dt = 1.0f32 / (df.steps as f32);
            let f_in = grow_f32(&mut self.ws.txt_flow.f_in, u * 3);
            let h = grow_f32(&mut self.ws.txt_flow.h, u * d_f);
            let ln = grow_f32(&mut self.ws.txt_flow.ln, u * d_f);
            let vel = grow_f32(&mut self.ws.txt_flow.vel, u);
            for s in 0..df.steps {
                let tv = (s as f32) * dt;
                let omt = 1.0 - tv;
                for i in 0..u {
                    f_in[i * 3] = x_d[i];
                    f_in[i * 3 + 1] = tv;
                    f_in[i * 3 + 2] = omt;
                }
                self.ws.conf.q.run_linear(isa, &df.in_proj, f_in, u, h);
                add_scaled(isa, h, cond_h, 1.0);
                run_flow_block_stream(
                    isa,
                    &df.blk1,
                    h,
                    u,
                    &mut self.dur_flow_h[s][0],
                    &mut self.ws.flow_blk,
                    &mut self.ws.conf.q,
                );
                run_flow_block_stream(
                    isa,
                    &df.blk2,
                    h,
                    u,
                    &mut self.dur_flow_h[s][1],
                    &mut self.ws.flow_blk,
                    &mut self.ws.conf.q,
                );
                apply_norm(isa, &df.norm, h, d_f, ln);
                self.ws.conf.q.run_linear(isa, &df.out_proj, ln, u, vel);
                for i in 0..u {
                    x_d[i] += dt * vel[i];
                }
            }
            log_dur.copy_from_slice(x_d);
        } else if let Some(dp) = &m.dur_pred {
            let b1 = grow_f32(&mut self.ws.dur_b1, u * d_txt);
            let b2 = grow_f32(&mut self.ws.dur_b2, u * d_txt);
            if ac.causal_dur_pred {
                run_conv1d_causal_stream(
                    isa,
                    &dp.c1,
                    &self.ws.txt_h[..u * d_txt],
                    u,
                    &mut self.dur_h1,
                    &mut self.ws.col,
                    b1,
                    &mut self.ws.conf.q,
                );
                apply_norm(isa, &dp.n1, b1, d_txt, b2);
                silu_inplace(isa, b2);
                run_conv1d_causal_stream(
                    isa,
                    &dp.c2,
                    b2,
                    u,
                    &mut self.dur_h2,
                    &mut self.ws.col,
                    b1,
                    &mut self.ws.conf.q,
                );
                apply_norm(isa, &dp.n2, b1, d_txt, b2);
                silu_inplace(isa, b2);
            } else {
                run_conv1d_centered(
                    isa,
                    &dp.c1,
                    &self.ws.txt_h[..u * d_txt],
                    u,
                    &mut self.ws.col,
                    b1,
                    &mut self.ws.conf.q,
                );
                apply_norm(isa, &dp.n1, b1, d_txt, b2);
                silu_inplace(isa, b2);
                run_conv1d_centered(
                    isa,
                    &dp.c2,
                    b2,
                    u,
                    &mut self.ws.col,
                    b1,
                    &mut self.ws.conf.q,
                );
                apply_norm(isa, &dp.n2, b1, d_txt, b2);
                silu_inplace(isa, b2);
            }
            self.ws.conf.q.run_linear(isa, &dp.out, b2, u, log_dur);
        }

        let slot_dim = d_txt + 2;
        let carry_slots = self.lr_carry_100.len() / slot_dim;
        let mut new_100 = 0usize;
        let durs = &mut self.ws.phone_durations;
        durs.clear();
        let exact_unit = (self.dur_scale - 1.0).abs() < 1e-6;
        if (ac.rate_aware_elastic || ac.learned_rate_elastic) && !exact_unit {
            // v5/v6 Phoneme-class & boundary-class elastic duration compression.
            // CRITICAL PARITY FIX: exclude zero-duration structural phones (PT_DECL..PT_UNK,
            // QUOTE_OPEN/CLOSE, EMPH, CONTRAST) BEFORE summing sum_raw/sum_el so Rust matches
            // Python `valid_m = (~txt_pad & ~zero_dur_mask)` identically across 0.75x..1.8x!
            let log_speed = -(self.dur_scale.max(0.25)).ln();
            let has_rate_head = m.rate_dur_head.is_some();
            if let Some(rdh) = &m.rate_dur_head {
                let rdh_out = grow_f32(&mut self.ws.txt_flow.state, u);
                self.ws
                    .conf
                    .q
                    .run_linear(isa, rdh, &self.ws.txt_h[..u * d_txt], u, rdh_out);
            }
            let el_buf = grow_f32(&mut self.ws.txt_flow.vel, u);
            let mut sum_raw = 0.0f32;
            let mut sum_el = 0.0f32;
            for (i, (&pid, &ld)) in phones.iter().zip(log_dur.iter()).enumerate() {
                if is_zero_dur_structural(ac, pid) {
                    el_buf[i] = 0.0;
                    continue;
                }
                let raw_d = (xsr_kernels::scalar::exp_approx(ld.clamp(-2.0, 4.8)) - 1.0).max(0.0);
                let alpha = if let Some(exps) = &m.rate_pause_exponents {
                    exps[elastic_class_v6(pid)].clamp(0.25, 1.50)
                } else if is_elastic_pause(pid) {
                    1.35f32
                } else if is_elastic_vowel(pid) {
                    1.15f32
                } else {
                    0.72f32
                };
                let mut d_el = raw_d * self.dur_scale.powf(alpha);
                if has_rate_head {
                    let ctx_delta = (log_speed * 0.25 * tanh_portable(self.ws.txt_flow.state[i]))
                        .clamp(-0.5, 0.5);
                    d_el *= exp_portable(ctx_delta);
                }
                el_buf[i] = d_el;
                sum_raw += raw_d;
                sum_el += d_el;
            }
            let renorm = (sum_raw * self.dur_scale) / sum_el.max(1e-4);
            for (i, &pid) in phones.iter().enumerate() {
                if is_zero_dur_structural(ac, pid) {
                    durs.push(0);
                    continue;
                }
                let spoken = pid > EOS_ID && (!ac.punctuation_prosody || pid < VOCAB_SIZE);
                let min_d = if (ac.v3_textplan || ac.v4_textplan) && !spoken {
                    0.0
                } else {
                    1.0
                };
                let mut d = (el_buf[i] * renorm).round().max(min_d) as usize;
                if spoken {
                    self.seen_speech_phone = true;
                } else if !self.seen_speech_phone && pid == SIL_ID && self.max_lead_sil_frames > 0 {
                    d = d.min(self.max_lead_sil_frames);
                }
                durs.push(d);
                new_100 += d;
            }
        } else {
            for (&pid, &ld) in phones.iter().zip(log_dur.iter()) {
                // v3/v4 zero-duration structural prefix/tag tokens carry 0 acoustic frames!
                if (ac.v3_textplan || ac.v4_textplan) && (PT_DECL_ID..=PT_UNK_ID).contains(&pid) {
                    durs.push(0);
                    continue;
                }
                if ac.v4_textplan
                    && matches!(pid, QUOTE_OPEN_ID | QUOTE_CLOSE_ID | EMPH_ID | CONTRAST_ID)
                {
                    durs.push(0);
                    continue;
                }
                let spoken = pid > EOS_ID && (!ac.punctuation_prosody || pid < VOCAB_SIZE);
                let raw_d = (xsr_kernels::scalar::exp_approx(ld.clamp(-2.0, 4.8)) - 1.0).max(0.0);
                let min_d = if (ac.v3_textplan || ac.v4_textplan) && !spoken {
                    0.0
                } else {
                    1.0
                };
                let mut d = if exact_unit {
                    (raw_d * self.dur_scale).round().max(min_d) as usize
                } else if !spoken {
                    self.dur_err_carry = 0.0;
                    (raw_d * self.dur_scale).round().max(min_d) as usize
                } else {
                    let target = raw_d * self.dur_scale + self.dur_err_carry;
                    let q = target.round().max(1.0);
                    self.dur_err_carry = (target - q).clamp(-0.5, 0.5);
                    q as usize
                };
                if spoken {
                    self.seen_speech_phone = true;
                } else if !self.seen_speech_phone && pid == SIL_ID && self.max_lead_sil_frames > 0 {
                    d = d.min(self.max_lead_sil_frames);
                }
                durs.push(d);
                new_100 += d;
            }
        }
        if let Some(trace) = &mut self.duration_trace {
            trace.extend(phones.iter().copied().zip(durs.iter().copied()));
        }
        self.len_100_total += new_100;

        let total_slots = carry_slots + new_100;
        let exp = grow_f32(&mut self.ws.exp100, total_slots * slot_dim);
        if carry_slots > 0 {
            exp[..carry_slots * slot_dim].copy_from_slice(&self.lr_carry_100);
        }
        let mut cursor = carry_slots;
        for (idx, &d) in durs.iter().enumerate() {
            let denom = d.saturating_sub(1).max(1) as f32;
            let log_d = (d as f32 + 1.0).ln();
            let h_u = &self.ws.txt_h[idx * d_txt..(idx + 1) * d_txt];
            for k in 0..d {
                let dst = &mut exp[(cursor + k) * slot_dim..(cursor + k + 1) * slot_dim];
                dst[..d_txt].copy_from_slice(h_u);
                dst[d_txt] = (k as f32) / denom;
                dst[d_txt + 1] = log_d;
            }
            cursor += d;
        }
        let full_25 = total_slots / 4;
        if full_25 > 0 {
            let x_new = grow_f32(&mut self.ws.x25_new, full_25 * d_dec);
            self.ws.conf.q.run_linear(
                isa,
                &m.lr_pack,
                &self.ws.exp100[..full_25 * 4 * slot_dim],
                full_25,
                x_new,
            );
            self.x25_queue.extend_from_slice(&x_new[..full_25 * d_dec]);
        }
        let rem_slots = total_slots % 4;
        self.lr_carry_100.clear();
        if rem_slots > 0 {
            let off = full_25 * 4 * slot_dim;
            self.lr_carry_100
                .extend_from_slice(&self.ws.exp100[off..off + rem_slots * slot_dim]);
        }
    }

    fn flush_lr_carry(&mut self) {
        let m = &self.engine.model;
        let ac = &m.arch.acoustic;
        let d_txt = ac.text_enc.d_model;
        let d_dec = ac.decoder.d_model;
        let slot_dim = d_txt + 2;
        if self.lr_carry_100.is_empty() {
            return;
        }
        let padded = grow_f32(&mut self.ws.exp100, 4 * slot_dim);
        padded.fill(0.0);
        padded[..self.lr_carry_100.len()].copy_from_slice(&self.lr_carry_100);
        let x_new = grow_f32(&mut self.ws.x25_new, d_dec);
        self.ws
            .conf
            .q
            .run_linear(self.engine.isa, &m.lr_pack, padded, 1, x_new);
        self.x25_queue.extend_from_slice(&x_new[..d_dec]);
        self.lr_carry_100.clear();
    }

    /// Zero-allocation steady-state chunk step: writes decoded PCM16 and mel into caller buffers
    /// and returns `Some((chunk_idx, n25, ac_ms, voc_ms, is_ms))`, or `None` if more text is needed
    /// or synthesis is finished.
    pub fn poll_chunk_into(
        &mut self,
        pcm_out: &mut Vec<i16>,
        mel_out: &mut Vec<f32>,
    ) -> Option<(usize, usize, f64, f64, f64)> {
        if self.audio_finished {
            return None;
        }
        let avail = self.ready_frames_25();
        let target = self.schedule.chunk_at(self.chunk_idx);
        let n25 = if target == 0 {
            if !self.text_finished {
                return None;
            }
            avail
        } else if avail >= target {
            target
        } else if self.text_finished && avail > 0 {
            avail
        } else if self.text_finished && avail == 0 {
            // Drain any remaining vocoder lookahead frames (in_conv or lookahead_blocks) + iSTFT tail!
            let voc_channels = self.engine.model.arch.vocos.input_channels();
            mel_out.clear();
            pcm_out.clear();
            let t0_voc = Instant::now();
            let emit_in = self.voc_la_primed;
            if emit_in > 0 {
                let voc_in = grow_f32(&mut self.ws.voc_in, emit_in * voc_channels);
                voc_in.fill(0.0);
                self.voc_la_primed = 0;
            }
            let emit_out = self.run_vocos_trunk_and_heads(0, emit_in, true);
            let voc_ms = t0_voc.elapsed().as_secs_f64() * 1000.0;
            let t0_is = Instant::now();
            self.synthesize_vocos_frames(emit_out, true);
            if let Some(pp) = &mut self.post_proc {
                self.ws.post_f32.clear();
                pp.process_chunk_f32(&self.ws.pcm_f32, &mut self.ws.post_f32);
                pp.flush_f32(&mut self.ws.post_f32);
                pp.f32_to_pcm16(&self.ws.post_f32, pcm_out);
            } else {
                if self.v5_fade_in_samples > 1 {
                    self.apply_v5_chunk0_fade_in();
                }
                PortableIstft512::f32_to_pcm16(&self.ws.pcm_f32, pcm_out);
            }
            let is_ms = t0_is.elapsed().as_secs_f64() * 1000.0;
            if pcm_out.is_empty() {
                return None;
            }
            let cur_idx = self.chunk_idx;
            self.chunk_idx += 1;
            return Some((cur_idx, 0, 0.0, voc_ms, is_ms));
        } else {
            return None;
        };

        let m = &self.engine.model;
        let isa = self.engine.isa;
        let ac = &m.arch.acoustic;
        let d_dec = ac.decoder.d_model;
        let d_up = ac.d_up;
        let n_mels = ac.n_mels;

        // If full offline mode (`target == 0`), make sure decoder KV cache holds all `n25` rows!
        if target == 0 && n25 > self.dec_state.g25.ring_cap {
            let spk = &m.spk_emb[self.speaker * ac.d_spk..(self.speaker + 1) * ac.d_spk];
            self.dec_state = TrunkState::new(&m.decoder, isa, Some(spk), n25);
        }

        let t0_ac = Instant::now();
        let x25_off = self.x25_head * d_dec;
        let x25_chunk = &self.x25_queue[x25_off..x25_off + n25 * d_dec];

        // 1. Causal 25 Hz Prosody Predictor: v3 Seeded OT-CFM PackProsodyFlow (4 Euler steps, 0 alloc!) OR v2 MLP
        let pros_dim = if ac.predict_ap_4band { 28 } else { 12 };
        let pros12 = grow_f32(&mut self.ws.pros12, n25 * pros_dim);
        if let Some(pf) = &m.prosody_flow {
            let df = pf.d_flow;
            let f_cond = grow_f32(&mut self.ws.flow_cond, n25 * df);
            self.ws
                .conf
                .q
                .run_linear(isa, &pf.cond_proj, x25_chunk, n25, f_cond);
            let pros_temp = if ac.v4_textplan {
                0.40 * self.prosody_temp
            } else {
                self.prosody_temp
            };
            for v in &mut self.ws.pros12[..n25 * pros_dim] {
                *v = next_flow_gaussian(&mut self.flow_rng_pros) * pros_temp;
            }
            let dt = 1.0f32 / (pf.steps as f32);
            let in_dim = pf.out_dim + 2;
            for s in 0..pf.steps {
                let tv = (s as f32) * dt;
                let omt = 1.0 - tv;
                let f_in = grow_f32(&mut self.ws.flow_in, n25 * in_dim);
                for r in 0..n25 {
                    let dst = &mut f_in[r * in_dim..(r + 1) * in_dim];
                    dst[..pf.out_dim]
                        .copy_from_slice(&self.ws.pros12[r * pf.out_dim..(r + 1) * pf.out_dim]);
                    dst[pf.out_dim] = tv;
                    dst[pf.out_dim + 1] = omt;
                }
                let fx = grow_f32(&mut self.ws.flow_x, n25 * df);
                self.ws.conf.q.run_linear(
                    isa,
                    &pf.in_proj,
                    &self.ws.flow_in[..n25 * in_dim],
                    n25,
                    fx,
                );
                add_scaled(isa, fx, &self.ws.flow_cond[..n25 * df], 1.0);
                let f_dw = grow_f32(&mut self.ws.flow_dw, n25 * df);
                let f_h = grow_f32(&mut self.ws.flow_h, n25 * 2 * df);
                let f_y = grow_f32(&mut self.ws.flow_y, n25 * df);
                for (bi, blk) in pf.blocks.iter().enumerate() {
                    run_dw_causal_stream(isa, &blk.dw, fx, n25, &mut self.pros_flow_h[s][bi], f_dw);
                    self.ws.conf.q.run_norm_linear(
                        isa,
                        &blk.pw1,
                        f_dw,
                        blk.norm.g.as_deref(),
                        blk.norm.b.as_deref(),
                        n25,
                        f_h,
                    );
                    self.ws.conf.q.run_silu_linear(isa, &blk.pw2, f_h, n25, f_y);
                    add_scaled(isa, fx, f_y, 1.0);
                }
                let f_ln2 = grow_f32(&mut self.ws.flow_ln, n25 * df);
                apply_norm(isa, &pf.norm, fx, df, f_ln2);
                let f_vel = grow_f32(&mut self.ws.flow_vel, n25 * pf.out_dim);
                self.ws
                    .conf
                    .q
                    .run_linear(isa, &pf.out_proj, f_ln2, n25, f_vel);
                add_scaled(isa, &mut self.ws.pros12[..n25 * pros_dim], f_vel, dt);
            }
            let wh = m
                .arch
                .prosody_whitening
                .as_ref()
                .cloned()
                .unwrap_or_default();
            let p_slice = &mut self.ws.pros12[..n25 * pros_dim];
            for r in 0..n25 {
                for c in 4..8 {
                    let raw_v = p_slice[r * pros_dim + c];
                    let v = if ac.v4_textplan {
                        raw_v * wh.vuv_logit_std + wh.vuv_logit_mean
                    } else {
                        raw_v
                    };
                    p_slice[r * pros_dim + c] = 1.0 / (1.0 + xsr_kernels::scalar::exp_approx(-v));
                }
                if ac.predict_ap_4band {
                    for slot in 0..4 {
                        for b in 0..4 {
                            let c = 12 + slot * 4 + b;
                            let raw_a = p_slice[r * pros_dim + c];
                            let a = if ac.v4_textplan {
                                raw_a * wh.ap_logit_std[b] + wh.ap_logit_mean[b]
                            } else {
                                raw_a
                            };
                            p_slice[r * pros_dim + c] =
                                1.0 / (1.0 + xsr_kernels::scalar::exp_approx(-a));
                        }
                    }
                }
            }
        } else if let Some(pp) = &m.prosody_pred {
            let pa = grow_f32(&mut self.ws.pros_a, n25 * d_dec);
            let pb = grow_f32(&mut self.ws.pros_b, n25 * d_dec);
            run_dw_causal_stream(isa, &pp.c1, x25_chunk, n25, &mut self.pros_h1, pa);
            self.ws.conf.q.run_linear(isa, &pp.pw1, pa, n25, pb);
            apply_norm(isa, &pp.n1, pb, d_dec, pa);
            silu_inplace(isa, pa);

            run_dw_causal_stream(isa, &pp.c2, pa, n25, &mut self.pros_h2, pb);
            self.ws.conf.q.run_linear(isa, &pp.pw2, pb, n25, pa);
            apply_norm(isa, &pp.n2, pa, d_dec, pb);
            silu_inplace(isa, pb);

            self.ws.conf.q.run_linear(isa, &pp.out, pb, n25, pros12);
            for r in 0..n25 {
                for c in 4..8 {
                    let v = pros12[r * 12 + c];
                    pros12[r * 12 + c] = 1.0 / (1.0 + xsr_kernels::scalar::exp_approx(-v));
                }
            }
        }
        let pros_emb = grow_f32(&mut self.ws.pros_emb, n25 * d_dec);
        self.ws.conf.q.run_linear(
            isa,
            &m.prosody_proj,
            &self.ws.pros12[..n25 * pros_dim],
            n25,
            pros_emb,
        );

        let dec_in = grow_f32(&mut self.ws.dec_in, n25 * d_dec);
        dec_in.copy_from_slice(x25_chunk);
        add_scaled(isa, dec_in, pros_emb, 1.0);
        if let Some(rp) = &m.rate_dec_proj {
            if (self.dur_scale - 1.0).abs() > 1e-6 {
                let log_speed = -(self.dur_scale.max(0.25)).ln();
                for r in 0..n25 {
                    add_scaled(isa, &mut dec_in[r * d_dec..(r + 1) * d_dec], rp, log_speed);
                }
            }
        }

        // 2. Streaming Chunked/Multirate Conformer Acoustic Decoder
        let dec_out = grow_f32(&mut self.ws.dec_out, n25 * d_dec);
        run_trunk_chunk(
            isa,
            &m.decoder,
            &mut self.dec_state,
            &mut self.ws.conf,
            &self.ws.dec_in[..n25 * d_dec],
            n25,
            dec_out,
        );

        // 3. Causal Upsampling Stem (25 Hz -> 50 Hz -> 100 Hz; anti-checkerboard in v3!)
        let n50 = n25 * 2;
        let n100_chunk = n25 * 4;
        let u1 = grow_f32(&mut self.ws.up1, n50 * d_up);
        if ac.anti_checkerboard {
            let tmp25 = grow_f32(&mut self.ws.pros_a, n25 * d_up);
            self.ws.conf.q.run_linear(
                isa,
                &m.up_stem.up1,
                &self.ws.dec_out[..n25 * d_dec],
                n25,
                tmp25,
            );
            for t in 0..n25 {
                let src = &self.ws.pros_a[t * d_up..(t + 1) * d_up];
                self.ws.up1[(2 * t) * d_up..(2 * t + 1) * d_up].copy_from_slice(src);
                self.ws.up1[(2 * t + 1) * d_up..(2 * t + 2) * d_up].copy_from_slice(src);
            }
        } else {
            self.ws.conf.q.run_linear(
                isa,
                &m.up_stem.up1,
                &self.ws.dec_out[..n25 * d_dec],
                n25,
                u1,
            );
        }
        let u1_dw = grow_f32(&mut self.ws.up1_dw, n50 * d_up);
        run_dw_causal_stream(
            isa,
            &m.up_stem.dw1,
            &self.ws.up1[..n50 * d_up],
            n50,
            &mut self.up_h1,
            u1_dw,
        );

        let u2 = grow_f32(&mut self.ws.up2, n100_chunk * d_up);
        if ac.anti_checkerboard {
            let tmp50 = grow_f32(&mut self.ws.pros_a, n50 * d_up);
            self.ws.conf.q.run_norm_silu_linear(
                isa,
                &m.up_stem.up2,
                &self.ws.up1_dw[..n50 * d_up],
                m.up_stem.n1.g.as_deref(),
                m.up_stem.n1.b.as_deref(),
                n50,
                tmp50,
            );
            for t in 0..n50 {
                let src = &self.ws.pros_a[t * d_up..(t + 1) * d_up];
                self.ws.up2[(2 * t) * d_up..(2 * t + 1) * d_up].copy_from_slice(src);
                self.ws.up2[(2 * t + 1) * d_up..(2 * t + 2) * d_up].copy_from_slice(src);
            }
        } else {
            self.ws.conf.q.run_norm_silu_linear(
                isa,
                &m.up_stem.up2,
                &self.ws.up1_dw[..n50 * d_up],
                m.up_stem.n1.g.as_deref(),
                m.up_stem.n1.b.as_deref(),
                n50,
                u2,
            );
        }
        let u2_dw = grow_f32(&mut self.ws.up2_dw, n100_chunk * d_up);
        run_dw_causal_stream(
            isa,
            &m.up_stem.dw2,
            &self.ws.up2[..n100_chunk * d_up],
            n100_chunk,
            &mut self.up_h2,
            u2_dw,
        );
        let u2_n = grow_f32(&mut self.ws.up2_n, n100_chunk * d_up);
        apply_norm(isa, &m.up_stem.n2, u2_dw, d_up, u2_n);
        silu_inplace(isa, u2_n);

        let mel_norm = grow_f32(&mut self.ws.mel_norm, n100_chunk * n_mels);
        self.ws
            .conf
            .q
            .run_linear(isa, &m.up_stem.mel_proj, u2_n, n100_chunk, mel_norm);

        // 4. Causal FlowMelRefiner (v4 Shortcut+FiLM dilated OT-CFM / v3 stochastic OT-CFM) OR PostNet
        if let Some(fr) = &m.flow_refiner {
            if fr.use_acoustic_film {
                let af = grow_f32(&mut self.ws.acoustic_film, n100_chunk * 7);
                for t in 0..n100_chunk {
                    let p_pack = t / 4;
                    let p_slot = t % 4;
                    let base = p_pack * pros_dim + p_slot;
                    let lf0 = self.ws.pros12[base];
                    let dlf0 = if self.has_prev_lf0_100 {
                        lf0 - self.prev_lf0_z_100
                    } else {
                        0.0
                    };
                    self.prev_lf0_z_100 = lf0;
                    self.has_prev_lf0_100 = true;
                    let vuv = self.ws.pros12[base + 4];
                    let row = &mut af[t * 7..(t + 1) * 7];
                    row[0] = lf0;
                    row[1] = dlf0;
                    row[2] = vuv;
                    if ac.predict_ap_4band {
                        let ap_off = p_pack * pros_dim + 12 + p_slot * 4;
                        row[3..7].copy_from_slice(&self.ws.pros12[ap_off..ap_off + 4]);
                    } else {
                        row[3..7].fill(0.0);
                    }
                }
            }
            if ac.stochastic_flow_sigma > 0.0 {
                let scale = ac.stochastic_flow_sigma * self.prosody_temp;
                for v in &mut self.ws.mel_norm[..n100_chunk * n_mels] {
                    *v += scale * next_flow_gaussian(&mut self.flow_rng_mel);
                }
            }
            let df = fr.d_flow;
            let f_cond = grow_f32(&mut self.ws.flow_cond, n100_chunk * df);
            self.ws.conf.q.run_linear(
                isa,
                &fr.cond_proj,
                &self.ws.up2_n[..n100_chunk * d_up],
                n100_chunk,
                f_cond,
            );
            let dt = 1.0f32 / (fr.flow_steps as f32);
            let in_dim = n_mels + if fr.use_shortcut { 3 } else { 2 };
            for step_idx in 0..fr.flow_steps {
                let t_val = (step_idx as f32) * dt;
                let omt = 1.0 - t_val;
                let f_in = grow_f32(&mut self.ws.flow_in, n100_chunk * in_dim);
                for t in 0..n100_chunk {
                    let dst = &mut f_in[t * in_dim..(t + 1) * in_dim];
                    dst[..n_mels].copy_from_slice(&self.ws.mel_norm[t * n_mels..(t + 1) * n_mels]);
                    dst[n_mels] = t_val;
                    dst[n_mels + 1] = omt;
                    if fr.use_shortcut {
                        dst[n_mels + 2] = dt;
                    }
                }
                let fx = grow_f32(&mut self.ws.flow_x, n100_chunk * df);
                self.ws.conf.q.run_linear(
                    isa,
                    &fr.in_proj,
                    &self.ws.flow_in[..n100_chunk * in_dim],
                    n100_chunk,
                    fx,
                );
                add_scaled(isa, fx, &self.ws.flow_cond[..n100_chunk * df], 1.0);
                let f_dw = grow_f32(&mut self.ws.flow_dw, n100_chunk * df);
                let f_ln = grow_f32(&mut self.ws.flow_ln, n100_chunk * df);
                let f_h = grow_f32(&mut self.ws.flow_h, n100_chunk * 2 * df);
                let f_y = grow_f32(&mut self.ws.flow_y, n100_chunk * df);
                for (bi, blk) in fr.blocks.iter().enumerate() {
                    run_dw_dilated_lookahead_stream(
                        isa,
                        &blk.dw,
                        blk.dilation,
                        blk.lookahead,
                        fx,
                        n100_chunk,
                        &mut self.flow_dw_h[step_idx][bi],
                        f_dw,
                    );
                    if let Some(film_lin) = &blk.film {
                        apply_norm(isa, &blk.norm, f_dw, df, f_ln);
                        let f_gb = grow_f32(&mut self.ws.flow_film, n100_chunk * 2 * df);
                        self.ws.conf.q.run_linear(
                            isa,
                            film_lin,
                            &self.ws.acoustic_film[..n100_chunk * 7],
                            n100_chunk,
                            f_gb,
                        );
                        apply_film_tanh(isa, f_ln, f_gb, df);
                        self.ws
                            .conf
                            .q
                            .run_linear(isa, &blk.pw1, f_ln, n100_chunk, f_h);
                    } else {
                        self.ws.conf.q.run_norm_linear(
                            isa,
                            &blk.pw1,
                            f_dw,
                            blk.norm.g.as_deref(),
                            blk.norm.b.as_deref(),
                            n100_chunk,
                            f_h,
                        );
                    }
                    self.ws
                        .conf
                        .q
                        .run_silu_linear(isa, &blk.pw2, f_h, n100_chunk, f_y);
                    add_scaled(isa, fx, f_y, 1.0);
                }
                let f_ln2 = grow_f32(&mut self.ws.flow_ln, n100_chunk * df);
                apply_norm(isa, &fr.final_norm, fx, df, f_ln2);
                let f_vel = grow_f32(&mut self.ws.flow_vel, n100_chunk * n_mels);
                self.ws
                    .conf
                    .q
                    .run_linear(isa, &fr.out_proj, f_ln2, n100_chunk, f_vel);
                add_scaled(isa, &mut self.ws.mel_norm[..n100_chunk * n_mels], f_vel, dt);
            }
        } else if let Some(pn) = &m.postnet {
            let max_c = ac.d_post.max(n_mels);
            let pa_buf = grow_f32(&mut self.ws.post_a, n100_chunk * max_c);
            pa_buf[..n100_chunk * n_mels].copy_from_slice(&self.ws.mel_norm[..n100_chunk * n_mels]);
            let mut in_a = true;
            for (i, conv) in pn.convs.iter().enumerate() {
                let in_len = n100_chunk * conv.c_in;
                let out_len = n100_chunk * conv.c_out;
                if in_a {
                    let out_s = grow_f32(&mut self.ws.post_b, out_len);
                    run_conv1d_causal_stream(
                        isa,
                        conv,
                        &self.ws.post_a[..in_len],
                        n100_chunk,
                        &mut self.post_h[i],
                        &mut self.ws.col,
                        out_s,
                        &mut self.ws.conf.q,
                    );
                    if let Some(nm) = &pn.norms[i] {
                        let normed = grow_f32(&mut self.ws.post_a, out_len);
                        apply_norm(isa, nm, &self.ws.post_b[..out_len], conv.c_out, normed);
                        silu_inplace(isa, normed);
                        in_a = true;
                    } else {
                        in_a = false;
                    }
                } else {
                    let out_s = grow_f32(&mut self.ws.post_a, out_len);
                    run_conv1d_causal_stream(
                        isa,
                        conv,
                        &self.ws.post_b[..in_len],
                        n100_chunk,
                        &mut self.post_h[i],
                        &mut self.ws.col,
                        out_s,
                        &mut self.ws.conf.q,
                    );
                    if let Some(nm) = &pn.norms[i] {
                        let normed = grow_f32(&mut self.ws.post_b, out_len);
                        apply_norm(isa, nm, &self.ws.post_a[..out_len], conv.c_out, normed);
                        silu_inplace(isa, normed);
                        in_a = false;
                    } else {
                        in_a = true;
                    }
                }
            }
            let delta = if in_a {
                &self.ws.post_a[..n100_chunk * n_mels]
            } else {
                &self.ws.post_b[..n100_chunk * n_mels]
            };
            add_scaled(
                isa,
                &mut self.ws.mel_norm[..n100_chunk * n_mels],
                delta,
                1.0,
            );
        }

        let rem_100 = self.len_100_total.saturating_sub(self.frames_100_emitted);
        let valid_100 = rem_100.min(n100_chunk);
        self.frames_100_emitted += valid_100;

        // 5. Inverse GlobalCMVN
        let mel_raw = grow_f32(&mut self.ws.mel_raw, valid_100 * n_mels);
        for t in 0..valid_100 {
            for b in 0..n_mels {
                mel_raw[t * n_mels + b] =
                    self.ws.mel_norm[t * n_mels + b] * m.inv_cmvn_std[b] + m.inv_cmvn_mean[b];
            }
        }
        mel_out.clear();
        mel_out.extend_from_slice(&mel_raw[..valid_100 * n_mels]);
        let acoustic_ms = t0_ac.elapsed().as_secs_f64() * 1000.0;

        // 6. Causal (or bounded lookahead) 100 Hz XsrVocos / NSF-Vocos-48H -> STFT (zero-alloc)
        let t0_voc = Instant::now();
        let vc = &m.arch.vocos;
        let hop = vc.effective_hop_samples();
        let is_v6 = vc.is_source_true_v6();
        let is_v5 = vc.is_source_true_v5();
        let is_v4 = vc.is_four_comp_v4();
        let is_v3 = vc.is_three_comp_v3();
        let f_hmax_v5 = if is_v5 {
            ((vc.effective_harm_bins().saturating_sub(1)) as f32)
                * (vc.effective_sample_rate() as f32 / vc.effective_fft_size() as f32)
        } else {
            0.0
        };
        let la = vc
            .effective_in_conv_lookahead()
            .min(m.vocos.in_conv.k.saturating_sub(1));
        self.x25_head += n25;
        let done_now = self.text_finished && self.ready_frames_25() == 0;

        let voc_channels = vc.input_channels();
        let voc_in = grow_f32(&mut self.ws.voc_in, (valid_100 + la) * voc_channels);
        let wh_voc = m
            .arch
            .prosody_whitening
            .as_ref()
            .cloned()
            .unwrap_or_default();
        let (lo_f0, hi_f0) = if ac.v4_textplan || is_v5 {
            (4.1, 6.4)
        } else {
            (3.8, 6.6)
        };
        let exc_stride = vc.effective_exc_stride();
        let exc_dim = hop / exc_stride;
        let (h_base, n_base, c_base, s_base) = if self.hns.is_some() && (is_v5 || is_v4) {
            let hb0 = self.v4_exc_harm_flat.len();
            let nb0 = self.v4_exc_noise_flat.len();
            let cb0 = self.v4_exc_c1_flat.len();
            let sb0 = self.v4_exc_s1_flat.len();
            let add = valid_100 * hop;
            let add_h = if is_v6 && exc_stride > 1 {
                valid_100 * exc_dim
            } else {
                add
            };
            self.v4_exc_harm_flat.resize(hb0 + add_h, 0.0);
            self.v4_exc_noise_flat.resize(nb0 + add, 0.0);
            if !is_v6 {
                self.v4_exc_c1_flat.resize(cb0 + add, 0.0);
                self.v4_exc_s1_flat.resize(sb0 + add, 0.0);
            }
            (hb0, nb0, cb0, sb0)
        } else {
            (0, 0, 0, 0)
        };
        if is_v6 && exc_stride == 1 {
            if self.ws.v6_c1_tmp.len() < hop {
                self.ws.v6_c1_tmp.resize(hop, 0.0);
            }
            if self.ws.v6_s1_tmp.len() < hop {
                self.ws.v6_s1_tmp.resize(hop, 0.0);
            }
        }
        for (t, row) in voc_in
            .chunks_exact_mut(voc_channels)
            .take(valid_100)
            .enumerate()
        {
            #[allow(clippy::needless_range_loop)]
            // index also used for offset math / parallel slices; iterator form is less clear
            for b in 0..n_mels {
                row[b] =
                    (self.ws.mel_raw[t * n_mels + b] - m.vocos.cmvn_mean[b]) * m.vocos.cmvn_istd[b];
            }
            let p_pack = t / 4;
            let p_slot = t % 4;
            let base = p_pack * pros_dim + p_slot;
            let log_f0_t = self.ws.pros12[base];
            let vuv_t = self.ws.pros12[base + 4];
            let log_e_t = self.ws.pros12[base + 8];
            let mut ap4 = [0.0f32; 4];
            if ac.predict_ap_4band {
                let ap_off = p_pack * pros_dim + 12 + p_slot * 4;
                ap4.copy_from_slice(&self.ws.pros12[ap_off..ap_off + 4]);
            }
            let mut ch_cur = n_mels;
            if vc.prosody_conditioning {
                row[ch_cur] = log_f0_t;
                row[ch_cur + 1] = vuv_t;
                row[ch_cur + 2] = log_e_t;
                ch_cur += 3;
            }
            if vc.ap_conditioning {
                row[ch_cur..ch_cur + 4].copy_from_slice(&ap4);
            }
            if let Some(hns) = &mut self.hns {
                let f0_hz = exp_portable(
                    (log_f0_t * wh_voc.log_f0_std + wh_voc.log_f0_mean).clamp(lo_f0, hi_f0),
                );
                if is_v6 {
                    let off = t * hop;
                    // Trunk input carrier uses base (sigma=0) harmonics; live AR(1) jit/shim
                    // is synthesized post-head from `source_ctrl_head[6..7]` using `v6_hns_synth`.
                    if exc_stride > 1 {
                        let off_h = t * exc_dim;
                        hns.push_frame_v6_harmonics_strided(
                            f0_hz,
                            vuv_t,
                            &ap4,
                            &m.vocos.ap_alpha,
                            f_hmax_v5,
                            exc_stride,
                            &mut self.v4_exc_harm_flat[h_base + off_h..h_base + off_h + exc_dim],
                        );
                    } else {
                        let _ = hns.push_frame_v6_harmonics(
                            f0_hz,
                            vuv_t,
                            &ap4,
                            &m.vocos.ap_alpha,
                            0.0,
                            0.0,
                            [0.0, 0.0],
                            f_hmax_v5,
                            &mut self.v4_exc_harm_flat[h_base + off..h_base + off + hop],
                            &mut self.ws.v6_c1_tmp[..hop],
                            &mut self.ws.v6_s1_tmp[..hop],
                        );
                    }
                    hns.sample_noise_hop(
                        &mut self.v4_exc_noise_flat[n_base + off..n_base + off + hop],
                    );
                    let ar_z = hns.next_v6_ar_z();
                    let g_sil = 1.0 / (1.0 + exp_portable(-6.0 * (log_e_t - (-2.0))));
                    self.v6_frame_params_queue
                        .push_back((f0_hz, vuv_t, ap4, ar_z, g_sil));
                } else if is_v5 {
                    let off = t * hop;
                    let gv = hns.push_frame_v5(
                        f0_hz,
                        vuv_t,
                        &ap4,
                        &m.vocos.ap_alpha,
                        f_hmax_v5,
                        &mut self.v4_exc_harm_flat[h_base + off..h_base + off + hop],
                        &mut self.v4_exc_noise_flat[n_base + off..n_base + off + hop],
                        &mut self.v4_exc_c1_flat[c_base + off..c_base + off + hop],
                        &mut self.v4_exc_s1_flat[s_base + off..s_base + off + hop],
                    );
                    self.v4_frame_meta_queue.push_back((gv, vuv_t, 1.0));
                } else if is_v4 {
                    let off = t * hop;
                    let gv = hns.push_frame_v4(
                        f0_hz,
                        vuv_t,
                        &ap4,
                        &m.vocos.ap_alpha,
                        &mut self.v4_exc_harm_flat[h_base + off..h_base + off + hop],
                        &mut self.v4_exc_noise_flat[n_base + off..n_base + off + hop],
                        &mut self.v4_exc_c1_flat[c_base + off..c_base + off + hop],
                        &mut self.v4_exc_s1_flat[s_base + off..s_base + off + hop],
                    );
                    let g_sil = 1.0 / (1.0 + exp_portable(-6.0 * (log_e_t - (-2.0))));
                    self.v4_frame_meta_queue.push_back((gv, vuv_t, g_sil));
                } else if is_v3 {
                    let mut p_harm = vec![0.0f32; hop];
                    let mut p_noise = vec![0.0f32; hop];
                    hns.push_frame_v3(f0_hz, vuv_t, &ap4, &mut p_harm, &mut p_noise);
                    self.exc_queue.push_back(p_harm);
                    self.exc_noise_queue.push_back(p_noise);
                } else {
                    let mut patch = vec![0.0f32; hop];
                    hns.push_frame(f0_hz, vuv_t, &mut patch);
                    self.exc_queue.push_back(patch);
                }
            }
        }
        // Shift first `la` frames of the utterance into `voc_in_h` without emitting yet;
        // on `done_now`, append `voc_la_primed` zero frames to flush the final `la` frames bit-exact!
        let need_prime = la.saturating_sub(self.voc_la_primed);
        let prime_now = need_prime.min(valid_100);
        if prime_now > 0 {
            let km1 = m.vocos.in_conv.k - 1;
            if prime_now >= km1 {
                self.voc_in_h.copy_from_slice(
                    &self.ws.voc_in[(prime_now - km1) * voc_channels..prime_now * voc_channels],
                );
            } else {
                self.voc_in_h
                    .copy_within(prime_now * voc_channels..km1 * voc_channels, 0);
                self.voc_in_h[(km1 - prime_now) * voc_channels..km1 * voc_channels]
                    .copy_from_slice(&self.ws.voc_in[..prime_now * voc_channels]);
            }
            self.voc_la_primed += prime_now;
        }
        let mut emit_in = valid_100 - prime_now;
        if done_now && self.voc_la_primed > 0 {
            let z_start = valid_100 * voc_channels;
            let z_end = (valid_100 + self.voc_la_primed) * voc_channels;
            self.ws.voc_in[z_start..z_end].fill(0.0);
            emit_in += self.voc_la_primed;
            self.voc_la_primed = 0;
        }

        if let Some(profile) = &mut self.vocoder_profile {
            profile.input_pack_ms += t0_voc.elapsed().as_secs_f64() * 1000.0;
        }
        let emit_out = self.run_vocos_trunk_and_heads(prime_now, emit_in, done_now);
        let vocos_ms = t0_voc.elapsed().as_secs_f64() * 1000.0;

        // 7. Portable 0-ULP IRFFT + exact Hann OLA + optional Tier-0 Broadcast Post-Processor
        let t0_istft = Instant::now();
        self.synthesize_vocos_frames(emit_out, done_now);
        pcm_out.clear();
        if let Some(pp) = &mut self.post_proc {
            self.ws.post_f32.clear();
            pp.process_chunk_f32(&self.ws.pcm_f32, &mut self.ws.post_f32);
            if done_now {
                pp.flush_f32(&mut self.ws.post_f32);
            }
            pp.f32_to_pcm16(&self.ws.post_f32, pcm_out);
        } else {
            if self.v5_fade_in_samples > 1 {
                self.apply_v5_chunk0_fade_in();
            }
            PortableIstft512::f32_to_pcm16(&self.ws.pcm_f32, pcm_out);
        }
        let istft_ms = t0_istft.elapsed().as_secs_f64() * 1000.0;

        // Compact x25_queue periodically so long conversations stay bounded in RAM.
        if self.x25_head >= 64 {
            let drain_elems = self.x25_head * d_dec;
            self.x25_queue.drain(..drain_elems);
            self.x25_head = 0;
        }

        let cur_idx = self.chunk_idx;
        self.chunk_idx += 1;
        Some((cur_idx, n25, acoustic_ms, vocos_ms, istft_ms))
    }

    /// Convenience wrapper returning an owned `ChunkOutput`.
    pub fn poll_chunk(&mut self) -> Option<ChunkOutput> {
        let hop = self.engine.model.arch.vocos.effective_hop_samples();
        let mut pcm = Vec::with_capacity(self.schedule.max_step() * 4 * hop + 1024);
        let mut mel_raw = Vec::with_capacity(
            self.schedule.max_step() * 4 * self.engine.model.arch.acoustic.n_mels,
        );
        let (chunk_idx, chunk_frames_25, acoustic_ms, vocos_ms, istft_ms) =
            self.poll_chunk_into(&mut pcm, &mut mel_raw)?;
        Some(ChunkOutput {
            chunk_idx,
            chunk_frames_25,
            pcm,
            mel_raw,
            acoustic_ms,
            vocos_ms,
            istft_ms,
        })
    }

    /// Legacy alias for `poll_chunk`.
    pub fn next_chunk(&mut self) -> Option<ChunkOutput> {
        self.poll_chunk()
    }
}

impl XsrEngine {
    pub fn sample_rate(&self) -> u32 {
        self.model.arch.vocos.effective_sample_rate()
    }

    pub fn load(dir: &Path, isa: Isa, prec: Precision, verify: bool) -> Result<Self, XsrError> {
        if !isa.is_available() {
            return Err(XsrError::Unsupported(format!(
                "ISA {} unavailable",
                isa.name()
            )));
        }
        let model = Arc::new(XsrModel::load(dir, prec, verify)?);
        let ac = &model.arch.acoustic;
        if ac.v4_textplan {
            if ac.vocab_size != V4_VOCAB_SIZE {
                return Err(XsrError::Format(
                    "incompatible v4 textplan vocabulary".into(),
                ));
            }
        } else if ac.v3_textplan {
            if ac.vocab_size != V3_VOCAB_SIZE {
                return Err(XsrError::Format(
                    "incompatible v3 textplan vocabulary".into(),
                ));
            }
        } else if ac.punctuation_prosody && ac.vocab_size != PROSODY_VOCAB_SIZE {
            return Err(XsrError::Format(
                "incompatible punctuation vocabulary".into(),
            ));
        }
        let g2p = Arc::new(
            LexiconG2P::from_tsv(&dir.join("lexicon.tsv"))?
                .with_punctuation_prosody(ac.punctuation_prosody)
                .with_v3_textplan(ac.v3_textplan)
                .with_v4_textplan(ac.v4_textplan),
        );
        Ok(Self {
            model,
            g2p,
            isa,
            precision: prec,
        })
    }

    /// Create an incremental dual-streaming synthesizer using intuitive `speed` (`1.25` = 25% faster).
    pub fn create_stream_with_speed(
        &self,
        speaker: usize,
        schedule: ChunkSchedule,
        speed: f32,
    ) -> Result<XsrStream, XsrError> {
        let dur_scale = speed_to_dur_scale(speed)?;
        self.create_stream(speaker, schedule, dur_scale)
    }

    /// Create an incremental dual-streaming synthesizer (`push_text` / `poll_chunk` / `finish_text`).
    pub fn create_stream(
        &self,
        speaker: usize,
        schedule: ChunkSchedule,
        dur_scale: f32,
    ) -> Result<XsrStream, XsrError> {
        self.create_stream_with_text_chunk(
            speaker,
            schedule,
            self.model.arch.acoustic.text_enc.chunk,
            dur_scale,
        )
    }

    pub fn create_stream_with_text_chunk(
        &self,
        speaker: usize,
        schedule: ChunkSchedule,
        text_chunk: usize,
        dur_scale: f32,
    ) -> Result<XsrStream, XsrError> {
        let m = &self.model;
        let ac = &m.arch.acoustic;
        if speaker >= ac.num_speakers {
            return Err(XsrError::Shape(format!(
                "speaker {speaker} >= num_speakers {}",
                ac.num_speakers
            )));
        }
        let spk = &m.spk_emb[speaker * ac.d_spk..(speaker + 1) * ac.d_spk];
        let d_txt = ac.text_enc.d_model;
        let d_dec = ac.decoder.d_model;
        let txt_state = TrunkState::new(&m.text_enc, self.isa, Some(spk), text_chunk.max(16));
        let dec_state =
            TrunkState::new(&m.decoder, self.isa, Some(spk), schedule.max_step().max(16));
        let flow_dw_h = m
            .flow_refiner
            .as_ref()
            .map(|fr| {
                (0..fr.flow_steps)
                    .map(|_| {
                        fr.blocks
                            .iter()
                            .map(|b| {
                                let pad_l =
                                    ((b.dw.k - 1) * b.dilation.max(1)).saturating_sub(b.lookahead);
                                vec![0.0f32; pad_l * b.dw.d]
                            })
                            .collect()
                    })
                    .collect()
            })
            .unwrap_or_default();
        let clause_plan_h = m
            .clause_plan_flow
            .as_ref()
            .map(|cpf| {
                (0..cpf.steps)
                    .map(|_| {
                        [
                            vec![0.0f32; (cpf.blk1.dw.k - 1) * cpf.blk1.dw.d],
                            vec![0.0f32; (cpf.blk2.dw.k - 1) * cpf.blk2.dw.d],
                        ]
                    })
                    .collect()
            })
            .unwrap_or_default();
        let post_h = m
            .postnet
            .as_ref()
            .map(|pn| {
                pn.convs
                    .iter()
                    .map(|c| vec![0.0f32; (c.k - 1) * c.c_in])
                    .collect()
            })
            .unwrap_or_default();
        let voc_dw_h = m
            .vocos
            .blocks
            .iter()
            .map(|b| vec![0.0f32; (b.dw.k - 1) * b.dw.d])
            .collect();
        let voc_blk_la_primed = vec![false; m.vocos.blocks.len()];
        let voc_blk_res_delay = m
            .vocos
            .blocks
            .iter()
            .map(|b| {
                if b.lookahead > 0 {
                    vec![0.0f32; b.dw.d]
                } else {
                    Vec::new()
                }
            })
            .collect();

        // Pre-warm workspace to max schedule chunk so steady-state `poll_chunk_into` does 0 allocs!
        let mut ws = StreamWorkspace::default();
        let vc = &m.arch.vocos;
        let max_n25 = schedule.max_step();
        let max_n100 = max_n25 * 4;
        ws.pcm_f32
            .reserve(max_n100 * vc.effective_hop_samples() + vc.effective_win_samples());
        let hns = if vc.use_hns {
            let nh = if vc.hns_harmonics == 0 {
                48
            } else {
                vc.hns_harmonics
            };
            Some(
                CausalHarmonicSource::new(
                    vc.effective_sample_rate(),
                    vc.effective_hop_samples(),
                    nh,
                )
                .with_smooth_gv_ramp(vc.smooth_gv_ramp),
            )
        } else {
            None
        };
        let is_v6 = vc.is_source_true_v6();
        let v6_hns_synth = if is_v6 {
            let nh = if vc.hns_harmonics == 0 {
                48
            } else {
                vc.hns_harmonics
            };
            Some(
                CausalHarmonicSource::new(
                    vc.effective_sample_rate(),
                    vc.effective_hop_samples(),
                    nh,
                )
                .with_smooth_gv_ramp(vc.smooth_gv_ramp),
            )
        } else {
            None
        };
        let dur_flow_h = m
            .dur_flow
            .as_ref()
            .map(|df| {
                (0..df.steps)
                    .map(|_| {
                        [
                            vec![0.0f32; (df.blk1.dw.k - 1) * df.blk1.dw.d],
                            vec![0.0f32; (df.blk2.dw.k - 1) * df.blk2.dw.d],
                        ]
                    })
                    .collect()
            })
            .unwrap_or_default();
        let pros_flow_h = m
            .prosody_flow
            .as_ref()
            .map(|pf| {
                (0..pf.steps)
                    .map(|_| {
                        pf.blocks
                            .iter()
                            .map(|b| vec![0.0f32; (b.dw.k - 1) * b.dw.d])
                            .collect()
                    })
                    .collect()
            })
            .unwrap_or_default();
        let is_v5 = vc.is_source_true_v5();
        let is_v4 = vc.is_four_comp_v4();
        let is_v3 = vc.is_three_comp_v3();
        let erb_table = if is_v6
            || (is_v5 && (vc.effective_n_erb_noise() != 96 || vc.effective_stft_sub_hops() > 1))
        {
            PortableIstft::build_smooth_erb128_to_bin_table(
                vc.effective_n_erb_noise(),
                vc.n_bins,
                vc.effective_sample_rate(),
            )
        } else if is_v5 || is_v4 {
            PortableIstft::build_hybrid_erb96_to_bin_table(
                vc.effective_n_erb_noise(),
                vc.n_bins,
                vc.effective_sample_rate(),
            )
        } else if is_v3 {
            PortableIstft::build_erb_to_bin_table(
                vc.effective_n_erb_noise(),
                vc.n_bins,
                vc.effective_sample_rate(),
            )
        } else {
            Vec::new()
        };
        let v5_erb_inv_w_sum = if is_v5 {
            PortableIstft::build_erb_inv_w_sum(vc.effective_n_erb_noise(), &erb_table)
        } else {
            Vec::new()
        };
        let cep_orders = vc.effective_cepstral_orders();
        let v6_hf_band_mask = if is_v6 && cep_orders == 0 {
            PortableIstft::build_hf_band_mask(vc.n_bins, vc.effective_sample_rate())
        } else {
            Vec::new()
        };
        let v6_cep_lifter = if vc.is_cepstral_flat_v1() {
            PortableIstft::build_cepstral_lifter(cep_orders)
        } else {
            Vec::new()
        };
        let v6_hilbert_tables = if vc.is_hilbert_logm_v1() {
            Some(PortableIstft::build_hilbert_logm_tables(
                vc.effective_harm_bins(),
                cep_orders,
                vc.effective_fft_size(),
            ))
        } else {
            None
        };
        let hilb_hb = if v6_hilbert_tables.is_some() {
            vc.effective_harm_bins()
        } else {
            0
        };
        let hilb_erb = if v6_hilbert_tables.is_some() {
            vc.effective_n_erb_noise()
        } else {
            0
        };
        let istft_hop = vc.effective_istft_hop();
        let pad_l_v3 = if is_v5 || is_v4 || is_v3 {
            (vc.effective_win_samples() - istft_hop) / 2
        } else {
            0
        };
        let mut v4_burst_ring = VecDeque::new();
        if is_v4 || vc.has_v6_burst_head() {
            v4_burst_ring.reserve(pad_l_v3 + 16 * vc.effective_hop_samples());
            for _ in 0..pad_l_v3 {
                v4_burst_ring.push_back(0.0f32);
            }
        }
        let mut v6_sub_env_ring = VecDeque::new();
        if vc.has_sub_frame_gate() {
            v6_sub_env_ring.reserve(pad_l_v3 + 16 * vc.effective_hop_samples());
            for _ in 0..pad_l_v3 {
                v6_sub_env_ring.push_back(1.0f32);
            }
        }
        let exc_win_ring = if vc.is_hns_spectral_residual() {
            vec![0.0f32; vc.effective_win_samples()]
        } else {
            Vec::new()
        };
        let post_proc = m.arch.post.as_ref().and_then(|p| {
            if p.hpf_hz > 0.0 || p.voice_gain_db != 0.0 || p.tpdf_dither {
                // For `source_true_v5` ONLY, enforce causal >=8 ms chunk-0 fade-in (v1..v4 untouched!).
                let fade_in_ms = if is_v5 {
                    if p.fade_in_ms > 0.0 {
                        p.fade_in_ms.max(8.0)
                    } else {
                        8.0
                    }
                } else {
                    p.fade_in_ms
                };
                Some(BroadcastPostProcessor::new(
                    vc.effective_sample_rate(),
                    p.hpf_hz,
                    p.voice_gain_db,
                    p.limiter_ceiling_dbtp,
                    fade_in_ms,
                    p.fade_out_ms,
                    p.tpdf_dither,
                ))
            } else {
                None
            }
        });
        let v5_fade_in_samples = if is_v5 && post_proc.is_none() {
            ((f64::from(vc.effective_sample_rate()) * 8.0 / 1000.0).round()) as usize
        } else {
            0
        };
        let dur_h1 = m
            .dur_pred
            .as_ref()
            .map(|dp| vec![0.0; (dp.c1.k - 1) * d_txt])
            .unwrap_or_default();
        let dur_h2 = m
            .dur_pred
            .as_ref()
            .map(|dp| vec![0.0; (dp.c2.k - 1) * d_txt])
            .unwrap_or_default();
        let pros_h1 = m
            .prosody_pred
            .as_ref()
            .map(|pp| vec![0.0; (pp.c1.k - 1) * d_dec])
            .unwrap_or_default();
        let pros_h2 = m
            .prosody_pred
            .as_ref()
            .map(|pp| vec![0.0; (pp.c2.k - 1) * d_dec])
            .unwrap_or_default();

        Ok(XsrStream {
            engine: self.clone(),
            speaker,
            dur_scale,
            dur_err_carry: 0.0,
            max_lead_sil_frames: 0,
            seen_speech_phone: false,
            schedule,
            chunk_idx: 0,
            text_chunk,
            prosody_temp: 0.78,
            flow_rng_plan: 0x94C2_45A5,
            flow_rng_dur: 0x5853_5233,
            flow_rng_pros: 0xF68A_CCEC,
            flow_rng_mel: 0xD79D_CE48,
            flow_rng_breath: 0x0D58_4566,
            text_buf: IncrementalTextBuffer::new(),
            first_commit_at: None,
            phone_queue: VecDeque::with_capacity(64),
            txt_state,
            clause_plan_h,
            dur_h1,
            dur_h2,
            dur_flow_h,
            lr_carry_100: Vec::with_capacity(4 * (d_txt + 2)),
            x25_queue: Vec::with_capacity(256 * d_dec),
            x25_head: 0,
            len_100_total: 0,
            frames_100_emitted: 0,
            text_finished: false,
            audio_finished: false,
            dec_state,
            pros_h1,
            pros_h2,
            pros_flow_h,
            prev_lf0_z_100: 0.0,
            has_prev_lf0_100: false,
            up_h1: vec![0.0; (m.up_stem.dw1.k - 1) * ac.d_up],
            up_h2: vec![0.0; (m.up_stem.dw2.k - 1) * ac.d_up],
            flow_dw_h,
            post_h,
            voc_in_h: vec![0.0; (m.vocos.in_conv.k - 1) * m.vocos.in_conv.c_in],
            voc_la_primed: 0,
            voc_dw_h,
            voc_blk_la_primed,
            voc_blk_res_delay,
            hns,
            v6_hns_synth,
            exc_queue: VecDeque::with_capacity(8),
            exc_noise_queue: VecDeque::with_capacity(8),
            exc_win_ring,
            erb_table,
            v3_pending_specs_flat: Vec::with_capacity(16 * 3000),
            v3_exc_harm_hist: vec![0.0f32; pad_l_v3],
            v3_exc_noise_hist: vec![0.0f32; pad_l_v3],
            v4_exc_harm_flat: Vec::with_capacity(68 * vc.effective_hop_samples()),
            v4_exc_harm_head: 0,
            v6_exc_mid_flat: Vec::new(),
            v6_exc_mid_head: 0,
            v4_exc_noise_flat: Vec::with_capacity(68 * vc.effective_hop_samples()),
            v4_exc_noise_head: 0,
            v4_exc_c1_flat: Vec::with_capacity(68 * vc.effective_hop_samples()),
            v4_exc_c1_head: 0,
            v4_exc_s1_flat: Vec::with_capacity(68 * vc.effective_hop_samples()),
            v4_exc_s1_head: 0,
            v4_frame_meta_queue: VecDeque::with_capacity(68),
            v6_frame_params_queue: VecDeque::with_capacity(if is_v6 { 68 } else { 0 }),
            v6_exc_noise_hf_hist: if is_v6 && cep_orders == 0 {
                vec![0.0f32; pad_l_v3]
            } else {
                Vec::new()
            },
            v6_hf_active_spans: VecDeque::new(),
            v6_hf_pushed_samples: pad_l_v3,
            v6_hf_win_start: 0,
            v6_hf_band_mask,
            v6_cep_lifter,
            v6_hilbert_tables,
            v6_hilbert_has_prev: false,
            v6_hilbert_prev_lm: vec![0.0f32; hilb_hb],
            v6_hilbert_prev_ph: vec![0.0f32; hilb_hb],
            v6_hilbert_prev_g: vec![0.0f32; hilb_erb],
            v6_hilbert_cur_lm: vec![0.0f32; hilb_hb],
            v6_hilbert_cur_ph: vec![0.0f32; hilb_hb],
            v6_sub_env_ring,
            v6_sub_env_prev: 1.0,
            v4_pending_g_erb: Vec::with_capacity(16 * 96),
            v4_pending_meta: Vec::with_capacity(16),
            v4_prev_g_erb: Vec::new(),
            v4_has_prev_g_erb: false,
            v4_burst_ring,
            v5_erb_inv_w_sum,
            v5_fade_in_samples,
            v5_samples_emitted: 0,
            istft: PortableIstft::new(
                vc.effective_fft_size(),
                vc.effective_win_samples(),
                istft_hop,
                vc.periodic_hann,
                vc.soft_cubic_head,
            )
            .with_sqrt_hann(vc.sqrt_hann)
            .with_zero_dc_bin(vc.zero_dc_bin),
            post_proc,
            ws,
            text_ms: 0.0,
            vocoder_profile: None,
            duration_trace: None,
        })
    }

    pub fn synthesize_scheduled_with_lead_sil(
        &self,
        text: &str,
        speaker: usize,
        schedule: ChunkSchedule,
        dur_scale: f32,
        max_lead_sil_ms: usize,
    ) -> Result<SynthOutput, XsrError> {
        let mut st = self.create_stream(speaker, schedule, dur_scale)?;
        if max_lead_sil_ms > 0 {
            st.set_max_lead_sil_ms(max_lead_sil_ms);
        }
        st.push_text(text)?;
        st.finish_text()?;
        let vc = &self.model.arch.vocos;
        let hop = vc.effective_hop_samples();
        let sr = vc.effective_sample_rate();
        let mut pcm = Vec::new();
        let mut mel_raw = Vec::new();
        let mut pcm_tmp = Vec::with_capacity(16 * 4 * hop + vc.effective_win_samples());
        let mut mel_tmp = Vec::with_capacity(16 * 4 * self.model.arch.acoustic.n_mels);
        let (mut ac_ms, mut voc_ms, mut is_ms) = (0.0, 0.0, 0.0);
        let mut ttfa_ms = 0.0;
        let mut first = true;
        while let Some((_ci, _n25, a, v, i)) = st.poll_chunk_into(&mut pcm_tmp, &mut mel_tmp) {
            if first && !pcm_tmp.is_empty() {
                ttfa_ms = st.text_ms + a + v + i;
                first = false;
            }
            pcm.extend_from_slice(&pcm_tmp);
            mel_raw.extend_from_slice(&mel_tmp);
            ac_ms += a;
            voc_ms += v;
            is_ms += i;
        }
        let total_ms = st.text_ms + ac_ms + voc_ms + is_ms;
        let audio_s = pcm.len() as f64 / f64::from(sr);
        let rtf_speed = if total_ms > 0.0 {
            audio_s / (total_ms / 1000.0)
        } else {
            0.0
        };
        Ok(SynthOutput {
            pcm,
            n_mel_frames: mel_raw.len() / self.model.arch.acoustic.n_mels,
            mel_raw,
            timings: SynthTimings {
                text_ms: st.text_ms,
                acoustic_ms: ac_ms,
                vocos_ms: voc_ms,
                istft_ms: is_ms,
                total_ms,
                ttfa_ms,
                audio_s,
                rtf_speed,
            },
        })
    }

    pub fn synthesize_scheduled(
        &self,
        text: &str,
        speaker: usize,
        schedule: ChunkSchedule,
        dur_scale: f32,
    ) -> Result<SynthOutput, XsrError> {
        self.synthesize_scheduled_with_lead_sil(text, speaker, schedule, dur_scale, 0)
    }

    /// Synthesize text with intuitive `speed` (`1.25` = 25% faster, valid `[0.50, 2.00]`).
    pub fn synthesize_with_speed(
        &self,
        text: &str,
        speaker: usize,
        schedule: ChunkSchedule,
        speed: f32,
    ) -> Result<SynthOutput, XsrError> {
        let dur_scale = speed_to_dur_scale(speed)?;
        self.synthesize_scheduled(text, speaker, schedule, dur_scale)
    }

    pub fn synthesize(
        &self,
        text: &str,
        speaker: usize,
        chunk25: usize,
        dur_scale: f32,
    ) -> Result<SynthOutput, XsrError> {
        self.synthesize_scheduled(text, speaker, ChunkSchedule::fixed(chunk25), dur_scale)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dw_dilated_causal_stream_simd_equals_scalar_bit_exact() {
        let isa = Isa::detect();
        for &(d, k, dilation) in &[
            (192usize, 5usize, 1usize),
            (192, 5, 2),
            (192, 5, 4),
            (133, 5, 2),
        ] {
            let dw = DwConv1d {
                w: (0..k * d)
                    .map(|i| (((i * 37 + 11) % 257) as f32 / 128.0) - 1.0)
                    .collect(),
                b: (0..d).map(|i| (i as f32) * 0.003 - 0.2).collect(),
                d,
                k,
            };
            let hist_len = (k - 1) * dilation;
            let mut h_s = vec![0.0f32; hist_len * d];
            let mut h_v = vec![0.0f32; hist_len * d];
            for &rows in &[3usize, 7, 16, 2, 19] {
                let x: Vec<f32> = (0..rows * d)
                    .map(|i| (((i * 61 + rows * 17) % 509) as f32 / 254.0) - 1.0)
                    .collect();
                let mut out_s = vec![0.0f32; rows * d];
                let mut out_v = vec![0.0f32; rows * d];
                run_dw_dilated_causal_stream(
                    Isa::Scalar,
                    &dw,
                    dilation,
                    &x,
                    rows,
                    &mut h_s,
                    &mut out_s,
                );
                run_dw_dilated_causal_stream(isa, &dw, dilation, &x, rows, &mut h_v, &mut out_v);
                for i in 0..rows * d {
                    assert_eq!(
                        out_s[i].to_bits(),
                        out_v[i].to_bits(),
                        "dw_dilated stream mismatch (d={d}, dil={dilation}, rows={rows}, i={i})"
                    );
                }
                for i in 0..hist_len * d {
                    assert_eq!(h_s[i].to_bits(), h_v[i].to_bits(), "hist mismatch at {i}");
                }
            }
        }
    }

    #[test]
    fn elastic_phone_classification_matches_python() {
        assert!(is_elastic_pause(SIL_ID));
        assert!(is_elastic_pause(SP_SHORT_ID));
        assert!(is_elastic_pause(SP_LONG_ID));
        assert!(is_elastic_pause(VOCAB_SIZE));
        assert!(is_elastic_pause(PT_DECL_ID));
        assert!(!is_elastic_pause(6)); // AA0
        assert!(is_elastic_vowel(6)); // AA0
        assert!(is_elastic_vowel(7)); // AA1
        assert!(is_elastic_vowel(8)); // AA2
                                      // "B" is at index 24 -> consonant (not vowel, not pause)
        assert_eq!(SYMBOLS[24], "B");
        assert!(!is_elastic_vowel(24));
        assert!(!is_elastic_pause(24));
    }

    #[test]
    fn elastic_duration_excludes_zero_dur_structural_tokens_and_v6_classes() {
        let ac_json = r#"{
            "vocab_size": 100, "num_speakers": 1, "d_spk": 64, "n_mels": 128,
            "d_up": 256, "d_post": 192, "postnet_layers": 0,
            "causal_dur_pred": true, "punctuation_prosody": true,
            "use_flow_refiner": true, "flow_steps": 4, "flow_dim": 256, "flow_layers": 4,
            "refiner_lookahead": 1, "learned_rate_elastic": true, "breath_timbre_dim": 4,
            "v4_textplan": true, "rate_aware_elastic": true,
            "text_enc": {
                "d_model": 256, "n_heads": 4, "kv_heads": 2, "ffn_mult": 3, "ffn_act": "silu",
                "conv_kernel": 7, "chunk": 16, "left_context": 32, "dropout": 0.0,
                "norm_affine": true, "qk_rmsnorm": true, "layer_scale_init": 0.1,
                "family": "conformer", "n_blocks": 4, "lower_blocks": 0, "middle_blocks": 0,
                "final_blocks": 0, "d_spk": 64
            },
            "decoder": {
                "d_model": 384, "n_heads": 6, "kv_heads": 2, "ffn_mult": 3, "ffn_act": "silu",
                "conv_kernel": 7, "chunk": 16, "left_context": 64, "dropout": 0.0,
                "norm_affine": true, "qk_rmsnorm": true, "layer_scale_init": 0.1,
                "family": "conformer", "n_blocks": 6, "lower_blocks": 0, "middle_blocks": 0,
                "final_blocks": 0, "d_spk": 64
            }
        }"#;
        let ac: xsr_core::manifest::AcousticArch =
            serde_json::from_str(ac_json).expect("parse v6 AcousticArch");
        assert_eq!(ac.flow_dim, 256);
        assert_eq!(ac.refiner_lookahead, 1);
        assert!(ac.learned_rate_elastic);
        assert_eq!(ac.breath_timbre_dim, 4);
        assert_eq!(ac.decoder.ffn_mult, 3);
        // Verify zero-duration structural tokens match Python `acoustic.py` 1:1
        for pid in PT_DECL_ID..=PT_UNK_ID {
            assert!(is_zero_dur_structural(&ac, pid));
        }
        for pid in [QUOTE_OPEN_ID, QUOTE_CLOSE_ID, EMPH_ID, CONTRAST_ID] {
            assert!(is_zero_dur_structural(&ac, pid));
        }
        assert!(!is_zero_dur_structural(&ac, SIL_ID));
        assert!(!is_zero_dur_structural(&ac, SP_SHORT_ID));
        assert!(!is_zero_dur_structural(&ac, SP_LONG_ID));
        assert!(!is_zero_dur_structural(&ac, BREATH_ID));
        assert!(!is_zero_dur_structural(&ac, 6)); // AA0

        // Simulate elastic renorm with structural tokens present: adding structural tokens
        // with arbitrary raw duration MUST NOT perturb renorm of real phones!
        let phones_no_struct = [6usize, 24, SP_SHORT_ID, 7, 24];
        let raw_no_struct = [10.0f32, 6.0, 20.0, 12.0, 5.0];
        let phones_with_struct = [
            PT_DECL_ID,
            EMPH_ID,
            6,
            24,
            QUOTE_OPEN_ID,
            SP_SHORT_ID,
            7,
            24,
            QUOTE_CLOSE_ID,
        ];
        let raw_with_struct = [8.5f32, 7.2, 10.0, 6.0, 9.1, 20.0, 12.0, 5.0, 4.4];

        for &dur_scale in &[1.0f32 / 0.75, 1.0f32 / 1.25, 1.0f32 / 1.50, 1.0f32 / 1.80] {
            let calc_renorm = |phones: &[usize], raws: &[f32]| -> f32 {
                let mut sum_raw = 0.0f32;
                let mut sum_el = 0.0f32;
                for (&pid, &r) in phones.iter().zip(raws.iter()) {
                    if is_zero_dur_structural(&ac, pid) {
                        continue;
                    }
                    let exp = if is_elastic_pause(pid) {
                        1.45
                    } else if is_elastic_vowel(pid) {
                        1.15
                    } else {
                        0.72
                    };
                    sum_raw += r;
                    sum_el += r * dur_scale.powf(exp);
                }
                (sum_raw * dur_scale) / sum_el.max(1e-6)
            };
            let r1 = calc_renorm(&phones_no_struct, &raw_no_struct);
            let r2 = calc_renorm(&phones_with_struct, &raw_with_struct);
            assert_eq!(
                r1.to_bits(),
                r2.to_bits(),
                "structural tokens leaked into elastic renorm"
            );
        }

        // Verify v6 6-class elastic boundary mapping
        assert_eq!(elastic_class_v6(24), 0); // consonant
        assert_eq!(elastic_class_v6(6), 1); // vowel AA0
        assert_eq!(elastic_class_v6(SP_SHORT_ID), 2); // comma_short
        assert_eq!(elastic_class_v6(SP_LONG_ID), 3); // sentence_long
        assert_eq!(elastic_class_v6(B_PARAGRAPH_ID), 4); // paragraph
        assert_eq!(elastic_class_v6(SIL_ID), 5); // breath_sil
        assert_eq!(elastic_class_v6(BREATH_ID), 5);
        assert_eq!(elastic_class_v6(BREATH_SOFT_ID), 5);
    }

    #[test]
    fn dw_dilated_lookahead_stream_matches_offline_pad_3_1_bit_exact() {
        let isa = Isa::detect();
        let d = 64usize;
        let k = 5usize;
        let dilation = 1usize;
        let lookahead = 1usize;
        let pad_l = (k - 1) * dilation - lookahead; // 3
        let dw = DwConv1d {
            w: (0..k * d)
                .map(|i| (((i * 29 + 7) % 199) as f32 / 99.0) - 1.0)
                .collect(),
            b: (0..d).map(|i| (i as f32) * 0.01 - 0.3).collect(),
            d,
            k,
        };
        let rows = 12usize;
        let x: Vec<f32> = (0..rows * d)
            .map(|i| (((i * 53 + 13) % 311) as f32 / 155.0) - 1.0)
            .collect();
        let mut h_s = vec![0.0f32; pad_l * d];
        let mut h_v = vec![0.0f32; pad_l * d];
        let mut out_s = vec![0.0f32; rows * d];
        let mut out_v = vec![0.0f32; rows * d];
        run_dw_dilated_lookahead_stream(
            Isa::Scalar,
            &dw,
            dilation,
            lookahead,
            &x,
            rows,
            &mut h_s,
            &mut out_s,
        );
        run_dw_dilated_lookahead_stream(
            isa, &dw, dilation, lookahead, &x, rows, &mut h_v, &mut out_v,
        );
        for i in 0..rows * d {
            assert_eq!(
                out_s[i].to_bits(),
                out_v[i].to_bits(),
                "lookahead SIMD mismatch at {i}"
            );
        }
        // Check exact reference formula: pad_l=3 on left, pad_r=1 zero on right of chunk
        for t in 0..rows {
            for c in 0..d {
                let mut acc = dw.b[c];
                for p in 0..k {
                    let src_idx = (t as isize) + (p as isize) - (pad_l as isize);
                    let xv = if src_idx >= 0 && (src_idx as usize) < rows {
                        x[(src_idx as usize) * d + c]
                    } else {
                        0.0
                    };
                    acc += xv * dw.w[p * d + c];
                }
                assert!(
                    (out_s[t * d + c] - acc).abs() < 1e-5,
                    "ref mismatch at t={t} c={c}: got {}, exp {acc}",
                    out_s[t * d + c]
                );
            }
        }
    }

    #[test]
    fn speed_to_dur_scale_validates_bounds() {
        assert!((speed_to_dur_scale(1.0).expect("1.0 valid") - 1.0).abs() < 1e-6);
        assert!((speed_to_dur_scale(1.25).expect("1.25 valid") - 0.8).abs() < 1e-6);
        assert!((speed_to_dur_scale(0.50).expect("0.50 valid") - 2.0).abs() < 1e-6);
        assert!((speed_to_dur_scale(2.00).expect("2.00 valid") - 0.5).abs() < 1e-6);

        for bad in [0.0, -1.0, 0.49, 2.01, f32::NAN, f32::INFINITY] {
            assert!(speed_to_dur_scale(bad).is_err(), "expected err for {bad}");
        }
    }

    #[test]
    fn speed_1_0_is_bit_identical_and_faster_shortens_monotonically() {
        let model_dir = std::env::var_os("XSR_TEST_MODEL")
            .map(std::path::PathBuf::from)
            .or_else(|| {
                std::env::var_os("HOME")
                    .map(|h| std::path::PathBuf::from(h).join(".local/share/xsr/model"))
            });
        let Some(dir) = model_dir.filter(|p| p.join("MANIFEST.json").is_file()) else {
            return;
        };
        let eng = XsrEngine::load(&dir, Isa::detect(), Precision::Int8, true)
            .expect("load local verified model");
        let text = "The quick brown fox jumps over the lazy dog with crystal clarity.";
        let sched = ChunkSchedule::adaptive_default();

        let base = eng
            .synthesize_scheduled(text, 0, sched.clone(), 1.0)
            .expect("baseline synth");
        let s100 = eng
            .synthesize_with_speed(text, 0, sched.clone(), 1.0)
            .expect("speed 1.0 synth");
        assert_eq!(base.pcm, s100.pcm, "speed=1.0 must be 0-ULP bit-identical");

        let s075 = eng
            .synthesize_with_speed(text, 0, sched.clone(), 0.75)
            .expect("speed 0.75 synth");
        let s125 = eng
            .synthesize_with_speed(text, 0, sched.clone(), 1.25)
            .expect("speed 1.25 synth");
        let s150 = eng
            .synthesize_with_speed(text, 0, sched, 1.50)
            .expect("speed 1.50 synth");

        assert!(s075.pcm.len() > s100.pcm.len(), "0.75x should be longer");
        assert!(s100.pcm.len() > s125.pcm.len(), "1.25x should be shorter");
        assert!(s125.pcm.len() > s150.pcm.len(), "1.50x should be shorter");

        let ratio_150 = s100.pcm.len() as f32 / s150.pcm.len() as f32;
        assert!(
            (1.30..=1.65).contains(&ratio_150),
            "1.50x speedup ratio out of expected range: {ratio_150:.3}"
        );
    }

    #[test]
    fn align_word_timestamps_is_monotonic_and_bounded_on_synthetic_trace() {
        let g2p = LexiconG2P::default().with_v4_textplan(true);
        let text = "In 2026, XSR v6.0.0 shipped at 57.2 MiB — paid EUR 240.50 in 50 ms.";
        let (phones, spans) = g2p.encode_with_word_spans(text, true, 1.0);
        let trace: Vec<(usize, usize)> = phones
            .iter()
            .map(|&pid| {
                let d = if (PT_DECL_ID..=PT_UNK_ID).contains(&pid) {
                    0
                } else if pid == SIL_ID {
                    4
                } else {
                    6
                };
                (pid, d)
            })
            .collect();
        let total_frames: usize = trace.iter().map(|&(_, d)| d).sum();
        let sr = 48_000u32;
        let hop = 480usize;
        let win = 1920usize;
        let pcm_len = total_frames * hop + (win - hop);
        let mut pcm = vec![0i16; pcm_len];
        // Put audible energy right after the 4 leading silence frames (+ 15 ms pad_l = 55 ms)
        let onset_idx = 55 * 48;
        for s in pcm.iter_mut().skip(onset_idx).take(4800) {
            *s = 4000;
        }
        let ts = align_word_timestamps(text, &spans, &trace, sr, hop, win, &pcm);
        assert_eq!(ts.sample_rate, sr);
        assert!(!ts.words.is_empty());
        assert_eq!(ts.words.first().map(|w| w.word.as_str()), Some("In"));
        assert_eq!(ts.words.last().map(|w| w.word.as_str()), Some("ms."));
        let mut prev_start = 0.0f64;
        for w in &ts.words {
            assert!(w.start_ms <= w.end_ms, "inverted word {w:?}");
            assert!(w.start_ms >= prev_start, "non-monotonic word {w:?}");
            assert!(
                w.end_ms <= ts.duration_ms + 25.0,
                "end_ms {} exceeds duration_ms {}",
                w.end_ms,
                ts.duration_ms
            );
            prev_start = w.start_ms;
        }
    }

    #[test]
    fn word_timestamps_real_model_monotonic_and_bit_exact_pcm_parity() {
        let workspace_model = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../models/xsr-v6.0.0-jenny-48k");
        let model_dir = std::env::var_os("XSR_TEST_MODEL")
            .map(std::path::PathBuf::from)
            .filter(|p| p.join("MANIFEST.json").is_file())
            .or_else(|| {
                workspace_model
                    .join("MANIFEST.json")
                    .is_file()
                    .then_some(workspace_model)
            });
        let Some(dir) = model_dir else {
            return;
        };
        let eng = XsrEngine::load(&dir, Isa::detect(), Precision::Int8, true)
            .expect("load verified v6 model");
        let text = "Streaming forty-eight kilohertz studio speech on a single CPU core — 57.2 MiB in pure Rust.";
        let sched = ChunkSchedule::adaptive_default();

        // Run WITHOUT duration trace
        let mut st_base = eng
            .create_stream(0, sched.clone(), 1.0)
            .expect("base stream");
        st_base.push_text(text).expect("push base");
        st_base.finish_text().expect("finish base");
        let mut pcm_base = Vec::new();
        while let Some(ch) = st_base.poll_chunk() {
            pcm_base.extend_from_slice(&ch.pcm);
        }

        // Run WITH duration trace
        let mut st_ts = eng.create_stream(0, sched, 1.0).expect("ts stream");
        st_ts.enable_duration_trace();
        st_ts.push_text(text).expect("push ts");
        st_ts.finish_text().expect("finish ts");
        let mut pcm_ts = Vec::new();
        while let Some(ch) = st_ts.poll_chunk() {
            pcm_ts.extend_from_slice(&ch.pcm);
        }

        // 0-ULP bit-exact PCM parity
        assert_eq!(
            pcm_base, pcm_ts,
            "enable_duration_trace() must produce 0-ULP bit-exact PCM"
        );

        let ts = st_ts
            .word_timestamps(text, &pcm_ts)
            .expect("compute word timestamps");
        assert_eq!(ts.text, text);
        assert_eq!(ts.sample_rate, 48_000);
        assert!(!ts.words.is_empty());
        assert_eq!(ts.words[0].word, "Streaming");
        assert_eq!(ts.words.last().map(|w| w.word.as_str()), Some("Rust."));
        let expected_words: Vec<&str> = text
            .split_whitespace()
            .filter(|w| *w != "\u{2014}")
            .collect();
        let got_words: Vec<&str> = ts.words.iter().map(|w| w.word.as_str()).collect();
        assert_eq!(got_words, expected_words);

        let mut prev_start = 0.0f64;
        for w in &ts.words {
            assert!(w.start_ms <= w.end_ms, "inverted word {w:?}");
            assert!(w.start_ms >= prev_start, "non-monotonic word {w:?}");
            assert!(
                w.end_ms <= ts.duration_ms + 25.0,
                "end_ms {} exceeds duration_ms {}",
                w.end_ms,
                ts.duration_ms
            );
            prev_start = w.start_ms;
        }
    }
}
