//! Pure-Rust Forward-JSR <-> Reverse-XSR bridge primitives:
//!
//! 1. `PhoneHeadFp32`: Loads JSR's 470 KiB `phone_head.safetensors` (`384 -> 256 -> 71` ARPAbet CTC MLP)
//!    and computes exact frame-level log-probabilities `[T, 71]` on frozen 25 Hz INT8 JSR encoder states.
//! 2. `extract_multiphase_jsr`: Runs JSR's pure-Rust INT8 Conformer at `phases` input shifts (`1` or `4`)
//!    to recover exact **100 Hz (10 ms)** acoustic ARPAbet log-probabilities alongside shift-0 25 Hz
//!    Conformer latents `z_jsr [T_25, d_model]` and the free-decoded BPE transcript + acoustic phones.
//! 3. `ctc_viterbi_force_align`: Exact log-space CTC Viterbi forced alignment mapping `xsr-text` v2
//!    ARPAbet+prosody token sequences directly onto 100 Hz acoustic posteriors and converting spans
//!    cleanly to target `93.75 fps` (`24 kHz / 256`) integer frame durations.
//! 4. Pure-Rust WAV / raw PCM16 loader, 24->16 kHz Kaiser-Sinc resampler helper, and WER/PER scorers.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use ultra_engine::{Engine, Workspace};
use xsr_audio::PolyphaseSincResampler;
use xsr_core::safetensors::LazyTensors;
use xsr_text::SYMBOLS;

/// Exact 71-class JSR `PhoneHead` CTC vocabulary (`0 = <blank>`, `1..=70 = MFA ARPAbet`).
/// Phone rows correspond to `xsr_text::SYMBOLS[6..=75]`.
pub const JSR_PHONE_VOCAB: [&str; 71] = [
    "<blank>", "AA0", "AA1", "AA2", "AE0", "AE1", "AE2", "AH0", "AH1", "AH2", "AO0", "AO1", "AO2",
    "AW0", "AW1", "AW2", "AY0", "AY1", "AY2", "B", "CH", "D", "DH", "EH0", "EH1", "EH2", "ER0",
    "ER1", "ER2", "EY0", "EY1", "EY2", "F", "G", "HH", "IH0", "IH1", "IH2", "IY0", "IY1", "IY2",
    "JH", "K", "L", "M", "N", "NG", "OW0", "OW1", "OW2", "OY0", "OY1", "OY2", "P", "R", "S", "SH",
    "T", "TH", "UH0", "UH1", "UH2", "UW0", "UW1", "UW2", "V", "W", "Y", "Z", "ZH", "spn",
];

/// Map an `xsr-text` v2 token ID into JSR `PhoneHead` class ID (`1..=70`), or `None` for
/// non-spoken tokens (`<pad>`, `<sil>`, `<sp_*>`, `<bos>`, `<eos>`, `<comma>`..`<breath>`).
#[inline]
pub fn xsr_to_jsr_phone_id(xsr_id: usize) -> Option<usize> {
    if (6..=75).contains(&xsr_id) {
        Some(xsr_id - 5)
    } else {
        None
    }
}

/// Returns `true` for pause/silence/punctuation/breath tokens in `xsr-text` v2.
#[inline]
pub fn is_xsr_pause_token(xsr_id: usize) -> bool {
    matches!(xsr_id, 1 | 2 | 3 | 76..=83)
}

/// Compact 2-layer MLP acoustic phoneme head (`d_in -> d_hid -> n_out`, ~470 KiB FP32)
/// matching `/home/ubuntu/jsr/crates/ultra-engine/src/phone_head.rs`.
#[derive(Debug, Clone)]
pub struct PhoneHeadFp32 {
    pub d_in: usize,
    pub d_hid: usize,
    pub n_out: usize,
    fc1_w: Vec<f32>, // [d_hid, d_in]
    fc1_b: Vec<f32>, // [d_hid]
    ln_w: Vec<f32>,  // [d_hid]
    ln_b: Vec<f32>,  // [d_hid]
    fc2_w: Vec<f32>, // [n_out, d_hid]
    fc2_b: Vec<f32>, // [n_out]
}

impl PhoneHeadFp32 {
    pub fn load(path: &Path, expected_d_in: usize) -> Result<Self, String> {
        let st = LazyTensors::open(path).map_err(|e| format!("open {path:?}: {e}"))?;
        let fc1_shape = st
            .shape("fc1.weight")
            .ok_or_else(|| "phone_head missing fc1.weight".to_string())?
            .to_vec();
        let fc2_shape = st
            .shape("fc2.weight")
            .ok_or_else(|| "phone_head missing fc2.weight".to_string())?
            .to_vec();
        if fc1_shape.len() != 2 || fc2_shape.len() != 2 {
            return Err("phone_head weights must be 2D".into());
        }
        let (d_hid, d_in) = (fc1_shape[0], fc1_shape[1]);
        let (n_out, d_hid2) = (fc2_shape[0], fc2_shape[1]);
        if d_in != expected_d_in || d_hid != d_hid2 || n_out != JSR_PHONE_VOCAB.len() {
            return Err(format!(
                "phone_head dims mismatch: fc1={fc1_shape:?} fc2={fc2_shape:?} expected d_in={expected_d_in} n_out=71"
            ));
        }
        let fc1_w = st
            .f32("fc1.weight", &[d_hid, d_in])
            .map_err(|e| e.to_string())?;
        let fc1_b = st.f32("fc1.bias", &[d_hid]).map_err(|e| e.to_string())?;
        let ln_w = st.f32("ln.weight", &[d_hid]).map_err(|e| e.to_string())?;
        let ln_b = st.f32("ln.bias", &[d_hid]).map_err(|e| e.to_string())?;
        let fc2_w = st
            .f32("fc2.weight", &[n_out, d_hid])
            .map_err(|e| e.to_string())?;
        let fc2_b = st.f32("fc2.bias", &[n_out]).map_err(|e| e.to_string())?;
        Ok(Self {
            d_in,
            d_hid,
            n_out,
            fc1_w,
            fc1_b,
            ln_w,
            ln_b,
            fc2_w,
            fc2_b,
        })
    }

    /// Compute frame-level log-probabilities `[n_frames, n_out]` from flattened encoder states `[n_frames, d_in]`.
    pub fn log_probs(&self, enc: &[f32]) -> Vec<f32> {
        let n_frames = enc.len() / self.d_in;
        let mut out = vec![0.0f32; n_frames * self.n_out];
        let mut hid = vec![0.0f32; self.d_hid];

        for t in 0..n_frames {
            let x = &enc[t * self.d_in..(t + 1) * self.d_in];
            // fc1 + SiLU
            let mut mean = 0.0f32;
            for h in 0..self.d_hid {
                let row = &self.fc1_w[h * self.d_in..(h + 1) * self.d_in];
                let mut acc = self.fc1_b[h];
                for i in 0..self.d_in {
                    acc += row[i] * x[i];
                }
                let sig = 1.0f32 / (1.0f32 + (-acc).exp());
                let v = acc * sig;
                hid[h] = v;
                mean += v;
            }
            mean /= self.d_hid as f32;
            let mut var = 0.0f32;
            for &v in &hid {
                let d = v - mean;
                var += d * d;
            }
            let inv_std = 1.0f32 / (var / (self.d_hid as f32) + 1e-5f32).sqrt();
            for h in 0..self.d_hid {
                hid[h] = (hid[h] - mean) * inv_std * self.ln_w[h] + self.ln_b[h];
            }

            // fc2 + log_softmax
            let dst = &mut out[t * self.n_out..(t + 1) * self.n_out];
            let mut max_v = f32::NEG_INFINITY;
            for o in 0..self.n_out {
                let row = &self.fc2_w[o * self.d_hid..(o + 1) * self.d_hid];
                let mut acc = self.fc2_b[o];
                for h in 0..self.d_hid {
                    acc += row[h] * hid[h];
                }
                dst[o] = acc;
                if acc > max_v {
                    max_v = acc;
                }
            }
            let mut sum_exp = 0.0f32;
            for v in dst.iter() {
                sum_exp += (*v - max_v).exp();
            }
            let lse = max_v + sum_exp.ln();
            for v in dst.iter_mut() {
                *v -= lse;
            }
        }
        out
    }

    /// Greedy CTC collapse on `[n_frames, n_out]` log-probabilities returning JSR phone IDs (`1..=70`).
    pub fn greedy_collapse(log_probs: &[f32], n_out: usize) -> Vec<usize> {
        let n_frames = log_probs.len() / n_out;
        let mut out = Vec::new();
        let mut prev = 0usize;
        for t in 0..n_frames {
            let row = &log_probs[t * n_out..(t + 1) * n_out];
            let mut best_i = 0usize;
            let mut best_v = row[0];
            for (i, &v) in row.iter().enumerate().skip(1) {
                if v > best_v {
                    best_v = v;
                    best_i = i;
                }
            }
            if best_i != 0 && best_i != prev {
                out.push(best_i);
            }
            prev = best_i;
        }
        out
    }
}

/// Output from a single utterance pass through JSR (`extract_multiphase_jsr`).
#[derive(Debug, Clone)]
pub struct JsrUtteranceFeatures {
    /// Post-`final_norm` 25 Hz INT8 JSR Conformer latents `[n_frames_25hz * d_model]` (shift 0).
    pub enc_25hz: Vec<f32>,
    pub n_frames_25hz: usize,
    pub d_model: usize,
    /// Interleaved 100 Hz (when `phases == 4`) or 25 Hz (when `phases == 1`) phone log-probs `[n_frames_lp * 71]`.
    pub phone_log_probs: Vec<f32>,
    pub n_frames_lp: usize,
    pub lp_fps: f64,
    /// Free-decoded BPE transcript from shift-0 JSR pass.
    pub bpe_text: String,
    /// Greedy CTC-collapsed acoustic phones (JSR IDs `1..=70`) from shift-0 25 Hz pass.
    pub free_phones: Vec<usize>,
}

/// Run a single shift of `pcm_16k` through frozen INT8 `ultra-engine`, capturing post-`final_norm`
/// 25 Hz encoder states and (optionally) BPE transcript.
fn run_jsr_pass(
    engine: &Engine,
    ws: &mut Workspace,
    pcm_16k: &[i16],
    tap_layer: usize,
    d_model: usize,
    want_text: bool,
) -> Result<(Vec<f32>, String), String> {
    let mut enc_buf: Vec<f32> = Vec::with_capacity((pcm_16k.len() / 640 + 8) * d_model);
    let mut s = engine.create_stream();
    s.accept_i16(pcm_16k).map_err(|e| e.to_string())?;
    s.input_finished();
    let mut tap = |layer: usize, rows: &[f32], width: usize| {
        if layer == tap_layer && width == d_model {
            enc_buf.extend_from_slice(rows);
        }
    };
    while engine
        .decode_tapped(&mut [&mut s], ws, Some(&mut tap))
        .map_err(|e| e.to_string())?
        > 0
    {}
    let txt = if want_text {
        engine.text(&s)
    } else {
        String::new()
    };
    Ok((enc_buf, txt))
}

/// Extract JSR 25 Hz encoder states + 100 Hz (4-phase shifted) or 25 Hz (1-phase) acoustic
/// `PhoneHead` log-probabilities from 16 kHz PCM16 audio.
pub fn extract_multiphase_jsr(
    engine: &Engine,
    ws: &mut Workspace,
    phone_head: &PhoneHeadFp32,
    pcm_16k: &[i16],
    tap_layer: usize,
    d_model: usize,
    phases: usize,
) -> Result<JsrUtteranceFeatures, String> {
    let n_out = phone_head.n_out;
    let (enc0, bpe_text) = run_jsr_pass(engine, ws, pcm_16k, tap_layer, d_model, true)?;
    let n_frames_25hz = enc0.len() / d_model;
    let lp0 = phone_head.log_probs(&enc0);
    let free_phones = PhoneHeadFp32::greedy_collapse(&lp0, n_out);

    if phases <= 1 || pcm_16k.len() < 640 {
        return Ok(JsrUtteranceFeatures {
            enc_25hz: enc0,
            n_frames_25hz,
            d_model,
            phone_log_probs: lp0,
            n_frames_lp: n_frames_25hz,
            lp_fps: 25.0,
            bpe_text,
            free_phones,
        });
    }

    // 4-phase shift: slice `pcm_16k[160 * s ..]` so encoder frame `t` of phase `s` lands on
    // exact 100 Hz mel frame `4 * t + s` (10 ms temporal resolution!).
    let mut phase_lps: [Vec<f32>; 4] = [lp0, Vec::new(), Vec::new(), Vec::new()];
    let mut phase_len: [usize; 4] = [n_frames_25hz, 0, 0, 0];
    for s in 1..4usize {
        let off = 160 * s;
        if off < pcm_16k.len() {
            let (enc_s, _) = run_jsr_pass(engine, ws, &pcm_16k[off..], tap_layer, d_model, false)?;
            let nf = enc_s.len() / d_model;
            phase_len[s] = nf;
            phase_lps[s] = phone_head.log_probs(&enc_s);
        }
    }

    // Total 100 Hz frames spanned by all 4 interleaved phases
    let mut n_100 = 0usize;
    for s in 0..4 {
        if phase_len[s] > 0 {
            n_100 = n_100.max((phase_len[s] - 1) * 4 + s + 1);
        }
    }
    let mut interleaved = vec![0.0f32; n_100 * n_out];
    let mut filled = vec![false; n_100];
    for s in 0..4 {
        for t in 0..phase_len[s] {
            let k = t * 4 + s;
            let src = &phase_lps[s][t * n_out..(t + 1) * n_out];
            interleaved[k * n_out..(k + 1) * n_out].copy_from_slice(src);
            filled[k] = true;
        }
    }
    // Fill any tail gap (at most 1-3 frames) by copying nearest previous valid frame
    for k in 1..n_100 {
        if !filled[k] {
            let prev = interleaved[(k - 1) * n_out..k * n_out].to_vec();
            interleaved[k * n_out..(k + 1) * n_out].copy_from_slice(&prev);
        }
    }

    Ok(JsrUtteranceFeatures {
        enc_25hz: enc0,
        n_frames_25hz,
        d_model,
        phone_log_probs: interleaved,
        n_frames_lp: n_100,
        lp_fps: 100.0,
        bpe_text,
        free_phones,
    })
}

/// Zero-lag multi-tap lookahead frame-occupancy ARPAbet head (`frame_align_head.safetensors`).
///
/// Undoes JSR's causal Conformer delay (~304 ms) by stacking `[h[t + k] for k in offsets_25hz]`
/// (default `[0, 2, 4, 6, 8]`, spanning 0..320 ms) into a compact `1920 -> 256 -> 71` MLP trained
/// with frame-level cross-entropy!
#[derive(Debug, Clone)]
pub struct FrameAlignHeadFp32 {
    pub d_model: usize,
    pub d_in: usize,
    pub d_hid: usize,
    pub n_out: usize,
    pub offsets_25hz: Vec<usize>,
    fc1_w: Vec<f32>,
    fc1_b: Vec<f32>,
    ln_w: Vec<f32>,
    ln_b: Vec<f32>,
    fc2_w: Vec<f32>,
    fc2_b: Vec<f32>,
}

impl FrameAlignHeadFp32 {
    pub fn load(path: &Path, expected_d_model: usize) -> Result<Self, String> {
        let st = LazyTensors::open(path).map_err(|e| format!("open {path:?}: {e}"))?;
        let offsets_25hz: Vec<usize> = st
            .metadata
            .get("offsets_25hz")
            .map(|s| {
                s.split(',')
                    .filter_map(|v| v.trim().parse::<usize>().ok())
                    .collect()
            })
            .filter(|v: &Vec<usize>| !v.is_empty())
            .unwrap_or_else(|| vec![0, 2, 4, 6, 8]);
        let fc1_shape = st
            .shape("fc1.weight")
            .ok_or_else(|| "frame_align_head missing fc1.weight".to_string())?
            .to_vec();
        let fc2_shape = st
            .shape("fc2.weight")
            .ok_or_else(|| "frame_align_head missing fc2.weight".to_string())?
            .to_vec();
        let (d_hid, d_in) = (fc1_shape[0], fc1_shape[1]);
        let (n_out, d_hid2) = (fc2_shape[0], fc2_shape[1]);
        if d_in != expected_d_model * offsets_25hz.len()
            || d_hid != d_hid2
            || n_out != JSR_PHONE_VOCAB.len()
        {
            return Err(format!(
                "frame_align_head dims mismatch: fc1={fc1_shape:?} offsets={offsets_25hz:?} d_model={expected_d_model}"
            ));
        }
        Ok(Self {
            d_model: expected_d_model,
            d_in,
            d_hid,
            n_out,
            offsets_25hz,
            fc1_w: st
                .f32("fc1.weight", &[d_hid, d_in])
                .map_err(|e| e.to_string())?,
            fc1_b: st.f32("fc1.bias", &[d_hid]).map_err(|e| e.to_string())?,
            ln_w: st.f32("ln.weight", &[d_hid]).map_err(|e| e.to_string())?,
            ln_b: st.f32("ln.bias", &[d_hid]).map_err(|e| e.to_string())?,
            fc2_w: st
                .f32("fc2.weight", &[n_out, d_hid])
                .map_err(|e| e.to_string())?,
            fc2_b: st.f32("fc2.bias", &[n_out]).map_err(|e| e.to_string())?,
        })
    }

    pub fn log_probs(&self, enc: &[f32]) -> Vec<f32> {
        let n_frames = enc.len() / self.d_model;
        if n_frames == 0 {
            return Vec::new();
        }
        let mut out = vec![0.0f32; n_frames * self.n_out];
        let mut feat = vec![0.0f32; self.d_in];
        let mut hid = vec![0.0f32; self.d_hid];
        for t in 0..n_frames {
            for (oi, &off) in self.offsets_25hz.iter().enumerate() {
                let src_t = (t + off).min(n_frames - 1);
                feat[oi * self.d_model..(oi + 1) * self.d_model]
                    .copy_from_slice(&enc[src_t * self.d_model..(src_t + 1) * self.d_model]);
            }
            let mut mean = 0.0f32;
            for h in 0..self.d_hid {
                let row = &self.fc1_w[h * self.d_in..(h + 1) * self.d_in];
                let mut acc = self.fc1_b[h];
                for i in 0..self.d_in {
                    acc += row[i] * feat[i];
                }
                let v = acc / (1.0f32 + (-acc).exp());
                hid[h] = v;
                mean += v;
            }
            mean /= self.d_hid as f32;
            let mut var = 0.0f32;
            for &v in &hid {
                let d = v - mean;
                var += d * d;
            }
            let inv_std = 1.0f32 / (var / (self.d_hid as f32) + 1e-5f32).sqrt();
            for h in 0..self.d_hid {
                hid[h] = (hid[h] - mean) * inv_std * self.ln_w[h] + self.ln_b[h];
            }
            let dst = &mut out[t * self.n_out..(t + 1) * self.n_out];
            let mut max_v = f32::NEG_INFINITY;
            for o in 0..self.n_out {
                let row = &self.fc2_w[o * self.d_hid..(o + 1) * self.d_hid];
                let mut acc = self.fc2_b[o];
                for h in 0..self.d_hid {
                    acc += row[h] * hid[h];
                }
                dst[o] = acc;
                if acc > max_v {
                    max_v = acc;
                }
            }
            let mut sum_exp = 0.0f32;
            for &v in dst.iter() {
                sum_exp += (v - max_v).exp();
            }
            let lse = max_v + sum_exp.ln();
            for v in dst.iter_mut() {
                *v -= lse;
            }
        }
        out
    }
}

/// Extract JSR 25 Hz states + 4-phase 100 Hz zero-lag frame-occupancy log-probs (using `FrameAlignHeadFp32`)
/// alongside shift-0 CTC `PhoneHeadFp32` free-decoded phones and BPE text for Corpus QC!
pub fn extract_multiphase_jsr_zerolag(
    engine: &Engine,
    ws: &mut Workspace,
    ctc_head: &PhoneHeadFp32,
    align_head: &FrameAlignHeadFp32,
    pcm_16k: &[i16],
    tap_layer: usize,
    d_model: usize,
    phases: usize,
) -> Result<JsrUtteranceFeatures, String> {
    let n_out = align_head.n_out;
    let (enc0, bpe_text) = run_jsr_pass(engine, ws, pcm_16k, tap_layer, d_model, true)?;
    let n_frames_25hz = enc0.len() / d_model;
    let ctc_lp0 = ctc_head.log_probs(&enc0);
    let free_phones = PhoneHeadFp32::greedy_collapse(&ctc_lp0, ctc_head.n_out);
    let lp0 = align_head.log_probs(&enc0);

    if phases <= 1 || pcm_16k.len() < 640 {
        return Ok(JsrUtteranceFeatures {
            enc_25hz: enc0,
            n_frames_25hz,
            d_model,
            phone_log_probs: lp0,
            n_frames_lp: n_frames_25hz,
            lp_fps: 25.0,
            bpe_text,
            free_phones,
        });
    }

    let mut phase_lps: [Vec<f32>; 4] = [lp0, Vec::new(), Vec::new(), Vec::new()];
    let mut phase_len: [usize; 4] = [n_frames_25hz, 0, 0, 0];
    for s in 1..4usize {
        let off = 160 * s;
        if off < pcm_16k.len() {
            let (enc_s, _) = run_jsr_pass(engine, ws, &pcm_16k[off..], tap_layer, d_model, false)?;
            let nf = enc_s.len() / d_model;
            phase_len[s] = nf;
            phase_lps[s] = align_head.log_probs(&enc_s);
        }
    }

    let mut n_100 = 0usize;
    for s in 0..4 {
        if phase_len[s] > 0 {
            n_100 = n_100.max((phase_len[s] - 1) * 4 + s + 1);
        }
    }
    let mut interleaved = vec![0.0f32; n_100 * n_out];
    let mut filled = vec![false; n_100];
    for s in 0..4 {
        for t in 0..phase_len[s] {
            let k = t * 4 + s;
            let src = &phase_lps[s][t * n_out..(t + 1) * n_out];
            interleaved[k * n_out..(k + 1) * n_out].copy_from_slice(src);
            filled[k] = true;
        }
    }
    for k in 1..n_100 {
        if !filled[k] {
            let prev = interleaved[(k - 1) * n_out..k * n_out].to_vec();
            interleaved[k * n_out..(k + 1) * n_out].copy_from_slice(&prev);
        }
    }

    Ok(JsrUtteranceFeatures {
        enc_25hz: enc0,
        n_frames_25hz,
        d_model,
        phone_log_probs: interleaved,
        n_frames_lp: n_100,
        lp_fps: 100.0,
        bpe_text,
        free_phones,
    })
}

/// Exact monotonic HMM-Viterbi forced alignment for zero-lag frame-occupancy posteriors.
///
/// Unlike spiky CTC, every frame of a phone emits that phone class directly, and optional silence
/// states (`2*i`) between consecutive spoken phones may be occupied or skipped directly (`2*i+1 -> 2*i+3`)
/// even when adjacent phones are identical!
pub fn hmm_viterbi_force_align(
    log_probs: &[f32],
    n_frames: usize,
    n_classes: usize,
    target_phones: &[usize],
) -> Option<(f32, Vec<(usize, usize)>)> {
    let l = target_phones.len();
    if l == 0 || n_frames < l {
        return None;
    }
    let n_states = 2 * l + 1;
    let mut state_sym = vec![0usize; n_states];
    for i in 0..l {
        state_sym[2 * i + 1] = target_phones[i];
    }

    let neg_inf = f32::NEG_INFINITY;
    let mut prev = vec![neg_inf; n_states];
    let mut curr = vec![neg_inf; n_states];
    let mut backptr = vec![0u8; n_frames * n_states];

    let lp0 = &log_probs[0..n_classes];
    prev[0] = lp0[0];
    prev[1] = lp0[state_sym[1]];

    for t in 1..n_frames {
        let lp = &log_probs[t * n_classes..(t + 1) * n_classes];
        let bp_row = &mut backptr[t * n_states..(t + 1) * n_states];
        curr.fill(neg_inf);
        for s in 0..n_states {
            let mut best = prev[s];
            let mut step = 0u8;
            if s >= 1 && prev[s - 1] > best {
                best = prev[s - 1];
                step = 1;
            }
            // Any spoken phone (odd state >= 3) can advance directly from the previous spoken phone (s - 2)
            // skipping the optional inter-phone silence state!
            if s >= 3 && s % 2 == 1 && prev[s - 2] > best {
                best = prev[s - 2];
                step = 2;
            }
            if best.is_finite() {
                curr[s] = best + lp[state_sym[s]];
                bp_row[s] = step;
            }
        }
        std::mem::swap(&mut prev, &mut curr);
    }

    let (mut cur_s, best_ll) = if prev[n_states - 1] >= prev[n_states - 2] {
        (n_states - 1, prev[n_states - 1])
    } else {
        (n_states - 2, prev[n_states - 2])
    };
    if !best_ll.is_finite() {
        return None;
    }

    let mut path = vec![0usize; n_frames];
    for t in (0..n_frames).rev() {
        path[t] = cur_s;
        if t > 0 {
            let step = backptr[t * n_states + cur_s] as usize;
            cur_s = cur_s.saturating_sub(step);
        }
    }

    let mut spans = vec![(usize::MAX, 0usize); l];
    for (t, &s) in path.iter().enumerate() {
        if s % 2 == 1 {
            let i = s / 2;
            if spans[i].0 == usize::MAX {
                spans[i].0 = t;
            }
            spans[i].1 = t + 1;
        }
    }
    if spans.iter().any(|&(a, b)| a == usize::MAX || b <= a) {
        return None;
    }
    Some((best_ll / (n_frames as f32), spans))
}

/// Exact log-space CTC Viterbi forced alignment.
///
/// Given frame log-probabilities `[n_frames, n_classes]` (class `0 = <blank>`) and spoken target
/// phone sequence `target_phones` (`1..n_classes`), returns `(avg_log_prob, spans)` where
/// `spans[i] = (start_frame, end_frame_exclusive)` for each target phone `i`.
pub fn ctc_viterbi_force_align(
    log_probs: &[f32],
    n_frames: usize,
    n_classes: usize,
    target_phones: &[usize],
) -> Option<(f32, Vec<(usize, usize)>)> {
    let l = target_phones.len();
    if l == 0 || n_frames < l {
        return None;
    }
    // Expanded CTC state sequence: [0, p0, 0, p1, 0, ..., 0, p_{L-1}, 0]
    let n_states = 2 * l + 1;
    let mut state_sym = vec![0usize; n_states];
    for i in 0..l {
        state_sym[2 * i + 1] = target_phones[i];
    }

    let neg_inf = f32::NEG_INFINITY;
    let mut prev = vec![neg_inf; n_states];
    let mut curr = vec![neg_inf; n_states];
    let mut backptr = vec![0u8; n_frames * n_states]; // 0 = stay, 1 = s-1, 2 = s-2

    let lp0 = &log_probs[0..n_classes];
    prev[0] = lp0[0];
    prev[1] = lp0[state_sym[1]];

    for t in 1..n_frames {
        let lp = &log_probs[t * n_classes..(t + 1) * n_classes];
        let bp_row = &mut backptr[t * n_states..(t + 1) * n_states];
        curr.fill(neg_inf);
        for s in 0..n_states {
            let mut best = prev[s];
            let mut step = 0u8;
            if s >= 1 && prev[s - 1] > best {
                best = prev[s - 1];
                step = 1;
            }
            if s >= 2 && state_sym[s] != 0 && state_sym[s] != state_sym[s - 2] && prev[s - 2] > best
            {
                best = prev[s - 2];
                step = 2;
            }
            if best.is_finite() {
                curr[s] = best + lp[state_sym[s]];
                bp_row[s] = step;
            }
        }
        std::mem::swap(&mut prev, &mut curr);
    }

    let (mut cur_s, best_ll) = if prev[n_states - 1] >= prev[n_states - 2] {
        (n_states - 1, prev[n_states - 1])
    } else {
        (n_states - 2, prev[n_states - 2])
    };
    if !best_ll.is_finite() {
        return None;
    }

    let mut path = vec![0usize; n_frames];
    for t in (0..n_frames).rev() {
        path[t] = cur_s;
        if t > 0 {
            let step = backptr[t * n_states + cur_s] as usize;
            cur_s = cur_s.saturating_sub(step);
        }
    }

    // Extract contiguous [start, end) frame spans for each spoken phone `i` (odd state `2*i + 1`)
    let mut spans = vec![(usize::MAX, 0usize); l];
    for (t, &s) in path.iter().enumerate() {
        if s % 2 == 1 {
            let i = s / 2;
            if spans[i].0 == usize::MAX {
                spans[i].0 = t;
            }
            spans[i].1 = t + 1;
        }
    }
    if spans.iter().any(|&(a, b)| a == usize::MAX || b <= a) {
        return None;
    }
    Some((best_ll / (n_frames as f32), spans))
}

/// Convert CTC spoken-phone spans (at `lp_fps`, e.g., `100.0`) into exact integer durations at
/// `target_fps` (e.g., `93.75` for 24 kHz / 256 hop) for the full `xsr-text` v2 token sequence
/// (including `<sil>`, `<comma>`, `<period>`, `<question>`, `<exclaim>`, `<breath>`, `<bos>`, `<eos>`).
///
/// Guarantees:
/// - `sum(durs) == n_target_frames`
/// - Every spoken phone gets `>= 1` frame
/// - `<bos>`, `<eos>`, `<pad>` get `0` frames
/// - Acoustic `<blank>` gaps between spoken phones are assigned directly to any intervening
///   pause/punctuation/breath token (or split evenly between neighbors when no pause token sits between them).
pub fn spans_to_xsr_durations(
    xsr_ids: &[usize],
    spoken_spans: &[(usize, usize)],
    n_lp_frames: usize,
    n_target_frames: usize,
) -> Option<Vec<u32>> {
    let mut spoken_positions: Vec<usize> = Vec::with_capacity(spoken_spans.len());
    for (idx, &id) in xsr_ids.iter().enumerate() {
        if xsr_to_jsr_phone_id(id).is_some() {
            spoken_positions.push(idx);
        }
    }
    if spoken_positions.len() != spoken_spans.len() || spoken_spans.is_empty() || n_lp_frames == 0 {
        return None;
    }

    let scale = (n_target_frames as f64) / (n_lp_frames as f64);
    let n_tok = xsr_ids.len();
    let mut durs = vec![0i64; n_tok];

    // Map each spoken phone's [start, end) into target frame coordinates, absorbing non-pause blanks.
    let mut scaled: Vec<(i64, i64)> = spoken_spans
        .iter()
        .map(|&(a, b)| {
            let s = ((a as f64) * scale).round() as i64;
            let e = ((b as f64) * scale).round() as i64;
            (
                s.clamp(0, n_target_frames as i64),
                e.clamp(0, n_target_frames as i64),
            )
        })
        .collect();

    // Enforce monotonic non-overlapping boundaries with >= 1 frame per spoken phone
    for i in 0..scaled.len() {
        if i > 0 && scaled[i].0 < scaled[i - 1].1 {
            scaled[i].0 = scaled[i - 1].1;
        }
        if scaled[i].1 <= scaled[i].0 {
            scaled[i].1 = (scaled[i].0 + 1).min(n_target_frames as i64);
        }
    }

    // 1. Leading silence (before first spoken phone)
    let first_tok = spoken_positions[0];
    let lead_gap = scaled[0].0.max(0);
    if lead_gap > 0 {
        if let Some(p_idx) = (0..first_tok).find(|&i| is_xsr_pause_token(xsr_ids[i])) {
            durs[p_idx] += lead_gap;
        } else {
            durs[first_tok] += lead_gap;
        }
    }

    // 2. Spoken phones + inter-phone gaps (assigned to intervening pause/punctuation tokens!)
    for i in 0..spoken_positions.len() {
        let tok_i = spoken_positions[i];
        durs[tok_i] += (scaled[i].1 - scaled[i].0).max(1);
        if i + 1 < spoken_positions.len() {
            let tok_next = spoken_positions[i + 1];
            let gap = (scaled[i + 1].0 - scaled[i].1).max(0);
            if gap > 0 {
                let pauses: Vec<usize> = ((tok_i + 1)..tok_next)
                    .filter(|&k| is_xsr_pause_token(xsr_ids[k]))
                    .collect();
                if !pauses.is_empty() {
                    let per = gap / (pauses.len() as i64);
                    let mut rem = gap % (pauses.len() as i64);
                    for p in pauses {
                        durs[p] += per
                            + if rem > 0 {
                                rem -= 1;
                                1
                            } else {
                                0
                            };
                    }
                } else {
                    // Acoustic transition blank inside a word -> split cleanly across the boundary
                    let left = gap / 2;
                    let right = gap - left;
                    durs[tok_i] += left;
                    durs[tok_next] += right;
                }
            }
        }
    }

    // 3. Trailing silence (after last spoken phone)
    let last_tok = *spoken_positions.last().unwrap();
    let trail_gap = (n_target_frames as i64 - scaled.last().unwrap().1).max(0);
    if trail_gap > 0 {
        if let Some(p_idx) = ((last_tok + 1)..n_tok).rfind(|&i| is_xsr_pause_token(xsr_ids[i])) {
            durs[p_idx] += trail_gap;
        } else {
            durs[last_tok] += trail_gap;
        }
    }

    // 4. Exact sum reconciliation to `n_target_frames` while keeping every spoken phone >= 1
    let mut sum: i64 = durs.iter().sum();
    let target = n_target_frames as i64;
    if sum < target {
        let deficit = target - sum;
        // Prefer trailing pause token if present, otherwise last spoken phone
        if let Some(p_idx) = ((last_tok + 1)..n_tok).rfind(|&i| is_xsr_pause_token(xsr_ids[i])) {
            durs[p_idx] += deficit;
        } else {
            durs[last_tok] += deficit;
        }
        sum = target;
    }
    while sum > target {
        let mut trimmed = false;
        // Trim from longest token > 1 frame (pauses first, then longest spoken phones)
        if let Some((idx, _)) = durs
            .iter()
            .enumerate()
            .filter(|&(i, &v)| v > 1 && is_xsr_pause_token(xsr_ids[i]))
            .max_by_key(|&(_, &v)| v)
        {
            durs[idx] -= 1;
            sum -= 1;
            trimmed = true;
        } else if let Some((idx, _)) = durs
            .iter()
            .enumerate()
            .filter(|&(i, &v)| v > 1 && xsr_to_jsr_phone_id(xsr_ids[i]).is_some())
            .max_by_key(|&(_, &v)| v)
        {
            durs[idx] -= 1;
            sum -= 1;
            trimmed = true;
        }
        if !trimmed {
            return None;
        }
    }

    Some(durs.into_iter().map(|v| v.max(0) as u32).collect())
}

/// Read a mono PCM16 WAV file (or raw little-endian `.pcm` / `.s16` file) into `(sample_rate, Vec<f32>)`.
pub fn load_audio_mono_f32(path: &Path, fallback_sr: u32) -> Result<(u32, Vec<f32>), String> {
    let bytes = fs::read(path).map_err(|e| format!("read {path:?}: {e}"))?;
    if bytes.len() >= 44 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WAVE" {
        let mut pos = 12usize;
        let mut sr = fallback_sr;
        let mut channels = 1u16;
        let mut bits_per_sample = 16u16;
        let mut audio_format = 1u16;
        while pos + 8 <= bytes.len() {
            let chunk_id = &bytes[pos..pos + 4];
            let chunk_sz = u32::from_le_bytes(bytes[pos + 4..pos + 8].try_into().unwrap()) as usize;
            let body_start = pos + 8;
            let body_end = (body_start + chunk_sz).min(bytes.len());
            if chunk_id == b"fmt " && body_end - body_start >= 16 {
                audio_format =
                    u16::from_le_bytes(bytes[body_start..body_start + 2].try_into().unwrap());
                channels =
                    u16::from_le_bytes(bytes[body_start + 2..body_start + 4].try_into().unwrap());
                sr = u32::from_le_bytes(bytes[body_start + 4..body_start + 8].try_into().unwrap());
                bits_per_sample =
                    u16::from_le_bytes(bytes[body_start + 14..body_start + 16].try_into().unwrap());
            } else if chunk_id == b"data" {
                let data = &bytes[body_start..body_end];
                let ch = usize::from(channels.max(1));
                let mut out = Vec::new();
                if audio_format == 1 && bits_per_sample == 16 {
                    let frame_bytes = 2 * ch;
                    out.reserve(data.len() / frame_bytes);
                    for frame in data.chunks_exact(frame_bytes) {
                        let s = i16::from_le_bytes([frame[0], frame[1]]);
                        out.push(f32::from(s) / 32768.0);
                    }
                } else if audio_format == 3 && bits_per_sample == 32 {
                    let frame_bytes = 4 * ch;
                    out.reserve(data.len() / frame_bytes);
                    for frame in data.chunks_exact(frame_bytes) {
                        let s = f32::from_le_bytes([frame[0], frame[1], frame[2], frame[3]]);
                        out.push(s.clamp(-1.0, 1.0));
                    }
                } else {
                    return Err(format!(
                        "unsupported WAV format={audio_format} bits={bits_per_sample} in {path:?}"
                    ));
                }
                return Ok((sr, out));
            }
            pos = body_end + (chunk_sz & 1);
        }
        return Err(format!("WAV missing data chunk: {path:?}"));
    }

    // Raw little-endian PCM16 fallback
    let mut out = Vec::with_capacity(bytes.len() / 2);
    for c in bytes.chunks_exact(2) {
        out.push(f32::from(i16::from_le_bytes([c[0], c[1]])) / 32768.0);
    }
    Ok((fallback_sr, out))
}

/// Resample mono `f32` audio from `in_sr` to `16_000 Hz` PCM16 using `xsr-audio`'s Kaiser-Sinc FIR.
pub fn resample_to_16k_i16(samples: &[f32], in_sr: u32) -> Vec<i16> {
    if in_sr == 16_000 {
        return samples
            .iter()
            .map(|&v| (v.clamp(-1.0, 1.0) * 32767.0).round() as i16)
            .collect();
    }
    let mut rs = PolyphaseSincResampler::new(in_sr, 16_000);
    let lat_in = rs.latency_in_samples();
    let mut padded = Vec::with_capacity(samples.len() + lat_in);
    padded.extend_from_slice(samples);
    padded.resize(samples.len() + lat_in, 0.0);
    let mut out_f32 = Vec::new();
    rs.resample_f32(&padded, &mut out_f32);
    let drop_lead = ((lat_in as u64) * 16_000 / u64::from(in_sr)) as usize;
    let start = drop_lead.min(out_f32.len());
    out_f32[start..]
        .iter()
        .map(|&v| (v.clamp(-1.0, 1.0) * 32767.0).round() as i16)
        .collect()
}

/// Normalize English text into lowercase word tokens for WER scoring.
pub fn normalize_words(text: &str) -> Vec<String> {
    let mut words = Vec::new();
    let mut cur = String::new();
    for ch in text.chars() {
        let lo = ch.to_ascii_lowercase();
        if lo.is_ascii_alphabetic() || lo == '\'' {
            cur.push(lo);
        } else if !cur.is_empty() {
            let trimmed = cur.trim_matches('\'');
            if !trimmed.is_empty() {
                words.push(trimmed.to_string());
            }
            cur.clear();
        }
    }
    if !cur.is_empty() {
        let trimmed = cur.trim_matches('\'');
        if !trimmed.is_empty() {
            words.push(trimmed.to_string());
        }
    }
    words
}

/// Generic Levenshtein edit distance + substitution/deletion/insertion breakdown.
pub fn edit_distance<T: PartialEq>(a: &[T], b: &[T]) -> usize {
    let n = a.len();
    let m = b.len();
    let mut dp: Vec<usize> = (0..=m).collect();
    for i in 1..=n {
        let mut prev = dp[0];
        dp[0] = i;
        for j in 1..=m {
            let cur = dp[j];
            let cost = usize::from(a[i - 1] != b[j - 1]);
            dp[j] = (dp[j] + 1).min(dp[j - 1] + 1).min(prev + cost);
            prev = cur;
        }
    }
    dp[m]
}

/// Compute Levenshtein edit distance AND record `(ref, hyp)` confusion pairs (`<del>` / `<ins>`).
pub fn edit_confusions(
    ref_phones: &[usize],
    hyp_phones: &[usize],
    confusions: &mut BTreeMap<(String, String), usize>,
) -> usize {
    let n = ref_phones.len();
    let m = hyp_phones.len();
    let mut dp = vec![vec![0usize; m + 1]; n + 1];
    for i in 0..=n {
        dp[i][0] = i;
    }
    for j in 0..=m {
        dp[0][j] = j;
    }
    for i in 1..=n {
        for j in 1..=m {
            let sub = dp[i - 1][j - 1] + usize::from(ref_phones[i - 1] != hyp_phones[j - 1]);
            let del = dp[i - 1][j] + 1;
            let ins = dp[i][j - 1] + 1;
            dp[i][j] = sub.min(del).min(ins);
        }
    }
    let mut i = n;
    let mut j = m;
    while i > 0 || j > 0 {
        if i > 0
            && j > 0
            && dp[i][j] == dp[i - 1][j - 1] + usize::from(ref_phones[i - 1] != hyp_phones[j - 1])
        {
            if ref_phones[i - 1] != hyp_phones[j - 1] {
                let r = JSR_PHONE_VOCAB[ref_phones[i - 1]].to_string();
                let h = JSR_PHONE_VOCAB[hyp_phones[j - 1]].to_string();
                *confusions.entry((r, h)).or_insert(0) += 1;
            }
            i -= 1;
            j -= 1;
        } else if i > 0 && dp[i][j] == dp[i - 1][j] + 1 {
            let r = JSR_PHONE_VOCAB[ref_phones[i - 1]].to_string();
            *confusions.entry((r, "<del>".to_string())).or_insert(0) += 1;
            i -= 1;
        } else {
            let h = JSR_PHONE_VOCAB[hyp_phones[j - 1]].to_string();
            *confusions.entry(("<ins>".to_string(), h)).or_insert(0) += 1;
            j -= 1;
        }
    }
    dp[n][m]
}

/// Verify that JSR and XSR share the same phone inventory.
pub fn assert_vocab_bijection() {
    for jsr_id in 1..=70 {
        let xsr_id = jsr_id + 5;
        assert_eq!(
            JSR_PHONE_VOCAB[jsr_id], SYMBOLS[xsr_id],
            "JSR/XSR phoneme vocabulary mismatch at jsr_id={jsr_id}"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vocab_bijection_is_exact() {
        assert_vocab_bijection();
    }

    #[test]
    fn ctc_viterbi_exact_spans_and_repeats() {
        // 10 frames, 5 classes (0=blank, 1..4=phones), target = [2, 2, 3]
        // Repeated phone 2 MUST pass through blank!
        let n_frames = 10;
        let n_classes = 5;
        let mut lp = vec![-10.0f32; n_frames * n_classes];
        let dominant = [0, 2, 2, 0, 0, 2, 0, 3, 3, 0];
        for (t, &c) in dominant.iter().enumerate() {
            lp[t * n_classes + c] = -0.05;
        }
        let (ll, spans) = ctc_viterbi_force_align(&lp, n_frames, n_classes, &[2, 2, 3])
            .expect("viterbi alignment");
        assert!(ll > -1.0, "expected high avg ll, got {ll}");
        assert_eq!(spans, vec![(1, 3), (5, 6), (7, 9)]);
    }

    #[test]
    fn spans_to_xsr_durations_preserves_pauses_and_sum() {
        // [<bos>, <sil>, AA1, B, <comma>, K, <period>, <eos>]
        let xsr_ids = vec![4, 1, 7, 24, 76, 47, 77, 5];
        // 100 frames @ 100 Hz -> 94 frames @ 93.75 Hz
        let spans = vec![(10, 25), (25, 40), (60, 80)];
        let durs = spans_to_xsr_durations(&xsr_ids, &spans, 100, 94).expect("durs");
        assert_eq!(durs.iter().map(|&x| x as usize).sum::<usize>(), 94);
        assert_eq!(durs[0], 0); // <bos>
        assert_eq!(durs[7], 0); // <eos>
        assert!(
            durs[1] >= 8,
            "leading <sil> should absorb ~10 frames: {durs:?}"
        );
        assert!(
            durs[4] >= 15,
            "<comma> should absorb ~20 blank frames: {durs:?}"
        );
        assert!(
            durs[6] >= 15,
            "<period> should absorb ~20 trailing frames: {durs:?}"
        );
        assert!(durs[2] >= 1 && durs[3] >= 1 && durs[5] >= 1);
    }

    #[test]
    fn resample_24k_to_16k_length() {
        let wav_24k: Vec<f32> = (0..24_000)
            .map(|i| (2.0 * std::f32::consts::PI * 440.0 * (i as f32) / 24_000.0).sin() * 0.5)
            .collect();
        let pcm_16k = resample_to_16k_i16(&wav_24k, 24_000);
        assert!(
            (pcm_16k.len() as isize - 16_000).abs() <= 32,
            "expected ~16000 samples, got {}",
            pcm_16k.len()
        );
    }
}
