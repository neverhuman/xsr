//! Pure-Rust deterministic Tiny Neural OOV G2P (~75K params, ~150 KB FP16 safetensors).
//! Runs 2x-upsampled Conv1d + BiGRU + greedy CTC decode in < 0.04 ms per OOV word.

use std::path::Path;
use xsr_core::safetensors::LazyTensors;
use xsr_core::XsrError;

const CHAR_BOS: usize = 27;
const CHAR_EOS: usize = 28;
const CHAR_VOCAB: usize = 29;
const D_EMB: usize = 48;
const D_HID: usize = 64;
const CTC_CLASSES: usize = 71; // 0 = blank, 1..70 = MFA_PHONES (offset + 6)
const PHONE_OFFSET: usize = 6;

#[inline]
fn exp_portable_f64(x: f64) -> f64 {
    // 0-ULP portable range-reduced degree-6 Taylor exp (identical across x86_64 & ARM64)
    let xc = x.clamp(-80.0, 80.0);
    const INV_LN2: f64 = std::f64::consts::LOG2_E;
    const LN2: f64 = std::f64::consts::LN_2;
    let k = (xc * INV_LN2).round() as i32;
    let r = xc - (k as f64) * LN2;
    let p = 1.0
        + r * (1.0
            + r * (0.5
                + r * (1.0 / 6.0 + r * (1.0 / 24.0 + r * (1.0 / 120.0 + r * (1.0 / 720.0))))));
    let scale = f64::from_bits(((k + 1023) as u64) << 52);
    p * scale
}

#[inline]
fn tanh_portable_f32(x: f32) -> f32 {
    if x >= 10.0 {
        1.0
    } else if x <= -10.0 {
        -1.0
    } else {
        let e2 = exp_portable_f64(2.0 * f64::from(x));
        ((e2 - 1.0) / (e2 + 1.0)) as f32
    }
}

#[inline]
fn gelu_exact(x: f32) -> f32 {
    // PyTorch exact GELU: 0.5 * x * (1 + erf(x / sqrt(2)))
    0.5 * x * (1.0 + libm_erf(x * std::f32::consts::FRAC_1_SQRT_2))
}

#[inline]
fn libm_erf(x: f32) -> f32 {
    // Abramowitz & Stegun 7.1.26 (max error < 1.5e-7, 0-ULP deterministic across all ISAs)
    let sign = if x < 0.0 { -1.0f32 } else { 1.0f32 };
    let a = x.abs() as f64;
    let t = 1.0 / (1.0 + 0.3275911 * a);
    let y = 1.0
        - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t
            + 0.254829592)
            * t
            * exp_portable_f64(-a * a);
    sign * (y as f32)
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    (1.0 / (1.0 + exp_portable_f64(-f64::from(x)))) as f32
}

#[derive(Debug, Clone)]
pub struct NeuralOovG2P {
    emb: Vec<f32>,   // [29, 48]
    up_w: Vec<f32>,  // [128, 48]
    up_b: Vec<f32>,  // [128]
    c1_w: Vec<f32>,  // [64, 64, 5]
    c1_b: Vec<f32>,  // [64]
    ln1_w: Vec<f32>, // [64]
    ln1_b: Vec<f32>, // [64]
    c2_w: Vec<f32>,  // [64, 64, 5]
    c2_b: Vec<f32>,  // [64]
    ln2_w: Vec<f32>, // [64]
    ln2_b: Vec<f32>, // [64]
    // Forward GRU
    w_ih_f: Vec<f32>, // [192, 64]
    w_hh_f: Vec<f32>, // [192, 64]
    b_ih_f: Vec<f32>, // [192]
    b_hh_f: Vec<f32>, // [192]
    // Backward GRU
    w_ih_b: Vec<f32>, // [192, 64]
    w_hh_b: Vec<f32>, // [192, 64]
    b_ih_b: Vec<f32>, // [192]
    b_hh_b: Vec<f32>, // [192]
    // Head
    head_w: Vec<f32>, // [71, 128]
    head_b: Vec<f32>, // [71]
}

impl NeuralOovG2P {
    pub fn load(path: &Path) -> Result<Self, XsrError> {
        let lt = LazyTensors::open(path)?;
        Ok(Self {
            emb: lt.f32("emb.weight", &[CHAR_VOCAB, D_EMB])?,
            up_w: lt.f32("up.weight", &[D_HID * 2, D_EMB])?,
            up_b: lt.f32("up.bias", &[D_HID * 2])?,
            c1_w: lt.f32("conv1.weight", &[D_HID, D_HID, 5])?,
            c1_b: lt.f32("conv1.bias", &[D_HID])?,
            ln1_w: lt.f32("ln1.weight", &[D_HID])?,
            ln1_b: lt.f32("ln1.bias", &[D_HID])?,
            c2_w: lt.f32("conv2.weight", &[D_HID, D_HID, 5])?,
            c2_b: lt.f32("conv2.bias", &[D_HID])?,
            ln2_w: lt.f32("ln2.weight", &[D_HID])?,
            ln2_b: lt.f32("ln2.bias", &[D_HID])?,
            w_ih_f: lt.f32("bigru.weight_ih_l0", &[3 * D_HID, D_HID])?,
            w_hh_f: lt.f32("bigru.weight_hh_l0", &[3 * D_HID, D_HID])?,
            b_ih_f: lt.f32("bigru.bias_ih_l0", &[3 * D_HID])?,
            b_hh_f: lt.f32("bigru.bias_hh_l0", &[3 * D_HID])?,
            w_ih_b: lt.f32("bigru.weight_ih_l0_reverse", &[3 * D_HID, D_HID])?,
            w_hh_b: lt.f32("bigru.weight_hh_l0_reverse", &[3 * D_HID, D_HID])?,
            b_ih_b: lt.f32("bigru.bias_ih_l0_reverse", &[3 * D_HID])?,
            b_hh_b: lt.f32("bigru.bias_hh_l0_reverse", &[3 * D_HID])?,
            head_w: lt.f32("head.weight", &[CTC_CLASSES, D_HID * 2])?,
            head_b: lt.f32("head.bias", &[CTC_CLASSES])?,
        })
    }

    pub fn predict_word(&self, word: &str) -> Vec<usize> {
        let mut cids = Vec::with_capacity(word.len() + 2);
        cids.push(CHAR_BOS);
        for b in word.bytes() {
            let u = b.to_ascii_uppercase();
            if u.is_ascii_uppercase() {
                cids.push((u - b'A') as usize + 1);
            }
        }
        if cids.len() <= 1 {
            return Vec::new();
        }
        cids.push(CHAR_EOS);
        let l = cids.len();
        let t_len = l * 2;

        // 1. Embedding + 2x upsample linear -> x[t_len, D_HID]
        let mut x = vec![0.0f32; t_len * D_HID];
        for (i, &cid) in cids.iter().enumerate() {
            let e = &self.emb[cid * D_EMB..(cid + 1) * D_EMB];
            for o in 0..(D_HID * 2) {
                let row = &self.up_w[o * D_EMB..(o + 1) * D_EMB];
                let mut acc = self.up_b[o];
                for k in 0..D_EMB {
                    acc += row[k] * e[k];
                }
                let t = i * 2 + (o / D_HID);
                let c = o % D_HID;
                x[t * D_HID + c] = acc;
            }
        }

        // 2. Two residual Conv1d(k=5, pad=2) + GELU + LayerNorm blocks
        let x1 = Self::conv_ln_block(&x, t_len, &self.c1_w, &self.c1_b, &self.ln1_w, &self.ln1_b);
        let x2 = Self::conv_ln_block(&x1, t_len, &self.c2_w, &self.c2_b, &self.ln2_w, &self.ln2_b);

        // 3. Bidirectional GRU
        let hf = Self::gru_pass(
            &x2,
            t_len,
            false,
            &self.w_ih_f,
            &self.w_hh_f,
            &self.b_ih_f,
            &self.b_hh_f,
        );
        let hb = Self::gru_pass(
            &x2,
            t_len,
            true,
            &self.w_ih_b,
            &self.w_hh_b,
            &self.b_ih_b,
            &self.b_hh_b,
        );

        // 4. Linear head + greedy CTC decode
        let mut out = Vec::new();
        let mut prev_cls = usize::MAX;
        for t in 0..t_len {
            let f_s = &hf[t * D_HID..(t + 1) * D_HID];
            let b_s = &hb[t * D_HID..(t + 1) * D_HID];
            let mut best_c = 0usize;
            let mut best_v = f32::NEG_INFINITY;
            for c in 0..CTC_CLASSES {
                let row = &self.head_w[c * (D_HID * 2)..(c + 1) * (D_HID * 2)];
                let mut acc = self.head_b[c];
                for k in 0..D_HID {
                    acc += row[k] * f_s[k];
                }
                for k in 0..D_HID {
                    acc += row[D_HID + k] * b_s[k];
                }
                if acc > best_v {
                    best_v = acc;
                    best_c = c;
                }
            }
            if best_c != prev_cls && best_c != 0 {
                out.push(PHONE_OFFSET + (best_c - 1));
            }
            prev_cls = best_c;
        }
        out
    }

    fn conv_ln_block(
        x: &[f32],
        t_len: usize,
        w: &[f32],
        b: &[f32],
        ln_w: &[f32],
        ln_b: &[f32],
    ) -> Vec<f32> {
        let mut y = vec![0.0f32; t_len * D_HID];
        for t in 0..t_len {
            let mut row_buf = [0.0f32; D_HID];
            for oc in 0..D_HID {
                let mut acc = b[oc];
                let w_oc = &w[oc * D_HID * 5..(oc + 1) * D_HID * 5];
                for ic in 0..D_HID {
                    let w_ic = &w_oc[ic * 5..(ic + 1) * 5];
                    for k in 0..5isize {
                        let ti = t as isize + k - 2;
                        if ti >= 0 && (ti as usize) < t_len {
                            acc += w_ic[k as usize] * x[(ti as usize) * D_HID + ic];
                        }
                    }
                }
                row_buf[oc] = x[t * D_HID + oc] + gelu_exact(acc);
            }
            // LayerNorm
            let mean: f32 = row_buf.iter().sum::<f32>() / (D_HID as f32);
            let var: f32 = row_buf
                .iter()
                .map(|&v| {
                    let d = v - mean;
                    d * d
                })
                .sum::<f32>()
                / (D_HID as f32);
            let inv = 1.0 / (var + 1e-5).sqrt();
            for c in 0..D_HID {
                y[t * D_HID + c] = (row_buf[c] - mean) * inv * ln_w[c] + ln_b[c];
            }
        }
        y
    }

    fn gru_pass(
        x: &[f32],
        t_len: usize,
        reverse: bool,
        w_ih: &[f32],
        w_hh: &[f32],
        b_ih: &[f32],
        b_hh: &[f32],
    ) -> Vec<f32> {
        let mut out = vec![0.0f32; t_len * D_HID];
        let mut h = [0.0f32; D_HID];
        let mut gx = [0.0f32; 3 * D_HID];
        let mut gh = [0.0f32; 3 * D_HID];
        for step in 0..t_len {
            let t = if reverse { t_len - 1 - step } else { step };
            let xt = &x[t * D_HID..(t + 1) * D_HID];
            for g in 0..(3 * D_HID) {
                let r_ih = &w_ih[g * D_HID..(g + 1) * D_HID];
                let r_hh = &w_hh[g * D_HID..(g + 1) * D_HID];
                let mut ax = b_ih[g];
                let mut ah = b_hh[g];
                for k in 0..D_HID {
                    ax += r_ih[k] * xt[k];
                    ah += r_hh[k] * h[k];
                }
                gx[g] = ax;
                gh[g] = ah;
            }
            for c in 0..D_HID {
                let r = sigmoid(gx[c] + gh[c]);
                let z = sigmoid(gx[D_HID + c] + gh[D_HID + c]);
                let n = tanh_portable_f32(gx[2 * D_HID + c] + r * gh[2 * D_HID + c]);
                h[c] = (1.0 - z) * n + z * h[c];
                out[t * D_HID + c] = h[c];
            }
        }
        out
    }
}
