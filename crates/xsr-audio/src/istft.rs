//! Streaming 0-ULP portable 512-pt IRFFT + exact 400-win / 160-hop Hann OLA synthesizer.

use crate::portable_math::{
    build_portable_fft_bitrev, build_portable_fft_twiddles, fft_in_place_portable_with_bitrev,
    sin_cos_portable,
};

pub const SAMPLE_RATE: u32 = 16_000;
pub const WIN_SAMPLES: usize = 400;
pub const HOP_SAMPLES: usize = 160;
pub const FFT_SIZE: usize = 512;
pub const N_BINS: usize = FFT_SIZE / 2 + 1; // 257
const TAIL_LEN: usize = WIN_SAMPLES - HOP_SAMPLES; // 240
const OLA_EPS: f64 = 1e-4;

#[derive(Debug, Clone)]
pub struct PortableIstft512 {
    win: [f64; WIN_SAMPLES],
    win2: [f64; WIN_SAMPLES],
    tw_re: [f64; FFT_SIZE],
    tw_im: [f64; FFT_SIZE],
    bitrev: Vec<(u16, u16)>,
    acc: [f64; WIN_SAMPLES],
    env: [f64; WIN_SAMPLES],
    frames_pushed: usize,
}

impl Default for PortableIstft512 {
    fn default() -> Self {
        Self::new()
    }
}

impl PortableIstft512 {
    pub fn new() -> Self {
        let mut win = [0.0f64; WIN_SAMPLES];
        let mut win2 = [0.0f64; WIN_SAMPLES];
        for n in 0..WIN_SAMPLES {
            let ang = 2.0 * std::f64::consts::PI * (n as f64) / ((WIN_SAMPLES - 1) as f64);
            let (_s, c) = sin_cos_portable(ang);
            // Match f32 Hann window rounding from PyTorch `torch.hann_window(400, periodic=False)`
            let w = f64::from((0.5 - 0.5 * c) as f32);
            win[n] = w;
            win2[n] = w * w;
        }
        let (tw_re, tw_im) = build_portable_fft_twiddles::<FFT_SIZE>();
        let bitrev = build_portable_fft_bitrev::<FFT_SIZE>();
        Self {
            win,
            win2,
            tw_re,
            tw_im,
            bitrev,
            acc: [0.0; WIN_SAMPLES],
            env: [0.0; WIN_SAMPLES],
            frames_pushed: 0,
        }
    }

    pub fn reset(&mut self) {
        self.acc.fill(0.0);
        self.env.fill(0.0);
        self.frames_pushed = 0;
    }

    /// Push one 512-pt Vocos head frame (`[log_mag(257), phase(257)]`) and append 160 finalized f32 samples.
    pub fn push_logmag_phase_f32(&mut self, spec514: &[f32], out_f32: &mut Vec<f32>) {
        assert_eq!(spec514.len(), 2 * N_BINS);
        let mut re = [0.0f64; FFT_SIZE];
        let mut im = [0.0f64; FFT_SIZE];
        for k in 0..N_BINS {
            let lm = f64::from(spec514[k].clamp(-12.0, 6.0));
            let mag = lm.exp();
            let (s, c) = sin_cos_portable(f64::from(spec514[N_BINS + k]));
            re[k] = mag * c;
            im[k] = mag * s;
        }
        self.push_half_complex(&mut re, &mut im, out_f32);
    }

    /// Push one half-complex STFT frame (`re[0..257], im[0..257]`) and append 160 finalized f32 samples.
    pub fn push_complex_f32(&mut self, re_in: &[f32], im_in: &[f32], out_f32: &mut Vec<f32>) {
        assert_eq!(re_in.len(), N_BINS);
        assert_eq!(im_in.len(), N_BINS);
        let mut re = [0.0f64; FFT_SIZE];
        let mut im = [0.0f64; FFT_SIZE];
        for k in 0..N_BINS {
            re[k] = f64::from(re_in[k]);
            im[k] = f64::from(im_in[k]);
        }
        self.push_half_complex(&mut re, &mut im, out_f32);
    }

    fn push_half_complex(
        &mut self,
        re: &mut [f64; FFT_SIZE],
        im: &mut [f64; FFT_SIZE],
        out_f32: &mut Vec<f32>,
    ) {
        // Conjugate-symmetric mirror for real IFFT.
        im[0] = 0.0;
        im[N_BINS - 1] = 0.0;
        for k in 1..(N_BINS - 1) {
            re[FFT_SIZE - k] = re[k];
            im[FFT_SIZE - k] = -im[k];
        }
        // IFFT via conjugate trick: irfft(Z) = Re(fft(conj(Z))) / N.
        for v in im.iter_mut() {
            *v = -*v;
        }
        fft_in_place_portable_with_bitrev(re, im, &self.tw_re, &self.tw_im, &self.bitrev);
        let inv_n = 1.0 / (FFT_SIZE as f64);
        for (i, &r) in re.iter().enumerate().take(WIN_SAMPLES) {
            let x = r * inv_n;
            self.acc[i] += x * self.win[i];
            self.env[i] += self.win2[i];
        }
        // Emit finalized 160-sample hop.
        out_f32.reserve(HOP_SAMPLES);
        for i in 0..HOP_SAMPLES {
            out_f32.push((self.acc[i] / self.env[i].max(OLA_EPS)) as f32);
        }
        // Shift ring left by HOP_SAMPLES.
        self.acc.copy_within(HOP_SAMPLES..WIN_SAMPLES, 0);
        self.env.copy_within(HOP_SAMPLES..WIN_SAMPLES, 0);
        self.acc[TAIL_LEN..WIN_SAMPLES].fill(0.0);
        self.env[TAIL_LEN..WIN_SAMPLES].fill(0.0);
        self.frames_pushed += 1;
    }

    /// Flush the remaining 240 tail samples at utterance end (total = `400 + (T - 1) * 160`).
    pub fn flush_f32(&mut self, out_f32: &mut Vec<f32>) {
        if self.frames_pushed == 0 {
            return;
        }
        out_f32.reserve(TAIL_LEN);
        for i in 0..TAIL_LEN {
            out_f32.push((self.acc[i] / self.env[i].max(OLA_EPS)) as f32);
        }
        self.reset();
    }

    pub fn f32_to_pcm16(samples: &[f32], out_i16: &mut Vec<i16>) {
        out_i16.reserve(samples.len());
        for &s in samples {
            let clamped = s.clamp(-1.0, 1.0);
            out_i16.push((clamped * 32_767.0).round() as i16);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn forward_stft_to_portable_istft_lossless_steady_state() {
        let n = 16_000usize;
        let wav: Vec<f64> = (0..n)
            .map(|i| {
                let t = i as f64 / 16_000.0;
                0.4 * (2.0 * std::f64::consts::PI * 220.0 * t).sin()
                    + 0.25 * (2.0 * std::f64::consts::PI * 660.0 * t).sin()
            })
            .collect();
        let mut istft = PortableIstft512::new();
        let (tw_re, tw_im) = build_portable_fft_twiddles::<FFT_SIZE>();
        let bitrev = build_portable_fft_bitrev::<FFT_SIZE>();
        let n_frames = 1 + (n - WIN_SAMPLES) / HOP_SAMPLES;
        let mut rec = Vec::new();
        for f in 0..n_frames {
            let mut re = [0.0f64; FFT_SIZE];
            let mut im = [0.0f64; FFT_SIZE];
            for i in 0..WIN_SAMPLES {
                re[i] = wav[f * HOP_SAMPLES + i] * istft.win[i];
            }
            fft_in_place_portable_with_bitrev(&mut re, &mut im, &tw_re, &tw_im, &bitrev);
            let re_f32: Vec<f32> = re[..N_BINS].iter().map(|&v| v as f32).collect();
            let im_f32: Vec<f32> = im[..N_BINS].iter().map(|&v| v as f32).collect();
            istft.push_complex_f32(&re_f32, &im_f32, &mut rec);
        }
        istft.flush_f32(&mut rec);
        assert_eq!(rec.len(), WIN_SAMPLES + (n_frames - 1) * HOP_SAMPLES);
        let mut sig_p = 0.0f64;
        let mut err_p = 0.0f64;
        for i in 400..(rec.len() - 400) {
            sig_p += wav[i] * wav[i];
            let e = wav[i] - f64::from(rec[i]);
            err_p += e * e;
        }
        let snr_db = 10.0 * (sig_p / err_p.max(1e-16)).log10();
        assert!(snr_db > 100.0, "expected >100 dB SNR, got {snr_db:.2} dB");
    }
}
