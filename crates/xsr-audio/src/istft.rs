//! Streaming 0-ULP portable 512-pt IRFFT + exact 400-win / 160-hop Hann OLA synthesizer.

use crate::portable_math::{
    build_portable_fft_bitrev, build_portable_fft_twiddles, exp_portable,
    fft_in_place_portable_with_bitrev, sin_cos_portable, tanh_portable,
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
            let mag = f64::from(exp_portable(spec514[k].clamp(-12.0, 6.0)));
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

fn run_portable_fft_slice(
    re: &mut [f64],
    im: &mut [f64],
    tw_re: &[f64],
    tw_im: &[f64],
    bitrev: &[(u16, u16)],
) {
    match re.len() {
        512 => {
            if let (Ok(r), Ok(i), Ok(tr), Ok(ti)) = (
                <&mut [f64; 512]>::try_from(re),
                <&mut [f64; 512]>::try_from(im),
                <&[f64; 512]>::try_from(tw_re),
                <&[f64; 512]>::try_from(tw_im),
            ) {
                fft_in_place_portable_with_bitrev(r, i, tr, ti, bitrev);
            }
        }
        1024 => {
            if let (Ok(r), Ok(i), Ok(tr), Ok(ti)) = (
                <&mut [f64; 1024]>::try_from(re),
                <&mut [f64; 1024]>::try_from(im),
                <&[f64; 1024]>::try_from(tw_re),
                <&[f64; 1024]>::try_from(tw_im),
            ) {
                fft_in_place_portable_with_bitrev(r, i, tr, ti, bitrev);
            }
        }
        2048 => {
            if let (Ok(r), Ok(i), Ok(tr), Ok(ti)) = (
                <&mut [f64; 2048]>::try_from(re),
                <&mut [f64; 2048]>::try_from(im),
                <&[f64; 2048]>::try_from(tw_re),
                <&[f64; 2048]>::try_from(tw_im),
            ) {
                fft_in_place_portable_with_bitrev(r, i, tr, ti, bitrev);
            }
        }
        other => panic!("unsupported FFT size {other}"),
    }
}

/// Dynamic 0-ULP portable IRFFT + streaming Hann OLA supporting:
/// - `v1.0.0` legacy: `512-pt FFT / 400-win / 160-hop` symmetric Hann (`periodic_hann = false`)
/// - `v1.1` exact-COLA 16 kHz: `512-pt FFT / 480-win / 160-hop` periodic Hann (`sum w^2 = 1.125`)
/// - `v2.0` exact-COLA 24 kHz: `1024-pt FFT / 1024-win / 256-hop` periodic Hann (`sum w^2 = 1.500`)
#[derive(Debug, Clone)]
pub struct PortableIstft {
    pub fft_size: usize,
    pub n_bins: usize,
    pub win_samples: usize,
    pub hop_samples: usize,
    pub periodic_hann: bool,
    pub soft_cubic_head: bool,
    pub zero_dc_bin: bool,
    win: Vec<f64>,
    win2: Vec<f64>,
    win_half_pow: f64,
    tw_re: Vec<f64>,
    tw_im: Vec<f64>,
    bitrev: Vec<(u16, u16)>,
    acc: Vec<f64>,
    env: Vec<f64>,
    re_buf: Vec<f64>,
    im_buf: Vec<f64>,
    frames_pushed: usize,
}

impl PortableIstft {
    pub fn new(
        fft_size: usize,
        win_samples: usize,
        hop_samples: usize,
        periodic_hann: bool,
        soft_cubic_head: bool,
    ) -> Self {
        assert!(
            matches!(fft_size, 512 | 1024 | 2048),
            "PortableIstft supports fft_size 512, 1024, or 2048, got {fft_size}"
        );
        assert!(win_samples <= fft_size && hop_samples > 0 && hop_samples < win_samples);
        let n_bins = fft_size / 2 + 1;
        let mut win = vec![0.0f64; win_samples];
        let mut win2 = vec![0.0f64; win_samples];
        let denom = if periodic_hann {
            win_samples as f64
        } else {
            (win_samples - 1) as f64
        };
        for n in 0..win_samples {
            let ang = 2.0 * std::f64::consts::PI * (n as f64) / denom;
            let (_s, c) = sin_cos_portable(ang);
            let w = f64::from((0.5 - 0.5 * c) as f32);
            win[n] = w;
            win2[n] = w * w;
        }
        let win_half_pow = (win2.iter().sum::<f64>() * 0.5).max(1e-6);
        let (tw_re, tw_im, bitrev) = match fft_size {
            512 => {
                let (tr, ti) = build_portable_fft_twiddles::<512>();
                (tr.to_vec(), ti.to_vec(), build_portable_fft_bitrev::<512>())
            }
            1024 => {
                let (tr, ti) = build_portable_fft_twiddles::<1024>();
                (
                    tr.to_vec(),
                    ti.to_vec(),
                    build_portable_fft_bitrev::<1024>(),
                )
            }
            2048 => {
                let (tr, ti) = build_portable_fft_twiddles::<2048>();
                (
                    tr.to_vec(),
                    ti.to_vec(),
                    build_portable_fft_bitrev::<2048>(),
                )
            }
            _ => unreachable!(),
        };
        Self {
            fft_size,
            n_bins,
            win_samples,
            hop_samples,
            periodic_hann,
            soft_cubic_head,
            zero_dc_bin: false,
            win,
            win2,
            win_half_pow,
            tw_re,
            tw_im,
            bitrev,
            acc: vec![0.0; win_samples],
            env: vec![0.0; win_samples],
            re_buf: vec![0.0; fft_size],
            im_buf: vec![0.0; fft_size],
            frames_pushed: 0,
        }
    }

    pub fn with_zero_dc_bin(mut self, enabled: bool) -> Self {
        self.zero_dc_bin = enabled;
        self
    }

    pub fn reset(&mut self) {
        self.acc.fill(0.0);
        self.env.fill(0.0);
        self.frames_pushed = 0;
    }

    /// Push one Vocos head frame (`2 * n_bins` floats), decoding either Soft-Cubic complex
    /// `(a, b) -> (a^2 + b^2 + 1e-3)(a + jb)` or `(log_mag, phase)` identically to PyTorch.
    pub fn push_head_f32(&mut self, spec: &[f32], out_f32: &mut Vec<f32>) {
        assert_eq!(spec.len(), 2 * self.n_bins);
        self.re_buf.fill(0.0);
        self.im_buf.fill(0.0);
        if self.soft_cubic_head {
            for k in 0..self.n_bins {
                let a = f64::from(spec[k]);
                let b = f64::from(spec[self.n_bins + k]);
                let gain = a * a + b * b + 1e-3;
                self.re_buf[k] = gain * a;
                self.im_buf[k] = gain * b;
            }
        } else {
            for k in 0..self.n_bins {
                let mag = f64::from(exp_portable(spec[k].clamp(-12.0, 6.0)));
                let (s, c) = sin_cos_portable(f64::from(spec[self.n_bins + k]));
                self.re_buf[k] = mag * c;
                self.im_buf[k] = mag * s;
            }
        }
        self.run_irfft_and_ola(out_f32);
    }

    /// Push one Dual-Domain HNS Spectral Residual head frame (`4 * n_bins` floats) + causal STFT
    /// of the excitation ring buffer (`exc_win` of length `win_samples`), computing:
    /// `Z = (4*tanh(0.25*m_re) + j*4*tanh(0.25*m_im)) * RFFT(exc_win * win) + (a^2+b^2+1e-3)(a+jb)`
    pub fn push_hns_residual_head_f32(
        &mut self,
        spec4: &[f32],
        exc_win: &[f32],
        out_f32: &mut Vec<f32>,
    ) {
        let nb = self.n_bins;
        assert_eq!(spec4.len(), 4 * nb);
        assert_eq!(exc_win.len(), self.win_samples);

        // 1. Forward causal RFFT of windowed excitation using internal scratch buffers (0 alloc!)
        self.re_buf.fill(0.0);
        self.im_buf.fill(0.0);
        for i in 0..self.win_samples {
            self.re_buf[i] = f64::from(exc_win[i]) * self.win[i];
        }
        run_portable_fft_slice(
            &mut self.re_buf,
            &mut self.im_buf,
            &self.tw_re,
            &self.tw_im,
            &self.bitrev,
        );

        // 2. Combine complex harmonic filter H * E + soft-cubic aperiodic residual Z_res
        for k in 0..nb {
            let e_re = self.re_buf[k];
            let e_im = self.im_buf[k];
            let a = f64::from(spec4[k]);
            let b = f64::from(spec4[nb + k]);
            let gain = a * a + b * b + 1e-3;
            let re_res = gain * a;
            let im_res = gain * b;
            let m_re = 4.0 * f64::from(tanh_portable(0.25 * spec4[2 * nb + k]));
            let m_im = 4.0 * f64::from(tanh_portable(0.25 * spec4[3 * nb + k]));
            self.re_buf[k] = (m_re * e_re - m_im * e_im) + re_res;
            self.im_buf[k] = (m_re * e_im + m_im * e_re) + im_res;
        }
        self.run_irfft_and_ola(out_f32);
    }

    /// Build sparse 2-tap ERB-to-bin interpolation table `[(lo_erb, hi_erb, w_hi); n_bins]`
    /// matching PyTorch `build_erb_to_bin_matrix` with 2 FMAs/bin and zero heap allocs at runtime.
    pub fn build_erb_to_bin_table(n_erb: usize, n_bins: usize, sr: u32) -> Vec<(usize, usize, f32)> {
        let nyq = 0.5 * f64::from(sr);
        let max_erb = 21.4 * (1.0 + 0.00437 * nyq).log10();
        let mut centers = Vec::with_capacity(n_erb);
        for e in 0..n_erb {
            let frac = if n_erb > 1 {
                (e as f64) / ((n_erb - 1) as f64)
            } else {
                0.0
            };
            centers.push(frac * max_erb);
        }
        let mut table = Vec::with_capacity(n_bins);
        for b in 0..n_bins {
            let f = nyq * (b as f64) / ((n_bins - 1).max(1) as f64);
            let ef = 21.4 * (1.0 + 0.00437 * f).log10();
            let idx = centers.partition_point(|&c| c < ef);
            if idx == 0 {
                table.push((0, 0, 0.0));
            } else if idx >= n_erb {
                table.push((n_erb - 1, n_erb - 1, 0.0));
            } else {
                let c0 = centers[idx - 1];
                let c1 = centers[idx];
                let w = ((ef - c0) / (c1 - c0).max(1e-6)) as f32;
                table.push((idx - 1, idx, w));
            }
        }
        table
    }

    /// Build XSR v4.0.0 96-band hybrid piecewise-ERB -> FFT bin interpolation table
    /// (`48 ERB [0..8k) + 32 fine linear [8k..16k) + 16 smooth air [16k..nyq]`),
    /// matching PyTorch `build_hybrid_erb96_to_bin_matrix` with 2 FMAs/bin and 0 allocs!
    pub fn build_hybrid_erb96_to_bin_table(
        n_erb: usize,
        n_bins: usize,
        sr: u32,
    ) -> Vec<(usize, usize, f32)> {
        if n_erb != 96 {
            return Self::build_erb_to_bin_table(n_erb, n_bins, sr);
        }
        let nyq = 0.5 * f64::from(sr);
        let e_hi = 21.4 * (1.0 + 0.00437 * 8000.0f64).log10();
        let mut centers = Vec::with_capacity(96);
        for i in 0..48 {
            let e = e_hi * (i as f64) / 48.0;
            let f = (10.0f64.powf(e / 21.4) - 1.0) / 0.00437;
            centers.push(f);
        }
        for i in 0..32 {
            let f = 8000.0 + (8000.0 * (i as f64) / 32.0);
            centers.push(f);
        }
        for i in 0..16 {
            let f = 16000.0 + ((nyq - 16000.0) * (i as f64) / 15.0);
            centers.push(f);
        }
        let mut table = Vec::with_capacity(n_bins);
        for b in 0..n_bins {
            let f = nyq * (b as f64) / ((n_bins - 1).max(1) as f64);
            let idx = centers.partition_point(|&c| c < f);
            if idx == 0 {
                table.push((0, 0, 0.0));
            } else if idx >= n_erb {
                table.push((n_erb - 1, n_erb - 1, 0.0));
            } else {
                let c0 = centers[idx - 1];
                let c1 = centers[idx];
                let w = ((f - c0) / (c1 - c0).max(1e-6)) as f32;
                table.push((idx - 1, idx, w));
            }
        }
        table
    }

    /// Precompute per-ERB inverse weight sum `1.0 / max(sum_b erb_to_bin[e, b], 1e-6)`
    /// for O(n_bins) sparse per-band energy normalization in Source-True v5.
    pub fn build_erb_inv_w_sum(n_erb: usize, erb_table: &[(usize, usize, f32)]) -> Vec<f64> {
        let mut w_sum = vec![0.0f64; n_erb];
        for &(e0, e1, wh) in erb_table {
            w_sum[e0] += f64::from(1.0 - wh);
            w_sum[e1] += f64::from(wh);
        }
        w_sum.into_iter().map(|s| 1.0 / s.max(1e-6)).collect()
    }

    /// XSR v5.0.0 Source-True Vocoder Synthesis:
    /// `Z = H_h_unclamped(0..hb) * E_harm + G_erb96_energy_norm * E_noise_shaped`
    /// ZERO deterministic `T`, ZERO post-iSTFT burst loop, ZERO quiet-frame smoothing!
    /// Uses single-FFT dual real-signal packing (`FFT(h + j*n)`) + sparse 2-tap `erb_to_bin`
    /// and per-band energy normalization matching Python `XsrVocos.forward_spec` (`source_true_v5`).
    #[allow(clippy::too_many_arguments)]
    pub fn push_source_true_v5_f32(
        &mut self,
        head_out: &[f32],
        exc_harm_win: &[f32],
        exc_noise_win: &[f32],
        harm_bins: usize,
        erb_table: &[(usize, usize, f32)],
        erb_inv_w_sum: &[f64],
        room_floor: &[f32],
        out_f32: &mut Vec<f32>,
    ) {
        let nb = self.n_bins;
        let n = self.fft_size;
        let hb = harm_bins.min(nb);
        let n_erb = erb_inv_w_sum.len();
        assert_eq!(head_out.len(), 2 * hb + n_erb);
        assert_eq!(exc_harm_win.len(), self.win_samples);
        assert_eq!(exc_noise_win.len(), self.win_samples);
        assert_eq!(erb_table.len(), nb);
        assert_eq!(room_floor.len(), n_erb);
        assert!(n_erb <= 128 && nb <= 1025);

        // Single-FFT dual real-signal packing: FFT(harm + j*noise) -> both RFFTs in 1 FFT!
        self.re_buf.fill(0.0);
        self.im_buf.fill(0.0);
        for i in 0..self.win_samples {
            let w = self.win[i];
            self.re_buf[i] = f64::from(exc_harm_win[i]) * w;
            self.im_buf[i] = f64::from(exc_noise_win[i]) * w;
        }
        run_portable_fft_slice(
            &mut self.re_buf,
            &mut self.im_buf,
            &self.tw_re,
            &self.tw_im,
            &self.bitrev,
        );

        // Pass 1: Unpack RFFT(harm) [0..hb], RFFT(noise) [0..nb], and accumulate sparse ERB power.
        let mut eh_re = [0.0f64; 1025];
        let mut eh_im = [0.0f64; 1025];
        let mut en_re = [0.0f64; 1025];
        let mut en_im = [0.0f64; 1025];
        let mut band_pow = [0.0f64; 128];
        for k in 0..nb {
            let nk = if k == 0 { 0 } else { n - k };
            let zr = self.re_buf[k];
            let zi = self.im_buf[k];
            let c_zr = self.re_buf[nk];
            let c_zi = -self.im_buf[nk];

            if k < hb {
                eh_re[k] = 0.5 * (zr + c_zr);
                eh_im[k] = 0.5 * (zi + c_zi);
            }
            let nr = 0.5 * (zi - c_zi);
            let ni = -0.5 * (zr - c_zr);
            en_re[k] = nr;
            en_im[k] = ni;

            let en_p = nr * nr + ni * ni;
            let (e0, e1, wh) = erb_table[k];
            band_pow[e0] += en_p * f64::from(1.0 - wh);
            band_pow[e1] += en_p * f64::from(wh);
        }

        // Pass 2: Per-band energy-normalized effective 96-ERB gains.
        let mut g_eff_erb = [0.0f64; 128];
        let g_raw = &head_out[2 * hb..2 * hb + n_erb];
        let inv_expected = 1.0 / self.win_half_pow;
        for e in 0..n_erb {
            let x = g_raw[e] - 1.5;
            let sp = if x > 20.0 {
                f64::from(x)
            } else if x < -20.0 {
                f64::from(exp_portable(x))
            } else {
                (1.0 + f64::from(exp_portable(x))).ln()
            };
            let g_erb = 0.35 * sp + f64::from(room_floor[e]);
            let bp_norm = band_pow[e] * erb_inv_w_sum[e];
            let ratio = (bp_norm * inv_expected).clamp(0.0625, 16.0);
            let band_scale = 1.0 / ratio.sqrt();
            g_eff_erb[e] = g_erb * band_scale;
        }

        // Pass 3: Combine unclamped harmonic filter H_h (0..hb) + energy-normalized 96-ERB noise N.
        for k in 0..nb {
            let (e0, e1, wh) = erb_table[k];
            let g_k = g_eff_erb[e0] * f64::from(1.0 - wh) + g_eff_erb[e1] * f64::from(wh);
            let mut z_re = g_k * en_re[k];
            let mut z_im = g_k * en_im[k];

            if k < hb {
                let mr = f64::from(head_out[k]);
                let mi = f64::from(head_out[hb + k]);
                let r_m = (mr * mr + mi * mi + 1e-6).sqrt();
                let exp_arg = ((0.5 * (r_m - 1.0)) as f32).clamp(-4.0, 2.2);
                let h_scale = f64::from(exp_portable(exp_arg));
                let m_re = h_scale * mr;
                let m_im = h_scale * mi;

                z_re += m_re * eh_re[k] - m_im * eh_im[k];
                z_im += m_re * eh_im[k] + m_im * eh_re[k];
            }
            self.re_buf[k] = z_re;
            self.im_buf[k] = z_im;
        }
        self.run_irfft_and_ola(out_f32);
    }

    /// XSR v4.0.0 4-Component LivingVoice Vocoder Synthesis:
    /// `Z = H_h_unclamped * E_harm + G_erb96_smoothed * E_noise_glottal + g_sil * T`
    /// Uses single-FFT dual real-signal packing (`FFT(h + j*n)`) — **0 extra FFTs and 0 sin/cos!**
    #[allow(clippy::too_many_arguments)]
    pub fn push_four_comp_v4_f32(
        &mut self,
        head_out: &[f32],
        exc_harm_win: &[f32],
        exc_noise_win: &[f32],
        harm_bins: usize,
        erb_table: &[(usize, usize, f32)],
        g_sil: f32,
        g_erb_smoothed: &[f32],
        out_f32: &mut Vec<f32>,
    ) {
        let nb = self.n_bins;
        let n = self.fft_size;
        let hb = harm_bins.min(nb);
        assert_eq!(exc_harm_win.len(), self.win_samples);
        assert_eq!(exc_noise_win.len(), self.win_samples);
        assert_eq!(erb_table.len(), nb);

        // Single-FFT dual real-signal packing: FFT(harm + j*noise) -> both RFFTs in 1 FFT!
        self.re_buf.fill(0.0);
        self.im_buf.fill(0.0);
        for i in 0..self.win_samples {
            let w = self.win[i];
            self.re_buf[i] = f64::from(exc_harm_win[i]) * w;
            self.im_buf[i] = f64::from(exc_noise_win[i]) * w;
        }
        run_portable_fft_slice(
            &mut self.re_buf,
            &mut self.im_buf,
            &self.tw_re,
            &self.tw_im,
            &self.bitrev,
        );

        let g_sil_f64 = f64::from(g_sil);
        let mut out_re = [0.0f64; 1025];
        let mut out_im = [0.0f64; 1025];
        for k in 0..nb {
            let nk = if k == 0 { 0 } else { n - k };
            let zr = self.re_buf[k];
            let zi = self.im_buf[k];
            let c_zr = self.re_buf[nk];
            let c_zi = -self.im_buf[nk];

            let eh_re = 0.5 * (zr + c_zr);
            let eh_im = 0.5 * (zi + c_zi);
            let en_re = 0.5 * (zi - c_zi);
            let en_im = -0.5 * (zr - c_zr);

            let (e0, e1, wh) = erb_table[k];
            let g_k = f64::from(g_erb_smoothed[e0]) * f64::from(1.0 - wh)
                + f64::from(g_erb_smoothed[e1]) * f64::from(wh);
            let mut z_re = g_k * en_re;
            let mut z_im = g_k * en_im;

            if k < hb {
                let a = f64::from(head_out[k]);
                let b = f64::from(head_out[hb + k]);
                let tg = (a * a + b * b + 1e-3) * g_sil_f64;

                // Unclamped 0-to-48x smooth radial harmonic filter H_h (deep -inf dB valleys + unclamped peaks, 0 trig, 0 div-by-r!)
                let mr = f64::from(head_out[2 * hb + k]);
                let mi = f64::from(head_out[3 * hb + k]);
                let r_m = (mr * mr + mi * mi + 1e-6).sqrt();
                let exp_arg = ((0.5 * (r_m - 1.0)) as f32).clamp(-4.0, 2.2);
                let h_scale = f64::from(exp_portable(exp_arg));
                let m_re = h_scale * mr;
                let m_im = h_scale * mi;

                z_re += (m_re * eh_re - m_im * eh_im) + tg * a;
                z_im += (m_re * eh_im + m_im * eh_re) + tg * b;
            }
            out_re[k] = z_re;
            out_im[k] = z_im;
        }
        for k in 0..nb {
            self.re_buf[k] = out_re[k];
            self.im_buf[k] = out_im[k];
        }
        self.run_irfft_and_ola(out_f32);
    }

    /// XSR v3.0.0 3-Component Causal Vocoder Synthesis (`Z = H_h*E_harm + G_n(80-ERB)*E_noise + T`).
    ///
    /// Uses 2 portable RFFTs (or 1 dual-channel real-FFT packing: `RFFT(exc_harm + j * exc_noise)`
    /// in a SINGLE FFT call — **2× faster than 2 separate FFTs!**).
    pub fn push_three_comp_v3_f32(
        &mut self,
        head_out: &[f32],
        exc_harm_win: &[f32],
        exc_noise_win: &[f32],
        harm_bins: usize,
        erb_table: &[(usize, usize, f32)],
        out_f32: &mut Vec<f32>,
    ) {
        let nb = self.n_bins;
        let n = self.fft_size;
        let hb = harm_bins.min(nb);
        let n_erb = head_out.len() - 4 * hb;
        assert_eq!(exc_harm_win.len(), self.win_samples);
        assert_eq!(exc_noise_win.len(), self.win_samples);
        assert_eq!(erb_table.len(), nb);

        // Single-FFT dual real-signal trick: FFT(h + j*n) gives BOTH RFFT(h) and RFFT(n) in 1 FFT!
        self.re_buf.fill(0.0);
        self.im_buf.fill(0.0);
        for i in 0..self.win_samples {
            let w = self.win[i];
            self.re_buf[i] = f64::from(exc_harm_win[i]) * w;
            self.im_buf[i] = f64::from(exc_noise_win[i]) * w;
        }
        run_portable_fft_slice(
            &mut self.re_buf,
            &mut self.im_buf,
            &self.tw_re,
            &self.tw_im,
            &self.bitrev,
        );

        // Precompute softplus(g_raw - 3.5) * 0.25 for the 80 ERB noise bands on the stack!
        let mut g_erb = [0.0f64; 128];
        let g_slice = &head_out[4 * hb..4 * hb + n_erb];
        for (e, &raw) in g_slice.iter().enumerate() {
            let x = raw - 3.5;
            let sp = if x > 20.0 {
                f64::from(x)
            } else if x < -20.0 {
                f64::from(exp_portable(x))
            } else {
                (1.0 + f64::from(exp_portable(x))).ln()
            };
            g_erb[e] = 0.25 * sp;
        }

        // Unpack RFFT(harm) and RFFT(noise) from conjugate symmetry of Z = FFT(harm + j*noise)
        // Z_h[k] = 0.5 * (Z[k] + conj(Z[N-k])), Z_n[k] = -0.5j * (Z[k] - conj(Z[N-k]))
        let mut out_re = [0.0f64; 1025];
        let mut out_im = [0.0f64; 1025];
        for k in 0..nb {
            let nk = if k == 0 { 0 } else { n - k };
            let zr = self.re_buf[k];
            let zi = self.im_buf[k];
            let c_zr = self.re_buf[nk];
            let c_zi = -self.im_buf[nk];

            let eh_re = 0.5 * (zr + c_zr);
            let eh_im = 0.5 * (zi + c_zi);
            let en_re = 0.5 * (zi - c_zi);
            let en_im = -0.5 * (zr - c_zr);

            let (e0, e1, wh) = erb_table[k];
            let g_k = g_erb[e0] * f64::from(1.0 - wh) + g_erb[e1] * f64::from(wh);
            let mut z_re = g_k * en_re;
            let mut z_im = g_k * en_im;

            if k < hb {
                let a = f64::from(head_out[k]);
                let b = f64::from(head_out[hb + k]);
                let tg = a * a + b * b + 1e-3;
                let m_re = 4.0 * f64::from(tanh_portable(0.25 * head_out[2 * hb + k]));
                let m_im = 4.0 * f64::from(tanh_portable(0.25 * head_out[3 * hb + k]));
                z_re += (m_re * eh_re - m_im * eh_im) + tg * a;
                z_im += (m_re * eh_im + m_im * eh_re) + tg * b;
            }
            out_re[k] = z_re;
            out_im[k] = z_im;
        }
        for k in 0..nb {
            self.re_buf[k] = out_re[k];
            self.im_buf[k] = out_im[k];
        }
        self.run_irfft_and_ola(out_f32);
    }

    /// Push one raw half-complex STFT frame (`re[0..n_bins], im[0..n_bins]`).
    pub fn push_complex_f32(&mut self, re_in: &[f32], im_in: &[f32], out_f32: &mut Vec<f32>) {
        assert_eq!(re_in.len(), self.n_bins);
        assert_eq!(im_in.len(), self.n_bins);
        self.re_buf.fill(0.0);
        self.im_buf.fill(0.0);
        for k in 0..self.n_bins {
            self.re_buf[k] = f64::from(re_in[k]);
            self.im_buf[k] = f64::from(im_in[k]);
        }
        self.run_irfft_and_ola(out_f32);
    }

    fn run_irfft_and_ola(&mut self, out_f32: &mut Vec<f32>) {
        let n = self.fft_size;
        let nb = self.n_bins;
        if self.zero_dc_bin {
            self.re_buf[0] = 0.0;
            self.im_buf[0] = 0.0;
            if nb > 1 {
                self.re_buf[1] *= 0.25;
                self.im_buf[1] *= 0.25;
            }
        }
        self.im_buf[0] = 0.0;
        self.im_buf[nb - 1] = 0.0;
        for k in 1..(nb - 1) {
            self.re_buf[n - k] = self.re_buf[k];
            self.im_buf[n - k] = -self.im_buf[k];
        }
        for v in self.im_buf.iter_mut() {
            *v = -*v;
        }
        run_portable_fft_slice(
            &mut self.re_buf,
            &mut self.im_buf,
            &self.tw_re,
            &self.tw_im,
            &self.bitrev,
        );
        let inv_n = 1.0 / (n as f64);
        for i in 0..self.win_samples {
            let x = self.re_buf[i] * inv_n;
            self.acc[i] += x * self.win[i];
            self.env[i] += self.win2[i];
        }
        let hop = self.hop_samples;
        let tail = self.win_samples - hop;
        // For exact-COLA periodic Hann, clamp small startup edge denominators to 0.25 so
        // first-hop errors are never amplified +39.6 dB; legacy v1.0.0 keeps OLA_EPS = 1e-4 exact!
        let eps = if self.periodic_hann { 0.25 } else { OLA_EPS };
        out_f32.reserve(hop);
        for i in 0..hop {
            out_f32.push((self.acc[i] / self.env[i].max(eps)) as f32);
        }
        self.acc.copy_within(hop..self.win_samples, 0);
        self.env.copy_within(hop..self.win_samples, 0);
        self.acc[tail..self.win_samples].fill(0.0);
        self.env[tail..self.win_samples].fill(0.0);
        self.frames_pushed += 1;
    }

    pub fn flush_f32(&mut self, out_f32: &mut Vec<f32>) {
        if self.frames_pushed == 0 {
            return;
        }
        let tail = self.win_samples - self.hop_samples;
        let eps = if self.periodic_hann { 0.25 } else { OLA_EPS };
        out_f32.reserve(tail);
        for i in 0..tail {
            out_f32.push((self.acc[i] / self.env[i].max(eps)) as f32);
        }
        self.reset();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_cola_16k_24k_48k_lossless_and_zero_ripple() {
        for (fft, win, hop, sr, expected_env) in [
            (512usize, 480usize, 160usize, 16_000.0f64, 1.125f64),
            (1024, 1024, 256, 24_000.0, 1.5),
            (1024, 960, 240, 24_000.0, 1.5),
            (2048, 1920, 480, 48_000.0, 1.5),
        ] {
            let mut istft = PortableIstft::new(fft, win, hop, true, false);
            // Verify steady-state COLA envelope is exact constant (0.000% hop-rate ripple!)
            let mut sum_w2 = vec![0.0f64; win * 4];
            let n_ov = (sum_w2.len() - win) / hop + 1;
            for f in 0..n_ov {
                for i in 0..win {
                    sum_w2[f * hop + i] += istft.win2[i];
                }
            }
            for &e in &sum_w2[win..sum_w2.len() - win] {
                assert!(
                    (e - expected_env).abs() < 1e-5,
                    "COLA ripple for ({fft},{win},{hop}): got {e}, expected {expected_env}"
                );
            }

            // Isolate the overlap-add path from the learned spectrum. Run at the
            // profile's own sample rate so each probe crosses its real hop harmonics.
            let n = win + 64 * hop;
            let tone = |f: f64, t: f64| (std::f64::consts::TAU * f * t).sin();
            for (name, wav) in [
                (
                    "impulse",
                    (0..n)
                        .map(|i| if i == n / 2 + 1 { 0.8 } else { 0.0 })
                        .collect::<Vec<_>>(),
                ),
                (
                    "stationary",
                    (0..n)
                        .map(|i| {
                            let t = i as f64 / sr;
                            0.4 * tone(330.0, t) + 0.25 * tone(1980.0, t)
                        })
                        .collect(),
                ),
                (
                    "swept-f0",
                    (0..n)
                        .map(|i| {
                            let t = i as f64 / sr;
                            let phase_cycles = t * (75.0 + 175.0 * i as f64 / n as f64);
                            0.4 * tone(1.0, phase_cycles) + 0.25 * tone(5.0, phase_cycles)
                        })
                        .collect(),
                ),
            ] {
                istft.reset();
                let mut rec = Vec::new();
                for f in 0..=64 {
                    let mut re = vec![0.0f64; fft];
                    let mut im = vec![0.0f64; fft];
                    for i in 0..win {
                        re[i] = wav[f * hop + i] * istft.win[i];
                    }
                    run_portable_fft_slice(
                        &mut re,
                        &mut im,
                        &istft.tw_re,
                        &istft.tw_im,
                        &istft.bitrev,
                    );
                    let re_f32: Vec<f32> = re[..istft.n_bins].iter().map(|&v| v as f32).collect();
                    let im_f32: Vec<f32> = im[..istft.n_bins].iter().map(|&v| v as f32).collect();
                    istft.push_complex_f32(&re_f32, &im_f32, &mut rec);
                }
                istft.flush_f32(&mut rec);
                assert_eq!(rec.len(), n);
                let mut sig_p = 0.0f64;
                let mut err_p = 0.0f64;
                for i in win..(rec.len() - win) {
                    sig_p += wav[i] * wav[i];
                    let e = wav[i] - f64::from(rec[i]);
                    err_p += e * e;
                }
                let snr_db = 10.0 * (sig_p / err_p.max(1e-16)).log10();
                assert!(
                    snr_db > 100.0,
                    "{name} ({fft},{win},{hop}) SNR: {snr_db:.2} dB"
                );
            }
        }
    }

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

    #[test]
    fn source_true_v5_energy_norm_and_zero_t_parity() {
        let fft = 2048usize;
        let win = 1920usize;
        let hop = 480usize;
        let nb = fft / 2 + 1;
        let hb = 427usize;
        let n_erb = 96usize;
        let sr = 48_000u32;

        let mut istft = PortableIstft::new(fft, win, hop, true, true).with_zero_dc_bin(true);
        let erb_table = PortableIstft::build_hybrid_erb96_to_bin_table(n_erb, nb, sr);
        let erb_inv_w_sum = PortableIstft::build_erb_inv_w_sum(n_erb, &erb_table);
        let room_floor = vec![exp_portable(-6.2); n_erb];
        let head_out: Vec<f32> = (0..(2 * hb + n_erb))
            .map(|i| (((i * 37 + 13) % 101) as f32 / 50.0) - 1.0)
            .collect();

        // 1. Zero excitation -> identically zero output (ZERO deterministic T!)
        let zeros = vec![0.0f32; win];
        let mut out_z = Vec::new();
        istft.push_source_true_v5_f32(
            &head_out,
            &zeros,
            &zeros,
            hb,
            &erb_table,
            &erb_inv_w_sum,
            &room_floor,
            &mut out_z,
        );
        istft.flush_f32(&mut out_z);
        assert!(out_z.iter().all(|&v| v == 0.0), "v5 must have zero T");

        // 2. Non-zero excitation: verify packed FFT + sparse 2-tap energy norm matches explicit
        // separate RFFTs + dense erb_to_bin / erb_energy_norm reference to < 1e-5!
        let exc_h: Vec<f32> = (0..win)
            .map(|i| (std::f64::consts::TAU * 220.0 * (i as f64) / f64::from(sr)).sin() as f32 * 0.2)
            .collect();
        let exc_n: Vec<f32> = (0..win)
            .map(|i| (((i * 1103515245 + 12345) & 0xFFFF) as f32 / 32768.0) - 1.0)
            .collect();

        istft.reset();
        let mut out_fast = Vec::new();
        istft.push_source_true_v5_f32(
            &head_out,
            &exc_h,
            &exc_n,
            hb,
            &erb_table,
            &erb_inv_w_sum,
            &room_floor,
            &mut out_fast,
        );
        istft.flush_f32(&mut out_fast);

        // Build explicit dense matrix reference
        let mut erb_mat = vec![vec![0.0f64; nb]; n_erb];
        for (b, &(e0, e1, wh)) in erb_table.iter().enumerate() {
            erb_mat[e0][b] += f64::from(1.0 - wh);
            erb_mat[e1][b] += f64::from(wh);
        }
        let mut hr = vec![0.0f64; fft];
        let mut hi = vec![0.0f64; fft];
        let mut nr = vec![0.0f64; fft];
        let mut ni = vec![0.0f64; fft];
        for i in 0..win {
            hr[i] = f64::from(exc_h[i]) * istft.win[i];
            nr[i] = f64::from(exc_n[i]) * istft.win[i];
        }
        run_portable_fft_slice(&mut hr, &mut hi, &istft.tw_re, &istft.tw_im, &istft.bitrev);
        run_portable_fft_slice(&mut nr, &mut ni, &istft.tw_re, &istft.tw_im, &istft.bitrev);

        let w_pow = istft.win2.iter().sum::<f64>() * 0.5;
        let mut g_eff_erb = vec![0.0f64; n_erb];
        for e in 0..n_erb {
            let mut w_sum = 0.0f64;
            let mut bp = 0.0f64;
            for b in 0..nb {
                w_sum += erb_mat[e][b];
                bp += (nr[b] * nr[b] + ni[b] * ni[b]) * erb_mat[e][b];
            }
            let x = head_out[2 * hb + e] - 1.5;
            let sp = (1.0 + f64::from(exp_portable(x))).ln();
            let g_erb = 0.35 * sp + f64::from(room_floor[e]);
            let band_scale = 1.0 / ((bp / w_sum.max(1e-6)) / w_pow).clamp(0.0625, 16.0).sqrt();
            g_eff_erb[e] = g_erb * band_scale;
        }
        let mut ref_re = vec![0.0f32; nb];
        let mut ref_im = vec![0.0f32; nb];
        for b in 0..nb {
            let mut g_b = 0.0f64;
            for e in 0..n_erb {
                g_b += g_eff_erb[e] * erb_mat[e][b];
            }
            let mut zr = g_b * nr[b];
            let mut zi = g_b * ni[b];
            if b < hb {
                let mr = f64::from(head_out[b]);
                let mi = f64::from(head_out[hb + b]);
                let r_m = (mr * mr + mi * mi + 1e-6).sqrt();
                let hs = f64::from(exp_portable(((0.5 * (r_m - 1.0)) as f32).clamp(-4.0, 2.2)));
                zr += (hs * mr) * hr[b] - (hs * mi) * hi[b];
                zi += (hs * mr) * hi[b] + (hs * mi) * hr[b];
            }
            ref_re[b] = zr as f32;
            ref_im[b] = zi as f32;
        }
        istft.reset();
        let mut out_ref = Vec::new();
        istft.push_complex_f32(&ref_re, &ref_im, &mut out_ref);
        istft.flush_f32(&mut out_ref);

        assert_eq!(out_fast.len(), out_ref.len());
        let max_diff = out_fast
            .iter()
            .zip(&out_ref)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_diff < 1e-5, "v5 sparse vs dense ref max_diff={max_diff}");
    }
}
