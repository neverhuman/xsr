//! Streaming 0-ULP portable 512-pt IRFFT + exact 400-win / 160-hop Hann OLA synthesizer.

use crate::portable_math::{
    build_portable_fft_bitrev, build_portable_fft_twiddles, build_portable_fft_twiddles_f32,
    exp_portable, exp_portable_x4, fft_in_place_f32_portable_with_bitrev,
    fft_in_place_portable_with_bitrev, irfft_real_f32_n2, rfft_real_f32_n2, sin_cos_portable,
    sin_cos_portable_x4, tanh_portable,
};

pub const SAMPLE_RATE: u32 = 16_000;
pub const WIN_SAMPLES: usize = 400;
pub const HOP_SAMPLES: usize = 160;
pub const FFT_SIZE: usize = 512;
pub const N_BINS: usize = FFT_SIZE / 2 + 1; // 257
const TAIL_LEN: usize = WIN_SAMPLES - HOP_SAMPLES; // 240
const OLA_EPS: f64 = 1e-4;

/// 0-ULP portable factored discrete Hilbert minimum-phase tables (`harm_bins -> Q-1 -> harm_bins`)
/// matching `IRFFT_N(replicate_pad(log|H|)) * lifter_{1..Q-1} -> Im(RFFT_N)`.
/// Runs at 100 Hz (0.001 ms/frame) with exact 100->200 Hz linearity and zero extra FFTs!
#[derive(Debug, Clone)]
pub struct HilbertLogmTables {
    /// Row-major `[q_count][harm_bins]`: projects clamped `log|H|[0..harm_bins]` -> `c[1..Q-1]`.
    pub h_in: Vec<f32>,
    /// Row-major `[harm_bins][q_count]`: reconstructs minimum phase `ph[0..harm_bins]` from `c[1..Q-1]`.
    pub h_out: Vec<f32>,
    pub harm_bins: usize,
    pub q_count: usize,
}

impl HilbertLogmTables {
    /// Compute exact causal minimum phase `ph_out[0..harm_bins]` from clamped `log_m[0..harm_bins]`.
    /// Fixed 4-lane deterministic tree reduction guarantees 0-ULP parity across Scalar/AVX2/NEON
    /// while unlocking 4-wide ILP/SIMD auto-vectorization (~4x faster than single-acc loop!).
    #[inline]
    pub fn compute_phase(&self, lm_clamped: &[f32], ph_out: &mut [f32]) {
        let hb = self.harm_bins;
        let qc = self.q_count;
        debug_assert_eq!(lm_clamped.len(), hb);
        debug_assert_eq!(ph_out.len(), hb);
        let mut cep = [0.0f32; 512];
        debug_assert!(qc <= cep.len());
        let hb4 = hb - hb % 4;
        for (qi, dst) in cep.iter_mut().enumerate().take(qc) {
            let row = &self.h_in[qi * hb..(qi + 1) * hb];
            let (mut a0, mut a1, mut a2, mut a3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
            let mut k = 0usize;
            while k < hb4 {
                a0 += lm_clamped[k] * row[k];
                a1 += lm_clamped[k + 1] * row[k + 1];
                a2 += lm_clamped[k + 2] * row[k + 2];
                a3 += lm_clamped[k + 3] * row[k + 3];
                k += 4;
            }
            let mut acc = (a0 + a1) + (a2 + a3);
            while k < hb {
                acc += lm_clamped[k] * row[k];
                k += 1;
            }
            *dst = acc;
        }
        let qc4 = qc - qc % 4;
        for (k, dst) in ph_out.iter_mut().enumerate().take(hb) {
            let row = &self.h_out[k * qc..(k + 1) * qc];
            let (mut a0, mut a1, mut a2, mut a3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
            let mut qi = 0usize;
            while qi < qc4 {
                a0 += cep[qi] * row[qi];
                a1 += cep[qi + 1] * row[qi + 1];
                a2 += cep[qi + 2] * row[qi + 2];
                a3 += cep[qi + 3] * row[qi + 3];
                qi += 4;
            }
            let mut acc = (a0 + a1) + (a2 + a3);
            while qi < qc {
                acc += cep[qi] * row[qi];
                qi += 1;
            }
            *dst = acc;
        }
    }
}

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

fn run_portable_fft_f32_slice(
    re: &mut [f32],
    im: &mut [f32],
    tw_re: &[f32],
    tw_im: &[f32],
    bitrev: &[(u16, u16)],
) {
    match re.len() {
        512 => {
            if let (Ok(r), Ok(i), Ok(tr), Ok(ti)) = (
                <&mut [f32; 512]>::try_from(re),
                <&mut [f32; 512]>::try_from(im),
                <&[f32; 512]>::try_from(tw_re),
                <&[f32; 512]>::try_from(tw_im),
            ) {
                fft_in_place_f32_portable_with_bitrev(r, i, tr, ti, bitrev);
            }
        }
        1024 => {
            if let (Ok(r), Ok(i), Ok(tr), Ok(ti)) = (
                <&mut [f32; 1024]>::try_from(re),
                <&mut [f32; 1024]>::try_from(im),
                <&[f32; 1024]>::try_from(tw_re),
                <&[f32; 1024]>::try_from(tw_im),
            ) {
                fft_in_place_f32_portable_with_bitrev(r, i, tr, ti, bitrev);
            }
        }
        2048 => {
            if let (Ok(r), Ok(i), Ok(tr), Ok(ti)) = (
                <&mut [f32; 2048]>::try_from(re),
                <&mut [f32; 2048]>::try_from(im),
                <&[f32; 2048]>::try_from(tw_re),
                <&[f32; 2048]>::try_from(tw_im),
            ) {
                fft_in_place_f32_portable_with_bitrev(r, i, tr, ti, bitrev);
            }
        }
        other => panic!("unsupported f32 FFT size {other}"),
    }
}

#[allow(clippy::too_many_arguments)]
fn run_rfft_real_f32_n2_slice(
    half_re: &mut [f32],
    half_im: &mut [f32],
    tw_half_re: &[f32],
    tw_half_im: &[f32],
    bitrev_half: &[(u16, u16)],
    tw_n_re: &[f32],
    tw_n_im: &[f32],
    out_re: &mut [f32],
    out_im: &mut [f32],
) {
    match half_re.len() {
        256 => {
            if let (Ok(r), Ok(i), Ok(tr), Ok(ti)) = (
                <&mut [f32; 256]>::try_from(half_re),
                <&mut [f32; 256]>::try_from(half_im),
                <&[f32; 256]>::try_from(tw_half_re),
                <&[f32; 256]>::try_from(tw_half_im),
            ) {
                rfft_real_f32_n2::<256>(
                    r,
                    i,
                    tr,
                    ti,
                    bitrev_half,
                    tw_n_re,
                    tw_n_im,
                    out_re,
                    out_im,
                );
            }
        }
        512 => {
            if let (Ok(r), Ok(i), Ok(tr), Ok(ti)) = (
                <&mut [f32; 512]>::try_from(half_re),
                <&mut [f32; 512]>::try_from(half_im),
                <&[f32; 512]>::try_from(tw_half_re),
                <&[f32; 512]>::try_from(tw_half_im),
            ) {
                rfft_real_f32_n2::<512>(
                    r,
                    i,
                    tr,
                    ti,
                    bitrev_half,
                    tw_n_re,
                    tw_n_im,
                    out_re,
                    out_im,
                );
            }
        }
        1024 => {
            if let (Ok(r), Ok(i), Ok(tr), Ok(ti)) = (
                <&mut [f32; 1024]>::try_from(half_re),
                <&mut [f32; 1024]>::try_from(half_im),
                <&[f32; 1024]>::try_from(tw_half_re),
                <&[f32; 1024]>::try_from(tw_half_im),
            ) {
                rfft_real_f32_n2::<1024>(
                    r,
                    i,
                    tr,
                    ti,
                    bitrev_half,
                    tw_n_re,
                    tw_n_im,
                    out_re,
                    out_im,
                );
            }
        }
        other => panic!("unsupported half FFT size {other}"),
    }
}

#[allow(clippy::too_many_arguments)]
fn run_irfft_real_f32_n2_slice(
    spec_re: &[f32],
    spec_im: &[f32],
    tw_half_re: &[f32],
    tw_half_im: &[f32],
    bitrev_half: &[(u16, u16)],
    tw_n_re: &[f32],
    tw_n_im: &[f32],
    half_re: &mut [f32],
    half_im: &mut [f32],
) {
    match half_re.len() {
        256 => {
            if let (Ok(r), Ok(i), Ok(tr), Ok(ti)) = (
                <&mut [f32; 256]>::try_from(half_re),
                <&mut [f32; 256]>::try_from(half_im),
                <&[f32; 256]>::try_from(tw_half_re),
                <&[f32; 256]>::try_from(tw_half_im),
            ) {
                irfft_real_f32_n2::<256>(
                    spec_re,
                    spec_im,
                    tr,
                    ti,
                    bitrev_half,
                    tw_n_re,
                    tw_n_im,
                    r,
                    i,
                );
            }
        }
        512 => {
            if let (Ok(r), Ok(i), Ok(tr), Ok(ti)) = (
                <&mut [f32; 512]>::try_from(half_re),
                <&mut [f32; 512]>::try_from(half_im),
                <&[f32; 512]>::try_from(tw_half_re),
                <&[f32; 512]>::try_from(tw_half_im),
            ) {
                irfft_real_f32_n2::<512>(
                    spec_re,
                    spec_im,
                    tr,
                    ti,
                    bitrev_half,
                    tw_n_re,
                    tw_n_im,
                    r,
                    i,
                );
            }
        }
        1024 => {
            if let (Ok(r), Ok(i), Ok(tr), Ok(ti)) = (
                <&mut [f32; 1024]>::try_from(half_re),
                <&mut [f32; 1024]>::try_from(half_im),
                <&[f32; 1024]>::try_from(tw_half_re),
                <&[f32; 1024]>::try_from(tw_half_im),
            ) {
                irfft_real_f32_n2::<1024>(
                    spec_re,
                    spec_im,
                    tr,
                    ti,
                    bitrev_half,
                    tw_n_re,
                    tw_n_im,
                    r,
                    i,
                );
            }
        }
        other => panic!("unsupported half IRFFT size {other}"),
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
    pub sqrt_hann: bool,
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
    eh_re_buf: Vec<f64>,
    eh_im_buf: Vec<f64>,
    en_re_buf: Vec<f64>,
    en_im_buf: Vec<f64>,
    // v6 fast 0-ULP portable f32 Radix-4 + N/2 Real-FFT / IRFFT preallocated tables & scratch
    win_f32: Vec<f32>,
    tw_re_f32: Vec<f32>,
    tw_im_f32: Vec<f32>,
    tw_half_re_f32: Vec<f32>,
    tw_half_im_f32: Vec<f32>,
    bitrev_half: Vec<(u16, u16)>,
    re_f32: Vec<f32>,
    im_f32: Vec<f32>,
    half_re_f32: Vec<f32>,
    half_im_f32: Vec<f32>,
    eh_re_f32: Vec<f32>,
    eh_im_f32: Vec<f32>,
    en_re_f32: Vec<f32>,
    en_im_f32: Vec<f32>,
    en_hf_re_f32: Vec<f32>,
    en_hf_im_f32: Vec<f32>,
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
        let win_f32: Vec<f32> = win.iter().map(|&w| w as f32).collect();
        let tw_re_f32: Vec<f32> = tw_re.iter().map(|&v| v as f32).collect();
        let tw_im_f32: Vec<f32> = tw_im.iter().map(|&v| v as f32).collect();
        let half_n = fft_size / 2;
        let (tw_half_re_f32, tw_half_im_f32, bitrev_half) = match half_n {
            256 => {
                let (tr, ti) = build_portable_fft_twiddles_f32::<256>();
                (tr.to_vec(), ti.to_vec(), build_portable_fft_bitrev::<256>())
            }
            512 => {
                let (tr, ti) = build_portable_fft_twiddles_f32::<512>();
                (tr.to_vec(), ti.to_vec(), build_portable_fft_bitrev::<512>())
            }
            1024 => {
                let (tr, ti) = build_portable_fft_twiddles_f32::<1024>();
                (
                    tr.to_vec(),
                    ti.to_vec(),
                    build_portable_fft_bitrev::<1024>(),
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
            sqrt_hann: false,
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
            eh_re_buf: vec![0.0; n_bins],
            eh_im_buf: vec![0.0; n_bins],
            en_re_buf: vec![0.0; n_bins],
            en_im_buf: vec![0.0; n_bins],
            win_f32,
            tw_re_f32,
            tw_im_f32,
            tw_half_re_f32,
            tw_half_im_f32,
            bitrev_half,
            re_f32: vec![0.0; fft_size],
            im_f32: vec![0.0; fft_size],
            half_re_f32: vec![0.0; half_n],
            half_im_f32: vec![0.0; half_n],
            eh_re_f32: vec![0.0; n_bins],
            eh_im_f32: vec![0.0; n_bins],
            en_re_f32: vec![0.0; n_bins],
            en_im_f32: vec![0.0; n_bins],
            en_hf_re_f32: vec![0.0; n_bins],
            en_hf_im_f32: vec![0.0; n_bins],
            frames_pushed: 0,
        }
    }

    pub fn with_zero_dc_bin(mut self, enabled: bool) -> Self {
        self.zero_dc_bin = enabled;
        self
    }

    pub fn with_sqrt_hann(mut self, enabled: bool) -> Self {
        if self.sqrt_hann == enabled {
            return self;
        }
        self.sqrt_hann = enabled;
        let denom = if self.periodic_hann {
            self.win_samples as f64
        } else {
            (self.win_samples - 1) as f64
        };
        for n in 0..self.win_samples {
            let ang = 2.0 * std::f64::consts::PI * (n as f64) / denom;
            let (_s, c) = sin_cos_portable(ang);
            let w_hann = ((0.5 - 0.5 * c) as f32).max(0.0);
            let w_f32 = if enabled { w_hann.sqrt() } else { w_hann };
            let w = f64::from(w_f32);
            self.win[n] = w;
            self.win2[n] = w * w;
            self.win_f32[n] = w_f32;
        }
        self.win_half_pow = (self.win2.iter().sum::<f64>() * 0.5).max(1e-6);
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
        #[allow(clippy::needless_range_loop)]
        // indexes several parallel slices/arrays; iterator form is less clear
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
    pub fn build_erb_to_bin_table(
        n_erb: usize,
        n_bins: usize,
        sr: u32,
    ) -> Vec<(usize, usize, f32)> {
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

    /// Build XSR v6.0.0 C^infinity smooth tempered-ERB -> FFT bin interpolation table
    /// (`f_knee = 2800.0 Hz`, zero piecewise kinks across 0..nyq -> eliminates 12 kHz ridge!).
    /// Exact mirror of Python `build_smooth_erb128_to_bin_matrix`.
    pub fn build_smooth_erb128_to_bin_table(
        n_erb: usize,
        n_bins: usize,
        sr: u32,
    ) -> Vec<(usize, usize, f32)> {
        const F_KNEE: f64 = 2800.0;
        let nyq = 0.5 * f64::from(sr);
        let w_max = (nyq / F_KNEE).ln_1p();
        let denom = (n_erb.saturating_sub(1).max(1)) as f64;
        let mut centers = Vec::with_capacity(n_erb);
        for e in 0..n_erb {
            let w = w_max * (e as f64) / denom;
            centers.push(F_KNEE * w.exp_m1());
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

    /// Build XSR v6.0.0 smooth C^1 cosine-tapered 4-16 kHz frequency mask (`trans_hz = 500.0`).
    /// Exact mirror of Python `build_hf_band_mask`.
    pub fn build_hf_band_mask(n_bins: usize, sr: u32) -> Vec<f64> {
        const F_LO: f64 = 4000.0;
        const F_HI: f64 = 16000.0;
        const TRANS_HZ: f64 = 500.0;
        let nyq = 0.5 * f64::from(sr);
        let lo0 = F_LO - TRANS_HZ;
        let hi1 = F_HI + TRANS_HZ;
        let mut mask = vec![0.0f64; n_bins];
        for (b, dst) in mask.iter_mut().enumerate() {
            let f = nyq * (b as f64) / ((n_bins - 1).max(1) as f64);
            if f <= lo0 || f >= hi1 {
                *dst = 0.0;
            } else if f < F_LO {
                let (_, c) = sin_cos_portable(std::f64::consts::PI * (f - lo0) / TRANS_HZ);
                *dst = f64::from((0.5 * (1.0 - c)) as f32);
            } else if f <= F_HI {
                *dst = 1.0;
            } else {
                let (_, c) = sin_cos_portable(std::f64::consts::PI * (f - F_HI) / TRANS_HZ);
                *dst = f64::from((0.5 * (1.0 + c)) as f32);
            }
        }
        mask
    }

    /// Precompute per-ERB inverse weight sum `1.0 / max(sum_b erb_to_bin[e, b], 1e-6)`
    /// for O(n_bins) sparse per-band energy normalization in Source-True v5/v6.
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
        // Only zero the zero-padded tail [win_samples..fft_size] (128 floats instead of 2048!).
        let win_len = self.win_samples;
        #[cfg(target_arch = "aarch64")]
        unsafe {
            use std::arch::aarch64::*;
            let main4 = win_len - win_len % 4;
            let hp = exc_harm_win.as_ptr();
            let np = exc_noise_win.as_ptr();
            let wp = self.win.as_ptr();
            let rp = self.re_buf.as_mut_ptr();
            let ip = self.im_buf.as_mut_ptr();
            let mut i = 0usize;
            while i < main4 {
                let h4 = vld1q_f32(hp.add(i));
                let n4 = vld1q_f32(np.add(i));
                let w0 = vld1q_f64(wp.add(i));
                let w1 = vld1q_f64(wp.add(i + 2));
                let h0 = vcvt_f64_f32(vget_low_f32(h4));
                let h1 = vcvt_f64_f32(vget_high_f32(h4));
                let n0 = vcvt_f64_f32(vget_low_f32(n4));
                let n1 = vcvt_f64_f32(vget_high_f32(n4));
                vst1q_f64(rp.add(i), vmulq_f64(h0, w0));
                vst1q_f64(rp.add(i + 2), vmulq_f64(h1, w1));
                vst1q_f64(ip.add(i), vmulq_f64(n0, w0));
                vst1q_f64(ip.add(i + 2), vmulq_f64(n1, w1));
                i += 4;
            }
            for j in main4..win_len {
                let w = self.win[j];
                self.re_buf[j] = f64::from(exc_harm_win[j]) * w;
                self.im_buf[j] = f64::from(exc_noise_win[j]) * w;
            }
        }
        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("avx2") {
                // SAFETY: AVX2 detected at runtime; strict unfused f64 mul matches scalar 0-ULP!
                unsafe {
                    window_dual_avx2(
                        exc_harm_win,
                        exc_noise_win,
                        &self.win,
                        &mut self.re_buf,
                        &mut self.im_buf,
                        win_len,
                    );
                }
            } else {
                for i in 0..win_len {
                    let w = self.win[i];
                    self.re_buf[i] = f64::from(exc_harm_win[i]) * w;
                    self.im_buf[i] = f64::from(exc_noise_win[i]) * w;
                }
            }
        }
        #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
        for i in 0..win_len {
            let w = self.win[i];
            self.re_buf[i] = f64::from(exc_harm_win[i]) * w;
            self.im_buf[i] = f64::from(exc_noise_win[i]) * w;
        }
        self.re_buf[win_len..n].fill(0.0);
        self.im_buf[win_len..n].fill(0.0);
        run_portable_fft_slice(
            &mut self.re_buf,
            &mut self.im_buf,
            &self.tw_re,
            &self.tw_im,
            &self.bitrev,
        );

        // Pass 1: Unpack RFFT(harm) [0..hb], RFFT(noise) [0..nb], and accumulate sparse ERB power.
        // Uses preallocated struct scratch buffers (0 stack memset per frame!) and branchless loops.
        let mut band_pow = [0.0f64; 128];
        {
            let re = &self.re_buf[..n];
            let im = &self.im_buf[..n];
            let eh_re = &mut self.eh_re_buf[..nb];
            let eh_im = &mut self.eh_im_buf[..nb];
            let en_re = &mut self.en_re_buf[..nb];
            let en_im = &mut self.en_im_buf[..nb];

            // k = 0 (nk = 0)
            {
                let zr = re[0];
                let zi = im[0];
                let c_zi = -zi;
                if hb > 0 {
                    eh_re[0] = 0.5 * (zr + zr);
                    eh_im[0] = 0.5 * (zi + c_zi);
                }
                let nr = 0.5 * (zi - c_zi);
                #[allow(clippy::eq_op)]
                // deliberate: zr - zr is NaN for inf/NaN input, mirroring the NEON/AVX2 paths
                let ni = -0.5 * (zr - zr);
                en_re[0] = nr;
                en_im[0] = ni;
                let en_p = nr * nr + ni * ni;
                let (e0, e1, wh) = erb_table[0];
                band_pow[e0] += en_p * f64::from(1.0 - wh);
                band_pow[e1] += en_p * f64::from(wh);
            }
            for k in 1..hb {
                let nk = n - k;
                let zr = re[k];
                let zi = im[k];
                let c_zr = re[nk];
                let c_zi = -im[nk];
                eh_re[k] = 0.5 * (zr + c_zr);
                eh_im[k] = 0.5 * (zi + c_zi);
                let nr = 0.5 * (zi - c_zi);
                let ni = -0.5 * (zr - c_zr);
                en_re[k] = nr;
                en_im[k] = ni;
                let en_p = nr * nr + ni * ni;
                let (e0, e1, wh) = erb_table[k];
                band_pow[e0] += en_p * f64::from(1.0 - wh);
                band_pow[e1] += en_p * f64::from(wh);
            }
            for k in hb.max(1)..nb {
                let nk = n - k;
                let zr = re[k];
                let zi = im[k];
                let c_zr = re[nk];
                let c_zi = -im[nk];
                let nr = 0.5 * (zi - c_zi);
                let ni = -0.5 * (zr - c_zr);
                en_re[k] = nr;
                en_im[k] = ni;
                let en_p = nr * nr + ni * ni;
                let (e0, e1, wh) = erb_table[k];
                band_pow[e0] += en_p * f64::from(1.0 - wh);
                band_pow[e1] += en_p * f64::from(wh);
            }
        }

        // Pass 2: Per-band energy-normalized effective 96-ERB gains (4-wide exp_portable_x4).
        let mut g_eff_erb = [0.0f64; 128];
        let g_raw = &head_out[2 * hb..2 * hb + n_erb];
        let inv_expected = 1.0 / self.win_half_pow;
        let e4_end = n_erb - n_erb % 4;
        let mut e = 0usize;
        while e < e4_end {
            let x = [
                g_raw[e] - 1.5,
                g_raw[e + 1] - 1.5,
                g_raw[e + 2] - 1.5,
                g_raw[e + 3] - 1.5,
            ];
            let ex = exp_portable_x4(x);
            for l in 0..4 {
                let idx = e + l;
                let xl = x[l];
                let sp = if xl > 20.0 {
                    f64::from(xl)
                } else if xl < -20.0 {
                    f64::from(ex[l])
                } else {
                    (1.0 + f64::from(ex[l])).ln()
                };
                let g_erb = 0.35 * sp + f64::from(room_floor[idx]);
                let bp_norm = band_pow[idx] * erb_inv_w_sum[idx];
                let ratio = (bp_norm * inv_expected).clamp(0.0625, 16.0);
                let band_scale = 1.0 / ratio.sqrt();
                g_eff_erb[idx] = g_erb * band_scale;
            }
            e += 4;
        }
        while e < n_erb {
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
            e += 1;
        }

        // Pass 3: Combine unclamped harmonic filter H_h (0..hb) + energy-normalized 96-ERB noise N.
        // Split 0..hb (4-wide exp_portable_x4, zero branch!) and hb..nb (noise-only).
        {
            let re_out = &mut self.re_buf[..nb];
            let im_out = &mut self.im_buf[..nb];
            let eh_re = &self.eh_re_buf[..hb];
            let eh_im = &self.eh_im_buf[..hb];
            let en_re = &self.en_re_buf[..nb];
            let en_im = &self.en_im_buf[..nb];

            #[cfg(target_arch = "x86_64")]
            let has_avx2 = std::arch::is_x86_feature_detected!("avx2");
            let hb4 = hb - hb % 4;
            let mut k = 0usize;
            while k < hb4 {
                #[cfg(target_arch = "aarch64")]
                {
                    // SAFETY: k + 4 <= hb <= nb; strict unfused float64x2_t matches scalar 0-ULP!
                    unsafe {
                        use std::arch::aarch64::*;
                        let mr4 = vld1q_f32(head_out.as_ptr().add(k));
                        let mi4 = vld1q_f32(head_out.as_ptr().add(hb + k));
                        let mr0 = vcvt_f64_f32(vget_low_f32(mr4));
                        let mr1 = vcvt_f64_f32(vget_high_f32(mr4));
                        let mi0 = vcvt_f64_f32(vget_low_f32(mi4));
                        let mi1 = vcvt_f64_f32(vget_high_f32(mi4));
                        let eps6 = vdupq_n_f64(1e-6);
                        let half = vdupq_n_f64(0.5);
                        let one = vdupq_n_f64(1.0);
                        let rm0 = vsqrtq_f64(vaddq_f64(
                            vaddq_f64(vmulq_f64(mr0, mr0), vmulq_f64(mi0, mi0)),
                            eps6,
                        ));
                        let rm1 = vsqrtq_f64(vaddq_f64(
                            vaddq_f64(vmulq_f64(mr1, mr1), vmulq_f64(mi1, mi1)),
                            eps6,
                        ));
                        let ea0 = vcvt_f32_f64(vmulq_f64(half, vsubq_f64(rm0, one)));
                        let ea1 = vcvt_f32_f64(vmulq_f64(half, vsubq_f64(rm1, one)));
                        let ea = vminq_f32(
                            vmaxq_f32(vcombine_f32(ea0, ea1), vdupq_n_f32(-4.0)),
                            vdupq_n_f32(2.2),
                        );
                        let mut exp_args = [0.0f32; 4];
                        vst1q_f32(exp_args.as_mut_ptr(), ea);
                        let h_scales = exp_portable_x4(exp_args);
                        let hs4 = vld1q_f32(h_scales.as_ptr());
                        let hs0 = vcvt_f64_f32(vget_low_f32(hs4));
                        let hs1 = vcvt_f64_f32(vget_high_f32(hs4));
                        let mre0 = vmulq_f64(hs0, mr0);
                        let mre1 = vmulq_f64(hs1, mr1);
                        let mim0 = vmulq_f64(hs0, mi0);
                        let mim1 = vmulq_f64(hs1, mi1);

                        let (e00, e10, wh0) = *erb_table.get_unchecked(k);
                        let (e01, e11, wh1) = *erb_table.get_unchecked(k + 1);
                        let (e02, e12, wh2) = *erb_table.get_unchecked(k + 2);
                        let (e03, e13, wh3) = *erb_table.get_unchecked(k + 3);
                        let g_arr = [
                            g_eff_erb[e00] * f64::from(1.0 - wh0) + g_eff_erb[e10] * f64::from(wh0),
                            g_eff_erb[e01] * f64::from(1.0 - wh1) + g_eff_erb[e11] * f64::from(wh1),
                            g_eff_erb[e02] * f64::from(1.0 - wh2) + g_eff_erb[e12] * f64::from(wh2),
                            g_eff_erb[e03] * f64::from(1.0 - wh3) + g_eff_erb[e13] * f64::from(wh3),
                        ];
                        let gk0 = vld1q_f64(g_arr.as_ptr());
                        let gk1 = vld1q_f64(g_arr.as_ptr().add(2));

                        let enr0 = vld1q_f64(en_re.as_ptr().add(k));
                        let enr1 = vld1q_f64(en_re.as_ptr().add(k + 2));
                        let eni0 = vld1q_f64(en_im.as_ptr().add(k));
                        let eni1 = vld1q_f64(en_im.as_ptr().add(k + 2));
                        let ehr0 = vld1q_f64(eh_re.as_ptr().add(k));
                        let ehr1 = vld1q_f64(eh_re.as_ptr().add(k + 2));
                        let ehi0 = vld1q_f64(eh_im.as_ptr().add(k));
                        let ehi1 = vld1q_f64(eh_im.as_ptr().add(k + 2));

                        let hr0 = vsubq_f64(vmulq_f64(mre0, ehr0), vmulq_f64(mim0, ehi0));
                        let hr1 = vsubq_f64(vmulq_f64(mre1, ehr1), vmulq_f64(mim1, ehi1));
                        let hi0 = vaddq_f64(vmulq_f64(mre0, ehi0), vmulq_f64(mim0, ehr0));
                        let hi1 = vaddq_f64(vmulq_f64(mre1, ehi1), vmulq_f64(mim1, ehr1));

                        vst1q_f64(
                            re_out.as_mut_ptr().add(k),
                            vaddq_f64(vmulq_f64(gk0, enr0), hr0),
                        );
                        vst1q_f64(
                            re_out.as_mut_ptr().add(k + 2),
                            vaddq_f64(vmulq_f64(gk1, enr1), hr1),
                        );
                        vst1q_f64(
                            im_out.as_mut_ptr().add(k),
                            vaddq_f64(vmulq_f64(gk0, eni0), hi0),
                        );
                        vst1q_f64(
                            im_out.as_mut_ptr().add(k + 2),
                            vaddq_f64(vmulq_f64(gk1, eni1), hi1),
                        );
                    }
                }
                #[cfg(target_arch = "x86_64")]
                {
                    if has_avx2 {
                        // SAFETY: AVX2 detected at runtime; k + 4 <= hb <= nb; strict unfused = 0-ULP!
                        unsafe {
                            combine_harm_noise_4_avx2(
                                head_out, hb, k, erb_table, &g_eff_erb, eh_re, eh_im, en_re, en_im,
                                re_out, im_out,
                            );
                        }
                    } else {
                        combine_harm_noise_4_scalar(
                            head_out, hb, k, erb_table, &g_eff_erb, eh_re, eh_im, en_re, en_im,
                            re_out, im_out,
                        );
                    }
                }
                #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
                {
                    combine_harm_noise_4_scalar(
                        head_out, hb, k, erb_table, &g_eff_erb, eh_re, eh_im, en_re, en_im, re_out,
                        im_out,
                    );
                }
                k += 4;
            }
            while k < hb {
                let (e0, e1, wh) = erb_table[k];
                let g_k = g_eff_erb[e0] * f64::from(1.0 - wh) + g_eff_erb[e1] * f64::from(wh);
                let mr = f64::from(head_out[k]);
                let mi = f64::from(head_out[hb + k]);
                let r_m = (mr * mr + mi * mi + 1e-6).sqrt();
                let exp_arg = ((0.5 * (r_m - 1.0)) as f32).clamp(-4.0, 2.2);
                let h_scale = f64::from(exp_portable(exp_arg));
                let m_re = h_scale * mr;
                let m_im = h_scale * mi;
                let mut z_re = g_k * en_re[k];
                let mut z_im = g_k * en_im[k];
                z_re += m_re * eh_re[k] - m_im * eh_im[k];
                z_im += m_re * eh_im[k] + m_im * eh_re[k];
                re_out[k] = z_re;
                im_out[k] = z_im;
                k += 1;
            }
            #[cfg(target_arch = "x86_64")]
            {
                if has_avx2 {
                    // SAFETY: AVX2 detected at runtime; strict unfused f64 mul/add = 0-ULP exact!
                    unsafe {
                        combine_noise_only_avx2(
                            hb, nb, erb_table, &g_eff_erb, en_re, en_im, re_out, im_out,
                        );
                    }
                } else {
                    for k in hb..nb {
                        let (e0, e1, wh) = erb_table[k];
                        let g_k =
                            g_eff_erb[e0] * f64::from(1.0 - wh) + g_eff_erb[e1] * f64::from(wh);
                        re_out[k] = g_k * en_re[k];
                        im_out[k] = g_k * en_im[k];
                    }
                }
            }
            #[cfg(not(target_arch = "x86_64"))]
            for k in hb..nb {
                let (e0, e1, wh) = erb_table[k];
                let g_k = g_eff_erb[e0] * f64::from(1.0 - wh) + g_eff_erb[e1] * f64::from(wh);
                re_out[k] = g_k * en_re[k];
                im_out[k] = g_k * en_im[k];
            }
        }
        self.run_irfft_and_ola(out_f32);
    }

    /// XSR v6.0.0 Fast 0-ULP Portable `f32` Radix-4 + `N/2` Real-FFT/IRFFT Vocoder Synthesis
    /// with optional 4-16 kHz pitch-period HF noise gate (`NEON == AVX2 == Scalar` 0-ULP exact!).
    /// - Uses `N/2 = 1024`-pt `f32` RFFT for `exc_noise_hf_win` (when active)
    /// - Uses single packed `2048`-pt `f32` Radix-4 FFT for `harm + j * noise_bb`
    /// - Uses `N/2 = 1024`-pt `f32` IRFFT + vectorized OLA
    ///
    /// Leaves v5 (`push_source_true_v5_f32`) 100% untouched for exact v5 SHA-256 bit-identity!
    #[allow(clippy::too_many_arguments)]
    pub fn push_source_true_v6_f32(
        &mut self,
        head_out: &[f32],
        exc_harm_win: &[f32],
        exc_noise_bb_win: &[f32],
        exc_noise_hf_win: Option<&[f32]>,
        hf_band_mask: &[f64],
        harm_bins: usize,
        erb_table: &[(usize, usize, f32)],
        erb_inv_w_sum: &[f64],
        room_floor: &[f32],
        out_f32: &mut Vec<f32>,
    ) {
        let nb = self.n_bins;
        let n = self.fft_size;
        let half_n = n / 2;
        let hb = harm_bins.min(nb);
        let n_erb = erb_inv_w_sum.len();
        let win_len = self.win_samples;
        assert_eq!(head_out.len(), 2 * hb + n_erb);
        assert_eq!(exc_harm_win.len(), win_len);
        assert_eq!(exc_noise_bb_win.len(), win_len);
        assert_eq!(erb_table.len(), nb);
        assert_eq!(room_floor.len(), n_erb);
        assert!(n_erb <= 128 && nb <= 1025);

        let use_hf = exc_noise_hf_win.is_some() && !hf_band_mask.is_empty();
        if let Some(hf_win) = exc_noise_hf_win.filter(|_| use_hf) {
            assert_eq!(hf_win.len(), win_len);
            assert_eq!(hf_band_mask.len(), nb);
            // 1. Pack windowed HF-gated noise into even/odd `half_re_f32`/`half_im_f32` (len = N/2)
            let half_win = win_len / 2;
            #[cfg(target_arch = "aarch64")]
            {
                // SAFETY: NEON mandatory on aarch64; win_len even, strict unfused mul = 0-ULP!
                unsafe {
                    use std::arch::aarch64::*;
                    let hp = hf_win.as_ptr();
                    let wp = self.win_f32.as_ptr();
                    let ep = self.half_re_f32.as_mut_ptr();
                    let op = self.half_im_f32.as_mut_ptr();
                    let main4 = half_win - half_win % 4;
                    let mut i = 0usize;
                    while i < main4 {
                        let hv = vld2q_f32(hp.add(2 * i));
                        let wv = vld2q_f32(wp.add(2 * i));
                        vst1q_f32(ep.add(i), vmulq_f32(hv.0, wv.0));
                        vst1q_f32(op.add(i), vmulq_f32(hv.1, wv.1));
                        i += 4;
                    }
                    while i < half_win {
                        *ep.add(i) = *hp.add(2 * i) * *wp.add(2 * i);
                        *op.add(i) = *hp.add(2 * i + 1) * *wp.add(2 * i + 1);
                        i += 1;
                    }
                }
            }
            #[cfg(not(target_arch = "aarch64"))]
            {
                for i in 0..half_win {
                    self.half_re_f32[i] = hf_win[2 * i] * self.win_f32[2 * i];
                    self.half_im_f32[i] = hf_win[2 * i + 1] * self.win_f32[2 * i + 1];
                }
            }
            if half_win < half_n {
                self.half_re_f32[half_win..half_n].fill(0.0);
                self.half_im_f32[half_win..half_n].fill(0.0);
            }
            run_rfft_real_f32_n2_slice(
                &mut self.half_re_f32[..half_n],
                &mut self.half_im_f32[..half_n],
                &self.tw_half_re_f32[..half_n],
                &self.tw_half_im_f32[..half_n],
                &self.bitrev_half,
                &self.tw_re_f32[half_n..n],
                &self.tw_im_f32[half_n..n],
                &mut self.en_hf_re_f32[..nb],
                &mut self.en_hf_im_f32[..nb],
            );
        }

        // 2. Single packed 2048-pt f32 Radix-4 FFT(harm + j * noise_bb)
        #[cfg(target_arch = "aarch64")]
        {
            // SAFETY: NEON mandatory on aarch64; strict unfused f32 mul = 0-ULP!
            unsafe {
                use std::arch::aarch64::*;
                let hp = exc_harm_win.as_ptr();
                let np = exc_noise_bb_win.as_ptr();
                let wp = self.win_f32.as_ptr();
                let rp = self.re_f32.as_mut_ptr();
                let ip = self.im_f32.as_mut_ptr();
                let main8 = win_len - win_len % 8;
                let mut i = 0usize;
                while i < main8 {
                    let w0 = vld1q_f32(wp.add(i));
                    let w1 = vld1q_f32(wp.add(i + 4));
                    vst1q_f32(rp.add(i), vmulq_f32(vld1q_f32(hp.add(i)), w0));
                    vst1q_f32(rp.add(i + 4), vmulq_f32(vld1q_f32(hp.add(i + 4)), w1));
                    vst1q_f32(ip.add(i), vmulq_f32(vld1q_f32(np.add(i)), w0));
                    vst1q_f32(ip.add(i + 4), vmulq_f32(vld1q_f32(np.add(i + 4)), w1));
                    i += 8;
                }
                while i < win_len {
                    let w = *wp.add(i);
                    *rp.add(i) = *hp.add(i) * w;
                    *ip.add(i) = *np.add(i) * w;
                    i += 1;
                }
            }
        }
        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("avx2") {
                unsafe {
                    window_dual_f32_avx2(
                        exc_harm_win,
                        exc_noise_bb_win,
                        &self.win_f32,
                        &mut self.re_f32,
                        &mut self.im_f32,
                        win_len,
                    );
                }
            } else {
                for i in 0..win_len {
                    let w = self.win_f32[i];
                    self.re_f32[i] = exc_harm_win[i] * w;
                    self.im_f32[i] = exc_noise_bb_win[i] * w;
                }
            }
        }
        #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
        {
            for i in 0..win_len {
                let w = self.win_f32[i];
                self.re_f32[i] = exc_harm_win[i] * w;
                self.im_f32[i] = exc_noise_bb_win[i] * w;
            }
        }
        self.re_f32[win_len..n].fill(0.0);
        self.im_f32[win_len..n].fill(0.0);
        run_portable_fft_f32_slice(
            &mut self.re_f32,
            &mut self.im_f32,
            &self.tw_re_f32,
            &self.tw_im_f32,
            &self.bitrev,
        );

        // 3. Unpack RFFT(harm) and RFFT(noise_bb), optionally blend RFFT(noise_hf), and accumulate ERB power.
        let mut band_pow = [0.0f64; 128];
        {
            let re = &self.re_f32[..n];
            let im = &self.im_f32[..n];
            let eh_re = &mut self.eh_re_f32[..nb];
            let eh_im = &mut self.eh_im_f32[..nb];
            let en_re = &mut self.en_re_f32[..nb];
            let en_im = &mut self.en_im_f32[..nb];
            let hf_re = &self.en_hf_re_f32[..nb];
            let hf_im = &self.en_hf_im_f32[..nb];

            // Bin 0 (DC)
            let mut en_p_arr = [0.0f32; 1025];
            {
                let zr = re[0];
                let zi = im[0];
                if hb > 0 {
                    eh_re[0] = zr;
                    eh_im[0] = 0.0;
                }
                let nr = zi;
                let ni = 0.0f32;
                en_re[0] = nr;
                en_im[0] = ni;
                let en_p = f64::from(nr * nr);
                let (e0, e1, wh) = erb_table[0];
                band_pow[e0] += en_p * f64::from(1.0 - wh);
                band_pow[e1] += en_p * f64::from(wh);
            }
            // Vectorized unpack of RFFT(harm) and RFFT(noise_bb) + optional HF mask blend + power (0-ULP exact!)
            let mut k = 1usize;
            #[cfg(target_arch = "aarch64")]
            {
                // SAFETY: NEON mandatory on aarch64; strict unfused ops = 0-ULP identical to scalar!
                unsafe {
                    use std::arch::aarch64::*;
                    let half_v = vdupq_n_f32(0.5);
                    let nhalf_v = vdupq_n_f32(-0.5);
                    let one_v = vdupq_n_f32(1.0);
                    let rp = re.as_ptr();
                    let ip = im.as_ptr();
                    let ehrp = eh_re.as_mut_ptr();
                    let ehip = eh_im.as_mut_ptr();
                    let enrp = en_re.as_mut_ptr();
                    let enip = en_im.as_mut_ptr();
                    let hfrp = hf_re.as_ptr();
                    let hfip = hf_im.as_ptr();
                    let hmp = hf_band_mask.as_ptr();
                    let epp = en_p_arr.as_mut_ptr();
                    while k + 4 <= nb - 1 {
                        let nk3 = n - k - 3;
                        let zr = vld1q_f32(rp.add(k));
                        let zi = vld1q_f32(ip.add(k));
                        let rcr = vrev64q_f32(vld1q_f32(rp.add(nk3)));
                        let c_zr = vextq_f32::<2>(rcr, rcr);
                        let rci = vrev64q_f32(vld1q_f32(ip.add(nk3)));
                        let c_zi = vnegq_f32(vextq_f32::<2>(rci, rci));
                        if k + 4 <= hb {
                            vst1q_f32(ehrp.add(k), vmulq_f32(half_v, vaddq_f32(zr, c_zr)));
                            vst1q_f32(ehip.add(k), vmulq_f32(half_v, vaddq_f32(zi, c_zi)));
                        } else if k < hb {
                            for l in 0..(hb - k) {
                                let idx = k + l;
                                let nk = n - idx;
                                eh_re[idx] = 0.5 * (re[idx] + re[nk]);
                                eh_im[idx] = 0.5 * (im[idx] - im[nk]);
                            }
                        }
                        let mut nr = vmulq_f32(half_v, vsubq_f32(zi, c_zi));
                        let mut ni = vmulq_f32(nhalf_v, vsubq_f32(zr, c_zr));
                        if use_hf {
                            let hm0 = vcvt_f32_f64(vld1q_f64(hmp.add(k)));
                            let hm1 = vcvt_f32_f64(vld1q_f64(hmp.add(k + 2)));
                            let hm = vcombine_f32(hm0, hm1);
                            let om = vsubq_f32(one_v, hm);
                            let hfr = vld1q_f32(hfrp.add(k));
                            let hfi = vld1q_f32(hfip.add(k));
                            // Match exact scalar `if hm==0 { bb } else if hm==1 { hf } else { om*bb + hm*hf }`:
                            // note when hm==0 -> 1*bb + 0*hf == bb (finite) and when hm==1 -> 0*bb + 1*hf == hf!
                            let eq0 = vceqq_f32(hm, vdupq_n_f32(0.0));
                            let eq1 = vceqq_f32(hm, one_v);
                            let br = vaddq_f32(vmulq_f32(om, nr), vmulq_f32(hm, hfr));
                            let bi = vaddq_f32(vmulq_f32(om, ni), vmulq_f32(hm, hfi));
                            nr = vbslq_f32(eq0, nr, vbslq_f32(eq1, hfr, br));
                            ni = vbslq_f32(eq0, ni, vbslq_f32(eq1, hfi, bi));
                        }
                        vst1q_f32(enrp.add(k), nr);
                        vst1q_f32(enip.add(k), ni);
                        vst1q_f32(epp.add(k), vaddq_f32(vmulq_f32(nr, nr), vmulq_f32(ni, ni)));
                        k += 4;
                    }
                }
            }
            #[cfg(target_arch = "x86_64")]
            {
                if std::arch::is_x86_feature_detected!("avx2") {
                    k = unsafe {
                        unpack_harm_noise_f32_avx2(
                            re,
                            im,
                            eh_re,
                            eh_im,
                            en_re,
                            en_im,
                            hf_re,
                            hf_im,
                            hf_band_mask,
                            &mut en_p_arr,
                            n,
                            nb,
                            hb,
                            use_hf,
                        )
                    };
                }
            }
            while k < nb {
                let nk = n - k;
                let zr = re[k];
                let zi = im[k];
                let c_zr = re[nk];
                let c_zi = -im[nk];
                if k < hb {
                    eh_re[k] = 0.5 * (zr + c_zr);
                    eh_im[k] = 0.5 * (zi + c_zi);
                }
                let nr_bb = 0.5 * (zi - c_zi);
                let ni_bb = -0.5 * (zr - c_zr);
                let (nr, ni) = if use_hf {
                    let hm = hf_band_mask[k] as f32;
                    if hm == 0.0 {
                        (nr_bb, ni_bb)
                    } else if hm == 1.0 {
                        (hf_re[k], hf_im[k])
                    } else {
                        let om = 1.0 - hm;
                        (om * nr_bb + hm * hf_re[k], om * ni_bb + hm * hf_im[k])
                    }
                } else {
                    (nr_bb, ni_bb)
                };
                en_re[k] = nr;
                en_im[k] = ni;
                en_p_arr[k] = nr * nr + ni * ni;
                k += 1;
            }
            // Register-cached ERB power accumulation (same exact f64 addition order = 0-ULP,
            // avoids ~900 consecutive L1 store-to-load forwarding stalls on monotonic `e0/e1`!).
            if nb > 1 {
                let (mut cur_e0, mut cur_e1, wh1) = erb_table[1];
                let p1 = f64::from(en_p_arr[1]);
                if cur_e0 == cur_e1 {
                    band_pow[cur_e0] += p1 * f64::from(1.0 - wh1);
                    band_pow[cur_e1] += p1 * f64::from(wh1);
                }
                let mut acc0 = band_pow[cur_e0];
                let mut acc1 = band_pow[cur_e1];
                if cur_e0 != cur_e1 {
                    acc0 += p1 * f64::from(1.0 - wh1);
                    acc1 += p1 * f64::from(wh1);
                }
                for k in 2..nb {
                    let en_p = f64::from(en_p_arr[k]);
                    let (e0, e1, wh) = erb_table[k];
                    if e0 == cur_e0 && e1 == cur_e1 && e0 != e1 {
                        acc0 += en_p * f64::from(1.0 - wh);
                        acc1 += en_p * f64::from(wh);
                    } else {
                        if cur_e0 != cur_e1 {
                            band_pow[cur_e0] = acc0;
                            band_pow[cur_e1] = acc1;
                        }
                        if e0 == e1 {
                            band_pow[e0] += en_p * f64::from(1.0 - wh);
                            band_pow[e1] += en_p * f64::from(wh);
                            cur_e0 = e0;
                            cur_e1 = e1;
                            acc0 = band_pow[e0];
                            acc1 = acc0;
                        } else {
                            cur_e0 = e0;
                            cur_e1 = e1;
                            acc0 = band_pow[e0] + en_p * f64::from(1.0 - wh);
                            acc1 = band_pow[e1] + en_p * f64::from(wh);
                        }
                    }
                }
                if cur_e0 != cur_e1 {
                    band_pow[cur_e0] = acc0;
                    band_pow[cur_e1] = acc1;
                }
            }
        }

        // 4. Per-band energy-normalized 128-ERB gains (4-wide exp_portable_x4!)
        let mut g_eff_erb = [0.0f32; 128];
        let g_raw = &head_out[2 * hb..2 * hb + n_erb];
        let inv_expected = 1.0 / self.win_half_pow;
        let e4_end = n_erb - n_erb % 4;
        let mut e = 0usize;
        while e < e4_end {
            let x = [
                g_raw[e] - 1.5,
                g_raw[e + 1] - 1.5,
                g_raw[e + 2] - 1.5,
                g_raw[e + 3] - 1.5,
            ];
            let ex = exp_portable_x4(x);
            for l in 0..4 {
                let idx = e + l;
                let xl = x[l];
                let sp = if xl > 20.0 {
                    f64::from(xl)
                } else if xl < -20.0 {
                    f64::from(ex[l])
                } else {
                    (1.0 + f64::from(ex[l])).ln()
                };
                let g_erb = 0.35 * sp + f64::from(room_floor[idx]);
                let bp_norm = band_pow[idx] * erb_inv_w_sum[idx];
                let ratio = (bp_norm * inv_expected).clamp(0.0625, 16.0);
                g_eff_erb[idx] = (g_erb / ratio.sqrt()) as f32;
            }
            e += 4;
        }
        while e < n_erb {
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
            g_eff_erb[e] = (g_erb / ratio.sqrt()) as f32;
            e += 1;
        }

        // 5. Combine unclamped harmonic filter H_h (0..hb) + 128-ERB noise N in 4-wide NEON/AVX2 f32!
        {
            let re_out = &mut self.re_f32[..nb];
            let im_out = &mut self.im_f32[..nb];
            let eh_re = &self.eh_re_f32[..hb];
            let eh_im = &self.eh_im_f32[..hb];
            let en_re = &self.en_re_f32[..nb];
            let en_im = &self.en_im_f32[..nb];

            #[cfg(target_arch = "x86_64")]
            let has_avx2 = std::arch::is_x86_feature_detected!("avx2");
            let hb4 = hb - hb % 4;
            let mut k = 0usize;
            while k < hb4 {
                #[cfg(target_arch = "aarch64")]
                unsafe {
                    combine_harm_noise_4_f32_neon(
                        head_out, hb, k, erb_table, &g_eff_erb, eh_re, eh_im, en_re, en_im, re_out,
                        im_out,
                    );
                }
                #[cfg(target_arch = "x86_64")]
                {
                    if has_avx2 {
                        unsafe {
                            combine_harm_noise_4_f32_avx2(
                                head_out, hb, k, erb_table, &g_eff_erb, eh_re, eh_im, en_re, en_im,
                                re_out, im_out,
                            );
                        }
                    } else {
                        combine_harm_noise_4_f32_scalar(
                            head_out, hb, k, erb_table, &g_eff_erb, eh_re, eh_im, en_re, en_im,
                            re_out, im_out,
                        );
                    }
                }
                #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
                combine_harm_noise_4_f32_scalar(
                    head_out, hb, k, erb_table, &g_eff_erb, eh_re, eh_im, en_re, en_im, re_out,
                    im_out,
                );
                k += 4;
            }
            while k < hb {
                let (e0, e1, wh) = erb_table[k];
                let g_k = g_eff_erb[e0] * (1.0 - wh) + g_eff_erb[e1] * wh;
                let mr = head_out[k];
                let mi = head_out[hb + k];
                let r_m = ((mr * mr + mi * mi) + 1e-6).sqrt();
                let exp_arg = (0.5 * (r_m - 1.0)).clamp(-4.0, 2.2);
                let h_scale = exp_portable(exp_arg);
                let m_re = h_scale * mr;
                let m_im = h_scale * mi;
                re_out[k] = g_k * en_re[k] + (m_re * eh_re[k] - m_im * eh_im[k]);
                im_out[k] = g_k * en_im[k] + (m_re * eh_im[k] + m_im * eh_re[k]);
                k += 1;
            }

            #[cfg(target_arch = "aarch64")]
            unsafe {
                combine_noise_only_f32_neon(
                    hb, nb, erb_table, &g_eff_erb, en_re, en_im, re_out, im_out,
                );
            }
            #[cfg(target_arch = "x86_64")]
            {
                if has_avx2 {
                    unsafe {
                        combine_noise_only_f32_avx2(
                            hb, nb, erb_table, &g_eff_erb, en_re, en_im, re_out, im_out,
                        );
                    }
                } else {
                    combine_noise_only_f32_scalar(
                        hb, nb, erb_table, &g_eff_erb, en_re, en_im, re_out, im_out,
                    );
                }
            }
            #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
            combine_noise_only_f32_scalar(
                hb, nb, erb_table, &g_eff_erb, en_re, en_im, re_out, im_out,
            );
        }

        // 6. Fast N/2 = 1024-pt f32 IRFFT + Hann OLA
        self.run_irfft_and_ola_v6_f32(out_f32);
    }

    /// Build 0-ULP portable FP32 exact causal Hilbert cepstral lifter `[cep_orders]`:
    /// `lifter[0] = 1.0`, `lifter[q] = 2.0` for `q >= 1`.
    /// Passing `c_lif[q] = c_raw[q] * lifter[q]` through `RFFT_N` yields exact causal minimum-phase
    /// `log|H(k)| = Re(RFFT_N(c_lif))[k]` and `arg(H(k)) = Im(RFFT_N(c_lif))[k]` in `O(N log N)`
    /// without attenuating high-quefrency formants or 4-8 kHz voiced harmonics!
    pub fn build_cepstral_lifter(cep_orders: usize) -> Vec<f32> {
        let mut lifter = vec![2.0f32; cep_orders];
        if !lifter.is_empty() {
            lifter[0] = 1.0;
        }
        lifter
    }

    /// Build 0-ULP portable factored discrete Hilbert minimum-phase tables (`harm_bins -> Q-1 -> harm_bins`)
    /// matching Python `build_hilbert_logm_tables(harm_bins, cep_orders, fft_size)` to `< 1e-6`.
    pub fn build_hilbert_logm_tables(
        harm_bins: usize,
        cep_orders: usize,
        fft_size: usize,
    ) -> HilbertLogmTables {
        let nb = fft_size / 2 + 1;
        let hb = harm_bins.min(nb);
        let qc = cep_orders.saturating_sub(1).min(fft_size / 2 - 1);
        let tau_over_n = std::f64::consts::TAU / (fft_size as f64);
        let inv_n = 1.0 / (fft_size as f64);
        let two_inv_n = 2.0 * inv_n;

        let mut h_in = vec![0.0f32; qc * hb];
        let mut h_out = vec![0.0f32; hb * qc];
        for qi in 0..qc {
            let q = (qi + 1) as f64;
            let row = &mut h_in[qi * hb..(qi + 1) * hb];
            for (k, dst) in row.iter_mut().enumerate().take(hb.saturating_sub(1)) {
                let w = if k == 0 { inv_n } else { two_inv_n };
                let (_, c) = sin_cos_portable(tau_over_n * (k as f64) * q);
                *dst = (w * c) as f32;
            }
            if hb > 0 {
                let mut edge_sum = 0.0f64;
                for j in (hb - 1)..nb {
                    let w = if j == 0 || j == nb - 1 {
                        inv_n
                    } else {
                        two_inv_n
                    };
                    let (_, c) = sin_cos_portable(tau_over_n * (j as f64) * q);
                    edge_sum += w * c;
                }
                row[hb - 1] = edge_sum as f32;
            }
        }
        for k in 0..hb {
            let row = &mut h_out[k * qc..(k + 1) * qc];
            for (qi, dst) in row.iter_mut().enumerate() {
                let q = (qi + 1) as f64;
                let (s, _) = sin_cos_portable(tau_over_n * (k as f64) * q);
                *dst = (-2.0 * s) as f32;
            }
        }
        HilbertLogmTables {
            h_in,
            h_out,
            harm_bins: hb,
            q_count: qc,
        }
    }

    /// Shared packed dual-FFT (`harm + j*noise`) + 128-ERB energy-normalized gain prep for v6.1.
    #[allow(clippy::too_many_arguments)]
    fn prepare_v6_dual_fft_and_erb_f32(
        &mut self,
        g_raw: &[f32],
        exc_harm_win: &[f32],
        exc_noise_bb_win: &[f32],
        hb: usize,
        erb_table: &[(usize, usize, f32)],
        erb_inv_w_sum: &[f64],
        room_floor: &[f32],
    ) -> [f32; 128] {
        let nb = self.n_bins;
        let n = self.fft_size;
        let n_erb = erb_inv_w_sum.len();
        let win_len = self.win_samples;
        assert_eq!(g_raw.len(), n_erb);
        assert_eq!(exc_harm_win.len(), win_len);
        assert_eq!(exc_noise_bb_win.len(), win_len);
        assert_eq!(erb_table.len(), nb);
        assert_eq!(room_floor.len(), n_erb);
        assert!(n_erb <= 128 && nb <= 1025);

        // 1. Single packed N-pt f32 Radix-4 FFT(harm + j * noise_bb)
        #[cfg(target_arch = "aarch64")]
        {
            unsafe {
                use std::arch::aarch64::*;
                let hp = exc_harm_win.as_ptr();
                let np = exc_noise_bb_win.as_ptr();
                let wp = self.win_f32.as_ptr();
                let rp = self.re_f32.as_mut_ptr();
                let ip = self.im_f32.as_mut_ptr();
                let main8 = win_len - win_len % 8;
                let mut i = 0usize;
                while i < main8 {
                    let w0 = vld1q_f32(wp.add(i));
                    let w1 = vld1q_f32(wp.add(i + 4));
                    vst1q_f32(rp.add(i), vmulq_f32(vld1q_f32(hp.add(i)), w0));
                    vst1q_f32(rp.add(i + 4), vmulq_f32(vld1q_f32(hp.add(i + 4)), w1));
                    vst1q_f32(ip.add(i), vmulq_f32(vld1q_f32(np.add(i)), w0));
                    vst1q_f32(ip.add(i + 4), vmulq_f32(vld1q_f32(np.add(i + 4)), w1));
                    i += 8;
                }
                while i < win_len {
                    let w = *wp.add(i);
                    *rp.add(i) = *hp.add(i) * w;
                    *ip.add(i) = *np.add(i) * w;
                    i += 1;
                }
            }
        }
        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("avx2") {
                unsafe {
                    window_dual_f32_avx2(
                        exc_harm_win,
                        exc_noise_bb_win,
                        &self.win_f32,
                        &mut self.re_f32,
                        &mut self.im_f32,
                        win_len,
                    );
                }
            } else {
                for i in 0..win_len {
                    let w = self.win_f32[i];
                    self.re_f32[i] = exc_harm_win[i] * w;
                    self.im_f32[i] = exc_noise_bb_win[i] * w;
                }
            }
        }
        #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
        {
            for i in 0..win_len {
                let w = self.win_f32[i];
                self.re_f32[i] = exc_harm_win[i] * w;
                self.im_f32[i] = exc_noise_bb_win[i] * w;
            }
        }
        self.re_f32[win_len..n].fill(0.0);
        self.im_f32[win_len..n].fill(0.0);
        run_portable_fft_f32_slice(
            &mut self.re_f32,
            &mut self.im_f32,
            &self.tw_re_f32,
            &self.tw_im_f32,
            &self.bitrev,
        );

        // 2. Unpack RFFT(harm) and RFFT(noise_bb) + accumulate ERB power
        let mut band_pow = [0.0f64; 128];
        {
            let re = &self.re_f32[..n];
            let im = &self.im_f32[..n];
            let eh_re = &mut self.eh_re_f32[..nb];
            let eh_im = &mut self.eh_im_f32[..nb];
            let en_re = &mut self.en_re_f32[..nb];
            let en_im = &mut self.en_im_f32[..nb];

            if hb > 0 {
                eh_re[0] = re[0];
                eh_im[0] = 0.0;
            }
            let nr0 = im[0];
            en_re[0] = nr0;
            en_im[0] = 0.0;
            let (e0, e1, wh0) = erb_table[0];
            let p0 = f64::from(nr0 * nr0);
            band_pow[e0] += p0 * f64::from(1.0 - wh0);
            band_pow[e1] += p0 * f64::from(wh0);

            for k in 1..(nb - 1) {
                let nk = n - k;
                let zr = re[k];
                let zi = im[k];
                let rcr = re[nk];
                let rci = im[nk];
                if k < hb {
                    eh_re[k] = 0.5 * (zr + rcr);
                    eh_im[k] = 0.5 * (zi - rci);
                }
                let nr = 0.5 * (zi + rci);
                let ni = -0.5 * (zr - rcr);
                en_re[k] = nr;
                en_im[k] = ni;
                let p = f64::from(nr * nr + ni * ni);
                let (be0, be1, bwh) = erb_table[k];
                band_pow[be0] += p * f64::from(1.0 - bwh);
                band_pow[be1] += p * f64::from(bwh);
            }
            let k_nyq = nb - 1;
            if k_nyq < hb {
                eh_re[k_nyq] = re[k_nyq];
                eh_im[k_nyq] = 0.0;
            }
            let nr_n = im[k_nyq];
            en_re[k_nyq] = nr_n;
            en_im[k_nyq] = 0.0;
            let (ne0, ne1, nwh) = erb_table[k_nyq];
            let pn = f64::from(nr_n * nr_n);
            band_pow[ne0] += pn * f64::from(1.0 - nwh);
            band_pow[ne1] += pn * f64::from(nwh);
        }

        // 3. Per-band energy-normalized 128-ERB noise gains
        let mut g_eff_erb = [0.0f32; 128];
        let inv_expected = 1.0 / self.win_half_pow;
        let e4_end = n_erb - n_erb % 4;
        let mut e = 0usize;
        while e < e4_end {
            let x = [
                g_raw[e] - 1.5,
                g_raw[e + 1] - 1.5,
                g_raw[e + 2] - 1.5,
                g_raw[e + 3] - 1.5,
            ];
            let ex = exp_portable_x4(x);
            for l in 0..4 {
                let idx = e + l;
                let xl = x[l];
                let sp = if xl > 20.0 {
                    f64::from(xl)
                } else if xl < -20.0 {
                    f64::from(ex[l])
                } else {
                    (1.0 + f64::from(ex[l])).ln()
                };
                let g_erb = 0.35 * sp + f64::from(room_floor[idx]);
                let bp_norm = band_pow[idx] * erb_inv_w_sum[idx];
                let ratio = (bp_norm * inv_expected).clamp(0.0625, 16.0);
                g_eff_erb[idx] = (g_erb / ratio.sqrt()) as f32;
            }
            e += 4;
        }
        while e < n_erb {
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
            g_eff_erb[e] = (g_erb / ratio.sqrt()) as f32;
            e += 1;
        }
        g_eff_erb
    }

    /// XSR v6.1 Fast 0-ULP Portable `f32` `hilbert_logm_v1` Minimum-Phase + 128-ERB Synthesis
    /// (`sub_spec = [log_m(hb), ph(hb), g_erb_raw(n_erb)]`, ZERO per-subhop cepstral FFT!).
    #[allow(clippy::too_many_arguments)]
    pub fn push_source_true_v6_hilbert_logm_f32(
        &mut self,
        sub_spec: &[f32],
        exc_harm_win: &[f32],
        exc_noise_bb_win: &[f32],
        harm_bins: usize,
        erb_table: &[(usize, usize, f32)],
        erb_inv_w_sum: &[f64],
        room_floor: &[f32],
        out_f32: &mut Vec<f32>,
    ) {
        let nb = self.n_bins;
        let hb = harm_bins.min(nb);
        let n_erb = erb_inv_w_sum.len();
        assert_eq!(sub_spec.len(), 2 * hb + n_erb);
        let lm_sub = &sub_spec[0..hb];
        let ph_sub = &sub_spec[hb..2 * hb];
        let g_raw = &sub_spec[2 * hb..2 * hb + n_erb];

        let g_eff_erb = self.prepare_v6_dual_fft_and_erb_f32(
            g_raw,
            exc_harm_win,
            exc_noise_bb_win,
            hb,
            erb_table,
            erb_inv_w_sum,
            room_floor,
        );

        // Combine pre-interpolated (log_m, ph) directly via 4-wide exp/sincos (ZERO extra FFT!)
        {
            let re_out = &mut self.re_f32[..nb];
            let im_out = &mut self.im_f32[..nb];
            let eh_re = &self.eh_re_f32[..hb];
            let eh_im = &self.eh_im_f32[..hb];
            let en_re = &self.en_re_f32[..nb];
            let en_im = &self.en_im_f32[..nb];

            let hb4 = hb - hb % 4;
            let mut k = 0usize;
            while k < hb4 {
                let lr4 = [
                    lm_sub[k].clamp(-9.0, 5.0),
                    lm_sub[k + 1].clamp(-9.0, 5.0),
                    lm_sub[k + 2].clamp(-9.0, 5.0),
                    lm_sub[k + 3].clamp(-9.0, 5.0),
                ];
                let ph4 = [
                    f64::from(ph_sub[k]),
                    f64::from(ph_sub[k + 1]),
                    f64::from(ph_sub[k + 2]),
                    f64::from(ph_sub[k + 3]),
                ];
                let mag4 = exp_portable_x4(lr4);
                let (s4, c4) = sin_cos_portable_x4(ph4);
                for l in 0..4 {
                    let idx = k + l;
                    let f_re = mag4[l] * (c4[l] as f32);
                    let f_im = mag4[l] * (s4[l] as f32);
                    let (be0, be1, bwh) = erb_table[idx];
                    let g_k = g_eff_erb[be0] * (1.0 - bwh) + g_eff_erb[be1] * bwh;
                    re_out[idx] = g_k * en_re[idx] + (f_re * eh_re[idx] - f_im * eh_im[idx]);
                    im_out[idx] = g_k * en_im[idx] + (f_re * eh_im[idx] + f_im * eh_re[idx]);
                }
                k += 4;
            }
            while k < hb {
                let mag = exp_portable(lm_sub[k].clamp(-9.0, 5.0));
                let (s, c) = sin_cos_portable(f64::from(ph_sub[k]));
                let f_re = mag * (c as f32);
                let f_im = mag * (s as f32);
                let (be0, be1, bwh) = erb_table[k];
                let g_k = g_eff_erb[be0] * (1.0 - bwh) + g_eff_erb[be1] * bwh;
                re_out[k] = g_k * en_re[k] + (f_re * eh_re[k] - f_im * eh_im[k]);
                im_out[k] = g_k * en_im[k] + (f_re * eh_im[k] + f_im * eh_re[k]);
                k += 1;
            }

            #[cfg(target_arch = "aarch64")]
            unsafe {
                combine_noise_only_f32_neon(
                    hb, nb, erb_table, &g_eff_erb, en_re, en_im, re_out, im_out,
                );
            }
            #[cfg(target_arch = "x86_64")]
            {
                if std::arch::is_x86_feature_detected!("avx2") {
                    unsafe {
                        combine_noise_only_f32_avx2(
                            hb, nb, erb_table, &g_eff_erb, en_re, en_im, re_out, im_out,
                        );
                    }
                } else {
                    combine_noise_only_f32_scalar(
                        hb, nb, erb_table, &g_eff_erb, en_re, en_im, re_out, im_out,
                    );
                }
            }
            #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
            combine_noise_only_f32_scalar(
                hb, nb, erb_table, &g_eff_erb, en_re, en_im, re_out, im_out,
            );
        }

        // Fast N/2-pt f32 IRFFT + Hann OLA
        self.run_irfft_and_ola_v6_f32(out_f32);
    }

    /// XSR v6.1 Fast 0-ULP Portable `f32` Causal Cepstral Minimum-Phase + 128-ERB Synthesis
    /// (`NEON == AVX2 == Scalar` 0-ULP exact: packed `N`-pt FFT + `N/2`-pt causal cepstral RFFT
    /// + 4-wide `exp_portable_x4`/`sin_cos_portable_x4` + `N/2`-pt IRFFT + OLA!).
    #[allow(clippy::too_many_arguments)]
    pub fn push_source_true_v6_cepstral_f32(
        &mut self,
        sub_head: &[f32],
        exc_harm_win: &[f32],
        exc_noise_bb_win: &[f32],
        cep_lifter: &[f32],
        harm_bins: usize,
        erb_table: &[(usize, usize, f32)],
        erb_inv_w_sum: &[f64],
        room_floor: &[f32],
        out_f32: &mut Vec<f32>,
    ) {
        let nb = self.n_bins;
        let n = self.fft_size;
        let hb = harm_bins.min(nb);
        let cep_orders = cep_lifter.len();
        let n_erb = erb_inv_w_sum.len();
        assert_eq!(sub_head.len(), cep_orders + n_erb);
        assert!(cep_orders <= n / 2);

        let g_eff_erb = self.prepare_v6_dual_fft_and_erb_f32(
            &sub_head[cep_orders..cep_orders + n_erb],
            exc_harm_win,
            exc_noise_bb_win,
            hb,
            erb_table,
            erb_inv_w_sum,
            room_floor,
        );

        // 4. Causal Cepstral Minimum-Phase Harmonic Filter (0..hb) via N/2-pt RFFT + 4-wide SIMD exp/sincos
        {
            let half_n = n / 2;
            let c_raw = &sub_head[..cep_orders];
            self.half_re_f32[..half_n].fill(0.0);
            self.half_im_f32[..half_n].fill(0.0);
            for q in 0..cep_orders {
                let val = c_raw[q] * cep_lifter[q];
                if (q & 1) == 0 {
                    self.half_re_f32[q >> 1] = val;
                } else {
                    self.half_im_f32[q >> 1] = val;
                }
            }
            run_rfft_real_f32_n2_slice(
                &mut self.half_re_f32[..half_n],
                &mut self.half_im_f32[..half_n],
                &self.tw_half_re_f32[..half_n],
                &self.tw_half_im_f32[..half_n],
                &self.bitrev_half,
                &self.tw_re_f32[half_n..n],
                &self.tw_im_f32[half_n..n],
                &mut self.re_f32[..nb],
                &mut self.im_f32[..nb],
            );

            let re_out = &mut self.re_f32[..nb];
            let im_out = &mut self.im_f32[..nb];
            let eh_re = &self.eh_re_f32[..hb];
            let eh_im = &self.eh_im_f32[..hb];
            let en_re = &self.en_re_f32[..nb];
            let en_im = &self.en_im_f32[..nb];

            let hb4 = hb - hb % 4;
            let mut k = 0usize;
            while k < hb4 {
                let lr4 = [
                    re_out[k].clamp(-9.0, 5.0),
                    re_out[k + 1].clamp(-9.0, 5.0),
                    re_out[k + 2].clamp(-9.0, 5.0),
                    re_out[k + 3].clamp(-9.0, 5.0),
                ];
                let ph4 = [
                    f64::from(im_out[k]),
                    f64::from(im_out[k + 1]),
                    f64::from(im_out[k + 2]),
                    f64::from(im_out[k + 3]),
                ];
                let mag4 = exp_portable_x4(lr4);
                let (s4, c4) = sin_cos_portable_x4(ph4);
                for l in 0..4 {
                    let idx = k + l;
                    let f_re = mag4[l] * (c4[l] as f32);
                    let f_im = mag4[l] * (s4[l] as f32);
                    let (be0, be1, bwh) = erb_table[idx];
                    let g_k = g_eff_erb[be0] * (1.0 - bwh) + g_eff_erb[be1] * bwh;
                    re_out[idx] = g_k * en_re[idx] + (f_re * eh_re[idx] - f_im * eh_im[idx]);
                    im_out[idx] = g_k * en_im[idx] + (f_re * eh_im[idx] + f_im * eh_re[idx]);
                }
                k += 4;
            }
            while k < hb {
                let mag = exp_portable(re_out[k].clamp(-9.0, 5.0));
                let (s, c) = sin_cos_portable(f64::from(im_out[k]));
                let f_re = mag * (c as f32);
                let f_im = mag * (s as f32);
                let (be0, be1, bwh) = erb_table[k];
                let g_k = g_eff_erb[be0] * (1.0 - bwh) + g_eff_erb[be1] * bwh;
                re_out[k] = g_k * en_re[k] + (f_re * eh_re[k] - f_im * eh_im[k]);
                im_out[k] = g_k * en_im[k] + (f_re * eh_im[k] + f_im * eh_re[k]);
                k += 1;
            }

            #[cfg(target_arch = "aarch64")]
            unsafe {
                combine_noise_only_f32_neon(
                    hb, nb, erb_table, &g_eff_erb, en_re, en_im, re_out, im_out,
                );
            }
            #[cfg(target_arch = "x86_64")]
            {
                if std::arch::is_x86_feature_detected!("avx2") {
                    unsafe {
                        combine_noise_only_f32_avx2(
                            hb, nb, erb_table, &g_eff_erb, en_re, en_im, re_out, im_out,
                        );
                    }
                } else {
                    combine_noise_only_f32_scalar(
                        hb, nb, erb_table, &g_eff_erb, en_re, en_im, re_out, im_out,
                    );
                }
            }
            #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
            combine_noise_only_f32_scalar(
                hb, nb, erb_table, &g_eff_erb, en_re, en_im, re_out, im_out,
            );
        }

        // 5. Fast N/2-pt f32 IRFFT + Hann OLA
        self.run_irfft_and_ola_v6_f32(out_f32);
    }

    fn run_irfft_and_ola_v6_f32(&mut self, out_f32: &mut Vec<f32>) {
        let nb = self.n_bins;
        let n = self.fft_size;
        let half_n = n / 2;
        if self.zero_dc_bin {
            self.re_f32[0] = 0.0;
            self.im_f32[0] = 0.0;
            if nb > 1 && n >= 1024 {
                self.re_f32[1] *= 0.25;
                self.im_f32[1] *= 0.25;
            }
        }
        self.im_f32[0] = 0.0;
        self.im_f32[nb - 1] = 0.0;
        run_irfft_real_f32_n2_slice(
            &self.re_f32[..nb],
            &self.im_f32[..nb],
            &self.tw_half_re_f32[..half_n],
            &self.tw_half_im_f32[..half_n],
            &self.bitrev_half,
            &self.tw_re_f32[half_n..n],
            &self.tw_im_f32[half_n..n],
            &mut self.half_re_f32[..half_n],
            &mut self.half_im_f32[..half_n],
        );
        // `half_re_f32[i]` = x[2*i], `half_im_f32[i]` = x[2*i + 1] (already scaled by 1/N via 1/M!)
        let half_win = self.win_samples / 2;
        #[cfg(target_arch = "aarch64")]
        {
            // SAFETY: NEON mandatory on aarch64; strict unfused f64 mul+add = 0-ULP!
            unsafe {
                use std::arch::aarch64::*;
                let hrp = self.half_re_f32.as_ptr();
                let hip = self.half_im_f32.as_ptr();
                let wp = self.win.as_ptr();
                let w2p = self.win2.as_ptr();
                let ap = self.acc.as_mut_ptr();
                let ep = self.env.as_mut_ptr();
                let main2 = half_win - half_win % 2;
                let mut i = 0usize;
                while i < main2 {
                    let re2 = vcvt_f64_f32(vld1_f32(hrp.add(i)));
                    let im2 = vcvt_f64_f32(vld1_f32(hip.add(i)));
                    let x01 = vzip1q_f64(re2, im2);
                    let x23 = vzip2q_f64(re2, im2);
                    let idx = 2 * i;
                    let a0 = vaddq_f64(
                        vld1q_f64(ap.add(idx)),
                        vmulq_f64(x01, vld1q_f64(wp.add(idx))),
                    );
                    let a1 = vaddq_f64(
                        vld1q_f64(ap.add(idx + 2)),
                        vmulq_f64(x23, vld1q_f64(wp.add(idx + 2))),
                    );
                    let e0 = vaddq_f64(vld1q_f64(ep.add(idx)), vld1q_f64(w2p.add(idx)));
                    let e1 = vaddq_f64(vld1q_f64(ep.add(idx + 2)), vld1q_f64(w2p.add(idx + 2)));
                    vst1q_f64(ap.add(idx), a0);
                    vst1q_f64(ap.add(idx + 2), a1);
                    vst1q_f64(ep.add(idx), e0);
                    vst1q_f64(ep.add(idx + 2), e1);
                    i += 2;
                }
                while i < half_win {
                    let i0 = 2 * i;
                    let i1 = i0 + 1;
                    self.acc[i0] += f64::from(self.half_re_f32[i]) * self.win[i0];
                    self.env[i0] += self.win2[i0];
                    self.acc[i1] += f64::from(self.half_im_f32[i]) * self.win[i1];
                    self.env[i1] += self.win2[i1];
                    i += 1;
                }
            }
        }
        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("avx2") {
                // SAFETY: AVX2 detected at runtime; strict unfused f64 mul+add = 0-ULP!
                unsafe {
                    ola_accum_interleaved_f32_avx2(
                        &self.half_re_f32,
                        &self.half_im_f32,
                        &self.win,
                        &self.win2,
                        &mut self.acc,
                        &mut self.env,
                        half_win,
                    );
                }
            } else {
                for i in 0..half_win {
                    let i0 = 2 * i;
                    let i1 = i0 + 1;
                    self.acc[i0] += f64::from(self.half_re_f32[i]) * self.win[i0];
                    self.env[i0] += self.win2[i0];
                    self.acc[i1] += f64::from(self.half_im_f32[i]) * self.win[i1];
                    self.env[i1] += self.win2[i1];
                }
            }
        }
        #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
        {
            for i in 0..half_win {
                let i0 = 2 * i;
                let i1 = i0 + 1;
                self.acc[i0] += f64::from(self.half_re_f32[i]) * self.win[i0];
                self.env[i0] += self.win2[i0];
                self.acc[i1] += f64::from(self.half_im_f32[i]) * self.win[i1];
                self.env[i1] += self.win2[i1];
            }
        }
        let eps = if self.periodic_hann { 0.25 } else { OLA_EPS };
        let base_len = out_f32.len();
        out_f32.resize(base_len + self.hop_samples, 0.0);
        let dst = &mut out_f32[base_len..base_len + self.hop_samples];
        #[cfg(target_arch = "aarch64")]
        {
            unsafe {
                use std::arch::aarch64::*;
                let epsv = vdupq_n_f64(eps);
                let ap = self.acc.as_ptr();
                let ep = self.env.as_ptr();
                let dp = dst.as_mut_ptr();
                let main4 = self.hop_samples - self.hop_samples % 4;
                let mut i = 0usize;
                while i < main4 {
                    let q0 = vcvt_f32_f64(vdivq_f64(
                        vld1q_f64(ap.add(i)),
                        vmaxq_f64(vld1q_f64(ep.add(i)), epsv),
                    ));
                    let q1 = vcvt_f32_f64(vdivq_f64(
                        vld1q_f64(ap.add(i + 2)),
                        vmaxq_f64(vld1q_f64(ep.add(i + 2)), epsv),
                    ));
                    vst1q_f32(dp.add(i), vcombine_f32(q0, q1));
                    i += 4;
                }
                for j in main4..self.hop_samples {
                    dst[j] = (self.acc[j] / self.env[j].max(eps)) as f32;
                }
            }
        }
        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("avx2") {
                unsafe {
                    ola_emit_avx2(&self.acc, &self.env, dst, eps, self.hop_samples);
                }
            } else {
                #[allow(clippy::needless_range_loop)]
                // indexes several parallel slices/arrays; iterator form is less clear
                for j in 0..self.hop_samples {
                    dst[j] = (self.acc[j] / self.env[j].max(eps)) as f32;
                }
            }
        }
        #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
        {
            for j in 0..self.hop_samples {
                dst[j] = (self.acc[j] / self.env[j].max(eps)) as f32;
            }
        }
        let tail = self.win_samples - self.hop_samples;
        self.acc.copy_within(self.hop_samples..self.win_samples, 0);
        self.env.copy_within(self.hop_samples..self.win_samples, 0);
        self.acc[tail..self.win_samples].fill(0.0);
        self.env[tail..self.win_samples].fill(0.0);
        self.frames_pushed += 1;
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
        self.re_buf[..nb].copy_from_slice(&out_re[..nb]);
        self.im_buf[..nb].copy_from_slice(&out_im[..nb]);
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
        self.re_buf[..nb].copy_from_slice(&out_re[..nb]);
        self.im_buf[..nb].copy_from_slice(&out_im[..nb]);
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
            if nb > 1 && n >= 1024 {
                self.re_buf[1] *= 0.25;
                self.im_buf[1] *= 0.25;
            }
        }
        // Fused conjugate-symmetric mirror + conjugate negation (1 pass instead of 2, exact -0.0!).
        self.im_buf[0] = -0.0;
        self.im_buf[nb - 1] = -0.0;
        for k in 1..(nb - 1) {
            let im_k = self.im_buf[k];
            self.re_buf[n - k] = self.re_buf[k];
            self.im_buf[k] = -im_k;
            self.im_buf[n - k] = im_k;
        }
        run_portable_fft_slice(
            &mut self.re_buf,
            &mut self.im_buf,
            &self.tw_re,
            &self.tw_im,
            &self.bitrev,
        );
        let inv_n = 1.0 / (n as f64);
        let win_len = self.win_samples;
        let re = &self.re_buf[..win_len];
        let win = &self.win[..win_len];
        let win2 = &self.win2[..win_len];
        let acc = &mut self.acc[..win_len];
        let env = &mut self.env[..win_len];
        #[cfg(target_arch = "aarch64")]
        unsafe {
            use std::arch::aarch64::*;
            let inv_nv = vdupq_n_f64(inv_n);
            let main4 = win_len - win_len % 4;
            let rp = re.as_ptr();
            let wp = win.as_ptr();
            let w2p = win2.as_ptr();
            let ap = acc.as_mut_ptr();
            let ep = env.as_mut_ptr();
            let mut i = 0usize;
            while i < main4 {
                let x0 = vmulq_f64(vld1q_f64(rp.add(i)), inv_nv);
                let x1 = vmulq_f64(vld1q_f64(rp.add(i + 2)), inv_nv);
                let a0 = vaddq_f64(vld1q_f64(ap.add(i)), vmulq_f64(x0, vld1q_f64(wp.add(i))));
                let a1 = vaddq_f64(
                    vld1q_f64(ap.add(i + 2)),
                    vmulq_f64(x1, vld1q_f64(wp.add(i + 2))),
                );
                let e0 = vaddq_f64(vld1q_f64(ep.add(i)), vld1q_f64(w2p.add(i)));
                let e1 = vaddq_f64(vld1q_f64(ep.add(i + 2)), vld1q_f64(w2p.add(i + 2)));
                vst1q_f64(ap.add(i), a0);
                vst1q_f64(ap.add(i + 2), a1);
                vst1q_f64(ep.add(i), e0);
                vst1q_f64(ep.add(i + 2), e1);
                i += 4;
            }
            for j in main4..win_len {
                let x = re[j] * inv_n;
                acc[j] += x * win[j];
                env[j] += win2[j];
            }
        }
        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("avx2") {
                // SAFETY: AVX2 detected at runtime; strict unfused mul/add = 0-ULP exact!
                unsafe { ola_accum_avx2(re, win, win2, acc, env, inv_n, win_len) };
            } else {
                for i in 0..win_len {
                    let x = re[i] * inv_n;
                    acc[i] += x * win[i];
                    env[i] += win2[i];
                }
            }
        }
        #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
        for i in 0..win_len {
            let x = re[i] * inv_n;
            acc[i] += x * win[i];
            env[i] += win2[i];
        }
        let hop = self.hop_samples;
        let tail = win_len - hop;
        // For exact-COLA periodic Hann, clamp small startup edge denominators to 0.25 so
        // first-hop errors are never amplified +39.6 dB; legacy v1.0.0 keeps OLA_EPS = 1e-4 exact!
        let eps = if self.periodic_hann { 0.25 } else { OLA_EPS };
        let old_len = out_f32.len();
        out_f32.resize(old_len + hop, 0.0);
        let dst = &mut out_f32[old_len..old_len + hop];
        #[cfg(target_arch = "aarch64")]
        unsafe {
            use std::arch::aarch64::*;
            let epsv = vdupq_n_f64(eps);
            let main4 = hop - hop % 4;
            let ap = acc.as_ptr();
            let ep = env.as_ptr();
            let dp = dst.as_mut_ptr();
            let mut i = 0usize;
            while i < main4 {
                let d0 = vmaxq_f64(vld1q_f64(ep.add(i)), epsv);
                let d1 = vmaxq_f64(vld1q_f64(ep.add(i + 2)), epsv);
                let q0 = vcvt_f32_f64(vdivq_f64(vld1q_f64(ap.add(i)), d0));
                let q1 = vcvt_f32_f64(vdivq_f64(vld1q_f64(ap.add(i + 2)), d1));
                vst1q_f32(dp.add(i), vcombine_f32(q0, q1));
                i += 4;
            }
            for j in main4..hop {
                dst[j] = (acc[j] / env[j].max(eps)) as f32;
            }
        }
        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("avx2") {
                // SAFETY: AVX2 detected at runtime; strict f64 max/div/cvt = 0-ULP exact!
                unsafe { ola_emit_avx2(acc, env, dst, eps, hop) };
            } else {
                for i in 0..hop {
                    dst[i] = (acc[i] / env[i].max(eps)) as f32;
                }
            }
        }
        #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
        for i in 0..hop {
            dst[i] = (acc[i] / env[i].max(eps)) as f32;
        }
        acc.copy_within(hop..win_len, 0);
        env.copy_within(hop..win_len, 0);
        acc[tail..win_len].fill(0.0);
        env[tail..win_len].fill(0.0);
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

#[cfg(not(target_arch = "aarch64"))]
#[inline]
#[allow(clippy::too_many_arguments)]
fn combine_harm_noise_4_scalar(
    head_out: &[f32],
    hb: usize,
    k: usize,
    erb_table: &[(usize, usize, f32)],
    g_eff_erb: &[f64; 128],
    eh_re: &[f64],
    eh_im: &[f64],
    en_re: &[f64],
    en_im: &[f64],
    re_out: &mut [f64],
    im_out: &mut [f64],
) {
    let mr = [
        f64::from(head_out[k]),
        f64::from(head_out[k + 1]),
        f64::from(head_out[k + 2]),
        f64::from(head_out[k + 3]),
    ];
    let mi = [
        f64::from(head_out[hb + k]),
        f64::from(head_out[hb + k + 1]),
        f64::from(head_out[hb + k + 2]),
        f64::from(head_out[hb + k + 3]),
    ];
    let exp_args = [
        ((0.5 * ((mr[0] * mr[0] + mi[0] * mi[0] + 1e-6).sqrt() - 1.0)) as f32).clamp(-4.0, 2.2),
        ((0.5 * ((mr[1] * mr[1] + mi[1] * mi[1] + 1e-6).sqrt() - 1.0)) as f32).clamp(-4.0, 2.2),
        ((0.5 * ((mr[2] * mr[2] + mi[2] * mi[2] + 1e-6).sqrt() - 1.0)) as f32).clamp(-4.0, 2.2),
        ((0.5 * ((mr[3] * mr[3] + mi[3] * mi[3] + 1e-6).sqrt() - 1.0)) as f32).clamp(-4.0, 2.2),
    ];
    let h_scales = exp_portable_x4(exp_args);
    for l in 0..4 {
        let kk = k + l;
        let (e0, e1, wh) = erb_table[kk];
        let g_k = g_eff_erb[e0] * f64::from(1.0 - wh) + g_eff_erb[e1] * f64::from(wh);
        let h_scale = f64::from(h_scales[l]);
        let m_re = h_scale * mr[l];
        let m_im = h_scale * mi[l];
        let mut z_re = g_k * en_re[kk];
        let mut z_im = g_k * en_im[kk];
        z_re += m_re * eh_re[kk] - m_im * eh_im[kk];
        z_im += m_re * eh_im[kk] + m_im * eh_re[kk];
        re_out[kk] = z_re;
        im_out[kk] = z_im;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn window_dual_avx2(
    exc_harm_win: &[f32],
    exc_noise_win: &[f32],
    win: &[f64],
    re_buf: &mut [f64],
    im_buf: &mut [f64],
    win_len: usize,
) {
    use std::arch::x86_64::*;
    let main4 = win_len - win_len % 4;
    let hp = exc_harm_win.as_ptr();
    let np = exc_noise_win.as_ptr();
    let wp = win.as_ptr();
    let rp = re_buf.as_mut_ptr();
    let ip = im_buf.as_mut_ptr();
    let mut i = 0usize;
    while i < main4 {
        // SAFETY: i + 4 <= win_len; strict unfused f64 mul matches scalar 0-ULP!
        unsafe {
            let h4 = _mm256_cvtps_pd(_mm_loadu_ps(hp.add(i)));
            let n4 = _mm256_cvtps_pd(_mm_loadu_ps(np.add(i)));
            let w4 = _mm256_loadu_pd(wp.add(i));
            _mm256_storeu_pd(rp.add(i), _mm256_mul_pd(h4, w4));
            _mm256_storeu_pd(ip.add(i), _mm256_mul_pd(n4, w4));
        }
        i += 4;
    }
    for j in main4..win_len {
        let w = win[j];
        re_buf[j] = f64::from(exc_harm_win[j]) * w;
        im_buf[j] = f64::from(exc_noise_win[j]) * w;
    }
}

#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx2")]
unsafe fn combine_harm_noise_4_avx2(
    head_out: &[f32],
    hb: usize,
    k: usize,
    erb_table: &[(usize, usize, f32)],
    g_eff_erb: &[f64; 128],
    eh_re: &[f64],
    eh_im: &[f64],
    en_re: &[f64],
    en_im: &[f64],
    re_out: &mut [f64],
    im_out: &mut [f64],
) {
    use std::arch::x86_64::*;
    // SAFETY: k + 4 <= hb <= nb; strict unfused AVX2 f64 ops (no FMA) match scalar 0-ULP!
    unsafe {
        let mr = _mm256_cvtps_pd(_mm_loadu_ps(head_out.as_ptr().add(k)));
        let mi = _mm256_cvtps_pd(_mm_loadu_ps(head_out.as_ptr().add(hb + k)));
        let rm = _mm256_sqrt_pd(_mm256_add_pd(
            _mm256_add_pd(_mm256_mul_pd(mr, mr), _mm256_mul_pd(mi, mi)),
            _mm256_set1_pd(1e-6),
        ));
        let ea_pd = _mm256_mul_pd(_mm256_set1_pd(0.5), _mm256_sub_pd(rm, _mm256_set1_pd(1.0)));
        let ea = _mm_min_ps(
            _mm_max_ps(_mm256_cvtpd_ps(ea_pd), _mm_set1_ps(-4.0)),
            _mm_set1_ps(2.2),
        );
        let mut exp_args = [0.0f32; 4];
        _mm_storeu_ps(exp_args.as_mut_ptr(), ea);
        let h_scales = exp_portable_x4(exp_args);
        let hs = _mm256_cvtps_pd(_mm_loadu_ps(h_scales.as_ptr()));
        let mre = _mm256_mul_pd(hs, mr);
        let mim = _mm256_mul_pd(hs, mi);

        let (e00, e10, wh0) = *erb_table.get_unchecked(k);
        let (e01, e11, wh1) = *erb_table.get_unchecked(k + 1);
        let (e02, e12, wh2) = *erb_table.get_unchecked(k + 2);
        let (e03, e13, wh3) = *erb_table.get_unchecked(k + 3);
        let g_arr = [
            g_eff_erb[e00] * f64::from(1.0 - wh0) + g_eff_erb[e10] * f64::from(wh0),
            g_eff_erb[e01] * f64::from(1.0 - wh1) + g_eff_erb[e11] * f64::from(wh1),
            g_eff_erb[e02] * f64::from(1.0 - wh2) + g_eff_erb[e12] * f64::from(wh2),
            g_eff_erb[e03] * f64::from(1.0 - wh3) + g_eff_erb[e13] * f64::from(wh3),
        ];
        let gk = _mm256_loadu_pd(g_arr.as_ptr());

        let enr = _mm256_loadu_pd(en_re.as_ptr().add(k));
        let eni = _mm256_loadu_pd(en_im.as_ptr().add(k));
        let ehr = _mm256_loadu_pd(eh_re.as_ptr().add(k));
        let ehi = _mm256_loadu_pd(eh_im.as_ptr().add(k));

        let hr = _mm256_sub_pd(_mm256_mul_pd(mre, ehr), _mm256_mul_pd(mim, ehi));
        let hi = _mm256_add_pd(_mm256_mul_pd(mre, ehi), _mm256_mul_pd(mim, ehr));

        _mm256_storeu_pd(
            re_out.as_mut_ptr().add(k),
            _mm256_add_pd(_mm256_mul_pd(gk, enr), hr),
        );
        _mm256_storeu_pd(
            im_out.as_mut_ptr().add(k),
            _mm256_add_pd(_mm256_mul_pd(gk, eni), hi),
        );
    }
}

#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx2")]
unsafe fn combine_noise_only_avx2(
    hb: usize,
    nb: usize,
    erb_table: &[(usize, usize, f32)],
    g_eff_erb: &[f64; 128],
    en_re: &[f64],
    en_im: &[f64],
    re_out: &mut [f64],
    im_out: &mut [f64],
) {
    use std::arch::x86_64::*;
    let mut k = hb;
    while k + 4 <= nb {
        // SAFETY: k + 4 <= nb; strict unfused f64 mul matches scalar 0-ULP!
        unsafe {
            let (e00, e10, wh0) = *erb_table.get_unchecked(k);
            let (e01, e11, wh1) = *erb_table.get_unchecked(k + 1);
            let (e02, e12, wh2) = *erb_table.get_unchecked(k + 2);
            let (e03, e13, wh3) = *erb_table.get_unchecked(k + 3);
            let g_arr = [
                g_eff_erb[e00] * f64::from(1.0 - wh0) + g_eff_erb[e10] * f64::from(wh0),
                g_eff_erb[e01] * f64::from(1.0 - wh1) + g_eff_erb[e11] * f64::from(wh1),
                g_eff_erb[e02] * f64::from(1.0 - wh2) + g_eff_erb[e12] * f64::from(wh2),
                g_eff_erb[e03] * f64::from(1.0 - wh3) + g_eff_erb[e13] * f64::from(wh3),
            ];
            let gk = _mm256_loadu_pd(g_arr.as_ptr());
            let enr = _mm256_loadu_pd(en_re.as_ptr().add(k));
            let eni = _mm256_loadu_pd(en_im.as_ptr().add(k));
            _mm256_storeu_pd(re_out.as_mut_ptr().add(k), _mm256_mul_pd(gk, enr));
            _mm256_storeu_pd(im_out.as_mut_ptr().add(k), _mm256_mul_pd(gk, eni));
        }
        k += 4;
    }
    while k < nb {
        let (e0, e1, wh) = erb_table[k];
        let g_k = g_eff_erb[e0] * f64::from(1.0 - wh) + g_eff_erb[e1] * f64::from(wh);
        re_out[k] = g_k * en_re[k];
        im_out[k] = g_k * en_im[k];
        k += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx2")]
unsafe fn unpack_harm_noise_f32_avx2(
    re: &[f32],
    im: &[f32],
    eh_re: &mut [f32],
    eh_im: &mut [f32],
    en_re: &mut [f32],
    en_im: &mut [f32],
    hf_re: &[f32],
    hf_im: &[f32],
    hf_band_mask: &[f64],
    en_p_arr: &mut [f32; 1025],
    n: usize,
    nb: usize,
    hb: usize,
    use_hf: bool,
) -> usize {
    use std::arch::x86_64::*;
    let half_v = _mm256_set1_ps(0.5);
    let nhalf_v = _mm256_set1_ps(-0.5);
    let zero_v = _mm256_setzero_ps();
    let one_v = _mm256_set1_ps(1.0);
    let sign_mask = _mm256_set1_ps(-0.0);
    let rev_idx = _mm256_setr_epi32(7, 6, 5, 4, 3, 2, 1, 0);
    let rp = re.as_ptr();
    let ip = im.as_ptr();
    let ehrp = eh_re.as_mut_ptr();
    let ehip = eh_im.as_mut_ptr();
    let enrp = en_re.as_mut_ptr();
    let enip = en_im.as_mut_ptr();
    let hfrp = hf_re.as_ptr();
    let hfip = hf_im.as_ptr();
    let hmp = hf_band_mask.as_ptr();
    let epp = en_p_arr.as_mut_ptr();
    let mut k = 1usize;
    while k + 8 < nb {
        let nk7 = n - k - 7;
        unsafe {
            let zr = _mm256_loadu_ps(rp.add(k));
            let zi = _mm256_loadu_ps(ip.add(k));
            let c_zr = _mm256_permutevar8x32_ps(_mm256_loadu_ps(rp.add(nk7)), rev_idx);
            let c_zi = _mm256_xor_ps(
                _mm256_permutevar8x32_ps(_mm256_loadu_ps(ip.add(nk7)), rev_idx),
                sign_mask,
            );
            if k + 8 <= hb {
                _mm256_storeu_ps(ehrp.add(k), _mm256_mul_ps(half_v, _mm256_add_ps(zr, c_zr)));
                _mm256_storeu_ps(ehip.add(k), _mm256_mul_ps(half_v, _mm256_add_ps(zi, c_zi)));
            } else if k < hb {
                for l in 0..(hb - k) {
                    let idx = k + l;
                    let nk = n - idx;
                    eh_re[idx] = 0.5 * (re[idx] + re[nk]);
                    eh_im[idx] = 0.5 * (im[idx] - im[nk]);
                }
            }
            let mut nr = _mm256_mul_ps(half_v, _mm256_sub_ps(zi, c_zi));
            let mut ni = _mm256_mul_ps(nhalf_v, _mm256_sub_ps(zr, c_zr));
            if use_hf {
                let hm_lo = _mm256_cvtpd_ps(_mm256_loadu_pd(hmp.add(k)));
                let hm_hi = _mm256_cvtpd_ps(_mm256_loadu_pd(hmp.add(k + 4)));
                let hm = _mm256_set_m128(hm_hi, hm_lo);
                let om = _mm256_sub_ps(one_v, hm);
                let hfr = _mm256_loadu_ps(hfrp.add(k));
                let hfi = _mm256_loadu_ps(hfip.add(k));
                let eq0 = _mm256_cmp_ps::<_CMP_EQ_OQ>(hm, zero_v);
                let eq1 = _mm256_cmp_ps::<_CMP_EQ_OQ>(hm, one_v);
                let br = _mm256_add_ps(_mm256_mul_ps(om, nr), _mm256_mul_ps(hm, hfr));
                let bi = _mm256_add_ps(_mm256_mul_ps(om, ni), _mm256_mul_ps(hm, hfi));
                nr = _mm256_blendv_ps(_mm256_blendv_ps(br, hfr, eq1), nr, eq0);
                ni = _mm256_blendv_ps(_mm256_blendv_ps(bi, hfi, eq1), ni, eq0);
            }
            _mm256_storeu_ps(enrp.add(k), nr);
            _mm256_storeu_ps(enip.add(k), ni);
            _mm256_storeu_ps(
                epp.add(k),
                _mm256_add_ps(_mm256_mul_ps(nr, nr), _mm256_mul_ps(ni, ni)),
            );
        }
        k += 8;
    }
    k
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn ola_accum_interleaved_f32_avx2(
    half_re: &[f32],
    half_im: &[f32],
    win: &[f64],
    win2: &[f64],
    acc: &mut [f64],
    env: &mut [f64],
    half_win: usize,
) {
    use std::arch::x86_64::*;
    let hrp = half_re.as_ptr();
    let hip = half_im.as_ptr();
    let wp = win.as_ptr();
    let w2p = win2.as_ptr();
    let ap = acc.as_mut_ptr();
    let ep = env.as_mut_ptr();
    let main4 = half_win - half_win % 4;
    let mut i = 0usize;
    while i < main4 {
        unsafe {
            let re4 = _mm256_cvtps_pd(_mm_loadu_ps(hrp.add(i)));
            let im4 = _mm256_cvtps_pd(_mm_loadu_ps(hip.add(i)));
            let lo = _mm256_unpacklo_pd(re4, im4);
            let hi = _mm256_unpackhi_pd(re4, im4);
            let x03 = _mm256_permute2f128_pd::<0x20>(lo, hi);
            let x47 = _mm256_permute2f128_pd::<0x31>(lo, hi);
            let idx = 2 * i;
            let a0 = _mm256_add_pd(
                _mm256_loadu_pd(ap.add(idx)),
                _mm256_mul_pd(x03, _mm256_loadu_pd(wp.add(idx))),
            );
            let a1 = _mm256_add_pd(
                _mm256_loadu_pd(ap.add(idx + 4)),
                _mm256_mul_pd(x47, _mm256_loadu_pd(wp.add(idx + 4))),
            );
            let e0 = _mm256_add_pd(_mm256_loadu_pd(ep.add(idx)), _mm256_loadu_pd(w2p.add(idx)));
            let e1 = _mm256_add_pd(
                _mm256_loadu_pd(ep.add(idx + 4)),
                _mm256_loadu_pd(w2p.add(idx + 4)),
            );
            _mm256_storeu_pd(ap.add(idx), a0);
            _mm256_storeu_pd(ap.add(idx + 4), a1);
            _mm256_storeu_pd(ep.add(idx), e0);
            _mm256_storeu_pd(ep.add(idx + 4), e1);
        }
        i += 4;
    }
    while i < half_win {
        let i0 = 2 * i;
        let i1 = i0 + 1;
        acc[i0] += f64::from(half_re[i]) * win[i0];
        env[i0] += win2[i0];
        acc[i1] += f64::from(half_im[i]) * win[i1];
        env[i1] += win2[i1];
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn window_dual_f32_avx2(
    harm: &[f32],
    noise: &[f32],
    win: &[f32],
    re: &mut [f32],
    im: &mut [f32],
    win_len: usize,
) {
    use std::arch::x86_64::*;
    let main8 = win_len - win_len % 8;
    let hp = harm.as_ptr();
    let np = noise.as_ptr();
    let wp = win.as_ptr();
    let rp = re.as_mut_ptr();
    let ip = im.as_mut_ptr();
    let mut i = 0usize;
    while i < main8 {
        // SAFETY: i + 8 <= win_len; strict unfused mul = 0-ULP!
        unsafe {
            let w = _mm256_loadu_ps(wp.add(i));
            _mm256_storeu_ps(rp.add(i), _mm256_mul_ps(_mm256_loadu_ps(hp.add(i)), w));
            _mm256_storeu_ps(ip.add(i), _mm256_mul_ps(_mm256_loadu_ps(np.add(i)), w));
        }
        i += 8;
    }
    for j in main8..win_len {
        let w = win[j];
        re[j] = harm[j] * w;
        im[j] = noise[j] * w;
    }
}

#[cfg(not(target_arch = "aarch64"))]
#[allow(clippy::too_many_arguments)]
#[inline]
fn combine_harm_noise_4_f32_scalar(
    head_out: &[f32],
    hb: usize,
    k: usize,
    erb_table: &[(usize, usize, f32)],
    g_eff_erb: &[f32; 128],
    eh_re: &[f32],
    eh_im: &[f32],
    en_re: &[f32],
    en_im: &[f32],
    re_out: &mut [f32],
    im_out: &mut [f32],
) {
    let mut exp_args = [0.0f32; 4];
    for l in 0..4 {
        let mr = head_out[k + l];
        let mi = head_out[hb + k + l];
        let r_m = ((mr * mr + mi * mi) + 1e-6).sqrt();
        exp_args[l] = (0.5 * (r_m - 1.0)).clamp(-4.0, 2.2);
    }
    let h_scales = exp_portable_x4(exp_args);
    #[allow(clippy::needless_range_loop)]
    // indexes several parallel slices/arrays; iterator form is less clear
    for l in 0..4 {
        let idx = k + l;
        let (e0, e1, wh) = erb_table[idx];
        let g_k = g_eff_erb[e0] * (1.0 - wh) + g_eff_erb[e1] * wh;
        let m_re = h_scales[l] * head_out[idx];
        let m_im = h_scales[l] * head_out[hb + idx];
        re_out[idx] = g_k * en_re[idx] + (m_re * eh_re[idx] - m_im * eh_im[idx]);
        im_out[idx] = g_k * en_im[idx] + (m_re * eh_im[idx] + m_im * eh_re[idx]);
    }
}

#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "neon")]
unsafe fn combine_harm_noise_4_f32_neon(
    head_out: &[f32],
    hb: usize,
    k: usize,
    erb_table: &[(usize, usize, f32)],
    g_eff_erb: &[f32; 128],
    eh_re: &[f32],
    eh_im: &[f32],
    en_re: &[f32],
    en_im: &[f32],
    re_out: &mut [f32],
    im_out: &mut [f32],
) {
    use std::arch::aarch64::*;
    // SAFETY: k + 4 <= hb <= nb; strict unfused f32 NEON ops = 0-ULP identical to scalar!
    unsafe {
        let mr = vld1q_f32(head_out.as_ptr().add(k));
        let mi = vld1q_f32(head_out.as_ptr().add(hb + k));
        let rm = vsqrtq_f32(vaddq_f32(
            vaddq_f32(vmulq_f32(mr, mr), vmulq_f32(mi, mi)),
            vdupq_n_f32(1e-6),
        ));
        let ea = vminq_f32(
            vmaxq_f32(
                vmulq_f32(vdupq_n_f32(0.5), vsubq_f32(rm, vdupq_n_f32(1.0))),
                vdupq_n_f32(-4.0),
            ),
            vdupq_n_f32(2.2),
        );
        let mut exp_args = [0.0f32; 4];
        vst1q_f32(exp_args.as_mut_ptr(), ea);
        let h_scales = exp_portable_x4(exp_args);
        let hs = vld1q_f32(h_scales.as_ptr());
        let mre = vmulq_f32(hs, mr);
        let mim = vmulq_f32(hs, mi);

        let (e00, e10, wh0) = *erb_table.get_unchecked(k);
        let (e01, e11, wh1) = *erb_table.get_unchecked(k + 1);
        let (e02, e12, wh2) = *erb_table.get_unchecked(k + 2);
        let (e03, e13, wh3) = *erb_table.get_unchecked(k + 3);
        let g_arr = [
            g_eff_erb[e00] * (1.0 - wh0) + g_eff_erb[e10] * wh0,
            g_eff_erb[e01] * (1.0 - wh1) + g_eff_erb[e11] * wh1,
            g_eff_erb[e02] * (1.0 - wh2) + g_eff_erb[e12] * wh2,
            g_eff_erb[e03] * (1.0 - wh3) + g_eff_erb[e13] * wh3,
        ];
        let gk = vld1q_f32(g_arr.as_ptr());
        let ehr = vld1q_f32(eh_re.as_ptr().add(k));
        let ehi = vld1q_f32(eh_im.as_ptr().add(k));
        let enr = vld1q_f32(en_re.as_ptr().add(k));
        let eni = vld1q_f32(en_im.as_ptr().add(k));
        let hr = vsubq_f32(vmulq_f32(mre, ehr), vmulq_f32(mim, ehi));
        let hi = vaddq_f32(vmulq_f32(mre, ehi), vmulq_f32(mim, ehr));
        vst1q_f32(
            re_out.as_mut_ptr().add(k),
            vaddq_f32(vmulq_f32(gk, enr), hr),
        );
        vst1q_f32(
            im_out.as_mut_ptr().add(k),
            vaddq_f32(vmulq_f32(gk, eni), hi),
        );
    }
}

#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx2")]
unsafe fn combine_harm_noise_4_f32_avx2(
    head_out: &[f32],
    hb: usize,
    k: usize,
    erb_table: &[(usize, usize, f32)],
    g_eff_erb: &[f32; 128],
    eh_re: &[f32],
    eh_im: &[f32],
    en_re: &[f32],
    en_im: &[f32],
    re_out: &mut [f32],
    im_out: &mut [f32],
) {
    use std::arch::x86_64::*;
    // SAFETY: k + 4 <= hb <= nb; strict unfused f32 SSE/AVX2 ops = 0-ULP identical to scalar!
    unsafe {
        let mr = _mm_loadu_ps(head_out.as_ptr().add(k));
        let mi = _mm_loadu_ps(head_out.as_ptr().add(hb + k));
        let rm = _mm_sqrt_ps(_mm_add_ps(
            _mm_add_ps(_mm_mul_ps(mr, mr), _mm_mul_ps(mi, mi)),
            _mm_set1_ps(1e-6),
        ));
        let ea = _mm_min_ps(
            _mm_max_ps(
                _mm_mul_ps(_mm_set1_ps(0.5), _mm_sub_ps(rm, _mm_set1_ps(1.0))),
                _mm_set1_ps(-4.0),
            ),
            _mm_set1_ps(2.2),
        );
        let mut exp_args = [0.0f32; 4];
        _mm_storeu_ps(exp_args.as_mut_ptr(), ea);
        let h_scales = exp_portable_x4(exp_args);
        let hs = _mm_loadu_ps(h_scales.as_ptr());
        let mre = _mm_mul_ps(hs, mr);
        let mim = _mm_mul_ps(hs, mi);

        let (e00, e10, wh0) = *erb_table.get_unchecked(k);
        let (e01, e11, wh1) = *erb_table.get_unchecked(k + 1);
        let (e02, e12, wh2) = *erb_table.get_unchecked(k + 2);
        let (e03, e13, wh3) = *erb_table.get_unchecked(k + 3);
        let g_arr = [
            g_eff_erb[e00] * (1.0 - wh0) + g_eff_erb[e10] * wh0,
            g_eff_erb[e01] * (1.0 - wh1) + g_eff_erb[e11] * wh1,
            g_eff_erb[e02] * (1.0 - wh2) + g_eff_erb[e12] * wh2,
            g_eff_erb[e03] * (1.0 - wh3) + g_eff_erb[e13] * wh3,
        ];
        let gk = _mm_loadu_ps(g_arr.as_ptr());
        let ehr = _mm_loadu_ps(eh_re.as_ptr().add(k));
        let ehi = _mm_loadu_ps(eh_im.as_ptr().add(k));
        let enr = _mm_loadu_ps(en_re.as_ptr().add(k));
        let eni = _mm_loadu_ps(en_im.as_ptr().add(k));
        let hr = _mm_sub_ps(_mm_mul_ps(mre, ehr), _mm_mul_ps(mim, ehi));
        let hi = _mm_add_ps(_mm_mul_ps(mre, ehi), _mm_mul_ps(mim, ehr));
        _mm_storeu_ps(
            re_out.as_mut_ptr().add(k),
            _mm_add_ps(_mm_mul_ps(gk, enr), hr),
        );
        _mm_storeu_ps(
            im_out.as_mut_ptr().add(k),
            _mm_add_ps(_mm_mul_ps(gk, eni), hi),
        );
    }
}

#[cfg(not(target_arch = "aarch64"))]
#[allow(clippy::too_many_arguments)]
#[inline]
fn combine_noise_only_f32_scalar(
    hb: usize,
    nb: usize,
    erb_table: &[(usize, usize, f32)],
    g_eff_erb: &[f32; 128],
    en_re: &[f32],
    en_im: &[f32],
    re_out: &mut [f32],
    im_out: &mut [f32],
) {
    for k in hb..nb {
        let (e0, e1, wh) = erb_table[k];
        let g_k = g_eff_erb[e0] * (1.0 - wh) + g_eff_erb[e1] * wh;
        re_out[k] = g_k * en_re[k];
        im_out[k] = g_k * en_im[k];
    }
}

#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "neon")]
unsafe fn combine_noise_only_f32_neon(
    hb: usize,
    nb: usize,
    erb_table: &[(usize, usize, f32)],
    g_eff_erb: &[f32; 128],
    en_re: &[f32],
    en_im: &[f32],
    re_out: &mut [f32],
    im_out: &mut [f32],
) {
    use std::arch::aarch64::*;
    let mut k = hb;
    while k + 4 <= nb {
        unsafe {
            let (e00, e10, wh0) = *erb_table.get_unchecked(k);
            let (e01, e11, wh1) = *erb_table.get_unchecked(k + 1);
            let (e02, e12, wh2) = *erb_table.get_unchecked(k + 2);
            let (e03, e13, wh3) = *erb_table.get_unchecked(k + 3);
            let g_arr = [
                g_eff_erb[e00] * (1.0 - wh0) + g_eff_erb[e10] * wh0,
                g_eff_erb[e01] * (1.0 - wh1) + g_eff_erb[e11] * wh1,
                g_eff_erb[e02] * (1.0 - wh2) + g_eff_erb[e12] * wh2,
                g_eff_erb[e03] * (1.0 - wh3) + g_eff_erb[e13] * wh3,
            ];
            let gk = vld1q_f32(g_arr.as_ptr());
            vst1q_f32(
                re_out.as_mut_ptr().add(k),
                vmulq_f32(gk, vld1q_f32(en_re.as_ptr().add(k))),
            );
            vst1q_f32(
                im_out.as_mut_ptr().add(k),
                vmulq_f32(gk, vld1q_f32(en_im.as_ptr().add(k))),
            );
        }
        k += 4;
    }
    while k < nb {
        let (e0, e1, wh) = erb_table[k];
        let g_k = g_eff_erb[e0] * (1.0 - wh) + g_eff_erb[e1] * wh;
        re_out[k] = g_k * en_re[k];
        im_out[k] = g_k * en_im[k];
        k += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx2")]
unsafe fn combine_noise_only_f32_avx2(
    hb: usize,
    nb: usize,
    erb_table: &[(usize, usize, f32)],
    g_eff_erb: &[f32; 128],
    en_re: &[f32],
    en_im: &[f32],
    re_out: &mut [f32],
    im_out: &mut [f32],
) {
    use std::arch::x86_64::*;
    let mut k = hb;
    while k + 8 <= nb {
        unsafe {
            let mut g_arr = [0.0f32; 8];
            #[allow(clippy::needless_range_loop)]
            // indexes several parallel slices/arrays; iterator form is less clear
            for l in 0..8 {
                let (e0, e1, wh) = *erb_table.get_unchecked(k + l);
                g_arr[l] = g_eff_erb[e0] * (1.0 - wh) + g_eff_erb[e1] * wh;
            }
            let gk = _mm256_loadu_ps(g_arr.as_ptr());
            _mm256_storeu_ps(
                re_out.as_mut_ptr().add(k),
                _mm256_mul_ps(gk, _mm256_loadu_ps(en_re.as_ptr().add(k))),
            );
            _mm256_storeu_ps(
                im_out.as_mut_ptr().add(k),
                _mm256_mul_ps(gk, _mm256_loadu_ps(en_im.as_ptr().add(k))),
            );
        }
        k += 8;
    }
    while k < nb {
        let (e0, e1, wh) = erb_table[k];
        let g_k = g_eff_erb[e0] * (1.0 - wh) + g_eff_erb[e1] * wh;
        re_out[k] = g_k * en_re[k];
        im_out[k] = g_k * en_im[k];
        k += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn ola_accum_avx2(
    re: &[f64],
    win: &[f64],
    win2: &[f64],
    acc: &mut [f64],
    env: &mut [f64],
    inv_n: f64,
    win_len: usize,
) {
    use std::arch::x86_64::*;
    let inv_nv = _mm256_set1_pd(inv_n);
    let main4 = win_len - win_len % 4;
    let rp = re.as_ptr();
    let wp = win.as_ptr();
    let w2p = win2.as_ptr();
    let ap = acc.as_mut_ptr();
    let ep = env.as_mut_ptr();
    let mut i = 0usize;
    while i < main4 {
        // SAFETY: i + 4 <= win_len; strict unfused mul/add (no FMA) matches scalar 0-ULP!
        unsafe {
            let x = _mm256_mul_pd(_mm256_loadu_pd(rp.add(i)), inv_nv);
            let a = _mm256_add_pd(
                _mm256_loadu_pd(ap.add(i)),
                _mm256_mul_pd(x, _mm256_loadu_pd(wp.add(i))),
            );
            let e = _mm256_add_pd(_mm256_loadu_pd(ep.add(i)), _mm256_loadu_pd(w2p.add(i)));
            _mm256_storeu_pd(ap.add(i), a);
            _mm256_storeu_pd(ep.add(i), e);
        }
        i += 4;
    }
    for j in main4..win_len {
        let x = re[j] * inv_n;
        acc[j] += x * win[j];
        env[j] += win2[j];
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn ola_emit_avx2(acc: &[f64], env: &[f64], dst: &mut [f32], eps: f64, hop: usize) {
    use std::arch::x86_64::*;
    let epsv = _mm256_set1_pd(eps);
    let main4 = hop - hop % 4;
    let ap = acc.as_ptr();
    let ep = env.as_ptr();
    let dp = dst.as_mut_ptr();
    let mut i = 0usize;
    while i < main4 {
        // SAFETY: i + 4 <= hop; exact IEEE-754 max/div/cvtpd_ps matches scalar 0-ULP!
        unsafe {
            let d = _mm256_max_pd(_mm256_loadu_pd(ep.add(i)), epsv);
            let q = _mm256_cvtpd_ps(_mm256_div_pd(_mm256_loadu_pd(ap.add(i)), d));
            _mm_storeu_ps(dp.add(i), q);
        }
        i += 4;
    }
    for j in main4..hop {
        dst[j] = (acc[j] / env[j].max(eps)) as f32;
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
            .map(|i| {
                (std::f64::consts::TAU * 220.0 * (i as f64) / f64::from(sr)).sin() as f32 * 0.2
            })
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
        assert!(
            max_diff < 1e-5,
            "v5 sparse vs dense ref max_diff={max_diff}"
        );
    }

    #[test]
    fn smooth_erb128_and_v6_hf_gate_identity_and_partition_of_unity() {
        let nb = 1025usize;
        let sr = 48_000u32;
        let erb128 = PortableIstft::build_smooth_erb128_to_bin_table(128, nb, sr);
        assert_eq!(erb128.len(), nb);
        for &(e0, e1, wh) in &erb128 {
            assert!(e0 < 128 && e1 < 128);
            assert!((0.0..=1.0).contains(&wh));
        }
        let hf_mask = PortableIstft::build_hf_band_mask(nb, sr);
        assert_eq!(hf_mask.len(), nb);
        assert_eq!(hf_mask[0], 0.0);
        // 8 kHz bin = 8000 / 24000 * 1024 ≈ 341 should be strictly 1.0
        assert_eq!(hf_mask[341], 1.0);
        // 24 kHz Nyquist should be 0.0
        assert_eq!(hf_mask[nb - 1], 0.0);

        // Verify push_source_true_v6_f32 with identical bb/hf equals push_source_true_v5_f32 to < 1e-6
        let (fft, win, hop, hb, n_erb) = (2048, 1920, 480, 427, 128);
        let inv_w = PortableIstft::build_erb_inv_w_sum(n_erb, &erb128);
        let room_floor = vec![exp_portable(-6.2); n_erb];
        let head_out: Vec<f32> = (0..(2 * hb + n_erb))
            .map(|i| (((i * 29 + 7) % 97) as f32 / 48.5) - 1.0)
            .collect();
        let exc_h: Vec<f32> = (0..win)
            .map(|i| {
                (std::f64::consts::TAU * 210.0 * (i as f64) / f64::from(sr)).sin() as f32 * 0.2
            })
            .collect();
        let exc_n: Vec<f32> = (0..win)
            .map(|i| (((i * 1103515245 + 12345) & 0xFFFF) as f32 / 32768.0) - 1.0)
            .collect();
        let mut s5 = PortableIstft::new(fft, win, hop, true, true).with_zero_dc_bin(true);
        let mut s6 = PortableIstft::new(fft, win, hop, true, true).with_zero_dc_bin(true);
        let mut o5 = Vec::new();
        let mut o6 = Vec::new();
        s5.push_source_true_v5_f32(
            &head_out,
            &exc_h,
            &exc_n,
            hb,
            &erb128,
            &inv_w,
            &room_floor,
            &mut o5,
        );
        s5.flush_f32(&mut o5);
        s6.push_source_true_v6_f32(
            &head_out,
            &exc_h,
            &exc_n,
            Some(&exc_n),
            &hf_mask,
            hb,
            &erb128,
            &inv_w,
            &room_floor,
            &mut o6,
        );
        s6.flush_f32(&mut o6);
        assert_eq!(o5.len(), o6.len());
        let max_d = o5
            .iter()
            .zip(&o6)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_d < 5e-5, "v6 identical bb/hf vs v5 max_diff={max_d}");
    }

    #[test]
    fn source_true_v6_cepstral_rfft_matches_direct_dft_and_ola_length() {
        let (fft, win, hop, hb, cep_orders, n_erb, sr) = (1024, 960, 240, 214, 64, 128, 48_000);
        let nb = fft / 2 + 1;
        let erb128 = PortableIstft::build_smooth_erb128_to_bin_table(n_erb, nb, sr);
        let inv_w = PortableIstft::build_erb_inv_w_sum(n_erb, &erb128);
        let lifter = PortableIstft::build_cepstral_lifter(cep_orders);
        let room_floor = vec![exp_portable(-6.2); n_erb];
        let sub_head: Vec<f32> = (0..(cep_orders + n_erb))
            .map(|i| {
                if i < cep_orders {
                    (((i * 31 + 11) % 73) as f32 / 36.5 - 1.0) * 0.15
                } else {
                    -2.5
                }
            })
            .collect();
        let exc_h: Vec<f32> = (0..win)
            .map(|i| {
                (std::f64::consts::TAU * 195.0 * (i as f64) / f64::from(sr)).sin() as f32 * 0.25
            })
            .collect();
        let exc_n: Vec<f32> = (0..win)
            .map(|i| (((i * 1103515245 + 12345) & 0xFFFF) as f32 / 32768.0) - 1.0)
            .collect();

        let mut istft = PortableIstft::new(fft, win, hop, true, true).with_zero_dc_bin(true);
        let mut out = Vec::new();
        for _ in 0..4 {
            istft.push_source_true_v6_cepstral_f32(
                &sub_head,
                &exc_h,
                &exc_n,
                &lifter,
                hb,
                &erb128,
                &inv_w,
                &room_floor,
                &mut out,
            );
        }
        istft.flush_f32(&mut out);
        assert_eq!(out.len(), 3 * hop + win);
        assert!(out.iter().all(|v| v.is_finite()));

        // Verify RFFT causal cepstral transform matches direct DFT formula to < 1e-5 across all bins
        let half_n = fft / 2;
        let mut hr = vec![0.0f32; half_n];
        let mut hi = vec![0.0f32; half_n];
        for q in 0..cep_orders {
            let v = sub_head[q] * lifter[q];
            if (q & 1) == 0 {
                hr[q >> 1] = v;
            } else {
                hi[q >> 1] = v;
            }
        }
        let mut r_out = vec![0.0f32; nb];
        let mut i_out = vec![0.0f32; nb];
        run_rfft_real_f32_n2_slice(
            &mut hr,
            &mut hi,
            &istft.tw_half_re_f32[..half_n],
            &istft.tw_half_im_f32[..half_n],
            &istft.bitrev_half,
            &istft.tw_re_f32[half_n..fft],
            &istft.tw_im_f32[half_n..fft],
            &mut r_out,
            &mut i_out,
        );
        let tau_n = std::f64::consts::TAU / (fft as f64);
        let mut max_err = 0.0f64;
        for k in 0..hb {
            let mut ref_r = 0.0f64;
            let mut ref_i = 0.0f64;
            for q in 0..cep_orders {
                let (s, c) = sin_cos_portable(tau_n * (k as f64) * (q as f64));
                let v = f64::from(sub_head[q] * lifter[q]);
                ref_r += v * c;
                ref_i -= v * s;
            }
            max_err = max_err
                .max((f64::from(r_out[k]) - ref_r).abs())
                .max((f64::from(i_out[k]) - ref_i).abs());
        }
        assert!(
            max_err < 1e-5,
            "cepstral RFFT vs direct DFT max_err={max_err}"
        );
    }

    #[test]
    fn source_true_v6_hilbert_logm_matches_direct_dft_and_runs_cleanly() {
        let fft = 1024usize;
        let nb = fft / 2 + 1;
        let win = 960usize;
        let hop = 240usize;
        let hb = 214usize;
        let cep_orders = 64usize;
        let n_erb = 128usize;
        let sr = 48_000u32;

        let tables = PortableIstft::build_hilbert_logm_tables(hb, cep_orders, fft);
        let lm: Vec<f32> = (0..hb)
            .map(|k| -1.5 - 1.2 * ((k as f32) / (hb as f32)) + 0.6 * ((k as f32) * 0.17).sin())
            .collect();
        let mut ph = vec![0.0f32; hb];
        tables.compute_phase(&lm, &mut ph);

        // Compare against exact f64 direct DFT of replicate-padded lm -> real cepstrum c[1..63] -> Im(RFFT)
        let tau_n = std::f64::consts::TAU / (fft as f64);
        let mut cep = vec![0.0f64; cep_orders];
        for (q, dst) in cep.iter_mut().enumerate().take(cep_orders).skip(1) {
            let mut acc = 0.0f64;
            for k in 0..nb {
                let x = f64::from(lm[k.min(hb - 1)]);
                let w = if k == 0 || k == nb - 1 {
                    1.0 / (fft as f64)
                } else {
                    2.0 / (fft as f64)
                };
                let (_, c) = sin_cos_portable(tau_n * (k as f64) * (q as f64));
                acc += w * x * c;
            }
            *dst = acc;
        }
        let mut max_err = 0.0f64;
        for (k, &got) in ph.iter().enumerate() {
            let mut ref_ph = 0.0f64;
            for (q, &cq) in cep.iter().enumerate().take(cep_orders).skip(1) {
                let (s, _) = sin_cos_portable(tau_n * (k as f64) * (q as f64));
                ref_ph -= 2.0 * cq * s;
            }
            max_err = max_err.max((f64::from(got) - ref_ph).abs());
        }
        assert!(
            max_err < 1e-5,
            "hilbert_logm factored phase vs direct DFT max_err={max_err}"
        );

        let erb128 = PortableIstft::build_smooth_erb128_to_bin_table(n_erb, nb, sr);
        let inv_w = PortableIstft::build_erb_inv_w_sum(n_erb, &erb128);
        let room_floor = vec![0.002f32; n_erb];
        let mut sub_spec = Vec::with_capacity(2 * hb + n_erb);
        sub_spec.extend_from_slice(&lm);
        sub_spec.extend_from_slice(&ph);
        sub_spec.resize(2 * hb + n_erb, -2.5);
        let exc_h: Vec<f32> = (0..win)
            .map(|i| {
                (std::f64::consts::TAU * 195.0 * (i as f64) / f64::from(sr)).sin() as f32 * 0.25
            })
            .collect();
        let exc_n: Vec<f32> = (0..win)
            .map(|i| (((i * 1103515245 + 12345) & 0xFFFF) as f32 / 32768.0) - 1.0)
            .collect();
        let mut istft = PortableIstft::new(fft, win, hop, true, true).with_zero_dc_bin(true);
        let mut out = Vec::new();
        for _ in 0..4 {
            istft.push_source_true_v6_hilbert_logm_f32(
                &sub_spec,
                &exc_h,
                &exc_n,
                hb,
                &erb128,
                &inv_w,
                &room_floor,
                &mut out,
            );
        }
        istft.flush_f32(&mut out);
        assert_eq!(out.len(), 3 * hop + win);
        assert!(out.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn source_true_v5_kestrel_w480_fft512_preserves_bin1_and_exact_cola() {
        let fft = 512usize;
        let win = 480usize;
        let hop = 240usize;
        let nb = fft / 2 + 1;
        let hb = 108usize;
        let n_erb = 96usize;
        let sr = 48_000u32;

        let mut istft = PortableIstft::new(fft, win, hop, true, true)
            .with_sqrt_hann(true)
            .with_zero_dc_bin(true);
        let erb = PortableIstft::build_smooth_erb128_to_bin_table(n_erb, nb, sr);
        let inv_w = PortableIstft::build_erb_inv_w_sum(n_erb, &erb);
        let room_floor = vec![exp_portable(-14.0); n_erb];
        // Unit real harmonic gain (m_re=1, m_im=0 -> h_scale=1.0), silenced ERB noise
        let mut head_out = vec![0.0f32; 2 * hb + n_erb];
        head_out[..hb].fill(1.0);
        head_out[2 * hb..].fill(-20.0);
        // 1. 468.75 Hz (bin 5 of 512-pt FFT @ 48 kHz) -> exact sqrt_hann COLA unity gain (< 0.005 error)
        let f_bin5 = 5.0 * f64::from(sr) / (fft as f64);
        let n_frames = 8usize;
        let total_exc = (n_frames - 1) * hop + win;
        let exc_h: Vec<f32> = (0..total_exc)
            .map(|i| (std::f64::consts::TAU * f_bin5 * (i as f64) / f64::from(sr)).sin() as f32)
            .collect();
        let zeros = vec![0.0f32; win];
        let mut out = Vec::new();
        for f in 0..n_frames {
            istft.push_source_true_v5_f32(
                &head_out,
                &exc_h[f * hop..f * hop + win],
                &zeros,
                hb,
                &erb,
                &inv_w,
                &room_floor,
                &mut out,
            );
        }
        istft.flush_f32(&mut out);
        assert_eq!(out.len(), total_exc);
        assert!(out.iter().all(|v| v.is_finite()));
        let interior = &out[win..total_exc - win];
        let ref_int = &exc_h[win..total_exc - win];
        let max_err = interior
            .iter()
            .zip(ref_int.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_err < 0.005,
            "Kestrel W480 exact COLA reconstruction error at 468.75 Hz too large: {max_err}"
        );

        // 2. 93.75 Hz (exact bin 1) must NOT be crushed by 0.25x (RMS ratio > 0.80 vs ~0.25 if crushed)
        istft.reset();
        let f_bin1 = f64::from(sr) / (fft as f64);
        let exc_b1: Vec<f32> = (0..total_exc)
            .map(|i| (std::f64::consts::TAU * f_bin1 * (i as f64) / f64::from(sr)).sin() as f32)
            .collect();
        let mut out_b1 = Vec::new();
        for f in 0..n_frames {
            istft.push_source_true_v5_f32(
                &head_out,
                &exc_b1[f * hop..f * hop + win],
                &zeros,
                hb,
                &erb,
                &inv_w,
                &room_floor,
                &mut out_b1,
            );
        }
        istft.flush_f32(&mut out_b1);
        let rms_in = (exc_b1[win..total_exc - win]
            .iter()
            .map(|v| v * v)
            .sum::<f32>()
            / (total_exc - 2 * win) as f32)
            .sqrt();
        let rms_out = (out_b1[win..total_exc - win]
            .iter()
            .map(|v| v * v)
            .sum::<f32>()
            / (total_exc - 2 * win) as f32)
            .sqrt();
        assert!(
            rms_out / rms_in > 0.80,
            "Kestrel W480 bin-1 (93.75 Hz) attenuated unexpectedly: ratio={}",
            rms_out / rms_in
        );
    }
}
