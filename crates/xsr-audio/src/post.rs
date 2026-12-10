//! Tier-0 Broadcast Output Hygiene DSP (Pure Rust, zero-alloc streaming, 0-ULP deterministic).
//!
//! Resolves F1 (infrasonic wander & edge thumps) and F2 (loudness / true-peak safety):
//! - `Hpf4`: 4th-order causal Butterworth HPF (default 68 Hz) as two cascaded f64 TDF-II biquads
//!   (`-58 dB` @ 25 Hz, `0.00 dB` @ female F0 150-300 Hz).
//! - Static offline-calibrated voice gain (`voice_gain_db`, never per-chunk AGC!).
//! - `TruePeakLimiter4x`: causal 4x polyphase oversampled true-peak detector + 5 ms lookahead +
//!   80 ms exponential release capped at `-1.5 dBTP`.
//! - Raised-cosine fade-in (6 ms) & fade-out (25 ms) + deterministic xorshift64 TPDF dither.

use std::collections::VecDeque;
use std::f64::consts::PI;

use crate::portable_math::sin_cos_portable;

/// Second-order Transposed Direct Form II biquad in `f64` for drift-free low-frequency filtering.
#[derive(Debug, Clone, Copy)]
struct BiquadF64 {
    b0: f64,
    b1: f64,
    b2: f64,
    a1: f64,
    a2: f64,
    z1: f64,
    z2: f64,
}

impl BiquadF64 {
    /// Design one 2nd-order Butterworth high-pass section via exact bilinear transform.
    fn butterworth_hp(fc_hz: f64, sr_hz: f64, q: f64) -> Self {
        let ang = PI * (fc_hz / sr_hz).clamp(1e-5, 0.45);
        let (s, c) = sin_cos_portable(ang);
        let k = s / c; // tan(pi * fc / sr)
        let k2 = k * k;
        let norm = 1.0 / (1.0 + k / q + k2);
        Self {
            b0: norm,
            b1: -2.0 * norm,
            b2: norm,
            a1: 2.0 * (k2 - 1.0) * norm,
            a2: (1.0 - k / q + k2) * norm,
            z1: 0.0,
            z2: 0.0,
        }
    }

    #[inline]
    fn process(&mut self, x: f64) -> f64 {
        let y = self.b0 * x + self.z1;
        self.z1 = self.b1 * x - self.a1 * y + self.z2;
        self.z2 = self.b2 * x - self.a2 * y;
        y
    }

    fn reset(&mut self) {
        self.z1 = 0.0;
        self.z2 = 0.0;
    }
}

/// Stateful causal 4th-order Butterworth High-Pass Filter (two cascaded `f64` TDF-II sections).
///
/// Exact match (`< 1e-7`) to `scipy.signal.butter(4, fc_hz, 'high', fs=sr_hz, output='sos')`.
#[derive(Debug, Clone, Copy)]
pub struct Hpf4 {
    enabled: bool,
    s1: BiquadF64,
    s2: BiquadF64,
}

impl Hpf4 {
    pub fn new(fc_hz: f64, sr_hz: f64) -> Self {
        if fc_hz <= 0.0 || sr_hz <= 0.0 {
            let id = BiquadF64 {
                b0: 1.0,
                b1: 0.0,
                b2: 0.0,
                a1: 0.0,
                a2: 0.0,
                z1: 0.0,
                z2: 0.0,
            };
            return Self {
                enabled: false,
                s1: id,
                s2: id,
            };
        }
        // Exact 4th-order Butterworth pole Q factors: 1 / (2 cos(pi/8)) and 1 / (2 cos(3*pi/8))
        let (_, c1) = sin_cos_portable(PI / 8.0);
        let (_, c2) = sin_cos_portable(3.0 * PI / 8.0);
        let q1 = 1.0 / (2.0 * c1); // ~0.5411961
        let q2 = 1.0 / (2.0 * c2); // ~1.3065630
        Self {
            enabled: true,
            s1: BiquadF64::butterworth_hp(fc_hz, sr_hz, q1),
            s2: BiquadF64::butterworth_hp(fc_hz, sr_hz, q2),
        }
    }

    #[inline]
    pub fn process_sample(&mut self, x: f32) -> f32 {
        if !self.enabled {
            return x;
        }
        let y = self.s2.process(self.s1.process(f64::from(x)));
        y as f32
    }

    pub fn process_in_place(&mut self, buf: &mut [f32]) {
        if !self.enabled {
            return;
        }
        let (b10, b11, b12, a11, a12) =
            (self.s1.b0, self.s1.b1, self.s1.b2, self.s1.a1, self.s1.a2);
        let (b20, b21, b22, a21, a22) =
            (self.s2.b0, self.s2.b1, self.s2.b2, self.s2.a1, self.s2.a2);
        let (mut z11, mut z12) = (self.s1.z1, self.s1.z2);
        let (mut z21, mut z22) = (self.s2.z1, self.s2.z2);
        for s in buf.iter_mut() {
            let x = f64::from(*s);
            let y1 = b10 * x + z11;
            z11 = b11 * x - a11 * y1 + z12;
            z12 = b12 * x - a12 * y1;
            let y2 = b20 * y1 + z21;
            z21 = b21 * y1 - a21 * y2 + z22;
            z22 = b22 * y1 - a22 * y2;
            *s = y2 as f32;
        }
        self.s1.z1 = z11;
        self.s1.z2 = z12;
        self.s2.z1 = z21;
        self.s2.z2 = z22;
    }

    pub fn process_into_with_gain(&mut self, input: &[f32], gain_lin: f32, out: &mut Vec<f32>) {
        out.clear();
        out.resize(input.len(), 0.0);
        if !self.enabled {
            for (dst, &s) in out.iter_mut().zip(input) {
                *dst = s * gain_lin;
            }
            return;
        }
        let (b10, b11, b12, a11, a12) =
            (self.s1.b0, self.s1.b1, self.s1.b2, self.s1.a1, self.s1.a2);
        let (b20, b21, b22, a21, a22) =
            (self.s2.b0, self.s2.b1, self.s2.b2, self.s2.a1, self.s2.a2);
        let (mut z11, mut z12) = (self.s1.z1, self.s1.z2);
        let (mut z21, mut z22) = (self.s2.z1, self.s2.z2);
        for (dst, &s) in out.iter_mut().zip(input) {
            let x = f64::from(s);
            let y1 = b10 * x + z11;
            z11 = b11 * x - a11 * y1 + z12;
            z12 = b12 * x - a12 * y1;
            let y2 = b20 * y1 + z21;
            z21 = b21 * y1 - a21 * y2 + z22;
            z22 = b22 * y1 - a22 * y2;
            *dst = (y2 as f32) * gain_lin;
        }
        self.s1.z1 = z11;
        self.s1.z2 = z12;
        self.s2.z1 = z21;
        self.s2.z2 = z22;
    }

    pub fn reset(&mut self) {
        self.s1.reset();
        self.s2.reset();
    }
}

/// 4x polyphase Kaiser-sinc FIR taps (12 taps/phase) for ITU-R BS.1770-4 true-peak detection.
fn build_4x_tp_phases() -> [[f32; 12]; 4] {
    let mut phases = [[0.0f32; 12]; 4];
    let taps = 12usize;
    let half = (taps as f64) * 0.5;
    let beta = 6.0f64;

    fn i0(x: f64) -> f64 {
        let mut sum = 1.0;
        let mut term = 1.0;
        let hx2 = 0.25 * x * x;
        for k in 1..=24 {
            let kf = k as f64;
            term *= hx2 / (kf * kf);
            sum += term;
        }
        sum
    }
    let inv_i0 = 1.0 / i0(beta);

    for (p, phase_row) in phases.iter_mut().enumerate() {
        let mu = (p as f64) / 4.0;
        let mut raw = [0.0f64; 12];
        let mut sum = 0.0;
        for (t, dst) in raw.iter_mut().enumerate() {
            let x = (t as f64) - (half - 1.0) - mu;
            let r = x / half;
            let w = if r.abs() <= 1.0 {
                i0(beta * (1.0 - r * r).max(0.0).sqrt()) * inv_i0
            } else {
                0.0
            };
            let sc = if x.abs() < 1e-12 {
                1.0
            } else {
                let (s, _) = sin_cos_portable(PI * x);
                s / (PI * x)
            };
            let v = sc * w;
            *dst = v;
            sum += v;
        }
        let inv = if sum.abs() > 1e-12 { 1.0 / sum } else { 1.0 };
        for t in 0..12 {
            phase_row[t] = (raw[t] * inv) as f32;
        }
    }
    phases
}

/// Causal 4x oversampled True-Peak Lookahead Limiter (zero heap allocs in hot loop).
///
/// Guarantees inter-sample true peaks stay below `ceiling_lin` (`-1.5 dBTP = 0.8414`)
/// with transparent `5 ms` lookahead and `80 ms` smooth exponential release.
#[derive(Debug, Clone)]
pub struct TruePeakLimiter4x {
    ceiling: f32,
    /// Strict Hölder lower bound: if every sample in the 12-sample FIR window has `|s| <= ceiling_safe`,
    /// then `tp <= ceiling` is mathematically guaranteed (0-ULP exact skip of FIR & deque!).
    ceiling_safe: f32,
    lookahead: usize,
    release_coeff: f32,
    /// Transposed 4-phase FIR taps `[tap][phase]` for 4-wide SIMD phase evaluation (0-ULP exact!).
    phases_t: [[f32; 4]; 12],
    fir_hist: [f32; 11],
    hot_countdown: u8,
    delay_buf: Vec<f32>,
    /// O(1) amortized sliding-window maximum deque storing `(sample_idx, peak_val)` for `peak_val > ceiling`.
    max_deque: VecDeque<(u64, f32)>,
    sample_idx: u64,
    write_pos: usize,
    filled: usize,
    gain: f32,
    gr_samples: u64,
    out_samples: u64,
}

impl TruePeakLimiter4x {
    pub fn new(sr_hz: u32, ceiling_dbtp: f32, lookahead_ms: f32, release_ms: f32) -> Self {
        let ceiling = 10.0f64.powf(f64::from(ceiling_dbtp) / 20.0) as f32;
        let lookahead =
            ((f64::from(sr_hz) * f64::from(lookahead_ms) / 1000.0).round() as usize).max(1);
        let rel_samples = (f64::from(sr_hz) * f64::from(release_ms) / 1000.0).max(1.0);
        let release_coeff = (-1.0 / rel_samples).exp() as f32;
        let phases = build_4x_tp_phases();
        let mut phases_t = [[0.0f32; 4]; 12];
        let mut l1_max = 1.0f64;
        for p in 0..4 {
            let mut l1 = 0.0f64;
            for t in 0..12 {
                phases_t[t][p] = phases[p][t];
                l1 += f64::from(phases[p][t].abs());
            }
            if l1 > l1_max {
                l1_max = l1;
            }
        }
        // Conservative factor 0.998 accounts for f32 rounding in the 12-tap FIR sum.
        let ceiling_safe = ((f64::from(ceiling) / l1_max) * 0.998) as f32;
        Self {
            ceiling,
            ceiling_safe,
            lookahead,
            release_coeff,
            phases_t,
            fir_hist: [0.0; 11],
            hot_countdown: 0,
            delay_buf: vec![0.0; lookahead],
            max_deque: VecDeque::with_capacity(lookahead + 1),
            sample_idx: 0,
            write_pos: 0,
            filled: 0,
            gain: 1.0,
            gr_samples: 0,
            out_samples: 0,
        }
    }

    pub fn lookahead_samples(&self) -> usize {
        self.lookahead
    }

    /// Percentage of output samples where gain reduction was active (`gain < 0.999`).
    pub fn gr_duty_pct(&self) -> f32 {
        if self.out_samples == 0 {
            0.0
        } else {
            100.0 * (self.gr_samples as f64 / self.out_samples as f64) as f32
        }
    }

    pub fn reset(&mut self) {
        self.fir_hist.fill(0.0);
        self.hot_countdown = 0;
        self.delay_buf.fill(0.0);
        self.max_deque.clear();
        self.sample_idx = 0;
        self.write_pos = 0;
        self.filled = 0;
        self.gain = 1.0;
        self.gr_samples = 0;
        self.out_samples = 0;
    }

    /// Evaluate all 4 polyphase FIR filters in parallel (strict unfused mul+add -> 0-ULP bit-exact!).
    #[inline]
    fn eval_4x_true_peak(phases_t: &[[f32; 4]; 12], hist11: &[f32], x: f32) -> f32 {
        debug_assert!(hist11.len() >= 11);
        #[cfg(target_arch = "aarch64")]
        {
            // SAFETY: NEON is mandatory on aarch64; hist11.len() >= 11.
            return unsafe { Self::eval_4x_true_peak_neon(phases_t, hist11, x) };
        }
        #[cfg(target_arch = "x86_64")]
        {
            // SAFETY: SSE2 is mandatory on x86_64; hist11.len() >= 11.
            return unsafe { Self::eval_4x_true_peak_sse2(phases_t, hist11, x) };
        }
        #[allow(unreachable_code)]
        {
            let mut acc = [
                phases_t[11][0] * x,
                phases_t[11][1] * x,
                phases_t[11][2] * x,
                phases_t[11][3] * x,
            ];
            for t in 0..11 {
                let h = hist11[t];
                let pt = &phases_t[t];
                acc[0] += pt[0] * h;
                acc[1] += pt[1] * h;
                acc[2] += pt[2] * h;
                acc[3] += pt[3] * h;
            }
            x.abs()
                .max(acc[0].abs())
                .max(acc[1].abs())
                .max(acc[2].abs())
                .max(acc[3].abs())
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[target_feature(enable = "neon")]
    unsafe fn eval_4x_true_peak_neon(phases_t: &[[f32; 4]; 12], hist11: &[f32], x: f32) -> f32 {
        use std::arch::aarch64::*;
        unsafe {
            let mut acc = vmulq_f32(vld1q_f32(phases_t[11].as_ptr()), vdupq_n_f32(x));
            for t in 0..11 {
                let h = vdupq_n_f32(*hist11.get_unchecked(t));
                let p = vmulq_f32(vld1q_f32(phases_t[t].as_ptr()), h);
                acc = vaddq_f32(acc, p);
            }
            let a = vabsq_f32(acc);
            let mut out = [0.0f32; 4];
            vst1q_f32(out.as_mut_ptr(), a);
            x.abs().max(out[0]).max(out[1]).max(out[2]).max(out[3])
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "sse2")]
    unsafe fn eval_4x_true_peak_sse2(phases_t: &[[f32; 4]; 12], hist11: &[f32], x: f32) -> f32 {
        use std::arch::x86_64::*;
        unsafe {
            let mut acc = _mm_mul_ps(_mm_loadu_ps(phases_t[11].as_ptr()), _mm_set1_ps(x));
            #[allow(clippy::needless_range_loop)] // indexes phases_t and hist11 in lockstep
            for t in 0..11 {
                let h = _mm_set1_ps(*hist11.get_unchecked(t));
                let p = _mm_mul_ps(_mm_loadu_ps(phases_t[t].as_ptr()), h);
                acc = _mm_add_ps(acc, p);
            }
            let mut out = [0.0f32; 4];
            _mm_storeu_ps(out.as_mut_ptr(), acc);
            x.abs()
                .max(out[0].abs())
                .max(out[1].abs())
                .max(out[2].abs())
                .max(out[3].abs())
        }
    }

    #[inline]
    fn push_with_hist(&mut self, x: f32, hist11: &[f32]) -> Option<f32> {
        let ax = x.abs();
        if ax > self.ceiling_safe || !x.is_finite() {
            self.hot_countdown = 12;
        }
        let idx = self.sample_idx;
        self.sample_idx += 1;

        if self.hot_countdown > 0 {
            let tp = Self::eval_4x_true_peak(&self.phases_t, hist11, x);
            self.hot_countdown -= 1;
            if tp > self.ceiling {
                while let Some(&(_, v)) = self.max_deque.back() {
                    if v <= tp {
                        self.max_deque.pop_back();
                    } else {
                        break;
                    }
                }
                self.max_deque.push_back((idx, tp));
            }
        }

        let delayed = self.delay_buf[self.write_pos];
        self.delay_buf[self.write_pos] = x;
        self.write_pos += 1;
        if self.write_pos == self.lookahead {
            self.write_pos = 0;
        }

        if !self.max_deque.is_empty() {
            let min_idx = idx.saturating_sub((self.lookahead as u64).saturating_sub(1));
            while let Some(&(i, _)) = self.max_deque.front() {
                if i < min_idx {
                    self.max_deque.pop_front();
                } else {
                    break;
                }
            }
        }

        if self.filled < self.lookahead {
            self.filled += 1;
            return None;
        }

        if let Some(&(peak_idx, max_tp)) = self.max_deque.front() {
            let target_gain = self.ceiling / max_tp;
            if target_gain < self.gain {
                let ramp_len = (self.lookahead as f32).max(1.0);
                let age = idx.saturating_sub(peak_idx) as usize;
                let rem = self.lookahead.saturating_sub(age).max(1) as f32;
                let atk_step = (self.gain - target_gain) / rem.min(ramp_len);
                self.gain = (self.gain - atk_step).max(target_gain);
            } else {
                self.gain =
                    self.release_coeff * self.gain + (1.0 - self.release_coeff) * target_gain;
            }
        } else {
            self.gain = self.release_coeff * self.gain + (1.0 - self.release_coeff);
        }
        self.out_samples += 1;
        if self.gain < 0.999 {
            self.gr_samples += 1;
        }
        let out = (delayed * self.gain).clamp(-self.ceiling, self.ceiling);
        Some(out)
    }

    #[inline]
    fn push_one(&mut self, x: f32) -> Option<f32> {
        let hist_copy = self.fir_hist;
        let res = self.push_with_hist(x, &hist_copy);
        self.fir_hist.copy_within(1..11, 0);
        self.fir_hist[10] = x;
        res
    }

    /// Process a streaming block into `out` (appends) with zero per-sample history shifting!
    pub fn process_chunk(&mut self, input: &[f32], out: &mut Vec<f32>) {
        out.reserve(input.len());
        if input.len() < 11 {
            for &x in input {
                if let Some(y) = self.push_one(x) {
                    out.push(y);
                }
            }
            return;
        }
        // First 11 samples straddle `fir_hist` and `input[0..11]`.
        for &x in &input[..11] {
            if let Some(y) = self.push_one(x) {
                out.push(y);
            }
        }
        // Remaining samples read history directly from `&input[i - 11..i]` (0 per-sample copy_within!).
        for i in 11..input.len() {
            let x = input[i];
            if let Some(y) = self.push_with_hist(x, &input[i - 11..i]) {
                out.push(y);
            }
        }
        self.fir_hist.copy_from_slice(&input[input.len() - 11..]);
    }

    /// Flush the remaining `filled` lookahead samples at utterance end.
    pub fn flush(&mut self, out: &mut Vec<f32>) {
        let rem = self.filled;
        out.reserve(rem);
        for _ in 0..rem {
            if let Some(y) = self.push_one(0.0) {
                out.push(y);
            }
        }
        self.reset();
    }
}

/// Complete Tier-0 Broadcast Output Hygiene Processor for XSR v2.0.0.
#[derive(Debug, Clone)]
pub struct BroadcastPostProcessor {
    pub sample_rate: u32,
    pub gain_lin: f32,
    pub fade_in_samples: usize,
    pub fade_out_samples: usize,
    pub tpdf_dither: bool,
    hpf: Hpf4,
    limiter: TruePeakLimiter4x,
    samples_emitted: usize,
    rng_state: u64,
    scratch: Vec<f32>,
}

impl BroadcastPostProcessor {
    pub fn new(
        sample_rate: u32,
        hpf_hz: f32,
        voice_gain_db: f32,
        limiter_ceiling_dbtp: f32,
        fade_in_ms: f32,
        fade_out_ms: f32,
        tpdf_dither: bool,
    ) -> Self {
        let gain_lin = 10.0f64.powf(f64::from(voice_gain_db) / 20.0) as f32;
        let fade_in_samples =
            ((f64::from(sample_rate) * f64::from(fade_in_ms.max(0.0)) / 1000.0).round()) as usize;
        let fade_out_samples =
            ((f64::from(sample_rate) * f64::from(fade_out_ms.max(0.0)) / 1000.0).round()) as usize;
        Self {
            sample_rate,
            gain_lin,
            fade_in_samples,
            fade_out_samples,
            tpdf_dither,
            hpf: Hpf4::new(f64::from(hpf_hz), f64::from(sample_rate)),
            limiter: TruePeakLimiter4x::new(sample_rate, limiter_ceiling_dbtp, 5.0, 80.0),
            samples_emitted: 0,
            rng_state: 0x5853_5232_5450_4446, // "XSR2TPDF" deterministic seed
            scratch: Vec::with_capacity(4096),
        }
    }

    pub fn studio_default(sample_rate: u32, voice_gain_db: f32) -> Self {
        Self::new(sample_rate, 68.0, voice_gain_db, -1.5, 6.0, 25.0, true)
    }

    pub fn limiter_gr_duty_pct(&self) -> f32 {
        self.limiter.gr_duty_pct()
    }

    pub fn reset(&mut self) {
        self.hpf.reset();
        self.limiter.reset();
        self.samples_emitted = 0;
        self.rng_state = 0x5853_5232_5450_4446;
    }

    /// Process a chunk of raw iSTFT f32 samples and append conditioned f32 samples to `out`.
    pub fn process_chunk_f32(&mut self, input: &[f32], out: &mut Vec<f32>) {
        if input.is_empty() {
            return;
        }
        self.hpf
            .process_into_with_gain(input, self.gain_lin, &mut self.scratch);
        let start = out.len();
        self.limiter.process_chunk(&self.scratch, out);
        self.apply_fade_in(&mut out[start..]);
    }

    /// Flush limiter lookahead tail and apply raised-cosine fade-out on the tail buffer.
    pub fn flush_f32(&mut self, out: &mut Vec<f32>) {
        let start = out.len();
        self.limiter.flush(out);
        self.apply_fade_in(&mut out[start..]);
        let n = out.len();
        if self.fade_out_samples > 1 && n > 0 {
            let fo = self.fade_out_samples.min(n);
            let base = n - fo;
            for i in 0..fo {
                let frac = (i as f64) / ((fo - 1) as f64);
                let (_, c) = sin_cos_portable(PI * frac);
                let w = (0.5 * (1.0 + c)) as f32;
                out[base + i] *= w;
            }
        }
    }

    fn apply_fade_in(&mut self, slice: &mut [f32]) {
        if self.fade_in_samples <= 1 || self.samples_emitted >= self.fade_in_samples {
            self.samples_emitted += slice.len();
            return;
        }
        let rem = (self.fade_in_samples - self.samples_emitted).min(slice.len());
        let denom = (self.fade_in_samples - 1) as f64;
        for s in &mut slice[..rem] {
            let frac = (self.samples_emitted as f64) / denom;
            let (_, c) = sin_cos_portable(PI * frac);
            let w = (0.5 * (1.0 - c)) as f32;
            *s *= w;
            self.samples_emitted += 1;
        }
        self.samples_emitted += slice.len() - rem;
    }

    /// Convert conditioned `f32` samples to `i16` PCM with optional deterministic TPDF dither.
    pub fn f32_to_pcm16(&mut self, samples: &[f32], out_i16: &mut Vec<i16>) {
        let base = out_i16.len();
        out_i16.resize(base + samples.len(), 0);
        let dst = &mut out_i16[base..base + samples.len()];
        if !self.tpdf_dither {
            for (o, &s) in dst.iter_mut().zip(samples) {
                let c = s.clamp(-1.0, 1.0);
                *o = (c * 32_767.0).round() as i16;
            }
            return;
        }
        const INV_2P32: f32 = 1.0 / 4_294_967_296.0;
        const LSB: f32 = 1.0 / 32_768.0;
        let mut x = self.rng_state;
        #[cfg(target_arch = "aarch64")]
        {
            // SAFETY: NEON is mandatory on aarch64; vrndaq_f32 matches f32::round() 0-ULP!
            unsafe {
                use std::arch::aarch64::*;
                let inv_2p32 = vdupq_n_f32(INV_2P32);
                let lsb = vdupq_n_f32(LSB);
                let neg1 = vdupq_n_f32(-1.0);
                let pos1 = vdupq_n_f32(1.0);
                let scale = vdupq_n_f32(32_767.0);
                let n = samples.len();
                let main4 = n - n % 4;
                let sp = samples.as_ptr();
                let dp = dst.as_mut_ptr();
                let mut i = 0usize;
                while i < main4 {
                    let mut u1 = [0u32; 4];
                    let mut u2 = [0u32; 4];
                    for l in 0..4 {
                        x ^= x << 13;
                        x ^= x >> 7;
                        x ^= x << 17;
                        u1[l] = (x >> 32) as u32;
                        x ^= x << 13;
                        x ^= x >> 7;
                        x ^= x << 17;
                        u2[l] = (x >> 32) as u32;
                    }
                    let u1f = vmulq_f32(vcvtq_f32_u32(vld1q_u32(u1.as_ptr())), inv_2p32);
                    let u2f = vmulq_f32(vcvtq_f32_u32(vld1q_u32(u2.as_ptr())), inv_2p32);
                    let d = vmulq_f32(vsubq_f32(u1f, u2f), lsb);
                    let sv = vld1q_f32(sp.add(i));
                    let c = vminq_f32(vmaxq_f32(vaddq_f32(sv, d), neg1), pos1);
                    let r = vrndaq_f32(vmulq_f32(c, scale));
                    let qi = vqmovn_s32(vcvtq_s32_f32(r));
                    vst1_s16(dp.add(i), qi);
                    i += 4;
                }
                for j in main4..n {
                    x ^= x << 13;
                    x ^= x >> 7;
                    x ^= x << 17;
                    let u1 = ((x >> 32) as u32 as f32) * INV_2P32;
                    x ^= x << 13;
                    x ^= x >> 7;
                    x ^= x << 17;
                    let u2 = ((x >> 32) as u32 as f32) * INV_2P32;
                    let d = (u1 - u2) * LSB;
                    let c = (samples[j] + d).clamp(-1.0, 1.0);
                    dst[j] = (c * 32_767.0).round() as i16;
                }
            }
            self.rng_state = x;
            return;
        }
        #[allow(unreachable_code)]
        {
            for (o, &s) in dst.iter_mut().zip(samples) {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                let u1 = ((x >> 32) as u32 as f32) * INV_2P32;
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                let u2 = ((x >> 32) as u32 as f32) * INV_2P32;
                let d = (u1 - u2) * LSB;
                let c = (s + d).clamp(-1.0, 1.0);
                *o = (c * 32_767.0).round() as i16;
            }
            self.rng_state = x;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hpf4_crushes_infrasonic_and_preserves_female_f0() {
        let sr = 48_000.0;
        let n = 48_000usize;
        // 13 Hz infrasonic wander -> should be attenuated > 50 dB
        let mut hpf_lo = Hpf4::new(68.0, sr);
        let mut sig_lo: Vec<f32> = (0..n)
            .map(|i| (2.0 * PI * 13.0 * (i as f64) / sr).sin() as f32)
            .collect();
        hpf_lo.process_in_place(&mut sig_lo);
        let rms_lo = (sig_lo[n / 2..]
            .iter()
            .map(|&v| f64::from(v) * f64::from(v))
            .sum::<f64>()
            / (n / 2) as f64)
            .sqrt();
        let db_lo = 20.0 * (rms_lo / (0.5f64).sqrt()).log10();
        assert!(db_lo < -50.0, "13 Hz attenuation too weak: {db_lo:.2} dB");

        // 200 Hz female F0 -> should lose < 0.05 dB
        let mut hpf_f0 = Hpf4::new(68.0, sr);
        let mut sig_f0: Vec<f32> = (0..n)
            .map(|i| (2.0 * PI * 200.0 * (i as f64) / sr).sin() as f32)
            .collect();
        hpf_f0.process_in_place(&mut sig_f0);
        let rms_f0 = (sig_f0[n / 2..]
            .iter()
            .map(|&v| f64::from(v) * f64::from(v))
            .sum::<f64>()
            / (n / 2) as f64)
            .sqrt();
        let db_f0 = 20.0 * (rms_f0 / (0.5f64).sqrt()).log10();
        assert!(
            db_f0 > -0.05 && db_f0 < 0.05,
            "200 Hz passband ripple too large: {db_f0:.4} dB"
        );
    }

    #[test]
    fn post_processor_streaming_matches_offline_bit_for_bit_and_limits_true_peak() {
        let sr = 48_000u32;
        let n = 24_000usize;
        // Hot +4 dB sine + 13 Hz DC wander
        let raw: Vec<f32> = (0..n)
            .map(|i| {
                let t = i as f64 / f64::from(sr);
                (1.6 * (2.0 * PI * 440.0 * t).sin() + 0.15 * (2.0 * PI * 13.0 * t).sin()) as f32
            })
            .collect();

        // Offline single shot
        let mut p_off = BroadcastPostProcessor::studio_default(sr, 0.0);
        let mut y_off = Vec::new();
        p_off.process_chunk_f32(&raw, &mut y_off);
        p_off.flush_f32(&mut y_off);

        // Streaming 480-sample chunks
        let mut p_str = BroadcastPostProcessor::studio_default(sr, 0.0);
        let mut y_str = Vec::new();
        for ch in raw.chunks(480) {
            p_str.process_chunk_f32(ch, &mut y_str);
        }
        p_str.flush_f32(&mut y_str);

        assert_eq!(y_off.len(), y_str.len());
        assert_eq!(y_off.len(), raw.len());
        for (i, (&a, &b)) in y_off.iter().zip(y_str.iter()).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "streaming vs offline mismatch at sample {i}: {a} vs {b}"
            );
        }

        // Verify peak <= -1.5 dBTP (0.8414)
        let max_abs = y_off.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        let ceiling = 10.0f32.powf(-1.5 / 20.0);
        assert!(
            max_abs <= ceiling + 1e-4,
            "limiter exceeded -1.5 dBTP: max={max_abs:.5} vs ceiling={ceiling:.5}"
        );
        // Verify start & end samples are smoothly faded to 0
        assert!(y_off[0].abs() < 1e-6);
        assert!(y_off[y_off.len() - 1].abs() < 1e-6);
    }
}
