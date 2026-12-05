//! Low-latency streaming native-rate PCM16 audio playback & real-time waveform/VU telemetry.
//!
//! - On macOS (`aarch64-apple-darwin` / `x86_64-apple-darwin`): native CoreAudio output via `cpal`
//!   fed from a lock-free `rtrb` ring buffer (resampling to the native hardware rate).
//! - On Linux: streams raw native-rate S16LE PCM to `pw-cat`, `paplay`, or `aplay` if available, with
//!   automatic paced software visualization fallback in headless/SSH sessions (`--no-audio`).

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

#[cfg(target_os = "macos")]
use xsr_audio::{OutputConditioner, PolyphaseSincResampler};

pub const WAVEFORM_BINS: usize = 72;

#[derive(Debug, Clone)]
pub struct AudioTelemetry {
    pub rms_dbfs: f32,
    pub peak_dbfs: f32,
    pub playing: bool,
    pub played_s: f64,
    pub backend: String,
    pub waveform: Vec<f32>,
}

struct SharedAudioState {
    sample_rate: u32,
    rms_bits: AtomicU32,
    peak_bits: AtomicU32,
    playing: AtomicBool,
    /// Monotonic generation counter bumped on every `stop()`. Eliminates stop/push race!
    gen_id: AtomicU64,
    samples_played: AtomicU64,
    waveform: Mutex<VecDeque<f32>>,
}

impl SharedAudioState {
    fn new(sample_rate: u32) -> Self {
        let mut wf = VecDeque::with_capacity(WAVEFORM_BINS);
        for _ in 0..WAVEFORM_BINS {
            wf.push_back(0.0);
        }
        Self {
            sample_rate,
            rms_bits: AtomicU32::new((-80.0f32).to_bits()),
            peak_bits: AtomicU32::new((-80.0f32).to_bits()),
            playing: AtomicBool::new(false),
            gen_id: AtomicU64::new(1),
            samples_played: AtomicU64::new(0),
            waveform: Mutex::new(wf),
        }
    }

    #[inline]
    fn current_gen(&self) -> u64 {
        self.gen_id.load(Ordering::Acquire)
    }

    #[inline]
    fn is_stale(&self, gen: u64) -> bool {
        self.gen_id.load(Ordering::Acquire) != gen
    }

    fn record_block(&self, pcm: &[i16], count_samples: bool) {
        if pcm.is_empty() {
            return;
        }
        let mut sum_sq = 0.0f64;
        let mut peak = 0.0f32;
        for &s in pcm {
            let v = f32::from(s) / 32768.0;
            let av = v.abs();
            if av > peak {
                peak = av;
            }
            sum_sq += f64::from(v) * f64::from(v);
        }
        let rms = (sum_sq / pcm.len() as f64).sqrt() as f32;
        let rms_db = 20.0 * rms.max(1e-4).log10();
        let peak_db = 20.0 * peak.max(1e-4).log10();
        self.rms_bits.store(rms_db.to_bits(), Ordering::Relaxed);
        let prev_peak = f32::from_bits(self.peak_bits.load(Ordering::Relaxed));
        let decayed = (prev_peak - 0.8).max(peak_db);
        self.peak_bits.store(decayed.to_bits(), Ordering::Relaxed);
        if count_samples {
            self.samples_played
                .fetch_add(pcm.len() as u64, Ordering::Relaxed);
        }

        if let Ok(mut wf) = self.waveform.lock() {
            // Append downsampled peak envelopes (one bin per ~20 ms).
            for chunk in pcm.chunks(self.sample_rate as usize / 50) {
                let mut mx = 0.0f32;
                for &s in chunk {
                    mx = mx.max((f32::from(s) / 32768.0).abs());
                }
                if wf.len() >= WAVEFORM_BINS {
                    wf.pop_front();
                }
                wf.push_back(mx.clamp(0.0, 1.0));
            }
        }
    }

    fn decay_idle(&self) {
        let rms = f32::from_bits(self.rms_bits.load(Ordering::Relaxed));
        let peak = f32::from_bits(self.peak_bits.load(Ordering::Relaxed));
        self.rms_bits
            .store((rms - 4.0).max(-80.0).to_bits(), Ordering::Relaxed);
        self.peak_bits
            .store((peak - 2.0).max(-80.0).to_bits(), Ordering::Relaxed);
    }
}

#[derive(Clone)]
pub struct AudioSink {
    backend_name: String,
    state: Arc<SharedAudioState>,
    tx: std::sync::mpsc::Sender<AudioCmd>,
}

enum AudioCmd {
    Push { gen: u64, pcm: Vec<i16> },
    Clear,
    Shutdown,
}

/// Stateful 4-tap Catmull-Rom cubic resampler carrying history and exact integer-ratio phase
/// across streaming chunks (0 floating-point drift, 0 chunk-boundary clicks at 16 -> 48 kHz).
#[allow(dead_code)]
#[derive(Debug, Clone)]
pub struct CubicResampler {
    in_rate: u64,
    out_rate: u64,
    phase_num: u64,
    hist: [f32; 3],
    primed: bool,
}

#[allow(dead_code)]
impl CubicResampler {
    pub fn new(in_rate: u32, out_rate: u32) -> Self {
        Self {
            in_rate: u64::from(in_rate.max(1)),
            out_rate: u64::from(out_rate.max(1)),
            phase_num: 0,
            hist: [0.0; 3],
            primed: false,
        }
    }

    pub fn reset(&mut self) {
        self.phase_num = 0;
        self.hist = [0.0; 3];
        self.primed = false;
    }

    pub fn resample_chunk(&mut self, pcm: &[i16], out: &mut Vec<f32>) {
        out.clear();
        if pcm.is_empty() {
            return;
        }
        let n = pcm.len();
        let inv_scale = 1.0 / 32768.0f32;
        if !self.primed {
            let s0 = f32::from(pcm[0]) * inv_scale;
            self.hist = [s0, s0, s0];
            self.primed = true;
        }
        // Evaluate Catmull-Rom strictly over known samples (1-sample = 0.0625 ms causal delay)
        // so chunked streaming output is BIT-IDENTICAL to full-utterance resampling!
        let sample_at = |idx: isize| -> f32 {
            if idx < 0 {
                let hi = (idx + 3).clamp(0, 2) as usize;
                self.hist[hi]
            } else {
                let ui = (idx as usize).min(n - 1);
                f32::from(pcm[ui]) * inv_scale
            }
        };
        let limit = (n as u64) * self.out_rate;
        let inv_out = 1.0 / (self.out_rate as f32);
        while self.phase_num < limit {
            let i = (self.phase_num / self.out_rate) as isize;
            let t = (self.phase_num % self.out_rate) as f32 * inv_out;
            // Anchor p1 at (i - 2), p2 at (i - 1), p3 at i -> always strictly in-bounds with zero clamping!
            let p0 = sample_at(i - 3);
            let p1 = sample_at(i - 2);
            let p2 = sample_at(i - 1);
            let p3 = sample_at(i);
            let t2 = t * t;
            let t3 = t2 * t;
            let v = 0.5
                * ((2.0 * p1)
                    + (-p0 + p2) * t
                    + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
                    + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3);
            out.push(v.clamp(-1.0, 1.0));
            self.phase_num += self.in_rate;
        }
        self.phase_num -= limit;
        if n >= 3 {
            self.hist[0] = f32::from(pcm[n - 3]) * inv_scale;
            self.hist[1] = f32::from(pcm[n - 2]) * inv_scale;
            self.hist[2] = f32::from(pcm[n - 1]) * inv_scale;
        } else {
            for &s in pcm {
                self.hist[0] = self.hist[1];
                self.hist[1] = self.hist[2];
                self.hist[2] = f32::from(s) * inv_scale;
            }
        }
    }
}

impl AudioSink {
    pub fn open(no_audio: bool, sample_rate: u32) -> Self {
        let state = Arc::new(SharedAudioState::new(sample_rate));
        let (tx, rx) = std::sync::mpsc::channel::<AudioCmd>();

        if no_audio {
            let st = Arc::clone(&state);
            std::thread::spawn(move || paced_silent_loop(rx, st));
            return Self {
                backend_name: "Visual (silent)".into(),
                state,
                tx,
            };
        }

        #[cfg(target_os = "macos")]
        {
            if let Some(name) = spawn_macos_cpal(rx, Arc::clone(&state)) {
                return Self {
                    backend_name: name,
                    state,
                    tx,
                };
            }
            // Fallback to afplay/visual if no CoreAudio device is attached.
            let (tx2, rx2) = std::sync::mpsc::channel::<AudioCmd>();
            let st = Arc::clone(&state);
            std::thread::spawn(move || paced_silent_loop(rx2, st));
            Self {
                backend_name: "Visual (no audio device)".into(),
                state,
                tx: tx2,
            }
        }

        #[cfg(not(target_os = "macos"))]
        {
            let backend = detect_linux_player(sample_rate);
            let bname = backend
                .as_ref()
                .map(|(n, _)| format!("Linux ({n})"))
                .unwrap_or_else(|| "Visual (headless)".into());
            let st = Arc::clone(&state);
            std::thread::spawn(move || linux_pipe_loop(rx, st, backend));
            Self {
                backend_name: bname,
                state,
                tx,
            }
        }
    }

    pub fn current_gen(&self) -> u64 {
        self.state.current_gen()
    }

    /// Push PCM tagged with a captured utterance `gen` so stale chunks from a cancelled
    /// utterance can never leak into a newly triggered utterance.
    pub fn push_pcm_gen(&self, gen: u64, pcm: Vec<i16>) {
        if pcm.is_empty() || self.state.is_stale(gen) {
            return;
        }
        let _ = self.tx.send(AudioCmd::Push { gen, pcm });
    }

    /// Stop playback and return the new active generation ID atomically.
    pub fn stop(&self) -> u64 {
        let next = self.state.gen_id.fetch_add(1, Ordering::AcqRel) + 1;
        self.state.playing.store(false, Ordering::Relaxed);
        let _ = self.tx.send(AudioCmd::Clear);
        next
    }

    pub fn shutdown(&self) {
        self.state.gen_id.fetch_add(1, Ordering::AcqRel);
        let _ = self.tx.send(AudioCmd::Shutdown);
    }

    pub fn reset_played_counter(&self) {
        self.state.samples_played.store(0, Ordering::Relaxed);
    }

    pub fn telemetry(&self) -> AudioTelemetry {
        if !self.state.playing.load(Ordering::Relaxed) {
            self.state.decay_idle();
        }
        let wf = self
            .state
            .waveform
            .lock()
            .map(|g| g.iter().copied().collect())
            .unwrap_or_else(|_| vec![0.0; WAVEFORM_BINS]);
        AudioTelemetry {
            rms_dbfs: f32::from_bits(self.state.rms_bits.load(Ordering::Relaxed)),
            peak_dbfs: f32::from_bits(self.state.peak_bits.load(Ordering::Relaxed)),
            playing: self.state.playing.load(Ordering::Relaxed),
            played_s: self.state.samples_played.load(Ordering::Relaxed) as f64
                / f64::from(self.state.sample_rate),
            backend: self.backend_name.clone(),
            waveform: wf,
        }
    }
}

// AudioSink is Clone so the synth worker can push audio directly without UI render-loop latency;
// callers call `audio.shutdown()` explicitly on TUI exit.

fn paced_silent_loop(rx: std::sync::mpsc::Receiver<AudioCmd>, state: Arc<SharedAudioState>) {
    while let Ok(cmd) = rx.recv() {
        match cmd {
            AudioCmd::Shutdown => break,
            AudioCmd::Clear => {
                state.playing.store(false, Ordering::Relaxed);
            }
            AudioCmd::Push { gen, pcm } => {
                if state.is_stale(gen) {
                    continue;
                }
                state.playing.store(true, Ordering::Relaxed);
                for chunk in pcm.chunks(state.sample_rate as usize / 50) {
                    if state.is_stale(gen) {
                        break;
                    }
                    state.record_block(chunk, true);
                    std::thread::sleep(Duration::from_secs_f64(
                        chunk.len() as f64 / f64::from(state.sample_rate),
                    ));
                }
                state.playing.store(false, Ordering::Relaxed);
            }
        }
    }
}

#[cfg(not(target_os = "macos"))]
fn detect_linux_player(sample_rate: u32) -> Option<(&'static str, Vec<String>)> {
    use std::process::{Command, Stdio};
    let rate = sample_rate.to_string();
    let rate_flag = format!("--rate={sample_rate}");
    let candidates: [(&str, &[&str]); 3] = [
        (
            "pw-cat",
            &[
                "--playback",
                "--raw",
                "--rate",
                &rate,
                "--channels",
                "1",
                "--format",
                "s16",
                "-",
            ],
        ),
        (
            "paplay",
            &["--raw", &rate_flag, "--channels=1", "--format=s16le"],
        ),
        (
            "aplay",
            &["-q", "-t", "raw", "-f", "S16_LE", "-r", &rate, "-c", "1"],
        ),
    ];
    for (bin, args) in candidates {
        if Command::new("which")
            .arg(bin)
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .is_ok_and(|s| s.success())
        {
            return Some((bin, args.iter().map(|s| (*s).to_owned()).collect()));
        }
    }
    None
}

#[cfg(not(target_os = "macos"))]
fn linux_pipe_loop(
    rx: std::sync::mpsc::Receiver<AudioCmd>,
    state: Arc<SharedAudioState>,
    backend: Option<(&'static str, Vec<String>)>,
) {
    use std::io::Write;
    use std::process::{Child, Command, Stdio};

    let Some((bin, args)) = backend else {
        paced_silent_loop(rx, state);
        return;
    };

    let mut child: Option<Child> = None;
    let kill_child = |c: &mut Option<Child>| {
        if let Some(mut ch) = c.take() {
            let _ = ch.kill();
            let _ = ch.wait();
        }
    };

    while let Ok(cmd) = rx.recv() {
        match cmd {
            AudioCmd::Shutdown => {
                kill_child(&mut child);
                break;
            }
            AudioCmd::Clear => {
                kill_child(&mut child);
                state.playing.store(false, Ordering::Relaxed);
            }
            AudioCmd::Push { gen, pcm } => {
                if state.is_stale(gen) {
                    continue;
                }
                if child.is_none() {
                    child = Command::new(bin)
                        .args(&args)
                        .stdin(Stdio::piped())
                        .stdout(Stdio::null())
                        .stderr(Stdio::null())
                        .spawn()
                        .ok();
                }
                state.playing.store(true, Ordering::Relaxed);
                let mut wrote_ok = false;
                if let Some(ch) = child.as_mut() {
                    if let Some(stdin) = ch.stdin.as_mut() {
                        let mut bytes = Vec::with_capacity(pcm.len() * 2);
                        for &s in &pcm {
                            bytes.extend_from_slice(&s.to_le_bytes());
                        }
                        if stdin.write_all(&bytes).is_ok() {
                            let _ = stdin.flush();
                            wrote_ok = true;
                        }
                    }
                }
                if wrote_ok {
                    state.record_block(&pcm, true);
                } else {
                    kill_child(&mut child);
                    for chunk in pcm.chunks(state.sample_rate as usize / 50) {
                        if state.is_stale(gen) {
                            break;
                        }
                        state.record_block(chunk, true);
                        std::thread::sleep(Duration::from_secs_f64(
                            chunk.len() as f64 / f64::from(state.sample_rate),
                        ));
                    }
                }
                state.playing.store(false, Ordering::Relaxed);
            }
        }
    }
}

#[cfg(target_os = "macos")]
fn spawn_macos_cpal(
    rx: std::sync::mpsc::Receiver<AudioCmd>,
    state: Arc<SharedAudioState>,
) -> Option<String> {
    use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};

    let host = cpal::default_host();
    let device = host.default_output_device()?;
    let cfg = device.default_output_config().ok()?;
    let out_rate = cfg.sample_rate();
    let channels = cfg.channels() as usize;
    let sample_fmt = cfg.sample_format();
    let dev_name = device
        .description()
        .map(|d| d.name().to_string())
        .unwrap_or_else(|_| "CoreAudio".into());

    // 4 seconds of lock-free ring buffer at native hardware rate: tagged `(gen_id, sample)` so
    // stopping playback NEVER cancels the next utterance even under rapid Enter presses!
    let ring_cap = (out_rate as usize * 4).max(65536);
    let (mut prod, mut cons) = rtrb::RingBuffer::<(u64, f32)>::new(ring_cap);

    let st_cb = Arc::clone(&state);
    let sample_rate = state.sample_rate;
    let mut last_out_sample = 0.0f32;
    // Sample-rate-invariant 5 ms exponential decay factor on stop/underrun (no click, no rate bias).
    let decay_per_sample = (-4.6f32 / (0.005 * out_rate.max(8000) as f32)).exp();
    let write_samples = move |data: &mut [f32]| {
        let mut any = false;
        let mut sum_sq = 0.0f64;
        let mut peak = 0.0f32;
        let cur_gen = st_cb.current_gen();
        let frames = data.len() / channels.max(1);
        for f in 0..frames {
            let s = loop {
                match cons.pop() {
                    Ok((g, v)) if g == cur_gen => {
                        any = true;
                        break v;
                    }
                    Ok(_) => continue, // Drop stale generation cleanly!
                    Err(_) => {
                        last_out_sample *= decay_per_sample;
                        if last_out_sample.abs() < 1e-5 {
                            last_out_sample = 0.0;
                        }
                        break last_out_sample;
                    }
                }
            };
            last_out_sample = s;
            let av = s.abs();
            if av > peak {
                peak = av;
            }
            sum_sq += f64::from(s) * f64::from(s);
            for ch in 0..channels {
                data[f * channels + ch] = s;
            }
        }
        st_cb.playing.store(any, Ordering::Relaxed);
        if any && frames > 0 {
            let rms = (sum_sq / frames as f64).sqrt() as f32;
            let rms_db = 20.0 * rms.max(1e-4).log10();
            let peak_db = 20.0 * peak.max(1e-4).log10();
            st_cb.rms_bits.store(rms_db.to_bits(), Ordering::Relaxed);
            let prev = f32::from_bits(st_cb.peak_bits.load(Ordering::Relaxed));
            st_cb
                .peak_bits
                .store((prev - 0.5).max(peak_db).to_bits(), Ordering::Relaxed);
            let native_samples =
                (frames as u64 * u64::from(sample_rate)) / u64::from(out_rate.max(1));
            st_cb
                .samples_played
                .fetch_add(native_samples, Ordering::Relaxed);
        }
    };

    let err_fn = |err| {
        let _ = err;
    };

    let stream = match sample_fmt {
        cpal::SampleFormat::F32 => {
            let mut f = write_samples;
            device
                .build_output_stream(cfg.into(), move |data: &mut [f32], _| f(data), err_fn, None)
                .ok()?
        }
        cpal::SampleFormat::I16 => {
            let mut f = write_samples;
            // Zero-allocation real-time callback using fixed stack buffer (no heap alloc in audio thread!)
            let chunk_cap = 256 * channels.max(1);
            let mut scratch = vec![0.0f32; chunk_cap];
            device
                .build_output_stream(
                    cfg.into(),
                    move |data: &mut [i16], _| {
                        let step = scratch.len().max(channels.max(1));
                        for out_chunk in data.chunks_mut(step) {
                            let n = out_chunk.len();
                            f(&mut scratch[..n]);
                            for (dst, &src) in out_chunk.iter_mut().zip(&scratch[..n]) {
                                *dst = (src.clamp(-1.0, 1.0) * 32767.0).round() as i16;
                            }
                        }
                    },
                    err_fn,
                    None,
                )
                .ok()?
        }
        _ => return None,
    };
    stream.play().ok()?;

    // Keep the cpal::Stream alive inside the feeder thread until Shutdown.
    let st_feed = Arc::clone(&state);
    std::thread::spawn(move || {
        let _keep_alive = stream;
        let mut resampler = PolyphaseSincResampler::new(sample_rate, out_rate);
        let mut conditioner = OutputConditioner::new(out_rate);
        let mut scratch_f32 = Vec::with_capacity(sample_rate as usize);
        let mut resampled = Vec::with_capacity(out_rate as usize / 2);
        let mut active_gen = 0u64;
        while let Ok(cmd) = rx.recv() {
            match cmd {
                AudioCmd::Shutdown => break,
                AudioCmd::Clear => {
                    resampler.reset();
                    conditioner.reset();
                }
                AudioCmd::Push { gen, pcm } => {
                    if st_feed.is_stale(gen) {
                        continue;
                    }
                    if gen != active_gen {
                        resampler.reset();
                        conditioner.reset();
                        active_gen = gen;
                    }
                    // Update waveform envelope only (callback owns `samples_played` -> no double counting!)
                    st_feed.record_block(&pcm, false);
                    resampler.resample_i16(&pcm, &mut scratch_f32, &mut resampled);
                    conditioner.process_inplace(&mut resampled);
                    for &sample in &resampled {
                        while prod.push((gen, sample)).is_err() {
                            if st_feed.is_stale(gen) {
                                break;
                            }
                            std::thread::sleep(Duration::from_millis(2));
                        }
                        if st_feed.is_stale(gen) {
                            break;
                        }
                    }
                }
            }
        }
    });

    Some(format!("CoreAudio ({dev_name} @ {}Hz FIR)", out_rate))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cubic_resampler_continuous_across_chunks() {
        // 440 Hz sine wave at 16 kHz resampled to 48 kHz in 1 chunk vs 8 small chunks -> smooth continuity!
        let n = 1600usize;
        let pcm: Vec<i16> = (0..n)
            .map(|i| {
                let t = i as f32 / 16000.0;
                ((2.0 * std::f32::consts::PI * 440.0 * t).sin() * 20000.0) as i16
            })
            .collect();
        let mut r_full = CubicResampler::new(16000, 48000);
        let mut out_full = Vec::new();
        r_full.resample_chunk(&pcm, &mut out_full);

        let mut r_chunked = CubicResampler::new(16000, 48000);
        let mut out_chunked = Vec::new();
        let mut tmp = Vec::new();
        for ch in pcm.chunks(200) {
            r_chunked.resample_chunk(ch, &mut tmp);
            out_chunked.extend_from_slice(&tmp);
        }
        assert_eq!(out_full.len(), out_chunked.len());
        // Check zero boundary pop (max step difference small on smooth 440 Hz tone)
        for w in out_chunked.windows(2) {
            assert!(
                (w[1] - w[0]).abs() < 0.08,
                "click detected at boundary: {} -> {}",
                w[0],
                w[1]
            );
        }
    }
}
