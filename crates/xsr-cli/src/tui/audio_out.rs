//! Low-latency streaming 16 kHz PCM16 audio playback & real-time waveform/VU telemetry.
//!
//! - On macOS (`aarch64-apple-darwin` / `x86_64-apple-darwin`): native CoreAudio output via `cpal`
//!   fed from a lock-free `rtrb` ring buffer (auto-resampling 16 kHz -> native hardware rate).
//! - On Linux: streams raw 16 kHz S16LE PCM to `pw-cat`, `paplay`, or `aplay` if available, with
//!   automatic paced software visualization fallback in headless/SSH sessions (`--no-audio`).

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use xsr_audio::SAMPLE_RATE;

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
    rms_bits: AtomicU32,
    peak_bits: AtomicU32,
    playing: AtomicBool,
    stop_flag: AtomicBool,
    samples_played: AtomicU64,
    waveform: Mutex<VecDeque<f32>>,
}

impl SharedAudioState {
    fn new() -> Self {
        let mut wf = VecDeque::with_capacity(WAVEFORM_BINS);
        for _ in 0..WAVEFORM_BINS {
            wf.push_back(0.0);
        }
        Self {
            rms_bits: AtomicU32::new((-80.0f32).to_bits()),
            peak_bits: AtomicU32::new((-80.0f32).to_bits()),
            playing: AtomicBool::new(false),
            stop_flag: AtomicBool::new(false),
            samples_played: AtomicU64::new(0),
            waveform: Mutex::new(wf),
        }
    }

    fn record_block(&self, pcm: &[i16]) {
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
        self.samples_played
            .fetch_add(pcm.len() as u64, Ordering::Relaxed);

        if let Ok(mut wf) = self.waveform.lock() {
            // Append downsampled peak envelopes (one bin per ~20 ms = 320 samples).
            for chunk in pcm.chunks(320) {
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

pub struct AudioSink {
    backend_name: String,
    state: Arc<SharedAudioState>,
    tx: std::sync::mpsc::Sender<AudioCmd>,
}

enum AudioCmd {
    Push(Vec<i16>),
    Clear,
    Shutdown,
}

impl AudioSink {
    pub fn open(no_audio: bool) -> Self {
        let state = Arc::new(SharedAudioState::new());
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
            let backend = detect_linux_player();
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

    pub fn push_pcm(&self, pcm: Vec<i16>) {
        if pcm.is_empty() {
            return;
        }
        self.state.stop_flag.store(false, Ordering::Relaxed);
        let _ = self.tx.send(AudioCmd::Push(pcm));
    }

    pub fn stop(&self) {
        self.state.stop_flag.store(true, Ordering::Relaxed);
        self.state.playing.store(false, Ordering::Relaxed);
        let _ = self.tx.send(AudioCmd::Clear);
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
                / f64::from(SAMPLE_RATE),
            backend: self.backend_name.clone(),
            waveform: wf,
        }
    }
}

impl Drop for AudioSink {
    fn drop(&mut self) {
        self.state.stop_flag.store(true, Ordering::Relaxed);
        let _ = self.tx.send(AudioCmd::Shutdown);
    }
}

fn paced_silent_loop(rx: std::sync::mpsc::Receiver<AudioCmd>, state: Arc<SharedAudioState>) {
    while let Ok(cmd) = rx.recv() {
        match cmd {
            AudioCmd::Shutdown => break,
            AudioCmd::Clear => {
                state.playing.store(false, Ordering::Relaxed);
            }
            AudioCmd::Push(pcm) => {
                state.playing.store(true, Ordering::Relaxed);
                for chunk in pcm.chunks(320) {
                    if state.stop_flag.load(Ordering::Relaxed) {
                        break;
                    }
                    state.record_block(chunk);
                    std::thread::sleep(Duration::from_millis(20));
                }
                state.playing.store(false, Ordering::Relaxed);
            }
        }
    }
}

#[cfg(not(target_os = "macos"))]
fn detect_linux_player() -> Option<(&'static str, Vec<&'static str>)> {
    use std::process::{Command, Stdio};
    let candidates: [(&str, &[&str]); 3] = [
        (
            "pw-cat",
            &[
                "--playback",
                "--raw",
                "--rate",
                "16000",
                "--channels",
                "1",
                "--format",
                "s16",
                "-",
            ],
        ),
        (
            "paplay",
            &["--raw", "--rate=16000", "--channels=1", "--format=s16le"],
        ),
        (
            "aplay",
            &["-q", "-t", "raw", "-f", "S16_LE", "-r", "16000", "-c", "1"],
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
            return Some((bin, args.to_vec()));
        }
    }
    None
}

#[cfg(not(target_os = "macos"))]
fn linux_pipe_loop(
    rx: std::sync::mpsc::Receiver<AudioCmd>,
    state: Arc<SharedAudioState>,
    backend: Option<(&'static str, Vec<&'static str>)>,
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
            AudioCmd::Push(pcm) => {
                if state.stop_flag.load(Ordering::Relaxed) {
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
                    state.record_block(&pcm);
                } else {
                    kill_child(&mut child);
                    for chunk in pcm.chunks(320) {
                        if state.stop_flag.load(Ordering::Relaxed) {
                            break;
                        }
                        state.record_block(chunk);
                        std::thread::sleep(Duration::from_millis(20));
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

    // 4 seconds of lock-free ring buffer at native hardware rate (mono f32).
    let ring_cap = (out_rate as usize * 4).max(65536);
    let (mut prod, mut cons) = rtrb::RingBuffer::<f32>::new(ring_cap);

    let st_cb = Arc::clone(&state);
    let write_samples = move |data: &mut [f32]| {
        let mut any = false;
        let mut sum_sq = 0.0f64;
        let mut peak = 0.0f32;
        let frames = data.len() / channels.max(1);
        for f in 0..frames {
            let s = if st_cb.stop_flag.load(Ordering::Relaxed) {
                while cons.pop().is_ok() {}
                0.0
            } else if let Ok(v) = cons.pop() {
                any = true;
                v
            } else {
                0.0
            };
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
            let approx_16k = (frames as u64 * u64::from(SAMPLE_RATE)) / u64::from(out_rate.max(1));
            st_cb
                .samples_played
                .fetch_add(approx_16k, Ordering::Relaxed);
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
            device
                .build_output_stream(
                    cfg.into(),
                    move |data: &mut [i16], _| {
                        let mut tmp = vec![0.0f32; data.len()];
                        f(&mut tmp);
                        for (dst, &src) in data.iter_mut().zip(&tmp) {
                            *dst = (src.clamp(-1.0, 1.0) * 32767.0) as i16;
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
        let ratio = f64::from(out_rate) / f64::from(SAMPLE_RATE);
        while let Ok(cmd) = rx.recv() {
            match cmd {
                AudioCmd::Shutdown => break,
                AudioCmd::Clear => {
                    st_feed.stop_flag.store(true, Ordering::Relaxed);
                }
                AudioCmd::Push(pcm) => {
                    st_feed.record_block(&pcm);
                    // Linear resample 16 kHz -> native CoreAudio rate and push into lock-free ring.
                    let out_n = ((pcm.len() as f64) * ratio).round() as usize;
                    for i in 0..out_n {
                        if st_feed.stop_flag.load(Ordering::Relaxed) {
                            break;
                        }
                        let pos = (i as f64) / ratio;
                        let idx = (pos as usize).min(pcm.len().saturating_sub(1));
                        let nxt = (idx + 1).min(pcm.len().saturating_sub(1));
                        let frac = (pos - idx as f64) as f32;
                        let s0 = f32::from(pcm[idx]) / 32768.0;
                        let s1 = f32::from(pcm[nxt]) / 32768.0;
                        let sample = s0 + (s1 - s0) * frac;
                        while prod.push(sample).is_err() {
                            if st_feed.stop_flag.load(Ordering::Relaxed) {
                                break;
                            }
                            std::thread::sleep(Duration::from_millis(2));
                        }
                    }
                }
            }
        }
    });

    Some(format!("CoreAudio ({dev_name} @ {}Hz)", out_rate))
}
