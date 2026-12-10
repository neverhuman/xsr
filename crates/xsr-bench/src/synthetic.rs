//! Built-in synthetic workloads: a fixed-work canary and a protocol-speaking busy-loop adapter.
//!
//! Neither touches a model.  The canary runs in every block to detect a host that changed under
//! the measurement; the busy adapter calibrates the energy reader and exercises the whole
//! runner end to end.

use std::io::{self, BufRead, Write};

use crate::energy::monotonic_ns;
use crate::proto::{Event, Request};

/// A fixed amount of integer work the optimiser cannot remove.  Returns a checksum.
#[inline(never)]
pub fn spin(iters: u64) -> u64 {
    let mut x = 0x9E37_79B9_7F4A_7C15u64;
    let mut acc = 0u64;
    for i in 0..iters {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        acc = acc.wrapping_add(x ^ i);
    }
    std::hint::black_box(acc)
}

/// Iterations of [`spin`] that take about `target_ms` on the current core right now.
pub fn calibrate_iters(target_ms: f64) -> u64 {
    let probe = 20_000_000u64;
    let t = monotonic_ns();
    spin(probe);
    let ns = (monotonic_ns() - t).max(1) as f64;
    ((probe as f64) * (target_ms * 1e6) / ns).max(1.0) as u64
}

/// `xsr-bench canary --iters N`: run the fixed work once, print elapsed nanoseconds.
pub fn run_canary(iters: u64) -> u64 {
    let t = monotonic_ns();
    spin(iters);
    monotonic_ns() - t
}

pub const BUSY_SAMPLE_RATE: u32 = 48_000;
/// Samples of silence before the tone, so lead-silence detection is exercised (50 ms).
pub const BUSY_LEAD_SAMPLES: usize = 2400;
/// Total samples per utterance (1 s).
pub const BUSY_TOTAL_SAMPLES: usize = 48_000;
pub const BUSY_CHUNKS: usize = 4;

/// One utterance of the busy adapter: 50 ms of silence, then a 440 Hz tone at -20 dBFS.
pub fn busy_pcm() -> Vec<i16> {
    (0..BUSY_TOTAL_SAMPLES)
        .map(|n| {
            if n < BUSY_LEAD_SAMPLES {
                0
            } else {
                let phase =
                    2.0 * std::f64::consts::PI * 440.0 * n as f64 / f64::from(BUSY_SAMPLE_RATE);
                (phase.sin() * 3276.8) as i16
            }
        })
        .collect()
}

/// How much work one `synth` of the busy adapter does.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum BusyWork {
    /// Exactly this many [`spin`] iterations.
    Iters(u64),
    /// Calibrated once at `load`, on the core the adapter is pinned to, to take about this many
    /// milliseconds; fixed for the rest of the process.
    Millis(f64),
}

/// `xsr-bench adapter-busy`: speak the adapter protocol; every `synth` spins a fixed number of
/// iterations split across four chunks and emits one second of PCM on `pcm_out` (fd 3).
pub fn run_busy_adapter(work: BusyWork, pcm_out: &mut dyn Write) -> io::Result<()> {
    let mut work_iters = match work {
        BusyWork::Iters(n) => n,
        BusyWork::Millis(_) => 0,
    };
    let stdin = io::stdin();
    let mut out = io::stdout().lock();
    let mut emit = |ev: &Event| -> io::Result<()> {
        out.write_all(ev.to_line().as_bytes())?;
        out.flush()
    };
    emit(&Event::ImportsDone {
        t_ns: Some(monotonic_ns()),
    })?;
    let pcm = busy_pcm();
    let per_chunk = pcm.len() / BUSY_CHUNKS;
    for line in stdin.lock().lines() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        let req: Request = match serde_json::from_str(&line) {
            Ok(r) => r,
            Err(e) => {
                emit(&Event::Error {
                    id: None,
                    message: format!("bad request: {e}"),
                })?;
                continue;
            }
        };
        match req {
            Request::Hello { .. } => {}
            Request::Load { .. } => {
                if let BusyWork::Millis(ms) = work {
                    // Median of three so one preempted calibration cannot set the work size.
                    let mut tries = [
                        calibrate_iters(ms),
                        calibrate_iters(ms),
                        calibrate_iters(ms),
                    ];
                    tries.sort_unstable();
                    work_iters = tries[1];
                }
                let mut extra = serde_json::Map::new();
                extra.insert("engine".into(), "busy_loop".into());
                extra.insert("work_iters".into(), work_iters.into());
                emit(&Event::Ready {
                    sample_rate: BUSY_SAMPLE_RATE,
                    streaming: true,
                    first_chunk_granularity: Some("frame_chunk".into()),
                    config_sha256: None,
                    model_files: Vec::new(),
                    extra,
                })?;
            }
            Request::Synth { id, .. } => {
                for seq in 0..BUSY_CHUNKS {
                    spin(work_iters / BUSY_CHUNKS as u64);
                    let part = &pcm[seq * per_chunk..(seq + 1) * per_chunk];
                    let mut bytes = Vec::with_capacity(part.len() * 2);
                    for s in part {
                        bytes.extend_from_slice(&s.to_le_bytes());
                    }
                    pcm_out.write_all(&bytes)?;
                    pcm_out.flush()?;
                    emit(&Event::Chunk {
                        id: id.clone(),
                        seq: seq as u32,
                        n_samples: part.len() as u64,
                        t_ns: Some(monotonic_ns()),
                        extra: serde_json::Map::new(),
                    })?;
                }
                emit(&Event::Done {
                    id,
                    n_samples_total: pcm.len() as u64,
                    extra: serde_json::Map::new(),
                })?;
            }
            Request::Shutdown => return Ok(()),
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spin_is_deterministic_and_scales() {
        assert_eq!(spin(1000), spin(1000));
        assert_ne!(spin(1000), spin(1001));
    }

    #[test]
    fn busy_pcm_has_the_declared_lead_silence() {
        let pcm = busy_pcm();
        assert_eq!(pcm.len(), BUSY_TOTAL_SAMPLES);
        assert!(pcm[..BUSY_LEAD_SAMPLES].iter().all(|&s| s == 0));
        let lead = xsr_audio::energy_onset_ms(&pcm, BUSY_SAMPLE_RATE).expect("onset");
        assert!((40.0..=50.0).contains(&lead), "{lead}");
    }
}
