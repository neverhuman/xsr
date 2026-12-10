//! Drives one adapter child: spawn pinned, exchange protocol lines, stamp PCM arrivals.
//!
//! All headline timings are taken here, by the harness, on `CLOCK_MONOTONIC`:
//! `t0` is stamped immediately before the `synth` request is written, and every PCM arrival is
//! stamped by a dedicated reader thread on the read end of the child's fd 3.

use std::io::{self, BufRead, BufReader, Read, Write};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::Duration;

use serde_json::{Map, Value};

use crate::energy::monotonic_ns;
use crate::host::{self, ProcSched};
use crate::proto::{Event, Request, PROTOCOL};

/// Thread-limiting environment applied to every adapter.  Engines must additionally set their
/// own runtime's thread count in the shim; the harness verifies the result by observation.
pub const SINGLE_THREAD_ENV: [(&str, &str); 11] = [
    ("OMP_NUM_THREADS", "1"),
    ("MKL_NUM_THREADS", "1"),
    ("OPENBLAS_NUM_THREADS", "1"),
    ("BLIS_NUM_THREADS", "1"),
    ("VECLIB_MAXIMUM_THREADS", "1"),
    ("NUMEXPR_NUM_THREADS", "1"),
    ("RAYON_NUM_THREADS", "1"),
    ("TOKENIZERS_PARALLELISM", "false"),
    ("OMP_WAIT_POLICY", "PASSIVE"),
    ("KMP_BLOCKTIME", "0"),
    ("PYTHONUNBUFFERED", "1"),
];

#[derive(Debug, Clone)]
pub struct AdapterSpec {
    pub argv: Vec<String>,
    pub env: Vec<(String, String)>,
    pub cwd: Option<std::path::PathBuf>,
    /// Logical CPU to pin the child to (Linux).
    pub pin_cpu: Option<u32>,
}

#[derive(Default)]
struct PcmState {
    bytes: Vec<u8>,
    /// `(arrival t_ns, cumulative bytes after this read)`.
    arrivals: Vec<(u64, usize)>,
    eof: bool,
}

struct PcmShared {
    state: Mutex<PcmState>,
    cond: Condvar,
}

/// What the adapter said about itself in `ready`.
#[derive(Debug, Clone)]
pub struct ReadyInfo {
    pub sample_rate: u32,
    pub streaming: bool,
    pub first_chunk_granularity: Option<String>,
    pub config_sha256: Option<String>,
    pub model_files: Vec<String>,
    pub extra: Map<String, Value>,
}

/// Process start-up timings (harness clock).
#[derive(Debug, Clone, Copy)]
pub struct StartupTimes {
    pub spawn_ns: u64,
    pub imports_done_ns: Option<u64>,
    pub ready_ns: u64,
}

#[derive(Debug, Clone)]
pub struct ChunkArrival {
    pub seq: u32,
    pub n_samples: u64,
    /// When the last byte of this chunk reached the harness.
    pub t_arrive_ns: u64,
    /// The adapter's own stamp (diagnostic only).
    pub child_t_ns: Option<u64>,
    pub extra: Map<String, Value>,
}

/// A `chunk` event as announced: `(seq, n_samples, the adapter's own stamp, extra fields)`.
type Announced = (u32, u64, Option<u64>, Map<String, Value>);

/// Everything observed for one `synth` request, before any interpretation.
#[derive(Debug, Clone)]
pub struct TrialRaw {
    pub t0_ns: u64,
    pub t_first_pcm_ns: Option<u64>,
    /// Later of: `done` line received, last PCM byte received.
    pub t_done_ns: u64,
    pub chunks: Vec<ChunkArrival>,
    pub pcm: Vec<i16>,
    pub done_extra: Map<String, Value>,
    pub sched_before: Option<ProcSched>,
    pub sched_after: Option<ProcSched>,
}

pub struct Adapter {
    child: Child,
    stdin: Option<ChildStdin>,
    stdout: BufReader<ChildStdout>,
    pcm: Arc<PcmShared>,
    reader: Option<JoinHandle<()>>,
    pub ready: ReadyInfo,
    pub startup: StartupTimes,
}

fn io_err(msg: impl Into<String>) -> io::Error {
    io::Error::other(msg.into())
}

/// Create a pipe whose ends are close-on-exec in the parent.
#[cfg(unix)]
fn cloexec_pipe() -> io::Result<(i32, i32)> {
    let mut fds = [0i32; 2];
    // SAFETY: `fds` is a valid two-element array for pipe() to fill.
    if unsafe { libc::pipe(fds.as_mut_ptr()) } != 0 {
        return Err(io::Error::last_os_error());
    }
    for fd in fds {
        // SAFETY: `fd` was just returned by pipe() and is owned by this function.
        unsafe {
            let flags = libc::fcntl(fd, libc::F_GETFD);
            libc::fcntl(fd, libc::F_SETFD, flags | libc::FD_CLOEXEC);
        }
    }
    // A whole chunk of audio must fit without blocking the adapter: 1 MiB holds ten seconds of
    // 48 kHz PCM16.  Best effort; the default 64 KiB still works, only with more wake-ups.
    #[cfg(target_os = "linux")]
    // SAFETY: plain fcntl on a descriptor this function owns.
    unsafe {
        libc::fcntl(fds[1], libc::F_SETPIPE_SZ, PCM_PIPE_BYTES);
    }
    Ok((fds[0], fds[1]))
}

/// Requested capacity of the PCM pipe (the unprivileged Linux maximum by default).
pub const PCM_PIPE_BYTES: i32 = 1 << 20;

impl Adapter {
    /// Spawn the adapter, send `hello` + `load`, and wait for `ready`.
    #[cfg(unix)]
    pub fn spawn(
        spec: &AdapterSpec,
        load_params: Value,
        ready_timeout: Duration,
    ) -> io::Result<Self> {
        use std::os::unix::io::FromRawFd;
        use std::os::unix::process::CommandExt;

        let program = spec
            .argv
            .first()
            .ok_or_else(|| io_err("adapter command is empty"))?;
        let (rfd, wfd) = cloexec_pipe()?;
        let mut cmd = Command::new(program);
        cmd.args(&spec.argv[1..])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit());
        for (k, v) in SINGLE_THREAD_ENV {
            cmd.env(k, v);
        }
        for (k, v) in &spec.env {
            cmd.env(k, v);
        }
        if let Some(cwd) = &spec.cwd {
            cmd.current_dir(cwd);
        }
        let pin = spec.pin_cpu;
        // SAFETY: the closure runs in the forked child before exec and only makes
        // async-signal-safe system calls (dup2, fcntl, sched_setaffinity) on plain integers and a
        // stack-allocated mask; it allocates nothing.
        unsafe {
            cmd.pre_exec(move || {
                if wfd == 3 {
                    let flags = libc::fcntl(3, libc::F_GETFD);
                    if flags < 0 || libc::fcntl(3, libc::F_SETFD, flags & !libc::FD_CLOEXEC) < 0 {
                        return Err(io::Error::last_os_error());
                    }
                } else if libc::dup2(wfd, 3) < 0 {
                    return Err(io::Error::last_os_error());
                }
                #[cfg(target_os = "linux")]
                if let Some(cpu) = pin {
                    let mut set: libc::cpu_set_t = std::mem::zeroed();
                    libc::CPU_ZERO(&mut set);
                    libc::CPU_SET(cpu as usize, &mut set);
                    if libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set) != 0
                    {
                        return Err(io::Error::last_os_error());
                    }
                }
                #[cfg(not(target_os = "linux"))]
                let _ = pin;
                Ok(())
            });
        }
        let spawn_ns = monotonic_ns();
        let spawned = cmd.spawn();
        // SAFETY: both descriptors are open and owned here; the write end must be closed in the
        // parent so the reader sees EOF when the child exits, and the read end is handed to a
        // `File` that owns it from now on.
        let read_end = unsafe {
            libc::close(wfd);
            std::fs::File::from_raw_fd(rfd)
        };
        let mut child = spawned?;
        let stdin = child.stdin.take().ok_or_else(|| io_err("no child stdin"))?;
        let stdout = BufReader::new(
            child
                .stdout
                .take()
                .ok_or_else(|| io_err("no child stdout"))?,
        );

        let pcm = Arc::new(PcmShared {
            state: Mutex::new(PcmState::default()),
            cond: Condvar::new(),
        });
        let shared = Arc::clone(&pcm);
        let reader = std::thread::Builder::new()
            .name("xsr-bench-pcm".into())
            .spawn(move || pcm_reader(read_end, shared))?;

        let mut this = Self {
            child,
            stdin: Some(stdin),
            stdout,
            pcm,
            reader: Some(reader),
            ready: ReadyInfo {
                sample_rate: 0,
                streaming: false,
                first_chunk_granularity: None,
                config_sha256: None,
                model_files: Vec::new(),
                extra: Map::new(),
            },
            startup: StartupTimes {
                spawn_ns,
                imports_done_ns: None,
                ready_ns: 0,
            },
        };
        this.send(&Request::Hello {
            protocol: PROTOCOL.into(),
        })?;
        this.send(&Request::Load {
            params: load_params,
        })?;
        let deadline = monotonic_ns() + ready_timeout.as_nanos() as u64;
        loop {
            if monotonic_ns() > deadline {
                return Err(io_err("adapter did not become ready in time"));
            }
            match this.next_event()? {
                Event::ImportsDone { .. } => this.startup.imports_done_ns = Some(monotonic_ns()),
                Event::Ready {
                    sample_rate,
                    streaming,
                    first_chunk_granularity,
                    config_sha256,
                    model_files,
                    extra,
                } => {
                    if sample_rate == 0 {
                        return Err(io_err("adapter reported sample_rate 0"));
                    }
                    this.startup.ready_ns = monotonic_ns();
                    this.ready = ReadyInfo {
                        sample_rate,
                        streaming,
                        first_chunk_granularity,
                        config_sha256,
                        model_files,
                        extra,
                    };
                    return Ok(this);
                }
                Event::Error { message, .. } => {
                    return Err(io_err(format!("adapter error: {message}")))
                }
                other => return Err(io_err(format!("unexpected event before ready: {other:?}"))),
            }
        }
    }

    #[cfg(not(unix))]
    pub fn spawn(
        _spec: &AdapterSpec,
        _load_params: Value,
        _ready_timeout: Duration,
    ) -> io::Result<Self> {
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "adapters need a Unix host",
        ))
    }

    pub fn pid(&self) -> u32 {
        self.child.id()
    }

    fn send(&mut self, req: &Request) -> io::Result<()> {
        let stdin = self
            .stdin
            .as_mut()
            .ok_or_else(|| io_err("adapter stdin closed"))?;
        stdin.write_all(req.to_line().as_bytes())?;
        stdin.flush()
    }

    fn next_event(&mut self) -> io::Result<Event> {
        let mut line = String::new();
        loop {
            line.clear();
            if self.stdout.read_line(&mut line)? == 0 {
                return Err(io_err("adapter closed stdout"));
            }
            if line.trim().is_empty() {
                continue;
            }
            return Event::parse(&line).map_err(io_err);
        }
    }

    /// One utterance.  Blocks until `done` and every announced PCM byte have arrived.
    pub fn synth(&mut self, id: &str, text: &str, seed: u32) -> io::Result<TrialRaw> {
        {
            let mut st = self
                .pcm
                .state
                .lock()
                .map_err(|_| io_err("pcm lock poisoned"))?;
            st.bytes.clear();
            st.arrivals.clear();
        }
        let sched_before = host::proc_sched(self.pid());
        let req = Request::Synth {
            id: id.into(),
            text: text.into(),
            seed,
        }
        .to_line();
        let stdin = self
            .stdin
            .as_mut()
            .ok_or_else(|| io_err("adapter stdin closed"))?;
        let t0_ns = monotonic_ns();
        stdin.write_all(req.as_bytes())?;
        stdin.flush()?;

        let mut announced: Vec<Announced> = Vec::new();
        let (n_total, done_extra, t_done_line) = loop {
            match self.next_event()? {
                Event::Chunk {
                    id: cid,
                    seq,
                    n_samples,
                    t_ns,
                    extra,
                } => {
                    if cid != id {
                        return Err(io_err(format!(
                            "chunk for '{cid}' while synthesising '{id}'"
                        )));
                    }
                    announced.push((seq, n_samples, t_ns, extra));
                }
                Event::Done {
                    id: did,
                    n_samples_total,
                    extra,
                } => {
                    if did != id {
                        return Err(io_err(format!(
                            "done for '{did}' while synthesising '{id}'"
                        )));
                    }
                    break (n_samples_total, extra, monotonic_ns());
                }
                Event::Error { message, .. } => {
                    return Err(io_err(format!("adapter error: {message}")))
                }
                other => return Err(io_err(format!("unexpected event during synth: {other:?}"))),
            }
        };
        let announced_total: u64 = announced.iter().map(|c| c.1).sum();
        if announced_total != n_total {
            return Err(io_err(format!(
                "chunks announce {announced_total} samples but done says {n_total}"
            )));
        }
        let want = n_total as usize * 2;
        let (bytes, arrivals) = {
            let mut st = self
                .pcm
                .state
                .lock()
                .map_err(|_| io_err("pcm lock poisoned"))?;
            let deadline = Duration::from_secs(30);
            while st.bytes.len() < want && !st.eof {
                let (guard, timeout) = self
                    .pcm
                    .cond
                    .wait_timeout(st, deadline)
                    .map_err(|_| io_err("pcm lock poisoned"))?;
                st = guard;
                if timeout.timed_out() {
                    return Err(io_err(format!(
                        "timed out waiting for PCM: have {} of {want} bytes",
                        st.bytes.len()
                    )));
                }
            }
            if st.bytes.len() != want {
                return Err(io_err(format!(
                    "PCM byte count {} does not match announced {want}",
                    st.bytes.len()
                )));
            }
            (
                std::mem::take(&mut st.bytes),
                std::mem::take(&mut st.arrivals),
            )
        };
        let sched_after = host::proc_sched(self.pid());

        let arrival_of = |end_byte: usize| -> u64 {
            arrivals
                .iter()
                .find(|&&(_, cum)| cum >= end_byte)
                .or(arrivals.last())
                .map(|&(t, _)| t)
                .unwrap_or(t_done_line)
        };
        let mut chunks = Vec::with_capacity(announced.len());
        let mut cum = 0usize;
        for (seq, n_samples, child_t_ns, extra) in announced {
            cum += n_samples as usize * 2;
            chunks.push(ChunkArrival {
                seq,
                n_samples,
                t_arrive_ns: arrival_of(cum),
                child_t_ns,
                extra,
            });
        }
        let t_last_pcm = arrivals.last().map(|&(t, _)| t);
        let pcm: Vec<i16> = bytes
            .chunks_exact(2)
            .map(|b| i16::from_le_bytes([b[0], b[1]]))
            .collect();
        Ok(TrialRaw {
            t0_ns,
            t_first_pcm_ns: arrivals.first().map(|&(t, _)| t),
            t_done_ns: t_last_pcm.map_or(t_done_line, |t| t.max(t_done_line)),
            chunks,
            pcm,
            done_extra,
            sched_before,
            sched_after,
        })
    }

    /// Ask the adapter to exit and reap it.
    pub fn shutdown(mut self) -> io::Result<()> {
        let _ = self.send(&Request::Shutdown);
        drop(self.stdin.take());
        let _ = self.child.wait();
        if let Some(h) = self.reader.take() {
            let _ = h.join();
        }
        Ok(())
    }
}

impl Drop for Adapter {
    fn drop(&mut self) {
        drop(self.stdin.take());
        let _ = self.child.kill();
        let _ = self.child.wait();
        if let Some(h) = self.reader.take() {
            let _ = h.join();
        }
    }
}

fn pcm_reader(mut pipe: std::fs::File, shared: Arc<PcmShared>) {
    let mut buf = vec![0u8; 1 << 16];
    loop {
        let n = match pipe.read(&mut buf) {
            Ok(0) | Err(_) => 0,
            Ok(n) => n,
        };
        let t = monotonic_ns();
        let Ok(mut st) = shared.state.lock() else {
            return;
        };
        if n == 0 {
            st.eof = true;
            shared.cond.notify_all();
            return;
        }
        st.bytes.extend_from_slice(&buf[..n]);
        let cum = st.bytes.len();
        st.arrivals.push((t, cum));
        shared.cond.notify_all();
    }
}

/// Timings derived from a [`TrialRaw`] under the protocol's definitions.
#[derive(Debug, Clone, PartialEq)]
pub struct TrialMetrics {
    pub audio_s: f64,
    /// `t0` to completion.
    pub wall_ms: f64,
    /// Audio seconds per wall second.
    pub rtfx_wall: f64,
    /// Wall seconds per audio second.
    pub rtf_wall: f64,
    /// `t0` to the first PCM byte.
    pub ttfa_ms: Option<f64>,
    /// `t0` until 200 ms of audio had arrived (comparable across chunk sizes).
    pub t_first_200ms_audio_ms: Option<f64>,
    /// Leading silence of this trial's own PCM (-40 dBFS, 10 ms RMS, 5 ms hop).
    pub lead_silence_ms: Option<f64>,
    /// Simulated zero-buffer playback: when the first audible sample could have been played.
    pub audible_ttfa_ms: Option<f64>,
    /// Per chunk `i >= 1`: playback deadline minus arrival.  Negative = underrun.
    pub chunk_margin_ms: Vec<f64>,
    pub underruns: usize,
    pub n_chunks: usize,
    /// CPU time of the adapter process during the trial.
    pub cpu_ms: Option<f64>,
    /// Time the adapter spent runnable but not running.
    pub runq_wait_ms: Option<f64>,
    pub threads: Option<u32>,
}

pub fn analyze(raw: &TrialRaw, sample_rate: u32) -> TrialMetrics {
    let sr = f64::from(sample_rate);
    let ms = |t: u64| (t.saturating_sub(raw.t0_ns)) as f64 / 1e6;
    let audio_s = raw.pcm.len() as f64 / sr;
    let wall_ms = ms(raw.t_done_ns);
    let ttfa_ms = raw.t_first_pcm_ns.map(ms);

    let mut t_first_200 = None;
    let mut cum = 0u64;
    let need = (sr * 0.2).ceil() as u64;
    for c in &raw.chunks {
        cum += c.n_samples;
        if cum >= need {
            t_first_200 = Some(ms(c.t_arrive_ns));
            break;
        }
    }

    let onset_sample = xsr_audio::energy_onset_sample(&raw.pcm, sample_rate);
    let lead_silence_ms = onset_sample.map(|s| s as f64 * 1000.0 / sr);
    let audible_ttfa_ms = match (onset_sample, ttfa_ms) {
        (Some(onset), Some(first)) => {
            let mut end = 0u64;
            let mut arrive = None;
            for c in &raw.chunks {
                end += c.n_samples;
                if (onset as u64) < end {
                    arrive = Some(ms(c.t_arrive_ns));
                    break;
                }
            }
            let playable = first + onset as f64 * 1000.0 / sr;
            Some(arrive.map_or(playable, |a| a.max(playable)))
        }
        _ => None,
    };

    let mut chunk_margin_ms = Vec::new();
    if let Some(first) = ttfa_ms {
        let mut delivered = 0u64;
        for (i, c) in raw.chunks.iter().enumerate() {
            if i >= 1 {
                let deadline = first + delivered as f64 * 1000.0 / sr;
                chunk_margin_ms.push(deadline - ms(c.t_arrive_ns));
            }
            delivered += c.n_samples;
        }
    }
    let underruns = chunk_margin_ms.iter().filter(|&&m| m < 0.0).count();

    let (cpu_ms, runq_wait_ms, threads) = match (raw.sched_before, raw.sched_after) {
        (Some(a), Some(b)) => (
            Some(b.run_ns.saturating_sub(a.run_ns) as f64 / 1e6),
            Some(b.wait_ns.saturating_sub(a.wait_ns) as f64 / 1e6),
            Some(b.threads),
        ),
        _ => (None, None, None),
    };

    TrialMetrics {
        audio_s,
        wall_ms,
        rtfx_wall: if wall_ms > 0.0 {
            audio_s * 1000.0 / wall_ms
        } else {
            0.0
        },
        rtf_wall: if audio_s > 0.0 {
            wall_ms / 1000.0 / audio_s
        } else {
            f64::INFINITY
        },
        ttfa_ms,
        t_first_200ms_audio_ms: t_first_200,
        lead_silence_ms,
        audible_ttfa_ms,
        chunk_margin_ms,
        underruns,
        n_chunks: raw.chunks.len(),
        cpu_ms,
        runq_wait_ms,
        threads,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn chunk(seq: u32, n: u64, t_ms: u64) -> ChunkArrival {
        ChunkArrival {
            seq,
            n_samples: n,
            t_arrive_ns: 1_000_000_000 + t_ms * 1_000_000,
            child_t_ns: None,
            extra: Map::new(),
        }
    }

    /// 48 kHz, three 100 ms chunks arriving at 10 / 20 / 150 ms; audio starts 120 ms in.
    fn raw_fixture() -> TrialRaw {
        let mut pcm = vec![0i16; 5760]; // 120 ms silence
        pcm.extend(std::iter::repeat_n(4000i16, 14_400 - 5760));
        TrialRaw {
            t0_ns: 1_000_000_000,
            t_first_pcm_ns: Some(1_010_000_000),
            t_done_ns: 1_150_000_000,
            chunks: vec![chunk(0, 4800, 10), chunk(1, 4800, 20), chunk(2, 4800, 150)],
            pcm,
            done_extra: Map::new(),
            sched_before: Some(ProcSched {
                run_ns: 0,
                wait_ns: 0,
                threads: 1,
            }),
            sched_after: Some(ProcSched {
                run_ns: 140_000_000,
                wait_ns: 300_000,
                threads: 1,
            }),
        }
    }

    #[test]
    fn wall_clock_definitions() {
        let m = analyze(&raw_fixture(), 48_000);
        assert!((m.audio_s - 0.3).abs() < 1e-12);
        assert!((m.wall_ms - 150.0).abs() < 1e-9);
        assert!((m.rtfx_wall - 2.0).abs() < 1e-9);
        assert!((m.rtf_wall - 0.5).abs() < 1e-9);
        assert_eq!(m.ttfa_ms, Some(10.0));
        // 200 ms of audio is complete only when the second chunk lands.
        assert_eq!(m.t_first_200ms_audio_ms, Some(20.0));
        assert_eq!(m.cpu_ms, Some(140.0));
        assert_eq!(m.runq_wait_ms, Some(0.3));
    }

    #[test]
    fn audible_first_audio_is_simulated_playback() {
        let m = analyze(&raw_fixture(), 48_000);
        let lead = m.lead_silence_ms.expect("lead");
        assert!((115.0..=120.0).contains(&lead), "{lead}");
        // Onset lies in chunk 1 (arrived at 20 ms); playback reaches it at 10 ms + lead.
        assert_eq!(m.audible_ttfa_ms, Some(10.0 + lead));
    }

    #[test]
    fn audible_first_audio_waits_for_a_late_onset_chunk() {
        let mut raw = raw_fixture();
        // The chunk holding the onset arrives late (400 ms): playback cannot be earlier.
        raw.chunks[1].t_arrive_ns = 1_400_000_000;
        raw.chunks[2].t_arrive_ns = 1_410_000_000;
        raw.t_done_ns = 1_410_000_000;
        let m = analyze(&raw, 48_000);
        assert_eq!(m.audible_ttfa_ms, Some(400.0));
    }

    #[test]
    fn chunk_margins_and_underruns() {
        let m = analyze(&raw_fixture(), 48_000);
        // chunk 1 deadline = 10 + 100 = 110 ms, arrived 20 -> +90; chunk 2 deadline 210, arrived 150 -> +60.
        assert_eq!(m.chunk_margin_ms, vec![90.0, 60.0]);
        assert_eq!(m.underruns, 0);
        let mut late = raw_fixture();
        late.chunks[2].t_arrive_ns = 1_260_000_000;
        late.t_done_ns = 1_260_000_000;
        let m = analyze(&late, 48_000);
        assert_eq!(m.chunk_margin_ms, vec![90.0, -50.0]);
        assert_eq!(m.underruns, 1);
    }

    #[test]
    fn silence_has_no_audible_onset() {
        let mut raw = raw_fixture();
        raw.pcm = vec![0; 14_400];
        let m = analyze(&raw, 48_000);
        assert_eq!(m.lead_silence_ms, None);
        assert_eq!(m.audible_ttfa_ms, None);
    }
}
