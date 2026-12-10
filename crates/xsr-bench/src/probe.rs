//! The privileged energy probe and its unprivileged client.
//!
//! `xsr-bench probe` is the only code that runs as root.  It opens `/dev/cpu/N/msr` read-only,
//! reads five allow-listed status registers, and prints time-stamped JSON lines.  It writes no
//! file and changes no machine state.  It answers two commands on stdin:
//!
//! * `s <tag>` — sample now and echo `<tag>` (used to bracket a block of trials exactly);
//! * `q` — exit (EOF does the same).
//!
//! Between commands it samples every `period`, which keeps the 32-bit counters unwrapped.

use std::collections::BTreeMap;
use std::io::{self, BufRead, BufReader, Write};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc;
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

use serde::{Deserialize, Serialize};

use crate::energy::amd_msr::AmdMsr;
use crate::energy::powercap::Powercap;
use crate::energy::{Domain, EnergySource};

/// One line of probe output.  Energy values are cumulative joules since the probe started.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProbeSample {
    pub t_ns: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tag: Option<String>,
    /// Per metered logical CPU: joules of its physical core.
    pub core_j: BTreeMap<String, f64>,
    pub pkg_j: f64,
    /// Cumulative APERF / MPERF of each metered logical CPU.
    pub aperf: BTreeMap<String, u64>,
    pub mperf: BTreeMap<String, u64>,
    /// Package joules from the powercap file, when `--powercap` was requested (cross-check of
    /// the unit and wrap arithmetic through an independent kernel path).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub powercap_pkg_j: Option<f64>,
}

impl ProbeSample {
    pub fn core_joules(&self, cpu: u32) -> Option<f64> {
        self.core_j.get(&cpu.to_string()).copied()
    }
}

/// Differences between two probe samples for one CPU.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ProbeDelta {
    pub seconds: f64,
    pub core_j: f64,
    pub pkg_j: f64,
    /// Effective frequency over nominal (ΔAPERF / ΔMPERF); `None` if the core never ran.
    pub freq_ratio: Option<f64>,
}

pub fn delta(a: &ProbeSample, b: &ProbeSample, cpu: u32) -> Option<ProbeDelta> {
    let key = cpu.to_string();
    let seconds = b.t_ns.checked_sub(a.t_ns)? as f64 / 1e9;
    let core_j = b.core_j.get(&key)? - a.core_j.get(&key)?;
    let pkg_j = b.pkg_j - a.pkg_j;
    let da = b.aperf.get(&key)?.wrapping_sub(*a.aperf.get(&key)?);
    let dm = b.mperf.get(&key)?.wrapping_sub(*a.mperf.get(&key)?);
    Some(ProbeDelta {
        seconds,
        core_j,
        pkg_j,
        freq_ratio: (dm > 0).then(|| da as f64 / dm as f64),
    })
}

enum Cmd {
    Sample(String),
    Quit,
}

/// Entry point of `xsr-bench probe`.  Runs until `q` or EOF on stdin.
pub fn serve(cpus: &[u32], period: Duration, with_powercap: bool) -> io::Result<()> {
    let mut msr = AmdMsr::open(cpus)?;
    let mut powercap = if with_powercap {
        Some(Powercap::open()?)
    } else {
        None
    };
    let (tx, rx) = mpsc::channel::<Cmd>();
    std::thread::Builder::new()
        .name("xsr-bench-probe-stdin".into())
        .spawn(move || {
            for line in io::stdin().lock().lines() {
                let Ok(line) = line else { break };
                let line = line.trim();
                let cmd = if line == "q" {
                    Cmd::Quit
                } else if let Some(tag) = line.strip_prefix("s ") {
                    Cmd::Sample(tag.trim().to_string())
                } else {
                    continue;
                };
                let quit = matches!(cmd, Cmd::Quit);
                if tx.send(cmd).is_err() || quit {
                    return;
                }
            }
            let _ = tx.send(Cmd::Quit);
        })?;

    let mut out = io::stdout().lock();
    let mut emit = |tag: Option<String>| -> io::Result<()> {
        let s = msr.sample()?;
        let mut core_j = BTreeMap::new();
        let mut aperf = BTreeMap::new();
        let mut mperf = BTreeMap::new();
        for &cpu in cpus {
            if let Some(j) = s.get(&Domain::Core(cpu)) {
                core_j.insert(cpu.to_string(), j);
            }
            let (a, m) = msr.perf_counters(cpu)?;
            aperf.insert(cpu.to_string(), a);
            mperf.insert(cpu.to_string(), m);
        }
        let powercap_pkg_j = match &mut powercap {
            Some(p) => p.sample()?.get(&Domain::Package),
            None => None,
        };
        let sample = ProbeSample {
            t_ns: s.t_ns,
            tag,
            core_j,
            pkg_j: s.get(&Domain::Package).unwrap_or(0.0),
            aperf,
            mperf,
            powercap_pkg_j,
        };
        let line = serde_json::to_string(&sample).map_err(io::Error::other)?;
        out.write_all(line.as_bytes())?;
        out.write_all(b"\n")?;
        out.flush()
    };
    emit(Some("start".into()))?;
    loop {
        match rx.recv_timeout(period) {
            Ok(Cmd::Sample(tag)) => emit(Some(tag))?,
            Ok(Cmd::Quit) | Err(mpsc::RecvTimeoutError::Disconnected) => return Ok(()),
            Err(mpsc::RecvTimeoutError::Timeout) => emit(None)?,
        }
    }
}

struct ClientState {
    tagged: Vec<ProbeSample>,
    n_samples: usize,
    closed: bool,
}

/// Unprivileged handle on a running probe.
pub struct ProbeClient {
    child: Child,
    stdin: Option<ChildStdin>,
    state: Arc<(Mutex<ClientState>, Condvar)>,
    next_tag: u64,
    pub via_sudo: bool,
}

#[cfg(unix)]
fn is_root() -> bool {
    // SAFETY: geteuid has no preconditions and cannot fail.
    unsafe { libc::geteuid() == 0 }
}

#[cfg(not(unix))]
fn is_root() -> bool {
    false
}

impl ProbeClient {
    /// Start the probe for `cpus`.  Runs it directly when already root, otherwise through
    /// `sudo -n` (which fails immediately rather than prompting).
    pub fn start(cpus: &[u32], period: Duration, with_powercap: bool) -> io::Result<Self> {
        let exe = std::env::current_exe()?;
        let cpu_list = cpus
            .iter()
            .map(u32::to_string)
            .collect::<Vec<_>>()
            .join(",");
        let via_sudo = !is_root();
        let mut cmd = if via_sudo {
            let mut c = Command::new("sudo");
            c.arg("-n").arg(&exe);
            c
        } else {
            Command::new(&exe)
        };
        cmd.arg("probe")
            .arg("--cpus")
            .arg(&cpu_list)
            .arg("--period-ms")
            .arg(period.as_millis().to_string());
        if with_powercap {
            cmd.arg("--powercap");
        }
        let mut child = cmd
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()?;
        let stdin = child.stdin.take();
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| io::Error::other("no probe stdout"))?;
        let state = Arc::new((
            Mutex::new(ClientState {
                tagged: Vec::new(),
                n_samples: 0,
                closed: false,
            }),
            Condvar::new(),
        ));
        let shared = Arc::clone(&state);
        std::thread::Builder::new()
            .name("xsr-bench-probe-client".into())
            .spawn(move || {
                for line in BufReader::new(stdout).lines() {
                    let Ok(line) = line else { break };
                    let Ok(sample) = serde_json::from_str::<ProbeSample>(&line) else {
                        continue;
                    };
                    let Ok(mut st) = shared.0.lock() else { return };
                    st.n_samples += 1;
                    if sample.tag.is_some() {
                        st.tagged.push(sample);
                        shared.1.notify_all();
                    }
                }
                if let Ok(mut st) = shared.0.lock() {
                    st.closed = true;
                    shared.1.notify_all();
                }
            })?;
        let mut this = Self {
            child,
            stdin,
            state,
            next_tag: 0,
            via_sudo,
        };
        // The probe announces itself with a "start" sample; without it there is no energy.
        if this.wait_tag("start", Duration::from_secs(5)).is_none() {
            let mut err = String::new();
            if let Some(mut e) = this.child.stderr.take() {
                use std::io::Read;
                let _ = this.child.kill();
                let _ = e.read_to_string(&mut err);
            }
            return Err(io::Error::other(format!(
                "energy probe did not start ({}): {}",
                if via_sudo { "via sudo -n" } else { "as root" },
                err.trim()
            )));
        }
        Ok(this)
    }

    fn wait_tag(&self, tag: &str, timeout: Duration) -> Option<ProbeSample> {
        let (lock, cond) = &*self.state;
        let mut st = lock.lock().ok()?;
        let deadline = std::time::Instant::now() + timeout;
        loop {
            if let Some(i) = st.tagged.iter().position(|s| s.tag.as_deref() == Some(tag)) {
                return Some(st.tagged.remove(i));
            }
            if st.closed {
                return None;
            }
            let left = deadline.checked_duration_since(std::time::Instant::now())?;
            st = cond.wait_timeout(st, left).ok()?.0;
        }
    }

    /// Sample every domain right now.
    pub fn mark(&mut self) -> io::Result<ProbeSample> {
        self.next_tag += 1;
        let tag = format!("m{}", self.next_tag);
        let stdin = self
            .stdin
            .as_mut()
            .ok_or_else(|| io::Error::other("probe stdin closed"))?;
        stdin.write_all(format!("s {tag}\n").as_bytes())?;
        stdin.flush()?;
        self.wait_tag(&tag, Duration::from_secs(3))
            .ok_or_else(|| io::Error::other("energy probe stopped answering"))
    }

    /// Background samples seen so far (proof that the counters were unwrapped continuously).
    pub fn samples_seen(&self) -> usize {
        self.state.0.lock().map(|s| s.n_samples).unwrap_or(0)
    }
}

impl Drop for ProbeClient {
    fn drop(&mut self) {
        if let Some(mut stdin) = self.stdin.take() {
            let _ = stdin.write_all(b"q\n");
            let _ = stdin.flush();
        }
        let _ = self.child.wait();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample(t_ns: u64, core: f64, pkg: f64, aperf: u64, mperf: u64) -> ProbeSample {
        ProbeSample {
            t_ns,
            tag: None,
            core_j: BTreeMap::from([("5".to_string(), core)]),
            pkg_j: pkg,
            aperf: BTreeMap::from([("5".to_string(), aperf)]),
            mperf: BTreeMap::from([("5".to_string(), mperf)]),
            powercap_pkg_j: None,
        }
    }

    #[test]
    fn deltas_and_effective_frequency() {
        let a = sample(1_000_000_000, 10.0, 1000.0, 1_000, 1_000);
        let b = sample(3_000_000_000, 22.0, 1500.0, 4_100, 3_000);
        let d = delta(&a, &b, 5).expect("delta");
        assert_eq!(d.seconds, 2.0);
        assert_eq!(d.core_j, 12.0);
        assert_eq!(d.pkg_j, 500.0);
        assert_eq!(d.freq_ratio, Some(1.55));
        assert_eq!(delta(&a, &b, 6), None);
        // A core that never left idle has no defined frequency.
        let idle = sample(4_000_000_000, 22.0, 1600.0, 4_100, 3_000);
        assert_eq!(delta(&b, &idle, 5).expect("delta").freq_ratio, None);
    }

    #[test]
    fn sample_json_round_trip() {
        let mut s = sample(42, 1.5, 9.25, 7, 8);
        s.tag = Some("m1".into());
        let line = serde_json::to_string(&s).expect("json");
        assert!(line.contains("\"tag\":\"m1\""));
        assert!(!line.contains("powercap"));
        let back: ProbeSample = serde_json::from_str(&line).expect("parse");
        assert_eq!(back, s);
        assert_eq!(back.core_joules(5), Some(1.5));
    }
}
