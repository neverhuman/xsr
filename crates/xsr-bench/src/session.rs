//! One measurement session: preflight, placement, warm blocks with energy, cold starts.
//!
//! Block shape (energy is only ever taken over a whole block, never a single short trial):
//!
//! ```text
//! canary │ idle window │ K trials back to back │ idle window
//!        b0            m0                      m1            b3      (probe marks)
//! ```
//!
//! The host is shared, so a core that was quiet at the scan does not stay quiet.  Before a block
//! starts, its leading idle window is checked: if another tenant's task has settled on the core
//! or its SMT sibling (busy above [`SessionConfig::move_busy`]), the block is not run there — the
//! adapter is moved to a freshly scanned core first.  That decision uses contamination signals
//! only, is taken before any trial of the block exists, and every move is recorded.  Short blips
//! do not trigger a move: cores differ by several percent in energy per unit of work, so moving
//! has a cost, and a blip in an idle window says little about the block that follows.
//!
//! Idle power is estimated for the whole session, not per block: on a shared host most idle
//! windows contain a little foreign activity, so the mean of the two windows around a block is
//! noisy and biased upward.  The **idle floor** is the lowest rate seen in any idle window whose
//! core and sibling were verifiably idle; energy cannot be under-counted, so the cleanest window
//! is the best estimate, and any error makes the reported net energy larger, never smaller.

use std::collections::BTreeMap;
use std::io::{self, Write};
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::time::Duration;

use serde_json::{json, Map, Value};

use crate::energy::apple_rusage::{self, ProcessEnergy};
use crate::host::{self, CpuTimes};
use crate::pin;
use crate::probe::{self, ProbeClient, ProbeSample};
use crate::prompts::PromptSet;
use crate::reject::{self, BlockSignals, Reason, Rules};
use crate::runner::{self, Adapter, AdapterSpec, TrialMetrics};
use crate::stats;

/// Background sampling period of the energy probe.  Each read of a core's register interrupts
/// that core, so this is kept as long as wrap safety allows: the 32-bit package counter needs
/// minutes to wrap even at 300 W.
pub const PROBE_PERIOD: Duration = Duration::from_secs(2);

#[derive(Debug, Clone)]
pub struct SessionConfig {
    pub engine_id: String,
    pub adapter: AdapterSpec,
    pub load_params: Value,
    pub prompts: PromptSet,
    pub prompts_sha256: String,
    pub prompts_path: String,
    pub buckets: Vec<String>,
    /// Minimum warm trials attempted per bucket.
    pub trials_per_bucket: usize,
    /// Minimum energy blocks per bucket.
    pub min_blocks: usize,
    pub warmups: usize,
    /// Minimum active duration of a block, seconds.
    pub min_block_s: f64,
    /// Idle window on each side of a block, seconds.
    pub baseline_s: f64,
    pub cold_starts: usize,
    pub seed: u32,
    /// `None` = scan for the quietest core and move when it becomes contaminated.
    pub cpu: Option<u32>,
    pub scan_s: f64,
    /// Upper bound on moves to a fresh core in one session.
    pub max_moves: usize,
    /// Busy fraction of the core or its sibling, over the leading idle window, above which a
    /// foreign task is considered settled there and the adapter moves.
    pub move_busy: f64,
    pub energy: bool,
    pub canary: bool,
    pub rules: Rules,
    /// Refuse to start above this whole-node busy fraction.
    pub max_node_busy: f64,
    /// Refuse to start below this much available memory.
    pub min_mem_available_gb: f64,
    pub ready_timeout_s: u64,
    pub out_dir: PathBuf,
}

#[derive(Debug, Clone)]
pub struct TrialRecord {
    pub bucket: String,
    pub block: usize,
    /// Position inside its block; 0 follows an idle window.
    pub pos_in_block: usize,
    pub prompt_id: String,
    pub prompt_idx: usize,
    pub text_chars: usize,
    pub metrics: TrialMetrics,
    pub self_reported: Map<String, Value>,
    pub rejected: Vec<Reason>,
}

/// One idle window next to a block.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct IdleWindow {
    pub core_w: Option<f64>,
    pub pkg_w: Option<f64>,
    pub core_busy: Option<f64>,
    pub sibling_busy: Option<f64>,
}

impl IdleWindow {
    /// True when both hardware threads of the core were observed idle for the whole window.
    pub fn clean(&self, rules: &Rules) -> bool {
        self.core_busy.is_some_and(|b| b <= rules.sibling_busy_max)
            && self
                .sibling_busy
                .is_none_or(|b| b <= rules.sibling_busy_max)
    }

    fn to_json(self) -> Value {
        json!({
            "core_w": self.core_w, "pkg_w": self.pkg_w,
            "core_busy": self.core_busy, "sibling_busy": self.sibling_busy,
        })
    }
}

/// The counter behind a session's block energies.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EnergyMethod {
    /// Privileged per-core MSR probe; idle power is subtracted.
    AmdMsr,
    /// macOS `proc_pid_rusage`, the adapter process only; nothing is subtracted.
    AppleRusage,
}

#[derive(Debug, Clone)]
pub struct BlockRecord {
    pub bucket: String,
    pub index: usize,
    /// Logical CPU the adapter ran on during this block.
    pub cpu: u32,
    pub n_trials: usize,
    pub active_s: f64,
    pub audio_s: f64,
    pub chars: usize,
    pub signals: BlockSignals,
    pub idle_pre: IdleWindow,
    pub idle_post: IdleWindow,
    /// Core joules over the active window.
    pub core_j_gross: Option<f64>,
    /// Package joules over the active window.
    pub pkg_j: Option<f64>,
    /// Performance-core share of `core_j_gross` (macOS per-process counter only).
    pub pcore_j: Option<f64>,
    pub runq_wait_ms: f64,
    /// Reasons that invalidate the block's timings and energy.
    pub rejected: Vec<Reason>,
    /// True when the energy of this block may be used.
    pub energy_ok: bool,
    pub energy_note: Option<&'static str>,
}

#[derive(Debug, Clone)]
pub struct ColdStart {
    pub exec_to_imports_ms: Option<f64>,
    pub exec_to_ready_ms: f64,
    pub exec_to_first_pcm_ms: Option<f64>,
    pub exec_to_done_ms: f64,
    pub peak_rss_kb: Option<u64>,
}

/// A move of the adapter to a fresh core, decided before the block it precedes.
#[derive(Debug, Clone, PartialEq)]
pub struct Move {
    pub before_block: usize,
    pub from_cpu: u32,
    pub to_cpu: u32,
    pub core_busy: Option<f64>,
    pub sibling_busy: Option<f64>,
}

#[derive(Debug, Clone)]
pub struct Placement {
    /// Core the session started on.
    pub cpu: u32,
    pub siblings: Vec<u32>,
    pub l3_group: Vec<u32>,
    pub harness_cpus: Vec<u32>,
    pub group_busy_at_scan: Option<f64>,
    pub method: &'static str,
    pub moves: Vec<Move>,
}

#[derive(Debug, Clone)]
pub struct SessionResult {
    pub trials: Vec<TrialRecord>,
    pub blocks: Vec<BlockRecord>,
    pub cold: Vec<ColdStart>,
    pub placement: Placement,
    pub ready: runner::ReadyInfo,
    pub load_ms: f64,
    pub imports_ms: Option<f64>,
    pub rss_after_load_kb: Option<u64>,
    pub peak_rss_kb: Option<u64>,
    pub node_busy_at_start: Option<f64>,
    pub loadavg_at_start: Option<(f64, f64, f64)>,
    pub energy_available: bool,
    /// Which counter produced the block energies.
    pub energy_method: EnergyMethod,
    pub energy_unavailable_reason: Option<String>,
    pub probe_background_samples: usize,
    pub session_freq_median: Option<f64>,
    pub session_canary_median: Option<f64>,
    pub canary_iters: Option<u64>,
    pub invalid: bool,
    pub raw_path: PathBuf,
    pub raw_sha256: String,
    pub started_unix_s: u64,
    pub duration_s: f64,
}

/// Idle power of the measured cores over a session.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IdleFloor {
    /// Lowest rate among clean idle windows, watts.
    pub floor_w: f64,
    /// Median rate among clean idle windows (shows how much foreign activity they hold).
    pub clean_median_w: f64,
    pub clean_windows: usize,
    pub windows: usize,
}

/// Estimate the idle floor from every idle window of the session.
pub fn idle_floor(blocks: &[BlockRecord], rules: &Rules) -> Option<IdleFloor> {
    let all: Vec<&IdleWindow> = blocks
        .iter()
        .flat_map(|b| [&b.idle_pre, &b.idle_post])
        .filter(|w| w.core_w.is_some())
        .collect();
    let clean: Vec<f64> = all
        .iter()
        .filter(|w| w.clean(rules))
        .filter_map(|w| w.core_w)
        .collect();
    let floor_w = clean.iter().copied().fold(f64::INFINITY, f64::min);
    Some(IdleFloor {
        floor_w: floor_w.is_finite().then_some(floor_w)?,
        clean_median_w: stats::median(&clean)?,
        clean_windows: clean.len(),
        windows: all.len(),
    })
}

fn err(msg: impl Into<String>) -> io::Error {
    io::Error::other(msg.into())
}

/// Run `xsr-bench canary` pinned to `cpu`; returns the printed number.
fn run_pinned_self(cpu: u32, args: &[String]) -> io::Result<u64> {
    let exe = std::env::current_exe()?;
    let mut cmd = Command::new(exe);
    cmd.args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null());
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::process::CommandExt;
        // SAFETY: runs in the forked child before exec; only a system call on a stack mask.
        unsafe {
            cmd.pre_exec(move || {
                let mut set: libc::cpu_set_t = std::mem::zeroed();
                libc::CPU_ZERO(&mut set);
                libc::CPU_SET(cpu as usize, &mut set);
                if libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set) != 0 {
                    return Err(io::Error::last_os_error());
                }
                Ok(())
            });
        }
    }
    #[cfg(not(target_os = "linux"))]
    let _ = cpu;
    let out = cmd.output()?;
    String::from_utf8_lossy(&out.stdout)
        .trim()
        .parse()
        .map_err(|e| err(format!("canary output: {e}")))
}

fn cpu_times(snapshot: &BTreeMap<Option<u32>, CpuTimes>, cpu: u32) -> Option<CpuTimes> {
    snapshot.get(&Some(cpu)).copied()
}

struct Mark {
    t_ns: u64,
    probe: Option<ProbeSample>,
    rusage: Option<ProcessEnergy>,
    stat: BTreeMap<Option<u32>, CpuTimes>,
}

fn mark(probe: &mut Option<ProbeClient>, apple_pid: Option<i32>) -> Mark {
    let sample = probe.as_mut().and_then(|p| p.mark().ok());
    Mark {
        t_ns: crate::energy::monotonic_ns(),
        probe: sample,
        rusage: apple_pid.and_then(|pid| apple_rusage::read(pid).ok()),
        stat: host::read_proc_stat(),
    }
}

fn busy_between(a: &Mark, b: &Mark, cpu: u32) -> Option<f64> {
    cpu_times(&b.stat, cpu)?.busy_fraction_since(&cpu_times(&a.stat, cpu)?)
}

fn irq_between(a: &Mark, b: &Mark, cpu: u32) -> Option<f64> {
    cpu_times(&b.stat, cpu)?.irq_fraction_since(&cpu_times(&a.stat, cpu)?)
}

fn probe_delta(a: &Mark, b: &Mark, cpu: u32) -> Option<probe::ProbeDelta> {
    probe::delta(a.probe.as_ref()?, b.probe.as_ref()?, cpu)
}

/// Active-window energy of the adapter process: seconds, joules and the performance-core joules.
fn rusage_delta(a: &Mark, b: &Mark) -> Option<(f64, f64, f64)> {
    let (x, y) = (a.rusage.as_ref()?, b.rusage.as_ref()?);
    let seconds = b.t_ns.checked_sub(a.t_ns)? as f64 / 1e9;
    let (j, pj) = (y.energy_j - x.energy_j, y.pcore_energy_j - x.pcore_energy_j);
    (seconds > 0.0 && j >= 0.0 && pj >= 0.0).then_some((seconds, j, pj))
}

/// The core the adapter currently runs on.
#[derive(Debug, Clone)]
struct Site {
    cpu: u32,
    siblings: Vec<u32>,
}

impl Site {
    fn new(cpu: u32) -> Self {
        Self {
            cpu,
            siblings: host::smt_siblings(cpu)
                .into_iter()
                .filter(|&c| c != cpu)
                .collect(),
        }
    }

    fn sibling_busy(&self, a: &Mark, b: &Mark) -> Option<f64> {
        self.siblings
            .iter()
            .filter_map(|&s| busy_between(a, b, s))
            .fold(None, |acc: Option<f64>, v| {
                Some(acc.map_or(v, |x| x.max(v)))
            })
    }

    fn idle_window(&self, a: &Mark, b: &Mark) -> IdleWindow {
        let d = probe_delta(a, b, self.cpu).filter(|d| d.seconds > 0.0);
        IdleWindow {
            core_w: d.map(|d| d.core_j / d.seconds),
            pkg_w: d.map(|d| d.pkg_j / d.seconds),
            core_busy: busy_between(a, b, self.cpu),
            sibling_busy: self.sibling_busy(a, b),
        }
    }
}

fn unix_now() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// `(whole-node busy fraction, load averages)` at the start of a session.
pub type HostLoad = (Option<f64>, Option<(f64, f64, f64)>);

/// Check the node may take a measurement at all.
pub fn preflight(cfg: &SessionConfig) -> io::Result<HostLoad> {
    let busy = host::node_busy_fraction(Duration::from_millis(1000));
    if let Some(b) = busy {
        if b >= cfg.max_node_busy {
            return Err(err(format!(
                "node is {:.0} % busy (limit {:.0} %); not starting",
                b * 100.0,
                cfg.max_node_busy * 100.0
            )));
        }
    }
    if let Some(kb) = host::mem_available_kb() {
        let gb = kb as f64 / 1_048_576.0;
        if gb < cfg.min_mem_available_gb {
            return Err(err(format!(
                "only {gb:.1} GB available (floor {:.1} GB); not starting",
                cfg.min_mem_available_gb
            )));
        }
    }
    Ok((busy, host::loadavg()))
}

fn place(cfg: &SessionConfig) -> io::Result<Placement> {
    let (cpu, group_busy, harness_cpu) = match cfg.cpu {
        Some(cpu) => {
            // Explicit core: the harness goes to the first online CPU outside its L3 group.
            let group = host::l3_group(cpu);
            let other = host::online_cpus()
                .into_iter()
                .find(|c| !group.contains(c) && *c != 0)
                .unwrap_or(0);
            (cpu, None, other)
        }
        None => {
            let pick = host::pick_quiet_core(Duration::from_secs_f64(cfg.scan_s), &[])
                .ok_or_else(|| err("could not rank CPUs; pass --cpu N"))?;
            (pick.cpu, Some(pick.group_busy), pick.harness_cpu)
        }
    };
    let l3_group = host::l3_group(cpu);
    let harness_cpus: Vec<u32> = host::l3_group(harness_cpu)
        .into_iter()
        .filter(|c| !l3_group.contains(c))
        .collect();
    let method = match (cfg!(target_os = "linux"), cfg.cpu) {
        (true, Some(_)) => "sched_setaffinity_one_logical_cpu_fixed",
        (true, None) => "sched_setaffinity_one_logical_cpu_quietest_core",
        _ => "unpinned",
    };
    if cfg!(target_os = "linux") && !harness_cpus.is_empty() {
        pin::set_affinity(0, &harness_cpus)?;
    }
    Ok(Placement {
        cpu,
        siblings: Site::new(cpu).siblings,
        l3_group,
        harness_cpus,
        group_busy_at_scan: group_busy,
        method,
        moves: Vec::new(),
    })
}

fn trial_json(t: &TrialRecord) -> Value {
    let m = &t.metrics;
    json!({
        "type": "trial", "bucket": t.bucket, "block": t.block, "pos_in_block": t.pos_in_block,
        "prompt_id": t.prompt_id,
        "text_chars": t.text_chars, "audio_s": m.audio_s, "wall_ms": m.wall_ms,
        "rtfx_wall": m.rtfx_wall, "rtf_wall": m.rtf_wall, "ttfa_ms": m.ttfa_ms,
        "t_first_200ms_audio_ms": m.t_first_200ms_audio_ms,
        "lead_silence_ms": m.lead_silence_ms, "audible_ttfa_ms": m.audible_ttfa_ms,
        "n_chunks": m.n_chunks, "chunk_margin_ms": m.chunk_margin_ms, "underruns": m.underruns,
        "cpu_ms": m.cpu_ms, "runq_wait_ms": m.runq_wait_ms, "threads": m.threads,
        "self_reported": t.self_reported,
        "rejected": t.rejected.iter().map(Reason::label).collect::<Vec<_>>(),
    })
}

fn block_json(b: &BlockRecord) -> Value {
    let mut v = json!({
        "type": "block", "bucket": b.bucket, "index": b.index, "cpu": b.cpu,
        "n_trials": b.n_trials,
        "active_s": b.active_s, "audio_s": b.audio_s, "chars": b.chars,
        "sibling_busy": b.signals.sibling_busy, "irq_share": b.signals.irq_share,
        "freq_ratio": b.signals.freq_ratio, "canary_ms": b.signals.canary_ms,
        "idle_pre": b.idle_pre.to_json(), "idle_post": b.idle_post.to_json(),
        "core_j_gross": b.core_j_gross, "pkg_j": b.pkg_j,
        "runq_wait_ms": b.runq_wait_ms,
        "rejected": b.rejected.iter().map(Reason::label).collect::<Vec<_>>(),
        "energy_ok": b.energy_ok, "energy_note": b.energy_note,
    });
    if let (Some(pj), Value::Object(m)) = (b.pcore_j, &mut v) {
        m.insert("pcore_j".into(), pj.into());
    }
    v
}

fn start_probe(cfg: &SessionConfig, cpu: u32) -> (Option<ProbeClient>, Option<String>) {
    if !cfg.energy {
        return (None, Some("disabled by --no-energy".to_string()));
    }
    match ProbeClient::start(&[cpu], PROBE_PERIOD, false) {
        Ok(p) => (Some(p), None),
        Err(e) => {
            eprintln!("[xsr-bench] energy unavailable: {e}");
            (None, Some(e.to_string()))
        }
    }
}

/// Run the whole session.  Progress goes to stderr; the raw log is written under `out_dir`.
pub fn run(cfg: &SessionConfig) -> io::Result<SessionResult> {
    let t_session = crate::energy::monotonic_ns();
    let started_unix_s = unix_now();
    std::fs::create_dir_all(&cfg.out_dir)?;
    let (node_busy, loadavg) = preflight(cfg)?;
    let mut placement = place(cfg)?;
    let mut site = Site::new(placement.cpu);
    eprintln!(
        "[xsr-bench] {}: cpu {} (siblings {:?}, L3 {:?}), harness on {:?}",
        cfg.engine_id, site.cpu, site.siblings, placement.l3_group, placement.harness_cpus
    );

    let (mut probe, mut energy_unavailable_reason) = start_probe(cfg, site.cpu);
    let mut probe_background_samples = 0usize;

    let mut spec = cfg.adapter.clone();
    spec.pin_cpu = Some(site.cpu);
    let ready_timeout = Duration::from_secs(cfg.ready_timeout_s);
    let mut adapter = Adapter::spawn(&spec, cfg.load_params.clone(), ready_timeout)?;
    // Without the MSR probe on macOS, fall back to the adapter's own per-process counter.
    let apple_pid = (cfg.energy && probe.is_none() && cfg!(target_os = "macos"))
        .then(|| adapter.pid() as i32)
        .filter(|&pid| apple_rusage::read(pid).is_ok());
    if apple_pid.is_some() {
        energy_unavailable_reason = None;
    }
    let sr = adapter.ready.sample_rate;
    let load_ms = (adapter.startup.ready_ns - adapter.startup.spawn_ns) as f64 / 1e6;
    let imports_ms = adapter
        .startup
        .imports_done_ns
        .map(|t| (t - adapter.startup.spawn_ns) as f64 / 1e6);
    let rss_after_load_kb = host::rss_kb(adapter.pid());
    eprintln!("[xsr-bench] ready in {load_ms:.0} ms, {sr} Hz");

    let canary_iters = if cfg.canary {
        run_pinned_self(
            site.cpu,
            &["canary".into(), "--calibrate-ms".into(), "100".into()],
        )
        .ok()
    } else {
        None
    };

    let mut trials: Vec<TrialRecord> = Vec::new();
    let mut blocks: Vec<BlockRecord> = Vec::new();
    let mut block_counter = 0usize;
    let baseline = Duration::from_secs_f64(cfg.baseline_s);

    for bucket_name in &cfg.buckets {
        let bucket = cfg
            .prompts
            .bucket(bucket_name)
            .ok_or_else(|| err(format!("no bucket '{bucket_name}' in the prompt set")))?
            .clone();
        if bucket.prompts.is_empty() {
            return Err(err(format!("bucket '{bucket_name}' is empty")));
        }
        // Warm-ups go through the same request path and are discarded; the last one sizes blocks.
        let mut pilot_wall_ms = 0.0;
        for w in 0..cfg.warmups.max(1) {
            let p = &bucket.prompts[w % bucket.prompts.len()];
            let raw = adapter.synth(&format!("warmup-{bucket_name}-{w}"), &p.text, cfg.seed)?;
            pilot_wall_ms = runner::analyze(&raw, sr).wall_ms;
        }
        let k = ((cfg.min_block_s * 1000.0 / pilot_wall_ms.max(0.01)).ceil() as usize).max(1);
        let n_blocks = cfg.min_blocks.max(cfg.trials_per_bucket.div_ceil(k)).max(1);
        eprintln!(
            "[xsr-bench] bucket {bucket_name}: pilot {pilot_wall_ms:.1} ms -> {n_blocks} blocks x {k} trials"
        );

        let mut next_prompt = 0usize;
        for _ in 0..n_blocks {
            // Canary, then the leading idle window; move to a fresh core while that window shows
            // the current one is in use by someone else.
            let (canary_ms, b0, m0) = loop {
                let canary_ms = match canary_iters {
                    Some(iters) => run_pinned_self(
                        site.cpu,
                        &["canary".into(), "--iters".into(), iters.to_string()],
                    )
                    .ok()
                    .map(|ns| ns as f64 / 1e6),
                    None => None,
                };
                let b0 = mark(&mut probe, apple_pid);
                std::thread::sleep(baseline);
                let m0 = mark(&mut probe, apple_pid);
                let window = site.idle_window(&b0, &m0);
                let may_move = cfg.cpu.is_none()
                    && cfg!(target_os = "linux")
                    && placement.moves.len() < cfg.max_moves;
                let settled = window.core_busy.is_some_and(|b| b > cfg.move_busy)
                    || window.sibling_busy.is_some_and(|b| b > cfg.move_busy);
                if !settled || !may_move {
                    break (canary_ms, b0, m0);
                }
                let mut exclude = placement.harness_cpus.clone();
                exclude.extend(host::l3_group(site.cpu));
                let Some(pick) = host::pick_quiet_core(Duration::from_secs(1), &exclude) else {
                    break (canary_ms, b0, m0);
                };
                pin::set_affinity_all_threads(adapter.pid(), &[pick.cpu])?;
                eprintln!(
                    "[xsr-bench] cpu {} in use by others (core {:.1} %, sibling {:.1} %): moving to cpu {}",
                    site.cpu,
                    window.core_busy.unwrap_or(0.0) * 100.0,
                    window.sibling_busy.unwrap_or(0.0) * 100.0,
                    pick.cpu
                );
                placement.moves.push(Move {
                    before_block: block_counter,
                    from_cpu: site.cpu,
                    to_cpu: pick.cpu,
                    core_busy: window.core_busy,
                    sibling_busy: window.sibling_busy,
                });
                site = Site::new(pick.cpu);
                if probe.is_some() {
                    probe_background_samples += probe.as_ref().map_or(0, ProbeClient::samples_seen);
                    probe = start_probe(cfg, site.cpu).0;
                }
                // Refill the new core's caches; discarded.
                let p = &bucket.prompts[0];
                adapter.synth(&format!("rewarm-{block_counter}"), &p.text, cfg.seed)?;
            };

            let first_trial = trials.len();
            let (mut audio_s, mut chars, mut wait_ms) = (0.0, 0usize, 0.0);
            for pos in 0..k {
                let idx = next_prompt % bucket.prompts.len();
                next_prompt += 1;
                let p = &bucket.prompts[idx];
                let id = format!("{}#{}", p.id, trials.len());
                let raw = adapter.synth(&id, &p.text, cfg.seed)?;
                let metrics = runner::analyze(&raw, sr);
                audio_s += metrics.audio_s;
                chars += p.chars;
                wait_ms += metrics.runq_wait_ms.unwrap_or(0.0);
                let rejected =
                    reject::trial_reasons(&cfg.rules, metrics.wall_ms, metrics.runq_wait_ms);
                trials.push(TrialRecord {
                    bucket: bucket_name.clone(),
                    block: block_counter,
                    pos_in_block: pos,
                    prompt_id: p.id.clone(),
                    prompt_idx: idx,
                    text_chars: p.chars,
                    metrics,
                    self_reported: raw.done_extra,
                    rejected,
                });
            }
            let m1 = mark(&mut probe, apple_pid);
            std::thread::sleep(baseline);
            let b3 = mark(&mut probe, apple_pid);

            let active = probe_delta(&m0, &m1, site.cpu);
            let apple = if apple_pid.is_some() {
                rusage_delta(&m0, &m1)
            } else {
                None
            };
            let signals = BlockSignals {
                sibling_busy: site.sibling_busy(&m0, &m1),
                irq_share: irq_between(&m0, &m1, site.cpu),
                freq_ratio: active.and_then(|d| d.freq_ratio),
                canary_ms,
            };
            let active_s = active
                .map(|d| d.seconds)
                .or(apple.map(|a| a.0))
                .unwrap_or_else(|| {
                    trials[first_trial..]
                        .iter()
                        .map(|t| t.metrics.wall_ms)
                        .sum::<f64>()
                        / 1000.0
                });
            let rejected = reject::block_reasons(&cfg.rules, &signals);
            for t in &mut trials[first_trial..] {
                for r in &rejected {
                    if !t.rejected.contains(r) {
                        t.rejected.push(*r);
                    }
                }
            }
            let wait_limit_ms =
                (cfg.rules.runq_wait_frac * active_s * 1000.0).max(cfg.rules.runq_wait_floor_ms);
            let (energy_ok, energy_note) = if active.is_none() && apple.is_none() {
                (false, Some("no_energy_reading"))
            } else if !rejected.is_empty() {
                (false, Some("block_rejected"))
            } else if wait_ms > wait_limit_ms {
                (false, Some("foreign_work_on_core"))
            } else {
                (true, None)
            };
            blocks.push(BlockRecord {
                bucket: bucket_name.clone(),
                index: block_counter,
                cpu: site.cpu,
                n_trials: k,
                active_s,
                audio_s,
                chars,
                signals,
                idle_pre: site.idle_window(&b0, &m0),
                idle_post: site.idle_window(&m1, &b3),
                core_j_gross: active.map(|d| d.core_j).or(apple.map(|a| a.1)),
                pkg_j: active.map(|d| d.pkg_j),
                pcore_j: apple.map(|a| a.2),
                runq_wait_ms: wait_ms,
                rejected,
                energy_ok,
                energy_note,
            });
            block_counter += 1;
        }
    }

    // Drift rules need the whole session.
    let freqs: Vec<f64> = blocks.iter().filter_map(|b| b.signals.freq_ratio).collect();
    let canaries: Vec<f64> = blocks.iter().filter_map(|b| b.signals.canary_ms).collect();
    let session_freq_median = stats::median(&freqs);
    let session_canary_median = stats::median(&canaries);
    for b in &mut blocks {
        let drift = reject::drift_reasons(
            &cfg.rules,
            &b.signals,
            session_freq_median,
            session_canary_median,
        );
        if drift.is_empty() {
            continue;
        }
        for t in trials.iter_mut().filter(|t| t.block == b.index) {
            for r in &drift {
                if !t.rejected.contains(r) {
                    t.rejected.push(*r);
                }
            }
        }
        b.rejected.extend(drift);
        if b.energy_ok {
            b.energy_ok = false;
            b.energy_note = Some("block_rejected");
        }
    }

    let peak_rss_kb = host::peak_rss_kb(adapter.pid());
    let ready = adapter.ready.clone();
    adapter.shutdown()?;

    let mut cold = Vec::new();
    let cold_prompt = cfg
        .prompts
        .bucket("M")
        .or_else(|| cfg.prompts.buckets.first())
        .and_then(|b| b.prompts.first())
        .cloned();
    if let Some(p) = cold_prompt {
        spec.pin_cpu = Some(site.cpu);
        for i in 0..cfg.cold_starts {
            let mut a = Adapter::spawn(&spec, cfg.load_params.clone(), ready_timeout)?;
            let spawn_ns = a.startup.spawn_ns;
            let raw = a.synth(&format!("cold-{i}"), &p.text, cfg.seed)?;
            let ms = |t: u64| (t - spawn_ns) as f64 / 1e6;
            cold.push(ColdStart {
                exec_to_imports_ms: a.startup.imports_done_ns.map(ms),
                exec_to_ready_ms: ms(a.startup.ready_ns),
                exec_to_first_pcm_ms: raw.t_first_pcm_ns.map(ms),
                exec_to_done_ms: ms(raw.t_done_ns),
                peak_rss_kb: host::peak_rss_kb(a.pid()),
            });
            a.shutdown()?;
        }
    }

    let attempted = trials.len();
    let rejected = trials.iter().filter(|t| !t.rejected.is_empty()).count();
    let invalid = reject::session_invalid(&cfg.rules, attempted, rejected);
    probe_background_samples += probe.as_ref().map_or(0, ProbeClient::samples_seen);
    let energy_available = blocks.iter().any(|b| b.core_j_gross.is_some());
    drop(probe);

    let raw_path = cfg.out_dir.join(format!("{}.trials.jsonl", cfg.engine_id));
    {
        let mut f = io::BufWriter::new(std::fs::File::create(&raw_path)?);
        let header = json!({
            "type": "session", "engine_id": cfg.engine_id, "started_unix_s": started_unix_s,
            "prompts_sha256": cfg.prompts_sha256, "seed": cfg.seed, "cpu": placement.cpu,
            "adapter_argv": cfg.adapter.argv,
        });
        writeln!(f, "{header}")?;
        for m in &placement.moves {
            let line = json!({
                "type": "move", "before_block": m.before_block, "from_cpu": m.from_cpu,
                "to_cpu": m.to_cpu, "core_busy": m.core_busy, "sibling_busy": m.sibling_busy,
            });
            writeln!(f, "{line}")?;
        }
        for b in &blocks {
            writeln!(f, "{}", block_json(b))?;
        }
        for t in &trials {
            writeln!(f, "{}", trial_json(t))?;
        }
        for (i, c) in cold.iter().enumerate() {
            let line = json!({
                "type": "cold_start", "index": i, "exec_to_imports_ms": c.exec_to_imports_ms,
                "exec_to_ready_ms": c.exec_to_ready_ms, "exec_to_first_pcm_ms": c.exec_to_first_pcm_ms,
                "exec_to_done_ms": c.exec_to_done_ms, "peak_rss_kb": c.peak_rss_kb,
            });
            writeln!(f, "{line}")?;
        }
        f.flush()?;
    }
    let raw_sha256 = crate::prompts::sha256_hex(&std::fs::read(&raw_path)?);

    Ok(SessionResult {
        trials,
        blocks,
        cold,
        placement,
        ready,
        load_ms,
        imports_ms,
        rss_after_load_kb,
        peak_rss_kb,
        node_busy_at_start: node_busy,
        loadavg_at_start: loadavg,
        energy_available,
        energy_method: if apple_pid.is_some() {
            EnergyMethod::AppleRusage
        } else {
            EnergyMethod::AmdMsr
        },
        energy_unavailable_reason,
        probe_background_samples,
        session_freq_median,
        session_canary_median,
        canary_iters,
        invalid,
        raw_path,
        raw_sha256,
        started_unix_s,
        duration_s: (crate::energy::monotonic_ns() - t_session) as f64 / 1e9,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn window(core_w: f64, core_busy: f64, sibling_busy: f64) -> IdleWindow {
        IdleWindow {
            core_w: Some(core_w),
            pkg_w: Some(240.0),
            core_busy: Some(core_busy),
            sibling_busy: Some(sibling_busy),
        }
    }

    fn block(index: usize, pre: IdleWindow, post: IdleWindow) -> BlockRecord {
        BlockRecord {
            bucket: "M".into(),
            index,
            cpu: 5,
            n_trials: 1,
            active_s: 2.0,
            audio_s: 10.0,
            chars: 100,
            signals: BlockSignals::default(),
            idle_pre: pre,
            idle_post: post,
            core_j_gross: Some(9.0),
            pkg_j: Some(500.0),
            pcore_j: None,
            runq_wait_ms: 0.0,
            rejected: Vec::new(),
            energy_ok: true,
            energy_note: None,
        }
    }

    #[test]
    fn idle_floor_is_the_cleanest_window() {
        let r = Rules::V1;
        let blocks = [
            block(0, window(0.80, 0.0, 0.0), window(0.06, 0.0, 0.0)),
            block(1, window(0.30, 0.01, 0.02), window(0.62, 0.0, 0.0)),
            // Busy windows never define the floor, however low their reading.
            block(2, window(0.01, 0.50, 0.0), window(0.02, 0.0, 1.0)),
        ];
        let f = idle_floor(&blocks, &r).expect("floor");
        assert_eq!(f.floor_w, 0.06);
        assert_eq!((f.clean_windows, f.windows), (4, 6));
        assert!((f.clean_median_w - 0.46).abs() < 1e-12);
    }

    #[test]
    fn no_clean_window_means_no_floor() {
        let r = Rules::V1;
        let blocks = [block(0, window(0.5, 0.10, 0.0), window(0.5, 0.0, 0.10))];
        assert_eq!(idle_floor(&blocks, &r), None);
        let unobserved = IdleWindow::default();
        assert!(!unobserved.clean(&r));
        assert_eq!(idle_floor(&[block(0, unobserved, unobserved)], &r), None);
    }

    #[test]
    fn a_core_without_a_sibling_can_still_be_clean() {
        let w = IdleWindow {
            core_w: Some(0.1),
            pkg_w: None,
            core_busy: Some(0.0),
            sibling_busy: None,
        };
        assert!(w.clean(&Rules::V1));
    }
}
