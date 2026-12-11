//! The `measurements[]` entry: one engine, one machine, one session, measured values only.
//!
//! Three headline energy metrics, all derived from the same joule count:
//!
//! * **J per audio-second** (numerically equal to Wh per audio-hour),
//! * **audio-hours per kWh** (`1000 / J per audio-second`),
//! * **J per 1,000 characters** of input text.

use serde_json::{json, Map, Value};

use crate::host;
use crate::reject::{self, Reason};
use crate::runner::SINGLE_THREAD_ENV;
use crate::session::{
    self, BlockRecord, EnergyMethod, IdleFloor, SessionConfig, SessionResult, TrialRecord,
};
use crate::stats::{self, Summary};

pub const SCHEMA: &str = "xsr.speed_energy_measurement/v1";

/// A package-differential figure is published only when its interval is tighter than this.
pub const PKG_CI_HALF_WIDTH_MAX: f64 = 0.15;
/// A block's package reading is unusable when its two idle baselines differ by more than this.
pub const PKG_BASELINE_MAX_DIFF_W: f64 = 2.0;

pub fn audio_hours_per_kwh(j_per_audio_s: f64) -> Option<f64> {
    (j_per_audio_s > 0.0).then(|| 1000.0 / j_per_audio_s)
}

fn summary_json(s: Option<Summary>) -> Value {
    s.map_or(Value::Null, |s| s.to_json())
}

fn accepted<'a>(
    trials: &'a [TrialRecord],
    bucket: Option<&'a str>,
) -> impl Iterator<Item = &'a TrialRecord> {
    trials
        .iter()
        .filter(move |t| t.rejected.is_empty() && bucket.is_none_or(|b| t.bucket == b))
}

fn collect(
    trials: &[TrialRecord],
    bucket: Option<&str>,
    f: impl Fn(&TrialRecord) -> Option<f64>,
) -> Vec<(usize, f64)> {
    accepted(trials, bucket)
        .filter_map(|t| f(t).map(|v| (t.prompt_idx, v)))
        .collect()
}

fn self_reported(t: &TrialRecord, key: &str) -> Option<f64> {
    t.self_reported.get(key).and_then(Value::as_f64)
}

/// Energy over a set of blocks.  Pooled ratios; intervals resample whole blocks, because a
/// block is the smallest unit energy is observed over.
#[derive(Debug, Clone, PartialEq)]
pub struct EnergySummary {
    pub blocks_total: usize,
    pub blocks_used: usize,
    pub active_s: f64,
    pub audio_s: f64,
    pub chars: usize,
    /// Core joules while synthesising, nothing subtracted.
    pub core_j_gross: f64,
    pub gross_j_per_audio_s: f64,
    pub gross_ci95: Option<(f64, f64)>,
    /// Gross minus the session idle floor times the active time; `None` without a floor.
    pub core_j_net: Option<f64>,
    pub net_j_per_audio_s: Option<f64>,
    pub net_ci95: Option<(f64, f64)>,
    /// Diagnostic: net of the mean of each block's own two idle windows.
    pub bracketed_j_per_audio_s: Option<f64>,
    pub active_core_w: f64,
    pub pkg: Option<PackageDifferential>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct PackageDifferential {
    pub blocks_used: usize,
    pub j_per_audio_s: f64,
    pub ci95: Option<(f64, f64)>,
    /// True when the interval is tight enough for the figure to be quoted.
    pub publishable: bool,
}

pub fn summarize_energy(
    blocks: &[&BlockRecord],
    floor: Option<IdleFloor>,
) -> Option<EnergySummary> {
    let used: Vec<(&BlockRecord, f64)> = blocks
        .iter()
        .filter(|b| b.energy_ok)
        .filter_map(|b| b.core_j_gross.map(|g| (*b, g)))
        .collect();
    let active_s: f64 = used.iter().map(|(b, _)| b.active_s).sum();
    let audio_s: f64 = used.iter().map(|(b, _)| b.audio_s).sum();
    if used.is_empty() || audio_s <= 0.0 || active_s <= 0.0 {
        return None;
    }
    let chars: usize = used.iter().map(|(b, _)| b.chars).sum();
    let gross: f64 = used.iter().map(|(_, g)| g).sum();
    let gross_obs: Vec<(usize, f64, f64)> =
        used.iter().map(|(b, g)| (b.index, *g, b.audio_s)).collect();
    let net_obs: Option<Vec<(usize, f64, f64)>> = floor.map(|f| {
        used.iter()
            .map(|(b, g)| (b.index, g - f.floor_w * b.active_s, b.audio_s))
            .collect()
    });
    let net = net_obs.as_ref().map(|o| o.iter().map(|x| x.1).sum::<f64>());
    // Diagnostic only: the per-block bracketing estimate, where both windows gave a reading.
    let bracketed: Vec<(f64, f64)> = used
        .iter()
        .filter_map(|(b, g)| {
            let idle = 0.5 * (b.idle_pre.core_w? + b.idle_post.core_w?);
            Some((g - idle * b.active_s, b.audio_s))
        })
        .collect();
    let bracketed_audio: f64 = bracketed.iter().map(|x| x.1).sum();
    // Package differential: same blocks, but only where the two idle windows agree.
    let mut pkg_obs = Vec::new();
    for (b, _) in &used {
        if let (Some(j), Some(pre), Some(post)) = (b.pkg_j, b.idle_pre.pkg_w, b.idle_post.pkg_w) {
            if (pre - post).abs() <= PKG_BASELINE_MAX_DIFF_W {
                pkg_obs.push((b.index, j - 0.5 * (pre + post) * b.active_s, b.audio_s));
            }
        }
    }
    let pkg = (!pkg_obs.is_empty()).then(|| {
        let j = pkg_obs.iter().map(|o| o.1).sum::<f64>() / pkg_obs.iter().map(|o| o.2).sum::<f64>();
        let ci95 = stats::bootstrap_ratio_ci_by_prompt(&pkg_obs, stats::BOOTSTRAP_SEED);
        let publishable =
            j > 0.0 && ci95.is_some_and(|(lo, hi)| (hi - lo) / 2.0 / j < PKG_CI_HALF_WIDTH_MAX);
        PackageDifferential {
            blocks_used: pkg_obs.len(),
            j_per_audio_s: j,
            ci95,
            publishable,
        }
    });
    Some(EnergySummary {
        blocks_total: blocks.len(),
        blocks_used: used.len(),
        active_s,
        audio_s,
        chars,
        core_j_gross: gross,
        gross_j_per_audio_s: gross / audio_s,
        gross_ci95: stats::bootstrap_ratio_ci_by_prompt(&gross_obs, stats::BOOTSTRAP_SEED),
        core_j_net: net,
        net_j_per_audio_s: net.map(|n| n / audio_s),
        net_ci95: net_obs
            .as_ref()
            .and_then(|o| stats::bootstrap_ratio_ci_by_prompt(o, stats::BOOTSTRAP_SEED)),
        bracketed_j_per_audio_s: (bracketed_audio > 0.0)
            .then(|| bracketed.iter().map(|x| x.0).sum::<f64>() / bracketed_audio),
        active_core_w: gross / active_s,
        pkg,
    })
}

fn per_1000_chars(joules: f64, chars: usize) -> Option<f64> {
    (chars > 0).then(|| joules * 1000.0 / chars as f64)
}

fn pair(ci: Option<(f64, f64)>) -> Option<Vec<f64>> {
    ci.map(|(a, b)| vec![a, b])
}

fn energy_json(e: Option<EnergySummary>, blocks_total: usize) -> Value {
    let Some(e) = e else {
        return json!({ "blocks_total": blocks_total, "blocks_used": 0 });
    };
    json!({
        "blocks_total": e.blocks_total,
        "blocks_used": e.blocks_used,
        "ci_unit": "block",
        "active_s": e.active_s,
        "audio_s": e.audio_s,
        "chars": e.chars,
        // Headline: net of the session idle floor.
        "j_per_audio_s": e.net_j_per_audio_s,
        "j_per_audio_s_ci95": pair(e.net_ci95),
        "audio_hours_per_kwh": e.net_j_per_audio_s.and_then(audio_hours_per_kwh),
        "j_per_1000_chars": e.core_j_net.and_then(|n| per_1000_chars(n, e.chars)),
        "core_j_net": e.core_j_net,
        "gross": {
            "core_j": e.core_j_gross,
            "j_per_audio_s": e.gross_j_per_audio_s,
            "j_per_audio_s_ci95": pair(e.gross_ci95),
            "audio_hours_per_kwh": audio_hours_per_kwh(e.gross_j_per_audio_s),
            "j_per_1000_chars": per_1000_chars(e.core_j_gross, e.chars),
        },
        "net_bracketed": {
            "j_per_audio_s": e.bracketed_j_per_audio_s,
            "note": "diagnostic: net of the mean of each block's own two idle windows; on a shared host those windows hold other tenants' activity, so this over-subtracts",
        },
        "active_core_w": e.active_core_w,
        "package_differential": e.pkg.map(|p| json!({
            "blocks_used": p.blocks_used,
            "j_per_audio_s": p.j_per_audio_s,
            "ci95": pair(p.ci95),
            "publishable": p.publishable,
            "rule": "blocks whose idle windows differ by more than 2 W are dropped; quoted only when the 95 % half-width is under 15 %",
        })),
    })
}

/// [`energy_json`] for the session's counter.  The macOS per-process counter has no idle
/// subtraction, so its headline is the gross figure and the idle-derived fields are dropped.
fn energy_json_for(
    method: EnergyMethod,
    e: Option<EnergySummary>,
    blocks: &[&BlockRecord],
) -> Value {
    let mut v = energy_json(e.clone(), blocks.len());
    let (EnergyMethod::AppleRusage, Some(e), Value::Object(m)) = (method, e, &mut v) else {
        return v;
    };
    m.insert("j_per_audio_s".into(), e.gross_j_per_audio_s.into());
    m.insert("j_per_audio_s_ci95".into(), json!(pair(e.gross_ci95)));
    m.insert(
        "audio_hours_per_kwh".into(),
        json!(audio_hours_per_kwh(e.gross_j_per_audio_s)),
    );
    m.insert(
        "j_per_1000_chars".into(),
        json!(per_1000_chars(e.core_j_gross, e.chars)),
    );
    for k in ["core_j_net", "net_bracketed", "package_differential"] {
        m.remove(k);
    }
    let pcore: f64 = blocks
        .iter()
        .filter(|b| b.energy_ok)
        .filter_map(|b| b.pcore_j)
        .sum();
    m.insert("pcore_j".into(), pcore.into());
    m.insert(
        "pcore_energy_share".into(),
        json!((e.core_j_gross > 0.0).then(|| pcore / e.core_j_gross)),
    );
    v
}

fn bucket_json(result: &SessionResult, name: &str, floor: Option<IdleFloor>) -> Value {
    let trials = &result.trials;
    let b = Some(name);
    let attempted = trials.iter().filter(|t| t.bucket == name).count();
    let n_accepted = accepted(trials, b).count();
    let margins: Vec<(usize, f64)> = accepted(trials, b)
        .flat_map(|t| {
            t.metrics
                .chunk_margin_ms
                .iter()
                .map(move |&m| (t.prompt_idx, m))
        })
        .collect();
    let underruns: usize = accepted(trials, b).map(|t| t.metrics.underruns).sum();
    let blocks: Vec<&BlockRecord> = result.blocks.iter().filter(|x| x.bucket == name).collect();
    json!({
        "n_attempted": attempted,
        "n_accepted": n_accepted,
        "text_chars": summary_json(stats::summarize(&collect(trials, b, |t| Some(t.text_chars as f64)))),
        "audio_s": summary_json(stats::summarize(&collect(trials, b, |t| Some(t.metrics.audio_s)))),
        "wall_ms": summary_json(stats::summarize(&collect(trials, b, |t| Some(t.metrics.wall_ms)))),
        "rtfx_wall": summary_json(stats::summarize(&collect(trials, b, |t| Some(t.metrics.rtfx_wall)))),
        "rtf_wall": summary_json(stats::summarize(&collect(trials, b, |t| Some(t.metrics.rtf_wall)))),
        "ttfa_ms": summary_json(stats::summarize(&collect(trials, b, |t| t.metrics.ttfa_ms))),
        "t_first_200ms_audio_ms": summary_json(stats::summarize(&collect(trials, b, |t| t.metrics.t_first_200ms_audio_ms))),
        "lead_silence_ms": summary_json(stats::summarize(&collect(trials, b, |t| t.metrics.lead_silence_ms))),
        "audible_ttfa_ms": summary_json(stats::summarize(&collect(trials, b, |t| t.metrics.audible_ttfa_ms))),
        "chunk_margin_ms": summary_json(stats::summarize(&margins)),
        "underruns": underruns,
        "cpu_over_wall": summary_json(stats::summarize(&collect(trials, b, |t| {
            t.metrics.cpu_ms.filter(|_| t.metrics.wall_ms > 0.0).map(|c| c / t.metrics.wall_ms)
        }))),
        "self_reported": {
            "note": "the adapter's own figures, for comparison only; never a headline",
            "rtfx_compute": summary_json(stats::summarize(&collect(trials, b, |t| {
                self_reported(t, "compute_ms").filter(|&c| c > 0.0).map(|c| t.metrics.audio_s * 1000.0 / c)
            }))),
            "compute_ms": summary_json(stats::summarize(&collect(trials, b, |t| self_reported(t, "compute_ms")))),
            "compute_ttfb_ms": summary_json(stats::summarize(&collect(trials, b, |t| self_reported(t, "compute_ttfb_ms")))),
        },
        "energy": energy_json_for(result.energy_method, summarize_energy(&blocks, floor), &blocks),
    })
}

fn git_head() -> (Option<String>, Option<bool>) {
    let run = |args: &[&str]| -> Option<String> {
        let out = std::process::Command::new("git").args(args).output().ok()?;
        out.status
            .success()
            .then(|| String::from_utf8_lossy(&out.stdout).trim().to_string())
    };
    let head = run(&["rev-parse", "HEAD"]);
    let dirty = run(&["status", "--porcelain", "--untracked-files=no"]).map(|s| !s.is_empty());
    (head, dirty)
}

fn median_of(values: impl Iterator<Item = f64>) -> Option<f64> {
    stats::median(&values.collect::<Vec<_>>())
}

/// Build the receipt entry for one finished session.
pub fn measurement(cfg: &SessionConfig, result: &SessionResult) -> Value {
    let trials = &result.trials;
    let attempted = trials.len();
    let rejected = trials.iter().filter(|t| !t.rejected.is_empty()).count();
    let mut by_reason: Map<String, Value> = Map::new();
    for reason in [
        Reason::RunQueueWait,
        Reason::SiblingBusy,
        Reason::IrqLoad,
        Reason::FrequencyDrift,
        Reason::CanaryDrift,
    ] {
        let n = trials
            .iter()
            .filter(|t| t.rejected.contains(&reason))
            .count();
        by_reason.insert(reason.label().into(), n.into());
    }
    let mut energy_notes: Map<String, Value> = Map::new();
    for b in &result.blocks {
        if let Some(note) = b.energy_note {
            let n = energy_notes.get(note).and_then(Value::as_u64).unwrap_or(0);
            energy_notes.insert(note.into(), (n + 1).into());
        }
    }

    let cpu_over_wall = median_of(
        accepted(trials, None)
            .filter(|t| t.metrics.wall_ms > 0.0)
            .filter_map(|t| t.metrics.cpu_ms.map(|c| c / t.metrics.wall_ms)),
    );
    let threads_max = trials.iter().filter_map(|t| t.metrics.threads).max();
    let single_thread = cpu_over_wall.map(|r| !reject::not_single_thread(&cfg.rules, r, 1.0));

    let floor = session::idle_floor(&result.blocks, &cfg.rules);
    let mut buckets = Map::new();
    for name in &cfg.buckets {
        buckets.insert(name.clone(), bucket_json(result, name, floor));
    }
    let all_blocks: Vec<&BlockRecord> = result.blocks.iter().collect();
    let pooled = summarize_energy(&all_blocks, floor);
    let pkg_w: Vec<f64> = result
        .blocks
        .iter()
        .filter(|b| b.active_s > 0.0)
        .filter_map(|b| b.pkg_j.map(|j| j / b.active_s))
        .collect();
    let mut cpus_used: Vec<u32> = result.blocks.iter().map(|b| b.cpu).collect();
    cpus_used.sort_unstable();
    cpus_used.dedup();

    let (git, dirty) = git_head();
    let cpu = result.placement.cpu;
    let cold = &result.cold;
    let apple = result.energy_method == EnergyMethod::AppleRusage;
    let source = if apple {
        crate::energy::apple_rusage::info()
    } else {
        crate::energy::amd_msr::source_info()
    };
    let energy = match (&pooled, result.energy_available) {
        (Some(_), true) => {
            let mut v = energy_json_for(result.energy_method, pooled.clone(), &all_blocks);
            if let Value::Object(m) = &mut v {
                m.insert("available".into(), true.into());
                m.insert("method".into(), source.method.into());
                if apple {
                    m.insert(
                        "scope".into(),
                        "the adapter process only, all cores it ran on, pooled over all buckets"
                            .into(),
                    );
                    m.insert("includes".into(), source.includes.into());
                    m.insert("excludes".into(), source.excludes.into());
                    m.insert("headline_basis".into(), "process_gross".into());
                    m.insert(
                        "note".into(),
                        "CPU-only per-process energy (proc_pid_rusage), not idle-subtracted; accuracy not documented by Apple".into(),
                    );
                    m.insert(
                        "blocks_excluded_by_reason".into(),
                        Value::Object(energy_notes),
                    );
                } else {
                    m.insert(
                    "scope".into(),
                    "one physical core (both SMT threads; the sibling is verified idle), pooled over all buckets".into(),
                );
                    m.insert("includes".into(), source.includes.into());
                    m.insert("excludes".into(), source.excludes.into());
                    m.insert("headline_basis".into(), "core_net_of_idle_floor".into());
                    m.insert(
                    "net_definition".into(),
                    "block core joules minus the session idle floor times the block duration; the floor is the lowest rate in any idle window whose core and SMT sibling were verifiably idle".into(),
                );
                    m.insert(
                        "idle".into(),
                        json!({
                            "floor_w": floor.map(|f| f.floor_w),
                            "clean_window_median_w": floor.map(|f| f.clean_median_w),
                            "clean_windows": floor.map(|f| f.clean_windows),
                            "windows": 2 * result.blocks.len(),
                            "window_s": cfg.baseline_s,
                        }),
                    );
                    m.insert(
                        "probe_background_samples".into(),
                        result.probe_background_samples.into(),
                    );
                    m.insert(
                        "blocks_excluded_by_reason".into(),
                        Value::Object(energy_notes),
                    );
                }
            }
            v
        }
        _ => json!({
            "available": false,
            "reason": result.energy_unavailable_reason.clone().unwrap_or_else(|| "no block passed the energy rules".into()),
            "blocks_total": all_blocks.len(),
            "blocks_excluded_by_reason": energy_notes,
        }),
    };

    json!({
        "schema": SCHEMA,
        "protocol": crate::PROTOCOL,
        "engine_id": cfg.engine_id,
        "valid": !result.invalid,
        "provenance": {
            "harness": "xsr-bench",
            "harness_version": env!("CARGO_PKG_VERSION"),
            "harness_git": git,
            "harness_git_dirty": dirty,
            "started_unix_s": result.started_unix_s,
            "duration_s": result.duration_s,
            "prompts": { "path": cfg.prompts_path, "sha256": cfg.prompts_sha256, "schema": cfg.prompts.schema },
            "adapter_protocol": crate::proto::PROTOCOL,
            "adapter_argv": cfg.adapter.argv,
            "adapter_env": cfg.adapter.env.iter().map(|(k, v)| format!("{k}={v}")).collect::<Vec<_>>(),
            "adapter_load_params": cfg.load_params,
            "adapter_config_sha256": result.ready.config_sha256,
            "adapter_ready": result.ready.extra,
            "model_files": result.ready.model_files,
            "sample_rate": result.ready.sample_rate,
            "streaming": result.ready.streaming,
            "first_chunk_granularity": result.ready.first_chunk_granularity,
            "seed": cfg.seed,
            "raw_trials": { "path": result.raw_path.display().to_string(), "sha256": result.raw_sha256 },
        },
        "platform": {
            "hostname": host::hostname(),
            "os": std::env::consts::OS,
            "arch": std::env::consts::ARCH,
            "kernel": host::kernel_release(),
            "cpu_model": host::cpu_model(),
            "logical_cpus": host::online_cpus().len(),
        },
        "placement": {
            "method": result.placement.method,
            "cpu": cpu,
            "smt_siblings": result.placement.siblings,
            "l3_group": result.placement.l3_group,
            "harness_cpus": result.placement.harness_cpus,
            "l3_group_busy_at_scan": result.placement.group_busy_at_scan,
            "cpus_used": cpus_used,
            "moves": result.placement.moves.iter().map(|m| json!({
                "before_block": m.before_block, "from_cpu": m.from_cpu, "to_cpu": m.to_cpu,
                "core_busy": m.core_busy, "sibling_busy": m.sibling_busy,
            })).collect::<Vec<_>>(),
            "move_busy_threshold": cfg.move_busy,
            "move_rule": "before a block, if its leading idle window shows the core or its SMT sibling busy above the threshold, the adapter is moved to a freshly scanned core and one discarded warm-up is run",
            "threads_requested": 1,
            "thread_env": SINGLE_THREAD_ENV.iter().map(|(k, v)| format!("{k}={v}")).collect::<Vec<_>>(),
            "threads_observed_max": threads_max,
            "cpu_over_wall_median": cpu_over_wall,
            "single_thread_verified": single_thread,
        },
        "operating_state": {
            "governor": host::governor(cpu),
            "scaling_driver": host::scaling_driver(cpu),
            "boost": host::boost_enabled(),
            "loadavg_at_start": result.loadavg_at_start.map(|(a, b, c)| vec![a, b, c]),
            "node_busy_at_start": result.node_busy_at_start,
            "effective_freq_ratio_median": result.session_freq_median,
            "effective_freq_note": "APERF/MPERF of the pinned CPU over each block: effective over nominal frequency while running",
            "canary_ms_median": result.session_canary_median,
            "canary_iters": result.canary_iters,
            "package_w_during_blocks": {
                "min": pkg_w.iter().copied().reduce(f64::min),
                "median": stats::median(&pkg_w),
                "max": pkg_w.iter().copied().reduce(f64::max),
            },
            "package_note": "whole-package power of every tenant while our blocks ran; energy per unit of work on one core shifts by several percent with it",
        },
        "rejection": {
            "rules_version": "v1",
            "rules": cfg.rules.to_json(),
            "attempted": attempted,
            "rejected": rejected,
            "by_reason": by_reason,
            "blocks": result.blocks.len(),
            "blocks_rejected": result.blocks.iter().filter(|b| !b.rejected.is_empty()).count(),
            "session_invalid": result.invalid,
        },
        "warm": {
            "warmups_discarded_per_bucket": cfg.warmups.max(1),
            "buckets": buckets,
        },
        "cold_start": {
            "n": cold.len(),
            "definition": "new process: exec to imports_done, ready, first PCM byte and completion of one M prompt; page cache warm",
            "exec_to_imports_ms_median": median_of(cold.iter().filter_map(|c| c.exec_to_imports_ms)),
            "exec_to_ready_ms_median": median_of(cold.iter().map(|c| c.exec_to_ready_ms)),
            "exec_to_first_pcm_ms_median": median_of(cold.iter().filter_map(|c| c.exec_to_first_pcm_ms)),
            "exec_to_done_ms_median": median_of(cold.iter().map(|c| c.exec_to_done_ms)),
            "peak_rss_kb_median": median_of(cold.iter().filter_map(|c| c.peak_rss_kb.map(|k| k as f64))),
        },
        "memory": {
            "method": "VmHWM / VmRSS of the adapter process from /proc/<pid>/status",
            "rss_after_load_kb": result.rss_after_load_kb,
            "peak_rss_kb": result.peak_rss_kb,
            "warm_session_load_ms": result.load_ms,
            "warm_session_imports_ms": result.imports_ms,
        },
        "energy": energy,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::reject::BlockSignals;
    use crate::session::IdleWindow;

    fn idle(core_w: f64, pkg_w: f64) -> IdleWindow {
        IdleWindow {
            core_w: Some(core_w),
            pkg_w: Some(pkg_w),
            core_busy: Some(0.0),
            sibling_busy: Some(0.0),
        }
    }

    fn block(index: usize, gross: f64, audio_s: f64, ok: bool) -> BlockRecord {
        BlockRecord {
            bucket: "M".into(),
            index,
            cpu: 5,
            n_trials: 4,
            active_s: 2.0,
            audio_s,
            chars: 400,
            signals: BlockSignals::default(),
            idle_pre: idle(0.1, 240.0),
            idle_post: idle(0.3, 241.0),
            core_j_gross: Some(gross),
            pkg_j: Some(500.0),
            pcore_j: None,
            runq_wait_ms: 0.0,
            rejected: Vec::new(),
            energy_ok: ok,
            energy_note: None,
        }
    }

    #[test]
    fn headline_metrics_are_consistent() {
        let b = [
            block(0, 20.4, 28.0, true),
            block(1, 22.4, 28.0, true),
            block(2, 99.0, 28.0, false),
        ];
        let refs: Vec<&BlockRecord> = b.iter().collect();
        let floor = session::idle_floor(&b, &crate::reject::Rules::V1);
        assert_eq!(floor.map(|f| f.floor_w), Some(0.1));
        let e = summarize_energy(&refs, floor).expect("energy");
        assert_eq!((e.blocks_total, e.blocks_used), (3, 2));
        assert!((e.gross_j_per_audio_s - 42.8 / 56.0).abs() < 1e-12);
        // Net of the 0.1 W floor over 2 s per block: 42.8 - 0.4 = 42.4 J.
        let net = e.net_j_per_audio_s.expect("net");
        assert!((net - 42.4 / 56.0).abs() < 1e-12);
        // The bracketing estimate subtracts the 0.2 W window mean instead: 42.8 - 0.8 = 42.0 J.
        let bracketed = e.bracketed_j_per_audio_s.expect("bracketed");
        assert!((bracketed - 42.0 / 56.0).abs() < 1e-12);
        assert!((e.active_core_w - 42.8 / 4.0).abs() < 1e-12);
        let ci = e.net_ci95.expect("ci");
        assert!(ci.0 <= net && net <= ci.1);
        let v = energy_json(Some(e), 3);
        assert!(
            (v["j_per_1000_chars"].as_f64().expect("chars") - 42.4 * 1000.0 / 800.0).abs() < 1e-9
        );
        // 0.75 J per audio-second is 0.75 Wh per audio-hour, i.e. 1333 audio-hours per kWh.
        let h = audio_hours_per_kwh(0.75).expect("hours");
        assert!((h - 1_333.333_333).abs() < 1e-3);
        assert_eq!(audio_hours_per_kwh(0.0), None);
    }

    #[test]
    fn without_an_idle_floor_only_gross_is_reported() {
        let b = [block(0, 20.4, 28.0, true)];
        let refs: Vec<&BlockRecord> = b.iter().collect();
        let e = summarize_energy(&refs, None).expect("energy");
        assert_eq!(e.net_j_per_audio_s, None);
        let v = energy_json(Some(e), 1);
        assert!(v["j_per_audio_s"].is_null());
        assert!(v["gross"]["j_per_audio_s"].as_f64().is_some());
    }

    #[test]
    fn package_differential_needs_agreeing_baselines() {
        let mut noisy = block(0, 20.4, 28.0, true);
        noisy.idle_post.pkg_w = Some(250.0);
        let refs = [&noisy];
        let e = summarize_energy(&refs, None).expect("energy");
        assert_eq!(e.pkg, None);

        let quiet = [block(0, 20.4, 28.0, true), block(1, 20.4, 28.0, true)];
        let refs: Vec<&BlockRecord> = quiet.iter().collect();
        let p = summarize_energy(&refs, None)
            .expect("energy")
            .pkg
            .expect("pkg");
        // 500 J - 240.5 W * 2 s = 19 J over 28 s of audio, in both blocks.
        assert!((p.j_per_audio_s - 19.0 / 28.0).abs() < 1e-12);
        assert!(p.publishable);
    }

    #[test]
    fn no_usable_block_means_no_energy_figure() {
        let b = [block(0, 1.0, 1.0, false)];
        let refs: Vec<&BlockRecord> = b.iter().collect();
        assert_eq!(summarize_energy(&refs, None), None);
        let v = energy_json(None, 1);
        assert_eq!(v["blocks_used"], 0);
        assert!(v.get("j_per_audio_s").is_none());
    }

    fn apple_block(index: usize, gross: f64, pcore: f64, ok: bool) -> BlockRecord {
        let none = IdleWindow {
            core_w: None,
            pkg_w: None,
            core_busy: None,
            sibling_busy: None,
        };
        BlockRecord {
            idle_pre: none,
            idle_post: none,
            pkg_j: None,
            pcore_j: Some(pcore),
            ..block(index, gross, 28.0, ok)
        }
    }

    #[test]
    fn apple_headline_is_gross_per_process_energy() {
        let b = [
            apple_block(0, 1.8, 1.5, true),
            apple_block(1, 2.0, 1.7, true),
            apple_block(2, 99.0, 90.0, false),
        ];
        let refs: Vec<&BlockRecord> = b.iter().collect();
        let e = summarize_energy(&refs, session::idle_floor(&b, &crate::reject::Rules::V1));
        let v = energy_json_for(EnergyMethod::AppleRusage, e, &refs);
        assert_eq!(
            (v["blocks_total"].as_u64(), v["blocks_used"].as_u64()),
            (Some(3), Some(2))
        );
        let per_s = 3.8 / 56.0;
        assert!((v["j_per_audio_s"].as_f64().expect("j") - per_s).abs() < 1e-12);
        assert_eq!(v["j_per_audio_s"], v["gross"]["j_per_audio_s"]);
        assert!(v["j_per_audio_s_ci95"].is_array());
        assert!((v["audio_hours_per_kwh"].as_f64().expect("h") - 1000.0 / per_s).abs() < 1e-9);
        // 800 characters over the two used blocks.
        assert!((v["j_per_1000_chars"].as_f64().expect("c") - 3.8 * 1000.0 / 800.0).abs() < 1e-9);
        assert!((v["pcore_j"].as_f64().expect("p") - 3.2).abs() < 1e-12);
        assert!((v["pcore_energy_share"].as_f64().expect("s") - 3.2 / 3.8).abs() < 1e-12);
        for k in ["core_j_net", "net_bracketed", "package_differential"] {
            assert!(v.get(k).is_none(), "{k}");
        }
    }

    #[test]
    fn msr_energy_json_is_unchanged_by_the_method_switch() {
        let b = [block(0, 20.4, 28.0, true), block(1, 22.4, 28.0, true)];
        let refs: Vec<&BlockRecord> = b.iter().collect();
        let floor = session::idle_floor(&b, &crate::reject::Rules::V1);
        let old = energy_json(summarize_energy(&refs, floor), refs.len());
        let new = energy_json_for(EnergyMethod::AmdMsr, summarize_energy(&refs, floor), &refs);
        assert_eq!(old, new);
    }

    #[test]
    fn apple_method_name_is_stable() {
        assert_eq!(
            crate::energy::apple_rusage::info().method,
            "apple_rusage_proc_pid_rusage_v6"
        );
    }
}
