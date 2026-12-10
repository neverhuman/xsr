//! Host facts and contamination signals, all read without privileges.
//!
//! Linux reads `/proc` and `/sys`; elsewhere every reader returns `None`/empty and the receipt
//! records the field as unknown instead of inventing a value.

use std::collections::BTreeMap;
use std::fs;

fn read_trim(path: &str) -> Option<String> {
    fs::read_to_string(path).ok().map(|s| s.trim().to_string())
}

/// Parse a kernel CPU list such as `4-7,68-71`.
pub fn parse_cpu_list(s: &str) -> Vec<u32> {
    let mut out = Vec::new();
    for part in s.trim().split(',').filter(|p| !p.is_empty()) {
        match part.split_once('-') {
            Some((a, b)) => {
                if let (Ok(a), Ok(b)) = (a.trim().parse::<u32>(), b.trim().parse::<u32>()) {
                    out.extend(a..=b);
                }
            }
            None => {
                if let Ok(v) = part.trim().parse::<u32>() {
                    out.push(v);
                }
            }
        }
    }
    out
}

pub fn cpu_model() -> Option<String> {
    let text = fs::read_to_string("/proc/cpuinfo").ok()?;
    text.lines()
        .find(|l| l.starts_with("model name"))
        .and_then(|l| l.split(':').nth(1))
        .map(|v| v.trim().to_string())
}

pub fn kernel_release() -> Option<String> {
    read_trim("/proc/sys/kernel/osrelease")
}

pub fn hostname() -> Option<String> {
    read_trim("/proc/sys/kernel/hostname")
}

pub fn online_cpus() -> Vec<u32> {
    read_trim("/sys/devices/system/cpu/online")
        .map(|s| parse_cpu_list(&s))
        .unwrap_or_default()
}

/// Logical CPUs sharing a physical core with `cpu` (includes `cpu`).
pub fn smt_siblings(cpu: u32) -> Vec<u32> {
    read_trim(&format!(
        "/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list"
    ))
    .map(|s| parse_cpu_list(&s))
    .unwrap_or_else(|| vec![cpu])
}

/// Logical CPUs sharing the last-level cache with `cpu` (includes `cpu`).
pub fn l3_group(cpu: u32) -> Vec<u32> {
    read_trim(&format!(
        "/sys/devices/system/cpu/cpu{cpu}/cache/index3/shared_cpu_list"
    ))
    .map(|s| parse_cpu_list(&s))
    .unwrap_or_else(|| smt_siblings(cpu))
}

pub fn governor(cpu: u32) -> Option<String> {
    read_trim(&format!(
        "/sys/devices/system/cpu/cpu{cpu}/cpufreq/scaling_governor"
    ))
}

pub fn scaling_driver(cpu: u32) -> Option<String> {
    read_trim(&format!(
        "/sys/devices/system/cpu/cpu{cpu}/cpufreq/scaling_driver"
    ))
}

pub fn scaling_cur_khz(cpu: u32) -> Option<u64> {
    read_trim(&format!(
        "/sys/devices/system/cpu/cpu{cpu}/cpufreq/scaling_cur_freq"
    ))?
    .parse()
    .ok()
}

pub fn boost_enabled() -> Option<bool> {
    read_trim("/sys/devices/system/cpu/cpufreq/boost").map(|s| s == "1")
}

pub fn loadavg() -> Option<(f64, f64, f64)> {
    let s = read_trim("/proc/loadavg")?;
    let mut it = s.split_whitespace().map(|v| v.parse::<f64>());
    Some((it.next()?.ok()?, it.next()?.ok()?, it.next()?.ok()?))
}

pub fn mem_available_kb() -> Option<u64> {
    let text = fs::read_to_string("/proc/meminfo").ok()?;
    text.lines()
        .find(|l| l.starts_with("MemAvailable:"))
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|v| v.parse().ok())
}

/// Jiffies of one CPU line in `/proc/stat`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CpuTimes {
    pub user: u64,
    pub nice: u64,
    pub system: u64,
    pub idle: u64,
    pub iowait: u64,
    pub irq: u64,
    pub softirq: u64,
    pub steal: u64,
}

impl CpuTimes {
    pub fn total(&self) -> u64 {
        self.user
            + self.nice
            + self.system
            + self.idle
            + self.iowait
            + self.irq
            + self.softirq
            + self.steal
    }

    pub fn busy(&self) -> u64 {
        self.total() - self.idle - self.iowait
    }

    /// Busy fraction between `earlier` and `self` (`None` when no jiffies elapsed).
    pub fn busy_fraction_since(&self, earlier: &Self) -> Option<f64> {
        let total = self.total().checked_sub(earlier.total())?;
        let busy = self.busy().checked_sub(earlier.busy())?;
        (total > 0).then(|| busy as f64 / total as f64)
    }

    /// Hard + soft interrupt fraction between `earlier` and `self`.
    pub fn irq_fraction_since(&self, earlier: &Self) -> Option<f64> {
        let total = self.total().checked_sub(earlier.total())?;
        let irq = (self.irq + self.softirq).checked_sub(earlier.irq + earlier.softirq)?;
        (total > 0).then(|| irq as f64 / total as f64)
    }
}

/// Parse `/proc/stat` text into per-CPU times (`None` key = the aggregate `cpu` line).
pub fn parse_proc_stat(text: &str) -> BTreeMap<Option<u32>, CpuTimes> {
    let mut out = BTreeMap::new();
    for line in text.lines() {
        let Some(rest) = line.strip_prefix("cpu") else {
            continue;
        };
        let mut it = rest.split_whitespace();
        let key = if rest.starts_with(' ') {
            None
        } else {
            match it.next().and_then(|v| v.parse::<u32>().ok()) {
                Some(n) => Some(n),
                None => continue,
            }
        };
        let v: Vec<u64> = it.filter_map(|x| x.parse().ok()).collect();
        if v.len() < 8 {
            continue;
        }
        out.insert(
            key,
            CpuTimes {
                user: v[0],
                nice: v[1],
                system: v[2],
                idle: v[3],
                iowait: v[4],
                irq: v[5],
                softirq: v[6],
                steal: v[7],
            },
        );
    }
    out
}

pub fn read_proc_stat() -> BTreeMap<Option<u32>, CpuTimes> {
    fs::read_to_string("/proc/stat")
        .map(|t| parse_proc_stat(&t))
        .unwrap_or_default()
}

/// Scheduler accounting of a process, summed over its threads.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ProcSched {
    /// Nanoseconds on a CPU.
    pub run_ns: u64,
    /// Nanoseconds runnable but waiting for a CPU.
    pub wait_ns: u64,
    pub threads: u32,
}

/// Parse one `schedstat` line: `run_ns wait_ns timeslices`.
pub fn parse_schedstat(line: &str) -> Option<(u64, u64)> {
    let mut it = line.split_whitespace();
    Some((it.next()?.parse().ok()?, it.next()?.parse().ok()?))
}

pub fn proc_sched(pid: u32) -> Option<ProcSched> {
    let mut acc = ProcSched::default();
    for entry in fs::read_dir(format!("/proc/{pid}/task")).ok()?.flatten() {
        let path = entry.path().join("schedstat");
        if let Some((run, wait)) = fs::read_to_string(path)
            .ok()
            .and_then(|s| parse_schedstat(&s))
        {
            acc.run_ns += run;
            acc.wait_ns += wait;
            acc.threads += 1;
        }
    }
    (acc.threads > 0).then_some(acc)
}

fn status_kb(pid: u32, key: &str) -> Option<u64> {
    let text = fs::read_to_string(format!("/proc/{pid}/status")).ok()?;
    text.lines()
        .find(|l| l.starts_with(key))
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|v| v.parse().ok())
}

/// Peak resident set of the process itself (`VmHWM`).
pub fn peak_rss_kb(pid: u32) -> Option<u64> {
    status_kb(pid, "VmHWM:")
}

pub fn rss_kb(pid: u32) -> Option<u64> {
    status_kb(pid, "VmRSS:")
}

/// Whole-node busy fraction over `window`.
pub fn node_busy_fraction(window: std::time::Duration) -> Option<f64> {
    let a = read_proc_stat();
    std::thread::sleep(window);
    let b = read_proc_stat();
    b.get(&None)?.busy_fraction_since(a.get(&None)?)
}

/// Result of scanning for a quiet physical core.
#[derive(Debug, Clone)]
pub struct CorePick {
    /// Logical CPU the workload is pinned to.
    pub cpu: u32,
    /// Its SMT sibling(s), kept empty and monitored.
    pub siblings: Vec<u32>,
    /// Every logical CPU sharing the L3 with it.
    pub l3_group: Vec<u32>,
    /// Busy fraction of that L3 group during the scan.
    pub group_busy: f64,
    /// A CPU in a different L3 group for the harness's own threads.
    pub harness_cpu: u32,
}

/// One physical core as seen by the scan.
#[derive(Debug, Clone, PartialEq)]
pub struct CoreLoad {
    /// Lowest logical CPU of the core.
    pub cpu: u32,
    /// Busy fraction of its busiest hardware thread.
    pub worst_thread_busy: f64,
    /// Mean busy fraction of its L3 group.
    pub group_busy: f64,
    pub l3_group: Vec<u32>,
}

/// Weight of L3-group load relative to the core's own load when ranking cores.  The rejection
/// rules act on the core and its sibling, so those dominate; neighbours sharing the cache only
/// break ties between equally idle cores.
pub const GROUP_BUSY_WEIGHT: f64 = 0.25;

/// Rank candidate cores, quietest first.  Pure, so the choice is testable.
pub fn rank_cores(mut cores: Vec<CoreLoad>) -> Vec<CoreLoad> {
    let score = |c: &CoreLoad| c.worst_thread_busy + GROUP_BUSY_WEIGHT * c.group_busy;
    cores.sort_by(|x, y| score(x).total_cmp(&score(y)).then(x.cpu.cmp(&y.cpu)));
    cores
}

/// Pick the quietest physical core over `window`, excluding the L3 group holding CPU 0 and any
/// group containing a CPU in `exclude`.  The harness CPU comes from the quietest other group.
pub fn pick_quiet_core(window: std::time::Duration, exclude: &[u32]) -> Option<CorePick> {
    let a = read_proc_stat();
    std::thread::sleep(window);
    let b = read_proc_stat();
    let busy =
        |cpu: u32| -> Option<f64> { b.get(&Some(cpu))?.busy_fraction_since(a.get(&Some(cpu))?) };
    let mut groups: BTreeMap<Vec<u32>, f64> = BTreeMap::new();
    for cpu in online_cpus() {
        let g = l3_group(cpu);
        if g.is_empty() || g.contains(&0) || g.iter().any(|c| exclude.contains(c)) {
            continue;
        }
        if groups.contains_key(&g) {
            continue;
        }
        let vals: Vec<f64> = g.iter().filter_map(|&c| busy(c)).collect();
        if vals.len() != g.len() {
            continue;
        }
        groups.insert(g, vals.iter().sum::<f64>() / vals.len() as f64);
    }
    let mut cores = Vec::new();
    for (group, &group_busy) in &groups {
        for &cpu in group {
            let sib = smt_siblings(cpu);
            if sib.first() != Some(&cpu) {
                continue; // visit each physical core once, via its lowest logical CPU
            }
            let threads: Vec<f64> = sib.iter().filter_map(|&c| busy(c)).collect();
            if threads.len() != sib.len() {
                continue;
            }
            cores.push(CoreLoad {
                cpu,
                worst_thread_busy: threads.iter().copied().fold(0.0f64, f64::max),
                group_busy,
                l3_group: group.clone(),
            });
        }
    }
    let best = rank_cores(cores).into_iter().next()?;
    let harness_cpu = groups
        .iter()
        .filter(|(g, _)| **g != best.l3_group)
        .min_by(|x, y| x.1.total_cmp(y.1))
        .and_then(|(g, _)| g.first().copied())
        .unwrap_or(0);
    Some(CorePick {
        cpu: best.cpu,
        siblings: smt_siblings(best.cpu)
            .into_iter()
            .filter(|&c| c != best.cpu)
            .collect(),
        l3_group: best.l3_group,
        group_busy: best.group_busy,
        harness_cpu,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cpu_list_ranges_and_singletons() {
        assert_eq!(
            parse_cpu_list("4-7,68-71"),
            vec![4, 5, 6, 7, 68, 69, 70, 71]
        );
        assert_eq!(parse_cpu_list("0,64\n"), vec![0, 64]);
        assert_eq!(parse_cpu_list(""), Vec::<u32>::new());
        assert_eq!(parse_cpu_list("3"), vec![3]);
    }

    #[test]
    fn proc_stat_parsing_and_fractions() {
        let t0 = "cpu  100 0 50 800 50 0 0 0 0 0\ncpu0 10 0 5 80 5 0 0 0 0 0\ncpu64 0 0 0 100 0 0 0 0 0 0\nintr 5\n";
        let t1 = "cpu  200 0 100 1600 100 0 0 0 0 0\ncpu0 60 0 5 125 5 2 3 0 0 0\ncpu64 1 0 0 199 0 0 0 0 0 0\n";
        let a = parse_proc_stat(t0);
        let b = parse_proc_stat(t1);
        assert_eq!(a.len(), 3);
        let c0 = b[&Some(0)]
            .busy_fraction_since(&a[&Some(0)])
            .expect("fraction");
        // 100 jiffies elapsed, 55 of them busy (50 user + 2 irq + 3 softirq).
        assert!((c0 - 0.55).abs() < 1e-12);
        let irq = b[&Some(0)].irq_fraction_since(&a[&Some(0)]).expect("irq");
        assert!((irq - 0.05).abs() < 1e-12);
        let sib = b[&Some(64)]
            .busy_fraction_since(&a[&Some(64)])
            .expect("sib");
        assert!((sib - 0.01).abs() < 1e-12);
        assert_eq!(a[&Some(0)].busy_fraction_since(&a[&Some(0)]), None);
    }

    #[test]
    fn schedstat_line() {
        assert_eq!(parse_schedstat("154820 77 3\n"), Some((154_820, 77)));
        assert_eq!(parse_schedstat("garbage"), None);
    }

    #[test]
    fn core_ranking_prefers_an_idle_core_then_a_quiet_cache_group() {
        let core = |cpu, worst, group| CoreLoad {
            cpu,
            worst_thread_busy: worst,
            group_busy: group,
            l3_group: vec![cpu],
        };
        // An idle core in a busy group beats a slightly busy core in a quiet group.
        let ranked = rank_cores(vec![
            core(8, 0.03, 0.01),
            core(20, 0.0, 0.10),
            core(40, 0.50, 0.0),
        ]);
        assert_eq!(
            ranked.iter().map(|c| c.cpu).collect::<Vec<_>>(),
            vec![20, 8, 40]
        );
        // Equally idle cores: the quieter cache group wins, then the lower CPU number.
        let ranked = rank_cores(vec![
            core(12, 0.0, 0.20),
            core(16, 0.0, 0.05),
            core(4, 0.0, 0.05),
        ]);
        assert_eq!(
            ranked.iter().map(|c| c.cpu).collect::<Vec<_>>(),
            vec![4, 16, 12]
        );
    }
}
