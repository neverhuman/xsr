//! AMD Zen energy counters, read from `/dev/cpu/N/msr` (root only, read-only).
//!
//! * `MSR_RAPL_PWR_UNIT`   0xC0010299 — bits 12:8 give the energy unit, 2^-ESU joules per count.
//! * `MSR_CORE_ENERGY_STAT` 0xC001029A — one physical core, both SMT threads.  Excludes L3, the
//!   on-die uncore and DRAM.
//! * `MSR_PKG_ENERGY_STAT`  0xC001029B — the whole package, every tenant.  Excludes DRAM, VRM and
//!   PSU loss, board, fans, GPUs.
//!
//! Both are AMD's model-based estimates, not shunt measurements, and both are 32-bit counters.
//! The powercap `intel-rapl:0:0` "core" subdomain is deliberately not used: on AMD the kernel
//! reads the per-core MSR on the package's lead CPU, so it reports one core, not a sum.
//!
//! APERF/MPERF (0xE8/0xE7) are read alongside so the caller can report the effective frequency
//! the measured core actually ran at.

use std::fs::File;
use std::io;
#[cfg(unix)]
use std::os::unix::fs::FileExt;

use super::{monotonic_ns, Domain, EnergySample, EnergySource, SourceInfo, WrapCounter};

pub const MSR_RAPL_PWR_UNIT: u64 = 0xC001_0299;
pub const MSR_CORE_ENERGY_STAT: u64 = 0xC001_029A;
pub const MSR_PKG_ENERGY_STAT: u64 = 0xC001_029B;
pub const MSR_MPERF: u64 = 0xE7;
pub const MSR_APERF: u64 = 0xE8;

/// The only registers this crate will ever read.  All are read-only status registers.
pub const ALLOWED_MSRS: [u64; 5] = [
    MSR_RAPL_PWR_UNIT,
    MSR_CORE_ENERGY_STAT,
    MSR_PKG_ENERGY_STAT,
    MSR_MPERF,
    MSR_APERF,
];

/// Joules per counter increment from a raw `MSR_RAPL_PWR_UNIT` value.
pub fn joules_per_count(pwr_unit_raw: u64) -> f64 {
    let esu = (pwr_unit_raw >> 8) & 0x1F;
    0.5f64.powi(esu as i32)
}

/// True on AMD family 17h and later, where these MSRs exist.
pub fn cpu_supports_amd_energy_msrs() -> bool {
    let Ok(text) = std::fs::read_to_string("/proc/cpuinfo") else {
        return false;
    };
    let field = |key: &str| {
        text.lines()
            .find(|l| l.starts_with(key))
            .and_then(|l| l.split(':').nth(1))
            .map(|v| v.trim().to_string())
    };
    let amd = field("vendor_id").is_some_and(|v| v == "AuthenticAMD");
    let family = field("cpu family").and_then(|v| v.parse::<u32>().ok());
    amd && family.is_some_and(|f| f >= 0x17)
}

struct CoreReader {
    cpu: u32,
    file: File,
    energy: WrapCounter,
}

/// Per-core + package reader.  Opens every device read-only.
pub struct AmdMsr {
    cores: Vec<CoreReader>,
    pkg: WrapCounter,
    joules_per_count: f64,
}

#[cfg(unix)]
fn read_msr(file: &File, msr: u64) -> io::Result<u64> {
    if !ALLOWED_MSRS.contains(&msr) {
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            format!("MSR {msr:#x} is not on the read allow-list"),
        ));
    }
    let mut buf = [0u8; 8];
    file.read_exact_at(&mut buf, msr)?;
    Ok(u64::from_le_bytes(buf))
}

#[cfg(not(unix))]
fn read_msr(_file: &File, _msr: u64) -> io::Result<u64> {
    Err(io::Error::new(
        io::ErrorKind::Unsupported,
        "MSR access needs Linux",
    ))
}

impl AmdMsr {
    /// `cpus`: the logical CPUs whose physical cores should be metered.  The first one is also
    /// used to read the package counter.
    pub fn open(cpus: &[u32]) -> io::Result<Self> {
        if cpus.is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "at least one CPU is required",
            ));
        }
        if !cpu_supports_amd_energy_msrs() {
            return Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "not an AMD family 17h+ CPU",
            ));
        }
        let mut cores = Vec::with_capacity(cpus.len());
        for &cpu in cpus {
            let file = File::open(format!("/dev/cpu/{cpu}/msr"))?;
            cores.push(CoreReader {
                cpu,
                file,
                energy: WrapCounter::new(32),
            });
        }
        let unit = read_msr(&cores[0].file, MSR_RAPL_PWR_UNIT)?;
        let mut this = Self {
            cores,
            pkg: WrapCounter::new(32),
            joules_per_count: joules_per_count(unit),
        };
        // Prime every counter so the first sample is a true zero.
        this.sample()?;
        Ok(this)
    }

    pub fn joules_per_count(&self) -> f64 {
        self.joules_per_count
    }

    /// Cumulative (APERF, MPERF) of one metered logical CPU.
    pub fn perf_counters(&self, cpu: u32) -> io::Result<(u64, u64)> {
        let core = self
            .cores
            .iter()
            .find(|c| c.cpu == cpu)
            .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, "CPU is not metered"))?;
        Ok((
            read_msr(&core.file, MSR_APERF)?,
            read_msr(&core.file, MSR_MPERF)?,
        ))
    }
}

/// What this source measures, for the receipt.
pub fn source_info() -> SourceInfo {
    SourceInfo {
        method: "amd_msr_core_energy",
        includes: "one physical core (both SMT threads); package domain = all cores, L3 and on-die uncore of every tenant",
        excludes: "core domain: L3, uncore, DRAM; both: VRM and PSU loss, board, fans, GPU",
        note: "AMD model-based estimate (not a shunt measurement); 32-bit counters, sampled far inside their wrap period",
    }
}

impl EnergySource for AmdMsr {
    fn info(&self) -> SourceInfo {
        source_info()
    }

    fn domains(&self) -> Vec<Domain> {
        let mut d: Vec<Domain> = self.cores.iter().map(|c| Domain::Core(c.cpu)).collect();
        d.push(Domain::Package);
        d
    }

    fn sample(&mut self) -> io::Result<EnergySample> {
        let mut joules = Vec::with_capacity(self.cores.len() + 1);
        for core in &mut self.cores {
            let raw = read_msr(&core.file, MSR_CORE_ENERGY_STAT)?;
            let total = core.energy.update(raw);
            joules.push((Domain::Core(core.cpu), total as f64 * self.joules_per_count));
        }
        let raw = read_msr(&self.cores[0].file, MSR_PKG_ENERGY_STAT)?;
        let total = self.pkg.update(raw);
        joules.push((Domain::Package, total as f64 * self.joules_per_count));
        Ok(EnergySample {
            t_ns: monotonic_ns(),
            joules,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unit_decoding_matches_the_fleet_value() {
        // Zen 2 reports ESU = 16 -> 15.2587890625 microjoules per count.
        let raw = 16u64 << 8;
        assert!((joules_per_count(raw) - 1.52587890625e-5).abs() < 1e-18);
        // Other bit fields (power and time units) must not leak into the result.
        assert_eq!(joules_per_count(raw | 0xA_0003), joules_per_count(raw));
    }

    #[test]
    fn allow_list_is_status_registers_only() {
        assert!(ALLOWED_MSRS.contains(&MSR_CORE_ENERGY_STAT));
        assert!(!ALLOWED_MSRS.contains(&0x10)); // TSC, never needed
        assert_eq!(ALLOWED_MSRS.len(), 5);
    }
}
