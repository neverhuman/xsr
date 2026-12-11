//! macOS per-process CPU energy from `proc_pid_rusage(RUSAGE_INFO_V6)`.
//!
//! Needs no privileges for a process of the same user, and is per-process, so it stays meaningful
//! on a host with other tenants.  It covers CPU energy only (no GPU, DRAM or display) and Apple
//! does not document its accuracy.  `ri_penergy_nj` is the part spent on performance cores, which
//! is also how a trial's core placement is verified (macOS has no affinity API).
//!
//! The struct below is transcribed field-for-field from
//! `MacOSX.sdk/usr/include/sys/resource.h` (`struct rusage_info_v6`, macOS 26.5 SDK on the M3
//! Ultra).  The layout test at the bottom runs on every platform.

use super::{monotonic_ns, Domain, EnergySample, EnergySource, SourceInfo};

pub const RUSAGE_INFO_V6: i32 = 6;

/// Name of this method in receipts.
pub const METHOD: &str = "apple_rusage_proc_pid_rusage_v6";

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct RusageInfoV6 {
    pub ri_uuid: [u8; 16],
    pub ri_user_time: u64,
    pub ri_system_time: u64,
    pub ri_pkg_idle_wkups: u64,
    pub ri_interrupt_wkups: u64,
    pub ri_pageins: u64,
    pub ri_wired_size: u64,
    pub ri_resident_size: u64,
    pub ri_phys_footprint: u64,
    pub ri_proc_start_abstime: u64,
    pub ri_proc_exit_abstime: u64,
    pub ri_child_user_time: u64,
    pub ri_child_system_time: u64,
    pub ri_child_pkg_idle_wkups: u64,
    pub ri_child_interrupt_wkups: u64,
    pub ri_child_pageins: u64,
    pub ri_child_elapsed_abstime: u64,
    pub ri_diskio_bytesread: u64,
    pub ri_diskio_byteswritten: u64,
    pub ri_cpu_time_qos_default: u64,
    pub ri_cpu_time_qos_maintenance: u64,
    pub ri_cpu_time_qos_background: u64,
    pub ri_cpu_time_qos_utility: u64,
    pub ri_cpu_time_qos_legacy: u64,
    pub ri_cpu_time_qos_user_initiated: u64,
    pub ri_cpu_time_qos_user_interactive: u64,
    pub ri_billed_system_time: u64,
    pub ri_serviced_system_time: u64,
    pub ri_logical_writes: u64,
    pub ri_lifetime_max_phys_footprint: u64,
    pub ri_instructions: u64,
    pub ri_cycles: u64,
    pub ri_billed_energy: u64,
    pub ri_serviced_energy: u64,
    pub ri_interval_max_phys_footprint: u64,
    pub ri_runnable_time: u64,
    pub ri_flags: u64,
    pub ri_user_ptime: u64,
    pub ri_system_ptime: u64,
    pub ri_pinstructions: u64,
    pub ri_pcycles: u64,
    pub ri_energy_nj: u64,
    pub ri_penergy_nj: u64,
    pub ri_secure_time_in_system: u64,
    pub ri_secure_ptime_in_system: u64,
    pub ri_neural_footprint: u64,
    pub ri_lifetime_max_neural_footprint: u64,
    pub ri_interval_max_neural_footprint: u64,
    pub ri_reserved: [u64; 9],
}

/// The fields the harness uses, in SI units where the kernel gives them.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ProcessEnergy {
    pub energy_j: f64,
    pub pcore_energy_j: f64,
    /// CPU time in mach absolute-time units (convert with the timebase before reporting).
    pub cpu_abstime: u64,
    pub pcore_cpu_abstime: u64,
    pub phys_footprint_bytes: u64,
    pub lifetime_max_phys_footprint_bytes: u64,
}

impl ProcessEnergy {
    pub fn from_raw(r: &RusageInfoV6) -> Self {
        Self {
            energy_j: r.ri_energy_nj as f64 * 1e-9,
            pcore_energy_j: r.ri_penergy_nj as f64 * 1e-9,
            cpu_abstime: r.ri_user_time + r.ri_system_time,
            pcore_cpu_abstime: r.ri_user_ptime + r.ri_system_ptime,
            phys_footprint_bytes: r.ri_phys_footprint,
            lifetime_max_phys_footprint_bytes: r.ri_lifetime_max_phys_footprint,
        }
    }

    /// Fraction of CPU time on performance cores between two readings (`None` if no CPU time).
    pub fn pcore_fraction_since(&self, earlier: &Self) -> Option<f64> {
        let total = self.cpu_abstime.checked_sub(earlier.cpu_abstime)?;
        let p = self
            .pcore_cpu_abstime
            .checked_sub(earlier.pcore_cpu_abstime)?;
        (total > 0).then(|| p as f64 / total as f64)
    }
}

pub fn info() -> SourceInfo {
    SourceInfo {
        method: METHOD,
        includes: "CPU energy billed to the measured process on all cores; performance-core share reported separately",
        excludes: "GPU, DRAM, display, other processes, power-delivery loss",
        note: "per-process kernel accounting; accuracy not documented by Apple",
    }
}

pub fn domains() -> Vec<Domain> {
    vec![Domain::Process, Domain::ProcessPerformanceCores]
}

#[cfg(target_os = "macos")]
mod sys {
    use super::{ProcessEnergy, RusageInfoV6, RUSAGE_INFO_V6};
    use std::io;

    extern "C" {
        fn proc_pid_rusage(
            pid: libc::c_int,
            flavor: libc::c_int,
            buffer: *mut libc::c_void,
        ) -> libc::c_int;
    }

    /// Cumulative energy of process `pid` since it started.
    pub fn read(pid: i32) -> io::Result<ProcessEnergy> {
        let mut raw = RusageInfoV6::default();
        // SAFETY: `raw` is a writable buffer of exactly the size and layout the kernel fills for
        // flavor 6 (checked by the layout test); the call does not retain the pointer.
        let rc = unsafe {
            proc_pid_rusage(
                pid,
                RUSAGE_INFO_V6,
                (&mut raw as *mut RusageInfoV6).cast::<libc::c_void>(),
            )
        };
        if rc != 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(ProcessEnergy::from_raw(&raw))
    }
}

#[cfg(target_os = "macos")]
pub use sys::read;

/// Not available off macOS; callers fall back to another source.
#[cfg(not(target_os = "macos"))]
pub fn read(_pid: i32) -> std::io::Result<ProcessEnergy> {
    Err(std::io::Error::new(
        std::io::ErrorKind::Unsupported,
        "proc_pid_rusage exists only on macOS",
    ))
}

/// [`EnergySource`] over one process: joules since the source was opened.
pub struct AppleRusage {
    pid: i32,
    base: ProcessEnergy,
}

impl AppleRusage {
    pub fn open(pid: i32) -> std::io::Result<Self> {
        Ok(Self {
            pid,
            base: read(pid)?,
        })
    }

    /// Raw cumulative reading, for CPU-time and footprint fields.
    pub fn read_raw(&self) -> std::io::Result<ProcessEnergy> {
        read(self.pid)
    }
}

impl EnergySource for AppleRusage {
    fn info(&self) -> SourceInfo {
        info()
    }

    fn domains(&self) -> Vec<Domain> {
        domains()
    }

    fn sample(&mut self) -> std::io::Result<EnergySample> {
        let now = read(self.pid)?;
        Ok(EnergySample {
            t_ns: monotonic_ns(),
            joules: vec![
                (Domain::Process, now.energy_j - self.base.energy_j),
                (
                    Domain::ProcessPerformanceCores,
                    now.pcore_energy_j - self.base.pcore_energy_j,
                ),
            ],
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::{offset_of, size_of};

    #[test]
    fn layout_matches_the_sdk_header() {
        // 16-byte uuid + 47 named u64 fields + 9 reserved u64.
        assert_eq!(size_of::<RusageInfoV6>(), 16 + (47 + 9) * 8);
        assert_eq!(offset_of!(RusageInfoV6, ri_user_time), 16);
        assert_eq!(offset_of!(RusageInfoV6, ri_phys_footprint), 16 + 7 * 8);
        assert_eq!(offset_of!(RusageInfoV6, ri_billed_energy), 16 + 31 * 8);
        assert_eq!(offset_of!(RusageInfoV6, ri_user_ptime), 16 + 36 * 8);
        assert_eq!(offset_of!(RusageInfoV6, ri_energy_nj), 16 + 40 * 8);
        assert_eq!(offset_of!(RusageInfoV6, ri_penergy_nj), 16 + 41 * 8);
        assert_eq!(offset_of!(RusageInfoV6, ri_reserved), 16 + 47 * 8);
    }

    #[test]
    fn conversion_and_pcore_fraction() {
        let a = RusageInfoV6 {
            ri_energy_nj: 2_000_000_000,
            ri_penergy_nj: 1_500_000_000,
            ri_user_time: 100,
            ri_system_time: 20,
            ri_user_ptime: 90,
            ri_system_ptime: 18,
            ..Default::default()
        };
        let ea = ProcessEnergy::from_raw(&a);
        assert_eq!(ea.energy_j, 2.0);
        assert_eq!(ea.pcore_energy_j, 1.5);
        let mut b = a;
        b.ri_user_time += 1000;
        b.ri_user_ptime += 990;
        let eb = ProcessEnergy::from_raw(&b);
        assert_eq!(eb.pcore_fraction_since(&ea), Some(0.99));
        assert_eq!(ea.pcore_fraction_since(&ea), None);
    }

    #[cfg(not(target_os = "macos"))]
    #[test]
    fn read_is_an_explicit_error_off_macos() {
        assert!(read(1).is_err());
    }
}
