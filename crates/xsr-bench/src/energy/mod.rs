//! Energy counters behind one trait.
//!
//! Every source returns *cumulative joules since the source was opened*, already unwrapped, so a
//! caller only ever subtracts two samples.  Sources state what they include and exclude; nothing
//! here estimates or models a value that a counter did not report.
//!
//! Implemented: AMD per-core + package MSRs ([`amd_msr`]), the powercap package file
//! ([`powercap`]) and macOS per-process energy ([`apple_rusage`]).  IOReport (system-wide Apple
//! domains) and NVML (GPU boards) are not implemented; add them as further [`EnergySource`]s.

use std::io;

pub mod amd_msr;
pub mod apple_rusage;
pub mod powercap;

/// What a counter covers.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Domain {
    /// One physical core (both SMT threads), identified by the logical CPU it was read on.
    Core(u32),
    /// The whole CPU package: every core of every tenant, L3 and on-die uncore.
    Package,
    /// One process, all cores it ran on (macOS billing model).
    Process,
    /// The share of [`Domain::Process`] spent on performance cores (macOS).
    ProcessPerformanceCores,
}

impl Domain {
    pub fn label(&self) -> String {
        match self {
            Domain::Core(cpu) => format!("core:{cpu}"),
            Domain::Package => "package".into(),
            Domain::Process => "process".into(),
            Domain::ProcessPerformanceCores => "process_pcores".into(),
        }
    }
}

/// One reading of every domain a source exposes.
#[derive(Debug, Clone)]
pub struct EnergySample {
    /// `CLOCK_MONOTONIC` nanoseconds at the read.
    pub t_ns: u64,
    /// Cumulative joules per domain since the source was opened.
    pub joules: Vec<(Domain, f64)>,
}

impl EnergySample {
    pub fn get(&self, domain: &Domain) -> Option<f64> {
        self.joules
            .iter()
            .find(|(d, _)| d == domain)
            .map(|(_, j)| *j)
    }
}

/// Static description written into every receipt next to a measured number.
#[derive(Debug, Clone)]
pub struct SourceInfo {
    pub method: &'static str,
    pub includes: &'static str,
    pub excludes: &'static str,
    pub note: &'static str,
}

pub trait EnergySource {
    fn info(&self) -> SourceInfo;
    fn domains(&self) -> Vec<Domain>;
    fn sample(&mut self) -> io::Result<EnergySample>;
}

/// Unwraps a free-running counter of `bits` width into a 64-bit running total.
///
/// Correct as long as two consecutive updates are less than one full wrap apart, which the
/// sampler guarantees by reading at least once per second (a 32-bit AMD package counter at
/// 15.26 µJ per count wraps after ~65.5 kJ, i.e. minutes at desktop power).
#[derive(Debug, Clone)]
pub struct WrapCounter {
    mask: u64,
    last: Option<u64>,
    total: u64,
}

impl WrapCounter {
    pub fn new(bits: u32) -> Self {
        assert!((1..=64).contains(&bits), "counter width out of range");
        let mask = if bits == 64 {
            u64::MAX
        } else {
            (1u64 << bits) - 1
        };
        Self {
            mask,
            last: None,
            total: 0,
        }
    }

    /// Counter with an arbitrary modulus (powercap publishes `max_energy_range_uj`).
    pub fn with_range(max_value: u64) -> RangeCounter {
        RangeCounter {
            modulus: max_value.saturating_add(1).max(1),
            last: None,
            total: 0,
        }
    }

    /// Feed a raw reading; returns the running total of counts since the first reading.
    pub fn update(&mut self, raw: u64) -> u64 {
        let raw = raw & self.mask;
        if let Some(prev) = self.last {
            self.total = self.total.wrapping_add(raw.wrapping_sub(prev) & self.mask);
        }
        self.last = Some(raw);
        self.total
    }

    pub fn total(&self) -> u64 {
        self.total
    }
}

/// Like [`WrapCounter`] for counters that wrap at a non-power-of-two range.
#[derive(Debug, Clone)]
pub struct RangeCounter {
    modulus: u64,
    last: Option<u64>,
    total: u64,
}

impl RangeCounter {
    pub fn update(&mut self, raw: u64) -> u64 {
        let raw = raw % self.modulus;
        if let Some(prev) = self.last {
            let delta = if raw >= prev {
                raw - prev
            } else {
                self.modulus - prev + raw
            };
            self.total = self.total.wrapping_add(delta);
        }
        self.last = Some(raw);
        self.total
    }
}

/// `CLOCK_MONOTONIC` in nanoseconds: one clock for the harness, the probe and every adapter.
#[cfg(unix)]
pub fn monotonic_ns() -> u64 {
    let mut t = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: `t` is a valid, writable timespec and CLOCK_MONOTONIC always exists.
    unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut t) };
    (t.tv_sec as u64) * 1_000_000_000 + t.tv_nsec as u64
}

#[cfg(not(unix))]
pub fn monotonic_ns() -> u64 {
    use std::sync::OnceLock;
    use std::time::Instant;
    static ORIGIN: OnceLock<Instant> = OnceLock::new();
    ORIGIN.get_or_init(Instant::now).elapsed().as_nanos() as u64
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wrap_counter_32bit_plain_delta() {
        let mut c = WrapCounter::new(32);
        assert_eq!(c.update(1_000), 0);
        assert_eq!(c.update(1_500), 500);
        assert_eq!(c.update(1_500), 500);
        assert_eq!(c.update(4_000), 3_000);
    }

    #[test]
    fn wrap_counter_32bit_wraps_once() {
        let mut c = WrapCounter::new(32);
        c.update(0xFFFF_FF00);
        // 0x100 counts to the wrap, then 0x40 more.
        assert_eq!(c.update(0x40), 0x140);
        assert_eq!(c.update(0x50), 0x150);
    }

    #[test]
    fn wrap_counter_ignores_high_bits_of_a_64bit_msr_read() {
        // The energy MSRs are read as 64 bits; only the low 32 are the counter.
        let mut c = WrapCounter::new(32);
        c.update(0xDEAD_BEEF_0000_0010);
        assert_eq!(c.update(0x0000_0001_0000_0030), 0x20);
    }

    #[test]
    fn wrap_counter_many_wraps_accumulate() {
        let mut c = WrapCounter::new(32);
        let mut raw = 0u64;
        c.update(raw);
        let step = 0x9000_0000u64; // more than half the range each step
        for _ in 0..10 {
            raw = (raw + step) & 0xFFFF_FFFF;
            c.update(raw);
        }
        assert_eq!(c.total(), step * 10);
    }

    #[test]
    fn range_counter_wraps_at_published_range() {
        // powercap on this fleet publishes max_energy_range_uj = 65_532_610_987.
        let mut c = WrapCounter::with_range(65_532_610_987);
        c.update(65_532_610_000);
        assert_eq!(c.update(13), 987 + 1 + 13);
        assert_eq!(c.update(113), 987 + 1 + 113);
    }

    #[test]
    fn monotonic_clock_moves_forward() {
        let a = monotonic_ns();
        let b = monotonic_ns();
        assert!(b >= a);
    }

    #[test]
    fn sample_lookup_by_domain() {
        let s = EnergySample {
            t_ns: 1,
            joules: vec![(Domain::Core(5), 1.5), (Domain::Package, 9.0)],
        };
        assert_eq!(s.get(&Domain::Core(5)), Some(1.5));
        assert_eq!(s.get(&Domain::Package), Some(9.0));
        assert_eq!(s.get(&Domain::Core(6)), None);
        assert_eq!(Domain::Core(5).label(), "core:5");
    }
}
