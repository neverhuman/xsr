//! Package energy from the Linux powercap file (fallback when `/dev/cpu/N/msr` is unusable).
//!
//! Only the package zone is read.  Its "core" child zone is misleading on AMD (see
//! [`super::amd_msr`]) and is never opened here.

use std::fs;
use std::io;
use std::path::PathBuf;

use super::{
    monotonic_ns, Domain, EnergySample, EnergySource, RangeCounter, SourceInfo, WrapCounter,
};

pub const PACKAGE_ZONE: &str = "/sys/class/powercap/intel-rapl:0";

pub struct Powercap {
    energy_path: PathBuf,
    counter: RangeCounter,
}

fn read_u64(path: &PathBuf) -> io::Result<u64> {
    fs::read_to_string(path)?.trim().parse().map_err(|e| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            format!("{}: {e}", path.display()),
        )
    })
}

impl Powercap {
    pub fn open() -> io::Result<Self> {
        let zone = PathBuf::from(PACKAGE_ZONE);
        let name = fs::read_to_string(zone.join("name"))?;
        if !name.trim().starts_with("package") {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("{PACKAGE_ZONE} is '{}', not a package zone", name.trim()),
            ));
        }
        let range = read_u64(&zone.join("max_energy_range_uj"))?;
        let mut this = Self {
            energy_path: zone.join("energy_uj"),
            counter: WrapCounter::with_range(range),
        };
        this.sample()?;
        Ok(this)
    }
}

impl EnergySource for Powercap {
    fn info(&self) -> SourceInfo {
        SourceInfo {
            method: "powercap_package",
            includes: "whole CPU package: all cores, L3 and on-die uncore of every tenant",
            excludes: "DRAM, VRM and PSU loss, board, fans, GPU",
            note: "system-wide; needs idle-baseline subtraction and a quiet host to attribute to one process",
        }
    }

    fn domains(&self) -> Vec<Domain> {
        vec![Domain::Package]
    }

    fn sample(&mut self) -> io::Result<EnergySample> {
        let raw = read_u64(&self.energy_path)?;
        let total_uj = self.counter.update(raw);
        Ok(EnergySample {
            t_ns: monotonic_ns(),
            joules: vec![(Domain::Package, total_uj as f64 * 1e-6)],
        })
    }
}
