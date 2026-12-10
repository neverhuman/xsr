//! CPU placement.  Linux pins by affinity; macOS has no affinity API, so placement there is a
//! QoS bias that must be verified per trial from the performance-core time fraction.

use std::io;

/// Restrict `pid` (0 = calling thread) to `cpus`.
#[cfg(target_os = "linux")]
pub fn set_affinity(pid: i32, cpus: &[u32]) -> io::Result<()> {
    if cpus.is_empty() {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "empty CPU set"));
    }
    // SAFETY: `set` is a plain bitmask initialised by CPU_ZERO before any bit is set; every
    // index is bounds-checked against CPU_SETSIZE; sched_setaffinity only reads `set`.
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        libc::CPU_ZERO(&mut set);
        for &cpu in cpus {
            if cpu as usize >= libc::CPU_SETSIZE as usize {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "CPU index too large",
                ));
            }
            libc::CPU_SET(cpu as usize, &mut set);
        }
        if libc::sched_setaffinity(pid, std::mem::size_of::<libc::cpu_set_t>(), &set) != 0 {
            return Err(io::Error::last_os_error());
        }
    }
    Ok(())
}

#[cfg(not(target_os = "linux"))]
pub fn set_affinity(_pid: i32, _cpus: &[u32]) -> io::Result<()> {
    Err(io::Error::new(
        io::ErrorKind::Unsupported,
        "CPU affinity is Linux-only; use QoS placement and verify the P-core fraction",
    ))
}

/// The CPUs the calling thread may run on (empty when unknown).
#[cfg(target_os = "linux")]
pub fn current_affinity() -> Vec<u32> {
    // SAFETY: `set` is zero-initialised and only written by the kernel within its size.
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        if libc::sched_getaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &mut set) != 0 {
            return Vec::new();
        }
        (0..libc::CPU_SETSIZE as usize)
            .filter(|&i| libc::CPU_ISSET(i, &set))
            .map(|i| i as u32)
            .collect()
    }
}

#[cfg(not(target_os = "linux"))]
pub fn current_affinity() -> Vec<u32> {
    Vec::new()
}

/// Restrict every thread of process `pid` to `cpus` (used to move a running adapter).
#[cfg(target_os = "linux")]
pub fn set_affinity_all_threads(pid: u32, cpus: &[u32]) -> io::Result<()> {
    let mut moved = 0usize;
    for entry in std::fs::read_dir(format!("/proc/{pid}/task"))?.flatten() {
        let Some(tid) = entry
            .file_name()
            .to_str()
            .and_then(|s| s.parse::<i32>().ok())
        else {
            continue;
        };
        // A thread may exit between the listing and the call; that is not an error.
        match set_affinity(tid, cpus) {
            Ok(()) => moved += 1,
            Err(e) if e.raw_os_error() == Some(libc::ESRCH) => {}
            Err(e) => return Err(e),
        }
    }
    if moved == 0 {
        return Err(io::Error::new(
            io::ErrorKind::NotFound,
            "no thread could be moved",
        ));
    }
    Ok(())
}

#[cfg(not(target_os = "linux"))]
pub fn set_affinity_all_threads(_pid: u32, _cpus: &[u32]) -> io::Result<()> {
    Err(io::Error::new(
        io::ErrorKind::Unsupported,
        "CPU affinity is Linux-only",
    ))
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use super::*;

    #[test]
    fn affinity_round_trip_on_this_thread() {
        let before = current_affinity();
        assert!(!before.is_empty());
        let one = [before[0]];
        set_affinity(0, &one).expect("pin");
        assert_eq!(current_affinity(), one);
        set_affinity(0, &before).expect("restore");
        assert_eq!(current_affinity(), before);
        assert!(set_affinity(0, &[]).is_err());
    }
}
