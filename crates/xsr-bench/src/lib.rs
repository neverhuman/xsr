//! `xsr-bench`: measured speed and energy for any TTS engine behind one pipe protocol.
//!
//! Protocol `xsr.speed_energy_protocol/v1`.  The harness owns every clock and every number:
//! an engine adapter only loads a model and turns text into PCM (see [`proto`]).
//!
//! * [`energy`] — energy counters (`EnergySource`): AMD per-core MSRs, Linux powercap package,
//!   macOS per-process `proc_pid_rusage`.  No modelled or estimated watts anywhere.
//! * [`probe`] — the only privileged code: a read-only register reader printing JSON lines.
//! * [`host`] — topology, operating state and contamination signals from `/proc` and `/sys`.
//! * [`runner`] — pinned adapter child, harness-side arrival stamping, trial definitions.
//! * [`session`] — warm blocks bracketed by idle baselines, cold starts.
//! * [`reject`] — rejection rules fixed before any run.
//! * [`stats`] — true medians, guarded tail percentiles, prompt-level bootstrap.
//! * [`receipt`] — the `measurements[]` entry.

pub mod energy;
pub mod host;
pub mod pin;
pub mod probe;
pub mod prompts;
pub mod proto;
pub mod receipt;
pub mod reject;
pub mod runner;
pub mod session;
pub mod stats;
pub mod synthetic;

pub const PROTOCOL: &str = "xsr.speed_energy_protocol/v1";
