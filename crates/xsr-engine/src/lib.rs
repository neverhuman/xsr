//! Pure-Rust INT8 dual-streaming & offline TTS engine mirroring JSR/Isosyll's exact runtime.

pub mod conformer;
pub mod engine;
pub mod layers;
pub mod workspace;

pub use engine::{ChunkOutput, ChunkSchedule, SynthOutput, SynthTimings, XsrEngine, XsrStream};
pub use layers::{prepare_int8_bundle, XsrModel};
pub use workspace::StreamWorkspace;
pub use xsr_kernels::{Isa, Precision};
