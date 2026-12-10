//! Pure-Rust INT8 dual-streaming & offline TTS engine mirroring JSR/Isosyll's exact runtime.

pub mod conformer;
pub mod engine;
pub mod layers;
pub mod workspace;

pub use engine::{
    align_word_timestamps, dur_scale_to_speed, speed_to_dur_scale, ChunkOutput, ChunkSchedule,
    SpeechTimestamps, SynthOutput, SynthTimings, WordTimestamp, XsrEngine, XsrStream, MAX_SPEED,
    MIN_SPEED,
};
pub use layers::{prepare_int8_bundle, XsrModel};
pub use workspace::StreamWorkspace;
pub use xsr_kernels::{Isa, Precision};
