//! 0-ULP portable 512-pt IRFFT + exact 400-win / 160-hop Hann streaming OLA and WAV writer.
//! Exact reverse of JSR's `crates/ultra-frontend/src/trainer_mel.rs`.

pub mod hns;
pub mod istft;
pub mod onset;
pub mod portable_math;
pub mod post;
pub mod resample;
pub mod wav;

pub use hns::{CausalHarmonicSource, HNS_DEFAULT_SEED, HNS_MAX_HARMONICS};
pub use istft::{
    HilbertLogmTables, PortableIstft, PortableIstft512, FFT_SIZE, HOP_SAMPLES, N_BINS, SAMPLE_RATE,
    WIN_SAMPLES,
};
pub use onset::{energy_onset_ms, energy_onset_sample, StreamingOnset};
pub use post::{BroadcastPostProcessor, Hpf4, TruePeakLimiter4x};
pub use resample::{OutputConditioner, PolyphaseSincResampler};
pub use wav::write_wav_pcm16;
