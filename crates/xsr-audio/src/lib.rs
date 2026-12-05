//! 0-ULP portable 512-pt IRFFT + exact 400-win / 160-hop Hann streaming OLA and WAV writer.
//! Exact reverse of JSR's `crates/ultra-frontend/src/trainer_mel.rs`.

pub mod istft;
pub mod portable_math;
pub mod resample;
pub mod wav;

pub use istft::{
    PortableIstft, PortableIstft512, FFT_SIZE, HOP_SAMPLES, N_BINS, SAMPLE_RATE, WIN_SAMPLES,
};
pub use resample::{OutputConditioner, PolyphaseSincResampler};
pub use wav::write_wav_pcm16;
