//! Minimal mono PCM16 WAV writer.

use std::fs::File;
use std::io::Write;
use std::path::Path;

use xsr_core::XsrError;

/// Build the header before opening the destination so an oversized stream
/// cannot truncate an existing WAV.
pub fn wav_pcm16_header(sample_rate: u32, samples: usize) -> Result<[u8; 44], XsrError> {
    let data_bytes = u32::try_from(samples)
        .ok()
        .and_then(|count| count.checked_mul(2))
        .filter(|&bytes| bytes <= u32::MAX - 36)
        .ok_or_else(|| XsrError::Format("PCM exceeds the RIFF WAV size limit".into()))?;
    let byte_rate = sample_rate
        .checked_mul(2)
        .filter(|&rate| rate > 0)
        .ok_or_else(|| XsrError::Format("invalid WAV sample rate".into()))?;
    let mut header = [0; 44];
    header[..4].copy_from_slice(b"RIFF");
    header[4..8].copy_from_slice(&(36 + data_bytes).to_le_bytes());
    header[8..12].copy_from_slice(b"WAVE");
    header[12..16].copy_from_slice(b"fmt ");
    header[16..20].copy_from_slice(&16u32.to_le_bytes());
    header[20..22].copy_from_slice(&1u16.to_le_bytes()); // PCM
    header[22..24].copy_from_slice(&1u16.to_le_bytes()); // mono
    header[24..28].copy_from_slice(&sample_rate.to_le_bytes());
    header[28..32].copy_from_slice(&byte_rate.to_le_bytes());
    header[32..34].copy_from_slice(&2u16.to_le_bytes()); // bytes per frame
    header[34..36].copy_from_slice(&16u16.to_le_bytes());
    header[36..40].copy_from_slice(b"data");
    header[40..44].copy_from_slice(&data_bytes.to_le_bytes());
    Ok(header)
}

pub fn write_wav_pcm16(path: &Path, sample_rate: u32, pcm: &[i16]) -> Result<(), XsrError> {
    let header = wav_pcm16_header(sample_rate, pcm.len())?;
    let mut f = File::create(path)?;
    f.write_all(&header)?;
    let mut bytes = [0; 8192];
    for samples in pcm.chunks(bytes.len() / 2) {
        for (dest, sample) in bytes.chunks_exact_mut(2).zip(samples) {
            dest.copy_from_slice(&sample.to_le_bytes());
        }
        f.write_all(&bytes[..samples.len() * 2])?;
    }
    f.flush()?;
    Ok(())
}
