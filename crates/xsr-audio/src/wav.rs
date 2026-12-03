//! Minimal 16 kHz mono PCM16 WAV writer.

use std::fs::File;
use std::io::Write;
use std::path::Path;

use xsr_core::XsrError;

pub fn write_wav_pcm16(path: &Path, sample_rate: u32, pcm: &[i16]) -> Result<(), XsrError> {
    let data_bytes = (pcm.len() * 2) as u32;
    let riff_size = 36u32.saturating_add(data_bytes);
    let mut f = File::create(path)?;
    f.write_all(b"RIFF")?;
    f.write_all(&riff_size.to_le_bytes())?;
    f.write_all(b"WAVE")?;
    f.write_all(b"fmt ")?;
    f.write_all(&16u32.to_le_bytes())?;
    f.write_all(&1u16.to_le_bytes())?; // PCM
    f.write_all(&1u16.to_le_bytes())?; // mono
    f.write_all(&sample_rate.to_le_bytes())?;
    f.write_all(&(sample_rate * 2).to_le_bytes())?;
    f.write_all(&2u16.to_le_bytes())?;
    f.write_all(&16u16.to_le_bytes())?;
    f.write_all(b"data")?;
    f.write_all(&data_bytes.to_le_bytes())?;
    let mut buf = Vec::with_capacity(pcm.len() * 2);
    for &s in pcm {
        buf.extend_from_slice(&s.to_le_bytes());
    }
    f.write_all(&buf)?;
    f.flush()?;
    Ok(())
}
