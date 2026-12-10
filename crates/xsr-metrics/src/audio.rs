//! Audio decoding with `soundfile`/libsndfile `dtype="float64"` semantics:
//! integer PCM is scaled by `1/2^(bits-1)`, channels are averaged.

use crate::error::MetricsError;
use std::path::Path;

/// Decoded mono audio.
#[derive(Debug, Clone)]
pub struct Decoded {
    pub samples: Vec<f64>,
    pub sr: u32,
}

fn mix_down(interleaved: Vec<f64>, channels: usize) -> Vec<f64> {
    if channels <= 1 {
        return interleaved;
    }
    // numpy `y.mean(axis=1)` on a C-contiguous (n, ch) array: sequential
    // sum over the (short) channel axis, then divide.
    interleaved
        .chunks_exact(channels)
        .map(|fr| {
            let mut s = fr[0];
            for &v in &fr[1..] {
                s += v;
            }
            s / channels as f64
        })
        .collect()
}

fn rd_u16(b: &[u8], o: usize) -> u16 {
    u16::from_le_bytes([b[o], b[o + 1]])
}
fn rd_u32(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]])
}

/// Decode an in-memory RIFF/WAVE file (PCM 8/16/24/32 bit, IEEE float 32/64,
/// including `WAVE_FORMAT_EXTENSIBLE`).
pub fn decode_wav_bytes(b: &[u8]) -> Result<Decoded, MetricsError> {
    let err = |m: &str| MetricsError::Decode(format!("wav: {m}"));
    if b.len() < 12 || &b[0..4] != b"RIFF" || &b[8..12] != b"WAVE" {
        return Err(err("not a RIFF/WAVE file"));
    }
    let mut pos = 12;
    let mut fmt: Option<(u16, u16, u32, u16)> = None; // tag, channels, rate, bits
    let mut data: Option<&[u8]> = None;
    while pos + 8 <= b.len() {
        let id = &b[pos..pos + 4];
        let size = rd_u32(b, pos + 4) as usize;
        let body = pos + 8;
        let end = body.saturating_add(size).min(b.len());
        if id == b"fmt " {
            if end - body < 16 {
                return Err(err("short fmt chunk"));
            }
            let mut tag = rd_u16(b, body);
            let ch = rd_u16(b, body + 2);
            let rate = rd_u32(b, body + 4);
            let bits = rd_u16(b, body + 14);
            if tag == 0xFFFE && end - body >= 26 {
                tag = rd_u16(b, body + 24);
            }
            fmt = Some((tag, ch, rate, bits));
        } else if id == b"data" {
            data = Some(&b[body..end]);
            break;
        }
        pos = body.saturating_add(size + (size & 1));
    }
    let (tag, ch, rate, bits) = fmt.ok_or_else(|| err("missing fmt chunk"))?;
    let data = data.ok_or_else(|| err("missing data chunk"))?;
    if ch == 0 {
        return Err(err("zero channels"));
    }
    let bps = (bits as usize).div_ceil(8);
    let n = data.len() / bps;
    let mut out = Vec::with_capacity(n);
    match (tag, bits) {
        (1, 8) => out.extend(data.iter().map(|&v| (f64::from(v) - 128.0) / 128.0)),
        (1, 16) => out.extend(
            data.chunks_exact(2)
                .map(|c| f64::from(i16::from_le_bytes([c[0], c[1]])) / 32768.0),
        ),
        (1, 24) => out.extend(data.chunks_exact(3).map(|c| {
            let v = i32::from_le_bytes([0, c[0], c[1], c[2]]) >> 8;
            f64::from(v) / 8_388_608.0
        })),
        (1, 32) => out
            .extend(data.chunks_exact(4).map(|c| {
                f64::from(i32::from_le_bytes([c[0], c[1], c[2], c[3]])) / 2_147_483_648.0
            })),
        (3, 32) => out.extend(
            data.chunks_exact(4)
                .map(|c| f64::from(f32::from_le_bytes([c[0], c[1], c[2], c[3]]))),
        ),
        (3, 64) => out.extend(
            data.chunks_exact(8)
                .map(|c| f64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]])),
        ),
        _ => return Err(err(&format!("unsupported format tag {tag} / {bits} bits"))),
    }
    let whole = out.len() / ch as usize * ch as usize;
    out.truncate(whole);
    Ok(Decoded {
        samples: mix_down(out, ch as usize),
        sr: rate,
    })
}

/// Decode an in-memory FLAC stream (pure-Rust `claxon`).
pub fn decode_flac_bytes(b: &[u8]) -> Result<Decoded, MetricsError> {
    let mut r = claxon::FlacReader::new(std::io::Cursor::new(b))
        .map_err(|e| MetricsError::Decode(format!("flac: {e}")))?;
    let si = r.streaminfo();
    let scale = 1.0 / (2.0f64).powi(si.bits_per_sample as i32 - 1);
    let mut out = Vec::new();
    for s in r.samples() {
        let s = s.map_err(|e| MetricsError::Decode(format!("flac: {e}")))?;
        out.push(f64::from(s) * scale);
    }
    Ok(Decoded {
        samples: mix_down(out, si.channels as usize),
        sr: si.sample_rate,
    })
}

/// Decode by file extension (`.flac` -> FLAC, otherwise WAV).
pub fn decode_file(path: &Path) -> Result<Decoded, MetricsError> {
    let bytes = std::fs::read(path).map_err(|e| MetricsError::Io {
        path: path.to_path_buf(),
        source: e,
    })?;
    let is_flac = path
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("flac"))
        || bytes.starts_with(b"fLaC");
    if is_flac {
        decode_flac_bytes(&bytes)
    } else {
        decode_wav_bytes(&bytes)
    }
}

/// Build a 16-bit mono WAV in memory (used by tests and the synthetic fixtures).
pub fn encode_wav_pcm16(samples: &[i16], sr: u32) -> Vec<u8> {
    let data_len = (samples.len() * 2) as u32;
    let mut v = Vec::with_capacity(44 + samples.len() * 2);
    v.extend_from_slice(b"RIFF");
    v.extend_from_slice(&(36 + data_len).to_le_bytes());
    v.extend_from_slice(b"WAVEfmt ");
    v.extend_from_slice(&16u32.to_le_bytes());
    v.extend_from_slice(&1u16.to_le_bytes());
    v.extend_from_slice(&1u16.to_le_bytes());
    v.extend_from_slice(&sr.to_le_bytes());
    v.extend_from_slice(&(sr * 2).to_le_bytes());
    v.extend_from_slice(&2u16.to_le_bytes());
    v.extend_from_slice(&16u16.to_le_bytes());
    v.extend_from_slice(b"data");
    v.extend_from_slice(&data_len.to_le_bytes());
    for s in samples {
        v.extend_from_slice(&s.to_le_bytes());
    }
    v
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wav_roundtrip_scaling() {
        let w = encode_wav_pcm16(&[0, 16384, -32768, 32767], 16000);
        let d = decode_wav_bytes(&w).expect("decode");
        assert_eq!(d.sr, 16000);
        assert_eq!(d.samples, vec![0.0, 0.5, -1.0, 32767.0 / 32768.0]);
    }
}
