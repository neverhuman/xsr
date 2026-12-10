//! Per-clip measurement: decoded samples + sample rate -> [`ClipMeasure`].
//! Mirrors `_analyze_clip_v6_worker` of the oracle.

use crate::audio::Decoded;
use crate::error::DropReason;
use crate::npcompat::{np_mean, py_round};
use crate::resample::Resampler;
use crate::tier16::{stage16, Stage16, SR16};
use crate::tier48::{stage48, Stage48, SR};

/// All per-clip values the engine aggregation needs.
#[derive(Debug, Clone)]
pub struct ClipMeasure {
    pub sr_orig: u32,
    pub dur_s: f64,
    pub lead_silence_ms: f64,
    pub s48: Stage48,
    pub s16: Stage16,
}

/// `_measure_lead_silence_ms(y, sr, -40 dBFS)`.
pub fn lead_silence_ms(y: &[f64], sr: u32) -> f64 {
    if y.is_empty() || sr == 0 {
        return 0.0;
    }
    let thr = 10.0f64.powf(-40.0 / 20.0);
    match y.iter().position(|v| v.abs() >= thr) {
        None => py_round(1000.0 * y.len() as f64 / f64::from(sr), 2),
        Some(i) => py_round(1000.0 * i as f64 / f64::from(sr), 2),
    }
}

/// Level handling and resampling that precede the two stages (engine path).
/// Returns `(y48_raw, y16_unit_rms)`.
pub fn prepare_signals(y: &[f64], sr: u32, rs: &dyn Resampler) -> Option<(Vec<f64>, Vec<f64>)> {
    let sq: Vec<f64> = y.iter().map(|v| v * v).collect();
    let rms_raw = (np_mean(&sq) + 1e-16).sqrt();
    if rms_raw < 1e-5 {
        return None;
    }
    let yn: Vec<f64> = y.iter().map(|v| v / rms_raw * 0.1).collect();
    let y48 = if sr as usize != SR {
        rs.resample(y, sr, SR as u32)
    } else {
        y.to_vec()
    };
    let y16 = if sr as usize != SR16 {
        rs.resample(&yn, sr, SR16 as u32)
    } else {
        yn
    };
    Some((y48, y16))
}

/// Measure one decoded clip (engine path of the oracle worker).
pub fn measure_clip(d: &Decoded, rs: &dyn Resampler) -> Result<ClipMeasure, DropReason> {
    let y = &d.samples;
    let sr = d.sr;
    if y.len() < (0.20 * f64::from(sr)) as usize {
        return Err(DropReason::TooShort {
            samples: y.len(),
            sr,
        });
    }
    let dur_s = y.len() as f64 / f64::from(sr);
    let lead = lead_silence_ms(y, sr);
    let (y48, y16) = prepare_signals(y, sr, rs).ok_or(DropReason::Silent)?;
    Ok(ClipMeasure {
        sr_orig: sr,
        dur_s,
        lead_silence_ms: lead,
        s48: stage48(&y48),
        s16: stage16(&y16),
    })
}

/// Build a [`ClipMeasure`] from already-resampled signals (`y48` raw level,
/// `y16` unit RMS).  Used to isolate the resampler from the DSP in tests.
pub fn measure_from_signals(
    sr_orig: u32,
    n_samples: usize,
    lead_silence_ms: f64,
    y48: &[f64],
    y16: &[f64],
) -> ClipMeasure {
    ClipMeasure {
        sr_orig,
        dur_s: n_samples as f64 / f64::from(sr_orig),
        lead_silence_ms,
        s48: stage48(y48),
        s16: stage16(y16),
    }
}
