//! Energy-onset detector shared by `xsr` and `xsr-bench`: the first 10 ms window (5 ms hop)
//! whose RMS reaches -40 dBFS.  This is the published "leading silence" definition; every tool
//! that reports audible first-audio must use this one implementation.

/// True when the window's RMS is at or above -40 dBFS (1 % of full scale).
pub fn audible(samples: &[i16]) -> bool {
    let power = samples.iter().map(|&s| f64::from(s).powi(2)).sum::<f64>();
    power >= samples.len() as f64 * (32768.0_f64 * 0.01).powi(2)
}

/// Index of the first sample of the first audible window, or `None` for silence.
pub fn energy_onset_sample(pcm: &[i16], sr: u32) -> Option<usize> {
    if pcm.is_empty() {
        return None;
    }
    let frame = sr as usize / 100;
    let hop = frame / 2;
    if hop == 0 {
        return None;
    }
    let n_starts = pcm.len().saturating_sub(frame) + 1;
    (0..n_starts)
        .step_by(hop)
        .find(|&start| audible(&pcm[start..(start + frame).min(pcm.len())]))
}

/// Leading silence in milliseconds, or `None` when nothing in `pcm` is audible.
pub fn energy_onset_ms(pcm: &[i16], sr: u32) -> Option<f64> {
    energy_onset_sample(pcm, sr).map(|start| start as f64 * 1000.0 / f64::from(sr))
}

/// Incremental form of [`energy_onset_ms`] for streamed PCM; gives the same answer.
#[derive(Default)]
pub struct StreamingOnset {
    pending: Vec<i16>,
    offset: usize,
    onset: Option<usize>,
}

impl StreamingOnset {
    pub fn push(&mut self, pcm: &[i16], sr: u32) {
        if self.onset.is_some() || pcm.is_empty() {
            return;
        }
        let frame = sr as usize / 100;
        let hop = frame / 2;
        self.pending.extend_from_slice(pcm);
        if self.pending.len() < frame {
            return;
        }
        if let Some(index) = self.pending.windows(frame).step_by(hop).position(audible) {
            self.onset = Some(self.offset + index * hop);
            self.pending.clear();
            return;
        }
        let consumed = ((self.pending.len() - frame) / hop + 1) * hop;
        self.offset += consumed;
        self.pending.drain(..consumed);
    }

    pub fn milliseconds(&self, sr: u32) -> Option<f64> {
        if let Some(sample) = self.onset {
            Some(sample as f64 * 1000.0 / f64::from(sr))
        } else if self.offset == 0 {
            energy_onset_ms(&self.pending, sr)
        } else {
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn streaming_onset_matches_pcm_scan() {
        for sr in [16_000, 24_000] {
            let frame = sr as usize / 100;
            let mut signal = vec![0; frame * 3];
            signal.extend(std::iter::repeat_n(1600, frame + 5));
            for pcm in [
                &signal[..],
                &signal[..frame * 2],
                &signal[frame * 3..frame * 3 + 19],
                &[],
            ] {
                let mut tracker = StreamingOnset::default();
                for chunk in pcm.chunks(47) {
                    tracker.push(chunk, sr);
                }
                assert_eq!(tracker.milliseconds(sr), energy_onset_ms(pcm, sr));
            }
        }
    }

    #[test]
    fn onset_sample_and_ms_agree() {
        let sr = 48_000;
        let mut pcm = vec![0i16; 2400]; // 50 ms of silence
        pcm.extend(std::iter::repeat_n(3000i16, 4800));
        let s = energy_onset_sample(&pcm, sr).expect("onset");
        // First 10 ms window (480 samples, hop 240) that reaches -40 dBFS RMS.
        assert!(s <= 2400 && s + 480 > 2400, "{s}");
        assert_eq!(
            energy_onset_ms(&pcm, sr),
            Some(s as f64 * 1000.0 / 48_000.0)
        );
        assert_eq!(energy_onset_sample(&[0i16; 4800], sr), None);
        assert_eq!(energy_onset_sample(&[], sr), None);
    }

    #[test]
    fn threshold_is_minus_40_dbfs_rms() {
        // 1 % of full scale is 327.68; a constant 328 is audible, 327 is not.
        assert!(audible(&[328i16; 480]));
        assert!(!audible(&[327i16; 480]));
    }
}
