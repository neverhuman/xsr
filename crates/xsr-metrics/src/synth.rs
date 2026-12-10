//! Deterministic integer-only test signals.  The Python parity harness
//! (`tests/fixtures/oracle_dump.py::synth_i16`) implements the identical
//! recurrence, so both sides see bit-identical int16 samples.

const M64: u64 = u64::MAX;

fn lcg_stream(n: usize, seed: u64) -> Vec<i64> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407)
                & M64;
            ((s >> 33) & 0x7FFF_FFFF) as i64 - 0x4000_0000
        })
        .collect()
}

/// `kind` 0: speech-like (voiced / fricative / silence segments);
/// `kind` 1: 100 Hz "clockwork" amplitude-modulated noise.
pub fn synth_i16(kind: u32, sr: usize, secs: f64, seed: u64) -> Vec<i16> {
    let n = (sr as f64 * secs) as usize;
    let r = lcg_stream(n, seed);
    let mut out = vec![0i64; n];
    if kind == 0 {
        let seg = sr / 2;
        let (mut y1, mut y2) = (0i64, 0i64);
        let mut prev_noise = 0i64;
        let mut phase = 0usize;
        for i in 0..n {
            let k = (i / seg) % 4;
            let j = i % seg;
            let noise = |amp: i64| (r[i] * amp) >> 30;
            if k == 0 {
                let period = (sr / 160) + (j * (sr / 400)) / seg;
                phase += 1;
                let mut x = 0i64;
                if phase >= period {
                    phase = 0;
                    x = 9000;
                }
                let env = 1024 - ((j * 768) / seg) as i64;
                let yv = x + ((y1 * 205) >> 7) - ((y2 * 102) >> 7);
                y2 = y1;
                y1 = yv;
                let v = (yv * env) >> 10;
                out[i] = v + noise(12);
            } else if k == 2 {
                let nz = noise(6000);
                out[i] = nz - prev_noise;
                prev_noise = nz;
                y1 = 0;
                y2 = 0;
            } else {
                out[i] = noise(1);
                y1 = 0;
                y2 = 0;
            }
        }
    } else {
        let per = sr / 100;
        for i in 0..n {
            let j = i % per;
            let tri = if j < per / 2 { j } else { per - j };
            let gain = 256 + ((tri * 768) / (per / 2)) as i64;
            out[i] = ((r[i] >> 15) * gain) >> 10;
        }
    }
    out.iter().map(|&v| v.clamp(-32768, 32767) as i16).collect()
}

/// `int16 / 32768` as float64 (what `soundfile` returns for PCM_16).
pub fn to_f64(x: &[i16]) -> Vec<f64> {
    x.iter().map(|&v| f64::from(v) / 32768.0).collect()
}
