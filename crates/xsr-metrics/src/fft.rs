//! Real-input FFT helpers with `numpy.fft` conventions (forward unscaled,
//! inverse scaled by `1/n`, `n=` crops or zero-pads), backed by `rustfft`
//! (mixed radix + Bluestein, so any length works).

use rustfft::num_complex::Complex64;
use rustfft::{Fft, FftPlanner};
use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::Arc;

pub type C64 = Complex64;

struct Plans {
    planner: FftPlanner<f64>,
    fwd: HashMap<usize, Arc<dyn Fft<f64>>>,
    inv: HashMap<usize, Arc<dyn Fft<f64>>>,
}

thread_local! {
    static PLANS: RefCell<Plans> = RefCell::new(Plans {
        planner: FftPlanner::new(),
        fwd: HashMap::new(),
        inv: HashMap::new(),
    });
}

fn with_plan<R>(n: usize, inverse: bool, f: impl FnOnce(&Arc<dyn Fft<f64>>) -> R) -> R {
    PLANS.with(|p| {
        let mut p = p.borrow_mut();
        let p = &mut *p;
        let map = if inverse { &mut p.inv } else { &mut p.fwd };
        if !map.contains_key(&n) {
            let plan = if inverse {
                p.planner.plan_fft_inverse(n)
            } else {
                p.planner.plan_fft_forward(n)
            };
            let map = if inverse { &mut p.inv } else { &mut p.fwd };
            map.insert(n, plan);
        }
        let map = if inverse { &p.inv } else { &p.fwd };
        f(&map[&n])
    })
}

/// In-place complex forward FFT.
pub fn fft_inplace(buf: &mut [C64]) {
    if buf.len() <= 1 {
        return;
    }
    with_plan(buf.len(), false, |pl| pl.process(buf));
}

/// In-place complex inverse FFT, scaled by `1/n` (numpy `ifft`).
pub fn ifft_inplace(buf: &mut [C64]) {
    let n = buf.len();
    if n <= 1 {
        return;
    }
    with_plan(n, true, |pl| pl.process(buf));
    let s = 1.0 / n as f64;
    for v in buf.iter_mut() {
        *v *= s;
    }
}

/// `np.fft.rfft(x, n=n)`: `n/2+1` bins.
pub fn rfft(x: &[f64], n: usize) -> Vec<C64> {
    let mut buf: Vec<C64> = (0..n)
        .map(|i| C64::new(if i < x.len() { x[i] } else { 0.0 }, 0.0))
        .collect();
    fft_inplace(&mut buf);
    buf.truncate(n / 2 + 1);
    buf
}

/// `np.fft.irfft(spec, n=n)`.
pub fn irfft(spec: &[C64], n: usize) -> Vec<f64> {
    let mut buf = vec![C64::new(0.0, 0.0); n];
    let half = n / 2 + 1;
    let m = half.min(spec.len());
    buf[..m].copy_from_slice(&spec[..m]);
    buf[0].im = 0.0;
    if n % 2 == 0 && half - 1 < spec.len() {
        buf[n / 2].im = 0.0;
    }
    for k in 1..n.div_ceil(2) {
        buf[n - k] = buf[k].conj();
    }
    ifft_inplace(&mut buf);
    buf.iter().map(|c| c.re).collect()
}

/// Squared magnitude `re*re + im*im` (the oracle never takes a sqrt first).
#[inline]
pub fn pow(c: C64) -> f64 {
    c.re * c.re + c.im * c.im
}
