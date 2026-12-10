#!/usr/bin/env python3
"""TEMPORARY (deleted with the Python scorer): measure python-soxr 1.1.0
`quality="HQ"` as a black box and fit the Kaiser-windowed-sinc kernel that
`xsr_metrics::resample::KaiserSincResampler` evaluates.

For each rate pair the unit-impulse response is recorded at several input
phases; because the converter is shift-invariant the samples assemble into the
continuous kernel h(t) on the grid 1/L.  `h(t) = a fc sinc(fc t) I0(beta sqrt(1-(t/half)^2)) / I0(beta)`
is then least-squares fitted.  Prints the Rust `FITS` table and the worst
residual per pair.  Also usable with --dump-grid to write the measured kernel
(float32, positive half) for pairs where the analytic form is not exact.
"""
import sys
import numpy as np
import soxr
from scipy.optimize import least_squares
from scipy.special import i0

PAIRS = [(16000, 48000), (24000, 48000), (22050, 48000), (44100, 48000),
         (48000, 16000), (24000, 16000), (22050, 16000), (44100, 16000)]


def measure(a, b, n=3000, span=450):
    g = np.gcd(a, b)
    L = b // g
    ts, ys = [], []
    for n0 in range(1500, 1500 + max(2, min(a // g, 4))):
        x = np.zeros(n)
        x[n0] = 1.0
        y = soxr.resample(x, a, b, quality="HQ")
        t = np.arange(len(y)) * a / b - n0
        m = np.abs(t) < span
        ts.append(t[m])
        ys.append(y[m])
    t = np.concatenate(ts)
    y = np.concatenate(ys)
    o = np.argsort(t)
    return t[o], y[o], L


def model(p, t):
    fc, beta, half, amp = p
    x = np.clip(1 - (t / half) ** 2, 0, None)
    return amp * fc * np.sinc(fc * t) * i0(beta * np.sqrt(x)) / i0(beta)


if __name__ == "__main__":
    for a, b in PAIRS:
        t, y, L = measure(a, b)
        sup = np.abs(y) > 1e-8
        h0 = max(abs(t[sup].min()), abs(t[sup].max()))
        scale = min(1.0, b / a)
        r = least_squares(lambda p: model(p, t) - y, [0.957 * scale, 14.0, 0.9 * h0, 1.0], x_scale=[0.1, 1, 10, 0.1])
        fc, beta, half, amp = r.x
        print(f"    ({a}, {b}, {fc:.8f}, {abs(beta):.8f}, {half:.8f}, {amp:.8f}),  // max |resid| = {np.abs(r.fun).max():.2e}")
