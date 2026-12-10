#!/usr/bin/env python3
"""TEMPORARY (deleted with the Python scorer): record the python-soxr 1.1.0
`quality="HQ"` kernel, sampled on its own phase grid 1/L, as float32 so that
`xsr_metrics::resample` can reproduce it for the rate pairs where the
analytic Kaiser-sinc fit is not exact.

Black-box measurement only (unit-impulse responses at several input phases);
no soxr code or tables are read.  Layout of the output file (little endian):

  repeat: u32 sr_in, u32 sr_out, u32 L (phases per input sample), u32 count,
          count x f32 h(k / L) for k = 0..count-1   (h is even)

Usage: dump_resampler_tables.py <out.bin>
"""
import struct
import sys
import numpy as np
import soxr

PAIRS = [(22050, 48000), (44100, 48000), (22050, 16000), (44100, 16000)]


def kernel_grid(a, b, n=2400, n0=1200):
    g = np.gcd(a, b)
    in_p, L = a // g, b // g
    grid = {}
    for shift in range(in_p):
        x = np.zeros(n)
        x[n0 + shift] = 1.0
        y = soxr.resample(x, a, b, quality="HQ")
        t = np.arange(len(y)) * a / b - (n0 + shift)
        k = np.rint(t * L).astype(np.int64)
        for kk, v in zip(k, y):
            if kk >= 0 and kk not in grid:
                grid[kk] = v
    return L, grid


if __name__ == "__main__":
    out = open(sys.argv[1], "wb")
    for a, b in PAIRS:
        L, grid = kernel_grid(a, b)
        kmax = max(grid)
        arr = np.array([grid.get(k, 0.0) for k in range(kmax + 1)], dtype=np.float64)
        # float32 noise floor of the converter is ~1e-8; the kernel is below
        # 1e-7 (-140 dB) beyond its support, so cut where it last exceeds 2e-7
        nz = np.where(np.abs(arr) > 2e-7)[0]
        cnt = int(nz[-1]) + 2  # keep one trailing zero
        arr = arr[:cnt].astype("<f4")
        out.write(struct.pack("<IIII", a, b, L, cnt))
        out.write(arr.tobytes())
        print(a, b, L, cnt, "support(samples)=%.1f" % (cnt / L))
