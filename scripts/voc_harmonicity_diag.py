#!/usr/bin/env python3
"""Vocoder A/B spectral diagnostic on identical acoustic input (Gate B screen WAVs).

For each clip: band LTAS difference, harmonic-to-interharmonic ratio (HIR) per band on
voiced frames (F0 from harvest on the reference vocoder, or per-file with ``--own-f0``),
and noise floor in near-silent frames. Prints per-band means of (test - ref) across clips.
"""
from __future__ import annotations

import glob
import os
import sys

import numpy as np
import pyworld as pw
import soundfile as sf

NFFT, HOP = 4096, 480
BANDS = [(50, 1000), (1000, 2000), (2000, 4000), (4000, 8000), (8000, 12000), (12000, 20000)]
HBANDS = [(50, 1000), (1000, 2000), (2000, 4000), (4000, 8000)]


def frames(x: np.ndarray) -> np.ndarray:
    win = np.hanning(NFFT)
    n = 1 + max(0, (len(x) - NFFT) // HOP)
    idx = np.arange(NFFT)[None, :] + HOP * np.arange(n)[:, None]
    return np.abs(np.fft.rfft(x[idx] * win, axis=1)) ** 2


def own_f0(x: np.ndarray, sr: int) -> np.ndarray:
    f0, _ = pw.harvest(x, sr, f0_floor=70, f0_ceil=500, frame_period=1000 * HOP / sr)
    return f0[NFFT // 2 // HOP :]


def analyse(path: str, f0_frames: np.ndarray, sr: int, *, use_own_f0: bool = False):
    x, _ = sf.read(path, dtype="float64")
    if use_own_f0:
        f0_frames = own_f0(x, sr)
    p = frames(x)
    freqs = np.fft.rfftfreq(NFFT, 1 / sr)
    ltas = [10 * np.log10(p[:, (freqs >= a) & (freqs < b)].mean() + 1e-20) for a, b in BANDS]
    hir = {b: [] for b in HBANDS}
    n = min(len(p), len(f0_frames))
    for i in range(n):
        f0 = f0_frames[i]
        if f0 <= 0:
            continue
        for a, b in HBANDS:
            ks = np.arange(max(1, int(np.ceil(a / f0))), int(b / f0))
            if len(ks) < 1:
                continue
            on = np.interp(ks * f0, freqs, p[i])
            off = np.interp((ks + 0.5) * f0, freqs, p[i])
            hir[(a, b)].append(10 * np.log10(on.sum() + 1e-20) - 10 * np.log10(off.sum() + 1e-20))
    e = 10 * np.log10(p.sum(axis=1) + 1e-20)
    quiet = e[:n] < e.max() - 50
    floor = float(e[:n][quiet].mean()) if quiet.any() else float("nan")
    return np.array(ltas), {k: float(np.mean(v)) if v else float("nan") for k, v in hir.items()}, floor, quiet


def main(argv: list[str] | None = None) -> None:
    args = sys.argv[1:] if argv is None else argv
    use_own_f0 = "--own-f0" in args
    pos = [a for a in args if a != "--own-f0"]
    if len(pos) < 2:
        raise SystemExit("Usage: voc_harmonicity_diag.py [--own-f0] <ref_dir> <test_dir> [<test_dir> ...]")
    ref_dir, *test_dirs = pos

    rows: dict[str, list] = {d: [] for d in test_dirs}
    ref_rows = []
    for ref in sorted(glob.glob(os.path.join(ref_dir, "*.wav"))):
        uid = os.path.basename(ref)
        x, sr = sf.read(ref, dtype="float64")
        f0, _ = pw.harvest(x, sr, f0_floor=70, f0_ceil=500, frame_period=1000 * HOP / sr)
        # frame i of frames() is centred at i*HOP + NFFT/2 samples; harvest frame j at j*HOP
        shift = NFFT // 2 // HOP
        f0f = f0[shift:]
        r = analyse(ref, f0f, sr, use_own_f0=use_own_f0)
        ref_rows.append(r)
        for d in test_dirs:
            rows[d].append(analyse(os.path.join(d, uid), f0f, sr, use_own_f0=use_own_f0))

    print(f"clips: {len(ref_rows)}  ref: {os.path.basename(ref_dir)}")
    print("band LTAS (test - ref, dB):", "  ".join(f"{a // 1000 if a >= 1000 else a}-{b // 1000}k" for a, b in BANDS))
    for d in test_dirs:
        dl = np.mean([t[0] - r[0] for t, r in zip(rows[d], ref_rows)], axis=0)
        print(f"  {os.path.basename(d)[:34]:34s}", "  ".join(f"{v:+6.2f}" for v in dl))
    print("harmonic-to-interharmonic ratio, voiced frames (dB):")
    print(
        f"  {'ref ' + os.path.basename(ref_dir)[:30]:34s}",
        "  ".join(f"{a}-{b}:{np.nanmean([r[1][(a, b)] for r in ref_rows]):6.2f}" for a, b in HBANDS),
    )
    for d in test_dirs:
        print(
            f"  {os.path.basename(d)[:34]:34s}",
            "  ".join(f"{a}-{b}:{np.nanmean([t[1][(a, b)] for t in rows[d]]):6.2f}" for a, b in HBANDS),
        )
    print("noise floor in frames >50 dB below clip peak (frame energy dB):")
    print(f"  {'ref':34s} {np.nanmean([r[2] for r in ref_rows]):7.2f}")
    for d in test_dirs:
        print(f"  {os.path.basename(d)[:34]:34s} {np.nanmean([t[2] for t in rows[d]]):7.2f}")


if __name__ == "__main__":
    main()
