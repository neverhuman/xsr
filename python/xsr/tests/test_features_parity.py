from __future__ import annotations

import os
import sys

import numpy as np
import torch

from xsr.features import (
    SAMPLE_RATE,
    GlobalCMVN,
    InverseGlobalCMVN,
    LogMel,
    extract_f0_energy,
    istft_jsr,
    num_mel_frames,
    stft_jsr,
)


def _synth_wav(n: int = 16000) -> torch.Tensor:
    t = torch.arange(n, dtype=torch.float32) / SAMPLE_RATE
    return (
        0.4 * torch.sin(2 * np.pi * 220.0 * t)
        + 0.25 * torch.sin(2 * np.pi * 660.0 * t)
        + 0.1 * torch.cos(2 * np.pi * 1760.0 * t)
    )


def test_logmel_matches_jsr_bit_exact():
    jsr_py = "/home/ubuntu/jsr/python/ultra"
    if not os.path.isdir(jsr_py):
        return
    sys.path.insert(0, jsr_py)
    from train.features import LogMel as JsrLogMel

    wav = _synth_wav(24321)
    a = LogMel()(wav)
    b = JsrLogMel()(wav)
    assert a.shape == b.shape
    assert torch.equal(a, b), f"max diff = {(a - b).abs().max().item()}"


def test_istft_jsr_lossless_steady_state():
    wav = _synth_wav(16000)
    re, im = stft_jsr(wav)
    rec = istft_jsr(re, im)
    # Compare steady-state interior [400 : len - 400]
    n = min(len(wav), len(rec))
    err = wav[400 : n - 400] - rec[400 : n - 400]
    snr_db = 10.0 * torch.log10((wav[400 : n - 400] ** 2).mean() / (err ** 2).mean().clamp(min=1e-16))
    assert float(snr_db) > 100.0, f"expected >100 dB SNR, got {snr_db:.2f} dB"


def test_cmvn_roundtrip():
    x = torch.randn(4, 50, 80)
    cmvn = GlobalCMVN(80)
    cmvn.set_stats([x[0], x[1]])
    inv = InverseGlobalCMVN(80)
    inv.load_from_cmvn(cmvn.mean, cmvn.istd)
    rec = inv(cmvn(x))
    assert (rec - x).abs().max().item() < 1e-5


def test_f0_energy_alignment():
    wav = _synth_wav(16000)
    pcm = (wav.numpy() * 30000.0).astype(np.int16)
    lf0, vuv, le, snr = extract_f0_energy(pcm)
    nf = num_mel_frames(len(pcm))
    assert lf0.shape == (nf,)
    assert vuv.shape == (nf,)
    assert le.shape == (nf,)
    assert np.isfinite(lf0).all() and np.isfinite(le).all()
    assert vuv.mean() > 0.5  # tonal signal should be voiced
    assert np.isfinite(snr)
