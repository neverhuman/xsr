"""Unit tests for XSR v6.2 vocoders (Arm A ComplexVocos48kV62 & Arm B Pqmf4Vocoder48kV62)."""
from __future__ import annotations

import math

import pytest
import torch

from xsr.models.vocoder_v62 import (
    VOCODER_V62_PRESETS,
    PQMF4Filterbank,
    build_v62_vocoder,
    estimate_v62_vocoder_macs_per_sec,
)


def test_pqmf4_roundtrip_snr_and_determinism() -> None:
    pqmf1 = PQMF4Filterbank(n_bands=4, taps=64, beta=9.0)
    pqmf2 = PQMF4Filterbank(n_bands=4, taps=64, beta=9.0)
    assert torch.equal(pqmf1.analysis_filter, pqmf2.analysis_filter)
    assert torch.equal(pqmf1.synthesis_filter, pqmf2.synthesis_filter)

    gen = torch.Generator().manual_seed(42)
    x = torch.randn(2, 48_000, generator=gen)
    sub = pqmf1.analysis(x)
    assert sub.shape == (2, 4, 12_000)
    y = pqmf1.synthesis(sub)
    assert y.shape == (2, 48_000)
    err = y[:, 128:-128] - x[:, 128:-128]
    snr = 10.0 * math.log10((x[:, 128:-128].pow(2).mean() / err.pow(2).mean()).item())
    assert snr > 60.0, f"PQMF4 round-trip SNR too low: {snr:.2f} dB"


@pytest.mark.parametrize("preset_name", list(VOCODER_V62_PRESETS.keys()))
def test_v62_vocoder_shapes_grads_and_macs(preset_name: str) -> None:
    cfg, mod = build_v62_vocoder(preset_name)
    assert cfg.n_mels == 128
    B, T = 2, 32
    mel = torch.randn(B, T, 128)
    pros = torch.randn(B, T, 3)
    ap = torch.rand(B, T, 4)
    f0 = torch.full((B, T), 220.0)
    vuv = torch.ones(B, T)
    res = mod(mel, prosody=pros, ap_4band=ap, f0_hz=f0, vuv=vuv, return_result=True)
    assert res.waveform.shape == (B, cfg.output_samples(T))
    assert torch.isfinite(res.waveform).all()

    loss = res.waveform.pow(2).mean()
    loss.backward()
    for name, p in mod.named_parameters():
        assert p.grad is not None, f"{preset_name}: missing grad on {name}"
        assert torch.isfinite(p.grad).all(), f"{preset_name}: non-finite grad on {name}"

    macs = estimate_v62_vocoder_macs_per_sec(cfg)
    assert macs["total_macs_m"] > 100.0
