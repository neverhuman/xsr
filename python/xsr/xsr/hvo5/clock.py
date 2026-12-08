"""Exact O(N) shift-invariant cyclostationary clock-texture loss (`hvo5/clock.py`).

Directly penalizes hop-locked 10 ms (480-sample @ 48 kHz) repeating waveform templates in
high-frequency consonant & pause bands:
    C_{l, m} = (1 / D) * sum_n y[n] * y[n - l] * exp(-2*pi*i*m*n / H)
    S(y)     = (1 / |L|) * sum_{l in L} sum_{m=1}^{M} |C_{l, m}|^2
Computed via exact modulo-H folding + rFFT in O(N) time with full FP32/FP64 autograd.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


DEFAULT_LAGS: tuple[int, ...] = (0, 1, 3, 7, 17, 31, 61, 113)


def fft_bandpass(x: torch.Tensor, sr: int, lo_hz: float, hi_hz: float, taper_hz: float = 200.0) -> torch.Tensor:
    """Self-adjoint zero-phase cosine-tapered real-FFT bandpass (exact adjoint for clean gradients)."""
    orig_dtype = x.dtype
    x32 = x.float()
    n = x32.shape[-1]
    X = torch.fft.rfft(x32, n=n, dim=-1)
    freqs = torch.fft.rfftfreq(n, d=1.0 / float(sr), device=x32.device, dtype=x32.dtype)
    # Smooth raised-cosine edges avoid Gibbs ringing while keeping strict band localization
    lo_t = ((freqs - (lo_hz - taper_hz)) / max(taper_hz, 1.0)).clamp(0.0, 1.0)
    hi_t = (((hi_hz + taper_hz) - freqs) / max(taper_hz, 1.0)).clamp(0.0, 1.0)
    mask = 0.5 * (1.0 - torch.cos(torch.pi * lo_t)) * 0.5 * (1.0 - torch.cos(torch.pi * hi_t))
    y = torch.fft.irfft(X * mask, n=n, dim=-1)
    return y.to(orig_dtype)


def clock_texture_score_torch(
    y_band: torch.Tensor,
    hop: int = 480,
    lags: tuple[int, ...] = DEFAULT_LAGS,
    m_max: int = 32,
    eps: float = 1e-16,
    mask: torch.Tensor | None = None,
    circular: bool = False,
) -> torch.Tensor:
    """Differentiable cyclostationary clock score S(y_band) -> shape [B].

    Properties:
      - Exact circular-shift invariance (<1e-14 in float64) when `circular=True` and `N % hop == 0`.
      - Scale- and polarity-invariant (normalizes by energy D = sum(y^2) + N*eps).
      - Lag 0 catches periodic amplitude modulation; nonzero lags catch repeated waveform shapes
        even under random per-frame polarity flips.
    """
    if y_band.dim() == 1:
        y_band = y_band.unsqueeze(0)
    B, N = y_band.shape
    if mask is not None:
        m = mask.to(dtype=y_band.dtype)
        if m.dim() == 1:
            m = m.unsqueeze(0)
        y_eff = y_band * m
        d = (y_eff * y_eff).sum(dim=-1) + m.sum(dim=-1).clamp(min=1.0) * eps
    else:
        y_eff = y_band
        d = (y_eff * y_eff).sum(dim=-1) + float(N) * eps

    rem = N % hop
    pad = (hop - rem) % hop

    total = y_band.new_zeros((B,))
    for lag in lags:
        if lag == 0:
            prod = y_eff * y_eff
        elif circular:
            prod = y_eff * torch.roll(y_eff, shifts=lag, dims=-1)
        else:
            if lag >= N:
                continue
            p_valid = y_eff[:, lag:] * y_eff[:, :-lag]
            prod = F.pad(p_valid, (lag, 0))
        if pad > 0:
            prod = F.pad(prod, (0, pad))
        folded = prod.view(B, -1, hop).sum(dim=1)  # [B, hop]
        c_m = torch.fft.rfft(folded, dim=-1)[:, 1 : m_max + 1] / d.unsqueeze(-1)
        total = total + (c_m.real * c_m.real + c_m.imag * c_m.imag).sum(dim=-1)
    return total / float(len(lags))


class CyclostationaryClockLoss(nn.Module):
    """Multi-band cyclostationary frame-clock excess penalty above human L0 noise floor.

    Applies smooth Huber-tail excess penalty when S(y_pred) exceeds human threshold `thresh_s`:
      e = relu((S - thresh) / scale)
      psi(e) = 0.5 * e^2  (e <= 2.0)  else  2.0 * (e - 1.0)
    Strictly FP32 internal math (disables autocast) to preserve precision on quiet tails.
    """

    def __init__(
        self,
        sr: int = 48_000,
        hop: int = 480,
        bands: tuple[tuple[float, float], ...] = ((4000.0, 8000.0), (8000.0, 12000.0), (12000.0, 16000.0)),
        thresh_s: tuple[float, ...] = (0.025, 0.030, 0.035),
        scale_s: tuple[float, ...] = (0.015, 0.015, 0.020),
        lags: tuple[int, ...] = DEFAULT_LAGS,
        m_max: int = 32,
    ) -> None:
        super().__init__()
        self.sr = sr
        self.hop = hop
        self.bands = bands
        self.thresh_s = thresh_s
        self.scale_s = scale_s
        self.lags = lags
        self.m_max = m_max

    def forward(
        self,
        y_pred: torch.Tensor,
        unvoiced_sample_mask: torch.Tensor | None = None,
        y_ref: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        with torch.amp.autocast(device_type=y_pred.device.type, enabled=False):
            y32 = y_pred.float()
            yr32 = y_ref.float() if y_ref is not None else None
            m32 = unvoiced_sample_mask.float() if unvoiced_sample_mask is not None else None
            total = y32.new_zeros(())
            diag: dict[str, torch.Tensor] = {}
            for (lo, hi), thr, sc in zip(self.bands, self.thresh_s, self.scale_s):
                yb = fft_bandpass(y32, self.sr, lo, hi)
                s_val = clock_texture_score_torch(yb, self.hop, self.lags, self.m_max, mask=m32)
                if yr32 is not None:
                    yrb = fft_bandpass(yr32, self.sr, lo, hi)
                    s_ref = clock_texture_score_torch(yrb, self.hop, self.lags, self.m_max, mask=m32).detach()
                    eff_thr = torch.clamp(s_ref, min=thr)
                else:
                    eff_thr = thr
                e = F.relu((s_val - eff_thr) / max(sc, 1e-6))
                # Huber-like linear tail (never clamps gradients to 0 on severe violations!)
                psi = torch.where(e <= 2.0, 0.5 * e * e, 2.0 * (e - 1.0))
                total = total + psi.mean()
                tag = f"clk_{int(lo//1000)}_{int(hi//1000)}k"
                diag[tag] = s_val.detach().mean()
            return total / max(len(self.bands), 1), diag
