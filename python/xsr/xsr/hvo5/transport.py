"""Paired 2 ms Smooth 1D Wasserstein-1 Consonant Temporal-Transport Loss (`hvo5/transport.py`).

Solves the Texture-Level-Timing Trilemma proved in XSR_v5_Speech_Quality_Engineering_Spec.md:
transferring fricative energy from T -> N without explicit 2 ms temporal-transport supervision
smears consonant onsets (2.42 ms -> 5.08-9.20 ms).

For low anchor [300, 3500] Hz and high bands [4000, 8000] & [8000, 12000] Hz:
  1. Bandpass via self-adjoint real-FFT projection.
  2. 2 ms hop (96 samples @ 48 kHz) mean-squared energy smoothed by [1, 2, 3, 2, 1] / 9.
  3. Signed level error A_b = (10 / ln 10) * ln(Z_pred / Z_ref) dB (pseudo-Huber delta=2 dB).
  4. Smooth 1D W1 transport W_b = dt * sum_i (sqrt(D_i^2 + delta^2) - delta) ms on normalized mass.
  5. Relative high-minus-low centroid lag R_b = (mu_pred,b - mu_ref,b) - (mu_pred,lo - mu_ref,lo) ms.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .clock import fft_bandpass


def _pseudo_huber(x: torch.Tensor) -> torch.Tensor:
    return torch.sqrt(1.0 + x * x) - 1.0


class ConsonantTemporalTransportLoss(nn.Module):
    """Differentiable 2 ms W1 temporal transport + signed level + high-minus-low lag loss."""

    def __init__(
        self,
        sr: int = 48_000,
        hop_ms: float = 2.0,
        low_band: tuple[float, float] = (300.0, 3500.0),
        high_bands: tuple[tuple[float, float], ...] = ((4000.0, 8000.0), (8000.0, 12000.0)),
        eps: float = 1e-11,
        w1_delta: float = 1e-5,
    ) -> None:
        super().__init__()
        self.sr = sr
        self.hop_ms = float(hop_ms)
        self.hop_s = max(1, int(round(sr * hop_ms / 1000.0)))  # 96 samples @ 48 kHz
        self.low_band = low_band
        self.high_bands = high_bands
        self.eps = float(eps)
        self.w1_delta = float(w1_delta)
        kern = torch.tensor([1.0, 2.0, 3.0, 2.0, 1.0], dtype=torch.float32) / 9.0
        self.register_buffer("smooth_kern", kern.view(1, 1, 5))

    def _envelope_2ms(self, y_band: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns (mass_pdf [B, T], total_energy [B], centroid_ms [B])."""
        B, N = y_band.shape
        T = N // self.hop_s
        frames = y_band[:, : T * self.hop_s].view(B, T, self.hop_s)
        e = (frames * frames).mean(dim=-1)  # [B, T]
        # Reflect-padded [1,2,3,2,1]/9 smoothing (matches event_probe.py)
        k = self.smooth_kern.to(dtype=e.dtype, device=e.device)
        e_sm = F.conv1d(F.pad(e.unsqueeze(1), (2, 2), mode="reflect"), k).squeeze(1) + self.eps
        z = e_sm.sum(dim=-1)  # [B]
        p = e_sm / z.unsqueeze(-1)
        t_ms = torch.arange(T, device=e.device, dtype=e.dtype) * self.hop_ms
        mu = (p * t_ms.unsqueeze(0)).sum(dim=-1)
        return p, z, mu

    def forward(
        self,
        y_pred: torch.Tensor,
        y_ref: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        with torch.amp.autocast(device_type=y_pred.device.type, enabled=False):
            yp = y_pred.float()
            yr = y_ref.float()
            if yp.dim() == 1:
                yp = yp.unsqueeze(0)
                yr = yr.unsqueeze(0)
            n = min(yp.shape[-1], yr.shape[-1])
            yp, yr = yp[:, :n], yr[:, :n]
            if n < self.hop_s * 6:
                z = yp.new_zeros(())
                return z, {}

            lo_p = fft_bandpass(yp, self.sr, *self.low_band, taper_hz=100.0)
            lo_r = fft_bandpass(yr, self.sr, *self.low_band, taper_hz=100.0)
            _, _, mu_p_lo = self._envelope_2ms(lo_p)
            _, _, mu_r_lo = self._envelope_2ms(lo_r)

            scale_db = 10.0 / math.log(10.0)
            total = yp.new_zeros(())
            diag: dict[str, torch.Tensor] = {}

            for lo, hi in self.high_bands:
                bp = fft_bandpass(yp, self.sr, lo, hi, taper_hz=200.0)
                br = fft_bandpass(yr, self.sr, lo, hi, taper_hz=200.0)
                p, zp, mu_p = self._envelope_2ms(bp)
                q, zr, mu_r = self._envelope_2ms(br)

                # 1. Signed level (dB)
                a_db = scale_db * (torch.log(zp) - torch.log(zr))
                l_lvl = _pseudo_huber(a_db / 2.0)

                # 2. Smooth 1D Wasserstein-1 temporal transport (ms)
                cdf_diff = torch.cumsum(p - q, dim=-1)
                w1_ms = self.hop_ms * (torch.sqrt(cdf_diff * cdf_diff + self.w1_delta * self.w1_delta) - self.w1_delta).sum(dim=-1)

                # 3. Relative high-minus-low centroid lag (ms)
                r_lag = (mu_p - mu_r) - (mu_p_lo - mu_r_lo)
                l_lag = _pseudo_huber(r_lag / 10.0)

                band_loss = (w1_ms / 10.0 + l_lvl + l_lag).mean()
                total = total + band_loss

                tag = f"{int(lo//1000)}_{int(hi//1000)}k"
                diag[f"w1_ms_{tag}"] = w1_ms.detach().mean()
                diag[f"lvl_abs_db_{tag}"] = a_db.detach().abs().mean()
                diag[f"lag_ms_{tag}"] = r_lag.detach().abs().mean()

            return total / float(len(self.high_bands)), diag
