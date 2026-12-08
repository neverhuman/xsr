"""Speckle-invariant multi-pool aperiodic loss & two-draw cross-seed diversity (`hvo5/frication.py`).

Why v4 killed the stochastic ERB noise branch N:
  Paired per-bin mel/STFT losses penalize a *perfect* stochastic Gaussian fricative draw by ~8x more
  than deterministic stem T reading target speckle from the mel.

This module supervises aperiodic energy strictly through:
  1. Multi-pool log-ERB band energy (pooled over 1, 2, 4, 8 frames = 10-80 ms) with Huber(delta=2 dB)
     + one-sided floor protection (prevents muting fricatives to dodge clock penalties).
  2. Two-draw squared cross-seed waveform cosine diversity loss (same acoustic conditioning,
     two independent noise draws -> forces stochastic realization independence while blocking
     polarity-flip evasion).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..living_voice_loss_v4 import build_hybrid_erb96_matrix
from .clock import fft_bandpass


class SpeckleInvariantAperiodicLoss(nn.Module):
    """Multi-scale time-pooled 96-band hybrid ERB log-energy loss (ZERO per-bin phase/speckle penalty!)."""

    def __init__(
        self,
        sr: int = 48_000,
        n_fft: int = 2048,
        hop: int = 480,
        win: int = 1920,
        pools: tuple[int, ...] = (1, 2, 4, 8),
        eps: float = 1e-9,
    ) -> None:
        super().__init__()
        self.sr = sr
        self.n_fft = n_fft
        self.hop = hop
        self.win = win
        self.pools = pools
        self.eps = float(eps)
        fb, centers = build_hybrid_erb96_matrix(n_fft, sr=sr)
        # Normalize columns to sum to 1 for interpretable per-band energy
        fb = fb / fb.sum(dim=0, keepdim=True).clamp(min=1e-6)
        self.register_buffer("erb_fb", fb)  # [F, 96]
        self.register_buffer("erb_centers", centers)  # [96]
        self.register_buffer("hann", torch.hann_window(win, periodic=True))

    def _erb_power(self, y: torch.Tensor) -> torch.Tensor:
        """Returns [B, 96, T] frame-wise hybrid-ERB power."""
        X = torch.stft(
            y,
            n_fft=self.n_fft,
            hop_length=self.hop,
            win_length=self.win,
            window=self.hann.to(dtype=y.dtype, device=y.device),
            center=False,
            return_complex=True,
        )
        p = X.real * X.real + X.imag * X.imag  # [B, F, T]
        return torch.einsum("bft,fm->bmt", p, self.erb_fb.to(dtype=y.dtype, device=y.device))

    def forward(
        self,
        y_pred: torch.Tensor,
        y_ref: torch.Tensor,
        frame_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        with torch.amp.autocast(device_type=y_pred.device.type, enabled=False):
            yp = y_pred.float()
            yr = y_ref.float()
            if yp.dim() == 1:
                yp, yr = yp.unsqueeze(0), yr.unsqueeze(0)
            n = min(yp.shape[-1], yr.shape[-1])
            yp, yr = yp[:, :n], yr[:, :n]
            if n < self.win:
                return yp.new_zeros(()), {}

            ep = self._erb_power(yp)  # [B, 96, T]
            er = self._erb_power(yr)  # [B, 96, T]
            T = ep.shape[-1]
            m = frame_mask[:, :T].float().unsqueeze(1) if frame_mask is not None else None

            total = yp.new_zeros(())
            n_used = 0
            for k in self.pools:
                if T < k:
                    continue
                if k > 1:
                    ep_k = F.avg_pool1d(ep, kernel_size=k, stride=max(1, k // 2))
                    er_k = F.avg_pool1d(er, kernel_size=k, stride=max(1, k // 2))
                    mk = F.avg_pool1d(m, kernel_size=k, stride=max(1, k // 2)) if m is not None else None
                else:
                    ep_k, er_k, mk = ep, er, m

                # Convert to dB (10 * log10)
                diff_db = 10.0 * (torch.log10(ep_k + self.eps) - torch.log10(er_k + self.eps))
                # Huber(delta=2.0 dB) + soft one-sided under-level guard below -3 dB (anti-muting!)
                h = F.huber_loss(diff_db, torch.zeros_like(diff_db), reduction="none", delta=2.0)
                under = 0.25 * F.relu(-diff_db - 3.0)
                loss_k = h + under
                if mk is not None:
                    loss_k = (loss_k * mk).sum() / (mk.sum() * ep.shape[1]).clamp(min=1.0)
                else:
                    loss_k = loss_k.mean()
                total = total + loss_k
                n_used += 1

            out = total / max(n_used, 1)
            # Diagnostic: median 4-16 kHz dB error
            hi_mask = (self.erb_centers >= 4000.0) & (self.erb_centers <= 16000.0)
            hi_diff = 10.0 * (torch.log10(ep[:, hi_mask] + self.eps) - torch.log10(er[:, hi_mask] + self.eps))
            return out, {"aperiodic_erb_db": hi_diff.detach().abs().mean()}


def two_draw_diversity_loss(
    y_seed1: torch.Tensor,
    y_seed2: torch.Tensor,
    sr: int = 48_000,
    hop: int = 480,
    band_hz: tuple[float, float] = (4000.0, 12000.0),
    unvoiced_mask: torch.Tensor | None = None,
    target_cos_sq: float = 0.02,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Penalizes excess SQUARED cross-seed waveform cosine on active frication tiles (blocks polarity-flip evasion).

    In v4.0.0, 4-8 kHz cross-seed cosine was 0.99979 (cos^2 = 0.9996) because stem T ignored the noise seed!
    For independent band-limited noise on 480-sample tiles, E[cos^2] ~ 1 / (2 * BW * 0.01s) ~ 0.006-0.012.
    """
    with torch.amp.autocast(device_type=y_seed1.device.type, enabled=False):
        y1 = fft_bandpass(y_seed1.float(), sr, *band_hz)
        y2 = fft_bandpass(y_seed2.float(), sr, *band_hz)
        if y1.dim() == 1:
            y1, y2 = y1.unsqueeze(0), y2.unsqueeze(0)
        B, N = y1.shape
        nt = N // hop
        if nt < 1:
            return y1.new_zeros(()), {"cross_seed_cos_sq": y1.new_zeros(())}
        t1 = y1[:, : nt * hop].view(B, nt, hop)
        t2 = y2[:, : nt * hop].view(B, nt, hop)
        e1 = (t1 * t1).sum(dim=-1)
        e2 = (t2 * t2).sum(dim=-1)
        dot = (t1 * t2).sum(dim=-1)
        cos = dot / torch.sqrt(e1 * e2 + 1e-14)
        cos_sq = cos * cos

        # Focus on active tiles (top energy / unvoiced) so silent tiles don't dilute gradient
        active = ((e1 + e2) > 1e-7).float()
        if unvoiced_mask is not None:
            m = min(nt, int(unvoiced_mask.shape[-1]))
            cos_sq = cos_sq[:, :m]
            active = active[:, :m] * unvoiced_mask[:, :m].float()
        denom = active.sum().clamp(min=1.0)
        excess = F.relu(cos_sq - target_cos_sq)
        loss = (excess * active).sum() / denom
        mean_cos_sq = (cos_sq.detach() * active).sum() / denom
        return loss, {"cross_seed_cos_sq": mean_cos_sq}
