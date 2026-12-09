"""F6 -- guarded circular phase (`hvo6/phase.py`).

Phase is compared only where it is meaningful: sample-aligned pairs, voiced frames, harmonic
bins of the reference F0 below the maximum voiced frequency, loud and temporally coherent in
the reference.  On noise / unvoiced frames the loss is exactly zero (value and gradient).

Instead of ``angle()`` differences with anti-wrapping (non-smooth, NaN gradient at ``|X| = 0``)
it uses stabilised unit phasors ``U = S / sqrt(re^2 + im^2 + eps^2)`` and compares the
phase-advance phasors ``Q_t = U_t conj(U_{t-1})`` (instantaneous frequency) and
``Q_f = U_k conj(U_{k-1})`` (group delay) with a squared chord distance ``|Q_hat - Q_ref|^2 =
2 - 2 cos(delta)`` -- circular, smooth, no wrapping.  All complex arithmetic is done on real and
imaginary parts (MPS-safe).
"""
from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .auditory import fft_freqs
from .contracts import SR, PairingType, as_fp, db, fp32_region, resample_mask, safe_stft
from .source import harmonic_comb_mask, log_f0_posterior

PHASE_RES = (960, 1024, 240)


def unit_phasor(re: torch.Tensor, im: torch.Tensor, eps2: torch.Tensor | float) -> Tuple[torch.Tensor, torch.Tensor]:
    m = torch.sqrt(re * re + im * im + eps2)
    return re / m, im / m


def phasor_mul_conj(ar, ai, br, bi):
    """``a * conj(b)`` on (re, im) pairs."""
    return ar * br + ai * bi, ai * br - ar * bi


class GuardedCircularPhaseLoss(nn.Module):
    family = "F6"

    def __init__(self, res: Tuple[int, int, int] = PHASE_RES, mvf_hz: float = 5000.0, voicing_gate: float = 0.5,
                 coherence_gate: float = 0.7, dynamic_range_db: float = 40.0, comb_sharpness: float = 8.0,
                 eps_rel: float = 1e-6, w_time: float = 1.0, w_freq: float = 1.0) -> None:
        super().__init__()
        self.res = tuple(res)
        self.mvf_hz, self.voicing_gate, self.coherence_gate = float(mvf_hz), float(voicing_gate), float(coherence_gate)
        self.dr_db, self.sharp, self.eps_rel = float(dynamic_range_db), float(comb_sharpness), float(eps_rel)
        self.w_time, self.w_freq = float(w_time), float(w_freq)

    @torch.no_grad()
    def gate(self, Xr: torch.Tensor, f0: torch.Tensor, voicing: torch.Tensor, mvf: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Constant gates ``[B, F, N]`` (bins) for the reference spectrum."""
        re, im = Xr.real, Xr.imag
        Pr = re * re + im * im
        f = fft_freqs(self.res[1], SR, Pr)
        v = voicing * (voicing > self.voicing_gate).to(voicing.dtype)
        H = harmonic_comb_mask(f, f0, v, sharpness=self.sharp)
        below = torch.sigmoid((mvf[:, None, None] - f[None, :, None]) / 100.0) * (f[None, :, None] < mvf[:, None, None]).to(Pr.dtype)
        L = db(Pr, -150.0)
        loud = torch.sigmoid((L - (L.amax(1, keepdim=True) - self.dr_db)) / 3.0)
        eps2 = self.eps_rel * Pr.mean(1, keepdim=True) + 1e-20
        ur, ui = unit_phasor(re, im, eps2)
        qr, qi = phasor_mul_conj(ur[..., 1:], ui[..., 1:], ur[..., :-1], ui[..., :-1])
        cr = F.avg_pool1d(F.pad(qr.flatten(0, 1)[:, None], (1, 1), mode="replicate"), 3, stride=1)[:, 0].view_as(qr)
        ci = F.avg_pool1d(F.pad(qi.flatten(0, 1)[:, None], (1, 1), mode="replicate"), 3, stride=1)[:, 0].view_as(qi)
        coh = torch.sqrt(cr * cr + ci * ci)
        coh = F.pad(coh, (1, 0), mode="replicate")
        coherent = torch.sigmoid((coh - self.coherence_gate) / 0.05) * (coh > self.coherence_gate).to(coh.dtype)
        g = H * below * loud * coherent
        return {"bin": g, "eps2": eps2}

    def forward(self, y_hat: torch.Tensor, y: torch.Tensor, f0_ref: Optional[torch.Tensor] = None,
                voicing_ref: Optional[torch.Tensor] = None, mvf_hz: Optional[float | torch.Tensor] = None,
                pairing: PairingType = PairingType.SAMPLE_ALIGNED) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        yh, yr = as_fp(y_hat), as_fp(y).detach()
        if PairingType(pairing) is not PairingType.SAMPLE_ALIGNED:
            return yh.sum() * 0.0, {"gate_mass": torch.tensor(0.0)}
        n = min(yh.shape[-1], yr.shape[-1])
        yh, yr = yh[..., :n], yr[..., :n]
        with fp32_region(yh.device.type):
            win, n_fft, hop = self.res
            Xh, Xr = safe_stft(yh, n_fft, hop, win), safe_stft(yr, n_fft, hop, win)
            N = Xh.shape[-1]
            with torch.no_grad():
                if f0_ref is None or voicing_ref is None:
                    post = log_f0_posterior(yr)
                    f0_ref = 2.0 ** post["log2f0"] if f0_ref is None else f0_ref
                    voicing_ref = post["voicing"] if voicing_ref is None else voicing_ref
                f0N = resample_mask(f0_ref, N, yh)
                vN = resample_mask(voicing_ref, N, yh).clamp(0, 1)
                mvf = torch.as_tensor(self.mvf_hz if mvf_hz is None else mvf_hz, dtype=yh.dtype, device=yh.device)
                mvf = mvf.expand(yh.shape[0]) if mvf.dim() == 0 else mvf
                G = self.gate(Xr, f0N, vN, mvf)
            g, eps2 = G["bin"], G["eps2"]
            hr, hi_ = unit_phasor(Xh.real, Xh.imag, eps2)
            rr, ri = unit_phasor(Xr.real, Xr.imag, eps2)
            # temporal phase advance
            qh = phasor_mul_conj(hr[..., 1:], hi_[..., 1:], hr[..., :-1], hi_[..., :-1])
            qr = phasor_mul_conj(rr[..., 1:], ri[..., 1:], rr[..., :-1], ri[..., :-1])
            gt = g[..., 1:] * g[..., :-1]
            dt = (qh[0] - qr[0]) ** 2 + (qh[1] - qr[1]) ** 2
            lt = (gt * dt).sum() / gt.sum().clamp_min(1.0)
            # frequency phase advance (group delay)
            fh = phasor_mul_conj(hr[:, 1:], hi_[:, 1:], hr[:, :-1], hi_[:, :-1])
            fr = phasor_mul_conj(rr[:, 1:], ri[:, 1:], rr[:, :-1], ri[:, :-1])
            gf = g[:, 1:] * g[:, :-1]
            df = (fh[0] - fr[0]) ** 2 + (fh[1] - fr[1]) ** 2
            lf = (gf * df).sum() / gf.sum().clamp_min(1.0)
            loss = self.w_time * lt + self.w_freq * lf
        return loss, {"time": lt.detach(), "freq": lf.detach(), "gate_mass": g.sum().detach()}


__all__ = ["PHASE_RES", "unit_phasor", "phasor_mul_conj", "GuardedCircularPhaseLoss"]
