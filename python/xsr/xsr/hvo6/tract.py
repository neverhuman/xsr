"""F4 -- vocal tract envelope, transitions and velopharyngeal port (`hvo6/tract.py`).

* pitch-aware liftered cepstral envelope: the lifter cut sits at half the (reference) pitch
  period, so harmonics never leak into the envelope (voiced) and unvoiced frames get a fixed
  1.25 ms lifter;
* delta / delta2 regression dynamics of the ERB envelope, weighted by the reference's own
  transition strength (CV / VC transitions dominate);
* velopharyngeal port flux: 200-450 Hz murmur vs the 850-1250 Hz anti-formant notch depth, its
  velocity, and the coupling of the two velocities, in (dilated) nasal contexts;
* subglottal resonance dispersion around 640 / 1400 / 2100 Hz.
"""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .auditory import band_power, erb_filterbank, fft_freqs
from .contracts import (
    SR,
    as_fp,
    complex_power,
    db,
    fp32_region,
    masked_corr,
    pseudo_huber,
    resample_mask,
    safe_stft,
    wmean,
)
from .source import SOURCE_RES, log_f0_posterior

TRACT_RES = SOURCE_RES       # 40 ms window, 5 ms hop, centred (shares the F0 grid)
SUBGLOTTAL_HZ = (640.0, 1400.0, 2100.0)


def _power(x: torch.Tensor, cache=None) -> torch.Tensor:
    if cache is not None:
        return cache.power(x, TRACT_RES)
    return complex_power(safe_stft(x, TRACT_RES[1], TRACT_RES[2], TRACT_RES[0]))


def pitch_aware_cepstral_envelope(P: torch.Tensor, f0: torch.Tensor, voicing: torch.Tensor, sr: int = SR,
                                  unvoiced_cut_s: float = 0.00125, softness: float = 2.0) -> torch.Tensor:
    """Liftered cepstral envelope (dB) ``[B, F, N]``; lifter cut at ``0.5 / f0`` (voiced) blended
    with ``unvoiced_cut_s`` by the (constant) voicing probability."""
    n_fft = 2 * (P.shape[1] - 1)
    L = db(P, -100.0)
    c = torch.fft.irfft(L, n=n_fft, dim=1)
    q = torch.arange(n_fft, device=P.device, dtype=P.dtype)
    qs = torch.minimum(q, n_fft - q)[None, :, None]
    with torch.no_grad():
        f0c = f0.to(P.dtype).clamp(50.0, 800.0)
        v = voicing.to(P.dtype).clamp(0, 1)
        qc = v * (0.5 * sr / f0c) + (1 - v) * (unvoiced_cut_s * sr)
        w = torch.sigmoid((qc[:, None, :] - qs) / softness)
    return torch.fft.rfft(c * w, dim=1).real


def regression_delta(x: torch.Tensor, k: int = 2) -> torch.Tensor:
    """Regression delta along the last axis over ``+-k`` frames (replicate padding)."""
    n = torch.arange(-k, k + 1, device=x.device, dtype=x.dtype)
    h = n / (n * n).sum()
    shp = x.shape
    y = F.conv1d(F.pad(x.reshape(-1, 1, shp[-1]), (k, k), mode="replicate"), h.flip(0)[None, None])
    return y.view(shp)


def _band_db(P: torch.Tensor, f: torch.Tensor, lo: float, hi: float) -> torch.Tensor:
    sel = ((f >= lo) & (f < hi)).to(P.dtype)
    return db((P * sel[None, :, None]).sum(1) / sel.sum().clamp_min(1.0), -120.0)


@torch.no_grad()
def nasal_context_mask(Pr: torch.Tensor, f: torch.Tensor, voicing: torch.Tensor, dilate_frames: int = 10) -> torch.Tensor:
    """Reference nasal-murmur frames (strong 200-450 Hz, weak 1-3 kHz, voiced), dilated by
    ``+-dilate_frames`` so the oral-nasal transitions are included."""
    rel = _band_db(Pr, f, 200, 450) - _band_db(Pr, f, 1000, 3000)
    m = voicing * torch.sigmoid((rel - 15.0) / 3.0)
    k = 2 * dilate_frames + 1
    return F.max_pool1d(m[:, None], k, stride=1, padding=dilate_frames)[:, 0]


class VelopharyngealPortFluxLoss(nn.Module):
    """Murmur level, anti-formant notch depth, notch velocity and murmur/notch velocity coupling."""

    family = "F4"

    def forward(self, Ph: torch.Tensor, Pr: torch.Tensor, f: torch.Tensor, ctx: torch.Tensor
                ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        def feats(P):
            mur = _band_db(P, f, 200, 450)
            notch = 0.5 * (_band_db(P, f, 600, 850) + _band_db(P, f, 1250, 1600)) - _band_db(P, f, 850, 1250)
            return mur, notch
        mh, nh = feats(Ph)
        mr, nr = feats(Pr)
        mass = ctx.sum(-1)
        pres = mass / (mass + 1.0)
        l_notch = (pres * wmean(pseudo_huber(nh - nr, 1.0), ctx)).mean()
        l_mur = (pres * wmean(pseudo_huber((mh - mh.mean(-1, keepdim=True)) - (mr - mr.mean(-1, keepdim=True)), 1.0), ctx)).mean()
        vh, vr = regression_delta(nh), regression_delta(nr)
        l_vel = (pres * wmean(pseudo_huber(vh - vr, 0.5), ctx)).mean() / 0.5
        ch = masked_corr(regression_delta(mh), vh, ctx, eps=1e-3)
        cr = masked_corr(regression_delta(mr), vr, ctx, eps=1e-3)
        l_cpl = (pres * pseudo_huber((ch - cr) / 0.1, 1.0)).mean()
        loss = l_notch + 0.5 * l_mur + l_vel + 0.5 * l_cpl
        return loss, {"notch": l_notch.detach(), "murmur": l_mur.detach(), "velocity": l_vel.detach(), "coupling": l_cpl.detach()}


def subglottal_dispersion(P: torch.Tensor, f: torch.Tensor, w: torch.Tensor, centers=SUBGLOTTAL_HZ,
                          half_bw: float = 150.0) -> torch.Tensor:
    """Per resonance: masked mean and std over time of the relative level (band minus flanks)
    -> ``[B, 2 * len(centers)]``."""
    out = []
    for fc in centers:
        rel = _band_db(P, f, fc - half_bw, fc + half_bw) - 0.5 * (
            _band_db(P, f, fc - 3 * half_bw, fc - half_bw) + _band_db(P, f, fc + half_bw, fc + 3 * half_bw))
        mu = wmean(rel, w)
        sd = torch.sqrt(wmean((rel - mu[:, None]) ** 2, w) + 1e-4)
        out += [mu, sd]
    return torch.stack(out, -1)


class VocalTractLoss(nn.Module):
    """F4 paired tract loss (Route A)."""

    family = "F4"

    def __init__(self, n_bands: int = 48, fmax: float = 12000.0, weights: Optional[Dict[str, float]] = None) -> None:
        super().__init__()
        self.n_bands, self.fmax = int(n_bands), float(fmax)
        self.w = {"envelope": 1.0, "delta": 1.0, "delta2": 0.5, "velo": 0.5, "subglottal": 0.25}
        if weights:
            self.w.update(weights)
        self.velo = VelopharyngealPortFluxLoss()

    def forward(self, y_hat: torch.Tensor, y: torch.Tensor, f0_ref: Optional[torch.Tensor] = None,
                voicing_ref: Optional[torch.Tensor] = None, nasal_mask: Optional[torch.Tensor] = None,
                cache=None) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        yh, yr = as_fp(y_hat), as_fp(y).detach()
        n = min(yh.shape[-1], yr.shape[-1])
        yh, yr = yh[..., :n], yr[..., :n]
        with fp32_region(yh.device.type):
            Ph, Pr = _power(yh, cache), _power(yr, cache).detach()
            N = Ph.shape[-1]
            with torch.no_grad():
                if f0_ref is None or voicing_ref is None:
                    post = log_f0_posterior(yr)
                    f0_ref = 2.0 ** post["log2f0"] if f0_ref is None else f0_ref
                    voicing_ref = post["voicing"] if voicing_ref is None else voicing_ref
                f0N = resample_mask(f0_ref, N, Ph)
                vN = resample_mask(voicing_ref, N, Ph).clamp(0, 1)
                lev = db(Pr.sum(1), -200.0)
                speech = torch.sigmoid((lev - (lev.amax(-1, keepdim=True) - 50.0)) / 3.0)
            f = fft_freqs(TRACT_RES[1], SR, Ph)
            fb, _ = erb_filterbank(TRACT_RES[1], SR, self.n_bands, 80.0, self.fmax, Ph)
            Eh = torch.einsum("kf,bfn->bkn", fb, pitch_aware_cepstral_envelope(Ph, f0N, vN))
            Er = torch.einsum("kf,bfn->bkn", fb, pitch_aware_cepstral_envelope(Pr, f0N, vN))
            sw = speech[:, None]
            l_env = wmean(pseudo_huber(Eh - Er, 1.0), sw.expand_as(Eh)).mean()
            dh, dr = regression_delta(Eh), regression_delta(Er)
            d2h, d2r = regression_delta(dh), regression_delta(dr)
            with torch.no_grad():
                tw = dr.abs().mean(1)
                tw = tw / (wmean(tw, speech)[:, None] + 1e-6) * speech
            l_d = wmean(pseudo_huber(dh - dr, 0.5).mean(1), tw).mean() / 0.5
            l_d2 = wmean(pseudo_huber(d2h - d2r, 0.5).mean(1), tw).mean() / 0.5
            ctx = nasal_context_mask(Pr, f, vN) if nasal_mask is None else resample_mask(nasal_mask, N, Ph)
            l_velo, aux_v = self.velo(Ph, Pr, f, ctx)
            sg_h, sg_r = subglottal_dispersion(Ph, f, vN), subglottal_dispersion(Pr, f, vN)
            l_sg = pseudo_huber(sg_h - sg_r, 1.0).mean()
            w = self.w
            loss = (w["envelope"] * l_env + w["delta"] * l_d + w["delta2"] * l_d2 + w["velo"] * l_velo
                    + w["subglottal"] * l_sg)
        aux = {"envelope": l_env.detach(), "delta": l_d.detach(), "delta2": l_d2.detach(), "velo": l_velo.detach(),
               "subglottal": l_sg.detach()}
        aux.update({f"velo/{k}": v for k, v in aux_v.items()})
        return loss, aux


__all__ = [
    "TRACT_RES", "SUBGLOTTAL_HZ", "pitch_aware_cepstral_envelope", "regression_delta", "nasal_context_mask",
    "VelopharyngealPortFluxLoss", "subglottal_dispersion", "VocalTractLoss",
]
