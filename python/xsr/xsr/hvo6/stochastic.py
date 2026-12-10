"""F2 stochastic frication / air band and F8 clock excess & rate invariance (`hvo6/stochastic.py`).

Fixes relative to the v6 reference implementation:

* frication contexts accept an external reference mask (aligner / plan) and *enforce* it: every
  context is multiplied by it, so the loss can never fire outside the labelled region;
* the air band is analysed on a native 48 kHz contiguous 500 Hz profile from 2 to 24 kHz (the
  12 kHz cliff / ridge sits in the middle of the profile, not at an analysis edge);
* the two-draw texture loss is target-anchored, ``k(z1, z2) - k(z1, zr) - k(z2, zr)`` with exact
  ``1 : -1 : -1`` weights and *never* clamped at 0 (clamping removes the gradient that pulls two
  collapsed draws apart once they are near the reference);
* the clock-excess loss is strictly gated to unvoiced frames and is one-sided (only excess
  periodicity relative to the reference is penalised).
"""
from __future__ import annotations

import logging
import math
from typing import Dict, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .auditory import fft_freqs, uniform_filterbank, band_power
from .contracts import (
    SR,
    as_fp,
    complex_power,
    db,
    fp32_region,
    masked_corr,
    one_sided_huber,
    pseudo_huber,
    resample_mask,
    safe_stft,
    smooth_abs,
    wmean,
)

_LOG = logging.getLogger(__name__)

STOCH_RES = (1920, 2048, 480)      # 40 ms window, 10 ms hop, centred
CURV_RES = (960, 1024, 240)
CONTEXTS = ("s", "sh", "diffuse", "breath", "quiet")


def _power(x: torch.Tensor, res=STOCH_RES, cache=None) -> torch.Tensor:
    if cache is not None:
        return cache.power(x, res)
    return complex_power(safe_stft(x, res[1], res[2], res[0]))


def frame_level_db(x: torch.Tensor, win: int = 1920, hop: int = 480) -> torch.Tensor:
    """Centred frame RMS level (dBFS) ``[B, N]`` on the ``(win, hop)`` grid (frame n at ``n * hop``)."""
    pad = win // 2
    xp = F.pad((x * x)[:, None], (pad, pad))
    return db(F.avg_pool1d(xp, win, stride=hop)[:, 0], -120.0)


def _band_mean(P: torch.Tensor, freqs: torch.Tensor, lo: float, hi: float) -> torch.Tensor:
    sel = ((freqs >= lo) & (freqs < hi)).to(P.dtype)
    return (P * sel[None, :, None]).sum(1) / sel.sum().clamp_min(1.0)


# --------------------------------------------------------------------------------------------------
# Contexts
# --------------------------------------------------------------------------------------------------
@torch.no_grad()
def frication_contexts(y_ref: torch.Tensor, reference_mask: Optional[torch.Tensor] = None,
                       voicing: Optional[torch.Tensor] = None, cache=None) -> Dict[str, torch.Tensor]:
    """Constant soft context masks ``[B, N]`` on the ``STOCH_RES`` grid from the reference.

    ``s`` (peak 4.5-11 kHz), ``sh`` (peak 2-4.5 kHz), ``diffuse`` (flat frication), ``breath``
    (low-level, -62..-38 dBFS unvoiced), ``quiet`` (< -62 dBFS).  If ``reference_mask`` is given
    (any grid, ``[B, M]``), every context is multiplied by it."""
    y = as_fp(y_ref).detach()
    P = _power(y, cache=cache)
    f = fft_freqs(STOCH_RES[1], SR, P)
    N = P.shape[-1]
    lev = frame_level_db(y, STOCH_RES[0], STOCH_RES[2])[:, :N]
    if voicing is None:
        from .source import log_f0_posterior
        voicing = log_f0_posterior(y)["voicing"]
    v = resample_mask(voicing, N, P).clamp(0, 1)
    unv = 1.0 - v
    tot = P[:, (f >= 100)].sum(1) + 1e-12
    hf = P[:, f >= 4000].sum(1) / tot
    e_s = _band_mean(P, f, 4500, 11000)
    e_sh = _band_mean(P, f, 2000, 4500)
    sig = torch.sigmoid
    loud = sig((lev + 50.0) / 3.0)
    fric = unv * sig((hf - 0.45) / 0.08) * loud
    tilt = db(e_s, -130.0) - db(e_sh, -130.0)
    s = fric * sig((tilt - 3.0) / 2.0)
    sh = fric * sig((-tilt - 3.0) / 2.0)
    diffuse = (fric - s - sh).clamp_min(0.0)
    lowlev = sig((lev + 62.0) / 2.0) * sig((-38.0 - lev) / 2.0)
    breath = unv * lowlev * (1.0 - fric)
    quiet = sig((-62.0 - lev) / 2.0)
    out = {"s": s, "sh": sh, "diffuse": diffuse, "breath": breath, "quiet": quiet}
    if reference_mask is not None:
        rm = resample_mask(reference_mask, N, P).clamp(0, 1)
        out = {k: m * rm for k, m in out.items()}
        out["reference"] = rm
    out["any_frication"] = (out["s"] + out["sh"] + out["diffuse"]).clamp(0, 1)
    out["level_db"] = lev
    return out


# --------------------------------------------------------------------------------------------------
# Full-band profile and air features
# --------------------------------------------------------------------------------------------------
def full_band_profile(P: torch.Tensor, n_fft: int = STOCH_RES[1], lo: float = 2000.0, hi: float = 24000.0,
                      width_hz: float = 500.0) -> Tuple[torch.Tensor, torch.Tensor]:
    """Contiguous 500 Hz band powers 2-24 kHz ``[B, 44, N]`` (linear power) and band centres."""
    fb, fc = uniform_filterbank(n_fft, SR, lo, hi, width_hz, P)
    return band_power(P, fb), fc


def air_features(P: torch.Tensor, mask: Optional[torch.Tensor] = None, n_fft: int = STOCH_RES[1]) -> Dict[str, torch.Tensor]:
    """Upper-octave probes pooled over ``mask`` (``[B, N]``), each ``[B]``.

    air_ratio_db     12-20 kHz minus 6-10 kHz level
    edge_ridge_db    11.6-12.2 kHz minus the mean of its flanks (the 12 kHz cliff / ridge)
    air_slope_db_oct regression slope of the 500 Hz profile between 8 and 16 kHz
    roughness_db     mean |second difference| of the 250 Hz-band log spectrum, 6-20 kHz
    scint            mean squared deviation of 12-23.5 kHz band level from its 5-frame mean (dB^2)
    comod            correlation of the 12-20 kHz and 6-11 kHz envelopes over time
    """
    f = fft_freqs(n_fft, SR, P)
    bd = lambda lo, hi: db(_band_mean(P, f, lo, hi), -120.0)
    out = {
        "air_ratio_db": wmean(bd(12000, 20000) - bd(6000, 10000), mask),
        "edge_ridge_db": wmean(bd(11600, 12200) - 0.5 * (bd(10600, 11400) + bd(12400, 13200)), mask),
    }
    fb, fc = uniform_filterbank(n_fft, SR, 8000, 16000, 500.0, P)
    S = db(band_power(P, fb), -120.0)
    lx = torch.log2(fc)
    lx = lx - lx.mean()
    out["air_slope_db_oct"] = wmean(torch.einsum("k,bkn->bn", lx / (lx * lx).sum(), S), mask)
    fb2, _ = uniform_filterbank(n_fft, SR, 6000, 20000, 250.0, P)
    S2 = db(band_power(P, fb2), -120.0)
    d2 = S2[:, 2:] - 2 * S2[:, 1:-1] + S2[:, :-2]
    out["roughness_db"] = wmean(smooth_abs(d2, 0.1).mean(1), mask)
    fb3, _ = uniform_filterbank(n_fft, SR, 12000, 24000, 500.0, P)
    Pa = band_power(P, fb3)
    La = db(Pa, -120.0)
    Ls = db(F.avg_pool1d(F.pad(Pa, (2, 2), mode="replicate"), 5, stride=1), -120.0)
    out["scint"] = wmean(((La - Ls) ** 2).mean(1), mask)
    out["comod"] = masked_corr(bd(12000, 20000), bd(6000, 11000), mask, eps=1e-2)
    return out


AIR_SCALES = {"air_ratio_db": 1.0, "edge_ridge_db": 1.0, "air_slope_db_oct": 1.0, "roughness_db": 0.5,
              "scint": 2.0, "comod": 0.1}


class FricationAirLoss(nn.Module):
    """F2 paired stochastic-texture loss (Route A, reference-masked).

    Per context (``s``, ``sh``, ``diffuse``, ``breath``): the context-pooled 500 Hz full-band
    profile (2-24 kHz, dB) -- pooled over time, so it is speckle invariant; plus the six air
    features over all frication frames.  Exactly zero with zero gradient at identity."""

    family = "F2"

    def __init__(self, profile_weight: float = 1.0, air_weight: float = 1.0, delta_db: float = 1.0,
                 exclude_terms: Sequence[str] = ()) -> None:
        super().__init__()
        self.profile_weight, self.air_weight, self.delta_db = float(profile_weight), float(air_weight), float(delta_db)
        self.exclude_terms = frozenset(exclude_terms)

    def forward(self, y_hat: torch.Tensor, y: torch.Tensor, reference_mask: Optional[torch.Tensor] = None,
                voicing_ref: Optional[torch.Tensor] = None, cache=None) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        yh, yr = as_fp(y_hat), as_fp(y).detach()
        n = min(yh.shape[-1], yr.shape[-1])
        yh, yr = yh[..., :n], yr[..., :n]
        with fp32_region(yh.device.type):
            ctx = frication_contexts(yr, reference_mask, voicing_ref, cache=cache)
            Ph, Pr = _power(yh, cache=cache), _power(yr, cache=cache).detach()
            Bh, _ = full_band_profile(Ph)
            Br, _ = full_band_profile(Pr)
            total = yh.sum() * 0.0
            aux: Dict[str, torch.Tensor] = {}
            for c in ("s", "sh", "diffuse", "breath"):
                m = ctx[c]
                mass = m.sum(-1)
                presence = mass / (mass + 1.0)
                ph = db(wmean(Bh, m[:, None]), -120.0)
                pr = db(wmean(Br, m[:, None]), -120.0)
                lc = (presence * pseudo_huber(ph - pr, self.delta_db).mean(1)).mean() / self.delta_db
                aux[f"profile/{c}"] = lc.detach()
                if f"profile/{c}" not in self.exclude_terms:
                    total = total + self.profile_weight * lc
            m = ctx["any_frication"]
            presence = (m.sum(-1) / (m.sum(-1) + 1.0))
            fh, fr = air_features(Ph, m), air_features(Pr, m)
            for k, s in AIR_SCALES.items():
                lk = (presence * pseudo_huber((fh[k] - fr[k]) / s, 1.0)).mean()
                aux[f"air/{k}"] = lk.detach()
                if f"air/{k}" not in self.exclude_terms:
                    total = total + self.air_weight * lk / len(AIR_SCALES)
        return total, aux


# --------------------------------------------------------------------------------------------------
# Two-draw texture kernel
# --------------------------------------------------------------------------------------------------
_N_PROFILE_BANDS = 44             # full_band_profile: 2-24 kHz in 500 Hz bands


def sentinel_air_keys() -> Tuple[str, ...]:
    """Air-feature keys that ``SENTINEL_PARTITION_V6`` holds out of F2 (single source of truth).

    ``F2/air/<key>`` sentinel entries -> ``<key>``.  Resolved lazily (``production_loss`` imports
    this module)."""
    from .production_loss import sentinel_terms
    pre = "air/"
    return tuple(t[len(pre):] for t in sentinel_terms("F2") if t.startswith(pre))


def texture_embedding_air_keys(exclude_air: Optional[Sequence[str]] = None) -> Tuple[str, ...]:
    """Air features kept in the texture embedding, in ``AIR_SCALES`` order.

    ``exclude_air=None`` excludes the partition's F2 air sentinels (RT-45)."""
    ex = frozenset(sentinel_air_keys() if exclude_air is None else exclude_air)
    unknown = ex - set(AIR_SCALES)
    if unknown:
        raise KeyError(f"unknown air features to exclude: {sorted(unknown)}")
    return tuple(k for k in AIR_SCALES if k not in ex)


def texture_embedding_dim(exclude_air: Optional[Sequence[str]] = None) -> int:
    return 2 * _N_PROFILE_BANDS + len(texture_embedding_air_keys(exclude_air))


def stochastic_texture_embedding(x: torch.Tensor, mask: Optional[torch.Tensor] = None, cache=None,
                                 exclude_air: Optional[Sequence[str]] = None) -> torch.Tensor:
    """Texture embedding ``[B, 2*44 + n_air]``: masked mean / std over time of the level-normalised
    500 Hz profile (dB) plus the air features that are *not* sentinels.

    RT-45: the sentinel air features (``air_slope_db_oct``, ``scint`` in the pinned partition) are
    left out of the embedding entirely (92-D), because the two-draw kernel loss back-propagates
    through it and a detached column would still be a trained-on measurement."""
    x = as_fp(x)
    P = _power(x, cache=cache)
    Bp, _ = full_band_profile(P)
    L = db(Bp, -120.0)
    L = L - L.mean(1, keepdim=True)
    m = None if mask is None else resample_mask(mask, L.shape[-1], L)
    mu = wmean(L, None if m is None else m[:, None])
    var = wmean((L - mu[..., None]) ** 2, None if m is None else m[:, None])
    af = air_features(P, m)
    keys = texture_embedding_air_keys(exclude_air)
    return torch.cat([mu, torch.sqrt(var + 1e-6), torch.stack([af[k] / AIR_SCALES[k] for k in keys], -1)], -1)


class TargetAnchoredTwoDrawKernelLoss(nn.Module):
    """``L = k(z1, z2) - k(z1, zr) - k(z2, zr)`` (exact ``1 : -1 : -1``, never clamped).

    ``z1, z2`` are embeddings of two texture draws of the same plan, ``zr`` the reference's.  The
    kernel is a multi-scale RBF on features whitened by *frozen* reference scales with frozen
    bandwidths ``{0.5, 1, 2, 4} x`` the reference median distance.  The expectation is the MMD
    minus a constant, so negative values are expected and correct."""

    family = "F2"

    def __init__(self, dim: Optional[int] = None, multipliers: Sequence[float] = (0.5, 1.0, 2.0, 4.0),
                 freeze_on_first: bool = True, legacy_dim: Optional[int] = None,
                 legacy_drop: Sequence[int] = ()) -> None:
        super().__init__()
        self.multipliers = tuple(float(m) for m in multipliers)
        self.freeze_on_first = bool(freeze_on_first)
        # Checkpoints written when the embedding still had ``legacy_dim`` columns (RT-45: 94 -> 92):
        # ``legacy_drop`` are the removed column indices of that layout.
        self.legacy_dim = None if legacy_dim is None else int(legacy_dim)
        self.legacy_drop = tuple(int(i) for i in legacy_drop)
        self.register_buffer("ref_scale", torch.ones(dim or 1))
        self.register_buffer("ref_bandwidth", torch.ones(()))
        self.register_buffer("frozen", torch.zeros((), dtype=torch.bool))

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys,
                              error_msgs):
        key = prefix + "ref_scale"
        sc = state_dict.get(key)
        if (self.legacy_dim is not None and self.legacy_drop and sc is not None and sc.dim() == 1
                and sc.shape[0] == self.legacy_dim and self.ref_scale.shape[0] == self.legacy_dim - len(self.legacy_drop)):
            keep = [i for i in range(self.legacy_dim) if i not in set(self.legacy_drop)]
            state_dict[key] = sc[keep].clone()
            # The frozen bandwidth is the median pairwise distance in the *old* whitened space and is no
            # longer valid for the reduced embedding: unfreeze so it is re-estimated from the first batch.
            if prefix + "frozen" in state_dict:
                state_dict[prefix + "frozen"] = torch.zeros_like(state_dict[prefix + "frozen"])
            _LOG.warning(
                "two-draw kernel: legacy %d-D checkpoint (pre RT-45) -> dropped sentinel columns %s; ref_scale "
                "truncated to %d-D, frozen bandwidth discarded and will be re-frozen on the first batch",
                self.legacy_dim, list(self.legacy_drop), len(keep))
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys,
                                      error_msgs)

    @torch.no_grad()
    def freeze(self, z_ref_bank: torch.Tensor) -> None:
        z = z_ref_bank.detach().to(self.ref_scale.dtype if self.ref_scale.is_floating_point() else torch.float32)
        scale = z.std(0, unbiased=False).clamp_min(1e-3) if z.shape[0] > 1 else torch.ones(z.shape[-1], dtype=z.dtype, device=z.device)
        self.ref_scale = scale.to(z.device)
        w = z / scale
        if w.shape[0] > 1:
            d = torch.cdist(w, w)
            iu = torch.triu_indices(w.shape[0], w.shape[0], 1, device=w.device)
            bw = d[iu[0], iu[1]].median().clamp_min(1e-3)
        else:
            bw = torch.tensor(math.sqrt(w.shape[-1]), dtype=w.dtype, device=w.device)
        self.ref_bandwidth = bw.to(z.device)
        self.frozen = torch.ones((), dtype=torch.bool, device=z.device)

    def kernel(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        s = self.ref_scale.to(a)
        d2 = (((a - b) / s) ** 2).sum(-1)
        bw = self.ref_bandwidth.to(a)
        return sum(torch.exp(-d2 / (2.0 * (m * bw) ** 2)) for m in self.multipliers) / len(self.multipliers)

    def forward(self, z1: torch.Tensor, z2: torch.Tensor, zr: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        if not bool(self.frozen):
            if not self.freeze_on_first:
                raise RuntimeError("reference scales/bandwidths must be frozen with .freeze(bank) first")
            self.freeze(zr)
        zr = zr.detach()
        k12, k1r, k2r = self.kernel(z1, z2), self.kernel(z1, zr), self.kernel(z2, zr)
        loss = (k12 - k1r - k2r).mean()
        return loss, {"k12": k12.mean().detach(), "k1r": k1r.mean().detach(), "k2r": k2r.mean().detach()}


# --------------------------------------------------------------------------------------------------
# F8: cyclic clock excess
# --------------------------------------------------------------------------------------------------
def cyclic_clock_score(x: torch.Tensor, w: torch.Tensor, hop: int, cells: int = 8) -> torch.Tensor:
    """Normalised variance across ``cells`` phase cells of the power folded modulo ``hop`` -> ``[B]``.

    A vocoder whose noise is modulated by its frame clock has a non-flat folded profile."""
    if hop % cells:
        raise ValueError("hop must be divisible by the number of phase cells")
    T = (x.shape[-1] // hop) * hop
    if T == 0:
        return x.sum(-1) * 0.0
    e = (x[:, :T] * x[:, :T]).reshape(x.shape[0], -1, hop)
    ws = w[:, :T].reshape(x.shape[0], -1, hop)
    c = (e * ws).sum(1) / (ws.sum(1) + 1e-6)                          # [B, hop]
    c8 = c.reshape(x.shape[0], cells, hop // cells).mean(-1)
    mu = c8.mean(-1)
    return ((c8 - mu[:, None]) ** 2).mean(-1) / (mu * mu + 1e-20)


def envelope_prominence_db(x: torch.Tensor, w: torch.Tensor, frame: int = 48, ctx: int = 9) -> torch.Tensor:
    """Mean positive prominence (dB) of the 1 ms log envelope over its 9 ms local mean -> ``[B]``."""
    M = x.shape[-1] // frame
    if M < 2:
        return x.sum(-1) * 0.0
    e = F.avg_pool1d((x[:, : M * frame] ** 2)[:, None], frame, stride=frame)[:, 0]
    L = db(e, -110.0)
    Ls = F.avg_pool1d(F.pad(L[:, None], (ctx // 2, ctx // 2), mode="replicate"), ctx, stride=1)[:, 0]
    wf = F.avg_pool1d(w[:, None, : M * frame], frame, stride=frame)[:, 0]
    return wmean(F.softplus(L - Ls - 3.0), wf)


def spectral_curvature_db(P: torch.Tensor, w: torch.Tensor, freqs: torch.Tensor, lo: float = 1000.0,
                          hi: float = 20000.0) -> torch.Tensor:
    """Mean |second difference| along frequency of the log power spectrum (local ridges) -> ``[B]``."""
    sel = (freqs >= lo) & (freqs < hi)
    L = db(P[:, sel], -110.0)
    d2 = L[:, 2:] - 2 * L[:, 1:-1] + L[:, :-2]
    return wmean(smooth_abs(d2, 0.1).mean(1), w)


class MaskedCyclicClockExcessLoss(nn.Module):
    """F8: one-sided excess of frame-clock artefacts over the reference, strictly on unvoiced frames.

    * multi-hop (240, 480, 960, 1920) 8-phase-cell cyclic clock score ``S`` (log ratio);
    * 1 ms envelope prominence (dB);
    * local log-spectral curvature (dB).
    Frames whose unvoiced probability is below ``gate`` get exactly zero weight."""

    family = "F8"

    def __init__(self, hops: Sequence[int] = (240, 480, 960, 1920), cells: int = 8, gate: float = 0.5,
                 knee: float = 1.0, w_prominence: float = 1.0, w_curvature: float = 1.0) -> None:
        super().__init__()
        self.hops, self.cells, self.gate, self.knee = tuple(int(h) for h in hops), int(cells), float(gate), float(knee)
        self.w_prominence, self.w_curvature = float(w_prominence), float(w_curvature)

    def forward(self, y_hat: torch.Tensor, y: torch.Tensor, unvoiced_mask: Optional[torch.Tensor] = None,
                cache=None) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        yh, yr = as_fp(y_hat), as_fp(y).detach()
        n = min(yh.shape[-1], yr.shape[-1])
        yh, yr = yh[..., :n], yr[..., :n]
        with fp32_region(yh.device.type):
            with torch.no_grad():
                if unvoiced_mask is None:
                    from .source import log_f0_posterior
                    unvoiced_mask = 1.0 - log_f0_posterior(yr)["voicing"]
                um = unvoiced_mask.to(yh)
                um = um * (um > self.gate).to(um.dtype)
                ws = resample_mask(um, n, yh)
                ws = ws * (ws > self.gate * 0.5).to(ws.dtype)
            total = yh.sum() * 0.0
            aux: Dict[str, torch.Tensor] = {}
            for h in self.hops:
                Sh, Sr = cyclic_clock_score(yh, ws, h, self.cells), cyclic_clock_score(yr, ws, h, self.cells)
                lh = one_sided_huber(torch.log(Sh + 1e-4) - torch.log(Sr + 1e-4), self.knee).mean()
                aux[f"clock/{h}"] = lh.detach()
                total = total + lh / len(self.hops)
            ph, pr = envelope_prominence_db(yh, ws), envelope_prominence_db(yr, ws)
            lp = one_sided_huber(ph - pr, self.knee).mean()
            Ph, Pr = _power(yh, CURV_RES, cache), _power(yr, CURV_RES, cache).detach()
            wf = resample_mask(um, Ph.shape[-1], Ph)
            fr = fft_freqs(CURV_RES[1], SR, Ph)
            lc = one_sided_huber(spectral_curvature_db(Ph, wf, fr) - spectral_curvature_db(Pr, wf, fr), self.knee).mean()
            aux["prominence"], aux["curvature"] = lp.detach(), lc.detach()
            if self.w_prominence != 0.0:
                total = total + self.w_prominence * lp
            if self.w_curvature != 0.0:
                total = total + self.w_curvature * lc
        return total, aux


class SpeedInvarianceRateLoss(nn.Module):
    """F8 rate loss: voice quality of a fast render (e.g. 1.5x) must match the detached 1.0x twin.

    Uses voicing-weighted time means of the rate-invariant physiological state tracks (no level,
    no timing), so only voice *quality* is constrained, not duration."""

    family = "F8"

    #: indices into coupling.STATE_TRACK_NAMES (all but logE)
    CHANNELS = (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11)

    def __init__(self, sigma: Optional[Sequence[float]] = None, delta: float = 0.25) -> None:
        super().__init__()
        s = torch.tensor(sigma if sigma is not None else [0.05, 0.1, 0.1, 0.1, 2.0, 2.0, 1.0, 2.0, 0.05, 2.0, 0.05])
        self.register_buffer("sigma", s)
        self.delta = float(delta)

    def profile(self, x: torch.Tensor) -> torch.Tensor:
        from .coupling import physiological_state_tracks
        tr = physiological_state_tracks(x, detach_voicing=False, detach_f0=False)
        S = tr.values[:, list(self.CHANNELS)]
        return wmean(S, tr.valid_mask[:, None])

    def forward(self, y_fast: torch.Tensor, y_base: torch.Tensor, speed: float = 1.5
                ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        yf = as_fp(y_fast)
        with fp32_region(yf.device.type):
            pf = self.profile(yf)
            with torch.no_grad():
                pb = self.profile(as_fp(y_base).detach())
            z = (pf - pb) / self.sigma.to(pf)
            loss = pseudo_huber(z, self.delta).mean() / self.delta
        return loss, {"rate_profile_dist": z.detach().abs().mean(), "speed": torch.tensor(float(speed))}


__all__ = [
    "STOCH_RES", "CONTEXTS", "frame_level_db", "frication_contexts", "full_band_profile", "air_features",
    "AIR_SCALES", "FricationAirLoss", "stochastic_texture_embedding", "sentinel_air_keys",
    "texture_embedding_air_keys", "texture_embedding_dim", "TargetAnchoredTwoDrawKernelLoss",
    "cyclic_clock_score", "envelope_prominence_db", "spectral_curvature_db", "MaskedCyclicClockExcessLoss",
    "SpeedInvarianceRateLoss",
]
