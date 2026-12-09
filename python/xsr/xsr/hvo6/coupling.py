"""F5 -- physiological production coupling (`hvo6/coupling.py`).

A 12-track physiological state is extracted from the waveform at 200 Hz; the objective matches
how the tracks move *together* (signed lagged cross-moments, a rate-invariant slow / fast
production coupling tensor) and how their utterance-level summaries are distributed
(conditional biased RBF-MMD, sliced W2 with a FIFO bank, second-take calibration).

Fixes relative to the v6 reference implementation:

* lagged moments slice inside each row and multiply validity masks (and optional segment ids), so
  a lag never crosses an utterance boundary (no ``torch.roll`` wrap);
* sliced-W2 ranks come from ``argsort`` + scatter (MPS-safe; no ``searchsorted`` on
  non-contiguous transposes);
* ``twin_view`` shifts by crop + zero-pad with short raised-cosine fades instead of
  ``torch.roll``, which spliced the end of the utterance onto its start (a boundary click).
"""
from __future__ import annotations

import math
from typing import Dict, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .auditory import fft_freqs
from .contracts import (
    SR,
    FeatureTrack,
    as_fp,
    complex_power,
    db,
    deadzone_huber,
    fp32_region,
    pseudo_huber,
    safe_stft,
    sorted_quantile,
    wmean,
)
from .source import (
    F0_HOP16,
    F0_WIN16,
    FS16,
    SOURCE_RES,
    bandpass,
    decimate,
    frame_energy_db,
    harmonic_comb_weights,
    log_f0_posterior,
    nccf,
    subband_harmonicity,
)

STATE_TRACK_NAMES = ("logE", "logF0", "centroid", "low_centroid", "mid_centroid", "tilt", "hf_ratio", "flatness",
                     "nasal_ratio", "periodicity_1_4k", "h1_h2", "pulse_lock_4_8k")
STATE_TRACK_UNITS = ("dB", "oct", "oct", "oct", "oct", "dB", "dB", "dB", "dB", "ratio", "dB", "r")
STATE_FRAME_RATE = 200.0


def _band_sum(P, f, lo, hi):
    sel = ((f >= lo) & (f < hi)).to(P.dtype)[None, :, None]
    return (P * sel).sum(1)


def _centroid_oct(P, f, lo, hi):
    sel = ((f >= lo) & (f < hi)).to(P.dtype)[None, :, None]
    num = (P * sel * f[None, :, None]).sum(1)
    den = (P * sel).sum(1)
    c = (num + 1e-12 * (lo + hi) / 2) / (den + 1e-12)
    return torch.log2(c.clamp_min(1.0))


def _gather_frac(r: torch.Tensor, lag: torch.Tensor) -> torch.Tensor:
    """``r [B, N, L]`` sampled at per-frame fractional lag ``lag [B, N]``."""
    L = r.shape[-1]
    lag = lag.clamp(0, L - 1)
    i0 = lag.floor().long().clamp(0, L - 1)
    i1 = (i0 + 1).clamp(max=L - 1)
    w = (lag - i0.to(lag.dtype)).to(r.dtype)
    return r.gather(-1, i0[..., None])[..., 0] * (1 - w) + r.gather(-1, i1[..., None])[..., 0] * w


def physiological_state_tracks(x: torch.Tensor, cache=None, detach_voicing: bool = True,
                               detach_f0: bool = True, f0_anchor: Optional[torch.Tensor] = None) -> FeatureTrack:
    """12-track physiological state at 200 Hz (centred, frame ``n`` at ``n * 5 ms``) ``[B, 12, N]``.

    ``valid_mask`` is the voicing probability (detached unless ``detach_voicing=False``).  The F0 used
    to place the comb, H1/H2 and the pulse-lock lag is detached unless ``detach_f0=False`` (use
    False for unpaired comparisons, where no reference F0 exists).  ``f0_anchor`` (Hz, ``[B, N]``,
    e.g. the reference's F0 on an aligned pair) replaces it entirely as a constant."""
    x = as_fp(x)
    P = cache.power(x, SOURCE_RES) if cache is not None else complex_power(safe_stft(x, SOURCE_RES[1], SOURCE_RES[2], SOURCE_RES[0]))
    f = fft_freqs(SOURCE_RES[1], SR, P)
    post = log_f0_posterior(x)
    N = min(P.shape[-1], post["log2f0"].shape[-1])
    P = P[..., :N]
    log2f0 = post["log2f0"][..., :N]
    v = post["voicing"][..., :N]
    f0d = 2.0 ** log2f0
    if f0_anchor is not None:
        fa = f0_anchor.detach().to(P.dtype)[..., :N]
        f0d = F.pad(fa, (0, N - fa.shape[-1]), mode="replicate") if fa.shape[-1] < N else fa
    elif detach_f0:
        f0d = f0d.detach()
    vd = v.detach()

    logE = frame_energy_db(P)
    cen = _centroid_oct(P, f, 50, 20000)
    lowc = _centroid_oct(P, f, 50, 1000)
    midc = _centroid_oct(P, f, 1000, 4000)
    tilt = db(_band_sum(P, f, 50, 1000), -120) - db(_band_sum(P, f, 1000, 8000), -120)
    hfr = db(_band_sum(P, f, 4000, 24001), -120) - db(_band_sum(P, f, 50, 24001), -120)
    sel = (f >= 100) & (f < 8000)
    Ls = db(P[:, sel], -120)
    flat = Ls.mean(1) - db(P[:, sel].mean(1), -120)
    nasal = db(_band_sum(P, f, 200, 450), -120) - db(_band_sum(P, f, 850, 1250), -120)
    H = harmonic_comb_weights(f, f0d, torch.ones_like(vd))
    per = subband_harmonicity(P, H, f, ((1000.0, 4000.0),))[:, 0]
    # H1-H2: interpolated log power at f0 and 2 f0 (3-bin smoothed), fractional bins from detached f0
    Pl = F.avg_pool1d(F.pad(P.transpose(1, 2), (1, 1), mode="replicate"), 3, stride=1).transpose(1, 2)
    binw = f[1] - f[0]
    Lb = db(Pl, -120).transpose(1, 2)                                  # [B, N, F]
    h1 = _gather_frac(Lb, f0d / binw)
    h2 = _gather_frac(Lb, 2 * f0d / binw)
    # pulse lock: NCCF of the 4-8 kHz envelope at the pitch lag
    xb = bandpass(x, 4000.0, 8000.0)
    env = decimate(xb * xb, 3)
    env = env - F.avg_pool1d(F.pad(env[:, None], (160, 159), mode="replicate"), 320, stride=1)[:, 0]
    max_lag = int(math.ceil(FS16 / 60.0)) + 2
    r = nccf(env, F0_WIN16, F0_HOP16, max_lag)
    Nr = min(N, r.shape[1])
    lock = _gather_frac(r[:, :Nr], (FS16 / f0d[:, :Nr]))
    if Nr < N:
        lock = F.pad(lock, (0, N - Nr))
    S = torch.stack([logE, log2f0, cen, lowc, midc, tilt, hfr, flat, nasal, per, h1 - h2, lock], 1)
    return FeatureTrack(values=S, sample_rate=SR, first_center_s=0.0, hop_s=1.0 / STATE_FRAME_RATE,
                        left_support_s=SOURCE_RES[0] / 2 / SR, right_support_s=SOURCE_RES[0] / 2 / SR,
                        valid_mask=vd if detach_voicing else v, channel_names=STATE_TRACK_NAMES, units=STATE_TRACK_UNITS)


# --------------------------------------------------------------------------------------------------
# Coupling statistics
# --------------------------------------------------------------------------------------------------
def masked_standardize(S: torch.Tensor, w: torch.Tensor, eps: float = 1e-4) -> torch.Tensor:
    """Per-row, per-channel standardisation over frames weighted by ``w [B, N]``."""
    ww = w[:, None].to(S.dtype)
    mu = wmean(S, ww)
    var = wmean((S - mu[..., None]) ** 2, ww)
    return (S - mu[..., None]) / torch.sqrt(var[..., None] + eps)


DEFAULT_TAUS_MS = (-40, -20, 0, 20, 40, 80)


def lagged_cross_moments(S: torch.Tensor, valid: torch.Tensor, taus_ms: Sequence[float] = DEFAULT_TAUS_MS,
                         frame_ms: float = 5.0, segment_ids: Optional[torch.Tensor] = None,
                         ref_loc: Optional[torch.Tensor] = None, ref_scale: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Signed lagged cross-moments ``M[b, tau, c, d] = E[z_c(t) z_d(t + tau)]`` -> ``[B, n_tau, C, C]``.

    When frozen ``ref_loc`` and ``ref_scale`` (from :class:`ReferenceBankV6`, shape ``[C]``) are
    supplied, standardises with the frozen corpus location/scale instead of per-utterance
    self-standardisation so dynamic-range compression cannot hide.  Defaults to ``None``
    (backwards-compatible per-utterance ``masked_standardize``).

    Lags are applied by slicing inside each row; frame pairs count only if both frames are valid
    (and share a segment id when ``segment_ids`` is given), so no lag crosses an utterance boundary."""
    if ref_loc is not None and ref_scale is not None:
        loc = torch.as_tensor(ref_loc, device=S.device, dtype=S.dtype).reshape(1, -1, 1)
        sc = torch.as_tensor(ref_scale, device=S.device, dtype=S.dtype).reshape(1, -1, 1).clamp_min(1e-4)
        z = (S - loc) / sc
    else:
        z = masked_standardize(S, valid)
    N = z.shape[-1]
    out = []
    for tau in taus_ms:
        k = int(round(tau / frame_ms))
        if abs(k) >= N:
            out.append(z.new_zeros(z.shape[0], z.shape[1], z.shape[1]) + z.sum() * 0.0)
            continue
        if k >= 0:
            a, b = z[..., : N - k], z[..., k:]
            w = valid[:, : N - k] * valid[:, k:]
            if segment_ids is not None:
                w = w * (segment_ids[:, : N - k] == segment_ids[:, k:]).to(w.dtype)
        else:
            k = -k
            a, b = z[..., k:], z[..., : N - k]
            w = valid[:, k:] * valid[:, : N - k]
            if segment_ids is not None:
                w = w * (segment_ids[:, k:] == segment_ids[:, : N - k]).to(w.dtype)
        w = w.to(z.dtype)
        out.append(torch.einsum("bcn,bdn->bcd", a * w[:, None], b) / w.sum(-1).clamp_min(1.0)[:, None, None])
    return torch.stack(out, 1)


def _band_filter(z: torch.Tensor, lo: float, hi: float, fs: float, edge: float = 0.5) -> torch.Tensor:
    """Zero-padded (non-circular) FFT band-pass of ``[..., N]`` with raised-cosine edges (Hz)."""
    N = z.shape[-1]
    nfft = 1 << int(math.ceil(math.log2(2 * N)))
    Z = torch.fft.rfft(z, nfft)
    fr = torch.fft.rfftfreq(nfft, d=1.0 / fs).to(device=z.device, dtype=z.dtype)

    def ramp(v):
        return 0.5 * (1 + torch.sin(math.pi * (v / edge).clamp(-0.5, 0.5)))

    g = ramp(fr - lo) * ramp(hi - fr)
    return torch.fft.irfft(Z * g, nfft)[..., :N]


def _corr_matrix(a: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    ww = w[:, None].to(a.dtype)
    a = a - wmean(a, ww)[..., None]
    C = torch.einsum("bcn,bdn->bcd", a * ww, a) / ww.sum(-1).clamp_min(1.0)[..., None]
    d = torch.sqrt(torch.diagonal(C, dim1=-2, dim2=-1) + 1e-4)
    return C / (d[..., :, None] * d[..., None, :])


def production_coupling_tensor(S: torch.Tensor, valid: torch.Tensor, speed: float = 1.0,
                               frame_rate: float = STATE_FRAME_RATE, slow_hz: Tuple[float, float] = (2.0, 9.0),
                               fast_hz: Tuple[float, float] = (9.0, 28.0), speed_exponent: float = 0.75,
                               tremor_beta: float = 0.0, tremor_hz: Tuple[float, float] = (4.0, 12.0)
                               ) -> Dict[str, torch.Tensor]:
    """Rate-invariant Production Coupling Tensor: channel correlation matrices of the slow
    (``2-9 Hz x speed^0.75``) and fast (9-28 Hz) modulation bands -> ``{"slow", "fast"}: [B, C, C]``.

    ``tremor_beta`` (default 0) weights an extra F0-tremor-band energy share ``[B]``."""
    z = masked_standardize(S, valid) * valid[:, None].to(S.dtype)
    sc = float(speed) ** speed_exponent
    slow = _band_filter(z, slow_hz[0] * sc, slow_hz[1] * sc, frame_rate)
    fast = _band_filter(z, fast_hz[0], fast_hz[1], frame_rate)
    out = {"slow": _corr_matrix(slow, valid), "fast": _corr_matrix(fast, valid)}
    if tremor_beta:
        tr = _band_filter(z[:, 1:2], tremor_hz[0], tremor_hz[1], frame_rate)
        out["tremor"] = tremor_beta * wmean(tr[:, 0] ** 2, valid) / (wmean(z[:, 1] ** 2, valid) + 1e-4)
    return out


class ProductionCouplingLoss(nn.Module):
    """F5 paired coupling loss: lagged cross-moments + PCT (slow / fast) of the 12-track state.

    Uses time-pooled statistics, so it is valid on aligned and same-text-unaligned pairs."""

    family = "F5"

    def __init__(self, taus_ms: Sequence[float] = DEFAULT_TAUS_MS, delta: float = 0.1, tremor_beta: float = 0.0,
                 w_lagged: float = 1.0, w_pct: float = 1.0) -> None:
        super().__init__()
        self.taus_ms, self.delta, self.tremor_beta = tuple(taus_ms), float(delta), float(tremor_beta)
        self.w_lagged, self.w_pct = float(w_lagged), float(w_pct)

    def forward(self, y_hat: torch.Tensor, y: torch.Tensor, speed: float = 1.0, speed_ref: float = 1.0,
                cache=None, ref_loc: Optional[torch.Tensor] = None,
                ref_scale: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        yh, yr = as_fp(y_hat), as_fp(y).detach()
        with fp32_region(yh.device.type):
            with torch.no_grad():
                tr = physiological_state_tracks(yr, cache)
            aligned = yh.shape == yr.shape
            th = physiological_state_tracks(yh, cache, f0_anchor=(2.0 ** tr.values[:, 1]) if aligned else None)
            # Aligned pairs share the reference voicing mask (reference-driven constants only);
            # unaligned pairs fall back to each render's own detached voicing.
            vh = tr.valid_mask if aligned and th.values.shape == tr.values.shape else th.valid_mask
            Mh = lagged_cross_moments(th.values, vh, self.taus_ms, ref_loc=ref_loc, ref_scale=ref_scale)
            Mr = lagged_cross_moments(tr.values, tr.valid_mask, self.taus_ms, ref_loc=ref_loc, ref_scale=ref_scale)
            l_lag = pseudo_huber(Mh - Mr, self.delta).mean() / self.delta
            Ch = production_coupling_tensor(th.values, vh, speed, tremor_beta=self.tremor_beta)
            Cr = production_coupling_tensor(tr.values, tr.valid_mask, speed_ref, tremor_beta=self.tremor_beta)
            l_pct = sum(pseudo_huber(Ch[k] - Cr[k], self.delta).mean() for k in ("slow", "fast")) / (2 * self.delta)
            loss = yh.sum() * 0.0
            if self.w_lagged != 0.0:
                loss = loss + self.w_lagged * l_lag
            if self.w_pct != 0.0:
                loss = loss + self.w_pct * l_pct
            if self.tremor_beta and "tremor" in Ch:
                loss = loss + pseudo_huber(Ch["tremor"] - Cr["tremor"], self.delta).mean()
        return loss, {"lagged": l_lag.detach(), "pct": l_pct.detach()}


# --------------------------------------------------------------------------------------------------
# Distribution matching
# --------------------------------------------------------------------------------------------------
class ConditionalBiasedRBFMMDLoss(nn.Module):
    """Biased (V-statistic, >= 0) multi-bandwidth RBF MMD^2 per condition, on features whitened by a
    *frozen* reference transform, bandwidths ``{0.5, 1, 2, 4} x`` the frozen reference median distance.

    A condition contributes only when both sides have >= ``min_events`` rows from >= ``min_utts``
    distinct utterances; otherwise it is skipped (and ``aux['supported']`` reports it)."""

    family = "F5"

    def __init__(self, dim: int, multipliers: Sequence[float] = (0.5, 1.0, 2.0, 4.0), min_events: int = 8,
                 min_utts: int = 4, shrinkage: float = 1e-3) -> None:
        super().__init__()
        self.multipliers = tuple(float(m) for m in multipliers)
        self.min_events, self.min_utts, self.shrinkage = int(min_events), int(min_utts), float(shrinkage)
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("whiten", torch.eye(dim))
        self.register_buffer("bandwidth", torch.ones(()))
        self.register_buffer("frozen", torch.zeros((), dtype=torch.bool))

    @torch.no_grad()
    def freeze(self, z_ref_bank: torch.Tensor) -> None:
        z = z_ref_bank.detach().cpu().to(torch.float64)
        mu = z.mean(0)
        zc = z - mu
        C = zc.T @ zc / max(z.shape[0] - 1, 1)
        D = C.shape[0]
        C = C + (self.shrinkage * torch.trace(C) / D + 1e-8) * torch.eye(D, dtype=C.dtype, device=C.device)
        Lc = torch.linalg.cholesky(C)
        W = torch.linalg.solve_triangular(Lc, torch.eye(D, dtype=C.dtype, device=C.device), upper=False).T  # z @ W whitens
        w = zc @ W
        d = torch.cdist(w, w)
        iu = torch.triu_indices(w.shape[0], w.shape[0], 1, device=w.device)
        bw = d[iu[0], iu[1]].median() if iu.shape[1] else torch.tensor(math.sqrt(D), dtype=w.dtype)
        self.mean = mu.to(self.mean)
        self.whiten = W.to(self.whiten)
        self.bandwidth = bw.clamp_min(1e-3).to(self.bandwidth)
        self.frozen = torch.ones((), dtype=torch.bool, device=self.frozen.device)

    def _k(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        d2 = (a[:, None, :] - b[None, :, :]).pow(2).sum(-1)
        bw = self.bandwidth.to(a)
        return sum(torch.exp(-d2 / (2 * (m * bw) ** 2)) for m in self.multipliers) / len(self.multipliers)

    def mmd2(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return self._k(x, x).mean() + self._k(y, y).mean() - 2 * self._k(x, y).mean()

    def forward(self, z_model: torch.Tensor, z_ref: torch.Tensor, model_utt: torch.Tensor, ref_utt: torch.Tensor,
                model_cond: Optional[torch.Tensor] = None, ref_cond: Optional[torch.Tensor] = None
                ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        if not bool(self.frozen):
            self.freeze(z_ref)
        W, mu = self.whiten.to(z_model), self.mean.to(z_model)
        xm = (z_model - mu) @ W
        xr = (z_ref.detach() - mu) @ W
        if model_cond is None:
            model_cond = torch.zeros(xm.shape[0], dtype=torch.long, device=xm.device)
        if ref_cond is None:
            ref_cond = torch.zeros(xr.shape[0], dtype=torch.long, device=xr.device)
        total = z_model.sum() * 0.0
        used = 0
        for c in torch.unique(torch.cat([model_cond, ref_cond])).tolist():
            sm, sr_ = model_cond == c, ref_cond == c
            nm, nr = int(sm.sum()), int(sr_.sum())
            if nm < self.min_events or nr < self.min_events:
                continue
            if torch.unique(model_utt[sm]).numel() < self.min_utts or torch.unique(ref_utt[sr_]).numel() < self.min_utts:
                continue
            total = total + self.mmd2(xm[sm], xr[sr_])
            used += 1
        loss = total / max(used, 1)
        return loss, {"supported": torch.tensor(float(used))}


class SlicedW2Loss(nn.Module):
    """Sliced Wasserstein-2 along ``K = 128`` frozen random directions with a FIFO memory bank of
    detached model projections that stabilises the ranks of small batches.

    Ranks come from ``argsort`` + ``scatter`` (MPS-safe), targets are the reference quantiles at the
    mid-rank."""

    family = "F5"

    def __init__(self, dim: int, n_projections: int = 128, bank_size: int = 4096, seed: int = 0) -> None:
        super().__init__()
        g = torch.Generator().manual_seed(int(seed))
        d = torch.randn(n_projections, dim, generator=g, dtype=torch.float64)
        self.register_buffer("directions", (d / d.norm(dim=1, keepdim=True)).float())
        self.register_buffer("bank", torch.zeros(0, n_projections))
        self.bank_size = int(bank_size)

    @torch.no_grad()
    def _targets(self, pm: torch.Tensor, pr_sorted: torch.Tensor) -> torch.Tensor:
        n = pm.shape[0]
        bank = self.bank.to(pm)
        pool = torch.cat([pm.detach(), bank], 0)
        total = pool.shape[0]
        order = torch.argsort(pool, dim=0, stable=True)
        ranks = torch.empty_like(order)
        ar = torch.arange(total, device=pm.device)[:, None].expand_as(order).contiguous()
        ranks.scatter_(0, order, ar)
        u = (ranks[:n].to(pm.dtype) + 0.5) / total
        m = pr_sorted.shape[0]
        pos = (u * m - 0.5).clamp(0, m - 1)
        lo = pos.floor().long().clamp(0, m - 1)
        hi = (lo + 1).clamp(max=m - 1)
        frac = pos - lo.to(pos.dtype)
        a, b = pr_sorted.gather(0, lo), pr_sorted.gather(0, hi)
        return a + frac * (b - a)

    def forward(self, z_model: torch.Tensor, z_ref: torch.Tensor, update_bank: bool = True
                ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        D = self.directions.to(z_model)
        pm = z_model @ D.T
        pr = torch.sort(z_ref.detach() @ D.T, dim=0).values
        tgt = self._targets(pm, pr)
        loss = ((pm - tgt) ** 2).mean()
        if update_bank and self.bank_size > 0:
            with torch.no_grad():
                self.bank = torch.cat([self.bank.to(pm), pm.detach()], 0)[-self.bank_size:]
        return loss, {"bank": torch.tensor(float(self.bank.shape[0]))}


class ShrinkageCovarianceCouplingLoss(nn.Module):
    """Differentiable Ledoit-Wolf shrinkage-covariance coupling loss (RFC §3.3 / §4.2).

    Matches shrunk cross-feature covariance ``||Sigma_hat - Sigma_ref||_F^2 / D^2`` over the
    standardized active-only physiological summary vector ``[B, D]`` stabilized by a detached
    FIFO memory bank so small GPU batches (`B=4..8`) still yield well-conditioned covariances.
    """

    family = "F5"

    def __init__(self, dim: int, bank_size: int = 128, shrinkage: float = 0.10) -> None:
        super().__init__()
        self.dim = int(dim)
        self.bank_size = int(bank_size)
        self.shrinkage = float(shrinkage)
        self.register_buffer("bank_m", torch.zeros(0, self.dim))
        self.register_buffer("bank_r", torch.zeros(0, self.dim))

    def _shrunk_cov(self, Z: torch.Tensor) -> torch.Tensor:
        n, d = Z.shape
        Zc = Z - Z.mean(0, keepdim=True)
        S = (Zc.T @ Zc) / max(n - 1, 1)
        mu = torch.trace(S) / max(d, 1)
        eye = torch.eye(d, device=Z.device, dtype=Z.dtype)
        return (1.0 - self.shrinkage) * S + self.shrinkage * mu * eye

    def forward(
        self, z_model: torch.Tensor, z_ref: torch.Tensor, update_bank: bool = True
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        zm = z_model.float()
        zr = z_ref.detach().float()
        pool_m = torch.cat([zm, self.bank_m.to(zm)], 0) if self.bank_m.shape[0] > 0 else zm
        pool_r = torch.cat([zr, self.bank_r.to(zr)], 0) if self.bank_r.shape[0] > 0 else zr
        if pool_m.shape[0] < 3 or pool_r.shape[0] < 3:
            loss = zm.sum() * 0.0
        else:
            # Standardize jointly by frozen reference batch+bank scale so every dimension contributes equally
            mu_r = pool_r.mean(0, keepdim=True)
            sd_r = pool_r.std(0, unbiased=False, keepdim=True).clamp_min(1e-3)
            cov_m = self._shrunk_cov(((pool_m - mu_r) / sd_r).clamp(-6.0, 6.0))
            cov_r = self._shrunk_cov(((pool_r - mu_r) / sd_r).clamp(-6.0, 6.0)).detach()
            loss = ((cov_m - cov_r) ** 2).mean()
        if update_bank and self.bank_size > 0:
            with torch.no_grad():
                self.bank_m = torch.cat([self.bank_m.to(zm), zm.detach()], 0)[-self.bank_size :]
                self.bank_r = torch.cat([self.bank_r.to(zr), zr.detach()], 0)[-self.bank_size :]
        return loss, {"cov_frob": loss.detach(), "bank": torch.tensor(float(self.bank_m.shape[0]))}


def quantile_w1_deadzone(
    x_hat: torch.Tensor,
    ref_quantiles: torch.Tensor,
    deadzone: float | torch.Tensor = 0.0,
    scale: Optional[float | torch.Tensor] = None,
    bank: Optional[torch.Tensor] = None,
    knee: float = 1.0,
) -> torch.Tensor:
    """CDM v2 1-D rank-OT loss against 65-pt human quantiles with split-half dead-zone ``2 * delta_f``.

    100% MPS-safe (ranks computed via ``torch.argsort`` + ``scatter_``, no ``searchsorted``).
    Supports 1-D ``x_hat [B]`` with ``ref_quantiles [Q]`` OR 2-D ``x_hat [B, D]`` with
    ``ref_quantiles [D, Q]`` (matching :attr:`ReferenceBankV6.quantiles`).
    """
    xh = as_fp(x_hat)
    rq = torch.as_tensor(ref_quantiles, device=xh.device, dtype=xh.dtype).detach()
    if xh.dim() == 1:
        v = xh[:, None]
        r = rq.reshape(-1, 1)  # [Q, 1]
    else:
        v = xh  # [B, D]
        D = v.shape[1]
        if rq.dim() == 1:
            r = rq[:, None].expand(-1, D)
        elif rq.shape[0] == D:
            r = rq.T.contiguous()  # [D, Q] -> [Q, D]
        elif rq.shape[1] == D:
            r = rq.contiguous()    # already [Q, D]
        else:
            raise ValueError(f"ref_quantiles shape {tuple(rq.shape)} incompatible with x_hat shape {tuple(v.shape)}")
    n, D = v.shape
    Q = r.shape[0]
    if n == 0 or Q == 0:
        return xh.sum() * 0.0
    r = torch.sort(r, dim=0).values
    with torch.no_grad():
        pool = v.detach() if bank is None else torch.cat([v.detach(), bank.detach().to(v).reshape(-1, D)], dim=0)
        total = pool.shape[0]
        order = torch.argsort(pool, dim=0, stable=True)
        ranks = torch.empty_like(order)
        ar = torch.arange(total, device=v.device)[:, None].expand_as(order).contiguous()
        ranks.scatter_(0, order, ar)
        u = (ranks[:n].to(v.dtype) + 0.5) / float(total)
        pos = (u * float(Q) - 0.5).clamp(0.0, float(Q - 1))
        lo = pos.floor().long().clamp(0, Q - 1)
        hi = (lo + 1).clamp(max=Q - 1)
        frac = pos - lo.to(v.dtype)
        tgt = r.gather(0, lo) + frac * (r.gather(0, hi) - r.gather(0, lo))
    if scale is None:
        q25_i = int(round(0.25 * (Q - 1)))
        q75_i = int(round(0.75 * (Q - 1)))
        sc = ((r[q75_i] - r[q25_i]).abs() / 1.349).clamp_min(1e-4)[None, :]
    else:
        sc = torch.as_tensor(scale, device=v.device, dtype=v.dtype).clamp_min(1e-4)
        if sc.dim() == 1:
            sc = sc[None, :]
    dz = torch.as_tensor(deadzone, device=v.device, dtype=v.dtype).clamp_min(0.0)
    if dz.dim() == 1:
        dz = dz[None, :]
    return deadzone_huber((v - tgt) / sc, dz, knee=knee).mean()


def _rank_gauss_mps_safe(v: torch.Tensor, ref_q: torch.Tensor) -> torch.Tensor:
    """Piecewise-linear CDF + normal inverse CDF mapping ``v [B, D]`` using ``ref_q [D, Q]`` (MPS-safe).

    Outside ``[q_min, q_max]``, extends linearly in robust scale units so out-of-range model outputs
    retain a strong, finite restoring gradient instead of saturating at zero.
    """
    Q = ref_q.shape[1]
    rq = torch.sort(ref_q.detach().to(device=v.device, dtype=v.dtype), dim=1).values  # [D, Q]
    vc = v.clamp(rq[:, 0][None, :], rq[:, -1][None, :])
    with torch.no_grad():
        j = (vc.detach()[:, :, None] >= rq[None, :, :]).sum(-1).clamp(1, Q - 1)  # [B, D]
        q0 = rq.T.gather(0, j - 1)
        q1 = rq.T.gather(0, j)
        q25 = rq[:, int(round(0.25 * (Q - 1)))]
        q75 = rq[:, int(round(0.75 * (Q - 1)))]
        tail_scale = ((q75 - q25).abs() / 1.349).clamp_min(1e-4)[None, :]
    u = ((j - 1).to(v.dtype) + (vc - q0) / (q1 - q0).clamp_min(1e-6) + 0.5) / float(Q)
    u_arg = (2.0 * u - 1.0).clamp(-0.999, 0.999)
    try:
        z_in = math.sqrt(2.0) * torch.erfinv(u_arg)
    except (NotImplementedError, RuntimeError):
        z_in = (math.sqrt(2.0) * torch.erfinv(u_arg.cpu())).to(device=v.device, dtype=v.dtype)
    return z_in + (v - vc) / tail_scale


class CrossFamilyRankGaussSlicedW2Loss(nn.Module):
    """Rank-Gauss normalized Sliced Wasserstein-2 spanning cross-family utterance summaries on Route B.

    Each feature dimension is mapped through the frozen human CDF (65-pt quantiles) into ``N(0, 1)``
    before projecting along ``K`` unit directions with a FIFO memory bank (MPS-safe).
    """

    family = "F5"

    def __init__(self, dim: int, n_projections: int = 128, bank_size: int = 1024, seed: int = 6) -> None:
        super().__init__()
        self.dim = int(dim)
        self.sw2 = SlicedW2Loss(dim=dim, n_projections=n_projections, bank_size=bank_size, seed=seed)

    def forward(
        self,
        z_model: torch.Tensor,
        z_ref: torch.Tensor,
        *,
        ref_quantiles: Optional[torch.Tensor] = None,
        update_bank: bool = True,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        zm = as_fp(z_model)
        zr = as_fp(z_ref).detach()
        if zm.shape[0] == 0 or zr.shape[0] == 0:
            return zm.sum() * 0.0, {"bank": torch.tensor(float(self.sw2.bank.shape[0]))}
        if ref_quantiles is not None:
            rq = torch.as_tensor(ref_quantiles, device=zm.device, dtype=zm.dtype).detach()
            if rq.shape[0] != zm.shape[1] and rq.shape[1] == zm.shape[1]:
                rq = rq.T.contiguous()
        else:
            qs = torch.linspace(0.0, 1.0, 65, device=zr.device, dtype=zr.dtype)
            rq = sorted_quantile(zr, qs, dim=0).T.contiguous()  # [D, 65]
        gm = _rank_gauss_mps_safe(zm, rq)
        gr = _rank_gauss_mps_safe(zr, rq).detach()
        return self.sw2(gm, gr, update_bank=update_bank)


class PairedDifferenceCalibrationLoss(nn.Module):
    """"Second-take" rule: standardised take-to-take differences ``d = (phi_a - phi_b) / sigma`` of
    a human speaker are ~ N(0, 2); loss ``mean(d)^2 + (var(d) - 2)^2 / 4`` (per feature, averaged).

    Penalises both a deterministic model (``var -> 0``) and an unstable one (``var >> 2``)."""

    family = "F5"

    def forward(self, phi_a: torch.Tensor, phi_b: torch.Tensor, sigma: torch.Tensor | float = 1.0
                ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        d = (phi_a - phi_b) / sigma
        if d.dim() == 1:
            d = d[:, None]
        if d.shape[0] < 2:
            return d.sum() * 0.0, {"n": torch.tensor(float(d.shape[0]))}
        m = d.mean(0)
        v = d.var(0, unbiased=True)
        loss = (m * m + (v - 2.0) ** 2 / 4.0).mean()
        return loss, {"mean_d": m.detach().mean(), "var_d": v.detach().mean()}


# --------------------------------------------------------------------------------------------------
# Twin view
# --------------------------------------------------------------------------------------------------
def _shift_crop_pad(v: torch.Tensor, s: int, fade: int) -> torch.Tensor:
    T = v.shape[-1]
    if s == 0:
        return v
    n = T - abs(s)
    if n <= 0:
        return torch.zeros_like(v)
    seg = v[..., :n] if s > 0 else v[..., -s:]
    f = min(fade, n // 2)
    if f > 0:
        r = 0.5 - 0.5 * torch.cos(math.pi * (torch.arange(f, device=v.device, dtype=v.dtype) + 0.5) / f)
        win = torch.ones(n, device=v.device, dtype=v.dtype)
        if s > 0:
            win = torch.cat([r, win[f:]])          # fade in where zeros were inserted before the content
        else:
            win = torch.cat([win[: n - f], r.flip(0)])
        seg = seg * win
    return F.pad(seg, (s, 0)) if s > 0 else F.pad(seg, (0, -s))


def twin_view(x_hat: torch.Tensor, x_ref: Optional[torch.Tensor] = None, generator: Optional[torch.Generator] = None,
              max_shift: int = 480, gain_db: float = 3.0, fade: int = 48, return_params: bool = False):
    """Randomised analysis view (same for model output and reference): a non-circular shift of up to
    ``max_shift`` samples (crop + zero pad, 1 ms raised-cosine fade at the inserted edge), random
    polarity and random gain ``+- gain_db``.  Never wraps the end of the signal onto its start."""
    B = x_hat.shape[0]
    s = int(torch.randint(-max_shift, max_shift + 1, (1,), generator=generator))
    gain = 10 ** ((torch.rand(B, 1, generator=generator, dtype=torch.float64) * 2 - 1) * gain_db / 20)
    sign = torch.randint(0, 2, (B, 1), generator=generator).to(torch.float64) * 2 - 1
    f = (gain * sign).to(device=x_hat.device, dtype=x_hat.dtype)

    def view(v: torch.Tensor) -> torch.Tensor:
        return _shift_crop_pad(v, s, fade) * f.to(v.dtype)

    out = view(x_hat) if x_ref is None else (view(x_hat), view(x_ref))
    if return_params:
        return out, {"shift": s, "gain": f}
    return out


__all__ = [
    "STATE_TRACK_NAMES", "STATE_TRACK_UNITS", "STATE_FRAME_RATE", "physiological_state_tracks", "masked_standardize",
    "DEFAULT_TAUS_MS", "lagged_cross_moments", "production_coupling_tensor", "ProductionCouplingLoss",
    "ConditionalBiasedRBFMMDLoss", "SlicedW2Loss", "ShrinkageCovarianceCouplingLoss", "quantile_w1_deadzone",
    "CrossFamilyRankGaussSlicedW2Loss", "PairedDifferenceCalibrationLoss", "twin_view",
]
