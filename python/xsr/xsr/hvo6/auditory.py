"""hvo6 auditory core: shared 48 kHz STFT cache, filterbanks, masking and the ERB spectral loss.

Fixes relative to the v6 reference implementation:

* ``masking_weights`` spreads the masker across bands with two linear ``cummax`` sweeps
  (``max_j L_j - slope * |e_k - e_j|`` is separable into an upward and a downward running max),
  which is exactly the reference max rule in ``O(B*K*N)`` memory instead of the
  ``[B, K, K, N]`` allocation;
* every spectrogram carries exact frame timestamps (:class:`~.contracts.FeatureTrack`), centred
  frames only -- no hidden 21.333 ms ``center=False`` offset;
* power is ``re^2 + im^2`` everywhere;
* the paired ERB loss compares reference-*aperiodic* time-frequency cells only after pooling
  over >= 16 cells, so it never asks the generator to copy one noise realisation (which destroys
  stochastic frication / breath texture), and the air octave (>= 12 kHz) gets a guaranteed share.
"""
from __future__ import annotations

import math
from typing import Dict, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .contracts import (
    SR,
    FeatureTrack,
    as_fp,
    complex_power,
    db,
    deadzone_huber,
    fp32_region,
    pseudo_huber,
    resample_mask,
    safe_stft,
    stft_track_timing,
)

#: (win_length, n_fft, hop) at 48 kHz.
STFT_RESOLUTIONS_48K: Tuple[Tuple[int, int, int], ...] = (
    (120, 128, 30), (240, 256, 60), (480, 512, 120), (960, 1024, 240), (1920, 2048, 480), (3840, 4096, 960),
)


# --------------------------------------------------------------------------------------------------
# Frequency scales and filterbanks
# --------------------------------------------------------------------------------------------------
def fft_freqs(n_fft: int, sr: int, like: torch.Tensor) -> torch.Tensor:
    dt = like.real.dtype if like.is_complex() else (like.dtype if like.is_floating_point() else torch.float32)
    return torch.linspace(0.0, sr / 2, n_fft // 2 + 1, device=like.device, dtype=dt)


def hz_to_erb(f: torch.Tensor) -> torch.Tensor:
    return 21.4 * torch.log10(1.0 + 0.00437 * f)


def erb_to_hz(e: torch.Tensor) -> torch.Tensor:
    return (10.0 ** (e / 21.4) - 1.0) / 0.00437


_FB_CACHE: dict = {}


def _cache_get(key, build):
    v = _FB_CACHE.get(key)
    if v is None:
        if len(_FB_CACHE) > 512:
            _FB_CACHE.clear()
        v = build()
        _FB_CACHE[key] = v
    return v


def erb_filterbank(n_fft: int, sr: int, n_bands: int, fmin: float, fmax: float,
                   like: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Triangular ERB-spaced filters, rows normalised to unit sum: ``(fb [K, F], centres [K])``.

    Bands narrower than one FFT bin fall back to their nearest bin (never an all-zero row)."""
    dt = like.real.dtype if like.is_complex() else like.dtype

    def build():
        freqs = torch.linspace(0.0, sr / 2, n_fft // 2 + 1, dtype=torch.float64)
        e = hz_to_erb(freqs)
        edges = torch.linspace(float(hz_to_erb(torch.tensor(float(fmin)))), float(hz_to_erb(torch.tensor(float(fmax)))),
                               n_bands + 2, dtype=torch.float64)
        lo, ce, hi = edges[:-2], edges[1:-1], edges[2:]
        up = (e[None, :] - lo[:, None]) / (ce - lo)[:, None]
        dn = (hi[:, None] - e[None, :]) / (hi - ce)[:, None]
        fb = torch.clamp(torch.minimum(up, dn), min=0.0)
        fc = erb_to_hz(ce)
        empty = fb.sum(1) <= 0
        if bool(empty.any()):
            nearest = (freqs[None, :] - fc[:, None]).abs().argmin(1)
            fb[empty, nearest[empty]] = 1.0
        fb = fb / fb.sum(1, keepdim=True)
        return fb.to(device=like.device, dtype=dt), fc.to(device=like.device, dtype=dt)

    return _cache_get(("erb", n_fft, sr, n_bands, float(fmin), float(fmax), like.device, dt), build)


def uniform_filterbank(n_fft: int, sr: int, fmin: float, fmax: float, width_hz: float,
                       like: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Contiguous rectangular bands ``[lo, lo + width)``; the last band includes Nyquist."""
    dt = like.real.dtype if like.is_complex() else like.dtype

    def build():
        freqs = torch.linspace(0.0, sr / 2, n_fft // 2 + 1, dtype=torch.float64)
        n = int(round((fmax - fmin) / width_hz))
        lo = fmin + width_hz * torch.arange(n, dtype=torch.float64)
        hi = lo + width_hz
        top = hi >= sr / 2 - 1e-6
        fb = ((freqs[None, :] >= lo[:, None]) & ((freqs[None, :] < hi[:, None]) | (top[:, None] & (freqs[None, :] <= hi[:, None])))).double()
        empty = fb.sum(1) <= 0
        if bool(empty.any()):
            nearest = (freqs[None, :] - (lo + width_hz / 2)[:, None]).abs().argmin(1)
            fb[empty, nearest[empty]] = 1.0
        fb = fb / fb.sum(1, keepdim=True)
        return fb.to(device=like.device, dtype=dt), (lo + width_hz / 2).to(device=like.device, dtype=dt)

    return _cache_get(("uni", n_fft, sr, float(fmin), float(fmax), float(width_hz), like.device, dt), build)


def band_power(P: torch.Tensor, fb: torch.Tensor) -> torch.Tensor:
    """``[B, F, N] x [K, F] -> [B, K, N]``."""
    return torch.einsum("kf,bfn->bkn", fb.to(P.dtype), P)


# --------------------------------------------------------------------------------------------------
# Shared STFT cache
# --------------------------------------------------------------------------------------------------
class SharedFP32STFTCache:
    """Per-step memo of centred FP32 (or FP64) STFTs at the six 48 kHz resolutions.

    Keyed by tensor identity + version counter, so every loss family that asks for the same
    resolution of the same waveform shares one STFT (and one autograd node).  Call
    :meth:`clear` (or create a new cache) every training step.
    """

    RESOLUTIONS_48K = STFT_RESOLUTIONS_48K

    def __init__(self, resolutions: Sequence[Tuple[int, int, int]] = STFT_RESOLUTIONS_48K, sr: int = SR) -> None:
        self.resolutions = tuple(tuple(int(v) for v in r) for r in resolutions)
        self.sr = int(sr)
        self._spec: dict = {}
        self._keep: dict = {}
        self.hits = 0
        self.misses = 0

    def clear(self) -> None:
        self._spec.clear()
        self._keep.clear()

    def _key(self, x: torch.Tensor, res: Tuple[int, int, int]):
        return (id(x), x._version, tuple(res))

    def spectrum(self, x: torch.Tensor, res: Tuple[int, int, int]) -> torch.Tensor:
        win, n_fft, hop = res
        k = self._key(x, res)
        X = self._spec.get(k)
        if X is None:
            self.misses += 1
            X = safe_stft(x, n_fft, hop, win_length=win, center=True)
            self._spec[k] = X
            self._keep[id(x)] = x
        else:
            self.hits += 1
        return X

    def power(self, x: torch.Tensor, res: Tuple[int, int, int]) -> torch.Tensor:
        return complex_power(self.spectrum(x, res))

    def timing(self, res: Tuple[int, int, int]) -> dict:
        win, n_fft, hop = res
        return stft_track_timing(n_fft, hop, win, center=True, sr=self.sr)

    def track(self, x: torch.Tensor, res: Tuple[int, int, int], valid_mask: Optional[torch.Tensor] = None) -> FeatureTrack:
        P = self.power(x, res)
        return FeatureTrack(values=P, sample_rate=self.sr, valid_mask=valid_mask, units=("power",), **self.timing(res))

    def freqs(self, res: Tuple[int, int, int], like: torch.Tensor) -> torch.Tensor:
        return fft_freqs(res[1], self.sr, like)


# --------------------------------------------------------------------------------------------------
# Psychoacoustic masking (O(B*K*N))
# --------------------------------------------------------------------------------------------------
@torch.no_grad()
def spread_masker(L: torch.Tensor, erb: torch.Tensor, up_db_per_erb: float, down_db_per_erb: float) -> torch.Tensor:
    """``M[b,k,n] = max_j (L[b,j,n] - slope(e_k - e_j))`` with slope ``up`` for maskers below the
    target (``e_j <= e_k``) and ``down`` above it -- computed with two cummax sweeps.

    ``e`` must be ascending.  Exactly equals the ``[B, K, K, N]`` reference max rule."""
    e = erb.to(L.dtype)[None, :, None]
    up = torch.cummax(L + up_db_per_erb * e, dim=1).values - up_db_per_erb * e
    dn_src = (L - down_db_per_erb * e).flip(1)
    dn = torch.cummax(dn_src, dim=1).values.flip(1) + down_db_per_erb * e
    return torch.maximum(up, dn)


@torch.no_grad()
def masking_weights(E_ref: torch.Tensor, E_hat: torch.Tensor, fc: torch.Tensor, hop_s: float,
                    up_db_per_erb: float = 8.0, down_db_per_erb: float = 18.0, offset_db: float = 12.0,
                    fwd_decay_db_per_ms: float = 0.35, width_db: float = 3.0, floor: float = 0.15) -> torch.Tensor:
    """Audibility weight in ``[floor, 1]`` per (band, frame): sigmoid of the error-to-mask ratio.

    Mask = reference band level spread across bands (max rule; shallow upward slope, steep
    downward) and held forward in time with a linear dB decay, minus ``offset_db``.
    Memory ``O(B*K*N)``."""
    L = db(E_ref, -110.0)
    M = spread_masker(L, hz_to_erb(fc.to(L.dtype)), up_db_per_erb, down_db_per_erb)
    dec = fwd_decay_db_per_ms * hop_s * 1000.0
    n = M.shape[-1]
    # Chunked forward masking keeps the ramp small (no FP32 precision loss on long utterances).
    out = torch.empty_like(M)
    carry = None
    chunk = 4096
    for s in range(0, n, chunk):
        m = M[..., s: s + chunk]
        ramp = dec * torch.arange(m.shape[-1], device=M.device, dtype=M.dtype)
        if carry is not None:
            m = torch.cat([carry[..., None], m], -1)
            ramp = dec * torch.arange(m.shape[-1], device=M.device, dtype=M.dtype)
            c = torch.cummax(m + ramp, dim=-1).values - ramp
            c = c[..., 1:]
        else:
            c = torch.cummax(m + ramp, dim=-1).values - ramp
        out[..., s: s + chunk] = c
        carry = c[..., -1]
    err = db((E_hat - E_ref).abs(), -110.0)
    return floor + (1 - floor) * torch.sigmoid((err - (out - offset_db)) / width_db)


def masking_weights_bruteforce(E_ref: torch.Tensor, E_hat: torch.Tensor, fc: torch.Tensor, hop_s: float,
                               up_db_per_erb: float = 8.0, down_db_per_erb: float = 18.0, offset_db: float = 12.0,
                               fwd_decay_db_per_ms: float = 0.35, width_db: float = 3.0, floor: float = 0.15) -> torch.Tensor:
    """The v6 reference O(B*K^2*N) implementation (tests only)."""
    L = db(E_ref, -110.0)
    e = hz_to_erb(fc.to(L.dtype))
    dist = e[:, None] - e[None, :]
    spread = torch.where(dist >= 0, dist * up_db_per_erb, -dist * down_db_per_erb)
    M = (L[:, None, :, :] - spread[None, :, :, None]).amax(2)
    dec = fwd_decay_db_per_ms * hop_s * 1000.0
    ramp = dec * torch.arange(M.shape[-1], device=M.device, dtype=M.dtype)
    M = torch.cummax(M + ramp, dim=-1).values - ramp - offset_db
    err = db((E_hat - E_ref).abs(), -110.0)
    return floor + (1 - floor) * torch.sigmoid((err - M) / width_db)


# --------------------------------------------------------------------------------------------------
# True-peak hinge
# --------------------------------------------------------------------------------------------------
def _interp_kernel(factor: int, half_taps: int, like: torch.Tensor) -> torch.Tensor:
    n = torch.arange(-half_taps * factor, half_taps * factor + 1, dtype=torch.float64)
    h = torch.sinc(n / factor) * torch.hann_window(n.numel() + 2, periodic=False, dtype=torch.float64)[1:-1]
    return h.to(device=like.device, dtype=like.dtype)


def oversample(x: torch.Tensor, factor: int = 4, half_taps: int = 12) -> torch.Tensor:
    """Band-limited ``factor``-times interpolation ``[B, T] -> [B, T * factor]`` (zero-stuff + sinc)."""
    if factor == 1:
        return x
    B, T = x.shape
    up = x.new_zeros(B, T * factor)
    up = up.index_copy(1, torch.arange(0, T * factor, factor, device=x.device), x)
    h = _interp_kernel(factor, half_taps, x)
    pad = (h.numel() - 1) // 2
    return F.conv1d(F.pad(up[:, None], (pad, pad)), h[None, None])[:, 0]


def true_peak_hinge(x_hat: torch.Tensor, ceiling_dbfs: float = -2.5, softness: float = 0.01,
                    oversample_factor: int = 4) -> torch.Tensor:
    """Huber hinge on the 4x-oversampled (true) peak above ``ceiling_dbfs``; exactly zero below it."""
    x = as_fp(x_hat)
    c = 10.0 ** (ceiling_dbfs / 20.0)
    xu = oversample(x, oversample_factor)
    return deadzone_huber(xu, c, softness).mean() / softness


# --------------------------------------------------------------------------------------------------
# Aperiodicity estimate (reference-driven, detached)
# --------------------------------------------------------------------------------------------------
@torch.no_grad()
def estimate_aperiodicity(y: torch.Tensor, n_fft: int = 2048, hop: int = 480, span_bins: int = 13,
                          lo: float = 0.25, hi: float = 0.56) -> FeatureTrack:
    """Local spectral flatness of the reference over ``span_bins`` (~300 Hz) mapped to ``[0, 1]``.

    Resolved harmonics give a peaky neighbourhood (flatness << 0.5); Gaussian noise gives
    ``exp(-gamma) = 0.56``.  Returns a ``[B, F, N]`` track on the centred ``(n_fft, hop)`` grid."""
    y = as_fp(y)
    P = complex_power(safe_stft(y, n_fft, hop))
    tiny = 1e-12
    pad = span_bins // 2
    Pp = F.pad(P, (0, 0, pad, pad), mode="replicate") if P.shape[1] > pad else P
    ar = F.avg_pool2d(Pp[:, None], (span_bins, 1), stride=1)[:, 0] if P.shape[1] > pad else P
    lg = F.avg_pool2d(torch.log(Pp + tiny)[:, None], (span_bins, 1), stride=1)[:, 0] if P.shape[1] > pad else torch.log(P + tiny)
    flat = torch.exp(lg) / (ar + tiny)
    flat = F.avg_pool1d(F.pad(flat, (1, 1), mode="replicate"), 3, stride=1)
    a = ((flat - lo) / (hi - lo)).clamp(0.0, 1.0)
    return FeatureTrack(values=a, sample_rate=SR, units=("aperiodicity",), **stft_track_timing(n_fft, hop))


@torch.no_grad()
def aperiodicity_on_grid(ap: FeatureTrack, fc: torch.Tensor, hop: int, n_frames: int, sr: int = SR) -> torch.Tensor:
    """Sample an aperiodicity track (``[B, F, N]`` or ``[B, N]``) at band centres ``fc`` and centred
    frames ``m * hop``; returns ``[B, K, n_frames]``."""
    a = ap.values
    if a.dim() == 2:
        a = a[:, None, :]
    Fb = a.shape[1]
    if Fb > 1:
        fi = (fc.detach().cpu().to(torch.float64) / (sr / 2) * (Fb - 1)).round().long().clamp(0, Fb - 1).to(a.device)
        a = a.index_select(1, fi)
    t = ((torch.arange(n_frames, dtype=torch.float64) * hop / sr - ap.first_center_s) / ap.hop_s).to(device=a.device, dtype=torch.float32)
    t = t.clamp(0, a.shape[-1] - 1)
    i0 = t.floor().long()
    i1 = (i0 + 1).clamp(max=a.shape[-1] - 1)
    w = (t - i0.to(t.dtype)).to(a.dtype)
    out = a.index_select(-1, i0) * (1 - w) + a.index_select(-1, i1) * w
    if out.shape[1] == 1 and fc.numel() > 1:
        out = out.expand(-1, fc.numel(), -1)
    return out


# --------------------------------------------------------------------------------------------------
# Paired ERB spectral loss
# --------------------------------------------------------------------------------------------------
class AperiodicityAwareERBSpectralLoss(nn.Module):
    """ERB-balanced 48 kHz multi-resolution log-spectral loss.

    * ERB bands up to 23.5 kHz at each of the six resolutions; bands >= 12 kHz get a guaranteed
      ``air_share`` of every resolution's loss;
    * cells where the reference is aperiodic (``a(t, f) > 0.6``) are compared after averaging
      power over a ``smooth_bands x smooth_frames`` (>= 16 cells) neighbourhood, so a different
      but statistically identical noise draw costs (almost) nothing;
    * band errors under the reference masking threshold are down-weighted (O(B*K*N));
    * plus a 4x-oversampled true-peak hinge at ``ceiling_dbfs``.
    """

    family = "core:auditory"

    def __init__(self, resolutions: Sequence[Tuple[int, int, int]] = STFT_RESOLUTIONS_48K, sr: int = SR,
                 air_share: float = 0.15, air_hz: float = 12000.0, ap_threshold: float = 0.6, ap_width: float = 0.04,
                 smooth_bands: int = 3, smooth_frames: int = 7, masking: bool = True, delta_db: float = 1.0,
                 ceiling_dbfs: float = -2.5, peak_weight: float = 1.0) -> None:
        super().__init__()
        if smooth_bands * smooth_frames < 16:
            raise ValueError("aperiodic smoothing must cover at least 16 time-frequency cells")
        if smooth_bands % 2 == 0 or smooth_frames % 2 == 0:
            raise ValueError("smoothing kernel must be odd-sized (centred)")
        self.resolutions = tuple(tuple(r) for r in resolutions)
        self.sr, self.air_share, self.air_hz = sr, float(air_share), float(air_hz)
        self.ap_threshold, self.ap_width = float(ap_threshold), float(ap_width)
        self.kb, self.kt = int(smooth_bands), int(smooth_frames)
        self.masking, self.delta_db = bool(masking), float(delta_db)
        self.ceiling_dbfs, self.peak_weight = float(ceiling_dbfs), float(peak_weight)

    def _smooth(self, E: torch.Tensor) -> torch.Tensor:
        pb, pt = self.kb // 2, self.kt // 2
        Ep = F.pad(E[:, None], (pt, pt, pb, pb), mode="replicate")
        return F.avg_pool2d(Ep, (self.kb, self.kt), stride=1)[:, 0]

    def forward(self, y_hat: torch.Tensor, y: torch.Tensor, aperiodicity: Optional[FeatureTrack | torch.Tensor] = None,
                frame_mask: Optional[torch.Tensor] = None, cache: Optional[SharedFP32STFTCache] = None
                ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        yh, yr = as_fp(y_hat), as_fp(y).detach()
        n = min(yh.shape[-1], yr.shape[-1])
        yh, yr = yh[..., :n], yr[..., :n]
        cache = cache or SharedFP32STFTCache(self.resolutions, self.sr)
        with fp32_region(yh.device.type):
            if aperiodicity is None:
                ap = estimate_aperiodicity(yr)
            elif isinstance(aperiodicity, FeatureTrack):
                ap = aperiodicity
            else:
                a = aperiodicity.to(yh.dtype)
                ap = FeatureTrack(values=a, sample_rate=self.sr, **stft_track_timing(2048, 480))
            total = yh.sum() * 0.0
            aux: Dict[str, torch.Tensor] = {}
            for res in self.resolutions:
                win, n_fft, hop = res
                Ph, Pr = cache.power(yh, res), cache.power(yr, res).detach()
                nb = max(12, min(72, n_fft // 14))
                fb, fc = erb_filterbank(n_fft, self.sr, nb, max(50.0, 1.5 * self.sr / n_fft), 23500.0, Ph)
                Eh, Er = band_power(Ph, fb), band_power(Pr, fb)
                with torch.no_grad():
                    a = aperiodicity_on_grid(ap, fc, hop, Eh.shape[-1], self.sr).to(Eh.dtype)
                    w_ap = torch.sigmoid((a - self.ap_threshold) / self.ap_width)
                d_fine = pseudo_huber(db(Eh, -110.0) - db(Er, -110.0), self.delta_db)
                d_pool = pseudo_huber(db(self._smooth(Eh), -110.0) - db(self._smooth(Er), -110.0), self.delta_db)
                d = (1.0 - w_ap) * d_fine + w_ap * d_pool
                if self.masking:
                    d = d * masking_weights(Er, Eh.detach(), fc, hop / self.sr)
                fm = resample_mask(frame_mask, d.shape[-1], d)
                wt = torch.ones_like(d[:, :1]) if fm is None else fm[:, None]
                air = fc >= self.air_hz

                def mean_over(sel: torch.Tensor) -> torch.Tensor:
                    ds = d[:, sel]
                    return (ds * wt).sum() / (wt.expand_as(ds).sum().clamp_min(1e-6))

                if bool(air.any()) and bool((~air).any()):
                    lr = (1 - self.air_share) * mean_over(~air) + self.air_share * mean_over(air)
                else:
                    lr = mean_over(torch.ones_like(air))
                aux[f"erb/{n_fft}"] = lr.detach()
                total = total + lr
            spec = total / len(self.resolutions) / 10.0
            peak = true_peak_hinge(yh, self.ceiling_dbfs)
        aux["spectral"] = spec.detach()
        aux["true_peak"] = peak.detach()
        return spec + self.peak_weight * peak, aux


# --------------------------------------------------------------------------------------------------
# Band-split discriminator (training only)
# --------------------------------------------------------------------------------------------------
class _BandDisc(nn.Module):
    def __init__(self, ch: int = 32) -> None:
        super().__init__()
        wn = nn.utils.parametrizations.weight_norm
        self.convs = nn.ModuleList([
            wn(nn.Conv2d(1, ch, (3, 9), padding=(1, 4))),
            wn(nn.Conv2d(ch, ch, (3, 9), stride=(2, 1), padding=(1, 4))),
            wn(nn.Conv2d(ch, ch, (3, 9), stride=(2, 1), padding=(1, 4))),
            wn(nn.Conv2d(ch, ch, (3, 3), padding=(1, 1))),
        ])
        self.out = wn(nn.Conv2d(ch, 1, (3, 3), padding=(1, 1)))

    def forward(self, s: torch.Tensor):
        fmaps = []
        h = s
        for c in self.convs:
            h = F.leaky_relu(c(h), 0.1)
            fmaps.append(h)
        o = self.out(h)
        fmaps.append(o)
        return o.flatten(1), fmaps


class BandSplitSpectralDiscriminator48k(nn.Module):
    """Five spectral sub-discriminators on ``[0-3, 3-6, 6-12, 12-18, 18-24]`` kHz (training only).

    Each sees the FP32 log-magnitude of its own band, so the air octave gets its own critic
    instead of being drowned by the 0-6 kHz energy."""

    BANDS_KHZ = ((0.0, 3.0), (3.0, 6.0), (6.0, 12.0), (12.0, 18.0), (18.0, 24.0))

    def __init__(self, n_fft: int = 2048, hop: int = 240, win: int = 1920, ch: int = 32, sr: int = SR) -> None:
        super().__init__()
        self.n_fft, self.hop, self.win, self.sr = n_fft, hop, win, sr
        self.discs = nn.ModuleList([_BandDisc(ch) for _ in self.BANDS_KHZ])
        nb = n_fft // 2 + 1
        edges = []
        for lo, hi in self.BANDS_KHZ:
            a = int(round(lo * 1000 / (sr / 2) * (nb - 1)))
            b = int(round(hi * 1000 / (sr / 2) * (nb - 1))) + (1 if hi * 1000 >= sr / 2 else 0)
            edges.append((a, min(b, nb)))
        self.edges = tuple(edges)

    def forward(self, x: torch.Tensor):
        x = as_fp(x)
        if x.dim() == 3:
            x = x[:, 0]
        with fp32_region(x.device.type):
            P = complex_power(safe_stft(x, self.n_fft, self.hop, self.win))
            S = 0.5 * torch.log(P + 1e-9)
            logits, fmaps = [], []
            for (a, b), d in zip(self.edges, self.discs):
                o, fm = d(S[:, None, a:b])
                logits.append(o)
                fmaps.append(fm)
        return logits, fmaps


def discriminator_hinge_loss(real_logits, fake_logits) -> torch.Tensor:
    return sum(F.relu(1 - r).mean() + F.relu(1 + f).mean() for r, f in zip(real_logits, fake_logits)) / len(real_logits)


def generator_hinge_loss(fake_logits) -> torch.Tensor:
    return sum((-f).mean() for f in fake_logits) / len(fake_logits)


def feature_matching_loss(real_fmaps, fake_fmaps) -> torch.Tensor:
    tot, n = 0.0, 0
    for rf, ff in zip(real_fmaps, fake_fmaps):
        for r, f in zip(rf, ff):
            tot = tot + (r.detach() - f).abs().mean()
            n += 1
    return tot / max(n, 1)


def voiced_compressed_complex_stft_loss(
    y_hat: torch.Tensor,
    y: torch.Tensor,
    *,
    vuv: Optional[torch.Tensor] = None,
    sr: int = SR,
    f_max_hz: float = 5000.0,
    resolutions: Sequence[Tuple[int, int, int]] = ((480, 512, 120), (960, 1024, 240), (1920, 2048, 480)),
    power: float = 0.3,
) -> torch.Tensor:
    """Voiced compressed-complex STFT L1 loss ``|S|^0.3 * exp(j*theta)`` gated <= ``f_max_hz`` (RFC §3.1.1).

    Strictly limited to voiced harmonic frames below 5 kHz so it sharpens glottal phase coherence
    inside the core studio loss without ever fighting stochastic >5 kHz frication phase.
    """
    yh, yr = as_fp(y_hat), as_fp(y).detach()
    if yh.ndim == 1:
        yh = yh.unsqueeze(0)
    if yr.ndim == 1:
        yr = yr.unsqueeze(0)
    n = min(yh.shape[-1], yr.shape[-1])
    yh, yr = yh[..., :n], yr[..., :n]
    total = yh.sum() * 0.0
    with fp32_region(yh.device.type):
        for win, n_fft, hop in resolutions:
            if n < win:
                continue
            Xh = safe_stft(yh, n_fft, hop, win)
            Xr = safe_stft(yr, n_fft, hop, win)
            freqs = fft_freqs(n_fft, sr, Xh.real)
            fmask = (freqs <= f_max_hz).to(Xh.real.dtype)[None, :, None]
            if vuv is not None:
                vm = F.interpolate(vuv.float()[:, None, :], size=Xh.shape[-1], mode="linear", align_corners=False)
                vm = (vm > 0.5).to(Xh.real.dtype)
            else:
                vm = torch.ones((yh.shape[0], 1, Xh.shape[-1]), dtype=Xh.real.dtype, device=yh.device)
            w = fmask * vm
            eps2 = 1e-8
            mh = torch.sqrt(Xh.real * Xh.real + Xh.imag * Xh.imag + eps2)
            mr = torch.sqrt(Xr.real * Xr.real + Xr.imag * Xr.imag + eps2)
            sh_scale = mh.pow(power - 1.0)
            sr_scale = mr.pow(power - 1.0)
            diff_re = (Xh.real * sh_scale - Xr.real * sr_scale).abs()
            diff_im = (Xh.imag * sh_scale - Xr.imag * sr_scale).abs()
            denom = w.sum().clamp_min(1.0)
            total = total + ((diff_re + diff_im) * w).sum() / denom
    return total / max(len(resolutions), 1)


def min_phase_vocal_tract_prior(
    m_re: torch.Tensor,
    m_im: torch.Tensor,
    *,
    fft_size: int = 2048,
) -> torch.Tensor:
    """Fant (1960) cepstral minimum-phase vocal-tract prior on learned harmonic filter ``M(w)``.

    Pulls the phase of ``M = m_re + j*m_im`` gently toward the exact causal minimum-phase
    response of ``|M(w)|.detach()``, preventing unconstrained STFT phase dispersion from
    smearing glottal closure impulses. Training-only (zero Rust inference cost, zero sentinel/PCT terms).
    """
    with fp32_region(m_re.device.type):
        mr = m_re.float()
        mi = m_im.float()
        hb = mr.shape[-1]
        n_bins = fft_size // 2 + 1
        mag = torch.sqrt(mr * mr + mi * mi + 1e-8)
        u_re = mr / mag
        u_im = mi / mag

        with torch.no_grad():
            mag_d = mag.detach()
            if hb < n_bins:
                mag_full = F.pad(mag_d, (0, n_bins - hb), value=1e-4)
            else:
                mag_full = mag_d[..., :n_bins]
            log_mag = torch.log(mag_full.clamp_min(1e-4))
            cep = torch.fft.irfft(log_mag, n=fft_size, dim=-1)
            lifter = torch.zeros(fft_size, device=mr.device, dtype=torch.float32)
            lifter[0] = 1.0
            lifter[1 : fft_size // 2] = 2.0
            lifter[fft_size // 2] = 1.0
            spec = torch.fft.rfft(cep * lifter, n=fft_size, dim=-1)
            # Phase-only unit phasor exp(j * Im(spec)) avoids exp overflow on huge log-mag
            ph = spec.imag[..., :hb]
            mp_re = torch.cos(ph)
            mp_im = torch.sin(ph)
            w_e = mag_d.clamp(max=10.0)

        cos_sim = (u_re * mp_re + u_im * mp_im).clamp(-1.0, 1.0)
        return ((1.0 - cos_sim) * w_e).sum() / w_e.sum().clamp_min(1e-6)


def fast_envelope_2ms_loss(
    y_hat: torch.Tensor,
    y: torch.Tensor,
    *,
    sr: int = SR,
    preemph: float = 0.85,
) -> torch.Tensor:
    """Paired 2 ms-window (1 ms hop) pre-emphasized log-RMS envelope L1 + attack-slope L1 loss.

    Standard high-time-resolution paired waveform reconstruction giving direct 1 ms gradient
    to post-iSTFT `sub_env_head` (2.5 ms knots) and sparse `burst_head` without smearing plosives.
    """
    yh, yr = as_fp(y_hat), as_fp(y).detach()
    if yh.ndim == 1:
        yh = yh.unsqueeze(0)
    if yr.ndim == 1:
        yr = yr.unsqueeze(0)
    n = min(yh.shape[-1], yr.shape[-1])
    win = max(8, int(round(0.002 * sr)))
    hop = max(4, int(round(0.001 * sr)))
    if n < win + hop + 2:
        return yh.sum() * 0.0
    with fp32_region(yh.device.type):
        yh_p = yh[..., 1:n] - preemph * yh[..., : n - 1]
        yr_p = yr[..., 1:n] - preemph * yr[..., : n - 1]
        p_h = F.avg_pool1d(yh_p.unsqueeze(1).pow(2), kernel_size=win, stride=hop).squeeze(1)
        p_r = F.avg_pool1d(yr_p.unsqueeze(1).pow(2), kernel_size=win, stride=hop).squeeze(1)
        e_h = 0.5 * torch.log(p_h + 1e-8)
        e_r = 0.5 * torch.log(p_r + 1e-8)
        l_lvl = (e_h - e_r).abs().mean()
        if e_h.shape[-1] > 1:
            d_r = e_r[..., 1:] - e_r[..., :-1]
            d_h = e_h[..., 1:] - e_h[..., :-1]
            # Focus 10x weight on sharp upward attack jumps (> +3 dB/ms) so sub_env_head & burst_head
            # receive strong unblurred gradient on plosive closures & releases rather than steady vowels.
            w_atk = 1.0 + 10.0 * torch.sigmoid(4.0 * (d_r - 0.35))
            l_dif = (w_atk * (d_h - d_r).abs()).mean()
        else:
            l_dif = l_lvl * 0.0
        return l_lvl + 0.5 * l_dif


def env_clock_100_200_loss(
    y_hat: torch.Tensor,
    sr: int = SR,
    margin_db: float = 1.2,
    preemph: float = 0.92,
) -> torch.Tensor:
    """Differentiable 1 ms pre-emphasized log-RMS envelope 100 Hz & 200 Hz prominence hinge (dB).

    Directly prevents 100 Hz / 200 Hz sub-hop or sub-frame OLA envelope ripple in `l_core`
    (zero penalty below `margin_db`, smooth linear gradient above `margin_db`).
    """
    yh = as_fp(y_hat)
    if yh.ndim == 1:
        yh = yh.unsqueeze(0)
    n = yh.shape[-1]
    hop = max(4, int(round(0.001 * sr)))  # 1 ms = 48 samples @ 48 kHz -> 1000 Hz envelope rate
    win = hop * 2
    if n < win + hop * 64:
        return yh.sum() * 0.0
    with fp32_region(yh.device.type):
        yp = yh[..., 1:n] - preemph * yh[..., : n - 1]
        p = F.avg_pool1d(yp.unsqueeze(1).pow(2), kernel_size=win, stride=hop).squeeze(1)
        env_db = 10.0 * torch.log10(p + 1e-10)  # [B, M] at 1000 Hz
        env_db = env_db - env_db.mean(dim=-1, keepdim=True)
        M = env_db.shape[-1]
        w_hann = torch.hann_window(M, periodic=True, device=yh.device, dtype=torch.float32)
        spec = torch.fft.rfft(env_db * w_hann.unsqueeze(0), dim=-1)
        psd_db = 10.0 * torch.log10(spec.real.pow(2) + spec.imag.pow(2) + 1e-10)  # [B, M//2+1]
        freqs = torch.fft.rfftfreq(M, d=float(hop) / float(sr), device=yh.device)
        total = yh.new_zeros(())
        for f0 in (100.0, 200.0):
            pk_m = (freqs >= f0 - 3.0) & (freqs <= f0 + 3.0)
            bg_m = (freqs >= f0 - 25.0) & (freqs <= f0 + 25.0) & (~((freqs >= f0 - 6.0) & (freqs <= f0 + 6.0)))
            if bool(pk_m.any()) and bool(bg_m.any()):
                pk_val = psd_db[:, pk_m].amax(dim=-1)
                bg_val = psd_db[:, bg_m].mean(dim=-1)
                prom = pk_val - bg_val
                total = total + F.relu(prom - float(margin_db)).mean()
        return total


__all__ = [
    "STFT_RESOLUTIONS_48K", "fft_freqs", "hz_to_erb", "erb_to_hz", "erb_filterbank", "uniform_filterbank",
    "band_power", "SharedFP32STFTCache", "spread_masker", "masking_weights", "masking_weights_bruteforce",
    "oversample", "true_peak_hinge", "estimate_aperiodicity", "aperiodicity_on_grid",
    "AperiodicityAwareERBSpectralLoss", "BandSplitSpectralDiscriminator48k", "discriminator_hinge_loss",
    "generator_hinge_loss", "feature_matching_loss", "voiced_compressed_complex_stft_loss",
    "min_phase_vocal_tract_prior", "fast_envelope_2ms_loss", "env_clock_100_200_loss",
]
