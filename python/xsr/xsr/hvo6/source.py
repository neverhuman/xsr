"""F1 -- pitch-synchronous harmonic source & glottal physics (`hvo6/source.py`).

Fixes relative to the v6 reference implementation:

* NCCF energies come from cumulative-sum differences, which can cancel to tiny negatives in
  FP32; the product is ``clamp_min(0)``-ed before the square root (no NaN);
* F0 is never an ``argmax``: a harmonic-comb log-F0 posterior over 60-600 Hz is matched with a
  bounded Jensen-Shannon divergence plus a CDF (1-D Wasserstein) distance;
* LPC uses a regularised Cholesky solve with an *absolute* ``1e-8 * I`` floor (plus the usual
  relative one), so digital silence never produces a singular system;
* cycle perturbation guards empty voiced masks, refines a lag only at a *strict* local maximum
  and uses a sort-based quantile (``torch.quantile`` crashes on empty / very large inputs).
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
    fp32_region,
    masked_corr,
    pseudo_huber,
    resample_mask,
    safe_stft,
    sorted_quantile,
    wmean,
)

EPS = 1e-10
FS16 = SR // 3
F0_HOP16 = 80        # 5 ms at 16 kHz -> 200 Hz frame rate
F0_WIN16 = 480       # 30 ms
SOURCE_RES = (1920, 2048, 240)   # 48 kHz STFT on the same 200 Hz centred grid


# --------------------------------------------------------------------------------------------------
# Filtering helpers
# --------------------------------------------------------------------------------------------------
def sinc_lowpass(cutoff_hz: float, sr: int, taps: int, like: torch.Tensor) -> torch.Tensor:
    n = torch.arange(taps, dtype=torch.float64) - (taps - 1) / 2
    h = 2 * cutoff_hz / sr * torch.sinc(2 * cutoff_hz / sr * n)
    h = h * torch.hann_window(taps, periodic=False, dtype=torch.float64)
    h = h / h.sum()
    return h.to(device=like.device, dtype=like.dtype)


def fir(x: torch.Tensor, h: torch.Tensor, stride: int = 1) -> torch.Tensor:
    """Zero-phase FIR (odd-length ``h``) with optional decimation ``[B, T] -> [B, ceil(T/stride)]``."""
    pad = (h.numel() - 1) // 2
    mode = "reflect" if x.shape[-1] > pad else "constant"
    xp = F.pad(x[:, None], (pad, pad), mode=mode)[:, 0]
    h = h.to(x.dtype)
    K = h.numel()
    if K <= 64:
        return F.conv1d(xp[:, None], h[None, None], stride=stride)[:, 0]
    # FFT correlation (identical to conv1d; fast for long kernels in FP32 and FP64 on every backend)
    L = xp.shape[-1]
    nfft = 1 << int(math.ceil(math.log2(L + K - 1)))
    y = torch.fft.irfft(torch.fft.rfft(xp, nfft) * torch.fft.rfft(h.flip(0), nfft), nfft)[..., K - 1: L]
    return y[..., ::stride] if stride > 1 else y


def decimate(x: torch.Tensor, factor: int, sr: int = SR, taps: int = 121) -> torch.Tensor:
    return fir(x, sinc_lowpass(0.45 * sr / factor, sr, taps, x), stride=factor)


def highpass(x: torch.Tensor, cutoff_hz: float, sr: int = SR, taps: int = 255) -> torch.Tensor:
    h = -sinc_lowpass(cutoff_hz, sr, taps, x)
    h = h.clone()
    h[(taps - 1) // 2] += 1.0
    return fir(x, h)


def bandpass(x: torch.Tensor, lo_hz: float, hi_hz: float, sr: int = SR, taps: int = 255) -> torch.Tensor:
    h = sinc_lowpass(hi_hz, sr, taps, x) - sinc_lowpass(lo_hz, sr, taps, x)
    return fir(x, h)


def crop_to_min(*ts: torch.Tensor) -> Tuple[torch.Tensor, ...]:
    n = min(t.shape[-1] for t in ts)
    return tuple(t[..., :n] for t in ts)


# --------------------------------------------------------------------------------------------------
# NCCF and log-F0 posterior
# --------------------------------------------------------------------------------------------------
def nccf(x: torch.Tensor, win: int, hop: int, max_lag: int, center: bool = True) -> torch.Tensor:
    """Normalised cross-correlation ``r[b, n, lag]`` between ``x[t:t+win]`` and ``x[t+lag:t+lag+win]``.

    With ``center=True`` frame ``n``'s lag-0 window is centred on sample ``n * hop``.  The energy
    product is clamped at 0 before the square root (cumsum cancellation can make it negative)."""
    if center:
        x = F.pad(x, (win // 2, win - win // 2 + max_lag))
    elif x.shape[-1] < win + max_lag:
        x = F.pad(x, (0, win + max_lag - x.shape[-1]))
    fr = x.unfold(-1, win + max_lag, hop)                           # [B, N, win+max_lag]
    a = fr[..., :win]
    nfft = 1 << int(math.ceil(math.log2(2 * win + max_lag)))
    cc = torch.fft.irfft(torch.conj(torch.fft.rfft(a, nfft)) * torch.fft.rfft(fr, nfft), nfft)[..., : max_lag + 1]
    cs = F.pad(torch.cumsum(fr * fr, -1), (1, 0))
    e0 = (cs[..., win] - cs[..., 0]).clamp_min(0.0)
    el = (cs[..., win: win + max_lag + 1] - cs[..., : max_lag + 1]).clamp_min(0.0)
    return cc / torch.sqrt((e0[..., None] * el).clamp_min(0.0) + EPS)


def f0_grid(fmin: float = 60.0, fmax: float = 600.0, bins_per_octave: int = 32,
            like: Optional[torch.Tensor] = None) -> torch.Tensor:
    n = int(round(math.log2(fmax / fmin) * bins_per_octave)) + 1
    g = fmin * 2.0 ** (torch.arange(n, dtype=torch.float64) / bins_per_octave)
    if like is not None:
        g = g.to(device=like.device, dtype=like.dtype)
    return g


def _interp_lag(r: torch.Tensor, lag: torch.Tensor) -> torch.Tensor:
    """Linear interpolation of ``r[..., L]`` at fractional lags ``lag [G]`` -> ``[..., G]``."""
    L = r.shape[-1]
    lag = lag.clamp(0, L - 1)
    i0 = lag.floor().long().clamp(0, L - 1)
    i1 = (i0 + 1).clamp(max=L - 1)
    w = (lag - i0.to(lag.dtype)).to(r.dtype)
    return r.index_select(-1, i0) * (1 - w) + r.index_select(-1, i1) * w


def log_f0_posterior(x: torch.Tensor, fmin: float = 60.0, fmax: float = 600.0, bins_per_octave: int = 32,
                     beta: float = 25.0, subharmonic_penalty: float = 0.5) -> Dict[str, torch.Tensor]:
    """Differentiable harmonic-comb log-F0 posterior on a 200 Hz centred grid.

    Candidate score ``s(f) = 0.5 (r(L_f) + r(2 L_f)) - lambda * relu(r(L_f / 2))`` where ``r`` is the
    16 kHz NCCF and ``L_f = fs / f``: the comb rewards consistent periodicity at the period and its
    double, the half-lag term suppresses sub-octave candidates.  Returns
      logits/posterior ``[B, N, G]``, grid ``[G]`` (Hz), voicing ``[B, N]``,
      log2f0 ``[B, N]`` (posterior mean), peak ``[B, N]`` (posterior-weighted NCCF)."""
    x = as_fp(x)
    x16 = decimate(x, 3)
    grid = f0_grid(fmin, fmax, bins_per_octave, x16)
    max_lag = int(math.ceil(2 * FS16 / fmin)) + 2
    r = nccf(x16, F0_WIN16, F0_HOP16, max_lag)                     # [B, N, max_lag+1]
    lag = FS16 / grid
    r1 = _interp_lag(r, lag)
    r2 = _interp_lag(r, 2 * lag)
    rh = _interp_lag(r, lag / 2)
    half_ok = (grid * 2 <= fmax).to(r.dtype)                         # only where 2f is itself a candidate
    s = 0.5 * (r1 + r2) - subharmonic_penalty * half_ok * F.relu(rh)
    logits = beta * s
    p = torch.softmax(logits, -1)
    log2g = torch.log2(grid)
    peak = (p * r1).sum(-1)
    return {"logits": logits, "posterior": p, "grid": grid, "log2f0": (p * log2g).sum(-1),
            "voicing": torch.sigmoid((peak - 0.55) / 0.07), "peak": peak}


def f0_track(post: Dict[str, torch.Tensor]) -> FeatureTrack:
    v = post["log2f0"]
    return FeatureTrack(values=2.0 ** v, sample_rate=SR, first_center_s=0.0, hop_s=F0_HOP16 / FS16,
                        left_support_s=F0_WIN16 / 2 / FS16, right_support_s=F0_WIN16 / 2 / FS16,
                        valid_mask=post["voicing"].detach(), units=("Hz",))


def js_divergence(p: torch.Tensor, q: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """Bounded Jensen-Shannon divergence (nats, in ``[0, ln 2]``) along the last axis."""
    m = 0.5 * (p + q)
    lm = torch.log(m + eps)
    return 0.5 * (p * (torch.log(p + eps) - lm)).sum(-1) + 0.5 * (q * (torch.log(q + eps) - lm)).sum(-1)


def cdf_distance(p: torch.Tensor, q: torch.Tensor, bin_width: float, delta: float = 0.01) -> torch.Tensor:
    """Smooth 1-D Wasserstein-1 between two histograms on the same grid (units of ``bin_width``)."""
    d = torch.cumsum(p, -1) - torch.cumsum(q, -1)
    return pseudo_huber(d, delta).sum(-1) * bin_width / delta


def gaussian_log_f0_target(f0: torch.Tensor, grid: torch.Tensor, sigma_oct: float = 1.0 / 60.0) -> torch.Tensor:
    """Plan F0 ``[B, N]`` -> soft target distribution on the log-F0 grid ``[B, N, G]``."""
    d = torch.log2(grid)[None, None] - torch.log2(f0.clamp_min(1.0))[..., None]
    return torch.softmax(-0.5 * (d / sigma_oct) ** 2, -1)


# --------------------------------------------------------------------------------------------------
# Harmonic comb mask, harmonicity, CPP
# --------------------------------------------------------------------------------------------------
def harmonic_comb_weights(freqs: torch.Tensor, f0: torch.Tensor, voicing: torch.Tensor, sharpness: float = 4.0,
                          fmax: Optional[float] = None) -> torch.Tensor:
    """Smooth comb ``H(t, k) in [0, 1]`` -> ``[B, F, N]``, differentiable in ``f0`` and ``voicing``."""
    ratio = freqs[None, :, None] / f0.clamp_min(20.0)[:, None, :]
    H = ((1.0 + torch.cos(2 * math.pi * ratio)) * 0.5) ** sharpness
    H = H * torch.sigmoid((ratio - 0.5) / 0.05)
    if fmax is not None:
        H = H * (freqs <= fmax).to(H.dtype)[None, :, None]
    return H * voicing[:, None, :]


@torch.no_grad()
def harmonic_comb_mask(freqs: torch.Tensor, f0: torch.Tensor, voicing: torch.Tensor, sharpness: float = 4.0,
                       fmax: Optional[float] = None) -> torch.Tensor:
    """Reference-anchored smooth comb ``H(t, k) in [0, 1]`` -> ``[B, F, N]`` (constant)."""
    return harmonic_comb_weights(freqs, f0, voicing, sharpness, fmax)


DEFAULT_HARMONICITY_BANDS = ((60.0, 1000.0), (1000.0, 2000.0), (2000.0, 4000.0), (4000.0, 8000.0), (8000.0, 12000.0))


def subband_harmonicity(P: torch.Tensor, H: torch.Tensor, freqs: torch.Tensor,
                        bands: Sequence[Tuple[float, float]] = DEFAULT_HARMONICITY_BANDS) -> torch.Tensor:
    """``Q_b = sum(H P) / sum(P)`` per band -> ``[B, nb, N]`` (harmonic energy fraction)."""
    out = []
    for lo, hi in bands:
        sel = ((freqs >= lo) & (freqs < hi)).to(P.dtype)[None, :, None]
        out.append((H * P * sel).sum(1) / ((P * sel).sum(1) + EPS))
    return torch.stack(out, 1)


def cepstral_peak_prominence(P: torch.Tensor, sr: int = SR, fmin: float = 60.0, fmax: float = 600.0,
                             tau_db: float = 0.25) -> torch.Tensor:
    """Differentiable CPP (dB) per frame from a power spectrogram ``[B, F, N]`` -> ``[B, N]``.

    Real cepstrum of the dB spectrum; soft (softmax) peak in the 60-600 Hz quefrency range minus
    the least-squares regression line evaluated at the soft peak quefrency."""
    n_fft = 2 * (P.shape[1] - 1)
    L = db(P, -100.0)
    c = torch.fft.irfft(L, n=n_fft, dim=1)                           # [B, Q, N]
    q0, q1 = int(math.floor(sr / fmax)), int(math.ceil(sr / fmin))
    q1 = min(q1, n_fft // 2)
    cq = c[:, q0: q1 + 1]
    q = torch.arange(q0, q1 + 1, device=P.device, dtype=P.dtype)
    qc = q - q.mean()
    slope = (qc[None, :, None] * cq).sum(1) / (qc * qc).sum()
    icpt = cq.mean(1)
    w = torch.softmax(cq / tau_db, 1)
    peak = (w * cq).sum(1)
    qpk = (w * qc[None, :, None]).sum(1)
    return peak - (icpt + slope * qpk)


def frame_energy_db(P: torch.Tensor) -> torch.Tensor:
    n_fft = 2 * (P.shape[1] - 1)
    return db(P.sum(1) / (n_fft * n_fft / 4.0), -110.0)


def cpp_effort_coupling(cpp: torch.Tensor, logE: torch.Tensor, w: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Correlation between CPP velocity and effort (log-energy) velocity over voiced frames -> ``[B]``."""
    dc = cpp[:, 1:] - cpp[:, :-1]
    de = logE[:, 1:] - logE[:, :-1]
    ww = None if w is None else w[:, 1:] * w[:, :-1]
    return masked_corr(dc, de, ww, eps=1e-4)


# --------------------------------------------------------------------------------------------------
# Regularised LPC and residual kurtosis
# --------------------------------------------------------------------------------------------------
def _cholesky_solve_spd(R: torch.Tensor, rhs: torch.Tensor) -> torch.Tensor:
    """Solve SPD systems with cholesky_ex + triangular solves; a failed factorisation gets a large
    diagonal boost (no host sync).  Falls back to CPU for backends without the kernels."""
    try:
        Lc, info = torch.linalg.cholesky_ex(R)
        n = R.shape[-1]
        eye = torch.eye(n, device=R.device, dtype=R.dtype)
        boost = (info > 0).to(R.dtype)[..., None, None] * (1e-3 * R.diagonal(dim1=-2, dim2=-1).mean(-1)[..., None, None] + 1e-6)
        Lc, _ = torch.linalg.cholesky_ex(R + boost * eye)
        z = torch.linalg.solve_triangular(Lc, rhs, upper=False)
        return torch.linalg.solve_triangular(Lc.transpose(-1, -2), z, upper=True)
    except (NotImplementedError, RuntimeError):
        if R.device.type == "cpu":
            raise
        return _cholesky_solve_spd(R.cpu(), rhs.cpu()).to(R.device)


def regularized_lpc(frames: torch.Tensor, order: int, rel_floor: float = 1e-6, abs_floor: float = 1e-8
                    ) -> Tuple[torch.Tensor, torch.Tensor]:
    """Autocorrelation LPC of windowed frames ``[..., W]`` -> ``(a [..., order], ac [..., order+1])``.

    ``R + (rel_floor * r0 + abs_floor) I``: the absolute floor keeps digital silence solvable."""
    W = frames.shape[-1]
    nfft = 1 << int(math.ceil(math.log2(2 * W)))
    X = torch.fft.rfft(frames, nfft)
    ac = torch.fft.irfft(complex_power(X), nfft)[..., : order + 1]
    idx = (torch.arange(order, device=frames.device)[:, None] - torch.arange(order, device=frames.device)[None, :]).abs()
    eye = torch.eye(order, device=frames.device, dtype=frames.dtype)
    R = ac[..., idx] + (rel_floor * ac[..., :1, None].clamp_min(0.0) + abs_floor) * eye
    a = _cholesky_solve_spd(R, ac[..., 1: order + 1, None])[..., 0]
    return a, ac


def lp_residual_frames(x: torch.Tensor, order: int = 18, win: int = 960, hop: int = 240) -> torch.Tensor:
    """Centered 15 ms frames of the regularized LPC residual on a 16 kHz copy -> ``[B, N, win//2]``."""
    x16 = decimate(as_fp(x), 3)
    pe = torch.cat([x16[:, :1], x16[:, 1:] - 0.97 * x16[:, :-1]], -1)
    pe = F.pad(pe, (win // 2, win - win // 2))
    fr = pe.unfold(-1, win, hop)                                      # [B, N, win]
    w = torch.hann_window(win, periodic=False, dtype=torch.float64).to(device=x.device, dtype=fr.dtype)
    a, _ = regularized_lpc(fr * w, order)
    taps = fr.unfold(-1, order + 1, 1)                                # [B, N, win-order, order+1]
    coef = torch.cat([-a.flip(-1), torch.ones_like(a[..., :1])], -1)
    res = (taps * coef[..., None, :]).sum(-1)[..., win // 4: -(win // 4)]
    return res - res.mean(-1, keepdim=True)


def lp_residual_kurtosis(x: torch.Tensor, order: int = 18, win: int = 960, hop: int = 240) -> torch.Tensor:
    """Per-frame kurtosis of the LP residual on a 16 kHz copy, ``[B, N]`` on a centred 15 ms grid.
    Peaky glottal excitation -> high; Gaussian -> 3; digital silence -> 0 (finite)."""
    res = lp_residual_frames(x, order=order, win=win, hop=hop)
    m2 = (res * res).mean(-1)
    m4 = (res ** 4).mean(-1)
    return m4 / (m2 + 1e-10) ** 2


def lp_residual_spectral_flatness(res: torch.Tensor) -> torch.Tensor:
    """Differentiable Wiener entropy (spectral flatness) of LP-residual frames ``[B, N, L]`` -> ``[B, N]``."""
    L = res.shape[-1]
    nfft = 1 << int(math.ceil(math.log2(max(L, 16))))
    P = complex_power(torch.fft.rfft(res, nfft))
    tiny = 1e-10
    geo = torch.exp(torch.log(P + tiny).mean(-1))
    ari = P.mean(-1) + tiny
    return (geo / ari).clamp(0.0, 1.0)


def lp_residual_analytic_phase_var(res: torch.Tensor) -> torch.Tensor:
    """Differentiable circular instantaneous-phase variance of the Hilbert analytic LP residual -> ``[B, N]``.

    Uses FFT Hilbert transform + stabilised unit phasors ``U = z / sqrt(|z|^2 + eps^2)`` and
    returns ``1 - |mean(U_t conj(U_{t-1}))|`` in ``[0, 1]`` (wrap-free, finite on silence, MPS-safe).
    """
    L = res.shape[-1]
    nfft = 1 << int(math.ceil(math.log2(max(L, 16))))
    R = torch.fft.rfft(res, nfft)
    # Build full complex FFT spectrum with negative frequencies zeroed (Hilbert analytic signal)
    n_pos = R.shape[-1]
    full = torch.zeros(*res.shape[:-1], nfft, dtype=R.dtype, device=res.device)
    full[..., 0] = R[..., 0]
    if nfft % 2 == 0:
        full[..., 1 : n_pos - 1] = 2.0 * R[..., 1 : n_pos - 1]
        full[..., n_pos - 1] = R[..., n_pos - 1]
    else:
        full[..., 1:n_pos] = 2.0 * R[..., 1:n_pos]
    z = torch.fft.ifft(full, nfft)[..., :L]
    re, im = z.real, z.imag
    eps2 = 1e-6 * (re * re + im * im).mean(-1, keepdim=True) + 1e-12
    mag = torch.sqrt(re * re + im * im + eps2)
    ur, ui = re / mag, im / mag
    qr = ur[..., 1:] * ur[..., :-1] + ui[..., 1:] * ui[..., :-1]
    qi = ui[..., 1:] * ur[..., :-1] - ur[..., 1:] * ui[..., :-1]
    mr, mi = qr.mean(-1), qi.mean(-1)
    return (1.0 - torch.sqrt(mr * mr + mi * mi + 1e-12)).clamp(0.0, 1.0)


def lp_residual_glottal_asymmetry(res: torch.Tensor) -> torch.Tensor:
    """Differentiable glottal exit-flow / cycle-peak asymmetry of LP residual ``[B, N, L]`` -> ``[B, N, 2]``."""
    m2 = (res * res).mean(-1)
    m3 = (res ** 3).mean(-1)
    skew = (m3 / (m2 + 1e-8).pow(1.5)).clamp(-10.0, 10.0)
    pos_pk = F.softplus(res, beta=20.0).amax(-1)
    neg_pk = F.softplus(-res, beta=20.0).amax(-1)
    asym = (pos_pk - neg_pk) / (pos_pk + neg_pk + 1e-5)
    return torch.stack([skew, asym], -1)


# --------------------------------------------------------------------------------------------------
# Pitch-synchronous cycle perturbation
# --------------------------------------------------------------------------------------------------
_CYCLE_KEYS = ("jitter_med_pct", "jitter_p90_pct", "jitter_tail", "jitter_lag1", "shimmer_med_pct", "shimmer_p90_pct")


def cycle_perturbation(x: torch.Tensor, f0: torch.Tensor, voicing: torch.Tensor, hop_s: float = 0.005,
                       t0_s: float = 0.0, min_cycles: int = 16, sr: int = SR) -> Dict[str, torch.Tensor]:
    """Cycle-level period / amplitude perturbation for ONE utterance (``x [T]``, ``f0/voicing [N]``).

    Cycle marks integrate the (detached) F0 track; each cycle's period is re-estimated from the
    waveform by cross-correlation with the next cycle plus parabolic refinement -- applied only at a
    strict local maximum.  Slow intonation is removed with a 5-point Savitzky-Golay residual.
    Empty or short voiced runs return graph-connected zeros (``n_cycles = 0``)."""
    assert x.dim() == 1
    x = as_fp(x)
    zero = x.sum() * 0.0
    empty = {k: zero for k in _CYCLE_KEYS} | {"n_cycles": zero.detach()}
    if f0.numel() == 0 or x.numel() < 64:
        return empty
    y = fir(x[None], sinc_lowpass(3000.0, sr, 255, x))[0]
    with torch.no_grad():
        f0d = f0.detach().to(x.dtype).clamp(60.0, 600.0)
        vd = voicing.detach() > 0.5
        ts = torch.arange(x.numel(), device=x.device, dtype=x.dtype) / sr
        idx = ((ts - t0_s) / hop_s).round().clamp(0, f0d.numel() - 1).long()
        f_s, v_s = f0d[idx], vd[idx]
        ph = torch.cumsum(f_s / sr, 0)
        mark = torch.nonzero((ph[1:].floor() > ph[:-1].floor()) & v_s[1:]).squeeze(-1) + 1
        if mark.numel() < min_cycles:
            return empty
        per0 = sr / f_s[mark]
        wc = int(per0.median().round())
        lmax = int(per0.max() * 1.25) + 3
        keep = mark + wc + lmax + 2 < x.numel()
        mark, per0 = mark[keep], per0[keep]
        if mark.numel() < min_cycles:
            return empty
    seg = y[mark[:, None] + torch.arange(wc + lmax, device=x.device)[None]]
    ref = seg[:, :wc]
    nfft = 1 << int(math.ceil(math.log2(2 * wc + lmax)))
    cc = torch.fft.irfft(torch.conj(torch.fft.rfft(ref, nfft)) * torch.fft.rfft(seg, nfft), nfft)[:, :lmax]
    cs = F.pad(torch.cumsum(seg * seg, -1), (1, 0))
    den = ((cs[:, wc] - cs[:, 0])[:, None].clamp_min(0.0) * (cs[:, wc: wc + lmax] - cs[:, :lmax]).clamp_min(0.0))
    c = cc / torch.sqrt(den.clamp_min(0.0) + EPS)
    lags = torch.arange(lmax, device=x.device, dtype=x.dtype)
    with torch.no_grad():
        ok = (lags[None] >= 0.8 * per0[:, None]) & (lags[None] <= 1.25 * per0[:, None])
        k = torch.where(ok, c, torch.full_like(c, -2.0)).argmax(-1).clamp(1, lmax - 2)
    a, b, d = (c.gather(1, (k + o)[:, None])[:, 0] for o in (-1, 0, 1))
    curv = a - 2 * b + d
    with torch.no_grad():
        strict = (b > a) & (b > d) & (curv < -1e-6)
    safe_curv = torch.where(strict, curv, -torch.ones_like(curv))
    delta = torch.where(strict, 0.5 * (a - d) / safe_curv, torch.zeros_like(curv)).clamp(-0.5, 0.5)
    period = k.to(x.dtype) + delta
    xs = x[mark[:, None] + torch.arange(wc, device=x.device)[None]]
    amp = torch.sqrt((xs * xs).mean(-1) + EPS)
    with torch.no_grad():
        gap = (mark[1:] - mark[:-1]).to(x.dtype)
        contig = gap < 1.6 * per0[:-1]
        good = (contig[:-3] & contig[1:-2] & contig[2:-1] & contig[3:] & (b[2:-2] > 0.5)
                & strict[2:-2] & (amp[2:-2] > 1e-5))
    if int(good.sum()) < 4:
        return empty
    kern = torch.tensor([3.0, -12.0, 18.0, -12.0, 3.0], device=x.device, dtype=x.dtype) / 35.0

    def resid(v: torch.Tensor) -> torch.Tensor:
        return (F.conv1d(v[None, None], kern[None, None])[0, 0] / v[2:-2].clamp_min(1e-6))[good]

    rt, ra = resid(period), resid(amp)
    at = torch.sqrt(rt * rt + 1e-12)
    aa = torch.sqrt(ra * ra + 1e-12)
    qt = sorted_quantile(at, [0.5, 0.9])
    qa = sorted_quantile(aa, [0.5, 0.9])
    r0 = rt - rt.mean()
    lag1 = (r0[1:] * r0[:-1]).sum() / ((r0 * r0).sum() + 1e-12)
    return {"jitter_med_pct": 100 * qt[0], "jitter_p90_pct": 100 * qt[1],
            "jitter_tail": torch.log(qt[1] / qt[0].clamp_min(1e-7)), "jitter_lag1": lag1,
            "shimmer_med_pct": 100 * qa[0], "shimmer_p90_pct": 100 * qa[1],
            "n_cycles": torch.tensor(float(rt.numel()), device=x.device, dtype=x.dtype)}


# --------------------------------------------------------------------------------------------------
# F1 loss
# --------------------------------------------------------------------------------------------------
class GlottalSourceLoss(nn.Module):
    """F1 paired source loss (Route A: sample/event aligned).

    Terms (all reference-voicing weighted, all exactly zero with zero gradient at ``y_hat == y``):
      posterior : bounded JS + CDF distance between log-F0 posteriors
      harmonic  : subband harmonicity ``Q_b`` under the reference comb mask
      plan      : waveform-to-plan F0 / voicing realisation consistency (when a plan is given;
                  not zero at identity unless the reference realises the plan)
      cpp       : CPP level + CPP x effort velocity coupling
      kurtosis  : LP-residual kurtosis (log)
      cycle     : jitter / shimmer statistics (per utterance, optional)
    """

    family = "F1"

    def __init__(self, weights: Optional[Dict[str, float]] = None, use_cycle: bool = True,
                 mvf_hz: float = 12000.0, cycle_w1_blend: float = 0.0, cycle_bank_size: int = 64) -> None:
        super().__init__()
        self.w = {
            "posterior": 1.0, "harmonic": 1.0, "plan": 0.5, "cpp": 0.5, "kurtosis": 0.25, "cycle": 0.25,
            "lpc_flatness": 0.0, "lpc_phase_var": 0.0, "glottal_asym": 0.0,
        }
        if weights:
            self.w.update(weights)
        self.use_cycle = bool(use_cycle)
        self.mvf_hz = float(mvf_hz)
        self.cycle_w1_blend = float(cycle_w1_blend)
        self.cycle_bank_size = int(cycle_bank_size)
        self.register_buffer("_cyc_bank_h", torch.zeros(0, 5))
        self.register_buffer("_cyc_bank_r", torch.zeros(0, 5))

    def forward(self, y_hat: torch.Tensor, y: torch.Tensor, f0_ref: Optional[torch.Tensor] = None,
                voicing_ref: Optional[torch.Tensor] = None, plan_f0: Optional[torch.Tensor] = None,
                plan_voicing: Optional[torch.Tensor] = None, cache=None) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        yh, yr = as_fp(y_hat), as_fp(y).detach()
        n = min(yh.shape[-1], yr.shape[-1])
        yh, yr = yh[..., :n], yr[..., :n]
        aux: Dict[str, torch.Tensor] = {}
        with fp32_region(yh.device.type):
            ph = log_f0_posterior(yh)
            with torch.no_grad():
                pr = log_f0_posterior(yr)
            v_ref = (pr["voicing"] if voicing_ref is None else resample_mask(voicing_ref, pr["voicing"].shape[-1], yh)).detach()
            f0r = (2.0 ** pr["log2f0"] if f0_ref is None else resample_mask(f0_ref, pr["voicing"].shape[-1], yh)).detach()
            bw = 1.0 / 32.0
            d_post = js_divergence(ph["posterior"], pr["posterior"]) / math.log(2.0) + cdf_distance(ph["posterior"], pr["posterior"], bw)
            l_post = wmean(d_post, v_ref).mean()
            aux["posterior"] = l_post.detach()
            total = self.w["posterior"] * l_post

            if cache is not None:
                Ph, Pr = cache.power(yh, SOURCE_RES), cache.power(yr, SOURCE_RES).detach()
            else:
                Ph = complex_power(safe_stft(yh, SOURCE_RES[1], SOURCE_RES[2], SOURCE_RES[0]))
                Pr = complex_power(safe_stft(yr, SOURCE_RES[1], SOURCE_RES[2], SOURCE_RES[0]))
            freqs = fft_freqs(SOURCE_RES[1], SR, Ph)
            N = min(Ph.shape[-1], v_ref.shape[-1])
            Ph, Pr, vN, fN = Ph[..., :N], Pr[..., :N], v_ref[..., :N], f0r[..., :N]
            H = harmonic_comb_mask(freqs, fN, vN, fmax=self.mvf_hz)
            Qh, Qr = subband_harmonicity(Ph, H, freqs), subband_harmonicity(Pr, H, freqs)
            l_harm = wmean(pseudo_huber((Qh - Qr) / 0.1, 1.0).mean(1), vN).mean()
            aux["harmonic"] = l_harm.detach()
            total = total + self.w["harmonic"] * l_harm

            if plan_f0 is not None:
                Np = ph["posterior"].shape[1]
                pf = resample_mask(plan_f0, Np, yh).detach()
                pv = (resample_mask(plan_voicing, Np, yh) if plan_voicing is not None else (pf > 0).to(yh.dtype)).detach()
                tgt = gaussian_log_f0_target(pf.clamp_min(30.0), ph["grid"])
                d_plan = js_divergence(ph["posterior"], tgt) / math.log(2.0) + cdf_distance(ph["posterior"], tgt, bw)
                l_plan = wmean(d_plan, pv).mean() + pseudo_huber(ph["voicing"] - pv, 0.1).mean() / 0.1
                aux["plan"] = l_plan.detach()
                total = total + self.w["plan"] * l_plan

            ch, cr = cepstral_peak_prominence(Ph), cepstral_peak_prominence(Pr)
            eh, er = frame_energy_db(Ph), frame_energy_db(Pr)
            l_cpp = wmean(pseudo_huber((ch - cr) / 2.0, 1.0), vN).mean()
            kh, kr = cpp_effort_coupling(ch, eh, vN), cpp_effort_coupling(cr, er, vN)
            l_cpp = l_cpp + pseudo_huber((kh - kr) / 0.2, 1.0).mean()
            aux["cpp"] = l_cpp.detach()
            total = total + self.w["cpp"] * l_cpp

            res_h, res_r = lp_residual_frames(yh), lp_residual_frames(yr)
            vk = resample_mask(v_ref, res_h.shape[1], res_h)
            kuh = (res_h ** 4).mean(-1) / ((res_h * res_h).mean(-1) + 1e-10) ** 2
            kur = (res_r ** 4).mean(-1) / ((res_r * res_r).mean(-1) + 1e-10) ** 2
            l_kurt = wmean(pseudo_huber(torch.log1p(kuh) - torch.log1p(kur), 0.1), vk).mean() / 0.1
            aux["kurtosis"] = l_kurt.detach()
            if self.w["kurtosis"] != 0.0:
                total = total + self.w["kurtosis"] * l_kurt

            if self.w["lpc_flatness"] != 0.0 or self.w["lpc_phase_var"] != 0.0 or self.w["glottal_asym"] != 0.0:
                fl_h, fl_r = lp_residual_spectral_flatness(res_h), lp_residual_spectral_flatness(res_r).detach()
                l_flat = wmean(pseudo_huber(fl_h - fl_r, 0.05), vk).mean() / 0.05
                aux["lpc_flatness"] = l_flat.detach()
                if self.w["lpc_flatness"] != 0.0:
                    total = total + self.w["lpc_flatness"] * l_flat

                pv_h, pv_r = lp_residual_analytic_phase_var(res_h), lp_residual_analytic_phase_var(res_r).detach()
                l_pv = wmean(pseudo_huber(pv_h - pv_r, 0.05), vk).mean() / 0.05
                aux["lpc_phase_var"] = l_pv.detach()
                if self.w["lpc_phase_var"] != 0.0:
                    total = total + self.w["lpc_phase_var"] * l_pv

                ga_h, ga_r = lp_residual_glottal_asymmetry(res_h), lp_residual_glottal_asymmetry(res_r).detach()
                l_ga = wmean(pseudo_huber(ga_h - ga_r, 0.25).mean(-1), vk).mean() / 0.25
                aux["glottal_asym"] = l_ga.detach()
                if self.w["glottal_asym"] != 0.0:
                    total = total + self.w["glottal_asym"] * l_ga

            if self.use_cycle:
                l_cyc_pair = yh.sum() * 0.0
                cyc_vecs_h, cyc_vecs_r = [], []
                for b in range(yh.shape[0]):
                    sh = cycle_perturbation(yh[b], fN[b], vN[b])
                    sr_ = cycle_perturbation(yr[b], fN[b], vN[b])
                    if float(sh["n_cycles"]) == 0.0 or float(sr_["n_cycles"]) == 0.0:
                        continue
                    vh_b = torch.stack([
                        torch.log(sh["jitter_med_pct"] + 1e-3),
                        torch.log(sh["jitter_p90_pct"] + 1e-3),
                        torch.log(sh["shimmer_med_pct"] + 1e-3),
                        torch.log(sh["shimmer_p90_pct"] + 1e-3),
                        sh["jitter_lag1"],
                    ])
                    vr_b = torch.stack([
                        torch.log(sr_["jitter_med_pct"].detach() + 1e-3),
                        torch.log(sr_["jitter_p90_pct"].detach() + 1e-3),
                        torch.log(sr_["shimmer_med_pct"].detach() + 1e-3),
                        torch.log(sr_["shimmer_p90_pct"].detach() + 1e-3),
                        sr_["jitter_lag1"].detach(),
                    ])
                    cyc_vecs_h.append(vh_b)
                    cyc_vecs_r.append(vr_b)
                    l_cyc_pair = l_cyc_pair + pseudo_huber(vh_b - vr_b, 0.1).sum() / 0.1
                l_cyc_pair = l_cyc_pair / yh.shape[0]
                l_cyc = l_cyc_pair
                if self.cycle_w1_blend > 0.0 and cyc_vecs_h:
                    ch_mat = torch.stack(cyc_vecs_h, 0)
                    cr_mat = torch.stack(cyc_vecs_r, 0)
                    pool_h = torch.cat([ch_mat, self._cyc_bank_h.to(ch_mat)], 0) if self._cyc_bank_h.shape[0] > 0 else ch_mat
                    pool_r = torch.cat([cr_mat, self._cyc_bank_r.to(cr_mat)], 0) if self._cyc_bank_r.shape[0] > 0 else cr_mat
                    m_len = min(pool_h.shape[0], pool_r.shape[0])
                    if m_len >= 2:
                        sh_s = torch.sort(pool_h[:m_len], dim=0).values
                        sr_s = torch.sort(pool_r[:m_len], dim=0).values
                        l_w1 = (sh_s - sr_s).abs().mean() * 5.0
                        eta = min(max(self.cycle_w1_blend, 0.0), 1.0)
                        l_cyc = (1.0 - eta) * l_cyc_pair + eta * l_w1
                        aux["cycle_w1"] = l_w1.detach()
                    if self.cycle_bank_size > 0:
                        with torch.no_grad():
                            self._cyc_bank_h = torch.cat([self._cyc_bank_h.to(ch_mat), ch_mat.detach()], 0)[-self.cycle_bank_size:]
                            self._cyc_bank_r = torch.cat([self._cyc_bank_r.to(cr_mat), cr_mat.detach()], 0)[-self.cycle_bank_size:]
                aux["cycle"] = l_cyc.detach()
                total = total + self.w["cycle"] * l_cyc
        return total, aux


__all__ = [
    "sinc_lowpass", "fir", "decimate", "highpass", "bandpass", "nccf", "f0_grid", "log_f0_posterior", "f0_track",
    "js_divergence", "cdf_distance", "gaussian_log_f0_target", "harmonic_comb_mask", "subband_harmonicity",
    "harmonic_comb_weights", "cepstral_peak_prominence", "frame_energy_db", "cpp_effort_coupling", "regularized_lpc",
    "lp_residual_frames", "lp_residual_kurtosis", "lp_residual_spectral_flatness", "lp_residual_analytic_phase_var",
    "lp_residual_glottal_asymmetry", "cycle_perturbation", "GlottalSourceLoss", "DEFAULT_HARMONICITY_BANDS",
]
