"""F3 per-event consonant transport and F7 breath / respiratory state (`hvo6/events.py`).

Fixes relative to the v6 reference implementation:

* ``detect_onsets`` is fully vectorised (``unfold`` medians, ``max_pool1d`` refractory gate):
  no Python loop over milliseconds and no host synchronisation; events come back as padded
  ``[B, E]`` positions plus a validity mask;
* consonant transport is a smooth 1-D Wasserstein-1 *per event* window (2 ms smoothing), never a
  single whole-crop transport that lets one event pay for another;
* the event log-energy guard is a non-negative pseudo-Huber (it cannot reward an energy deficit);
* respiratory states are mutually exclusive soft masks (priority product), quiet-event losses
  are level-normalised so -50 dBFS events are learned, and breath diversity is a batch term.
"""
from __future__ import annotations

import math
from typing import Dict, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .auditory import erb_filterbank, band_power, fft_freqs
from .contracts import (
    SR,
    as_fp,
    complex_power,
    db,
    deadzone_huber,
    fp32_region,
    masked_corr,
    one_sided_huber,
    pseudo_huber,
    resample_mask,
    safe_stft,
    smooth_abs,
    wmean,
)
from .source import fir, highpass, log_f0_posterior, sinc_lowpass

MS = SR // 1000           # 48 samples
ENV_FRAME = 12            # 0.25 ms envelope frames
RESP_RES = (1920, 2048, 480)


def fast_envelope_db(x: torch.Tensor, cutoff_hz: float = 1500.0, win: int = 12, lowpass: bool = False) -> torch.Tensor:
    """0.25 ms power envelope (dB) of the band above (or below, ``lowpass=True``) ``cutoff_hz``,
    at the sample rate ``[B, T]``."""
    taps = 511 if cutoff_hz < 1000 else 255
    y = fir(x, sinc_lowpass(cutoff_hz, SR, taps, x)) if lowpass else highpass(x, cutoff_hz, SR, taps)
    e = F.avg_pool1d(F.pad((y * y)[:, None], (win // 2, win - 1 - win // 2), mode="replicate"), win, stride=1)[:, 0]
    return db(e, -140.0)


# --------------------------------------------------------------------------------------------------
# Onsets (vectorised, sync-free)
# --------------------------------------------------------------------------------------------------
@torch.no_grad()
def detect_onsets(ref: torch.Tensor, closure_db: float = -58.0, jump_db: float = 30.0, refractory_ms: int = 100,
                  max_events: int = 16) -> Dict[str, torch.Tensor]:
    """Stop releases in the reference ``[B, T]``: a >= 40 ms quiet closure followed by a >= 30 dB rise
    of the > 1.5 kHz envelope.

    Returns ``mask [B, M]`` (1 ms frames), ``positions [B, E]`` (samples, earliest first, padded with
    0) and ``valid [B, E]``.  No Python loop over time and no host sync.  The refractory rule keeps
    an onset only if no other candidate fired in the preceding ``refractory_ms``."""
    ref = as_fp(ref)
    if ref.dim() == 1:
        ref = ref[None]
    L = fast_envelope_db(ref)
    M = L.shape[-1] // MS
    B = ref.shape[0]
    if M < 110:
        z = torch.zeros(B, max(M, 0), dtype=torch.bool, device=ref.device)
        return {"mask": z, "positions": torch.zeros(B, max_events, dtype=torch.long, device=ref.device),
                "valid": torch.zeros(B, max_events, dtype=torch.bool, device=ref.device)}
    L1 = 10 * torch.log10(F.avg_pool1d((10 ** (L[:, : M * MS] / 10))[:, None], MS, stride=MS)[:, 0].clamp_min(1e-14))
    U = L1.unfold(-1, 40, 1)                                           # U[j] = L1[j : j+40]
    med = U.median(-1).values
    mx = U.amax(-1)
    big = 1e3
    med_i = F.pad(med, (45, 0), value=big)[:, :M]                      # closure window [i-45, i-5)
    mx_i = F.pad(mx, (45, 0), value=big)[:, :M]
    fut = F.pad(L1.unfold(-1, 6, 1).amax(-1), (0, 5), value=-big)[:, :M]
    prev = F.pad(L1, (1, 0), value=big)[:, :M]
    i = torch.arange(M, device=ref.device)[None]
    cond = ((i >= 60) & (i < M - 40) & (med_i < closure_db) & (mx_i < med_i + 8) & (fut > med_i + jump_db)
            & (prev < med_i + 12) & (L1 >= med_i + 12))
    R = int(refractory_ms)
    before = F.max_pool1d(F.pad(cond.to(L1.dtype)[:, None], (R, 0)), R, stride=1)[:, 0, :M] > 0
    mask = cond & ~before
    score = mask.to(L1.dtype) * (M - i).to(L1.dtype)
    k = min(max_events, M)
    top = torch.topk(score, k, dim=-1)
    valid = top.values > 0
    idx = torch.where(valid, top.indices, torch.zeros_like(top.indices))
    order = torch.argsort(torch.where(valid, idx, torch.full_like(idx, M + 1)), dim=-1)
    idx, valid = idx.gather(-1, order), valid.gather(-1, order)
    if k < max_events:
        idx = F.pad(idx, (0, max_events - k))
        valid = F.pad(valid, (0, max_events - k))
    return {"mask": mask, "positions": idx * MS, "valid": valid}


def _gather_windows(env: torch.Tensor, pos_frames: torch.Tensor, pre: int, post: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """``env [B, M]``, ``pos [B, E]`` -> windows ``[B, E, pre+post]`` and in-range mask."""
    off = torch.arange(-pre, post, device=env.device)
    idx = pos_frames[..., None] + off
    inside = (idx >= 0) & (idx < env.shape[-1])
    w = env.gather(1, idx.clamp(0, env.shape[-1] - 1).flatten(1)).view(*idx.shape)
    return w, inside


def _smooth_rows(v: torch.Tensor, k: int) -> torch.Tensor:
    h = torch.hann_window(k + 2, periodic=False, dtype=torch.float64)[1:-1]
    h = (h / h.sum()).to(device=v.device, dtype=v.dtype)
    shp = v.shape
    out = F.conv1d(F.pad(v.reshape(-1, 1, shp[-1]), (k // 2, k - 1 - k // 2), mode="replicate"), h[None, None])
    return out.view(shp)


class PerEventConsonantTransportLoss(nn.Module):
    """F3: per-event smooth 1-D W1 transport of the release energy (Route A, event aligned).

    For every reference event (stop release) a ``[-pre_ms, +post_ms]`` window of the 0.25 ms
    envelope is smoothed with a 2 ms Hann kernel, normalised to a mass distribution over time and
    compared through its CDF (W1 in ms) -- separately for the high band (> 1.5 kHz, burst) and the
    low band (< 800 Hz, voicing).  Plus a non-negative pseudo-Huber event log-energy guard and the
    release-to-voicing lag (low-band minus high-band centroid time)."""

    family = "F3"

    def __init__(self, pre_ms: float = 20.0, post_ms: float = 40.0, smooth_ms: float = 2.0, max_events: int = 16,
                 w_transport: float = 1.0, w_energy: float = 0.5, w_lag: float = 0.5, w_microjerk: float = 0.0) -> None:
        super().__init__()
        fpm = MS // ENV_FRAME
        self.pre, self.post = int(pre_ms * fpm), int(post_ms * fpm)
        self.k = max(3, int(smooth_ms * fpm))
        self.max_events = int(max_events)
        self.w = (float(w_transport), float(w_energy), float(w_lag), float(w_microjerk))
        self.frame_ms = ENV_FRAME / MS

    def _env(self, x: torch.Tensor, cutoff: float, low: bool) -> torch.Tensor:
        taps = 511 if low else 255
        y = fir(x, sinc_lowpass(cutoff, SR, taps, x)) if low else highpass(x, cutoff, SR, taps)
        M = y.shape[-1] // ENV_FRAME
        return F.avg_pool1d((y[:, : M * ENV_FRAME] ** 2)[:, None], ENV_FRAME, stride=ENV_FRAME)[:, 0]

    def forward(self, y_hat: torch.Tensor, y: torch.Tensor, positions: Optional[torch.Tensor] = None,
                valid: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        yh, yr = as_fp(y_hat), as_fp(y).detach()
        n = min(yh.shape[-1], yr.shape[-1])
        yh, yr = yh[..., :n], yr[..., :n]
        with fp32_region(yh.device.type):
            if positions is None:
                on = detect_onsets(yr, max_events=self.max_events)
                positions, valid = on["positions"], on["valid"]
            if valid is None:
                valid = torch.ones_like(positions, dtype=torch.bool)
            pos_f = (positions // ENV_FRAME).long()
            vmask = valid.to(yh.dtype)
            total_t = yh.sum() * 0.0
            total_e = yh.sum() * 0.0
            l_jerk = yh.sum() * 0.0
            cents = {}
            for name, cut, low in (("high", 1500.0, False), ("low", 800.0, True)):
                eh, er = self._env(yh, cut, low), self._env(yr, cut, low)
                wh, inside = _gather_windows(eh, pos_f, self.pre, self.post)
                wr, _ = _gather_windows(er, pos_f, self.pre, self.post)
                ins = inside.to(yh.dtype)
                mh, mr = _smooth_rows(wh * ins, self.k), _smooth_rows(wr * ins, self.k)
                Sh, Sr = mh.sum(-1), mr.sum(-1)
                tiny = 1e-14
                ph = (mh + tiny) / (Sh[..., None] + tiny * mh.shape[-1])
                pr = (mr + tiny) / (Sr[..., None] + tiny * mr.shape[-1])
                w1 = smooth_abs(torch.cumsum(ph, -1) - torch.cumsum(pr, -1), 1e-4).sum(-1) * self.frame_ms
                total_t = total_t + (w1 * vmask).sum() / vmask.sum().clamp_min(1.0)
                guard = pseudo_huber(db(Sh, -140.0) - db(Sr, -140.0), 1.0)
                total_e = total_e + (guard * vmask).sum() / vmask.sum().clamp_min(1.0)
                t = torch.arange(ph.shape[-1], device=yh.device, dtype=yh.dtype) * self.frame_ms
                cents[name] = ((ph * t).sum(-1), (pr * t).sum(-1))
                # Plosive VOT 3rd-order log-energy micro-jerk inside closure-preceded release windows (auth_spec §3.4)
                if name == "high" and self.w[3] != 0.0 and wh.shape[-1] >= 8:
                    lh_w = db(mh, -140.0)
                    lr_w = db(mr, -140.0)
                    d3h = lh_w[..., 3:] - 3.0 * lh_w[..., 2:-1] + 3.0 * lh_w[..., 1:-2] - lh_w[..., :-3]
                    d3r = lr_w[..., 3:] - 3.0 * lr_w[..., 2:-1] + 3.0 * lr_w[..., 1:-2] - lr_w[..., :-3]
                    ins3 = ins[..., 3:] * ins[..., :-3]
                    j_ev = (pseudo_huber((d3h - d3r) / 5.0, 1.0) * ins3).sum(-1) / ins3.sum(-1).clamp_min(1.0)
                    l_jerk = (j_ev * vmask).sum() / vmask.sum().clamp_min(1.0)
            lag_h = cents["low"][0] - cents["high"][0]
            lag_r = cents["low"][1] - cents["high"][1]
            l_lag = (pseudo_huber(lag_h - lag_r, 1.0) * vmask).sum() / vmask.sum().clamp_min(1.0)
            loss = self.w[0] * total_t + self.w[1] * total_e + self.w[2] * l_lag + self.w[3] * l_jerk
        return loss, {"transport_ms": total_t.detach(), "energy": total_e.detach(), "lag": l_lag.detach(),
                      "vot_microjerk": l_jerk.detach(), "valid_events": vmask.sum().detach()}


def onset_slope_loss(y_hat: torch.Tensor, y: torch.Tensor, cutoffs: Sequence[float] = (300.0, 1500.0, 4000.0, 8000.0),
                     deltas_ms: Sequence[float] = (0.5, 2.0), pre_echo_weight: float = 2.0) -> torch.Tensor:
    """Paired transient loss: match the slope of the fast log envelope where the reference attacks
    (weighted by attack strength and loudness) and penalise energy arriving before a reference
    attack (pre-echo, one-sided).  Pseudo-Huber everywhere (zero gradient at identity)."""
    yh, yr = as_fp(y_hat), as_fp(y).detach()
    n = min(yh.shape[-1], yr.shape[-1])
    yh, yr = yh[..., :n], yr[..., :n]
    total = yh.sum() * 0.0
    with fp32_region(yh.device.type):
        for fc in cutoffs:
            Lh, Lr = fast_envelope_db(yh, fc), fast_envelope_db(yr, fc)
            for dms in deltas_ms:
                dlt = max(1, int(round(dms * MS)))
                if dlt >= n:
                    continue
                sh, sr_ = Lh[:, dlt:] - Lh[:, :-dlt], Lr[:, dlt:] - Lr[:, :-dlt]
                with torch.no_grad():
                    w = sr_.clamp_min(0.0)
                    w = w / w.mean(-1, keepdim=True).clamp_min(0.1)
                    loud = torch.sigmoid((Lr[:, dlt:] + 70.0) / 4.0)
                total = total + (w * loud * pseudo_huber(sh - sr_, 1.0)).mean() / 20.0
            if n > 480:
                with torch.no_grad():
                    gate = torch.sigmoid((Lr[:, 480:] - Lr[:, :-480] - 20.0) / 3.0)
                over = one_sided_huber(Lh[:, : gate.shape[1]] - Lr[:, : gate.shape[1]], 1.0)
                total = total + pre_echo_weight * (gate * over).mean() / 20.0
    return total / len(cutoffs)


# --------------------------------------------------------------------------------------------------
# F7: respiratory states
# --------------------------------------------------------------------------------------------------
RESP_STATES = ("stop_closure", "aspiration", "breath", "weak_ending", "room_tone")


@torch.no_grad()
def respiratory_state_masks(y_ref: torch.Tensor, voicing: Optional[torch.Tensor] = None,
                            onset_mask: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
    """Mutually exclusive soft state masks ``[B, N]`` on the 10 ms ``RESP_RES`` grid (priority order
    ``stop_closure > aspiration > breath > weak_ending > room_tone``; masks sum to <= 1)."""
    from .stochastic import frame_level_db
    y = as_fp(y_ref).detach()
    lev = frame_level_db(y, RESP_RES[0], RESP_RES[2])
    N = lev.shape[-1]
    if voicing is None:
        voicing = log_f0_posterior(y)["voicing"]
    v = resample_mask(voicing, N, lev).clamp(0, 1)
    unv = 1 - v
    if onset_mask is None:
        onset_mask = detect_onsets(y)["mask"]
    om = onset_mask.to(lev.dtype)
    if om.shape[-1] > 0:
        om10 = F.max_pool1d(F.pad(om[:, None], (0, max(0, N * 10 - om.shape[-1]))), 10, stride=10)[:, 0, :N]
    else:
        om10 = torch.zeros_like(lev)
    if om10.shape[-1] < N:
        om10 = F.pad(om10, (0, N - om10.shape[-1]))
    pre = F.max_pool1d(F.pad(om10[:, None], (0, 6)), 7, stride=1)[:, 0, :N]       # onset within next 60 ms
    post = F.max_pool1d(F.pad(om10[:, None], (8, 0)), 9, stride=1)[:, 0, :N]      # onset within last 80 ms
    sig = torch.sigmoid
    lowlev = sig((lev + 62.0) / 2.0) * sig((-38.0 - lev) / 2.0)
    slope = F.pad(lev[:, 2:] - lev[:, :-2], (1, 1), mode="replicate") / 2.0
    raw = {
        "stop_closure": sig((-50.0 - lev) / 2.0) * pre,
        "aspiration": unv * sig((lev + 50.0) / 3.0) * post,
        "breath": unv * lowlev,
        "weak_ending": v * sig((-35.0 - lev) / 2.0) * sig((lev + 55.0) / 2.0) * sig((-0.5 - slope) / 0.25),
        "room_tone": sig((-62.0 - lev) / 2.0),
    }
    out, free = {}, torch.ones_like(lev)
    for k in RESP_STATES:
        out[k] = raw[k] * free
        free = free * (1 - raw[k])
    out["level_db"] = lev
    return out


def _erb_energies(x: torch.Tensor, n_bands: int = 40) -> torch.Tensor:
    P = complex_power(safe_stft(x, RESP_RES[1], RESP_RES[2], RESP_RES[0]))
    fb, _ = erb_filterbank(RESP_RES[1], SR, n_bands, 80.0, 23500.0, P)
    return band_power(P, fb)


def erb_shape_db(E: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Mask-pooled, level-normalised ERB shape (dB) ``[B, K]``: independent of absolute level."""
    m = mask[:, None, : E.shape[-1]]
    En = E / (E.sum(1, keepdim=True) + 1e-12)
    return db(wmean(En, m), -80.0)


def soft_reset_cumulative_effort(effort: torch.Tensor, reset: torch.Tensor) -> torch.Tensor:
    """``C[t] = (1 - r[t]) (C[t-1] + e[t])`` in closed form (no Python loop):
    ``C[t] = sum_{s<=t} e[s] prod_{u=s..t} (1 - r[u])``; ``O(B N^2)`` memory, stable (exponents <= 0)."""
    g = torch.log1p(-reset.clamp(0.0, 1.0 - 1e-6))
    G = torch.cumsum(g, -1)
    N = effort.shape[-1]
    expo = G[:, :, None] - G[:, None, :] + g[:, None, :]              # [B, t, s]
    tri = torch.ones(N, N, dtype=torch.bool, device=effort.device).tril()
    K = torch.exp(torch.where(tri, expo, torch.full_like(expo, -1e4)))
    return torch.einsum("bts,bs->bt", K, effort)


class BreathAndRespiratoryLoss(nn.Module):
    """F7 paired respiratory loss.

    * per-state (stop closure, aspiration, breath, weak ending, room tone) pooled ERB shape and
      level, normalised so -60 dBFS events weigh as much as speech;
    * effort sawtooth: a soft-reset cumulative effort ``C[t]`` (resets at reference breaths) and its
      correlation with log-F0 and spectral tilt over voiced frames."""

    family = "F7"

    def __init__(self, n_bands: int = 40, w_shape: float = 1.0, w_level: float = 0.5, w_effort: float = 0.5) -> None:
        super().__init__()
        self.n_bands = int(n_bands)
        self.w = (float(w_shape), float(w_level), float(w_effort))

    def forward(self, y_hat: torch.Tensor, y: torch.Tensor, states: Optional[Dict[str, torch.Tensor]] = None,
                voicing_ref: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        yh, yr = as_fp(y_hat), as_fp(y).detach()
        n = min(yh.shape[-1], yr.shape[-1])
        yh, yr = yh[..., :n], yr[..., :n]
        with fp32_region(yh.device.type):
            with torch.no_grad():
                post_r = log_f0_posterior(yr)
                vref = post_r["voicing"] if voicing_ref is None else voicing_ref.to(yh)
                if states is None:
                    states = respiratory_state_masks(yr, vref)
            Eh, Er = _erb_energies(yh, self.n_bands), _erb_energies(yr, self.n_bands)
            N = Eh.shape[-1]
            l_shape = yh.sum() * 0.0
            l_level = yh.sum() * 0.0
            aux: Dict[str, torch.Tensor] = {}
            for k in RESP_STATES:
                m = resample_mask(states[k], N, Eh)
                mass = m.sum(-1)
                pres = mass / (mass + 1.0)
                ls = (pres * pseudo_huber(erb_shape_db(Eh, m) - erb_shape_db(Er, m), 1.0).mean(-1)).mean()
                lh = db(wmean(Eh.sum(1), m), -130.0)
                lr = db(wmean(Er.sum(1), m), -130.0)
                ll = (pres * pseudo_huber(lh - lr, 1.0)).mean()
                aux[f"shape/{k}"] = ls.detach()
                l_shape = l_shape + ls / len(RESP_STATES)
                l_level = l_level + ll / len(RESP_STATES)
            # effort sawtooth
            with torch.no_grad():
                reset = resample_mask(states["breath"] + states["room_tone"], N, Eh).clamp(0, 1)
                vN = resample_mask(vref, N, Eh)
            def effort_stats(E: torch.Tensor, log2f0: torch.Tensor) -> torch.Tensor:
                e = E.sum(1)
                e = e / (wmean(e, vN)[:, None] + 1e-12)
                C = soft_reset_cumulative_effort(e * 0.01, reset)
                f0n = resample_mask(log2f0, N, E)
                tilt = db(E[:, : self.n_bands // 3].sum(1), -130.0) - db(E[:, self.n_bands // 3:].sum(1), -130.0)
                return torch.stack([masked_corr(C, f0n, vN, eps=1e-4), masked_corr(C, tilt, vN, eps=1e-4)], -1)
            ph = log_f0_posterior(yh)
            sh_, sr_ = effort_stats(Eh, ph["log2f0"]), effort_stats(Er, post_r["log2f0"])
            l_eff = pseudo_huber((sh_ - sr_) / 0.1, 1.0).mean()
            loss = self.w[0] * l_shape + self.w[1] * l_level + self.w[2] * l_eff
            aux.update({"shape": l_shape.detach(), "level": l_level.detach(), "effort": l_eff.detach()})
        return loss, aux


def breath_shapes(x: torch.Tensor, breath_mask: torch.Tensor, n_bands: int = 40) -> Tuple[torch.Tensor, torch.Tensor]:
    """Per-utterance breath ERB shape (dB, mean-removed) ``[B, K]`` and breath presence ``[B]``."""
    E = _erb_energies(as_fp(x), n_bands)
    m = resample_mask(breath_mask, E.shape[-1], E)
    s = erb_shape_db(E, m)
    mass = m.sum(-1)
    return s - s.mean(-1, keepdim=True), mass / (mass + 1.0)


def pairwise_shape_correlation(S: torch.Tensor) -> torch.Tensor:
    z = S - S.mean(-1, keepdim=True)
    z = z / torch.sqrt((z * z).sum(-1, keepdim=True) + 1e-8)
    return z @ z.T


class BatchBreathDiversityLoss(nn.Module):
    """Batch term against templated breaths: penalises pairwise breath-shape correlation above the
    human level (``target``, or the reference batch's mean pairwise correlation).

    v5 breaths correlate at 0.973 across utterances; human breaths are far less alike."""

    family = "F7"

    def __init__(self, target: float = 0.85, scale: float = 0.02) -> None:
        super().__init__()
        self.target, self.scale = float(target), float(scale)

    def forward(self, shapes: torch.Tensor, presence: Optional[torch.Tensor] = None,
                ref_shapes: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        B = shapes.shape[0]
        if B < 2:
            return shapes.sum() * 0.0, {"mean_corr": torch.tensor(0.0)}
        R = pairwise_shape_correlation(shapes)
        pres = torch.ones(B, device=shapes.device, dtype=shapes.dtype) if presence is None else presence.to(shapes)
        W = (pres[:, None] * pres[None, :]) * (1 - torch.eye(B, device=shapes.device, dtype=shapes.dtype))
        target = self.target
        if ref_shapes is not None and ref_shapes.shape[0] >= 2:
            with torch.no_grad():
                Rr = pairwise_shape_correlation(ref_shapes.detach())
                off = 1 - torch.eye(Rr.shape[0], device=Rr.device, dtype=Rr.dtype)
                target = float((Rr * off).sum() / off.sum())
        ex = one_sided_huber((R - target) / self.scale, 1.0)
        loss = (W * ex).sum() / W.sum().clamp_min(1e-6)
        mean_corr = ((W * R).sum() / W.sum().clamp_min(1e-6)).detach()
        return loss, {"mean_corr": mean_corr, "target": torch.tensor(target)}


def speed_pause_target(
    d1_ms: torch.Tensor,
    speed: float | torch.Tensor,
    gamma: torch.Tensor,
    floor_ms: torch.Tensor,
) -> torch.Tensor:
    """Boundary-pause target at speed s: ``max(d1 * s**(-gamma), min(floor, d1))`` (detached d1)."""
    d1 = d1_ms.detach().float()
    s = torch.as_tensor(speed, dtype=d1.dtype, device=d1.device).clamp_min(0.25)
    g = torch.as_tensor(gamma, dtype=d1.dtype, device=d1.device)
    fl = torch.as_tensor(floor_ms, dtype=d1.dtype, device=d1.device)
    return torch.maximum(d1 * s ** (-g), torch.minimum(fl, d1))


def log_duration_loss(
    d_hat_ms: torch.Tensor,
    d_target_ms: torch.Tensor,
    sigma_log: float = 0.25,
    delta: float = 0.2,
) -> torch.Tensor:
    """Dead-zoned Huber on log durations (plan-side: gradient flows into ``d_hat_ms`` only)."""
    z = (torch.log(d_hat_ms.float().clamp_min(1.0)) - torch.log(d_target_ms.detach().float().clamp_min(1.0))) / sigma_log
    return deadzone_huber(z, delta).mean()


__all__ = [
    "fast_envelope_db", "detect_onsets", "PerEventConsonantTransportLoss", "onset_slope_loss", "RESP_STATES",
    "respiratory_state_masks", "erb_shape_db", "soft_reset_cumulative_effort", "BreathAndRespiratoryLoss",
    "breath_shapes", "pairwise_shape_correlation", "BatchBreathDiversityLoss",
    "speed_pause_target", "log_duration_loss",
]
