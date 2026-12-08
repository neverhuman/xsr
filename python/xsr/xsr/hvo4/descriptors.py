"""Differentiable prosody and timing descriptors on free-running tracks.

Same definitions as `hvo4.exact.track_descriptors`; a test holds the two within tolerance.
Gradients reach
  * the predicted durations through pause length, phone rate and final lengthening, and
  * the predicted F0 and energy tracks through every clause descriptor.
Which frames belong to which clause, and which frames are voiced, are decisions (rounded
durations, voicing > 0.5) and carry no gradient.

Inputs for one item:
  phone_ids [U] int      token ids, v4 text plan
  durs      [U] float    predicted frames per token at 100 Hz (`pred_durs`), zero for zero-length tokens
  log_f0    [T] float    natural-log Hz (un-whitened: `z * std + mean` of the bundle's whitening block)
  vuv       [T] float    voicing probability
  log_e     [T] float    natural-log energy, un-whitened (optional)

`f0_rise_final` (a 0/1 value per clause) exists only in the exact version; its information is in
the distribution of `f0_terminal_slope_st_s`.
"""
from __future__ import annotations

import math
from collections import defaultdict

import torch

from xsr.hvo4.exact import EDGE, FRAME_HZ, MIN_VOICED, TERMINAL, split_clauses

_ST = 12.0 / math.log(2.0)
_LN100 = math.log(100.0)


def _slope(y: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    t = t - t.mean()
    return (t * (y - y.mean())).sum() / (t * t).sum().clamp(min=1e-9)


def _q(x: torch.Tensor, q: float) -> torch.Tensor:
    return torch.quantile(x, q)


def track_descriptors_torch(
    phone_ids: torch.Tensor,
    durs: torch.Tensor,
    log_f0: torch.Tensor,
    vuv: torch.Tensor,
    log_e: torch.Tensor | None = None,
) -> dict[str, list[torch.Tensor]]:
    out: dict[str, list[torch.Tensor]] = defaultdict(list)

    def put(name: str, ctx: str | None, value: torch.Tensor) -> None:
        if bool(torch.isfinite(value)):
            out[name].append(value)
            if ctx:
                out[f"{name}@{ctx}"].append(value)

    ids = [int(i) for i in phone_ids.tolist()]
    durs = durs.float()
    # frame boundaries: cumulative rounding, so the total matches the rendered length
    edges = torch.round(torch.cumsum(durs.detach(), 0)).long()
    d_int = torch.diff(edges, prepend=edges.new_zeros(1)).tolist()
    n = min(int(log_f0.shape[0]), int(vuv.shape[0]), int(edges[-1]) if len(ids) else 0)
    clauses, pauses = split_clauses(ids, d_int)

    log_f0 = log_f0.float()
    voiced = (vuv[:n].detach() > 0.5) & (log_f0[:n].detach() > math.log(40.0))
    st = _ST * (log_f0[:n] - _LN100)

    for p in pauses:
        put("pause_ms", p["context"], durs[p["tok"]] * (1000.0 / FRAME_HZ))

    utt_idx = torch.nonzero(voiced).squeeze(-1)
    utt_med = _q(st[utt_idx], 0.5) if utt_idx.numel() >= MIN_VOICED else None
    prev_final: torch.Tensor | None = None
    for c in clauses:
        a, b = c["start"], min(c["end"], n)
        ctx = c["phrase"]
        if b - a <= 0:
            continue
        pd = durs[torch.tensor(c["phone_idx"], device=durs.device)]
        if c["n_phones"] >= 4:
            span = durs[c["phone_idx"][0]: c["phone_idx"][-1] + 1].sum()      # includes short gaps inside the clause
            put("rate_phones_s", ctx, c["n_phones"] * FRAME_HZ / span.clamp(min=1.0))
            put("final_lengthening", c["closed_by"] if c["closed_by"] != "end" else "sentence",
                pd[-2:].mean() / _q(pd, 0.5).clamp(min=1.0))
        if log_e is not None and b - a >= 20:
            put("loge_sd", ctx, log_e[a:b].float().std(unbiased=False))
        idx = torch.nonzero(voiced[a:b]).squeeze(-1) + a
        if idx.numel() < MIN_VOICED:
            prev_final = None
            continue
        s = st[idx]
        t = idx.float() / FRAME_HZ
        med = _q(s, 0.5)
        put("f0_range_st", ctx, _q(s, 0.95) - _q(s, 0.05))
        if utt_med is not None:
            put("f0_floor_st", ctx, _q(s, 0.01) - utt_med)
        final = _q(s[-EDGE:], 0.5)
        first = _q(s[:EDGE], 0.5)
        put("f0_final_st", ctx, final - med)
        put("f0_terminal_slope_st_s", ctx, _slope(s[-TERMINAL:], t[-TERMINAL:]))
        put("f0_declination_st_s", ctx, _slope(s, t))
        consecutive = torch.diff(idx) == 1
        if int(consecutive.sum()) >= 10:
            put("f0_velocity_st_s", ctx, _q(torch.diff(s).abs()[consecutive], 0.5) * FRAME_HZ)
        if prev_final is not None:
            put("f0_reset_st", None, first - prev_final)
        prev_final = final
    if utt_med is not None:
        u = st[utt_idx]
        put("utt_f0_range_st", None, _q(u, 0.95) - _q(u, 0.05))
        put("utt_f0_median_st", None, utt_med)
    return dict(out)


def batch_descriptors(
    phone_ids: torch.Tensor,
    phone_lens: torch.Tensor,
    durs: torch.Tensor,
    log_f0: torch.Tensor,
    vuv: torch.Tensor,
    len_100: torch.Tensor,
    log_e: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Batched wrapper: `key -> 1-D tensor` of every value in the batch, ready for
    `HumanNormDistance.forward`."""
    acc: dict[str, list[torch.Tensor]] = defaultdict(list)
    for i in range(phone_ids.shape[0]):
        u, t = int(phone_lens[i]), int(len_100[i])
        d = track_descriptors_torch(phone_ids[i, :u], durs[i, :u], log_f0[i, :t], vuv[i, :t],
                                    None if log_e is None else log_e[i, :t])
        for k, v in d.items():
            acc[k].extend(v)
    return {k: torch.stack(v) for k, v in acc.items()}
