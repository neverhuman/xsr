"""Conditional critics for free-running prosody tracks (H §5.5, H1 §5.6).

Three critics see the same 100 Hz track `[B, C, T]` (whitened log-F0, voicing, energy, and
optionally the frame's duration context) at three time scales:

  local    receptive field  43 frames (0.43 s)   micro-prosody, voicing edges
  phrase   receptive field 505 frames (5.05 s)   contour shape, pause placement, repetition
  global   whole window, one score               range, declination, sameness across clauses

All are conditioned per frame on what is being said: phone class, the boundary type that closes
the current clause, the phrase type, and the position inside the clause. Without conditioning a
critic can only learn the marginal track statistics; with it, "a pause this short at a sentence
boundary" and "a rise at the end of a statement" become detectable.

They must be fed free-running output (predicted durations): under teacher forcing the durations
are the recording's and the timing defects are invisible.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from xsr.hvo4.exact import BREATH_IDS, PAUSE_CONTEXT, PHONE_HI, PHONE_LO, PHRASE_CONTEXT, split_clauses

PHONE_CLASSES = ("pad", "vowel", "voiced_cons", "unvoiced_cons", "pause", "breath")
BOUNDARIES = ("none", "short", "comma", "semi", "colon", "ellipsis", "sentence", "paragraph", "breath", "end")
PHRASES = ("unk", "decl", "ynq", "whq", "excl", "cont")
N_COND = len(PHONE_CLASSES) + len(BOUNDARIES) + len(PHRASES) + 2     # + clause position, + time to clause end


def frame_conditioning(phone_ids: list[int], durs: list[int], id_to_sym: dict[int, str], n_frames: int | None = None) -> torch.Tensor:
    """Per-frame conditioning `[N_COND, T]` for one item from its tokens and integer durations."""
    T = int(sum(durs)) if n_frames is None else int(n_frames)
    cond = torch.zeros(N_COND, T)
    o_b, o_p = len(PHONE_CLASSES), len(PHONE_CLASSES) + len(BOUNDARIES)
    o_pos = o_p + len(PHRASES)
    unvoiced = {"P", "T", "K", "F", "TH", "S", "SH", "CH", "HH"}
    t = 0
    for pid, d in zip(phone_ids, durs):
        a, b = min(t, T), min(t + d, T)
        t += d
        if b <= a:
            continue
        if PHONE_LO <= pid <= PHONE_HI:
            sym = id_to_sym.get(pid, "").rstrip("012")
            cls = 1 if id_to_sym.get(pid, "")[-1:] in "012" and id_to_sym.get(pid, "")[-1:] != "" else (3 if sym in unvoiced else 2)
        elif pid in BREATH_IDS:
            cls = 5
        else:
            cls = 4
        cond[cls, a:b] = 1.0
    clauses, pauses = split_clauses(list(phone_ids), list(durs))
    for c in clauses:
        a, b = min(c["start"], T), min(c["end"], T)
        if b <= a:
            continue
        cond[o_b + BOUNDARIES.index(c["closed_by"]), a:b] = 1.0
        cond[o_p + PHRASES.index(c["phrase"]), a:b] = 1.0
        n = b - a
        cond[o_pos, a:b] = torch.linspace(0.0, 1.0, n)
        cond[o_pos + 1, a:b] = torch.clamp(torch.arange(n - 1, -1, -1).float() / 100.0, max=2.0) / 2.0
    for p in pauses:
        a, b = min(p["start"], T), min(p["end"], T)
        cond[o_b + BOUNDARIES.index(p["context"]), a:b] = 1.0
    return cond


def _conv(i: int, o: int, k: int, stride: int = 1, dilation: int = 1) -> nn.Module:
    return nn.utils.parametrizations.weight_norm(nn.Conv1d(i, o, k, stride=stride, dilation=dilation, padding=dilation * (k - 1) // 2))


class _Critic(nn.Module):
    def __init__(self, in_ch: int, width: int, layers: list[tuple[int, int, int]], pool: bool):
        super().__init__()
        self.inp = _conv(in_ch + N_COND, width, 1)
        self.cond = nn.ModuleList([nn.Conv1d(N_COND, width, 1) for _ in layers])
        self.convs = nn.ModuleList([_conv(width, width, k, s, d) for k, s, d in layers])
        self.strides = [s for _, s, _ in layers]
        self.out = _conv(width, 1, 1)
        self.pool = pool

    def forward(self, x: torch.Tensor, cond: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor]]:
        """x [B, C, T], cond [B, N_COND, T], mask [B, T] (1 = real frame).
        Returns (logits, logit mask, feature maps)."""
        m = mask[:, None].to(x.dtype)
        h = self.inp(torch.cat([x, cond], dim=1) * m)
        feats = []
        for conv, cnd, s in zip(self.convs, self.cond, self.strides):
            h = F.leaky_relu(conv(h + cnd(cond) * m), 0.2)
            if s > 1:
                cond = F.avg_pool1d(cond, s, ceil_mode=True)[..., : h.shape[-1]]
                m = F.max_pool1d(m, s, ceil_mode=True)[..., : h.shape[-1]]
            h = h * m
            feats.append(h)
        if self.pool:
            denom = m.sum(dim=-1).clamp(min=1.0)
            h = torch.cat([(h * m).sum(dim=-1) / denom, (h - 1e4 * (1 - m)).amax(dim=-1)], dim=1)
            logit = self.pool_out(h)
            return logit, torch.ones_like(logit), feats
        return self.out(h).squeeze(1), m.squeeze(1), feats


class _Global(_Critic):
    def __init__(self, in_ch: int, width: int, layers: list[tuple[int, int, int]]):
        super().__init__(in_ch, width, layers, pool=True)
        self.pool_out = nn.Sequential(nn.Linear(2 * width, width), nn.LeakyReLU(0.2), nn.Linear(width, 1))


class ConditionalProsodyCritics(nn.Module):
    RECEPTIVE_FIELD = {"local": 43, "phrase": 505}

    def __init__(self, in_ch: int = 3, width: int = 96):
        super().__init__()
        self.critics = nn.ModuleDict({
            "local": _Critic(in_ch, width, [(7, 1, 1), (7, 1, 2), (7, 1, 4)], pool=False),                     # 1 + 6 * 7
            "phrase": _Critic(in_ch, width, [(9, 2, 1)] * 6, pool=False),                                       # 1 + 8 * 63
            "global": _Global(in_ch, width, [(9, 2, 1)] * 5),
        })

    def forward(self, x: torch.Tensor, cond: torch.Tensor, mask: torch.Tensor) -> dict[str, tuple[torch.Tensor, torch.Tensor, list[torch.Tensor]]]:
        return {name: c(x, cond, mask) for name, c in self.critics.items()}


def _masked_mean(v: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
    return (v * m).sum() / m.sum().clamp(min=1.0)


def critic_loss(real: dict, fake: dict) -> tuple[torch.Tensor, dict[str, float]]:
    """Hinge loss for the critics. `fake` must come from detached generator output."""
    total, log = 0.0, {}
    for name in real:
        (lr, mr, _), (lf, mf, _) = real[name], fake[name]
        total = total + _masked_mean(F.relu(1.0 - lr), mr) + _masked_mean(F.relu(1.0 + lf), mf)
        log[f"real/{name}"] = float(_masked_mean(lr, mr).detach())
        log[f"fake/{name}"] = float(_masked_mean(lf, mf).detach())
    return total / len(real), log


def generator_loss(fake: dict, real: dict | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """(adversarial, feature matching). Feature matching needs `real` on the SAME conditioning and
    length, which only holds for teacher-forced durations; pass None for free-running output."""
    adv = sum(-_masked_mean(lf, mf) for lf, mf, _ in fake.values()) / len(fake)
    fm = adv.new_zeros(())
    if real is not None:
        n = 0
        for name in fake:
            for a, b in zip(fake[name][2], real[name][2]):
                if a.shape == b.shape:
                    fm = fm + (a - b.detach()).abs().mean()
                    n += 1
        fm = fm / max(n, 1)
    return adv, fm


def r1_penalty(critics: ConditionalProsodyCritics, x: torch.Tensor, cond: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Gradient penalty on real tracks; apply every 16 steps with weight 16 * gamma / 2."""
    x = x.detach().requires_grad_(True)
    out = critics(x, cond, mask)
    score = sum(_masked_mean(l, m) for l, m, _ in out.values())
    (g,) = torch.autograd.grad(score, x, create_graph=True)
    return (g.pow(2) * mask[:, None]).sum(dim=(1, 2)).mean()
