"""Gradient-share balancer over named loss groups, and the deficit controller that moves shares.

Every loss group is tied to an anchor: the tensor through which its gradient enters the generator
(`y_tf` teacher-forced audio, `y_fr` free-running audio, `m_fr` free-running mel, `p_fr`
free-running prosody and durations). A group's weight is chosen so that the norm of its gradient
at the anchor is `share / sum(shares at that anchor) * ref_norm[anchor]`, whatever the raw scale
of the loss. Mel reconstruction is a group like any other; there are no fixed multipliers.

Gradient norms are measured every `every` steps (one extra backward per group to the anchor
only) and tracked with a bias-corrected EMA; between measurements the stored weights are used.

    total, log = balancer.combine(losses, anchors, step)
    total.backward()
"""
from __future__ import annotations

from typing import Mapping

import torch


class GradientShareBalancer:
    def __init__(
        self,
        shares: Mapping[str, float],
        anchor_of: Mapping[str, str],
        ref_norm: Mapping[str, float] | None = None,
        ema: float = 0.98,
        every: int = 16,
        eps: float = 1e-12,
        max_weight: float = 8.0,
    ):
        missing = set(shares) - set(anchor_of)
        if missing:
            raise ValueError(f"groups without an anchor: {sorted(missing)}")
        self.base_shares = {k: float(v) for k, v in shares.items()}
        self.shares = dict(self.base_shares)
        self.anchor_of = dict(anchor_of)
        self.ref_norm = {a: float((ref_norm or {}).get(a, 1.0)) for a in set(anchor_of.values())}
        self.ema = float(ema)
        self.every = int(every)
        self.eps = eps
        self.max_weight = float(max_weight)
        self._avg: dict[str, float] = {}
        self._count: dict[str, int] = {}

    # -- measurement ----------------------------------------------------------------------------
    @staticmethod
    def _norm(g: torch.Tensor) -> float:
        """Mean per-item L2 norm."""
        return float(g.detach().float().flatten(1).norm(dim=1).mean()) if g.dim() > 1 else float(g.detach().float().norm())

    def _measure(self, losses: Mapping[str, torch.Tensor], anchors: Mapping[str, torch.Tensor]) -> dict[str, float]:
        seen: dict[str, float] = {}
        for name, loss in losses.items():
            if name not in self.shares or not loss.requires_grad:
                continue
            anchor = anchors.get(self.anchor_of[name])
            if anchor is None:
                continue
            (g,) = torch.autograd.grad(loss, anchor, retain_graph=True, allow_unused=True)
            if g is None:
                continue
            n = self._norm(g)
            if not (n == n) or n == float("inf"):
                continue
            seen[name] = n
            self._avg[name] = self.ema * self._avg.get(name, 0.0) + (1.0 - self.ema) * n
            self._count[name] = self._count.get(name, 0) + 1
        return seen

    def norm(self, name: str) -> float | None:
        """Bias-corrected EMA of the group's gradient norm at its anchor."""
        c = self._count.get(name, 0)
        return self._avg[name] / (1.0 - self.ema ** c) if c else None

    def weight(self, name: str) -> float | None:
        n = self.norm(name)
        if n is None:
            return None
        anchor = self.anchor_of[name]
        tot = sum(s for k, s in self.shares.items() if self.anchor_of[k] == anchor and self.norm(k) is not None)
        if tot <= self.eps or self.shares[name] <= 0.0:
            return 0.0
        w = self.shares[name] / max(tot, self.eps) * self.ref_norm[anchor] / max(n, 1e-4)
        return min(w, self.max_weight)

    # -- use ------------------------------------------------------------------------------------
    def combine(
        self,
        losses: Mapping[str, torch.Tensor],
        anchors: Mapping[str, torch.Tensor],
        step: int,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Returns the scalar to call `.backward()` on and a log dict. Groups not in the share
        table are an error; a group whose gradient norm has never been measured is left out of
        the total and reported as `unmeasured/<name>` (it joins at the next measurement)."""
        unknown = set(losses) - set(self.shares)
        if unknown:
            raise KeyError(f"losses without a share: {sorted(unknown)}")
        log: dict[str, float] = {}
        if step % self.every == 0:
            for k, v in self._measure(losses, anchors).items():
                log[f"gnorm/{k}"] = v
        total = None
        for name, loss in losses.items():
            w = self.weight(name)
            if w is None or self.shares[name] <= 0.0:
                log[f"unmeasured/{name}"] = 1.0
                continue
            term = w * loss
            total = term if total is None else total + term
            log[f"w/{name}"] = w
            log[f"share/{name}"] = self.shares[name]
        if total is None:
            total = sum(l * 0.0 for l in losses.values()) if losses else torch.zeros(())
        return total, log

    # -- state ----------------------------------------------------------------------------------
    def state_dict(self) -> dict:
        return {"avg": dict(self._avg), "count": dict(self._count), "shares": dict(self.shares), "ref_norm": dict(self.ref_norm)}

    def load_state_dict(self, state: Mapping) -> None:
        self._avg = dict(state.get("avg", {}))
        self._count = dict(state.get("count", {}))
        self.shares.update({k: v for k, v in state.get("shares", {}).items() if k in self.shares})
        self.ref_norm.update({k: v for k, v in state.get("ref_norm", {}).items() if k in self.ref_norm})


class DeficitShareController:
    """Moves shares toward the groups whose human-norm deficit is largest.

    `update(deficits)` takes group -> mean penalty psi of the descriptors that group is
    responsible for, measured on free-running validation output with the exact metric.
    Each share moves toward `base * (0.25 + deficit) ** 0.75`, clipped to [lo, hi] x base.
    The balancer divides by the total share at each anchor, so the gradient norm entering an
    anchor does not change; only its split between groups does.
    Groups without a reported deficit keep their base share.
    """

    def __init__(self, balancer: GradientShareBalancer, lo: float = 0.5, hi: float = 2.5, rate: float = 0.2):
        self.b = balancer
        self.lo, self.hi, self.rate = float(lo), float(hi), float(rate)

    def update(self, deficits: Mapping[str, float]) -> dict[str, float]:
        b = self.b
        raw: dict[str, float] = {}
        for k, base in b.base_shares.items():
            if k in deficits:
                target = base * (0.25 + max(0.0, float(deficits[k]))) ** 0.75
                target = min(max(target, self.lo * base), self.hi * base)
            else:
                target = base
            raw[k] = (1.0 - self.rate) * b.shares[k] + self.rate * target
        b.shares.update(raw)
        return dict(b.shares)
