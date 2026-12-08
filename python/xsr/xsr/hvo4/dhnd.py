"""Human-norm distance (dHND): how far a set of descriptor values is from the human reference,
in units of the distance one would see between two human samples of the same size.

Definition, shared by the exact (NumPy) and differentiable (PyTorch) versions:

    w1(x; Q)  = mean_i | x_(i) - Q((i + 0.5) / n) |        x_(i) sorted, Q = human quantile function
    d         = w1 / s_H(n)                                 s_H(n) = median w1 of a human n-sample
    psi(d)    = 0.25 e^2 if e <= 2 else e - 1,  e = max(0, d - 1)
    dHND      = ( sum_k w_k psi_k^3 )^(1/3)                 weights normalised to sum to one

What changed against `living_voice_loss_v4.SplitHalfDeadZoneDHND` and why:
  * Every item gets gradient. The training batch is ranked inside (batch + detached queue) and
    each batch item is pulled toward the human quantile at its own rank. The old version compared
    101 interpolated quantiles of the pool, so only items that landed on interpolation points
    received gradient, and those were mostly detached queue entries.
  * No dilution. The value is the distance of the whole pool; the gradient is averaged over the
    batch items only, so it does not shrink as the queue fills.
  * The noise floor depends on the sample size. `s_H(n)` is the human n-sample-to-bank distance
    for the n actually used, not a population split-half (which made the dead zone unreachable
    for a batch of 8).
  * One penalty. `psi` here is the function `hsi_v4.compute_split_half_dhnd` uses; the old
    differentiable version was twice as large.
  * No step counter. The rank target is well behaved from the first step, so the moment-matching
    warm-up and its un-checkpointed counter are gone. The queues are saved with the module.
  * Contexts. A key is `descriptor` or `descriptor@context`; a missing context falls back to the
    bare descriptor.
"""
from __future__ import annotations

import math
from typing import Mapping

import numpy as np
import torch
from torch import nn

SH_SIZES: tuple[int, ...] = (4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096)
_EPS = 1e-12


# ----------------------------------------------------------------------------------------------
# Shared definitions (NumPy)
# ----------------------------------------------------------------------------------------------
def psi_np(d: np.ndarray | float) -> np.ndarray:
    e = np.maximum(np.asarray(d, dtype=np.float64) - 1.0, 0.0)
    return np.where(e <= 2.0, 0.25 * e * e, e - 1.0)


def quantile_fn_np(ref_sorted: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Human quantile function Q(u) by linear interpolation of the sorted reference sample."""
    n = len(ref_sorted)
    pos = np.clip(u, 0.0, 1.0) * (n - 1)
    return np.interp(pos, np.arange(n), ref_sorted)


def w1_to_reference_np(x: np.ndarray, ref_sorted: np.ndarray) -> float:
    xs = np.sort(np.asarray(x, dtype=np.float64))
    n = len(xs)
    u = (np.arange(n) + 0.5) / n
    return float(np.mean(np.abs(xs - quantile_fn_np(ref_sorted, u))))


def noise_floor_table(
    ref: np.ndarray,
    sizes: tuple[int, ...] = SH_SIZES,
    draws: int = 200,
    seed: int = 20261208,
    groups: np.ndarray | None = None,
) -> np.ndarray:
    """s_H(n) for each n in `sizes`: median distance of a human n-sample to the reference it came
    from. With `groups` (one id per value, e.g. the utterance), whole groups are drawn, because
    clauses of one utterance are not independent and a candidate set is clustered the same way."""
    r = np.asarray(ref, dtype=np.float64)
    rs = np.sort(r)
    rng = np.random.default_rng(seed)
    members: list[np.ndarray] | None = None
    if groups is not None:
        g = np.asarray(groups)
        order = np.argsort(g, kind="stable")
        _, starts = np.unique(g[order], return_index=True)
        members = np.split(order, starts[1:])
    out = np.empty(len(sizes), dtype=np.float64)
    for j, n in enumerate(sizes):
        d = []
        for _ in range(draws):
            if members is None:
                x = rng.choice(rs, size=n, replace=True)
            else:
                picked: list[np.ndarray] = []
                got = 0
                while got < n:
                    m = members[int(rng.integers(len(members)))]
                    picked.append(m)
                    got += len(m)
                x = r[np.concatenate(picked)[:n]]
            d.append(w1_to_reference_np(x, rs))
        out[j] = max(float(np.median(d)), 1e-9)
    return out


def noise_floor_at(n: int, table: np.ndarray, sizes: tuple[int, ...] = SH_SIZES, n_ref: int | None = None) -> float:
    """Interpolate s_H in log n; clamp outside the tabulated range. `n_ref` is the size of the
    reference sample: a finite reference adds its own sampling noise, factor sqrt(1 + n / n_ref)."""
    sizes = sizes[: len(table)]
    s = float(np.exp(np.interp(math.log(max(n, 1)), np.log(np.asarray(sizes, dtype=np.float64)), np.log(table))))
    if n > sizes[-1]:
        s *= math.sqrt(sizes[-1] / n)
    return s * math.sqrt(1.0 + n / n_ref) if n_ref else s


def exact_dhnd(
    reference: Mapping[str, np.ndarray],
    candidate: Mapping[str, np.ndarray],
    weights: Mapping[str, float] | None = None,
    tables: Mapping[str, np.ndarray] | None = None,
    min_ref: int = 20,
    min_cand: int = 4,
) -> dict:
    """Exact dHND of `candidate` against `reference` (both: key -> 1-D values)."""
    per: dict[str, dict[str, float]] = {}
    for key, cand in candidate.items():
        ref_key = resolve_key(key, reference)
        if ref_key is None:
            continue
        r = np.asarray(reference[ref_key], dtype=np.float64)
        r = np.sort(r[np.isfinite(r)])
        c = np.asarray(cand, dtype=np.float64)
        c = c[np.isfinite(c)]
        if len(r) < min_ref or len(c) < min_cand:
            continue
        table = tables[ref_key] if tables and ref_key in tables else noise_floor_table(r)
        s_h = noise_floor_at(len(c), table, n_ref=len(r))
        w1 = w1_to_reference_np(c, r)
        d = w1 / s_h
        per[key] = {"n": len(c), "w1": w1, "s_h": s_h, "d": d, "psi": float(psi_np(d)),
                    "ref_median": float(np.median(r)), "cand_median": float(np.median(c))}
    if not per:
        return {"dhnd": float("nan"), "worst": None, "descriptors": per}
    keys = list(per)
    w = np.asarray([float(weights.get(k, 1.0)) if weights else 1.0 for k in keys], dtype=np.float64)
    w = w / max(w.sum(), _EPS)
    p = np.asarray([per[k]["psi"] for k in keys])
    return {"dhnd": float(np.sum(w * p ** 3) ** (1.0 / 3.0)), "worst": max(keys, key=lambda k: per[k]["d"]),
            "descriptors": per}


def resolve_key(key: str, table: Mapping[str, object]) -> str | None:
    """`descriptor@context` -> itself if present, else the bare descriptor, else None."""
    if key in table:
        return key
    base = key.split("@", 1)[0]
    return base if base in table else None


# ----------------------------------------------------------------------------------------------
# Differentiable version
# ----------------------------------------------------------------------------------------------
def psi_torch(d: torch.Tensor) -> torch.Tensor:
    e = torch.relu(d - 1.0)
    return torch.where(e <= 2.0, 0.25 * e * e, e - 1.0)


class HumanNormDistance(nn.Module):
    """Differentiable dHND with per-key FIFO queues.

    forward(values) takes `key -> 1-D tensor` of this step's descriptor values (one per item,
    clause, pause, ... whatever the descriptor's unit is) and returns (loss, diagnostics).
    """

    def __init__(self, queue_size: int = 512, min_pool: int = 4):
        super().__init__()
        self.queue_size = int(queue_size)
        self.min_pool = int(min_pool)
        self._ref: dict[str, torch.Tensor] = {}     # sorted human sample, float32
        self._table: dict[str, np.ndarray] = {}     # s_H at SH_SIZES
        self._queue: dict[str, torch.Tensor] = {}   # detached recent values, CPU

    # -- reference ------------------------------------------------------------------------------
    def register_reference(self, key: str, values: np.ndarray | torch.Tensor, table: np.ndarray | None = None) -> None:
        v = np.asarray(values.detach().cpu().numpy() if isinstance(values, torch.Tensor) else values, dtype=np.float64)
        v = np.sort(v[np.isfinite(v)])
        if len(v) < 2:
            raise ValueError(f"reference {key!r} needs at least 2 finite values")
        self._ref[key] = torch.from_numpy(v.astype(np.float32))
        self._table[key] = np.asarray(table, dtype=np.float64) if table is not None else noise_floor_table(v)

    @classmethod
    def from_bank(cls, bank: "object", queue_size: int = 512) -> "HumanNormDistance":
        """`bank` is an `hvo4.bank.ReferenceBank`."""
        m = cls(queue_size=queue_size)
        for key in bank.keys():
            m.register_reference(key, bank.values(key), bank.noise_table(key))
        return m

    def keys(self) -> list[str]:
        return list(self._ref)

    # -- queue persistence ----------------------------------------------------------------------
    def get_extra_state(self) -> dict:
        return {"queue": {k: v.clone() for k, v in self._queue.items()}}

    def set_extra_state(self, state: dict) -> None:
        self._queue = {k: v.clone().float().cpu() for k, v in state.get("queue", {}).items()}

    def reset_queues(self) -> None:
        self._queue.clear()

    # -- distance -------------------------------------------------------------------------------
    def _descriptor(self, key: str, ref_key: str, v: torch.Tensor, update_queue: bool) -> tuple[torch.Tensor, float, int] | None:
        v = v.float().reshape(-1)
        v = v[torch.isfinite(v)]
        b = v.numel()
        if b == 0:
            return None
        prev = self._queue.get(key)
        pool = torch.cat([v.detach(), prev.to(v.device)]) if prev is not None and prev.numel() else v.detach()
        n = pool.numel()
        if update_queue:
            self._queue[key] = pool[: self.queue_size].cpu()
        if n < self.min_pool:
            return None
        # rank of every pool item (ties broken by position; values are continuous)
        order = torch.argsort(pool)
        rank = torch.empty_like(order)
        rank[order] = torch.arange(n, device=pool.device)
        u = (rank.float() + 0.5) / n
        ref = self._ref[ref_key].to(v.device)
        pos = u * (ref.numel() - 1)
        lo = pos.floor().long().clamp(max=ref.numel() - 1)
        hi = (lo + 1).clamp(max=ref.numel() - 1)
        target = ref[lo] + (pos - lo.float()) * (ref[hi] - ref[lo])
        # Value: the distance of the whole pool (low variance, equals the exact metric on the pool).
        # Gradient: through this step's items only, each toward the human quantile at its own rank,
        # averaged over the batch so a full queue does not shrink it.
        w1_pool = (pool - target).abs().mean()
        w1_batch = (v - target[:b]).abs().mean()
        w1 = w1_pool + (w1_batch - w1_batch.detach())
        s_h = noise_floor_at(n, self._table[ref_key], n_ref=ref.numel())
        return w1 / s_h, s_h, n

    def forward(
        self,
        values: Mapping[str, torch.Tensor],
        weights: Mapping[str, float] | None = None,
        update_queue: bool = True,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        psis: list[torch.Tensor] = []
        ws: list[float] = []
        diag: dict[str, float] = {}
        device = None
        for key, v in values.items():
            ref_key = resolve_key(key, self._ref)
            if ref_key is None:
                continue
            device = v.device
            got = self._descriptor(key, ref_key, v, update_queue)
            if got is None:
                continue
            d, s_h, n = got
            p = psi_torch(d)
            psis.append(p)
            ws.append(float(weights.get(key, weights.get(ref_key, 1.0))) if weights else 1.0)
            diag[f"d/{key}"] = float(d.detach())
            diag[f"psi/{key}"] = float(p.detach())
        if not psis:
            return torch.zeros((), device=device or "cpu"), diag
        p = torch.stack(psis)
        w = torch.tensor(ws, device=p.device, dtype=p.dtype)
        w = w / w.sum().clamp(min=_EPS)
        total = (w * p.pow(3)).sum()
        # cube root with a zero (not infinite) gradient when every descriptor is inside the dead zone
        loss = torch.where(total > 0, (total + _EPS).pow(1.0 / 3.0), total)
        diag["dhnd"] = float(loss.detach())
        return loss, diag
