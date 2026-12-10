"""hvo6 full-parameter gradient controller (spec: Objective Engineering Spec Sec. 12, App. C2;
Loss Engineering Spec Sec. 11).

Contents
--------
* ``project_cone`` / ``project_cone_lists`` -- exact Euclidean projection of an auxiliary
  gradient onto the intersection cone ``C = {h : g_j^T h >= 0, j = 1..K}`` for K <= 3
  protected normals (content, auditory, complete core).  Active-set enumeration of the
  nonnegative dual over all ``2^K <= 8`` subsets, FP64 throughout, fail-closed ``h* = 0``
  on any numerical doubt, full KKT verification of the *returned* vector.
* ``FullParameterBudgetController`` -- the budgeted, non-renormalizing family allocator
  ``c_f = q_f * alpha_f * r_f * v_f * s_f``, ``B = sum_f c_f <= 1``, operating over the
  exact union of trainable generator tensors with list-based inner products.
* ``RhoSchedule`` -- earned adaptive global auxiliary budget rho(t).
* ``CoreOnlyAdamWController`` -- optional update-space policy whose Adam moments only ever
  see core gradients (rejected auxiliary information never enters momentum).
* ``LossLedger`` -- every emitted scalar and controller value, with no unregistered paths.

What is guaranteed (and what is not)
------------------------------------
The default controller guarantees, for the *final* auxiliary vector ``h*`` that is written
into ``param.grad`` together with ``g_0``:

    g_j^T h* >= -tol * ||g_j|| ||h*||      for every protected j,
    ||h*|| <= rho * B * ||g_0||.

This is a statement in instantaneous Euclidean parameter-gradient space.  AdamW momentum
and diagonal preconditioning can change directional agreement; use
``CoreOnlyAdamWController`` for an update-space statement.  Nothing here is a promise of
monotone perceptual quality.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, field
from itertools import combinations
from typing import Any, Callable, Iterable, Mapping, MutableMapping, Sequence

import numpy as np
import torch

CONTROLLER_VERSION = "hvo6-controller-1.0"

# --------------------------------------------------------------------------------------
# Family registry.  Lane 1 ``contracts.py`` may define the same IDs; we import them when
# present and fall back to the identical local definition otherwise.
# --------------------------------------------------------------------------------------
_LOCAL_FAMILY_IDS: tuple[str, ...] = ("F1", "F2", "F3", "F4", "F5", "F6", "F7", "F8")
try:  # pragma: no cover - depends on merge state
    from . import contracts as _contracts  # type: ignore

    FAMILY_IDS: tuple[str, ...] = tuple(
        str(getattr(f, "value", f)) for f in getattr(_contracts, "FAMILY_IDS", _LOCAL_FAMILY_IDS)
    )
    if len(FAMILY_IDS) != 8:
        FAMILY_IDS = _LOCAL_FAMILY_IDS
except Exception:  # pragma: no cover - standalone mode
    FAMILY_IDS = _LOCAL_FAMILY_IDS

#: Nominal family allocations q_f (sum = 1.00, every share <= 0.22).
NOMINAL_FAMILY_SHARES: dict[str, float] = {
    "F1": 0.16,  # source periodicity / pitch posterior / voicing
    "F2": 0.16,  # phone-conditioned aperiodic texture
    "F3": 0.14,  # transient articulation / event timing
    "F4": 0.14,  # tract envelope / coarticulation
    "F5": 0.12,  # coupled dynamics (Differentiable spec §12.2)
    "F6": 0.10,  # supported circular phase
    "F7": 0.10,  # breath / pause / voiced recovery
    "F8": 0.08,  # channel-aware spectral residuals / artifact excess
}
MAX_FAMILY_SHARE = 0.22

GradList = list[torch.Tensor]


# ======================================================================================
# List-based FP64 vector algebra (never concatenates parameters into one giant vector)
# ======================================================================================
def _as_list(x: torch.Tensor | Sequence[torch.Tensor]) -> list[torch.Tensor]:
    if isinstance(x, torch.Tensor):
        return [x]
    return list(x)


def _fp64(t: torch.Tensor) -> torch.Tensor:
    """Convert tensor to detached FP64 cleanly (offloading MPS to unified-memory CPU)."""
    return t.detach().cpu().to(torch.float64) if t.device.type == "mps" else t.detach().to(torch.float64)


def list_maxabs(xs: Sequence[torch.Tensor]) -> float:
    m = 0.0
    for t in xs:
        if t.numel():
            m = max(m, float(t.detach().abs().max().item()))
    return m


def list_all_finite(xs: Sequence[torch.Tensor]) -> bool:
    return all(bool(torch.isfinite(t).all()) for t in xs)


def list_dot(xs: Sequence[torch.Tensor], ys: Sequence[torch.Tensor], sx: float = 1.0, sy: float = 1.0) -> float:
    """FP64 inner product ``<xs/sx, ys/sy>`` accumulated tensor-by-tensor."""
    acc = 0.0
    for a, b in zip(xs, ys, strict=True):
        acc += float(torch.dot(_fp64(a).reshape(-1) / sx, _fp64(b).reshape(-1) / sy))
    return acc


def list_norm(xs: Sequence[torch.Tensor]) -> float:
    """Overflow-safe FP64 Euclidean norm (scale by max-abs before squaring)."""
    s = list_maxabs(xs)
    if s == 0.0 or not math.isfinite(s):
        return 0.0 if s == 0.0 else math.inf
    acc = 0.0
    for t in xs:
        v = _fp64(t).reshape(-1) / s
        acc += float(torch.dot(v, v))
    return s * math.sqrt(acc)


def zeros_like_list(params: Sequence[torch.Tensor], dtype: torch.dtype | None = None) -> GradList:
    out: GradList = []
    for p in params:
        dt = dtype or p.dtype
        dev = torch.device("cpu") if (dt == torch.float64 and p.device.type == "mps") else p.device
        out.append(torch.zeros(p.shape, dtype=dt, device=dev))
    return out


# ======================================================================================
# Exact K <= 3 intersection-cone projection
# ======================================================================================
@dataclass
class ConeResult:
    """Result of ``project_cone``.  ``ok=False`` always comes with an all-zero vector."""

    vector: Any  # Tensor (flat API) or list[Tensor] (list API), in the caller's dtype
    ok: bool
    reason: str
    multipliers: np.ndarray  # duals for unit-normalized normals, original column order, scaled by ||h||
    kkt: dict[str, float]
    kkt_error: float
    singular_values: np.ndarray
    active_set: tuple[int, ...] = ()

    @property
    def failed_closed(self) -> bool:
        return not self.ok


class _UnitVec:
    """A vector represented as ``list / (scale * norm)`` (unit Euclidean norm), lazily in FP64."""

    __slots__ = ("xs", "scale", "norm", "zero")

    def __init__(self, xs: Sequence[torch.Tensor]):
        self.xs = list(xs)
        self.scale = list_maxabs(self.xs)
        self.zero = self.scale == 0.0
        if self.zero:
            self.norm = 0.0
        else:
            acc = 0.0
            for t in self.xs:
                v = _fp64(t).reshape(-1) / self.scale
                acc += float(torch.dot(v, v))
            self.norm = math.sqrt(acc)

    def chunk(self, i: int) -> torch.Tensor:
        """FP64 chunk ``i`` of the unit vector."""
        return (_fp64(self.xs[i]).reshape(-1) / self.scale) / self.norm


def _lincomb_chunk(units: Sequence[_UnitVec], coeffs: Sequence[float], i: int, base: torch.Tensor | None = None) -> torch.Tensor:
    out = base.clone() if base is not None else None
    for u, c in zip(units, coeffs):
        if c == 0.0 or u.zero:
            continue
        term = c * u.chunk(i)
        out = term if out is None else out + term
    return out


def _chunk_sizes(xs: Sequence[torch.Tensor]) -> list[int]:
    return [t.numel() for t in xs]


def _orthogonal_singular_values(units: Sequence[_UnitVec], n_chunks: int, D: int) -> np.ndarray:
    """Singular values of U = [u_1..u_k] via a streaming CGS2 QR (exact-dependence aware).

    The residual norms are evaluated element-wise in FP64, so a residual of size ~1e-8 is
    resolved accurately (a Gram-matrix eigen-decomposition would square it into the noise).
    """
    k = len(units)
    if k == 0:
        return np.zeros(0)
    # q_j = sum_i C[j, i] u_i (coefficient-space orthonormal basis), R = upper-triangular.
    C = np.zeros((k, k))
    R = np.zeros((k, k))
    basis: list[int] = []
    eps = np.finfo(float).eps
    for j in range(k):
        # w = u_j - sum_b <q_b, u_j> q_b, twice (CGS2).
        w = np.zeros(k)
        w[j] = 1.0
        for _ in range(2):
            proj = np.zeros(k)
            for b in basis:
                # <q_b, w> computed element-wise.
                acc = 0.0
                for i in range(n_chunks):
                    qb = _lincomb_chunk(units, C[b], i)
                    wi = _lincomb_chunk(units, w, i)
                    if qb is None or wi is None:
                        continue
                    acc += float(torch.dot(qb, wi))
                proj[b] = acc
            for b in basis:
                w = w - proj[b] * C[b]
                R[b, j] += proj[b]
        nrm2 = 0.0
        for i in range(n_chunks):
            wi = _lincomb_chunk(units, w, i)
            if wi is not None:
                nrm2 += float(torch.dot(wi, wi))
        nrm = math.sqrt(nrm2)
        # Exact (round-off level) dependence: the column adds no direction.
        if nrm <= 64.0 * eps * max(1.0, math.sqrt(D)) * max(1.0, float(np.abs(R[:, j]).sum())):
            R[j, j] = 0.0
            continue
        R[j, j] = nrm
        C[j] = w / nrm
        basis.append(j)
    return np.linalg.svd(R, compute_uv=False)


def project_cone_lists(
    h: Sequence[torch.Tensor],
    normals: Sequence[Sequence[torch.Tensor]],
    *,
    tol: float = 2e-10,
    rcond: float = 1e-13,
    ill_conditioning_ratio: float = 1e-6,
    moreau_tol: float = 1e-10,
    out_dtype: torch.dtype | None = None,
) -> ConeResult:
    """Project ``h`` (list of tensors) onto ``{x : <g_j, x> >= 0 for all j}``.

    ``normals`` is a list of K <= 3 list-vectors with the same structure as ``h``.  All math
    is FP64; the returned list is cast to ``out_dtype`` (default: each tensor's own dtype).
    Invalid shapes / K > 3 / bad tolerances are programmer errors (``ValueError``).
    Nonfinite data, ill-conditioned geometry or any failed check returns zeros, ``ok=False``.
    """
    h = list(h)
    normals = [list(g) for g in normals]
    k = len(normals)
    if k > 3:
        raise ValueError("project_cone supports at most three protected normals")
    if not (math.isfinite(tol) and tol > 0 and math.isfinite(rcond) and rcond > 0):
        raise ValueError("tolerances must be finite and positive")
    shapes = [tuple(t.shape) for t in h]
    for g in normals:
        if [tuple(t.shape) for t in g] != shapes:
            raise ValueError("every normal must have exactly the structure of h")
    D = sum(_chunk_sizes(h))
    n_chunks = len(h)
    zeros_k = np.zeros(k)

    def _cast(chunks: Sequence[torch.Tensor]) -> list[torch.Tensor]:
        res_out: list[torch.Tensor] = []
        for c, t in zip(chunks, h):
            dt = out_dtype or t.dtype
            dev = torch.device("cpu") if (dt == torch.float64 and t.device.type == "mps") else t.device
            res_out.append(c.reshape(t.shape).to(device=dev, dtype=dt))
        return res_out

    def failed(reason: str, sv: np.ndarray | None = None) -> ConeResult:
        return ConeResult(
            zeros_like_list(h, dtype=out_dtype), False, reason, zeros_k.copy(), {}, math.inf,
            sv if sv is not None else np.zeros(0),
        )

    if not list_all_finite(h) or not all(list_all_finite(g) for g in normals):
        return failed("nonfinite_input")
    hu = _UnitVec(h)
    if not math.isfinite(hu.scale) or not math.isfinite(hu.norm):
        return failed("unrepresentable_norm")
    units = [_UnitVec(g) for g in normals]
    if hu.zero:
        return ConeResult(_cast([_fp64(t).reshape(-1) for t in h]), True, "zero_input", zeros_k.copy(),
                          {"stationarity": 0.0, "primal": 0.0, "dual": 0.0, "complementarity": 0.0, "gap": 0.0, "moreau": 0.0},
                          0.0, np.zeros(0))
    live = [j for j in range(k) if not units[j].zero]
    if not live:
        return ConeResult(_cast([_fp64(t).reshape(-1) for t in h]), True, "no_constraints", zeros_k.copy(),
                          {"stationarity": 0.0, "primal": 0.0, "dual": 0.0, "complementarity": 0.0, "gap": 0.0, "moreau": 0.0},
                          0.0, np.zeros(0))

    # ---- SVD ill-conditioning guard -------------------------------------------------
    live_units = [units[j] for j in live]
    try:
        sv = _orthogonal_singular_values(live_units, n_chunks, D)
    except np.linalg.LinAlgError:
        return failed("linear_algebra_failure")
    if not np.all(np.isfinite(sv)):
        return failed("linear_algebra_failure", sv)
    eps = np.finfo(float).eps
    zero_rank_tol = 64 * eps * max(1.0, math.sqrt(D)) * sv[0]
    resolved = sv[sv > zero_rank_tol]
    if resolved.size and resolved[-1] < ill_conditioning_ratio * sv[0]:
        return failed("ill_conditioned_normals", sv)

    # ---- small FP64 system ------------------------------------------------------------
    Kmat = np.eye(k)
    b = np.zeros(k)
    for j in range(k):
        if units[j].zero:
            Kmat[j, j] = 0.0
    for i in range(n_chunks):
        a_i = hu.chunk(i)
        u_i = [units[j].chunk(i) if not units[j].zero else None for j in range(k)]
        for j in live:
            b[j] += float(torch.dot(u_i[j], a_i))
            for l in live:
                if l > j:
                    v = float(torch.dot(u_i[j], u_i[l]))
                    Kmat[j, l] += v
                    Kmat[l, j] += v
    # Diagonal of a unit vector's Gram is 1 by construction (up to round-off, recompute).
    for j in live:
        acc = 0.0
        for i in range(n_chunks):
            c = units[j].chunk(i)
            acc += float(torch.dot(c, c))
        Kmat[j, j] = acc
    if not (np.all(np.isfinite(Kmat)) and np.all(np.isfinite(b))):
        return failed("nonfinite_gram", sv)

    # ---- active-set dual QP over all 2^|live| subsets ------------------------------------
    candidates: list[tuple[float, np.ndarray, float, tuple[int, ...]]] = []
    try:
        for n_active in range(len(live) + 1):
            for active_t in combinations(live, n_active):
                active = list(active_t)
                lam = np.zeros(k)
                if active:
                    Ka = Kmat[np.ix_(active, active)]
                    la = np.linalg.lstsq(Ka, -b[active], rcond=rcond)[0]
                    if not np.all(np.isfinite(la)) or np.min(la) < -tol:
                        continue
                    lam[active] = np.maximum(la, 0.0)
                slack = b + Kmat @ lam  # U^T x for x = a + U lam
                xnorm2 = 1.0 + 2.0 * float(b @ lam) + float(lam @ Kmat @ lam)
                if not (np.all(np.isfinite(slack)) and math.isfinite(xnorm2)):
                    continue
                complementarity = float(np.max(np.abs(lam * slack))) if k else 0.0
                primal = max(0.0, -float(np.min(slack[live])))
                objective = 0.5 * float(lam @ Kmat @ lam)
                dual_value = -0.5 * float(lam @ Kmat @ lam) - float(b @ lam)
                gap = abs(objective - dual_value)
                err = max(complementarity, primal, gap)
                if err > tol or xnorm2 > (1.0 + tol) ** 2:
                    continue
                candidates.append((objective, lam, err, active_t))
    except np.linalg.LinAlgError:
        return failed("linear_algebra_failure", sv)
    if not candidates:
        return failed("no_verified_kkt_candidate", sv)
    _, lam, _, active_t = min(candidates, key=lambda c: c[0])

    # ---- materialize x = a + U lam (unit scale) and verify the *actual* vector -----------
    x_chunks: list[torch.Tensor] = []
    for i in range(n_chunks):
        xi = _lincomb_chunk(units, lam.tolist(), i, base=hu.chunk(i))
        x_chunks.append(xi)
    xn = math.sqrt(sum(float(torch.dot(c, c)) for c in x_chunks))
    # Ceiling-only round-off backstop (never rescales up).
    if xn > 1.0:
        x_chunks = [c / xn for c in x_chunks]
    slack = np.zeros(k)
    stat2 = 0.0
    moreau = 0.0
    for i in range(n_chunks):
        a_i = hu.chunk(i)
        resid = x_chunks[i] - a_i
        ulam = _lincomb_chunk(units, lam.tolist(), i)
        if ulam is not None:
            r = resid - ulam
            stat2 += float(torch.dot(r, r))
        else:
            stat2 += float(torch.dot(resid, resid))
        moreau += float(torch.dot(x_chunks[i], a_i - x_chunks[i]))
        for j in live:
            slack[j] += float(torch.dot(units[j].chunk(i), x_chunks[i]))
    xn_final = math.sqrt(sum(float(torch.dot(c, c)) for c in x_chunks))
    kkt = {
        "stationarity": math.sqrt(stat2),
        "primal": max(0.0, -float(np.min(slack[live]))),
        "dual": max(0.0, -float(np.min(lam))) if k else 0.0,
        "complementarity": float(np.max(np.abs(lam * slack))) if k else 0.0,
        "gap": abs(0.5 * float(lam @ Kmat @ lam) - (-0.5 * float(lam @ Kmat @ lam) - float(b @ lam))),
        "moreau": abs(moreau),
    }
    err = max(kkt["stationarity"], kkt["primal"], kkt["dual"], kkt["complementarity"], kkt["gap"])
    if (
        not all(bool(torch.isfinite(c).all()) for c in x_chunks)
        or err > 4 * tol
        or kkt["moreau"] > moreau_tol
        or xn_final > 1.0 + 4e-15
    ):
        return failed("final_verification_failed", sv)
    hn = hu.scale * hu.norm
    with np.errstate(over="ignore", invalid="ignore"):
        dual = hn * lam
    if not np.all(np.isfinite(dual)):
        return failed("unrepresentable_multiplier", sv)
    # Scale back to the caller's units: p = ||h|| x, computed as (x * norm) * scale.
    p_chunks = [(c * hu.norm) * hu.scale for c in x_chunks]
    if not all(bool(torch.isfinite(c).all()) for c in p_chunks):
        return failed("unrepresentable_output", sv)
    out = _cast(p_chunks)
    # Post-cast check (dtype round-off may perturb active constraints at ~eps_dtype).
    if any(t.dtype != torch.float64 for t in out):
        out_eps = max(float(torch.finfo(t.dtype).eps) for t in out if t.is_floating_point())
        hn_out = list_norm(out)
        for j in live:
            s = list_dot(units[j].xs, out, sx=units[j].scale * units[j].norm, sy=1.0)
            if s < -64 * out_eps * max(1.0, math.sqrt(D)) * max(hn_out, 1e-300):
                return failed("post_cast_verification_failed", sv)
    return ConeResult(out, True, "projected", dual, kkt, max(err, kkt["moreau"]), sv, tuple(active_t))


def project_cone(h: torch.Tensor, G: torch.Tensor, **kw: Any) -> ConeResult:
    """Flat API: ``h`` of shape (D,), ``G`` of shape (D, K) with K <= 3 columns."""
    if not isinstance(h, torch.Tensor):
        h = torch.as_tensor(np.asarray(h, dtype=np.float64))
    if not isinstance(G, torch.Tensor):
        G = torch.as_tensor(np.asarray(G, dtype=np.float64))
    if h.dim() != 1 or G.dim() != 2 or G.shape[0] != h.numel():
        raise ValueError("expected h=(D,), G=(D,K)")
    res = project_cone_lists([h], [[G[:, j]] for j in range(G.shape[1])], **kw)
    res.vector = res.vector[0]
    return res


def radial_ceiling(h: Sequence[torch.Tensor], allowance: float) -> tuple[GradList, float]:
    """Ceiling-only radial clip ``||h|| <= allowance`` (positive scaling keeps cone signs)."""
    n = list_norm(h)
    if not math.isfinite(n) or allowance <= 0.0:
        return [torch.zeros_like(t) for t in h], 0.0
    if n <= allowance:
        return [t.clone() for t in h], 1.0
    f = allowance / n
    # Rounding can leave ||f h|| a hair above allowance; nudge down by a few ulps.
    f *= 1.0 - 8 * np.finfo(float).eps
    out = [t * f for t in h]
    while list_norm(out) > allowance and f > 0:
        f *= 1.0 - 1e-12
        out = [t * f for t in h]
    return out, f


# ======================================================================================
# Loss ledger
# ======================================================================================
@dataclass
class LedgerEntry:
    loss_id: str
    owner: str  # "core:<group>", "protected:<name>" or "F1".."F8"
    route: str
    pairing_type: str
    base_or_auxiliary: str  # "core" | "auxiliary" | "controller" | "diagnostic"
    raw_value: float
    standardization_scale: float = 1.0
    scalar_coefficient: float = 1.0
    valid_event_count: int = 0
    reference_source_ids: tuple[str, ...] = ()
    event_class: str = ""
    intended_parameter_groups: tuple[str, ...] = ()
    implementation_hash: str = ""
    effective_family_allocation: float | None = None
    gradient_space: str = "parameter"
    gradient_norm_before: float | None = None
    gradient_norm_after: float | None = None
    controller_version: str = CONTROLLER_VERSION
    note: str = ""


class UnregisteredLossError(RuntimeError):
    pass


class GradientBypassError(RuntimeError):
    pass


class LossLedger:
    """Registry of every scalar that can produce a generator gradient, plus controller values.

    Loss tensors are only reachable for backward through ``tensor(loss_id)``; aggregation
    helpers sum *registered* pieces only, so there is no ``total += regularizer`` path.
    """

    def __init__(self, controller_version: str = CONTROLLER_VERSION):
        self.controller_version = controller_version
        self.entries: dict[str, LedgerEntry] = {}
        self._tensors: dict[str, torch.Tensor] = {}
        self.scalars: dict[str, float] = {}
        self.events: list[dict[str, Any]] = []

    # -- registration ---------------------------------------------------------------
    def register(self, loss_id: str, scalar: torch.Tensor, *, owner: str, route: str = "", pairing_type: str = "",
                 base_or_auxiliary: str | None = None, **meta: Any) -> torch.Tensor:
        if loss_id in self.entries:
            raise ValueError(f"loss_id {loss_id!r} registered twice (each component has exactly one owner)")
        if not isinstance(scalar, torch.Tensor) or scalar.numel() != 1:
            raise ValueError(f"loss {loss_id!r} must be a scalar tensor")
        if base_or_auxiliary is None:
            base_or_auxiliary = "auxiliary" if owner in NOMINAL_FAMILY_SHARES else "core"
        if base_or_auxiliary == "auxiliary" and owner not in NOMINAL_FAMILY_SHARES:
            raise ValueError(f"auxiliary loss {loss_id!r} must be owned by a family F1..F8, got {owner!r}")
        raw = float(scalar.detach().item())
        self.entries[loss_id] = LedgerEntry(
            loss_id=loss_id, owner=owner, route=str(route), pairing_type=str(pairing_type),
            base_or_auxiliary=base_or_auxiliary, raw_value=raw, controller_version=self.controller_version, **meta,
        )
        self._tensors[loss_id] = scalar.reshape(())
        return scalar

    def record_scalar(self, name: str, value: float) -> None:
        self.scalars[name] = float(value)

    def record_event(self, kind: str, **info: Any) -> None:
        self.events.append({"kind": kind, **info})

    # -- access ---------------------------------------------------------------------
    def tensor(self, loss_id: str) -> torch.Tensor:
        if loss_id not in self._tensors:
            raise UnregisteredLossError(loss_id)
        return self._tensors[loss_id]

    def ids_for(self, owner_prefix: str) -> list[str]:
        return [k for k, e in self.entries.items() if e.owner == owner_prefix or e.owner.startswith(owner_prefix + ":")]

    def sum_owned(self, owner: str) -> torch.Tensor | None:
        ids = [k for k, e in self.entries.items() if e.owner == owner]
        if not ids:
            return None
        tot = None
        for k in ids:
            e = self.entries[k]
            t = self._tensors[k] * (e.scalar_coefficient / e.standardization_scale)
            tot = t if tot is None else tot + t
        return tot

    def core_loss(self) -> torch.Tensor | None:
        ids = [k for k, e in self.entries.items() if e.base_or_auxiliary == "core"]
        tot = None
        for k in ids:
            e = self.entries[k]
            t = self._tensors[k] * (e.scalar_coefficient / e.standardization_scale)
            tot = t if tot is None else tot + t
        return tot

    def protected_loss(self, name: str) -> torch.Tensor | None:
        """Protected objective = all core pieces whose owner is ``core:<name>``."""
        return self.sum_owned(f"core:{name}")

    def family_losses(self) -> dict[str, torch.Tensor]:
        out = {}
        for f in NOMINAL_FAMILY_SHARES:
            t = self.sum_owned(f)
            if t is not None:
                out[f] = t
        return out

    def assert_complete(self, emitted_ids: Iterable[str]) -> None:
        missing = sorted(set(emitted_ids) - set(self.entries))
        if missing:
            raise UnregisteredLossError(f"unregistered loss paths: {missing}")

    def set_gradient_norms(self, owner: str, before: float, after: float | None = None) -> None:
        for e in self.entries.values():
            if e.owner == owner:
                e.gradient_norm_before = before
                e.gradient_norm_after = after

    def to_json(self) -> str:
        return json.dumps(
            {"controller_version": self.controller_version,
             "entries": [asdict(e) for e in self.entries.values()],
             "scalars": self.scalars, "events": self.events},
            default=str, sort_keys=True,
        )


# ======================================================================================
# Gradient helpers
# ======================================================================================
def all_generator_grads(loss: torch.Tensor | None, params: Sequence[torch.Tensor], *, retain_graph: bool = True,
                        require_connected: bool = False) -> GradList:
    """Zero-filled gradient of ``loss`` w.r.t. the exact parameter union ``params``.

    Uses ``torch.autograd.grad`` (never ``.backward()``), so no gradient can reach
    ``param.grad`` without passing through the controller.  A disconnected required path
    raises instead of silently returning zeros.
    """
    if loss is None:
        if require_connected:
            raise GradientBypassError("required loss is missing")
        return zeros_like_list(params)
    if not loss.requires_grad:
        if require_connected:
            raise GradientBypassError("required loss is disconnected from the generator graph")
        return zeros_like_list(params)
    grads = torch.autograd.grad(loss, list(params), retain_graph=retain_graph, allow_unused=True)
    if require_connected and all(g is None for g in grads):
        raise GradientBypassError("required loss is disconnected from every trainable parameter")
    return [torch.zeros_like(p) if g is None else g.detach() for p, g in zip(params, grads)]


class GradientAccumulator:
    """Accumulates per-objective gradient lists across microbatches (before control).

    ``finalize`` applies AMP unscaling and an optional cross-worker reduction hook
    (e.g. ``torch.distributed.all_reduce``) consistently to every named objective.
    """

    def __init__(self, params: Sequence[torch.Tensor]):
        self.params = list(params)
        self.sums: dict[str, GradList] = {}
        self.support: dict[str, float] = {}
        self.n_micro = 0

    def add(self, name: str, grads: Sequence[torch.Tensor], support: float | None = None) -> None:
        if name not in self.sums:
            self.sums[name] = [g.detach().clone() for g in grads]
        else:
            for acc, g in zip(self.sums[name], grads, strict=True):
                acc.add_(g.detach())
        if support is not None:
            self.support[name] = self.support.get(name, 0.0) + float(support)

    def end_microbatch(self) -> None:
        self.n_micro += 1

    def finalize(self, *, amp_scale: float = 1.0, mean_over_micro: bool = True,
                 reduce_fn: Callable[[torch.Tensor], None] | None = None) -> dict[str, GradList]:
        denom = amp_scale * (max(self.n_micro, 1) if mean_over_micro else 1)
        out = {}
        for name in sorted(self.sums):  # deterministic order across ranks
            gl = [g / denom for g in self.sums[name]]
            if reduce_fn is not None:
                for g in gl:
                    reduce_fn(g)
            out[name] = gl
        return out


# ======================================================================================
# Controller scalars and the earned rho schedule
# ======================================================================================
@dataclass
class FamilyControl:
    """Five decoupled, detached controller scalars for one family (all in [0, 1])."""

    q: float  # nominal share (fixed by documented experiment)
    alpha: float = 1.0  # dev-evaluated trust
    r: float = 1.0  # reliability / VIF / channel invariance
    v: float = 1.0  # valid batch support
    s: float = 1.0  # calibrated split-half dead-zone deficit (need)
    disabled_reason: str = ""

    def coefficient(self) -> float:
        return self.q * self.alpha * self.r * self.v * self.s

    def validate(self, name: str) -> None:
        for k in ("q", "alpha", "r", "v", "s"):
            val = getattr(self, k)
            if not (isinstance(val, (int, float)) and math.isfinite(val) and 0.0 <= val <= 1.0):
                raise ValueError(f"{name}.{k}={val!r} must be a finite value in [0, 1]")
        if self.q > MAX_FAMILY_SHARE + 1e-12:
            raise ValueError(f"{name}.q={self.q} exceeds the {MAX_FAMILY_SHARE} nominal cap")


def need_from_deficit(deficit: float, noise_floor: float, width: float = 1.0) -> float:
    """Calibrated dead-zone need s_f: 0 inside the split-half human noise floor, ramps to 1."""
    if not (math.isfinite(deficit) and math.isfinite(noise_floor)) or width <= 0:
        return 0.0
    return float(min(1.0, max(0.0, (abs(deficit) - noise_floor) / width)))


def support_from_count(valid_events: float, min_support: float) -> float:
    """Valid-support factor v_f in [0, 1] (zero below the minimum count, never inflated)."""
    if min_support <= 0:
        return 1.0 if valid_events > 0 else 0.0
    if valid_events < min_support:
        return 0.0
    return 1.0


class RhoSchedule:
    """Earned global auxiliary budget rho(t): 0.0 -> 0.05 -> 0.10 -> 0.15.

    Steps up one level only when WER, anchor loss and the frozen-sentinel transfer ratio
    T >= ``transfer_min`` all pass; halves (floor ``floor``) on any failure.
    """

    def __init__(self, levels: Sequence[float] = (0.0, 0.05, 0.10, 0.15), transfer_min: float = 0.5,
                 floor: float = 0.02, rho0: float | None = None):
        self.levels = tuple(float(x) for x in levels)
        if list(self.levels) != sorted(self.levels) or self.levels[0] < 0:
            raise ValueError("levels must be nondecreasing and nonnegative")
        self.transfer_min = transfer_min
        self.floor = floor
        self.rho = self.levels[0] if rho0 is None else float(rho0)
        self.history: list[dict[str, Any]] = []

    def evaluate(self, *, wer_ok: bool, anchor_ok: bool, transfer_ratio: float | None) -> float:
        t_ok = transfer_ratio is not None and math.isfinite(transfer_ratio) and transfer_ratio >= self.transfer_min
        passed = bool(wer_ok) and bool(anchor_ok) and t_ok
        old = self.rho
        if passed:
            higher = [lv for lv in self.levels if lv > self.rho + 1e-15]
            self.rho = higher[0] if higher else self.rho
        else:
            self.rho = max(self.rho / 2.0, self.floor) if self.rho > 0 else 0.0
        self.history.append({"from": old, "to": self.rho, "passed": passed, "wer_ok": bool(wer_ok),
                             "anchor_ok": bool(anchor_ok), "transfer_ratio": transfer_ratio})
        return self.rho


# ======================================================================================
# Full-parameter budget controller
# ======================================================================================
@dataclass
class ControllerStep:
    total: GradList  # g_0 + h*, to be written into param.grad
    h: GradList  # final auxiliary vector
    ok: bool
    skip_step: bool
    reason: str
    diagnostics: dict[str, Any] = field(default_factory=dict)


# ======================================================================================
# Opt-in Gram-matrix controller path (``FullParameterBudgetController(gram=True)``)
# ======================================================================================
# Everything ``combine`` needs is a function of the K x K Gram matrix of the K gradient vectors
# {g0, protected normals, family gradients}: norms, h_raw = sum_f w_f g_f, the cone projection
# x = h + sum_j mu_j n_j (a linear combination of the same vectors), the radial ceiling and the cosines.
# Parameter-sized work is therefore reduced to (i) building one [K, D] float32 matrix on the device,
# (ii) one chunked Gram product, (iii) two [K]@[K,D] products that form ``h*`` and ``g0 + h*``.
# Only the K x K Gram ever reaches the host; the small cone problem is solved there in float64.
#
# Precision / error model (all quantities are relative to the vectors' norms, i.e. |dG_ij| <= e * ||v_i|| ||v_j||):
#   fp64 mode (CPU/CUDA): chunks of m = 8192 elements promoted to float64, per-chunk Gram, chunk sums in float64.
#       rigorous worst case e = m * 2^-53 + (#chunks) * 2^-53  ~ 1e-12; measured 2e-13 on adversarial near-parallel, 1e-8..1e6-scaled sets
#   fp32 mode (MPS has no float64): chunks of m = 512 elements accumulated in float32, groups of 16 chunk-Grams summed in
#       float32 on the device, remaining sums on the host in float64.
#       rigorous worst case e = (m + 16) * 2^-24 ~ 3.2e-5 ; typical ~ sqrt(m) * 2^-24 ~ 1.4e-6.  We use e = 5e-6 as the
#       *operating* bound; measured 2e-8 on the same adversarial sets (tests/test_hvo6_controller_gram.py::test_gram_error_bounds).
# Rows are scaled by an exact power of two (max|v| in [0.5, 1)) before the product, so the float32 product can neither
# overflow nor underflow, and the scaling is bit-exact.
_GRAM_PAD = 8192
_GRAM_M = {"fp64": 8192, "fp32": 512}
_GRAM_BLOCK = 1 << 18
_GRAM_ERR = {"fp64": 1e-12, "fp32": 5e-6}
_GRAM_AMP_MAX = {"fp64": 1e6, "fp32": 20.0}   # max error amplification A = sum_k |c_k| ||v_k|| / ||h*|| before falling back


def _gram_resolve_mode(precision: str, device: torch.device) -> str:
    if precision not in ("auto", "fp64", "fp32"):
        raise ValueError("gram_precision must be one of auto|fp64|fp32")
    if precision == "auto":
        return "fp32" if device.type == "mps" else "fp64"
    if precision == "fp64" and device.type == "mps":
        raise ValueError("MPS has no float64: use gram_precision='fp32' (or 'auto')")
    return precision


@torch.no_grad()
def gram_flatten(vectors: Sequence[Sequence[torch.Tensor]]) -> tuple[torch.Tensor, int]:
    """Stack K gradient lists into one zero-padded ``[K, Dp]`` float32 matrix on their own device (no host transfer)."""
    K = len(vectors)
    D = sum(t.numel() for t in vectors[0])
    Dp = -(-D // _GRAM_PAD) * _GRAM_PAD
    F = torch.zeros(K, Dp, dtype=torch.float32, device=vectors[0][0].device)
    for k, v in enumerate(vectors):
        torch.cat([t.detach().reshape(-1).to(torch.float32) for t in v], out=F[k, :D])
    return F, D


@torch.no_grad()
def gram_row_stats(F: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    """(finite[K] bool, max|v|[K]) -- one small device->host transfer."""
    fin = torch.isfinite(F).all(dim=1)
    mx = torch.maximum(F.amax(dim=1), -F.amin(dim=1))
    out = torch.stack([fin.to(torch.float32), mx]).cpu().numpy()
    return out[0] > 0.5, out[1].astype(np.float64)


@torch.no_grad()
def gram_matrix(F: torch.Tensor, mode: str) -> np.ndarray:
    """Gram ``F F^T`` of the (already power-of-two scaled) rows as a host float64 ``[K, K]`` array."""
    K, Dp = F.shape
    m = _GRAM_M[mode]
    if mode == "fp64":
        G = torch.zeros(K, K, dtype=torch.float64, device=F.device)
        for s in range(0, Dp, _GRAM_BLOCK):
            blk = F[:, s:s + _GRAM_BLOCK].to(torch.float64).reshape(K, -1, m)
            G += torch.einsum("kbm,lbm->bkl", blk, blk).sum(0)
        return G.cpu().numpy()
    blk = F.reshape(K, -1, m)
    gc = torch.einsum("kcm,lcm->ckl", blk, blk)                      # [nch, K, K] float32, per-chunk
    gc = gc.reshape(-1, 16, K, K).sum(1)                              # float32 group sums (nch is a multiple of 16)
    return gc.cpu().to(torch.float64).sum(0).numpy()


@torch.no_grad()
def gram_combine(F: torch.Tensor, coefs: np.ndarray, mode: str) -> torch.Tensor:
    """``coefs[m] @ F`` -> ``[M, Dp]`` float32 on the device of ``F`` (``coefs`` are host float64 ``[M, K]``).

    fp64 mode forms each block of 2^18 columns in float64 and rounds once (error ~ one float32 rounding, like the reference's
    float64 -> float32 cast; the float64 transient is block-sized, never parameter-sized).  fp32 mode (MPS) accumulates in
    float32: relative error <= 2^-24 * A with A = sum_k |c_k| ||v_k|| / ||h*|| (the controller enforces A <= 20)."""
    M, K = coefs.shape
    dev = F.device
    if mode == "fp64":
        c = torch.tensor(coefs, dtype=torch.float64, device=dev)
        out = torch.empty(M, F.shape[1], dtype=torch.float32, device=dev)
        for s in range(0, F.shape[1], _GRAM_BLOCK):
            out[:, s:s + _GRAM_BLOCK] = (c @ F[:, s:s + _GRAM_BLOCK].to(torch.float64)).to(torch.float32)
        return out
    return torch.tensor(coefs, dtype=torch.float32, device=dev) @ F


def _pow2_scale(mx: float) -> tuple[float, float]:
    """(scale, 1/scale) with scale = 2^e, mx/scale in [0.5, 1); (0, 1) for an all-zero vector."""
    if mx == 0.0:
        return 0.0, 1.0
    _, e = math.frexp(mx)
    return math.ldexp(1.0, e), math.ldexp(1.0, -e)


def _cone_solve_gram(Kmat: np.ndarray, b: np.ndarray, live: list[int], tol: float, rcond: float):
    """Active-set dual QP over all subsets of ``live`` exactly as in ``project_cone_lists`` (same formulas, same tie-breaks).

    Returns ``(lam, active, ok)``.  ``Kmat`` is the unit-normal Gram (diag 1 for live normals), ``b = <u_j, h/|h|>``.
    """
    k = len(b)
    candidates = []
    for n_active in range(len(live) + 1):
        for active_t in combinations(live, n_active):
            active = list(active_t)
            lam = np.zeros(k)
            if active:
                Ka = Kmat[np.ix_(active, active)]
                la = np.linalg.lstsq(Ka, -b[active], rcond=rcond)[0]
                if not np.all(np.isfinite(la)) or np.min(la) < -tol:
                    continue
                lam[active] = np.maximum(la, 0.0)
            slack = b + Kmat @ lam
            xnorm2 = 1.0 + 2.0 * float(b @ lam) + float(lam @ Kmat @ lam)
            if not (np.all(np.isfinite(slack)) and math.isfinite(xnorm2)):
                continue
            complementarity = float(np.max(np.abs(lam * slack))) if k else 0.0
            primal = max(0.0, -float(np.min(slack[live])))
            objective = 0.5 * float(lam @ Kmat @ lam)
            dual_value = -0.5 * float(lam @ Kmat @ lam) - float(b @ lam)
            gap = abs(objective - dual_value)
            err = max(complementarity, primal, gap)
            if err > tol or xnorm2 > (1.0 + tol) ** 2:
                continue
            candidates.append((objective, lam, err, active_t))
    if not candidates:
        return None
    _, lam, _, active_t = min(candidates, key=lambda c: c[0])
    return lam, active_t


class FullParameterBudgetController:
    """Budgeted, projected auxiliary-gradient controller over the full trainable union.

    Call ``combine`` with *accumulated, unscaled and reduced* gradients.  ``apply`` writes
    ``g_0 + h*`` into ``param.grad`` and refuses if anything else already wrote a gradient.
    """

    #: Hard contract: surviving families are never renormalized.  Do not change.
    renormalize_active_families: bool = False

    def __init__(
        self,
        params: Iterable[torch.Tensor],
        *,
        shares: Mapping[str, float] | None = None,
        rho: float | RhoSchedule = 0.0,
        anchor_floor: float = 1e-8,
        d_min: Mapping[str, float] | float = 1e-6,
        ema_decay: float = 0.98,
        max_trust_step: float = 0.05,
        cone_tol: float = 2e-10,
        ledger: LossLedger | None = None,
        gram: bool = False,
        gram_precision: str = "auto",
    ):
        if self.renormalize_active_families is not False:
            raise ValueError("renormalize_active_families must stay False (missing budget stays unused)")
        self.params = [p for p in params if p.requires_grad]
        ids = {id(p) for p in self.params}
        if len(ids) != len(self.params):
            raise ValueError("duplicate parameter tensors in the controller union")
        shares = dict(NOMINAL_FAMILY_SHARES if shares is None else shares)
        if sum(shares.values()) > 1.0 + 1e-9:
            raise ValueError("nominal shares must sum to <= 1")
        self.families: dict[str, FamilyControl] = {f: FamilyControl(q=float(q)) for f, q in shares.items()}
        for f, fc in self.families.items():
            fc.validate(f)
        self.schedule = rho if isinstance(rho, RhoSchedule) else None
        self._rho_fixed = None if isinstance(rho, RhoSchedule) else float(rho)
        self.anchor_floor = float(anchor_floor)
        self.d_min = {f: float(d_min[f] if isinstance(d_min, Mapping) else d_min) for f in self.families}
        self.ema_decay = float(ema_decay)
        self.ema_norm: dict[str, float | None] = {f: None for f in self.families}
        self.max_trust_step = float(max_trust_step)
        self.cone_tol = cone_tol
        self.ledger = ledger
        self.trust_log: list[dict[str, Any]] = []
        self.step_count = 0
        # opt-in Gram path (default OFF; the reference path below is untouched and authoritative)
        self.gram = bool(gram)
        self._gram_mode = _gram_resolve_mode(gram_precision, self.params[0].device) if (self.gram and self.params) else "fp64"
        self.gram_stats: dict[str, Any] = {"calls": 0, "fallbacks": 0, "reasons": {}}

    def __setattr__(self, key: str, value: Any) -> None:
        if key == "renormalize_active_families" and value is not False:
            raise ValueError("renormalize_active_families must stay False")
        super().__setattr__(key, value)

    # -- controller scalars ---------------------------------------------------------------
    @property
    def rho(self) -> float:
        return self.schedule.rho if self.schedule is not None else float(self._rho_fixed)

    def set_rho(self, rho: float) -> None:
        if self.schedule is not None:
            raise RuntimeError("rho is owned by the RhoSchedule")
        if not (math.isfinite(rho) and rho >= 0):
            raise ValueError("rho must be finite and >= 0")
        self._rho_fixed = float(rho)

    def set_step_factors(self, *, reliability: Mapping[str, float] | None = None, support: Mapping[str, float] | None = None,
                         need: Mapping[str, float] | None = None) -> None:
        """Per-step detached factors r_f, v_f, s_f.  Families not listed keep their value."""
        for attr, m in (("r", reliability), ("v", support), ("s", need)):
            for f, val in (m or {}).items():
                fc = self.families[f]
                val = float(val)
                if not (math.isfinite(val) and 0.0 <= val <= 1.0):
                    raise ValueError(f"{f}.{attr}={val} outside [0, 1]")
                setattr(fc, attr, val)

    def update_trust(self, deltas: Mapping[str, float], *, evidence_split: str, reason: str = "") -> dict[str, float]:
        """Dev-evaluated trust change, at most +/- ``max_trust_step`` per evaluation.

        ``evidence_split`` must be ``"controller_dev"`` -- trust is never rewarded by the
        training loss (or tuned on the sealed test set).
        """
        if evidence_split != "controller_dev":
            raise ValueError(f"trust may only be updated from controller_dev evidence, not {evidence_split!r}")
        out = {}
        for f, d in deltas.items():
            fc = self.families[f]
            if not math.isfinite(d):
                raise ValueError("nonfinite trust delta")
            step = max(-self.max_trust_step, min(self.max_trust_step, float(d)))
            old = fc.alpha
            fc.alpha = float(min(1.0, max(0.0, old + step)))
            out[f] = fc.alpha
            self.trust_log.append({"family": f, "from": old, "to": fc.alpha, "requested": d, "reason": reason})
        return out

    def disable_family(self, family: str, reason: str) -> None:
        """Immediate disable for nonfinite gradients / confirmed critical failures."""
        fc = self.families[family]
        self.trust_log.append({"family": family, "from": fc.alpha, "to": 0.0, "requested": None, "reason": reason})
        fc.alpha = 0.0
        fc.disabled_reason = reason

    def coefficients(self) -> dict[str, float]:
        return {f: fc.coefficient() for f, fc in self.families.items()}

    def budget(self) -> float:
        """B = sum_f c_f <= 1.  NEVER used as a divisor."""
        B = sum(self.coefficients().values())
        assert B <= 1.0 + 1e-9
        return B

    # -- core algorithm -----------------------------------------------------------------
    def _zero_fill(self, grads: Sequence[torch.Tensor | None] | None) -> GradList:
        if grads is None:
            return zeros_like_list(self.params)
        grads = list(grads)
        if len(grads) != len(self.params):
            raise ValueError("gradient list does not match the controller's parameter union")
        out = []
        for p, g in zip(self.params, grads):
            if g is None:
                out.append(torch.zeros_like(p))
            else:
                if tuple(g.shape) != tuple(p.shape):
                    raise ValueError("gradient shape mismatch")
                out.append(g.detach())
        return out

    def combine(
        self,
        g0: Sequence[torch.Tensor | None],
        family_grads: Mapping[str, Sequence[torch.Tensor | None]],
        protected: Mapping[str, Sequence[torch.Tensor | None]] | None = None,
        *,
        update_ema: bool = True,
    ) -> ControllerStep:
        """Allocate without renormalizing, project onto the protected cone, apply ceiling."""
        if self.gram:
            gstep = self._combine_gram(g0, family_grads, protected, update_ema)
            if gstep is not None:
                return gstep
        self.step_count += 1
        g0l = self._zero_fill(g0)
        diag: dict[str, Any] = {"rho": self.rho, "controller_version": CONTROLLER_VERSION}
        zero_h = zeros_like_list(self.params)
        if not list_all_finite(g0l):
            # Fail closed before anything can corrupt optimizer moments or EMAs.
            self._log(diag, skip=True)
            return ControllerStep([torch.zeros_like(p) for p in self.params], zero_h, False, True, "nonfinite_core_gradient", diag)
        g0n = list_norm(g0l)
        diag["g0_norm"] = g0n
        coeff = self.coefficients()
        unknown = set(family_grads) - set(self.families)
        if unknown:
            raise ValueError(f"unknown families {sorted(unknown)}")

        # Families with nonfinite gradients are disabled immediately (no EMA/trust update).
        fam: dict[str, GradList] = {}
        for f, gl in family_grads.items():
            gl = self._zero_fill(gl)
            if not list_all_finite(gl):
                self.disable_family(f, "nonfinite_family_gradient")
                coeff[f] = 0.0
                diag.setdefault("nonfinite_families", []).append(f)
                continue
            fam[f] = gl
        B = sum(coeff.values())
        allowance = self.rho * B * g0n
        diag.update({"B": B, "allowance": allowance, "coefficients": coeff})

        if g0n < self.anchor_floor or self.rho == 0.0 or B == 0.0:
            reason = "small_anchor" if g0n < self.anchor_floor else ("rho_zero" if self.rho == 0.0 else "zero_budget")
            # EMA still tracks finite raw norms (it is a detached statistic).
            if update_ema:
                for f, gl in fam.items():
                    self._update_ema(f, list_norm(gl))
            diag["h_norm"] = 0.0
            self._log(diag, skip=False)
            return ControllerStep([g.clone() for g in g0l], zero_h, True, False, reason, diag)

        # Allocation h_f = rho ||g0|| c_f g_f / d_f, d_f = max(||g_f||, EMA, d_min).
        h_raw = zeros_like_list(self.params, dtype=torch.float64)
        sum_hf = 0.0
        diag["families"] = {}
        for f, gl in fam.items():
            nf = list_norm(gl)
            ema_prev = self.ema_norm[f]
            d_f = max(nf, ema_prev if ema_prev is not None else 0.0, self.d_min[f])
            if update_ema:
                self._update_ema(f, nf)
            c_f = coeff[f]
            if c_f == 0.0 or nf == 0.0:
                diag["families"][f] = {"norm": nf, "d": d_f, "c": c_f, "h_norm": 0.0}
                continue
            scale = self.rho * g0n * c_f / d_f
            for acc, g in zip(h_raw, gl):
                acc.add_(_fp64(g) * scale)
            hf_norm = scale * nf
            sum_hf += hf_norm
            diag["families"][f] = {"norm": nf, "d": d_f, "c": c_f, "h_norm": hf_norm}
        diag["sum_family_h_norm"] = sum_hf
        diag["h_raw_norm"] = list_norm(h_raw)

        # Intersection-cone projection: protected normals (content, auditory, complete core).
        normals: list[GradList] = []
        names: list[str] = []
        for name, gl in (protected or {}).items():
            gl = self._zero_fill(gl)
            if not list_all_finite(gl):
                self._log(diag, skip=False)
                return ControllerStep([g.clone() for g in g0l], zero_h, False, False, f"nonfinite_protected:{name}", diag)
            normals.append([_fp64(g) for g in gl])
            names.append(name)
        if "core" not in names:
            normals.append([_fp64(g) for g in g0l])
            names.append("core")
        if len(normals) > 3:
            raise ValueError("at most three protected normals (content, auditory, core)")
        res = project_cone_lists(h_raw, normals, tol=self.cone_tol, out_dtype=torch.float64)
        diag["cone"] = {"ok": res.ok, "reason": res.reason, "kkt_error": res.kkt_error, "active": res.active_set,
                        "protected": names}
        if not res.ok:
            diag["h_norm"] = 0.0
            self._log(diag, skip=False)
            return ControllerStep([g.clone() for g in g0l], zero_h, False, False, f"cone_failed:{res.reason}", diag)
        # Clip slightly inside allowance (1 - 2e-6) so FP32 cast never rounds hn above allowance*(1+1e-12)
        h_star, clip = radial_ceiling(res.vector, allowance * (1.0 - 2e-6))
        diag["radial_factor"] = clip

        # Final checks on the actual vector that will be written (in parameter dtype & device).
        h_final = [h.to(device=p.device, dtype=p.dtype) for h, p in zip(h_star, self.params)]
        hn = list_norm(h_final)
        ok = math.isfinite(hn) and hn <= allowance * (1 + 1e-12)
        min_cos = math.inf
        for name, n in zip(names, normals):
            nn_ = list_norm(n)
            if nn_ == 0 or hn == 0:
                continue
            c = list_dot(n, h_final) / (nn_ * hn)
            min_cos = min(min_cos, c)
            dtype_eps = max(float(torch.finfo(p.dtype).eps) for p in self.params)
            if c < -max(self.cone_tol, 64 * dtype_eps):
                ok = False
        diag["min_protected_cos"] = min_cos
        diag["h_norm"] = hn
        if not ok:
            diag["h_norm"] = 0.0
            self._log(diag, skip=False)
            return ControllerStep([g.clone() for g in g0l], zero_h, False, False, "final_check_failed", diag)
        total = [g + h for g, h in zip(g0l, h_final)]
        self._log(diag, skip=False)
        return ControllerStep(total, h_final, True, False, "ok", diag)

    def cached_family_weights(self, families: Iterable[str]) -> dict[str, float] | None:
        """Return `{f: c_f / max(ema_norm[f], d_min[f])}` if every active family has a finite EMA norm."""
        coeff = self.coefficients()
        out: dict[str, float] = {}
        for f in families:
            c_f = coeff.get(f, 0.0)
            if c_f <= 0.0:
                out[f] = 0.0
                continue
            ema_prev = self.ema_norm.get(f)
            if ema_prev is None or not math.isfinite(ema_prev):
                return None
            d_f = max(ema_prev, self.d_min[f])
            out[f] = float(c_f / d_f)
        return out

    def combine_preweighted(
        self,
        g0: Sequence[torch.Tensor | None],
        h_dir_grad: Sequence[torch.Tensor | None],
        protected: Mapping[str, Sequence[torch.Tensor | None]] | None = None,
    ) -> ControllerStep:
        """Fast-step projection on pre-weighted combined aux gradient `h_dir = sum_f (c_f / d_f) * g_f`.

        Enforces the EXACT same protected cone (`<n_j, h*> >= 0`) and radial ceiling (`||h*|| <= rho * B * ||g0||`)
        as :meth:`combine` while requiring only 1 auxiliary backward pass instead of `|F|` separate passes!
        Uses the GPU Gram fast path automatically when `self.gram=True`.
        """
        if self.gram:
            gstep = self._combine_preweighted_gram(g0, h_dir_grad, protected)
            if gstep is not None:
                return gstep
        self.step_count += 1
        g0l = self._zero_fill(g0)
        diag: dict[str, Any] = {"rho": self.rho, "controller_version": CONTROLLER_VERSION, "fast_preweighted": True}
        zero_h = zeros_like_list(self.params)
        if not list_all_finite(g0l):
            self._log(diag, skip=True)
            return ControllerStep([torch.zeros_like(p) for p in self.params], zero_h, False, True, "nonfinite_core_gradient", diag)
        g0n = list_norm(g0l)
        coeff = self.coefficients()
        B = sum(coeff.values())
        allowance = self.rho * B * g0n
        diag.update({"g0_norm": g0n, "B": B, "allowance": allowance, "coefficients": coeff})
        if g0n < self.anchor_floor or self.rho == 0.0 or B == 0.0:
            reason = "small_anchor" if g0n < self.anchor_floor else ("rho_zero" if self.rho == 0.0 else "zero_budget")
            diag["h_norm"] = 0.0
            self._log(diag, skip=False)
            return ControllerStep([g.clone() for g in g0l], zero_h, True, False, reason, diag)
        hdl = self._zero_fill(h_dir_grad)
        if not list_all_finite(hdl):
            diag["h_norm"] = 0.0
            self._log(diag, skip=False)
            return ControllerStep([g.clone() for g in g0l], zero_h, False, False, "nonfinite_preweighted_aux", diag)
        scale = self.rho * g0n
        h_raw = [_fp64(g) * scale for g in hdl]
        diag["h_raw_norm"] = list_norm(h_raw)

        normals: list[GradList] = []
        names: list[str] = []
        for name, gl in (protected or {}).items():
            gl = self._zero_fill(gl)
            if not list_all_finite(gl):
                self._log(diag, skip=False)
                return ControllerStep([g.clone() for g in g0l], zero_h, False, False, f"nonfinite_protected:{name}", diag)
            normals.append([_fp64(g) for g in gl])
            names.append(name)
        if "core" not in names:
            normals.append([_fp64(g) for g in g0l])
            names.append("core")
        if len(normals) > 3:
            raise ValueError("at most three protected normals (content, auditory, core)")
        res = project_cone_lists(h_raw, normals, tol=self.cone_tol, out_dtype=torch.float64)
        diag["cone"] = {"ok": res.ok, "reason": res.reason, "kkt_error": res.kkt_error, "active": res.active_set,
                        "protected": names}
        if not res.ok:
            diag["h_norm"] = 0.0
            self._log(diag, skip=False)
            return ControllerStep([g.clone() for g in g0l], zero_h, False, False, f"cone_failed:{res.reason}", diag)
        # Clip slightly inside allowance (1 - 2e-6) so FP32 cast never rounds hn above allowance*(1+1e-12)
        h_star, clip = radial_ceiling(res.vector, allowance * (1.0 - 2e-6))
        diag["radial_factor"] = clip

        h_final = [h.to(device=p.device, dtype=p.dtype) for h, p in zip(h_star, self.params)]
        hn = list_norm(h_final)
        ok = math.isfinite(hn) and hn <= allowance * (1 + 1e-12)
        min_cos = math.inf
        for name, n in zip(names, normals):
            nn_ = list_norm(n)
            if nn_ == 0 or hn == 0:
                continue
            c = list_dot(n, h_final) / (nn_ * hn)
            min_cos = min(min_cos, c)
            dtype_eps = max(float(torch.finfo(p.dtype).eps) for p in self.params)
            if c < -max(self.cone_tol, 64 * dtype_eps):
                ok = False
        diag["min_protected_cos"] = min_cos
        diag["h_norm"] = hn
        if not ok:
            diag["h_norm"] = 0.0
            self._log(diag, skip=False)
            return ControllerStep([g.clone() for g in g0l], zero_h, False, False, "final_check_failed", diag)
        total = [g + h for g, h in zip(g0l, h_final)]
        self._log(diag, skip=False)
        return ControllerStep(total, h_final, True, False, "ok", diag)

    # -- opt-in Gram path -------------------------------------------------------------------
    def _gram_fallback(self, reason: str) -> None:
        self.gram_stats["fallbacks"] += 1
        self.gram_stats["reasons"][reason] = self.gram_stats["reasons"].get(reason, 0) + 1
        return None

    @torch.no_grad()
    def _combine_gram(self, g0, family_grads, protected, update_ema: bool) -> "ControllerStep | None":
        """Gram-matrix implementation of :meth:`combine` (see the module section above for the error model).

        Handles the normal outcome and the benign early exits (``small_anchor``/``rho_zero``/``zero_budget``).  Anything
        unusual -- non-finite data, a rank-ambiguous or ill-conditioned normal set, a failed KKT/feasibility check, an
        error amplification above the mode's limit -- returns ``None`` *without having mutated any controller state*;
        ``combine`` then runs the reference path, which is authoritative.  Fallbacks are counted in ``gram_stats``.
        """
        self.gram_stats["calls"] += 1
        unknown = set(family_grads) - set(self.families)
        if unknown:
            raise ValueError(f"unknown families {sorted(unknown)}")
        mode, e_g = self._gram_mode, _GRAM_ERR[self._gram_mode]
        g0l = self._zero_fill(g0)
        fam_names = list(family_grads)
        cols: list[GradList] = [g0l]
        prot_raw = dict(protected or {})
        names = list(prot_raw)
        name_col: list[int] = []
        for name in names:
            if prot_raw[name] is g0:
                name_col.append(0)
            else:
                cols.append(self._zero_fill(prot_raw[name]))
                name_col.append(len(cols) - 1)
        if "core" not in names:
            names.append("core")
            name_col.append(0)
        if len(names) > 3:
            raise ValueError("at most three protected normals (content, auditory, core)")
        fam_col: dict[str, int] = {}
        for f in fam_names:
            cols.append(self._zero_fill(family_grads[f]))
            fam_col[f] = len(cols) - 1
        K = len(cols)
        F, D = gram_flatten(cols)
        finite, mx = gram_row_stats(F)
        if not finite.all():
            return self._gram_fallback("nonfinite_input")
        sc = np.array([_pow2_scale(m)[0] for m in mx])
        inv = np.array([_pow2_scale(m)[1] for m in mx])
        F.mul_(torch.tensor(inv, dtype=torch.float32, device=F.device)[:, None])
        G = gram_matrix(F, mode) * np.outer(sc, sc)
        if not np.all(np.isfinite(G)):
            return self._gram_fallback("nonfinite_gram")
        nrm = np.sqrt(np.maximum(np.diag(G), 0.0))

        diag: dict[str, Any] = {"rho": self.rho, "controller_version": CONTROLLER_VERSION}
        zero_h = zeros_like_list(self.params)
        g0n = float(nrm[0])
        diag["g0_norm"] = g0n
        coeff = self.coefficients()
        B = sum(coeff.values())
        allowance = self.rho * B * g0n
        diag.update({"B": B, "allowance": allowance, "coefficients": coeff})

        if g0n < self.anchor_floor or self.rho == 0.0 or B == 0.0:
            reason = "small_anchor" if g0n < self.anchor_floor else ("rho_zero" if self.rho == 0.0 else "zero_budget")
            self.step_count += 1
            if update_ema:
                for f in fam_names:
                    self._update_ema(f, float(nrm[fam_col[f]]))
            diag["h_norm"] = 0.0
            self._log(diag, skip=False)
            return ControllerStep([g.clone() for g in g0l], zero_h, True, False, reason, diag)

        # allocation h_raw = sum_f w_f g_f,  w_f = rho ||g0|| c_f / d_f
        w = np.zeros(K)
        sum_hf = 0.0
        diag["families"] = {}
        ema_updates: list[tuple[str, float]] = []
        for f in fam_names:
            nf = float(nrm[fam_col[f]])
            ema_prev = self.ema_norm[f]
            d_f = max(nf, ema_prev if ema_prev is not None else 0.0, self.d_min[f])
            ema_updates.append((f, nf))
            c_f = coeff[f]
            if c_f == 0.0 or nf == 0.0:
                diag["families"][f] = {"norm": nf, "d": d_f, "c": c_f, "h_norm": 0.0}
                continue
            scale = self.rho * g0n * c_f / d_f
            w[fam_col[f]] += scale
            hf_norm = scale * nf
            sum_hf += hf_norm
            diag["families"][f] = {"norm": nf, "d": d_f, "c": c_f, "h_norm": hf_norm}
        diag["sum_family_h_norm"] = sum_hf
        hn = math.sqrt(max(float(w @ G @ w), 0.0))
        diag["h_raw_norm"] = hn
        if not math.isfinite(hn) or (np.any(w != 0.0) and hn == 0.0):
            return self._gram_fallback("h_raw_degenerate")

        # intersection-cone projection from the Gram alone
        k = len(names)
        nn = [float(nrm[c]) for c in name_col]
        live = [j for j in range(k) if nn[j] > 0.0]
        if not np.any(w != 0.0):
            c_p = np.zeros(K)
            cone = {"ok": True, "reason": "zero_input", "kkt_error": 0.0, "active": (), "protected": names}
        elif not live:
            c_p = w.copy()
            cone = {"ok": True, "reason": "no_constraints", "kkt_error": 0.0, "active": (), "protected": names}
        else:
            Kmat = np.eye(k)
            for j in range(k):
                if j not in live:
                    Kmat[j, j] = 0.0
            b = np.zeros(k)
            for j in live:
                b[j] = float(G[name_col[j]] @ w) / (nn[j] * hn)
                for l in live:
                    if l > j:
                        Kmat[j, l] = Kmat[l, j] = G[name_col[j], name_col[l]] / (nn[j] * nn[l])
            ev = np.linalg.eigvalsh(Kmat[np.ix_(live, live)])
            if not np.all(np.isfinite(ev)) or ev[0] <= max(1e-12, len(live) * e_g) * ev[-1]:
                return self._gram_fallback("rank_ambiguous_or_ill_conditioned")
            sol = _cone_solve_gram(Kmat, b, live, self.cone_tol, 1e-13)
            if sol is None:
                return self._gram_fallback("no_verified_kkt_candidate")
            lam, active_t = sol
            xn = math.sqrt(max(1.0 + 2.0 * float(b @ lam) + float(lam @ Kmat @ lam), 0.0))
            sx = max(1.0, xn)
            slack = (b + Kmat @ lam) / sx
            moreau = abs((1.0 + float(b @ lam)) / sx - (xn / sx) ** 2)
            primal = max(0.0, -float(np.min(slack[live])))
            dual = max(0.0, -float(np.min(lam)))
            compl = float(np.max(np.abs(lam * slack)))
            gap = abs(float(lam @ Kmat @ lam) + float(b @ lam))
            err = max(primal, dual, compl, gap)
            if err > 4 * self.cone_tol or moreau > 1e-10 or xn / sx > 1.0 + 4e-15:
                return self._gram_fallback("cone_verification")
            c_p = w.copy()
            for j in live:
                c_p[name_col[j]] += lam[j] * hn / nn[j]
            c_p /= sx
            cone = {"ok": True, "reason": "projected", "kkt_error": max(err, moreau), "active": tuple(active_t),
                    "protected": names}
        diag["cone"] = cone

        # ceiling-only radial clip, then the same final checks as the reference (on the Gram-implied vector)
        pn = math.sqrt(max(float(c_p @ G @ c_p), 0.0))
        if not math.isfinite(pn) or allowance <= 0.0:
            return self._gram_fallback("ceiling_degenerate")
        if pn <= allowance * (1.0 - 2e-6):
            clip = 1.0
        else:
            clip = (allowance * (1.0 - 2e-6)) / pn
        diag["radial_factor"] = clip
        c_h = c_p * clip
        h_n = math.sqrt(max(float(c_h @ G @ c_h), 0.0))
        ok = math.isfinite(h_n) and h_n <= allowance * (1 + 1e-12)
        if h_n > allowance * (1.0 - 1e-6):
            # The reference measures ||h|| on its float32-rounded h* (relative perturbation ~1e-8) against allowance*(1+1e-12);
            # within 1e-6 of the ceiling its verdict depends on that rounding, so let it decide.
            return self._gram_fallback("near_allowance")
        min_cos = math.inf
        dtype_eps = max(float(torch.finfo(p.dtype).eps) for p in self.params)
        for j in range(k):
            if nn[j] == 0 or h_n == 0:
                continue
            c = float(G[name_col[j]] @ c_h) / (nn[j] * h_n)
            min_cos = min(min_cos, c)
            if c < -max(self.cone_tol, 64 * dtype_eps):
                ok = False
        if not ok:
            return self._gram_fallback("final_check")
        amp = float(np.sum(np.abs(c_h) * nrm) / h_n) if h_n > 0 else 0.0
        if amp > _GRAM_AMP_MAX[mode]:
            return self._gram_fallback("error_amplification")
        diag["min_protected_cos"] = min_cos
        diag["h_norm"] = h_n
        diag["gram"] = {"mode": mode, "amplification": amp, "err_bound": e_g}

        # commit state, then materialise h* and g0 + h* on the device as linear combinations of the K vectors
        self.step_count += 1
        if update_ema:
            for f, nf in ema_updates:
                self._update_ema(f, nf)
        c_tot = c_h.copy()
        c_tot[0] += 1.0
        sizes = [p.numel() for p in self.params]
        out = gram_combine(F, np.stack([c_h * sc, c_tot * sc]), mode)[:, :D]
        h_flat, t_flat = out[0], out[1]
        h_final = [x.view(p.shape).to(p.dtype) for x, p in zip(torch.split(h_flat, sizes), self.params)]
        total = [x.view(p.shape).to(p.dtype) for x, p in zip(torch.split(t_flat, sizes), self.params)]
        self._log(diag, skip=False)
        return ControllerStep(total, h_final, True, False, "ok", diag)

    @torch.no_grad()
    def _combine_preweighted_gram(self, g0, h_dir_grad, protected) -> "ControllerStep | None":
        """GPU Gram fast path for :meth:`combine_preweighted` (K=3..4 vectors, ~70x faster than ref path)."""
        self.gram_stats["calls"] += 1
        mode, e_g = self._gram_mode, _GRAM_ERR[self._gram_mode]
        g0l = self._zero_fill(g0)
        hdl = self._zero_fill(h_dir_grad)
        cols: list[GradList] = [g0l]
        prot_raw = dict(protected or {})
        names = list(prot_raw)
        name_col: list[int] = []
        for name in names:
            if prot_raw[name] is g0:
                name_col.append(0)
            else:
                cols.append(self._zero_fill(prot_raw[name]))
                name_col.append(len(cols) - 1)
        if "core" not in names:
            names.append("core")
            name_col.append(0)
        if len(names) > 3:
            raise ValueError("at most three protected normals (content, auditory, core)")
        h_col = len(cols)
        cols.append(hdl)
        K = len(cols)
        F, D = gram_flatten(cols)
        finite, mx = gram_row_stats(F)
        if not finite.all():
            return self._gram_fallback("nonfinite_input")
        sc = np.array([_pow2_scale(m)[0] for m in mx])
        inv = np.array([_pow2_scale(m)[1] for m in mx])
        F.mul_(torch.tensor(inv, dtype=torch.float32, device=F.device)[:, None])
        G = gram_matrix(F, mode) * np.outer(sc, sc)
        if not np.all(np.isfinite(G)):
            return self._gram_fallback("nonfinite_gram")
        nrm = np.sqrt(np.maximum(np.diag(G), 0.0))

        diag: dict[str, Any] = {"rho": self.rho, "controller_version": CONTROLLER_VERSION, "fast_preweighted": True}
        zero_h = zeros_like_list(self.params)
        g0n = float(nrm[0])
        diag["g0_norm"] = g0n
        coeff = self.coefficients()
        B = sum(coeff.values())
        allowance = self.rho * B * g0n
        diag.update({"B": B, "allowance": allowance, "coefficients": coeff})

        if g0n < self.anchor_floor or self.rho == 0.0 or B == 0.0:
            reason = "small_anchor" if g0n < self.anchor_floor else ("rho_zero" if self.rho == 0.0 else "zero_budget")
            self.step_count += 1
            diag["h_norm"] = 0.0
            self._log(diag, skip=False)
            return ControllerStep([g.clone() for g in g0l], zero_h, True, False, reason, diag)

        w = np.zeros(K)
        w[h_col] = self.rho * g0n
        hn = math.sqrt(max(float(w @ G @ w), 0.0))
        diag["h_raw_norm"] = hn
        if not math.isfinite(hn):
            return self._gram_fallback("h_raw_degenerate")

        k = len(names)
        nn = [float(nrm[c]) for c in name_col]
        live = [j for j in range(k) if nn[j] > 0.0]
        if hn == 0.0:
            c_p = np.zeros(K)
            cone = {"ok": True, "reason": "zero_input", "kkt_error": 0.0, "active": (), "protected": names}
        elif not live:
            c_p = w.copy()
            cone = {"ok": True, "reason": "no_constraints", "kkt_error": 0.0, "active": (), "protected": names}
        else:
            Kmat = np.eye(k)
            for j in range(k):
                if j not in live:
                    Kmat[j, j] = 0.0
            b = np.zeros(k)
            for j in live:
                b[j] = float(G[name_col[j]] @ w) / (nn[j] * hn)
                for l in live:
                    if l > j:
                        Kmat[j, l] = Kmat[l, j] = G[name_col[j], name_col[l]] / (nn[j] * nn[l])
            ev = np.linalg.eigvalsh(Kmat[np.ix_(live, live)])
            if not np.all(np.isfinite(ev)) or ev[0] <= max(1e-12, len(live) * e_g) * ev[-1]:
                return self._gram_fallback("rank_ambiguous_or_ill_conditioned")
            sol = _cone_solve_gram(Kmat, b, live, self.cone_tol, 1e-13)
            if sol is None:
                return self._gram_fallback("no_verified_kkt_candidate")
            lam, active_t = sol
            xn = math.sqrt(max(1.0 + 2.0 * float(b @ lam) + float(lam @ Kmat @ lam), 0.0))
            sx = max(1.0, xn)
            slack = (b + Kmat @ lam) / sx
            moreau = abs((1.0 + float(b @ lam)) / sx - (xn / sx) ** 2)
            primal = max(0.0, -float(np.min(slack[live])))
            dual = max(0.0, -float(np.min(lam)))
            compl = float(np.max(np.abs(lam * slack)))
            gap = abs(float(lam @ Kmat @ lam) + float(b @ lam))
            err = max(primal, dual, compl, gap)
            if err > 4 * self.cone_tol or moreau > 1e-10 or xn / sx > 1.0 + 4e-15:
                return self._gram_fallback("cone_verification")
            c_p = w.copy()
            for j in live:
                c_p[name_col[j]] += lam[j] * hn / nn[j]
            c_p /= sx
            cone = {"ok": True, "reason": "projected", "kkt_error": max(err, moreau), "active": tuple(active_t),
                    "protected": names}
        diag["cone"] = cone

        pn = math.sqrt(max(float(c_p @ G @ c_p), 0.0))
        if not math.isfinite(pn) or allowance <= 0.0:
            return self._gram_fallback("ceiling_degenerate")
        if pn <= allowance * (1.0 - 2e-6):
            clip = 1.0
        else:
            clip = (allowance * (1.0 - 2e-6)) / pn
        diag["radial_factor"] = clip
        c_h = c_p * clip
        h_n = math.sqrt(max(float(c_h @ G @ c_h), 0.0))
        ok = math.isfinite(h_n) and h_n <= allowance * (1 + 1e-12)
        if h_n > allowance * (1.0 - 1e-6):
            return self._gram_fallback("near_allowance")
        min_cos = math.inf
        dtype_eps = max(float(torch.finfo(p.dtype).eps) for p in self.params)
        for j in range(k):
            if nn[j] == 0 or h_n == 0:
                continue
            c = float(G[name_col[j]] @ c_h) / (nn[j] * h_n)
            min_cos = min(min_cos, c)
            if c < -max(self.cone_tol, 64 * dtype_eps):
                ok = False
        if not ok:
            return self._gram_fallback("final_check")
        amp = float(np.sum(np.abs(c_h) * nrm) / h_n) if h_n > 0 else 0.0
        if amp > _GRAM_AMP_MAX[mode]:
            return self._gram_fallback("error_amplification")
        diag["min_protected_cos"] = min_cos
        diag["h_norm"] = h_n
        diag["gram"] = {"mode": mode, "amplification": amp, "err_bound": e_g}

        self.step_count += 1
        c_tot = c_h.copy()
        c_tot[0] += 1.0
        sizes = [p.numel() for p in self.params]
        out = gram_combine(F, np.stack([c_h * sc, c_tot * sc]), mode)[:, :D]
        h_flat, t_flat = out[0], out[1]
        h_final = [x.view(p.shape).to(p.dtype) for x, p in zip(torch.split(h_flat, sizes), self.params)]
        total = [x.view(p.shape).to(p.dtype) for x, p in zip(torch.split(t_flat, sizes), self.params)]
        self._log(diag, skip=False)
        return ControllerStep(total, h_final, True, False, "ok", diag)

    def _update_ema(self, f: str, n: float) -> None:
        if not math.isfinite(n):
            return
        prev = self.ema_norm[f]
        self.ema_norm[f] = n if prev is None else self.ema_decay * prev + (1 - self.ema_decay) * n

    def _log(self, diag: Mapping[str, Any], *, skip: bool) -> None:
        if self.ledger is None:
            return
        for k in ("rho", "B", "allowance", "g0_norm", "h_raw_norm", "h_norm", "sum_family_h_norm"):
            if k in diag:
                self.ledger.record_scalar(f"controller/{k}", diag[k])
        for f, fc in self.families.items():
            for a in ("q", "alpha", "r", "v", "s"):
                self.ledger.record_scalar(f"controller/{f}/{a}", getattr(fc, a))
            self.ledger.record_scalar(f"controller/{f}/c", fc.coefficient())
        for f, d in diag.get("families", {}).items():
            self.ledger.set_gradient_norms(f, d["norm"], d["h_norm"])
        if skip:
            self.ledger.record_event("skip_step", reason="nonfinite_core_gradient")

    # -- writing gradients ----------------------------------------------------------------
    def assert_no_bypass(self) -> None:
        for p in self.params:
            if p.grad is not None and bool(torch.any(p.grad != 0)):
                raise GradientBypassError("a parameter already holds a gradient: some loss bypassed the controller")

    def apply(self, step: ControllerStep) -> bool:
        """Write ``g_0 + h*`` into ``param.grad``.  Returns False if the step must be skipped."""
        self.assert_no_bypass()
        if step.skip_step:
            for p in self.params:
                p.grad = None
            return False
        for p, g in zip(self.params, step.total):
            p.grad = g.to(p.dtype).clone()
        return True

    def state_dict(self) -> dict[str, Any]:
        return {"families": {f: asdict(fc) for f, fc in self.families.items()}, "ema_norm": dict(self.ema_norm),
                "rho": self.rho, "trust_log": list(self.trust_log), "version": CONTROLLER_VERSION}

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        for f, d in state["families"].items():
            self.families[f] = FamilyControl(**d)
            self.families[f].validate(f)
        self.ema_norm.update(state.get("ema_norm", {}))
        if self.schedule is None:
            self._rho_fixed = float(state.get("rho", self._rho_fixed))
        else:
            self.schedule.rho = float(state.get("rho", self.schedule.rho))


# ======================================================================================
# Optional update-space policy: AdamW moments see core gradients only
# ======================================================================================
class CoreOnlyAdamWController:
    """Custom optimizer policy (spec Sec. 12.5).  Not a free extension of AdamW.

    1. Adam moments are updated with **core gradients only**.
    2. Core update ``Delta_0 = -lr * m_hat / (sqrt(v_hat) + eps)`` (decay excluded from norm).
    3. Each family vector is preconditioned, ``P g_f`` with ``P = lr / (sqrt(v_hat) + eps)``,
       normalized there, and allocated ``rho * ||Delta_0|| * c_f``.
    4. ``delta = -project_cone(sum_f ..., protected)`` so ``g_j^T delta <= 0``; cap
       ``||delta|| <= rho * B * ||Delta_0||``.
    5. Apply decoupled weight decay, the core update and the stateless auxiliary update.
    """

    def __init__(self, params: Iterable[torch.Tensor], budget: FullParameterBudgetController, *, lr: float = 1e-4,
                 betas: tuple[float, float] = (0.8, 0.99), eps: float = 1e-8, weight_decay: float = 0.0):
        self.params = [p for p in params if p.requires_grad]
        self.budget = budget
        self.lr, self.betas, self.eps, self.wd = lr, betas, eps, weight_decay
        self.exp_avg = [torch.zeros_like(p) for p in self.params]
        self.exp_avg_sq = [torch.zeros_like(p) for p in self.params]
        self.t = 0

    @torch.no_grad()
    def step(self, g0: Sequence[torch.Tensor], family_grads: Mapping[str, Sequence[torch.Tensor]],
             protected: Mapping[str, Sequence[torch.Tensor]] | None = None) -> dict[str, Any]:
        g0 = self.budget._zero_fill(g0)
        if not list_all_finite(g0):
            return {"skipped": True, "reason": "nonfinite_core_gradient"}
        self.t += 1
        b1, b2 = self.betas
        precond: list[torch.Tensor] = []
        delta0: list[torch.Tensor] = []
        for m, v, g in zip(self.exp_avg, self.exp_avg_sq, g0):
            m.mul_(b1).add_(g, alpha=1 - b1)
            v.mul_(b2).addcmul_(g, g, value=1 - b2)
            mh = m / (1 - b1 ** self.t)
            vh = v / (1 - b2 ** self.t)
            P = self.lr / (vh.sqrt() + self.eps)
            precond.append(P)
            delta0.append(-P * mh)
        d0n = list_norm(delta0)
        coeff = self.budget.coefficients()
        rho = self.budget.rho
        B = sum(coeff.values())
        allowance = rho * B * d0n
        info: dict[str, Any] = {"delta0_norm": d0n, "allowance": allowance, "B": B, "skipped": False}
        aux = zeros_like_list(self.params, dtype=torch.float64)
        if d0n >= self.budget.anchor_floor and rho > 0 and B > 0:
            for f, gl in family_grads.items():
                gl = self.budget._zero_fill(gl)
                if not list_all_finite(gl) or coeff.get(f, 0.0) == 0.0:
                    continue
                pg = [P * g for P, g in zip(precond, gl)]
                nf = list_norm(pg)
                d_f = max(nf, self.budget.d_min[f])
                if nf == 0:
                    continue
                s = rho * d0n * coeff[f] / d_f
                for a, x in zip(aux, pg):
                    a.add_(_fp64(x) * s)
            normals = [[_fp64(g) for g in self.budget._zero_fill(gl)] for gl in (protected or {}).values()]
            if not protected or "core" not in protected:
                normals.append([_fp64(g) for g in g0])
            # Descent update delta = -x with x in {x : g_j^T x >= 0}  <=>  g_j^T delta <= 0.
            res = project_cone_lists(aux, normals, out_dtype=torch.float64)
            info["cone_ok"], info["cone_reason"] = res.ok, res.reason
            x, _ = radial_ceiling(res.vector, allowance) if res.ok else (zeros_like_list(self.params, torch.float64), 0.0)
        else:
            x = zeros_like_list(self.params, dtype=torch.float64)
            info["cone_ok"], info["cone_reason"] = True, "no_aux"
        delta_aux = [-xi.to(device=p.device, dtype=p.dtype) for xi, p in zip(x, self.params)]
        info["aux_norm"] = list_norm(delta_aux)
        for p, d0, da in zip(self.params, delta0, delta_aux):
            if self.wd:
                p.mul_(1 - self.lr * self.wd)
            p.add_(d0).add_(da)
        info["delta_aux"] = delta_aux
        info["delta0"] = delta0
        return info


def stable_hash(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:16]


__all__ = [
    "CONTROLLER_VERSION", "FAMILY_IDS", "NOMINAL_FAMILY_SHARES", "MAX_FAMILY_SHARE", "ConeResult", "project_cone",
    "project_cone_lists", "radial_ceiling", "LedgerEntry", "LossLedger", "UnregisteredLossError", "GradientBypassError",
    "all_generator_grads", "GradientAccumulator", "gram_flatten", "gram_row_stats", "gram_matrix", "gram_combine", "FamilyControl", "need_from_deficit", "support_from_count",
    "RhoSchedule", "ControllerStep", "FullParameterBudgetController", "CoreOnlyAdamWController", "list_dot", "list_norm",
]
