"""hvo6 production-loss orchestrator (``HPL-v6``).

Spec: Objective Engineering Spec Sec. 8.2 (routes), 10 (families), 12 (control), 13.1/13.3
(ownership, generator step); Loss Engineering Spec Sec. 11.2 (ledger).

Unlike v5 (which multiplied family losses by renormalized weights and returned one scalar
for ``backward()``), ``HplV6ProductionLoss`` returns **per-family scalars and a
LossLedger**.  Family shares are applied only in parameter-gradient space by
``FullParameterBudgetController``; nothing here returns a summed auxiliary scalar that
could be back-propagated around the controller.  ``gradient_step`` performs the full
generator-step algorithm (Sec. 13.3) with ``torch.autograd.grad`` only.

Routes and their admissible pairing types:

=====  ===================================  ==========================================
Route  Meaning                              Pairing types
=====  ===================================  ==========================================
A      aligned teacher-forced reconstruction ``aligned``
B      free-run generation (distributional)  ``free_run``, ``distributional``
C      streaming / long-form paragraph       ``streaming``, ``paragraph``
D      two-draw stochastic texture           ``two_draw``
=====  ===================================  ==========================================

A frame-aligned comparison (``requires_alignment=True``) is only valid on Route A; a
Route D piece must carry both draws.  Violations raise ``PairingError``.
"""
from __future__ import annotations

import enum
import math
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Mapping, Sequence

import torch
import torch.nn as nn

from .controller import (
    CONTROLLER_VERSION,
    NOMINAL_FAMILY_SHARES,
    MAX_FAMILY_SHARE,
    ControllerStep,
    FullParameterBudgetController,
    GradientBypassError,
    LossLedger,
    all_generator_grads,
)

HPL_VERSION = "hvo6-hpl-1.0"


class Route(str, enum.Enum):
    A = "A"  # aligned
    B = "B"  # free-run
    C = "C"  # streaming / paragraph
    D = "D"  # two-draw texture


class PairingType(str, enum.Enum):
    ALIGNED = "aligned"
    FREE_RUN = "free_run"
    DISTRIBUTIONAL = "distributional"
    STREAMING = "streaming"
    PARAGRAPH = "paragraph"
    TWO_DRAW = "two_draw"


ROUTE_PAIRINGS: dict[Route, frozenset[PairingType]] = {
    Route.A: frozenset({PairingType.ALIGNED}),
    Route.B: frozenset({PairingType.FREE_RUN, PairingType.DISTRIBUTIONAL}),
    Route.C: frozenset({PairingType.STREAMING, PairingType.PARAGRAPH}),
    Route.D: frozenset({PairingType.TWO_DRAW}),
}

#: Protected core groups (spec 12.2 nominal core priorities; logged, not gradient shares).
CORE_GROUPS = ("auditory", "content", "structure", "semantic_prosody", "realism")
PROTECTED_GROUPS = ("content", "auditory")


class PairingError(ValueError):
    pass


def _coerce(enum_cls: type[enum.Enum], value: Any) -> Any:
    """Accept our enums, Lane-1 ``contracts`` enums, or strings (duck-typed by value/name)."""
    if isinstance(value, enum_cls):
        return value
    raw = getattr(value, "value", value)
    raw = str(raw)
    for m in enum_cls:  # type: ignore[attr-defined]
        if raw == m.value or raw.lower() == m.name.lower() or raw.lower() == str(m.value).lower():
            return m
    # Common aliases ("route_a", "free-run", "two-draw", "teacher_forced").
    alias = raw.lower().replace("-", "_").replace("route_", "")
    aliases = {"teacher_forced": "aligned", "freerun": "free_run", "twodraw": "two_draw", "stream": "streaming"}
    alias = aliases.get(alias, alias)
    for m in enum_cls:  # type: ignore[attr-defined]
        if alias == str(m.value).lower() or alias == m.name.lower():
            return m
    raise PairingError(f"unknown {enum_cls.__name__}: {value!r}")


@dataclass
class LossPiece:
    """One emitted scalar.  Compatible in spirit with Lane-1 ``contracts.LossPiece``."""

    name: str
    owner: str  # "F1".."F8" or "core:<group>"
    route: Any
    pairing_type: Any
    scalar: torch.Tensor
    valid_event_count: int = 1
    requires_alignment: bool = False
    draws: tuple[str, ...] = ("A",)
    standardization_scale: float = 1.0
    coefficient: float = 1.0
    intended_parameter_groups: tuple[str, ...] = ()
    reference_source_ids: tuple[str, ...] = ()
    event_class: str = ""
    implementation_hash: str = ""

    @classmethod
    def from_any(cls, obj: Any) -> "LossPiece":
        if isinstance(obj, LossPiece):
            return obj
        get = (lambda k, d=None: obj.get(k, d)) if isinstance(obj, Mapping) else (lambda k, d=None: getattr(obj, k, d))
        support = get("reference_support")
        vec = get("valid_event_count")
        if vec is None and isinstance(support, torch.Tensor):
            vec = int((support > 0).sum())
        return cls(
            name=str(get("name")), owner=str(getattr(get("owner"), "value", get("owner"))), route=get("route"),
            pairing_type=get("pairing_type", get("pairing")), scalar=get("scalar"),
            valid_event_count=int(vec if vec is not None else 1), requires_alignment=bool(get("requires_alignment", False)),
            draws=tuple(get("draws", ("A",))), standardization_scale=float(get("standardization_scale", 1.0)),
            coefficient=float(get("coefficient", 1.0)),
            intended_parameter_groups=tuple(get("required_parameter_groups", get("intended_parameter_groups", ())) or ()),
        )


@dataclass
class ProductionLossOutput:
    family_losses: dict[str, torch.Tensor]  # F_k -> scalar (unweighted by shares)
    core_losses: dict[str, torch.Tensor]  # core group -> scalar
    protected_losses: dict[str, torch.Tensor]  # content / auditory
    core_total: torch.Tensor | None
    family_support: dict[str, int]
    ledger: LossLedger
    diagnostics: dict[str, Any] = field(default_factory=dict)

    @property
    def total(self) -> torch.Tensor:  # pragma: no cover - guard
        raise GradientBypassError(
            "HPL-v6 has no summed auxiliary scalar: family gradients must go through FullParameterBudgetController")

    def logging_total(self) -> float:
        """Detached, share-weighted value for dashboards only (never back-propagated)."""
        v = 0.0
        for f, t in self.family_losses.items():
            v += NOMINAL_FAMILY_SHARES[f] * float(t.detach())
        return v


class HplV6ProductionLoss(nn.Module):
    """Unified F1..F8 orchestrator with strict route/pairing validation and a complete ledger."""

    FAMILY_SHARES: dict[str, float] = dict(NOMINAL_FAMILY_SHARES)

    FAMILY_NAMES: dict[str, str] = {
        "F1": "source periodicity, pitch posterior, voicing",
        "F2": "phone-conditioned aperiodic texture",
        "F3": "transient articulation and event timing",
        "F4": "tract envelope, coarticulation, nasal transitions",
        "F5": "coupled dynamics across time",
        "F6": "supported circular phase",
        "F7": "breath, pause, voiced recovery",
        "F8": "channel-aware spectral residuals and artifact excess",
    }

    def __init__(self, term_providers: Mapping[str, Callable[..., Iterable[Any]]] | None = None, *,
                 min_support: Mapping[str, int] | int = 1):
        super().__init__()
        assert abs(sum(self.FAMILY_SHARES.values()) - 1.0) < 1e-9
        assert all(0 <= q <= MAX_FAMILY_SHARE + 1e-12 for q in self.FAMILY_SHARES.values())
        #: Optional callables (e.g. Lane-1 source/events/tract/... extractors) that return LossPieces.
        self.term_providers = dict(term_providers or {})
        self.min_support = {f: int(min_support[f] if isinstance(min_support, Mapping) else min_support) for f in self.FAMILY_SHARES}

    # -- validation -----------------------------------------------------------------------
    @staticmethod
    def validate_piece(p: LossPiece) -> tuple[Route, PairingType]:
        route = _coerce(Route, p.route)
        pairing = _coerce(PairingType, p.pairing_type)
        if pairing not in ROUTE_PAIRINGS[route]:
            raise PairingError(f"{p.name}: pairing {pairing.value!r} is not admissible on route {route.value}")
        if p.requires_alignment and route is not Route.A:
            raise PairingError(f"{p.name}: frame-aligned comparison is only valid on Route A (got {route.value})")
        if route is Route.D and not {"A", "B"} <= set(p.draws):
            raise PairingError(f"{p.name}: Route D two-draw texture must consume both draws A and B")
        if route is not Route.D and "B" in p.draws:
            raise PairingError(f"{p.name}: draw B used outside Route D")
        owner = p.owner
        if owner not in NOMINAL_FAMILY_SHARES and not owner.startswith("core:"):
            raise PairingError(f"{p.name}: owner {owner!r} must be F1..F8 or core:<group>")
        if owner.startswith("core:") and owner.split(":", 1)[1] not in CORE_GROUPS:
            raise PairingError(f"{p.name}: unknown core group {owner!r}")
        if not isinstance(p.scalar, torch.Tensor) or p.scalar.numel() != 1:
            raise PairingError(f"{p.name}: scalar must be a one-element tensor")
        if not (math.isfinite(p.standardization_scale) and p.standardization_scale > 0):
            raise PairingError(f"{p.name}: standardization_scale must be positive and finite")
        return route, pairing

    # -- orchestration --------------------------------------------------------------------
    def forward(self, pieces: Iterable[Any] = (), *, ledger: LossLedger | None = None, **provider_inputs: Any) -> ProductionLossOutput:
        all_pieces = [LossPiece.from_any(p) for p in pieces]
        for name, provider in self.term_providers.items():
            all_pieces.extend(LossPiece.from_any(p) for p in provider(**provider_inputs))
        ledger = ledger or LossLedger()
        support: dict[str, int] = {f: 0 for f in self.FAMILY_SHARES}
        emitted = []
        for p in all_pieces:
            route, pairing = self.validate_piece(p)
            is_aux = p.owner in NOMINAL_FAMILY_SHARES
            ledger.register(
                p.name, p.scalar, owner=p.owner, route=route.value, pairing_type=pairing.value,
                base_or_auxiliary="auxiliary" if is_aux else "core", standardization_scale=p.standardization_scale,
                scalar_coefficient=p.coefficient, valid_event_count=p.valid_event_count,
                intended_parameter_groups=p.intended_parameter_groups, reference_source_ids=p.reference_source_ids,
                event_class=p.event_class, implementation_hash=p.implementation_hash or HPL_VERSION,
                effective_family_allocation=self.FAMILY_SHARES.get(p.owner),
            )
            emitted.append(p.name)
            if is_aux:
                support[p.owner] += max(0, int(p.valid_event_count))
        ledger.assert_complete(emitted)
        fam = ledger.family_losses()
        core = {g: t for g in CORE_GROUPS if (t := ledger.sum_owned(f"core:{g}")) is not None}
        protected = {g: core[g] for g in PROTECTED_GROUPS if g in core}
        for k, v in support.items():
            ledger.record_scalar(f"support/{k}", v)
        return ProductionLossOutput(fam, core, protected, ledger.core_loss(), support, ledger,
                                    {"n_pieces": len(all_pieces), "version": HPL_VERSION})

    def support_factors(self, out: ProductionLossOutput) -> dict[str, float]:
        """v_f: 1 when the accumulated batch has at least ``min_support`` valid events, else 0."""
        return {f: (1.0 if out.family_support.get(f, 0) >= self.min_support[f] and f in out.family_losses else 0.0)
                for f in self.FAMILY_SHARES}

    # -- complete generator step (spec 13.3) -------------------------------------------------
    def gradient_step(self, out: ProductionLossOutput, controller: FullParameterBudgetController, *,
                      apply: bool = True, set_support: bool = True) -> ControllerStep:
        """Compute g_0, protected normals and family gradients over the controller's parameter
        union with ``autograd.grad`` (no ``backward``), then control and (optionally) write
        ``param.grad = g_0 + h*``.  Single-batch helper; for accumulation use
        ``controller.GradientAccumulator`` and call ``controller.combine`` directly."""
        params = controller.params
        if out.core_total is None:
            raise GradientBypassError("no core loss registered: auxiliary terms cannot be controlled without g_0")
        if set_support:
            controller.set_step_factors(support=self.support_factors(out))
        g0 = all_generator_grads(out.core_total, params, retain_graph=True, require_connected=True)
        protected = {g: all_generator_grads(t, params, retain_graph=True) for g, t in out.protected_losses.items()}
        protected["core"] = g0
        fam = {}
        for f, t in out.family_losses.items():
            fam[f] = all_generator_grads(t, params, retain_graph=True)
        prev_ledger = controller.ledger
        controller.ledger = out.ledger
        try:
            step = controller.combine(g0, fam, protected)
        finally:
            controller.ledger = prev_ledger
        out.ledger.record_scalar("controller/ok", float(step.ok))
        out.ledger.record_event("controller_step", reason=step.reason, version=CONTROLLER_VERSION)
        if apply:
            controller.apply(step)
        return step


class Hvo6WaveformFamilySuite(nn.Module):
    """Differentiable F1..F8 physiological waveform loss suite backed by Lane-1 ``hvo6`` modules.

    Runs strictly in FP32 with a shared STFT cache and returns per-family scalars keyed by
    ``F1..F8`` (matching ``NOMINAL_FAMILY_SHARES`` 1:1) so gradients pass exclusively through
    ``FullParameterBudgetController`` + ``project_cone`` (zero bypassed scalar sum!).
    """

    def __init__(self, sr: int = 48_000):
        super().__init__()
        from .auditory import SharedFP32STFTCache
        from .coupling import ProductionCouplingLoss
        from .events import BreathAndRespiratoryLoss, PerEventConsonantTransportLoss
        from .phase import GuardedCircularPhaseLoss
        from .source import GlottalSourceLoss
        from .stochastic import (
            FricationAirLoss,
            MaskedCyclicClockExcessLoss,
            TargetAnchoredTwoDrawKernelLoss,
            stochastic_texture_embedding,
        )
        from .tract import VocalTractLoss

        self.sr = int(sr)
        self._stft_cache_cls = SharedFP32STFTCache
        self._tex_emb = stochastic_texture_embedding
        self.f1_source = GlottalSourceLoss(use_cycle=True, mvf_hz=12_000.0)
        self.f2_fric = FricationAirLoss()
        self.f2_two_draw = TargetAnchoredTwoDrawKernelLoss(dim=94)
        self.f3_events = PerEventConsonantTransportLoss()
        self.f4_tract = VocalTractLoss()
        self.f5_coupling = ProductionCouplingLoss()
        self.f6_phase = GuardedCircularPhaseLoss()
        self.f7_breath = BreathAndRespiratoryLoss()
        self.f8_clock = MaskedCyclicClockExcessLoss()

    def forward(
        self,
        wav_syn: torch.Tensor,
        wav_gt: torch.Tensor,
        *,
        f0_hz: torch.Tensor | None = None,
        vuv: torch.Tensor | None = None,
        wav_syn_draw2: torch.Tensor | None = None,
    ) -> tuple[dict[str, torch.Tensor], dict[str, float]]:
        y_hat = wav_syn.float()
        y_ref = wav_gt.float()
        cache = self._stft_cache_cls()

        l_f1, _ = self.f1_source(y_hat, y_ref, f0_ref=f0_hz, voicing_ref=vuv, cache=cache)
        l_f2, _ = self.f2_fric(y_hat, y_ref, voicing_ref=vuv, cache=cache)
        if wav_syn_draw2 is not None:
            z1 = self._tex_emb(y_hat)
            z2 = self._tex_emb(wav_syn_draw2.float())
            zr = self._tex_emb(y_ref).detach()
            l_td, _ = self.f2_two_draw(z1, z2, zr)
            l_f2 = l_f2 + 0.5 * l_td
        l_f3, _ = self.f3_events(y_hat, y_ref)
        l_f4, _ = self.f4_tract(y_hat, y_ref, f0_ref=f0_hz, voicing_ref=vuv, cache=cache)
        l_f5, _ = self.f5_coupling(y_hat, y_ref, cache=cache)
        l_f6, _ = self.f6_phase(y_hat, y_ref, f0_ref=f0_hz, voicing_ref=vuv)
        l_f7, _ = self.f7_breath(y_hat, y_ref, voicing_ref=vuv)
        l_f8, _ = self.f8_clock(y_hat, y_ref, cache=cache)

        raw = {
            "F1": l_f1,
            "F2": l_f2,
            "F3": l_f3,
            "F4": l_f4,
            "F5": l_f5,
            "F6": l_f6,
            "F7": l_f7,
            "F8": l_f8,
        }
        fams: dict[str, torch.Tensor] = {}
        diag: dict[str, float] = {}
        for k, v in raw.items():
            if isinstance(v, torch.Tensor) and torch.isfinite(v).all():
                fams[k] = v
                diag[k] = float(v.detach().item())
        return fams, diag


__all__ = [
    "HPL_VERSION", "Route", "PairingType", "ROUTE_PAIRINGS", "CORE_GROUPS", "PROTECTED_GROUPS", "PairingError",
    "LossPiece", "ProductionLossOutput", "HplV6ProductionLoss", "Hvo6WaveformFamilySuite",
]
