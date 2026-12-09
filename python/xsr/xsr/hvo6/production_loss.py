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


#: Pinned 64/36 Active-vs-Frozen-Sentinel sub-term partition across all 8 hvo6 families (RT-33).
#: Every sentinel term is masked to weight=0.0 in the training objective (zero gradient guaranteed)
#: and evaluated strictly under ``torch.no_grad()`` on ``controller_dev`` for transfer ratio T.
SENTINEL_PARTITION_V6: dict[str, dict[str, tuple[str, ...]]] = {
    "F1": {
        "active": ("F1/posterior", "F1/harmonic", "F1/cycle", "F1/lpc_flatness", "F1/lpc_phase_var", "F1/glottal_asym"),
        "sentinel": ("F1/cpp", "F1/kurtosis"),
    },
    "F2": {
        "active": (
            "F2/profile/s", "F2/profile/sh", "F2/profile/breath",
            "F2/air/air_ratio_db", "F2/air/edge_ridge_db", "F2/air/roughness_db", "F2/air/comod",
        ),
        "sentinel": ("F2/profile/diffuse", "F2/air/air_slope_db_oct", "F2/air/scint"),
    },
    "F3": {
        "active": ("F3/transport_ms", "F3/energy", "F3/vot_microjerk"),
        "sentinel": ("F3/lag",),
    },
    "F4": {
        "active": ("F4/envelope", "F4/delta", "F4/velo"),
        "sentinel": ("F4/delta2", "F4/subglottal"),
    },
    "F5": {
        "active": ("F5/lagged", "F5/swd"),
        "sentinel": ("F5/pct", "F5/cov"),
    },
    "F6": {
        "active": ("F6/time",),
        "sentinel": ("F6/freq",),
    },
    "F7": {
        "active": ("F7/shape", "F7/level"),
        "sentinel": ("F7/effort",),
    },
    "F8": {
        "active": ("F8/clock/240", "F8/clock/480", "F8/clock/960", "F8/clock/1920"),
        "sentinel": ("F8/prominence", "F8/curvature"),
    },
}


def compute_signed_overshoot(
    gen_samples: Mapping[str, Sequence[float]],
    ref_samples: Mapping[str, Sequence[float]],
    partition: Mapping[str, Mapping[str, Sequence[str]]] = SENTINEL_PARTITION_V6,
) -> dict[str, float]:
    """RFC §4.3 per-family signed distribution overshoot ``mean(|mu_hat - mu_ref| + |log(sd_hat/sd_ref)|)``."""
    import numpy as _np
    out: dict[str, float] = {}
    for fam, spec in partition.items():
        terms: list[float] = []
        for fid in list(spec["active"]) + list(spec["sentinel"]):
            g = gen_samples.get(fid)
            r = ref_samples.get(fid)
            if not g or not r or len(g) < 2 or len(r) < 2:
                continue
            ga, ra = _np.asarray(g, dtype=_np.float64), _np.asarray(r, dtype=_np.float64)
            sd_r = max(float(_np.std(ra)), 1e-6)
            sd_g = max(float(_np.std(ga)), 1e-6)
            terms.append(abs(float(_np.mean(ga)) - float(_np.mean(ra))) / sd_r + abs(math.log(sd_g / sd_r)))
        if terms:
            out[fam] = round(float(_np.mean(terms)), 4)
    return out


def compute_sentinel_active_correlations(
    per_clip_metrics: Mapping[str, Sequence[float]],
    partition: Mapping[str, Mapping[str, Sequence[str]]] = SENTINEL_PARTITION_V6,
    *,
    warn_threshold: float = 0.60,
) -> dict[str, Any]:
    """RT-39: Compute per-clip Pearson ``r(sentinel, active)`` per family on ``controller_dev``."""
    import numpy as _np

    per_family_max: dict[str, float] = {}
    flagged: list[dict[str, Any]] = []
    pairs: dict[str, dict[str, float]] = {}
    for fam, spec in sorted(partition.items()):
        fam_pairs: dict[str, float] = {}
        max_abs = 0.0
        for s_key in spec["sentinel"]:
            s_vals = per_clip_metrics.get(s_key)
            if not s_vals or len(s_vals) < 3:
                continue
            sa = _np.asarray(s_vals, dtype=_np.float64)
            if float(_np.std(sa)) < 1e-12:
                continue
            for a_key in spec["active"]:
                a_vals = per_clip_metrics.get(a_key)
                if not a_vals or len(a_vals) != len(s_vals):
                    continue
                aa = _np.asarray(a_vals, dtype=_np.float64)
                if float(_np.std(aa)) < 1e-12:
                    continue
                r = float(_np.corrcoef(sa, aa)[0, 1])
                if math.isfinite(r):
                    pair_name = f"{s_key}~{a_key}"
                    fam_pairs[pair_name] = round(r, 4)
                    if abs(r) > max_abs:
                        max_abs = abs(r)
                    if abs(r) > warn_threshold:
                        flagged.append({"family": fam, "sentinel": s_key, "active": a_key, "r": round(r, 4)})
        if fam_pairs:
            per_family_max[fam] = round(max_abs, 4)
            pairs[fam] = fam_pairs
    return {
        "warn_threshold": float(warn_threshold),
        "per_family_max_abs_r": per_family_max,
        "flagged_gt_threshold": flagged,
        "pairs": pairs,
    }


def sentinel_partition_sha256() -> str:
    import hashlib
    import json
    payload = {f: {"active": list(v["active"]), "sentinel": list(v["sentinel"])} for f, v in sorted(SENTINEL_PARTITION_V6.items())}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


class Hvo6WaveformFamilySuite(nn.Module):
    """Differentiable F1..F8 physiological waveform loss suite enforcing RT-33 (active/sentinel split),
    RT-35 (non-finite drop tracking + auto-disable), and Dual-RFC upgrades (SWD+Cov joint manifold,
    LP-residual phase/flatness/asymmetry, cycle W1 stochasticity blend, plosive VOT micro-jerk, and
    rate-invariant coupling with ``tremor_beta=0.0``).
    """

    def __init__(self, sr: int = 48_000, *, enforce_sentinel_split: bool = True, max_consec_nonfinite: int = 5):
        super().__init__()
        from .auditory import SharedFP32STFTCache
        from .coupling import (
            ProductionCouplingLoss,
            ShrinkageCovarianceCouplingLoss,
            SlicedW2Loss,
            physiological_state_tracks,
        )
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
        self.enforce_sentinel_split = bool(enforce_sentinel_split)
        self.partition = SENTINEL_PARTITION_V6
        self.partition_sha256 = sentinel_partition_sha256()
        self.max_consec_nonfinite = int(max_consec_nonfinite)
        self.nonfinite_drops: dict[str, int] = {f: 0 for f in NOMINAL_FAMILY_SHARES}
        self._consec_nonfinite: dict[str, int] = {f: 0 for f in NOMINAL_FAMILY_SHARES}

        self._stft_cache_cls = SharedFP32STFTCache
        self._tex_emb = stochastic_texture_embedding
        self._state_tracks = physiological_state_tracks

        if self.enforce_sentinel_split:
            # Physically mask every sentinel sub-term to weight=0.0 so ZERO gradient can ever leak!
            self.f1_source = GlottalSourceLoss(
                weights={
                    "posterior": 1.0, "harmonic": 1.0, "cpp": 0.0, "kurtosis": 0.0, "cycle": 0.35,
                    "lpc_flatness": 0.35, "lpc_phase_var": 0.50, "glottal_asym": 0.35,
                },
                use_cycle=True, mvf_hz=12_000.0, cycle_w1_blend=0.70,
            )
            self.f2_fric = FricationAirLoss(exclude_terms=("profile/diffuse", "air/air_slope_db_oct", "air/scint"))
            self.f3_events = PerEventConsonantTransportLoss(w_transport=1.0, w_energy=0.5, w_lag=0.0, w_microjerk=0.5)
            self.f4_tract = VocalTractLoss(
                weights={"envelope": 1.0, "delta": 1.0, "delta2": 0.0, "velo": 1.0, "subglottal": 0.0},
            )
            self.f5_coupling = ProductionCouplingLoss(w_lagged=1.0, w_pct=0.0, tremor_beta=0.0)
            self.f6_phase = GuardedCircularPhaseLoss(w_time=1.0, w_freq=0.0)
            self.f7_breath = BreathAndRespiratoryLoss(w_shape=1.0, w_level=0.5, w_effort=0.0)
            self.f8_clock = MaskedCyclicClockExcessLoss(w_prominence=0.0, w_curvature=0.0)
        else:
            self.f1_source = GlottalSourceLoss(
                weights={"lpc_flatness": 0.35, "lpc_phase_var": 0.50, "glottal_asym": 0.35},
                use_cycle=True, mvf_hz=12_000.0, cycle_w1_blend=0.70,
            )
            self.f2_fric = FricationAirLoss()
            self.f3_events = PerEventConsonantTransportLoss(w_microjerk=0.5)
            self.f4_tract = VocalTractLoss(tremor_beta=0.0) if False else VocalTractLoss()
            self.f5_coupling = ProductionCouplingLoss(tremor_beta=0.0)
            self.f6_phase = GuardedCircularPhaseLoss()
            self.f7_breath = BreathAndRespiratoryLoss()
            self.f8_clock = MaskedCyclicClockExcessLoss()
        self.f2_two_draw = TargetAnchoredTwoDrawKernelLoss(dim=94)
        # Joint manifold matching over 24D active-only physiological state summary (12 means + 12 stds)
        self.f5_swd = SlicedW2Loss(dim=24, n_projections=128, bank_size=1024, seed=6)
        self.f5_cov = ShrinkageCovarianceCouplingLoss(dim=24, bank_size=128, shrinkage=0.10)

    def _active_manifold_summary(self, wav: torch.Tensor, cache) -> torch.Tensor:
        """Utterance-level 24D active physiological state summary (12 voiced track means + 12 stds)."""
        tr = self._state_tracks(wav, cache)
        v = tr.valid_mask[:, None, :]
        denom = v.sum(-1).clamp_min(1.0)
        mu = (tr.values * v).sum(-1) / denom
        var = (((tr.values - mu[..., None]) ** 2) * v).sum(-1) / denom
        sd = torch.sqrt(var + 1e-4)
        return torch.cat([mu, sd], dim=-1)  # [B, 24]

    def _run_families(
        self,
        wav_syn: torch.Tensor,
        wav_gt: torch.Tensor,
        *,
        f0_hz: torch.Tensor | None = None,
        vuv: torch.Tensor | None = None,
        wav_syn_draw2: torch.Tensor | None = None,
        speed: float = 1.0,
        update_banks: bool = True,
    ) -> tuple[dict[str, torch.Tensor], dict[str, float]]:
        y_hat = wav_syn.float()
        y_ref = wav_gt.float()
        cache = self._stft_cache_cls()

        l_f1, d1 = self.f1_source(y_hat, y_ref, f0_ref=f0_hz, voicing_ref=vuv, cache=cache)
        l_f2, d2 = self.f2_fric(y_hat, y_ref, voicing_ref=vuv, cache=cache)
        if wav_syn_draw2 is not None:
            z1 = self._tex_emb(y_hat)
            z2 = self._tex_emb(wav_syn_draw2.float())
            zr = self._tex_emb(y_ref).detach()
            l_td, _ = self.f2_two_draw(z1, z2, zr)
            l_f2 = l_f2 + 0.5 * l_td
        l_f3, d3 = self.f3_events(y_hat, y_ref)
        l_f4, d4 = self.f4_tract(y_hat, y_ref, f0_ref=f0_hz, voicing_ref=vuv, cache=cache)
        l_f5, d5 = self.f5_coupling(y_hat, y_ref, speed=speed, speed_ref=1.0, cache=cache)
        # Joint manifold matching (Sliced W2 + Shrinkage-Covariance Coupling) on 24D active state summary
        zm_sum = self._active_manifold_summary(y_hat, cache)
        with torch.no_grad():
            zr_sum = self._active_manifold_summary(y_ref, cache)
        l_swd, _ = self.f5_swd(zm_sum, zr_sum, update_bank=update_banks)
        l_cov, _ = self.f5_cov(zm_sum, zr_sum, update_bank=update_banks)
        # RT-39: when enforce_sentinel_split=True, F5/cov is held out as sentinel (0 grad!) so it cannot co-train F5/pct
        if self.enforce_sentinel_split:
            l_f5 = l_f5 + 0.25 * l_swd
        else:
            l_f5 = l_f5 + 0.25 * l_swd + 0.25 * l_cov
        d5 = dict(d5)
        d5["swd"] = l_swd.detach()
        d5["cov"] = l_cov.detach()

        l_f6, d6 = self.f6_phase(y_hat, y_ref, f0_ref=f0_hz, voicing_ref=vuv)
        l_f7, d7 = self.f7_breath(y_hat, y_ref, voicing_ref=vuv)
        l_f8, d8 = self.f8_clock(y_hat, y_ref, cache=cache)

        raw = {"F1": l_f1, "F2": l_f2, "F3": l_f3, "F4": l_f4, "F5": l_f5, "F6": l_f6, "F7": l_f7, "F8": l_f8}
        sub_metrics: dict[str, float] = {}
        for fam, dd in (("F1", d1), ("F2", d2), ("F3", d3), ("F4", d4), ("F5", d5), ("F6", d6), ("F7", d7), ("F8", d8)):
            for sk, sv in dd.items():
                if isinstance(sv, torch.Tensor) and sv.numel() == 1:
                    val = float(sv.detach().item())
                    if math.isfinite(val):
                        sub_metrics[f"{fam}/{sk}"] = val
        return raw, sub_metrics

    def forward(
        self,
        wav_syn: torch.Tensor,
        wav_gt: torch.Tensor,
        *,
        f0_hz: torch.Tensor | None = None,
        vuv: torch.Tensor | None = None,
        wav_syn_draw2: torch.Tensor | None = None,
        speed: float = 1.0,
        controller: FullParameterBudgetController | None = None,
    ) -> tuple[dict[str, torch.Tensor], dict[str, float]]:
        raw, _ = self._run_families(
            wav_syn, wav_gt, f0_hz=f0_hz, vuv=vuv, wav_syn_draw2=wav_syn_draw2, speed=speed, update_banks=True,
        )
        fams: dict[str, torch.Tensor] = {}
        diag: dict[str, float] = {}
        for k, v in raw.items():
            if isinstance(v, torch.Tensor) and torch.isfinite(v).all():
                fams[k] = v
                diag[k] = float(v.detach().item())
                self._consec_nonfinite[k] = 0
            else:
                # RT-35: explicitly track non-finite drops and auto-disable after N consecutive NaNs
                self.nonfinite_drops[k] = self.nonfinite_drops.get(k, 0) + 1
                self._consec_nonfinite[k] = self._consec_nonfinite.get(k, 0) + 1
                diag[f"nonfinite_drop/{k}"] = float(self.nonfinite_drops[k])
                if controller is not None and self._consec_nonfinite[k] >= self.max_consec_nonfinite:
                    controller.disable_family(
                        k,
                        reason=f"rt35_auto_disable:{self._consec_nonfinite[k]}_consecutive_nonfinite",
                    )
        diag["nonfinite_drops_total"] = float(sum(self.nonfinite_drops.values()))
        return fams, diag

    @torch.no_grad()
    def evaluate_sentinel_metrics(
        self,
        wav_syn: torch.Tensor,
        wav_gt: torch.Tensor,
        *,
        f0_hz: torch.Tensor | None = None,
        vuv: torch.Tensor | None = None,
    ) -> dict[str, float]:
        """Compute detached per-feature active AND frozen-sentinel errors on ``controller_dev`` (RT-33)."""
        _, sub_metrics = self._run_families(
            wav_syn, wav_gt, f0_hz=f0_hz, vuv=vuv, wav_syn_draw2=None, speed=1.0, update_banks=False,
        )
        return sub_metrics


__all__ = [
    "HPL_VERSION", "Route", "PairingType", "ROUTE_PAIRINGS", "CORE_GROUPS", "PROTECTED_GROUPS", "PairingError",
    "LossPiece", "ProductionLossOutput", "HplV6ProductionLoss",
    "SENTINEL_PARTITION_V6", "sentinel_partition_sha256", "compute_signed_overshoot",
    "compute_sentinel_active_correlations", "Hvo6WaveformFamilySuite",
]
