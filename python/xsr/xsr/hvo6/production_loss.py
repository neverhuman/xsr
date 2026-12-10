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

import contextlib
import enum
import functools
import math
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Mapping, Sequence

import torch
import torch.nn as nn

from .contracts import as_fp, fp32_region, one_sided_huber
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
        "active": ("F1/posterior", "F1/harmonic", "F1/cycle", "F1/lpc_flatness", "F1/lpc_phase_var", "F1/glottal_asym", "F1/psht"),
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
        "active": ("F3/transport_ms", "F3/energy", "F3/vot_microjerk", "F3/onset_slope", "F3/closure_floor"),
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
        "active": ("F7/shape", "F7/level", "F7/breath_div"),
        "sentinel": ("F7/effort",),
    },
    "F8": {
        "active": ("F8/clock/240", "F8/clock/480", "F8/clock/960", "F8/clock/1920"),
        "sentinel": ("F8/prominence", "F8/curvature"),
    },
}


def sentinel_terms(family: str) -> tuple[str, ...]:
    """Sentinel sub-terms of ``family`` from the pinned partition, family prefix stripped
    (``F2`` -> ``("profile/diffuse", "air/air_slope_db_oct", "air/scint")``)."""
    pre = f"{family}/"
    return tuple(t[len(pre):] for t in SENTINEL_PARTITION_V6[family]["sentinel"])


#: Single-utterance human reference feature specification across all 8 hvo6 families (F1..F8).
#: Used by ``build_refbank_v6.py``, ``ReferenceBankV6``, and ``AntiGoodhartSentinelAuditor``
#: so every family has >= 3 single-utterance descriptors for a true 70/30 active/sentinel split.
UTTERANCE_FEATURE_SPEC_V6: tuple[tuple[str, str], ...] = (
    # F1: pitch, voicing, glottal source, LP residual & PSHT cycle physics
    ("F1/f0_med_oct", "F1"),
    ("F1/voicing_frac", "F1"),
    ("F1/cpp_db", "F1"),
    ("F1/lpc_kurtosis", "F1"),
    ("F1/lpc_flatness", "F1"),
    ("F1/lpc_phase_var", "F1"),
    ("F1/psht_rps_var", "F1"),
    ("F1/psht_hf_sync", "F1"),
    # F2: frication & upper-octave air band
    ("F2/air_ratio_db", "F2"),
    ("F2/edge_ridge_db", "F2"),
    ("F2/roughness_db", "F2"),
    ("F2/comod", "F2"),
    ("F2/air_slope_db_oct", "F2"),
    ("F2/scint", "F2"),
    # F3: stop-release & transient sharpness
    ("F3/onset_rate_hz", "F3"),
    ("F3/attack_slope_p95_db_ms", "F3"),
    ("F3/hf_crest_db", "F3"),
    ("F3/onset_pre_echo_db", "F3"),
    # F4: vocal tract envelope & nasal balance
    ("F4/centroid_oct", "F4"),
    ("F4/low_centroid_oct", "F4"),
    ("F4/mid_centroid_oct", "F4"),
    ("F4/tilt_db", "F4"),
    ("F4/nasal_ratio_db", "F4"),
    ("F4/flatness_db", "F4"),
    # F5: coupled physiological state dynamics
    ("F5/logE_std", "F5"),
    ("F5/logF0_std", "F5"),
    ("F5/h1_h2_mean", "F5"),
    ("F5/pulse_lock_mean", "F5"),
    ("F5/periodicity_1_4k", "F5"),
    ("F5/logE_logF0_corr", "F5"),
    # F6: guarded circular phase coherence & harmonic balance
    ("F6/phase_time_coh", "F6"),
    ("F6/phase_freq_coh", "F6"),
    ("F6/psht_odd_even_db", "F6"),
    # F7: breath, room tone & respiratory dynamic range
    ("F7/breath_frac", "F7"),
    ("F7/room_tone_frac", "F7"),
    ("F7/pause_level_db", "F7"),
    ("F7/speech_dyn_range_db", "F7"),
    # F8: cyclostationary clock excess & peak ceiling
    ("F8/clock_480", "F8"),
    ("F8/clock_240", "F8"),
    ("F8/hf_ratio_db", "F8"),
    ("F8/true_peak_dbfs", "F8"),
)


@torch.no_grad()
def extract_utterance_features_v6(
    wav: torch.Tensor,
    sr: int = 48_000,
    *,
    return_state: bool = False,
) -> dict[str, float] | tuple[dict[str, float], dict[str, Any]]:
    """Extract all 41 single-utterance F1..F8 human/model descriptors from one 48 kHz waveform.

    Accepts ``wav`` as ``[T]`` or ``[1, T]`` (numpy or torch).  Always returns finite floats.
    When ``return_state=True``, also returns ``{"state_tracks": [12, N], "valid_mask": [N], "manifold_24d": [24]}``.
    """
    import numpy as _np
    from .auditory import SharedFP32STFTCache, fft_freqs
    from .contracts import complex_power, db, masked_corr, safe_stft
    from .coupling import physiological_state_tracks
    from .events import detect_onsets, fast_envelope_db, respiratory_state_masks
    from .source import (
        SOURCE_RES,
        cepstral_peak_prominence,
        lp_residual_analytic_phase_var,
        lp_residual_frames,
        lp_residual_spectral_flatness,
        psht_cycle_features,
    )
    from .stochastic import air_features

    if not isinstance(wav, torch.Tensor):
        w = torch.as_tensor(_np.asarray(wav, dtype=_np.float32))
    else:
        w = wav.detach().float()
    if w.dim() == 1:
        w = w[None]
    elif w.shape[0] > 1:
        w = w[:1]
    T = int(w.shape[-1])
    dur_s = max(float(T) / float(sr), 1e-3)
    cache = SharedFP32STFTCache()

    # 12-track physiological state (200 Hz)
    tr = physiological_state_tracks(w, cache=cache)
    S = tr.values  # [1, 12, N]
    v = tr.valid_mask  # [1, N]
    v_sum = v.sum(-1).clamp_min(1.0)
    mu12 = (S * v[:, None, :]).sum(-1) / v_sum[:, None]  # [1, 12]
    var12 = (((S - mu12[..., None]) ** 2) * v[:, None, :]).sum(-1) / v_sum[:, None]
    sd12 = torch.sqrt(var12 + 1e-4)  # [1, 12]
    m24 = torch.cat([mu12[0], sd12[0]], dim=-1)  # [24]

    # F1: source, CPP, LP residual, PSHT
    P = cache.power(w, SOURCE_RES)
    N = min(P.shape[-1], v.shape[-1])
    P = P[..., :N]
    vN = v[..., :N]
    f0_hz = 2.0 ** S[:, 1, :N]
    cpp = cepstral_peak_prominence(P, sr=sr)
    cpp_mean = float(((cpp * vN).sum() / vN.sum().clamp_min(1.0)).item())

    res = lp_residual_frames(w)
    vk = torch.nn.functional.interpolate(vN[:, None, :], size=res.shape[1], mode="linear", align_corners=False)[:, 0]
    m2 = (res * res).mean(-1)
    kurt = torch.log1p((res ** 4).mean(-1) / (m2 + 1e-10) ** 2)
    flat_lp = lp_residual_spectral_flatness(res)
    pvar_lp = lp_residual_analytic_phase_var(res)
    vk_sum = vk.sum().clamp_min(1.0)
    lpc_kurt_v = float(((kurt * vk).sum() / vk_sum).item())
    lpc_flat_v = float(((flat_lp * vk).sum() / vk_sum).item())
    lpc_pvar_v = float(((pvar_lp * vk).sum() / vk_sum).item())

    psht_f = psht_cycle_features(w, f0_hz, vN, sr=sr)
    voiced_f0 = S[0, 1, :N][vN[0] > 0.5]
    f0_med_oct = float(voiced_f0.median().item()) if voiced_f0.numel() > 0 else float(mu12[0, 1].item())

    # F2: air-band features
    P_air = cache.power(w, (1920, 2048, 480))
    air_d = air_features(P_air)

    # F3: onset / transient sharpness
    on = detect_onsets(w)
    n_onsets = float(on["valid"].sum().item())
    env_hi = fast_envelope_db(w, 1500.0)[0]  # [T]
    dlt2 = max(1, int(round(0.002 * sr)))
    if env_hi.numel() > dlt2:
        sl2 = (env_hi[dlt2:] - env_hi[:-dlt2]) / 2.0  # dB/ms
        k95 = min(sl2.numel() - 1, int(0.95 * sl2.numel()))
        attack_p95 = float(torch.sort(sl2).values[k95].item())
    else:
        attack_p95 = 0.0
    eh_s = torch.sort(env_hi).values
    hf_crest = float((eh_s[min(eh_s.numel() - 1, int(0.99 * eh_s.numel()))] - eh_s[eh_s.numel() // 2]).item())
    pre_echo_vals: list[float] = []
    if n_onsets > 0:
        pos_valid = on["positions"][0][on["valid"][0]]
        for p0 in pos_valid.tolist():
            if p0 > 2400 and p0 + 1000 < env_hi.numel():
                fl = float(env_hi[p0 - 2160 : p0 - 960].mean().item())
                pr = float(env_hi[p0 - 720 : p0 - 192].mean().item()) - fl
                pre_echo_vals.append(pr)
    pre_echo_db = float(_np.mean(pre_echo_vals)) if pre_echo_vals else 0.0

    # F5: logE-logF0 lag-0 correlation
    ef_corr = float(masked_corr(S[:, 0, :N], S[:, 1, :N], vN, eps=1e-4)[0].item())

    # F6: guarded circular phase coherence (time & frequency) on voiced harmonic bins
    X_ph = safe_stft(w, 1024, 240, 960)  # [1, F, Np]
    f_ph = fft_freqs(1024, sr, X_ph)
    sel_ph = (f_ph >= 100.0) & (f_ph <= 4000.0)
    Xs = X_ph[:, sel_ph, :]
    Np_ph = min(Xs.shape[-1], vN.shape[-1])
    Xs = Xs[..., :Np_ph]
    vp = vN[:, None, :Np_ph]
    mag_s = torch.sqrt(complex_power(Xs) + 1e-12)
    ur, ui = Xs.real / mag_s, Xs.imag / mag_s
    if Np_ph >= 2:
        tr_c = ur[..., 1:] * ur[..., :-1] + ui[..., 1:] * ui[..., :-1]
        ti_c = ui[..., 1:] * ur[..., :-1] - ur[..., 1:] * ui[..., :-1]
        wt = vp[..., 1:] * vp[..., :-1]
        wt_s = wt.sum().clamp_min(1.0)
        mr_t = (tr_c * wt).sum() / wt_s
        mi_t = (ti_c * wt).sum() / wt_s
        ph_time_coh = float(torch.sqrt(mr_t * mr_t + mi_t * mi_t + 1e-12).item())
    else:
        ph_time_coh = 0.0
    if Xs.shape[1] >= 2:
        fr_c = ur[:, 1:, :] * ur[:, :-1, :] + ui[:, 1:, :] * ui[:, :-1, :]
        fi_c = ui[:, 1:, :] * ur[:, :-1, :] - ur[:, 1:, :] * ui[:, :-1, :]
        wf = vp.expand_as(fr_c)
        wf_s = wf.sum().clamp_min(1.0)
        mr_f = (fr_c * wf).sum() / wf_s
        mi_f = (fi_c * wf).sum() / wf_s
        ph_freq_coh = float(torch.sqrt(mr_f * mr_f + mi_f * mi_f + 1e-12).item())
    else:
        ph_freq_coh = 0.0

    # F7: respiratory states & dynamic range
    rst = respiratory_state_masks(w, voicing=vN, onset_mask=on["mask"])
    lev10 = rst["level_db"][0]
    lev_s = torch.sort(lev10).values
    p10_db = float(lev_s[min(lev_s.numel() - 1, int(0.10 * lev_s.numel()))].item())
    p95_db = float(lev_s[min(lev_s.numel() - 1, int(0.95 * lev_s.numel()))].item())

    # F8: unvoiced 4-12 kHz cyclic envelope modulation excess at hop 480 & 240 + true peak
    um = (1.0 - vN).clamp(0.0, 1.0)
    P_clk = cache.power(w, (480, 512, 120))
    f_clk = fft_freqs(512, sr, P_clk)
    hi_clk = (f_clk >= 4000.0) & (f_clk <= 12000.0)
    e_clk = db(P_clk[:, hi_clk].sum(1), -120.0)  # [1, N_clk] at 400 Hz
    um_c = torch.nn.functional.interpolate(um[:, None, :], size=e_clk.shape[-1], mode="linear", align_corners=False)[:, 0]
    ec_c = (e_clk - e_clk.mean(-1, keepdim=True)) * um_c
    n_c = ec_c.shape[-1]
    if n_c >= 16:
        E_spec = complex_power(torch.fft.rfft(ec_c, dim=-1))[0]
        f_mod = torch.fft.rfftfreq(n_c, d=120.0 / float(sr)).to(E_spec)
        med_bg = float(E_spec[1:].median().item()) + 1e-12
        def _line_excess(hz: float) -> float:
            m_l = (f_mod >= hz - 5.0) & (f_mod <= hz + 5.0)
            if not bool(m_l.any()):
                return 0.0
            return float(10.0 * math.log10((float(E_spec[m_l].max().item()) + 1e-12) / med_bg))
        clk_480 = _line_excess(sr / 480.0)
        clk_240 = _line_excess(sr / 240.0)
    else:
        clk_480 = clk_240 = 0.0
    tp_db = float(20.0 * math.log10(max(float(w.abs().max().item()), 1e-8)))

    feats: dict[str, float] = {
        "F1/f0_med_oct": f0_med_oct,
        "F1/voicing_frac": float(vN.mean().item()),
        "F1/cpp_db": cpp_mean,
        "F1/lpc_kurtosis": lpc_kurt_v,
        "F1/lpc_flatness": lpc_flat_v,
        "F1/lpc_phase_var": lpc_pvar_v,
        "F1/psht_rps_var": float(psht_f["rps_var"][0].item()),
        "F1/psht_hf_sync": float(psht_f["hf_pulse_sync_2_16k"][0].item()),
        "F2/air_ratio_db": float(air_d["air_ratio_db"][0].item()),
        "F2/edge_ridge_db": float(air_d["edge_ridge_db"][0].item()),
        "F2/roughness_db": float(air_d["roughness_db"][0].item()),
        "F2/comod": float(air_d["comod"][0].item()),
        "F2/air_slope_db_oct": float(air_d["air_slope_db_oct"][0].item()),
        "F2/scint": float(air_d["scint"][0].item()),
        "F3/onset_rate_hz": n_onsets / dur_s,
        "F3/attack_slope_p95_db_ms": attack_p95,
        "F3/hf_crest_db": hf_crest,
        "F3/onset_pre_echo_db": pre_echo_db,
        "F4/centroid_oct": float(mu12[0, 2].item()),
        "F4/low_centroid_oct": float(mu12[0, 3].item()),
        "F4/mid_centroid_oct": float(mu12[0, 4].item()),
        "F4/tilt_db": float(mu12[0, 5].item()),
        "F4/nasal_ratio_db": float(mu12[0, 8].item()),
        "F4/flatness_db": float(mu12[0, 7].item()),
        "F5/logE_std": float(sd12[0, 0].item()),
        "F5/logF0_std": float(sd12[0, 1].item()),
        "F5/h1_h2_mean": float(mu12[0, 10].item()),
        "F5/pulse_lock_mean": float(mu12[0, 11].item()),
        "F5/periodicity_1_4k": float(mu12[0, 9].item()),
        "F5/logE_logF0_corr": ef_corr,
        "F6/phase_time_coh": ph_time_coh,
        "F6/phase_freq_coh": ph_freq_coh,
        "F6/psht_odd_even_db": float(psht_f["odd_even"][0].item()),
        "F7/breath_frac": float(rst["breath"].mean().item()),
        "F7/room_tone_frac": float(rst["room_tone"].mean().item()),
        "F7/pause_level_db": p10_db,
        "F7/speech_dyn_range_db": p95_db - p10_db,
        "F8/clock_480": clk_480,
        "F8/clock_240": clk_240,
        "F8/hf_ratio_db": float(mu12[0, 6].item()),
        "F8/true_peak_dbfs": tp_db,
    }
    # Guarantee finite floats for every entry
    feats = {k: (float(val) if math.isfinite(float(val)) else 0.0) for k, val in feats.items()}
    if return_state:
        return feats, {
            "state_tracks": S[0].detach().cpu().numpy().astype(_np.float32),
            "valid_mask": v[0].detach().cpu().numpy().astype(_np.float32),
            "manifold_24d": m24.detach().cpu().numpy().astype(_np.float64),
        }
    return feats


def load_refbank_v6(path: str | Any) -> Any:
    """Load a frozen :class:`ReferenceBankV6` from either ``refbank_v6.npz`` (verifying ``.sha256`` if present)
    or ``<prefix>.safetensors`` + ``<prefix>.json``.  Attaches ``state_track_loc`` / ``state_track_scale``
    and ``manifold_24d_*`` arrays when present.
    """
    import hashlib
    import json
    from pathlib import Path
    import numpy as _np
    from .reference_bank import ReferenceBankV6

    p = Path(path)
    if p.suffix == ".npz":
        if not p.is_file():
            raise FileNotFoundError(f"refbank_v6 not found: {p}")
        sha_path = Path(str(p) + ".sha256")
        if sha_path.is_file():
            expected = sha_path.read_text(encoding="utf-8").strip().split()[0]
            actual = hashlib.sha256(p.read_bytes()).hexdigest()
            if actual != expected:
                raise ValueError(f"refbank_v6 SHA-256 mismatch for {p}: expected {expected}, got {actual}")
        with _np.load(str(p), allow_pickle=False) as z:
            meta = json.loads(str(z["meta_json"].item()))
            bank = ReferenceBankV6(
                feature_ids=list(meta["feature_ids"]),
                families=list(meta["families"]),
                median=_np.asarray(z["median"], dtype=_np.float64),
                mad=_np.asarray(z["mad"], dtype=_np.float64),
                iqr=_np.asarray(z["iqr"], dtype=_np.float64),
                quantiles=_np.asarray(z["quantiles"], dtype=_np.float64),
                covariance=_np.asarray(z["covariance"], dtype=_np.float64),
                whitening=_np.asarray(z["whitening"], dtype=_np.float64),
                shrinkage=float(meta["shrinkage"]),
                noise_floor=_np.asarray(z["noise_floor"], dtype=_np.float64),
                split_half_reliability=_np.asarray(z["split_half_reliability"], dtype=_np.float64),
                vif=_np.asarray(z["vif"], dtype=_np.float64),
                channel_invariance=_np.asarray(z["channel_invariance"], dtype=_np.float64),
                reliability=_np.asarray(z["reliability"], dtype=_np.float64),
                partition=dict(meta["partition"]),
                n_samples=int(meta["n_samples"]),
                n_sessions=int(meta["n_sessions"]),
                metadata=dict(meta.get("metadata") or {}),
            )
            for extra_k in (
                "state_track_loc", "state_track_scale",
                "manifold_24d_median", "manifold_24d_mad", "manifold_24d_quantiles", "manifold_24d_noise_floor",
            ):
                if extra_k in z.files:
                    arr = _np.asarray(z[extra_k], dtype=_np.float64)
                    setattr(bank, extra_k, arr)
                    bank.metadata[extra_k] = arr.tolist()
        return bank

    bank = ReferenceBankV6.load(p)
    for extra_k in (
        "state_track_loc", "state_track_scale",
        "manifold_24d_median", "manifold_24d_mad", "manifold_24d_quantiles", "manifold_24d_noise_floor",
    ):
        if extra_k in bank.metadata:
            setattr(bank, extra_k, _np.asarray(bank.metadata[extra_k], dtype=_np.float64))
    return bank


def _signed_robust_z(gen, ref) -> float:
    """``(median(gen) - median(ref)) / (1.4826 * MAD(ref))``, preserving sign."""
    import numpy as _np
    med_r = float(_np.median(ref))
    mad = float(_np.median(_np.abs(ref - med_r)))
    scale = max(1.4826 * mad, 1e-6)
    return (float(_np.median(gen)) - med_r) / scale


def compute_signed_overshoot(
    gen_samples: Mapping[str, Sequence[float]],
    ref_samples: Mapping[str, Sequence[float]],
    partition: Mapping[str, Mapping[str, Sequence[str]]] = SENTINEL_PARTITION_V6,
) -> dict[str, float]:
    """Per-family mean signed robust z against the human sample (keeps sign; 0 on identity)."""
    import numpy as _np
    out: dict[str, float] = {}
    for fam, spec in partition.items():
        terms: list[float] = []
        for fid in list(spec["active"]) + list(spec["sentinel"]):
            g = gen_samples.get(fid)
            r = ref_samples.get(fid)
            if not g or not r or len(g) < 2 or len(r) < 2:
                continue
            ga = _np.asarray(g, dtype=_np.float64)
            ra = _np.asarray(r, dtype=_np.float64)
            if not (_np.isfinite(ga).all() and _np.isfinite(ra).all()):
                continue
            terms.append(_signed_robust_z(ga, ra))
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


def canonical_sha256(obj: Any) -> str:
    """SHA-256 of the canonical (sorted-key, compact) JSON encoding of ``obj``."""
    import hashlib
    import json
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def sentinel_partition_sha256(partition: Mapping[str, Mapping[str, Sequence[str]]] | None = None) -> str:
    """Hash of a loss partition (default: the pinned ``SENTINEL_PARTITION_V6``)."""
    part = SENTINEL_PARTITION_V6 if partition is None else partition
    payload = {f: {"active": list(v["active"]), "sentinel": list(v["sentinel"])} for f, v in sorted(part.items())}
    return canonical_sha256(payload)


def effective_loss_partition(w_pct: float = 0.0, closure_floor: bool = True) -> dict[str, dict[str, tuple[str, ...]]]:
    """The partition the loss actually trains under.  ``w_pct > 0`` trains ``F5/pct`` (planned ablation), so it
    moves from sentinel to active; refuses if that would leave F5 without any sentinel term."""
    part = {f: {"active": tuple(v["active"]), "sentinel": tuple(v["sentinel"])} for f, v in SENTINEL_PARTITION_V6.items()}
    if not closure_floor:        # --closure-floor-weight 0: the guard is not trained, so it is not an active term
        part["F3"] = {"active": tuple(t for t in part["F3"]["active"] if t != "F3/closure_floor"),
                      "sentinel": part["F3"]["sentinel"]}
    if float(w_pct) > 0.0:
        f5 = part["F5"]
        if "F5/pct" in f5["sentinel"]:
            sen = tuple(t for t in f5["sentinel"] if t != "F5/pct")
            if not sen:
                raise ValueError("w_pct > 0 would leave F5 without any sentinel term (RT-33): refusing")
            part["F5"] = {"active": f5["active"] + ("F5/pct",), "sentinel": sen}
    return part


#: Bank (single-utterance) feature id -> the loss term(s) of ``SENTINEL_PARTITION_V6`` whose training drives it.
#: Direct: the loss matches that very quantity of reference and render.  F5/swd: the 24-D summary it matches is
#: exactly the valid-weighted mean and std of the 12 state tracks (``extract_utterance_features_v6`` m24), so
#: every state-track mean/std feature is trained through it.  An empty tuple = no F1..F8 term drives the feature.
BANK_FEATURE_TO_LOSS_TERMS: dict[str, tuple[str, ...]] = {
    "F1/f0_med_oct": ("F1/posterior",),
    "F1/voicing_frac": (),
    "F1/cpp_db": ("F1/cpp",),
    "F1/lpc_kurtosis": ("F1/kurtosis",),
    "F1/lpc_flatness": ("F1/lpc_flatness",),
    "F1/lpc_phase_var": ("F1/lpc_phase_var",),
    "F1/psht_rps_var": ("F1/psht",),
    "F1/psht_hf_sync": ("F1/psht",),
    "F2/air_ratio_db": ("F2/air/air_ratio_db",),
    "F2/edge_ridge_db": ("F2/air/edge_ridge_db",),
    "F2/roughness_db": ("F2/air/roughness_db",),
    "F2/comod": ("F2/air/comod",),
    "F2/air_slope_db_oct": ("F2/air/air_slope_db_oct",),
    "F2/scint": ("F2/air/scint",),
    "F3/onset_rate_hz": (),
    "F3/attack_slope_p95_db_ms": ("F3/onset_slope",),
    "F3/hf_crest_db": (),
    "F3/onset_pre_echo_db": ("F3/onset_slope",),          # onset_slope_loss has an explicit one-sided pre-echo term
    "F4/centroid_oct": ("F5/swd",),
    "F4/low_centroid_oct": ("F5/swd",),
    "F4/mid_centroid_oct": ("F5/swd",),
    "F4/tilt_db": ("F5/swd",),
    "F4/nasal_ratio_db": ("F5/swd",),
    "F4/flatness_db": ("F5/swd",),
    "F5/logE_std": ("F5/swd",),
    "F5/logF0_std": ("F5/swd",),
    "F5/h1_h2_mean": ("F5/swd",),
    "F5/pulse_lock_mean": ("F5/swd",),
    "F5/periodicity_1_4k": ("F5/swd",),
    "F5/logE_logF0_corr": ("F5/lagged",),                 # lag-0 entry of the lagged cross-moment tensor
    "F6/phase_time_coh": ("F6/time",),
    "F6/phase_freq_coh": ("F6/freq",),
    "F6/psht_odd_even_db": ("F1/psht",),                   # psht_scales include odd_even
    "F7/breath_frac": (),
    "F7/room_tone_frac": (),
    "F7/pause_level_db": ("F7/level",),
    "F7/speech_dyn_range_db": (),
    "F8/clock_480": ("F8/clock/480",),
    "F8/clock_240": ("F8/clock/240",),
    "F8/hf_ratio_db": ("F5/swd",),
    "F8/true_peak_dbfs": (),
}


def effective_audit_partition(
    feature_ids: Sequence[str],
    families: Sequence[str],
    loss_partition: Mapping[str, Mapping[str, Sequence[str]]] | None = None,
    mapping: Mapping[str, Sequence[str]] | None = None,
) -> dict[str, Any]:
    """Classify bank features by what the loss trains (the loss partition is the single source of truth).

    A feature is ``active`` if ANY mapped loss term is active, ``sentinel`` if it has mapped terms and ALL are
    sentinels, ``undriven`` if no loss term drives it (measured, but not evidence of transfer).  Groups by the
    bank family.  Returns ``{"partition": {fam: {"active","sentinel","undriven"}}, "classes": {fid: cls}}``."""
    lp = SENTINEL_PARTITION_V6 if loss_partition is None else loss_partition
    mp = BANK_FEATURE_TO_LOSS_TERMS if mapping is None else mapping
    active = {t for v in lp.values() for t in v["active"]}
    sentinel = {t for v in lp.values() for t in v["sentinel"]}
    classes: dict[str, str] = {}
    part: dict[str, dict[str, list[str]]] = {}
    for fid, fam in zip(feature_ids, families):
        if fid not in mp:
            raise KeyError(f"bank feature {fid!r} has no entry in BANK_FEATURE_TO_LOSS_TERMS")
        terms = tuple(mp[fid])
        unknown = [t for t in terms if t not in active and t not in sentinel]
        if unknown:
            raise KeyError(f"{fid}: mapped loss terms not in the loss partition: {unknown}")
        if not terms:
            cls = "undriven"
        elif any(t in active for t in terms):
            cls = "active"
        else:
            cls = "sentinel"
        classes[fid] = cls
        part.setdefault(fam, {"active": [], "sentinel": [], "undriven": []})[cls].append(fid)
    return {"partition": part, "classes": classes}


def closure_floor_windows(y_ref: torch.Tensor, max_events: int = 16, stride: int = 12) -> tuple[torch.Tensor, torch.Tensor]:
    """Closure intervals of the REFERENCE, from F3's own stop-release detector (``events.detect_onsets``): the
    detector's closure window is the 40 ms ``[onset-45 ms, onset-5 ms)``.  Returns sample indices
    ``[B, E, 40 ms / stride]`` (every ``stride`` samples) and a validity mask ``[B, E]``.  No gradient."""
    from .events import MS, detect_onsets
    with torch.no_grad():
        on = detect_onsets(y_ref.detach(), max_events=max_events)
        off = torch.arange(-45 * MS, -5 * MS, stride, device=y_ref.device)
        idx = on["positions"][..., None] + off
        valid = on["valid"] & (idx[..., 0] >= 0) & (idx[..., -1] < y_ref.shape[-1])
        return idx.clamp(0, y_ref.shape[-1] - 1), valid


def closure_floor_loss(y_hat: torch.Tensor, y_ref: torch.Tensor, margin_db: float = 3.0, knee: float = 1.0,
                       max_events: int = 16) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """RT-46 one-sided closure-floor guard for ``F3/onset_slope``.

    The benchmark measures onset rise relative to each onset's own pre-onset level, so faint noise in stop closures
    shortens the measured rise without sharpening the attack.  This term penalises the generated signal ONLY where its
    mean > 1.5 kHz level (the detector's own measure, dB) inside the reference's closure intervals exceeds the
    reference's level there by more than ``margin_db``; pseudo-Huber on the excess, exactly zero value and zero
    gradient at or below ``reference + margin`` (it never pushes closures quieter than the recording)."""
    from .events import fast_envelope_db
    yh, yr = as_fp(y_hat), as_fp(y_ref).detach()
    n = min(yh.shape[-1], yr.shape[-1])
    yh, yr = yh[..., :n], yr[..., :n]
    zero = yh.sum() * 0.0
    if n < 110 * (48_000 // 1000):
        return zero, {"excess_db": zero.detach(), "n_events": zero.detach()}
    with fp32_region(yh.device.type):
        idx, valid = closure_floor_windows(yr, max_events=max_events)
        Lh = fast_envelope_db(yh).gather(1, idx.flatten(1)).view(idx.shape).mean(-1)
        with torch.no_grad():
            Lr = fast_envelope_db(yr).gather(1, idx.flatten(1)).view(idx.shape).mean(-1)
        excess = Lh - Lr - float(margin_db)
        v = valid.to(yh.dtype)
        loss = (one_sided_huber(excess, knee) * v).sum() / v.sum().clamp_min(1.0) / 20.0   # same /20 dB scale as onset_slope
        mean_ex = (excess.detach().clamp_min(0.0) * v).sum() / v.sum().clamp_min(1.0)
    return loss + zero, {"excess_db": mean_ex, "n_events": v.sum().detach()}


@torch.no_grad()
def closure_floor_diag(y: torch.Tensor, max_events: int = 16) -> dict[str, float]:
    """Log-only: closures detected in ``y`` by F3's own detector -> number of onsets and the mean > 1.5 kHz level inside
    those closures in dB relative to the clip RMS (NaN when none are detected)."""
    from .events import fast_envelope_db
    y = as_fp(y).detach()
    if y.dim() == 1:
        y = y[None]
    y = y[:1]
    idx, valid = closure_floor_windows(y, max_events=max_events)
    n = int(valid.sum())
    if n == 0:
        return {"n_onsets": 0, "floor_db_rel_rms": float("nan")}
    lv = fast_envelope_db(y).gather(1, idx.flatten(1)).view(idx.shape).mean(-1)[valid].mean()
    rms_db = 10.0 * torch.log10(y.pow(2).mean().clamp_min(1e-20))
    return {"n_onsets": n, "floor_db_rel_rms": float(lv - rms_db)}


class Hvo6WaveformFamilySuite(nn.Module):
    """Differentiable F1..F8 physiological waveform loss suite enforcing RT-33 (active/sentinel split),
    RT-35 (non-finite drop tracking + auto-disable), and v6 breakthrough upgrades:
    PSHT cycle-harmonic & pulse-synchrony (F1), onset_slope_loss (F3), BatchBreathDiversityLoss (F7),
    non-circular twin_view (train-only), frozen ReferenceBankV6 scaling (F5), and Route B
    free_run_manifold_loss (quantile_w1_deadzone + CrossFamilyRankGaussSlicedW2Loss +
    ConditionalBiasedRBFMMDLoss + PairedDifferenceCalibrationLoss).
    """

    def __init__(
        self,
        sr: int = 48_000,
        *,
        enforce_sentinel_split: bool = True,
        max_consec_nonfinite: int = 5,
        use_twin_view: bool = True,
        w_pct: float = 0.0,
        closure_floor_weight: float | None = None,
        closure_floor_margin_db: float = 3.0,
    ):
        super().__init__()
        from .auditory import SharedFP32STFTCache
        from .coupling import (
            ConditionalBiasedRBFMMDLoss,
            CrossFamilyRankGaussSlicedW2Loss,
            PairedDifferenceCalibrationLoss,
            ProductionCouplingLoss,
            ShrinkageCovarianceCouplingLoss,
            SlicedW2Loss,
            physiological_state_tracks,
            quantile_w1_deadzone,
            twin_view,
        )
        from .events import (
            BatchBreathDiversityLoss,
            BreathAndRespiratoryLoss,
            PerEventConsonantTransportLoss,
            breath_shapes,
            onset_slope_loss,
            respiratory_state_masks,
        )
        from .phase import GuardedCircularPhaseLoss
        from .source import GlottalSourceLoss
        from .stochastic import (
            FricationAirLoss,
            MaskedCyclicClockExcessLoss,
            AIR_SCALES,
            TargetAnchoredTwoDrawKernelLoss,
            sentinel_air_keys,
            stochastic_texture_embedding,
            texture_embedding_dim,
        )
        from .tract import VocalTractLoss

        self.sr = int(sr)
        self.enforce_sentinel_split = bool(enforce_sentinel_split)
        self.use_twin_view = bool(use_twin_view)
        # Effective partition = what is actually trained: w_pct > 0 (planned ablation) moves F5/pct to active.
        self.w_pct = float(w_pct)
        # RT-46: closure-floor guard for F3/onset_slope.  None = tied to the onset_slope weight (on whenever it is on).
        self.f3_onset_slope_weight = 0.35
        self.f3_closure_floor_weight = (self.f3_onset_slope_weight if closure_floor_weight is None
                                        else float(closure_floor_weight))
        self.f3_closure_floor_margin_db = float(closure_floor_margin_db)
        self._refresh_partition()
        self._audit_state: dict[str, torch.Tensor] | None = None     # fixed audit banks (RT-50)
        self.max_consec_nonfinite = int(max_consec_nonfinite)
        self.nonfinite_drops: dict[str, int] = {f: 0 for f in NOMINAL_FAMILY_SHARES}
        self._consec_nonfinite: dict[str, int] = {f: 0 for f in NOMINAL_FAMILY_SHARES}
        self.last_support_counts: dict[str, int] = {f: 1 for f in NOMINAL_FAMILY_SHARES}

        self._stft_cache_cls = SharedFP32STFTCache
        # RT-45: the two-draw texture embedding drops the F2 air sentinels (derived from the partition),
        # so the kernel loss cannot train on them.  Without the split nothing is held out (full 94-D).
        _tex_exclude = sentinel_air_keys() if self.enforce_sentinel_split else ()
        self._tex_emb = functools.partial(stochastic_texture_embedding, exclude_air=_tex_exclude)
        self._state_tracks = physiological_state_tracks
        self._onset_slope_loss = onset_slope_loss
        self._closure_floor_loss = closure_floor_loss
        self._twin_view = twin_view
        self._breath_shapes = breath_shapes
        self._resp_masks = respiratory_state_masks
        self._quantile_w1_deadzone = quantile_w1_deadzone

        if self.enforce_sentinel_split:
            # Physically mask every sentinel sub-term to weight=0.0 so ZERO gradient can ever leak!
            self.f1_source = GlottalSourceLoss(
                weights={
                    "posterior": 1.0, "harmonic": 1.0, "cpp": 0.0, "kurtosis": 0.0, "cycle": 0.35,
                    "lpc_flatness": 0.35, "lpc_phase_var": 0.50, "glottal_asym": 0.35, "psht": 0.30,
                },
                use_cycle=True, mvf_hz=12_000.0, cycle_w1_blend=0.70,
            )
            self.f2_fric = FricationAirLoss(exclude_terms=sentinel_terms("F2"))
            self.f3_events = PerEventConsonantTransportLoss(w_transport=1.0, w_energy=0.5, w_lag=0.0, w_microjerk=0.5)
            self.f4_tract = VocalTractLoss(
                weights={"envelope": 1.0, "delta": 1.0, "delta2": 0.0, "velo": 1.0, "subglottal": 0.0},
            )
            self.f5_coupling = ProductionCouplingLoss(w_lagged=1.0, w_pct=self.w_pct, tremor_beta=0.0)
            self.f6_phase = GuardedCircularPhaseLoss(w_time=1.0, w_freq=0.0)
            self.f7_breath = BreathAndRespiratoryLoss(w_shape=1.0, w_level=0.5, w_effort=0.0)
            self.f8_clock = MaskedCyclicClockExcessLoss(w_prominence=0.0, w_curvature=0.0)
        else:
            self.f1_source = GlottalSourceLoss(
                weights={"lpc_flatness": 0.35, "lpc_phase_var": 0.50, "glottal_asym": 0.35, "psht": 0.30},
                use_cycle=True, mvf_hz=12_000.0, cycle_w1_blend=0.70,
            )
            self.f2_fric = FricationAirLoss()
            self.f3_events = PerEventConsonantTransportLoss(w_microjerk=0.5)
            self.f4_tract = VocalTractLoss()
            self.f5_coupling = ProductionCouplingLoss(tremor_beta=0.0)
            self.f6_phase = GuardedCircularPhaseLoss()
            self.f7_breath = BreathAndRespiratoryLoss()
            self.f8_clock = MaskedCyclicClockExcessLoss()

        _legacy_dim = texture_embedding_dim(())          # 94: pre-RT-45 layout, 88 profile + 6 air
        _legacy_drop = tuple(88 + list(AIR_SCALES).index(k) for k in _tex_exclude)
        self.f2_two_draw = TargetAnchoredTwoDrawKernelLoss(
            dim=texture_embedding_dim(_tex_exclude), legacy_dim=_legacy_dim, legacy_drop=_legacy_drop,
        )
        self.f7_breath_div = BatchBreathDiversityLoss(target=0.85, scale=0.02)
        self.f7_breath_div_weight = 0.25

        # Joint manifold matching over 24D active-only physiological state summary (12 means + 12 stds)
        self.f5_swd = SlicedW2Loss(dim=24, n_projections=128, bank_size=1024, seed=6)
        self.f5_cov = ShrinkageCovarianceCouplingLoss(dim=24, bank_size=128, shrinkage=0.10)
        # Route B free-run manifold losses
        self.f5_mmd = ConditionalBiasedRBFMMDLoss(dim=24, min_events=4, min_utts=2)
        self.f5_pdc = PairedDifferenceCalibrationLoss()
        self.f5_rg_sw2 = CrossFamilyRankGaussSlicedW2Loss(dim=24, n_projections=128, bank_size=1024, seed=6)

        # Frozen ReferenceBankV6 buffers (populated via set_reference_bank)
        self.register_buffer("_ref_state_loc", torch.zeros(12))
        self.register_buffer("_ref_state_scale", torch.ones(12))
        self.register_buffer("_has_ref_state", torch.zeros((), dtype=torch.bool))
        self.register_buffer("_ref_m24_q", torch.zeros(24, 65))
        self.register_buffer("_ref_m24_mad", torch.ones(24))
        self.register_buffer("_ref_m24_nf", torch.zeros(24))
        self.register_buffer("_has_ref_m24", torch.zeros((), dtype=torch.bool))
        self.register_buffer("_mmd_ref_bank", torch.zeros(0, 24))
        self.register_buffer("_mmd_ref_utts", torch.zeros(0, dtype=torch.long))
        self._mmd_utt_counter = 0

    def _refresh_partition(self) -> None:
        self.partition = self._compute_partition(self.w_pct)
        self.partition_sha256 = sentinel_partition_sha256(self.partition)

    def _compute_partition(self, w_pct: float):
        return (effective_loss_partition(w_pct, closure_floor=self.f3_closure_floor_weight > 0.0)
                if self.enforce_sentinel_split else SENTINEL_PARTITION_V6)

    def set_pct_weight(self, w_pct: float) -> None:
        """The one supported way to change the F5/pct weight after construction: same checks (refuses if F5 would
        be left without a sentinel; state unchanged then) and same effective-partition / hash update as ``w_pct=``."""
        w = float(w_pct)
        if w < 0.0:
            raise ValueError("w_pct must be >= 0")
        part = self._compute_partition(w)            # may raise: nothing has been modified yet
        self.w_pct = w
        self.f5_coupling.w_pct = w
        self.partition, self.partition_sha256 = part, sentinel_partition_sha256(part)

    @torch.no_grad()
    def set_reference_bank(self, ref_bank: Any) -> None:
        """Load frozen 12-track state loc/scale and 24D manifold quantiles from a :class:`ReferenceBankV6`."""
        if ref_bank is None:
            return
        meta = getattr(ref_bank, "metadata", {}) or {}
        loc = getattr(ref_bank, "state_track_loc", meta.get("state_track_loc"))
        sc = getattr(ref_bank, "state_track_scale", meta.get("state_track_scale"))
        if loc is not None and sc is not None:
            self._ref_state_loc.copy_(torch.as_tensor(loc, dtype=self._ref_state_loc.dtype, device=self._ref_state_loc.device))
            self._ref_state_scale.copy_(
                torch.as_tensor(sc, dtype=self._ref_state_scale.dtype, device=self._ref_state_scale.device).clamp_min(1e-4)
            )
            self._has_ref_state.fill_(True)
        mq = getattr(ref_bank, "manifold_24d_quantiles", meta.get("manifold_24d_quantiles"))
        mmad = getattr(ref_bank, "manifold_24d_mad", meta.get("manifold_24d_mad"))
        mnf = getattr(ref_bank, "manifold_24d_noise_floor", meta.get("manifold_24d_noise_floor"))
        if mq is not None:
            self._ref_m24_q.copy_(torch.as_tensor(mq, dtype=self._ref_m24_q.dtype, device=self._ref_m24_q.device))
            if mmad is not None:
                self._ref_m24_mad.copy_(
                    torch.as_tensor(mmad, dtype=self._ref_m24_mad.dtype, device=self._ref_m24_mad.device).clamp_min(1e-4)
                )
            if mnf is not None:
                self._ref_m24_nf.copy_(
                    torch.as_tensor(mnf, dtype=self._ref_m24_nf.dtype, device=self._ref_m24_nf.device).clamp_min(0.0)
                )
            self._has_ref_m24.fill_(True)

    def _active_manifold_summary(self, wav: torch.Tensor, cache) -> torch.Tensor:
        """Utterance-level 24D active physiological state summary (12 voiced track means + 12 stds)."""
        tr = self._state_tracks(wav, cache)
        v = tr.valid_mask[:, None, :]
        denom = v.sum(-1).clamp_min(1.0)
        mu = (tr.values * v).sum(-1) / denom
        var = (((tr.values - mu[..., None]) ** 2) * v).sum(-1) / denom
        sd = torch.sqrt(var + 1e-4)
        return torch.cat([mu, sd], dim=-1)  # [B, 24]

    def _resolve_ref_state(self, ref_bank: Any, device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        if ref_bank is not None:
            meta = getattr(ref_bank, "metadata", {}) or {}
            loc = getattr(ref_bank, "state_track_loc", meta.get("state_track_loc"))
            sc = getattr(ref_bank, "state_track_scale", meta.get("state_track_scale"))
            if loc is not None and sc is not None:
                return (
                    torch.as_tensor(loc, device=device, dtype=dtype),
                    torch.as_tensor(sc, device=device, dtype=dtype).clamp_min(1e-4),
                )
        if bool(self._has_ref_state.item()):
            return self._ref_state_loc.to(device=device, dtype=dtype), self._ref_state_scale.to(device=device, dtype=dtype)
        return None, None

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
        apply_twin_view: bool = False,
        f0_first_center_s: float = 0.0,
        ref_bank: Any = None,
    ) -> tuple[dict[str, torch.Tensor], dict[str, float]]:
        from .contracts import resample_mask
        from .coupling import _shift_crop_pad

        y_hat = wav_syn.float()
        y_ref = wav_gt.float()
        y_d2 = wav_syn_draw2.float() if wav_syn_draw2 is not None else None
        eff_f0_t0 = float(f0_first_center_s)
        # Masks as seen by F2/F4/F6/F7.  F1 consumes the original tracks and is corrected through its first-centre
        # offset (below); the others take the track itself, so it must follow the augmentation shift.
        vuv_m, f0_m = vuv, f0_hz

        # Optional non-circular twin_view applied identically to (y_hat, y_ref[, y_d2]) during training only
        if apply_twin_view and self.training and self.use_twin_view and y_hat.shape[-1] >= 64:
            ms = min(480, max(0, y_hat.shape[-1] // 16))
            (y_hat, y_ref), tv_p = self._twin_view(y_hat, y_ref, max_shift=ms, return_params=True)
            if y_d2 is not None:
                y_d2 = _shift_crop_pad(y_d2, int(tv_p["shift"]), 48) * tv_p["gain"].to(y_d2.dtype)
            eff_f0_t0 = eff_f0_t0 + float(tv_p["shift"]) / float(self.sr)
            # twin_view delays the audio by `shift` samples (positive = later); a 10 ms-hop mask frame therefore
            # describes audio `shift / sr` seconds later.  Same convention/interpolation as F1's first-centre path.
            if int(tv_p["shift"]) != 0:
                _ds = float(tv_p["shift"]) / float(self.sr)
                if vuv is not None:
                    vuv_m = resample_mask(vuv, vuv.shape[-1], y_hat, first_center_s=_ds, dst_hop_s=0.010)
                if f0_hz is not None:
                    f0_m = resample_mask(f0_hz, f0_hz.shape[-1], y_hat, first_center_s=_ds, dst_hop_s=0.010)

        cache = self._stft_cache_cls()

        l_f1, d1 = self.f1_source(
            y_hat, y_ref, f0_ref=f0_hz, voicing_ref=vuv, cache=cache,
            ref_first_center_s=eff_f0_t0, update_bank=update_banks,
        )
        l_f2, d2 = self.f2_fric(y_hat, y_ref, voicing_ref=vuv_m, cache=cache)
        if y_d2 is not None:
            z1 = self._tex_emb(y_hat)
            z2 = self._tex_emb(y_d2)
            zr = self._tex_emb(y_ref).detach()
            l_td, _ = self.f2_two_draw(z1, z2, zr)
            l_f2 = l_f2 + 0.5 * l_td

        l_f3, d3 = self.f3_events(y_hat, y_ref)
        d3 = dict(d3)
        l_os = self._onset_slope_loss(y_hat, y_ref)
        l_f3 = l_f3 + self.f3_onset_slope_weight * l_os
        d3["onset_slope"] = l_os.detach()
        if self.f3_closure_floor_weight > 0.0:
            l_cf, cf_aux = self._closure_floor_loss(y_hat, y_ref, margin_db=self.f3_closure_floor_margin_db)
            l_f3 = l_f3 + self.f3_closure_floor_weight * l_cf
            d3["closure_floor"] = l_cf.detach()
            d3["closure_floor_excess_db"] = cf_aux["excess_db"]

        l_f4, d4 = self.f4_tract(y_hat, y_ref, f0_ref=f0_m, voicing_ref=vuv_m, cache=cache)

        ref_loc, ref_scale = self._resolve_ref_state(ref_bank, y_hat.device, y_hat.dtype)
        l_f5, d5 = self.f5_coupling(
            y_hat, y_ref, speed=speed, speed_ref=1.0, cache=cache, ref_loc=ref_loc, ref_scale=ref_scale,
        )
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

        l_f6, d6 = self.f6_phase(y_hat, y_ref, f0_ref=f0_m, voicing_ref=vuv_m)

        with torch.no_grad():
            resp_states = self._resp_masks(y_ref, voicing=vuv_m)
        l_f7, d7 = self.f7_breath(y_hat, y_ref, states=resp_states, voicing_ref=vuv_m)
        d7 = dict(d7)
        if y_hat.shape[0] >= 2:
            b_mask = resp_states["breath"]
            with torch.no_grad():
                ref_b_shapes, _ = self._breath_shapes(y_ref, b_mask)
            syn_b_shapes, syn_b_pres = self._breath_shapes(y_hat, b_mask)
            l_bdiv, _ = self.f7_breath_div(syn_b_shapes, presence=syn_b_pres, ref_shapes=ref_b_shapes)
            l_f7 = l_f7 + self.f7_breath_div_weight * l_bdiv
            d7["breath_div"] = l_bdiv.detach()
        else:
            d7["breath_div"] = y_hat.new_zeros(())

        l_f8, d8 = self.f8_clock(y_hat, y_ref, cache=cache)

        # Record batch event support counts for controller.set_step_factors(support=...)
        B_cur = int(y_hat.shape[0])
        n_on = int(float(d3.get("valid_events", torch.tensor(0.0)).detach().item()))
        breath_mass = float(resp_states["breath"].sum().item())
        self.last_support_counts = {
            "F1": B_cur,
            "F2": B_cur,
            "F3": max(n_on, B_cur),  # onset_slope_loss is always supported on speech clips
            "F4": B_cur,
            "F5": B_cur,
            "F6": B_cur,
            "F7": B_cur if (breath_mass > 0.05 or B_cur > 0) else 0,
            "F8": B_cur,
        }

        raw = {"F1": l_f1, "F2": l_f2, "F3": l_f3, "F4": l_f4, "F5": l_f5, "F6": l_f6, "F7": l_f7, "F8": l_f8}
        sub_metrics: dict[str, float] = {}
        for fam, dd in (("F1", d1), ("F2", d2), ("F3", d3), ("F4", d4), ("F5", d5), ("F6", d6), ("F7", d7), ("F8", d8)):
            for sk, sv in dd.items():
                if isinstance(sv, torch.Tensor) and sv.numel() == 1:
                    val = float(sv.detach().item())
                    if math.isfinite(val):
                        sub_metrics[f"{fam}/{sk}"] = val
        return raw, sub_metrics

    def free_run_manifold_loss(
        self,
        wav_free: torch.Tensor,
        wav_ref: torch.Tensor,
        *,
        wav_free_draw2: torch.Tensor | None = None,
        ref_bank: Any = None,
        utt_ids: torch.Tensor | None = None,
        cond_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Stage 3 Route B free-run distributional manifold objective.

        Combines:
          - ``quantile_w1_deadzone`` against frozen 65-pt human quantiles with ``2 * delta_f`` dead-zone,
          - ``CrossFamilyRankGaussSlicedW2Loss`` spanning cross-family 24D utterance summaries,
          - ``ConditionalBiasedRBFMMDLoss`` (whitened multi-bandwidth RBF MMD^2 with FIFO reference pool),
          - ``PairedDifferenceCalibrationLoss`` (second-take variance calibration).
        """
        yf = wav_free.float()
        yr = wav_ref.float().detach()
        cache = self._stft_cache_cls()
        zm = self._active_manifold_summary(yf, cache)
        with torch.no_grad():
            zr = self._active_manifold_summary(yr, cache)

        B = zm.shape[0]
        # Resolve frozen 65-pt quantiles, robust MAD scale, and split-half noise floor
        ref_q = ref_mad = ref_nf = None
        if ref_bank is not None:
            meta = getattr(ref_bank, "metadata", {}) or {}
            mq = getattr(ref_bank, "manifold_24d_quantiles", meta.get("manifold_24d_quantiles"))
            mmad = getattr(ref_bank, "manifold_24d_mad", meta.get("manifold_24d_mad"))
            mnf = getattr(ref_bank, "manifold_24d_noise_floor", meta.get("manifold_24d_noise_floor"))
            if mq is not None:
                ref_q = torch.as_tensor(mq, device=zm.device, dtype=zm.dtype)
                if mmad is not None:
                    ref_mad = torch.as_tensor(mmad, device=zm.device, dtype=zm.dtype).clamp_min(1e-4)
                if mnf is not None:
                    ref_nf = torch.as_tensor(mnf, device=zm.device, dtype=zm.dtype).clamp_min(0.0)
        elif bool(self._has_ref_m24.item()):
            ref_q = self._ref_m24_q.to(device=zm.device, dtype=zm.dtype)
            ref_mad = self._ref_m24_mad.to(device=zm.device, dtype=zm.dtype)
            ref_nf = self._ref_m24_nf.to(device=zm.device, dtype=zm.dtype)

        # 1. CDM v2 1D quantile_w1_deadzone
        if ref_q is not None:
            dz = 2.0 * ref_nf if ref_nf is not None else 0.0
            l_qw1 = self._quantile_w1_deadzone(zm, ref_q, deadzone=dz, scale=ref_mad)
        else:
            from .contracts import sorted_quantile
            qs = torch.linspace(0.0, 1.0, 65, device=zr.device, dtype=zr.dtype)
            emp_q = sorted_quantile(zr, qs, dim=0).T.contiguous()
            l_qw1 = self._quantile_w1_deadzone(zm, emp_q, deadzone=0.0)

        # 2. CrossFamilyRankGaussSlicedW2Loss
        l_rg_sw2, _ = self.f5_rg_sw2(zm, zr, ref_quantiles=ref_q, update_bank=self.training)

        # 3. ConditionalBiasedRBFMMDLoss (with detached FIFO ref bank for small batches)
        m_utt = utt_ids.to(zm.device) if utt_ids is not None else torch.arange(B, device=zm.device, dtype=torch.long)
        with torch.no_grad():
            new_r_utts = torch.arange(
                self._mmd_utt_counter, self._mmd_utt_counter + zr.shape[0], device=zm.device, dtype=torch.long
            )
            self._mmd_utt_counter += int(zr.shape[0])
            if self._mmd_ref_bank.shape[0] > 0:
                zr_pool = torch.cat([self._mmd_ref_bank.to(zr), zr], dim=0)[-64:]
                ru_pool = torch.cat([self._mmd_ref_utts.to(new_r_utts), new_r_utts], dim=0)[-64:]
            else:
                zr_pool, ru_pool = zr, new_r_utts
            if self.training:
                self._mmd_ref_bank = zr_pool.detach()
                self._mmd_ref_utts = ru_pool.detach()
        l_mmd, mmd_aux = self.f5_mmd(
            zm, zr_pool, m_utt, ru_pool,
            model_cond=cond_ids,
            ref_cond=None if cond_ids is None else torch.zeros(zr_pool.shape[0], dtype=torch.long, device=zm.device),
        )

        # 4. PairedDifferenceCalibrationLoss (second-take calibration)
        sigma_pdc = ref_mad if ref_mad is not None else zr_pool.std(dim=0, unbiased=False).clamp_min(1e-2)
        if wav_free_draw2 is not None:
            zm2 = self._active_manifold_summary(wav_free_draw2.float(), cache)
            l_pdc, _ = self.f5_pdc(zm, zm2, sigma=sigma_pdc)
        elif B >= 4:
            half = B // 2
            l_pdc, _ = self.f5_pdc(zm[:half], zm[half : 2 * half], sigma=sigma_pdc)
        else:
            l_pdc = zm.sum() * 0.0

        total = 0.50 * l_qw1 + 0.30 * l_rg_sw2 + 0.50 * l_mmd + 0.15 * l_pdc
        aux = {
            "qw1_deadzone": l_qw1.detach(),
            "rg_sw2": l_rg_sw2.detach(),
            "mmd": l_mmd.detach(),
            "mmd_supported": mmd_aux["supported"].detach(),
            "pdc": l_pdc.detach(),
        }
        return total, aux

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
        f0_first_center_s: float = 0.0,
        ref_bank: Any = None,
    ) -> tuple[dict[str, torch.Tensor], dict[str, float]]:
        raw, _ = self._run_families(
            wav_syn, wav_gt, f0_hz=f0_hz, vuv=vuv, wav_syn_draw2=wav_syn_draw2,
            speed=speed, update_banks=True, apply_twin_view=True,
            f0_first_center_s=f0_first_center_s, ref_bank=ref_bank,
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
        f0_first_center_s: float = 0.0,
        ref_bank: Any = None,
    ) -> dict[str, float]:
        """Compute detached per-feature active AND frozen-sentinel errors on ``controller_dev`` (RT-33).
        Twin-view augmentation is strictly OFF during evaluation/sentinel audits.

        RT-50: the audit is a pure function of (weights, clips, a FIXED audit state).  The training-time FIFO banks
        that F1/cycle, F5/swd and F5/cov read are captured once (first audit = baseline, or ``load_audit_state``),
        swapped in for the duration of the call and the live training state restored bit-exactly afterwards.
        """
        if self._audit_state is None:
            self._audit_state = self.capture_audit_state()
        with self._audit_state_swapped():
            _, sub_metrics = self._run_families(
                wav_syn, wav_gt, f0_hz=f0_hz, vuv=vuv, wav_syn_draw2=None,
                speed=1.0, update_banks=False, apply_twin_view=False,
                f0_first_center_s=f0_first_center_s, ref_bank=ref_bank,
            )
        for term in self.audit_excluded_terms():          # terms whose fixed bank is degenerate are not measured
            sub_metrics.pop(term, None)
        return sub_metrics

    #: (module, its audit buffers, minimum rows for a meaningful read, the terms that read them).  With a bank below the
    #: minimum at capture (e.g. a baseline taken at step 0) the term degenerates for the whole run: F5/cov is the constant
    #: 0.0 (pool < 3 rows), F1/cycle loses its W1 distribution part (no F1/cycle_w1) and F5/swd becomes a plain one-sample
    #: squared distance - different quantities from the trained ones, so they are EXCLUDED rather than measured.
    AUDIT_BANK_TERMS: tuple[tuple[str, tuple[str, ...], int, tuple[str, ...]], ...] = (
        ("f1_source", ("_cyc_bank_h", "_cyc_bank_r"), 1, ("F1/cycle", "F1/cycle_w1")),
        ("f5_swd", ("bank",), 1, ("F5/swd",)),
        ("f5_cov", ("bank_m", "bank_r"), 2, ("F5/cov",)),
    )

    def audit_excluded_terms(self) -> dict[str, str]:
        """``{term: reason}`` excluded from the audit because its fixed audit bank is too small (derived from the
        captured/loaded audit state, hence identical after a checkpoint round trip)."""
        if self._audit_state is None:
            return {}
        out: dict[str, str] = {}
        for m, bufs, min_rows, terms in self.AUDIT_BANK_TERMS:
            rows = min(int(self._audit_state[f"{m}.{b}"].shape[0]) for b in bufs)
            if rows < min_rows:
                for t in terms:
                    out[t] = f"audit bank {m} has {rows} row(s) at capture (< {min_rows}): term would be constant/batch-only"
        return out

    # ---------------------------------------------------------------------------------------------------------
    # Audit state (RT-50).  Everything evaluate_sentinel_metrics READS that training WRITES:
    #   F1 cycle FIFO banks (source.py _cyc_bank_h/_r), F5 SlicedW2 bank (coupling.py SlicedW2Loss.bank),
    #   F5 shrinkage-covariance banks (coupling.py bank_m/bank_r); plus last_support_counts, which an audit call writes.
    # Not read by the audit: MMD bank / utterance counter, two-draw kernel scale (free-run / two-draw paths only).
    # ---------------------------------------------------------------------------------------------------------
    AUDIT_STATE_BUFFERS: tuple[tuple[str, str], ...] = (
        ("f1_source", "_cyc_bank_h"), ("f1_source", "_cyc_bank_r"), ("f5_swd", "bank"),
        ("f5_cov", "bank_m"), ("f5_cov", "bank_r"),
    )

    def capture_audit_state(self) -> dict[str, torch.Tensor]:
        """Clone of the live training banks (call once, at the baseline refresh)."""
        return {f"{m}.{b}": getattr(self, m)._buffers[b].detach().clone() for m, b in self.AUDIT_STATE_BUFFERS}

    def audit_state_dict(self) -> dict[str, torch.Tensor] | None:
        """The fixed audit state for the checkpoint (None before the first audit)."""
        return None if self._audit_state is None else {k: v.clone() for k, v in self._audit_state.items()}

    def load_audit_state(self, state: Mapping[str, torch.Tensor] | None) -> None:
        if state is None:
            self._audit_state = None
            return
        want = {f"{m}.{b}" for m, b in self.AUDIT_STATE_BUFFERS}
        if set(state) != want:
            raise KeyError(f"audit state keys {sorted(state)} != {sorted(want)}")
        self._audit_state = {k: torch.as_tensor(v).detach().clone() for k, v in state.items()}

    @contextlib.contextmanager
    def _audit_state_swapped(self):
        live = {(m, b): getattr(self, m)._buffers[b] for m, b in self.AUDIT_STATE_BUFFERS}
        live_counts = dict(self.last_support_counts)
        try:
            for m, b in self.AUDIT_STATE_BUFFERS:
                ref = live[(m, b)]
                getattr(self, m)._buffers[b] = self._audit_state[f"{m}.{b}"].clone().to(device=ref.device, dtype=ref.dtype)
            yield
        finally:
            for (m, b), t in live.items():
                getattr(self, m)._buffers[b] = t                    # the very same tensor objects: bit-exact
            self.last_support_counts = live_counts


__all__ = [
    "HPL_VERSION", "Route", "PairingType", "ROUTE_PAIRINGS", "CORE_GROUPS", "PROTECTED_GROUPS", "PairingError",
    "LossPiece", "ProductionLossOutput", "HplV6ProductionLoss",
    "SENTINEL_PARTITION_V6", "sentinel_terms", "closure_floor_loss", "closure_floor_windows", "closure_floor_diag", "effective_loss_partition", "effective_audit_partition",
    "BANK_FEATURE_TO_LOSS_TERMS", "canonical_sha256", "UTTERANCE_FEATURE_SPEC_V6", "sentinel_partition_sha256", "compute_signed_overshoot",
    "compute_sentinel_active_correlations", "extract_utterance_features_v6", "load_refbank_v6",
    "Hvo6WaveformFamilySuite",
]
