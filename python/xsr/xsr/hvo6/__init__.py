"""XSR v6 differentiable production objective (`hvo6`), training-side only.

Lane 1 (core features & losses):
  - ``contracts``  : data contracts (FeatureTrack, SynthesisTrainingResult, LossPiece, Route, PairingType)
                     and gradient-safe primitives (pseudo_huber, safe_stft_power, safe_atan2, ...)
  - ``auditory``   : shared 48 kHz STFT cache, O(B*K*N) masking, aperiodicity-aware ERB loss,
                     true-peak hinge, band-split discriminator
  - ``source``     : F1 pitch posterior, harmonicity, CPP, regularised LPC, cycle perturbation
  - ``stochastic`` : F2 frication / air band / two-draw kernel, F8 clock excess and rate invariance
  - ``events``     : F3 per-event consonant transport, F7 breath & respiratory state
  - ``tract``      : F4 cepstral envelope, transitions, velopharyngeal port, subglottal dispersion
  - ``coupling``   : F5 physiological state, lagged moments, PCT, MMD, sliced W2, twin view
  - ``phase``      : F6 guarded circular phase

Lane 2 modules (controller, content, reference_bank, production_loss, audit) are imported when
present; their absence never breaks importing Lane 1.
"""
from __future__ import annotations

import importlib

from .contracts import (
    FAMILY_IDS,
    FAMILY_NAMES,
    SR,
    FeatureTrack,
    LossLedgerEntry,
    LossPiece,
    PairingType,
    Route,
    SynthesisTrainingResult,
    as_fp,
    deadzone_huber,
    fp32_region,
    masked_corr,
    one_sided_huber,
    pseudo_huber,
    resample_mask,
    safe_atan2,
    safe_log_power,
    safe_stft,
    safe_stft_power,
    smooth_abs,
    sorted_quantile,
    stft_track_timing,
)
from .auditory import (
    STFT_RESOLUTIONS_48K,
    AperiodicityAwareERBSpectralLoss,
    BandSplitSpectralDiscriminator48k,
    SharedFP32STFTCache,
    erb_filterbank,
    env_clock_100_200_loss,
    estimate_aperiodicity,
    fast_envelope_2ms_loss,
    masking_weights,
    min_phase_vocal_tract_prior,
    true_peak_hinge,
    uniform_filterbank,
    voiced_compressed_complex_stft_loss,
)
from .source import (
    GlottalSourceLoss,
    cepstral_peak_prominence,
    cycle_perturbation,
    harmonic_comb_mask,
    log_f0_posterior,
    lp_residual_analytic_phase_var,
    lp_residual_frames,
    lp_residual_glottal_asymmetry,
    lp_residual_kurtosis,
    lp_residual_spectral_flatness,
    nccf,
    psht_cycle_features,
    regularized_lpc,
    subband_harmonicity,
)
from .stochastic import (
    FricationAirLoss,
    MaskedCyclicClockExcessLoss,
    SpeedInvarianceRateLoss,
    TargetAnchoredTwoDrawKernelLoss,
    air_features,
    frication_contexts,
    full_band_profile,
    stochastic_texture_embedding,
)
from .events import (
    BatchBreathDiversityLoss,
    BreathAndRespiratoryLoss,
    PerEventConsonantTransportLoss,
    breath_shapes,
    detect_onsets,
    log_duration_loss,
    onset_slope_loss,
    respiratory_state_masks,
    soft_reset_cumulative_effort,
    speed_pause_target,
)
from .tract import VelopharyngealPortFluxLoss, VocalTractLoss, pitch_aware_cepstral_envelope
from .coupling import (
    STATE_TRACK_NAMES,
    ConditionalBiasedRBFMMDLoss,
    CrossFamilyRankGaussSlicedW2Loss,
    PairedDifferenceCalibrationLoss,
    ProductionCouplingLoss,
    ShrinkageCovarianceCouplingLoss,
    SlicedW2Loss,
    lagged_cross_moments,
    physiological_state_tracks,
    production_coupling_tensor,
    quantile_w1_deadzone,
    twin_view,
)
from .phase import GuardedCircularPhaseLoss
from .splits import (
    assert_train_eval_disjoint,
    compute_manifest_sha256,
    eval_and_excluded_uids,
    load_and_verify_splits,
)

LANE1_EXPORTS = [
    "FAMILY_IDS", "FAMILY_NAMES", "SR", "FeatureTrack", "LossLedgerEntry", "LossPiece", "PairingType", "Route",
    "SynthesisTrainingResult", "as_fp", "deadzone_huber", "fp32_region", "masked_corr", "one_sided_huber",
    "pseudo_huber", "resample_mask", "safe_atan2", "safe_log_power", "safe_stft", "safe_stft_power", "smooth_abs", "sorted_quantile",
    "stft_track_timing",
    "STFT_RESOLUTIONS_48K", "AperiodicityAwareERBSpectralLoss", "BandSplitSpectralDiscriminator48k",
    "SharedFP32STFTCache", "erb_filterbank", "estimate_aperiodicity", "masking_weights", "true_peak_hinge",
    "uniform_filterbank", "voiced_compressed_complex_stft_loss", "min_phase_vocal_tract_prior",
    "fast_envelope_2ms_loss",
    "GlottalSourceLoss", "cepstral_peak_prominence", "cycle_perturbation", "harmonic_comb_mask", "log_f0_posterior",
    "lp_residual_analytic_phase_var", "lp_residual_frames", "lp_residual_glottal_asymmetry", "lp_residual_kurtosis",
    "lp_residual_spectral_flatness", "nccf", "psht_cycle_features", "regularized_lpc", "subband_harmonicity",
    "FricationAirLoss", "MaskedCyclicClockExcessLoss", "SpeedInvarianceRateLoss", "TargetAnchoredTwoDrawKernelLoss",
    "air_features", "frication_contexts", "full_band_profile", "stochastic_texture_embedding",
    "BatchBreathDiversityLoss", "BreathAndRespiratoryLoss", "PerEventConsonantTransportLoss", "breath_shapes",
    "detect_onsets", "log_duration_loss", "onset_slope_loss", "respiratory_state_masks",
    "soft_reset_cumulative_effort", "speed_pause_target",
    "VelopharyngealPortFluxLoss", "VocalTractLoss", "pitch_aware_cepstral_envelope",
    "STATE_TRACK_NAMES", "ConditionalBiasedRBFMMDLoss", "CrossFamilyRankGaussSlicedW2Loss",
    "PairedDifferenceCalibrationLoss", "ProductionCouplingLoss", "ShrinkageCovarianceCouplingLoss",
    "SlicedW2Loss", "lagged_cross_moments", "physiological_state_tracks", "production_coupling_tensor",
    "quantile_w1_deadzone", "twin_view",
    "GuardedCircularPhaseLoss",
    "assert_train_eval_disjoint", "compute_manifest_sha256", "eval_and_excluded_uids", "load_and_verify_splits",
]

#: Lane 2 modules; loaded lazily-on-import if present, never required.
LANE2_MODULES = ("controller", "content", "reference_bank", "production_loss", "audit")
AVAILABLE_LANE2: dict = {}
for _name in LANE2_MODULES:
    try:
        AVAILABLE_LANE2[_name] = importlib.import_module(f"{__name__}.{_name}")
    except ImportError:
        pass
    except Exception:  # pragma: no cover - a broken optional module must not break Lane 1
        pass
globals().update(AVAILABLE_LANE2)

# Re-export core Lane-2 classes & helpers at package top level when available
_LANE2_REEXPORTS: list[str] = []
for _mod_name, _syms in (
    ("controller", (
        "NOMINAL_FAMILY_SHARES", "CoreOnlyAdamWController", "ControllerStep",
        "FullParameterBudgetController", "GradientAccumulator", "LossLedger",
        "RhoSchedule", "all_generator_grads", "project_cone", "project_cone_lists",
    )),
    ("content", ("CompleteSpanLatticeCTCLoss", "ContentLossResult")),
    ("production_loss", (
        "HplV6ProductionLoss", "Hvo6WaveformFamilySuite", "ProductionLossOutput",
        "SENTINEL_PARTITION_V6", "UTTERANCE_FEATURE_SPEC_V6", "sentinel_partition_sha256",
        "compute_signed_overshoot", "compute_sentinel_active_correlations",
        "extract_utterance_features_v6", "load_refbank_v6",
    )),
    ("reference_bank", ("ReferenceBankV6",)),
    ("audit", ("AntiGoodhartSentinelAuditor", "CorruptionBank", "read_transfer_ratio")),
):
    _mod = AVAILABLE_LANE2.get(_mod_name)
    if _mod is not None:
        for _sym in _syms:
            if hasattr(_mod, _sym):
                globals()[_sym] = getattr(_mod, _sym)
                _LANE2_REEXPORTS.append(_sym)

__all__ = LANE1_EXPORTS + ["LANE1_EXPORTS", "LANE2_MODULES", "AVAILABLE_LANE2"] + list(AVAILABLE_LANE2) + _LANE2_REEXPORTS
