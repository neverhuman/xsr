#!/usr/bin/env python3
"""Fail-closed validator & compiler for XSR v6.0.0 standardized TTS benchmarks (`benchmarks/v6/`).

Enforces ALL red-team invariants (RT-1 through RT-9):
  - RT-1: `compute_v6_super_loss` returns `(None, None)` if ANY of the 11 required inputs is missing;
          pending/unmeasured rows are strictly unranked (`composite_score: null`, never scored as 0.0).
  - RT-3: Single pinned canonical perceptual judges (`DEFAULT_WER_JUDGE`, `DEFAULT_UTMOS_JUDGE`);
          `waveform_measured` entries MUST match both pinned judges.
  - RT-5: Leave-One-Corpus-Out (LOCO) human calibration (`engine_id not in anchor_corpus_ids` for
          real-human rows) + pinned `anchor_set_sha256` in every waveform-measured receipt.
  - RT-6: Hardware speed provenance (`speed_host_cpu_model`, `speed_protocol`) + low-RTFx guard
          (`rtfx_med < 0.1` -> null power/cost economics with explicit footnote).
  - RT-8: Zero `/tmp/` paths permitted in `source_receipt_path` or `clip_manifest_path`.
  - RT-9: Separate `native_sr_hz` vs `archive_sr_hz`; Tier-B / JPC gates enforce `min(native, archive)`.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
V6_DIR = REPO_ROOT / "benchmarks" / "v6"
SCHEMA_PATH = V6_DIR / "schema" / "tts_benchmark_entry.v6.schema.json"
ENGINES_DIR = V6_DIR / "engines"
SUMMARY_DIR = V6_DIR / "summary"
PAPER_DATA_DIR = REPO_ROOT / "docs" / "paper" / "data"

SCHEMA_VERSION = "xsr.tts_benchmark_entry/v6"
FORMULA_VERSION = "xsr.hpl_v6_superloss/v3"

# RT-62: Exact two-commit frozen scorer allowlist (1b7d49e = original frozen /v3 scorer;
# 9518967 = verified output-only superset emitting sidecar <engine>.clips.json with bit-identical /v3 scores)
ALLOWED_SCORER_COMMITS: frozenset[str] = frozenset({"1b7d49e", "9518967"})

# Pinned legacy formula hash permitted ONLY on unranked `v5_migrated_pending_wav_rescore` rows awaiting fleet rescore
LEGACY_PENDING_FORMULA_HASHES: dict[str, str] = {
    "xsr.hpl_v6_superloss/v2": "a6197d19ef238a59cd0e8ad5881e53b83268f0513442f8c730aa33c027408b2e",
}

VALID_CATEGORIES = {"real_human", "xsr", "oss_cpu", "oss_gpu"}
VALID_HW = {"ground_truth", "cpu_1core", "gpu_cuda", "gpu_metal"}
VALID_SCORING_MODES = {"waveform_measured", "v5_migrated_pending_wav_rescore"}
ENGINE_ID_RE = re.compile(r"^[a-z0-9_]+$")
SHA256_RE = re.compile(r"^[a-f0-9]{64}$")

# Single canonical pinned perceptual judges (RT-3), resampler/runtime pins (RT-18 & RT-25), bootstrap pin (RT-22)
DEFAULT_WER_JUDGE = "mobiuslabsgmbh/faster-whisper-large-v3-turbo"
DEFAULT_UTMOS_JUDGE = "tarepan/SpeechMOS:v1.2.0:utmos22_strong"
TIER_A_CLOCK_TILE_ENV_BAND_HZ: tuple[float, float] = (4000.0, 7000.0)
PINNED_SOXR_VERSION = "1.1.0"
PINNED_NUMPY_MAJOR_MINOR = "1.26"
PINNED_SCIPY_VERSION = "1.16.3"
PINNED_FASTER_WHISPER_VERSION = "1.2.1"
PINNED_WHISPER_HF_REVISION = "0a363e9161cbc7ed1431c9597a8ceaf0c4f78fcf"
PINNED_UTMOS_REPO = "tarepan/SpeechMOS:v1.2.0"
PINNED_RESAMPLER: dict[str, str] = {"lib": "soxr", "version": PINNED_SOXR_VERSION, "quality": "HQ"}
BOOTSTRAP_N_BOOT = 200
BOOTSTRAP_SEED = 20260601
ECONOMICS_METHOD = "modelled_assumed_platform_tdp_w"

# RT-27: Exact 4-7 kHz hinge floors = P90 across 40 held-out multi-speaker human anchors (37 LibriTTS-R + 3 HiFi-TTS, 0 Jenny)
RT27_TILE_8PC_FLOOR_PCT = 36.98
RT27_ENV_PROM_FLOOR_DB = 2.123
RT27_CLOCK_S_FLOOR = 0.03207

# /v3 Speech-Authenticity Physiology Anchors calibrated directly from the exact same 40 held-out speakers (0 Jenny; ZERO magic numbers!)
V3_ANCHOR_BANK_FULL_SHA256 = "c1618c0f64b862d8fa7ebbc831b1244a95d8fbc10390eb162555b3bf6f8e3df2"
V3_PSHT_P10_LO = 0.1927
V3_PSHT_P90_HI = 0.4917
V3_PSHT_IQR_SCALE = 0.1784
V3_MIDBAND_SHARP_P10_FLOOR_DB = 3.5792
V3_MIDBAND_SHARP_IQR_SCALE_DB = 0.8653
V3_ONSET_RISE20_P90_CEIL_MS = 2.5003
V3_ONSET_RISE20_SCALE_MS = 0.9732  # empirical p90 - p10 (2.5003 - 1.5271)
V3_ONSET_PRE_ECHO_P90_CEIL_DB = 1.1357
V3_ONSET_PRE_ECHO_SCALE_DB = 1.6069  # empirical p90 - p10 (1.1357 - (-0.4712))
V3_MOD_GT_12_5HZ_P05_LO = 0.0883
V3_MOD_GT_12_5HZ_P95_HI = 0.1402
V3_MOD_GT_12_5HZ_SCALE = 0.0519  # empirical p95 - p05 (0.1402 - 0.0883)


def assert_pinned_runtime_versions(*, check_perceptual: bool = False) -> None:
    """RT-25: Fail-closed startup assertion ensuring scorer runtime matches hard-coded FORMULA_SPEC pins."""
    import numpy as _np
    import scipy as _sp
    import soxr as _soxr  # type: ignore

    if str(_soxr.__version__) != PINNED_SOXR_VERSION:
        raise RuntimeError(f"RT-25 pin mismatch: soxr=={_soxr.__version__} != pinned {PINNED_SOXR_VERSION}")
    if not str(_np.__version__).startswith(f"{PINNED_NUMPY_MAJOR_MINOR}."):
        raise RuntimeError(f"RT-25 pin mismatch: numpy=={_np.__version__} != pinned {PINNED_NUMPY_MAJOR_MINOR}.x")
    if str(_sp.__version__) != PINNED_SCIPY_VERSION:
        raise RuntimeError(f"RT-25 pin mismatch: scipy=={_sp.__version__} != pinned {PINNED_SCIPY_VERSION}")
    if check_perceptual:
        import faster_whisper as _fw  # type: ignore

        if str(getattr(_fw, "__version__", "")) != PINNED_FASTER_WHISPER_VERSION:
            raise RuntimeError(
                f"RT-25 pin mismatch: faster-whisper=={getattr(_fw, '__version__', '')} != pinned {PINNED_FASTER_WHISPER_VERSION}"
            )

# Exact convex weights (sum = 1.00) for `xsr.hpl_v6_superloss/v3`
V6_WEIGHTS: dict[str, float] = {
    # Pillar 1: Vocoder Clock & Tiling Hygiene (0.24, down from 0.45)
    "term_tile": 0.10,
    "term_env_clock": 0.08,
    "term_cyc_clock": 0.06,
    # Pillar 2: Speech-Authenticity Physiology (0.48, up from 0.27)
    "term_glottal_micro": 0.10,
    "term_onset_sharp": 0.08,
    "term_pct_bandpass": 0.10,
    "term_psht": 0.06,
    "term_midband_sharp": 0.06,
    "term_frication_air_mod": 0.08,
    # Pillar 3: Pinned Perceptual (0.28, unchanged)
    "term_utmos": 0.14,
    "term_wer": 0.14,
}

# RT-13 & RT-34: Strictly UNTRAINED Goodhart-free sub-score weights (ONLY tile_8pc + UTMOS22 + WER; raw sum = 0.38 -> renorm 1.00)
HELDOUT_TERM_KEYS: tuple[str, ...] = (
    "term_tile",
    "term_utmos",
    "term_wer",
)
_HELDOUT_RAW_SUM = sum(V6_WEIGHTS[k] for k in HELDOUT_TERM_KEYS)  # 0.38
V6_HELDOUT_WEIGHTS: dict[str, float] = {k: V6_WEIGHTS[k] / _HELDOUT_RAW_SUM for k in HELDOUT_TERM_KEYS}

# Canonical machine-readable formula specification & pinned SHA-256 (RT-1..RT-38, /v3)
FORMULA_SPEC: dict[str, Any] = {
    "formula_version": FORMULA_VERSION,
    "missing_input_policy": "fail_closed_return_none",
    "pinned_wer_judge": DEFAULT_WER_JUDGE,
    "pinned_whisper_hf_revision": PINNED_WHISPER_HF_REVISION,
    "pinned_utmos_judge": DEFAULT_UTMOS_JUDGE,
    "pinned_utmos_repo": PINNED_UTMOS_REPO,
    "pinned_runtime": {
        "soxr": PINNED_SOXR_VERSION,
        "numpy_major_minor": PINNED_NUMPY_MAJOR_MINOR,
        "scipy": PINNED_SCIPY_VERSION,
        "faster_whisper": PINNED_FASTER_WHISPER_VERSION,
    },
    "tier_a_clock_tile_env_band_hz": [TIER_A_CLOCK_TILE_ENV_BAND_HZ[0], TIER_A_CLOCK_TILE_ENV_BAND_HZ[1]],
    "resampler": PINNED_RESAMPLER,
    "bootstrap": {
        "n_boot": BOOTSTRAP_N_BOOT,
        "seed": BOOTSTRAP_SEED,
        "ci_level": 0.95,
    },
    "human_calibration_protocol": "per_speaker_q05_q95_no_jenny_loco",
    "anchor_bank_full_sha256": V3_ANCHOR_BANK_FULL_SHA256,
    "hinge_floor_calibration": {
        "rule": "p90_over_heldout_multispeaker_human_anchors_4_7khz_no_jenny",
        "band_hz": [TIER_A_CLOCK_TILE_ENV_BAND_HZ[0], TIER_A_CLOCK_TILE_ENV_BAND_HZ[1]],
        "n_speakers": 40,
        "max_clips_per_speaker": 64,
        "min_clips_per_speaker": 10,
        "speakers_above_zero": {"tile_8pc": 4, "env_prom_db": 4, "clock_s": 4},
    },
    "physiology_anchor_calibration": {
        "rule": "empirical_quantiles_over_40_heldout_multispeaker_human_anchors_no_jenny",
        "n_speakers": 40,
        "psht_band_rule": "p10_p90_with_iqr_scale",
        "midband_sharp_rule": "p10_floor_with_iqr_scale",
        "onset_rule": "p90_ceiling_with_p90_minus_p10_scale",
        "mod_gt_12_5hz_rule": "p05_p95_band_with_p95_minus_p05_scale",
    },
    "weights": V6_WEIGHTS,
    "heldout_terms": list(HELDOUT_TERM_KEYS),
    "heldout_renorm_divisor": round(_HELDOUT_RAW_SUM, 6),
    "anchors": {
        "tile_8pc_floor_pct": RT27_TILE_8PC_FLOOR_PCT,
        "tile_8pc_scale_pct": 20.0,
        "env_prom_floor_db": RT27_ENV_PROM_FLOOR_DB,
        "env_prom_scale_db": 3.0,
        "clock_s_floor": RT27_CLOCK_S_FLOOR,
        "clock_s_scale": 0.028,
        "psht_band_lo": V3_PSHT_P10_LO,
        "psht_band_hi": V3_PSHT_P90_HI,
        "psht_scale": V3_PSHT_IQR_SCALE,
        "midband_sharpness_floor_db": V3_MIDBAND_SHARP_P10_FLOOR_DB,
        "midband_sharpness_scale_db": V3_MIDBAND_SHARP_IQR_SCALE_DB,
        "onset_rise20_ceil_ms": V3_ONSET_RISE20_P90_CEIL_MS,
        "onset_rise20_scale_ms": V3_ONSET_RISE20_SCALE_MS,
        "onset_rise20_subweight": 0.60,
        "onset_pre_echo_ceil_db": V3_ONSET_PRE_ECHO_P90_CEIL_DB,
        "onset_pre_echo_scale_db": V3_ONSET_PRE_ECHO_SCALE_DB,
        "onset_pre_echo_subweight": 0.40,
        "fric_erb_subweight": 0.55,
        "mod_gt_12_5hz_lo": V3_MOD_GT_12_5HZ_P05_LO,
        "mod_gt_12_5hz_hi": V3_MOD_GT_12_5HZ_P95_HI,
        "mod_gt_12_5hz_scale": V3_MOD_GT_12_5HZ_SCALE,
        "mod_gt_12_5hz_subweight": 0.45,
        "utmos_ceiling": 4.35,
        "utmos_scale": 0.80,
        "wer_floor_pct": 3.5,
        "wer_scale_pct": 5.0,
    },
    "required_inputs": [
        "max_tile_8pc_hop_sweep_pct",
        "max_env_prom_db_60_250hz",
        "max_clock_s_hop_sweep",
        "glottal_micro_dist",
        "onset_rise20_ms_med",
        "onset_pre_echo_db_med",
        "pct_bandpass_dist",
        "psht_periodicity_2_4k",
        "midband_cepstral_sharpness",
        "fric_erb_dist",
        "mod_gt_12_5hz_share",
        "utmos22_mean",
        "wer_pct",
    ],
    "excluded_fields": [
        "tier_b_studio_fullband",
        "anti_goodhart_sentinel",
        "frozen_sentinel_p_human",
        "jpc_frozen_p_human_mean",
        "jpc_frozen_p_human_median",
        "air_12khz_ridge_db",
    ],
}
FORMULA_VERSION_SHA256: str = hashlib.sha256(
    json.dumps(FORMULA_SPEC, sort_keys=True, separators=(",", ":")).encode("utf-8")
).hexdigest()


def compute_v6_super_loss(metrics: dict[str, Any]) -> tuple[float | None, dict[str, float] | None]:
    """Canonical fail-closed `xsr.hpl_v6_superloss/v3` composite loss & term breakdown.

    RT-1: Returns `(None, None)` if ANY of the 13 required input metrics is `None` or non-finite.
    NEVER substitutes `0.0` (perfect score!) for an unmeasured term.
    NEVER consumes `tier_b_studio_fullband` or `anti_goodhart_sentinel`.
    """
    ta = metrics.get("tier_a_common_band", metrics)
    pc = metrics.get("perceptual", metrics)

    def _req_float(src: dict[str, Any], key: str) -> float | None:
        v = src.get(key)
        if v is None:
            return None
        try:
            fv = float(v)
        except (TypeError, ValueError):
            return None
        return fv if math.isfinite(fv) else None

    tile_pct = _req_float(ta, "max_tile_8pc_hop_sweep_pct")
    env_db = _req_float(ta, "max_env_prom_db_60_250hz")
    clk_s = _req_float(ta, "max_clock_s_hop_sweep")
    glottal_d = _req_float(ta, "glottal_micro_dist")
    rise20_ms = _req_float(ta, "onset_rise20_ms_med")
    pre_echo_db = _req_float(ta, "onset_pre_echo_db_med")
    pct_bp_d = _req_float(ta, "pct_bandpass_dist")
    psht = _req_float(ta, "psht_periodicity_2_4k")
    mid_sh = _req_float(ta, "midband_cepstral_sharpness")
    fric_d = _req_float(ta, "fric_erb_dist")
    mod_share = _req_float(ta, "mod_gt_12_5hz_share")
    utmos = _req_float(pc, "utmos22_mean")
    wer = _req_float(pc, "wer_pct")

    if any(
        v is None
        for v in (
            tile_pct, env_db, clk_s, glottal_d, rise20_ms, pre_echo_db,
            pct_bp_d, psht, mid_sh, fric_d, mod_share, utmos, wer,
        )
    ):
        return None, None

    assert tile_pct is not None and env_db is not None and clk_s is not None
    assert glottal_d is not None and rise20_ms is not None and pre_echo_db is not None
    assert pct_bp_d is not None and psht is not None and mid_sh is not None
    assert fric_d is not None and mod_share is not None and utmos is not None and wer is not None

    # Pillar 1: Vocoder Clock & Tiling Hygiene (0.24) — RT-27 P90 4-7 kHz human floors
    t_tile = max(0.0, (tile_pct - RT27_TILE_8PC_FLOOR_PCT) / 20.0)
    t_env = max(0.0, (env_db - RT27_ENV_PROM_FLOOR_DB) / 3.0)
    t_clk = max(0.0, (clk_s - RT27_CLOCK_S_FLOOR) / 0.028)

    # Pillar 2: Speech-Authenticity Physiology (0.48) — 100% calibrated from 40 held-out speakers (0 Jenny)
    t_glottal_micro = max(0.0, glottal_d)
    t_rise20 = max(0.0, (rise20_ms - V3_ONSET_RISE20_P90_CEIL_MS) / V3_ONSET_RISE20_SCALE_MS)
    t_pre_echo = max(0.0, (pre_echo_db - V3_ONSET_PRE_ECHO_P90_CEIL_DB) / V3_ONSET_PRE_ECHO_SCALE_DB)
    t_onset = 0.60 * t_rise20 + 0.40 * t_pre_echo
    t_pct_bp = max(0.0, pct_bp_d)
    t_psht = (max(0.0, V3_PSHT_P10_LO - psht) + max(0.0, psht - V3_PSHT_P90_HI)) / V3_PSHT_IQR_SCALE
    t_midsh = max(0.0, (V3_MIDBAND_SHARP_P10_FLOOR_DB - mid_sh) / V3_MIDBAND_SHARP_IQR_SCALE_DB)
    t_mod = (
        max(0.0, V3_MOD_GT_12_5HZ_P05_LO - mod_share) + max(0.0, mod_share - V3_MOD_GT_12_5HZ_P95_HI)
    ) / V3_MOD_GT_12_5HZ_SCALE
    t_fric_mod = 0.55 * max(0.0, fric_d) + 0.45 * t_mod

    # Pillar 3: Pinned Perceptual (0.28)
    t_utmos = max(0.0, (4.35 - utmos) / 0.80)
    t_wer = max(0.0, (wer - 3.5) / 5.0)

    raw_terms = {
        "term_tile": V6_WEIGHTS["term_tile"] * t_tile,
        "term_env_clock": V6_WEIGHTS["term_env_clock"] * t_env,
        "term_cyc_clock": V6_WEIGHTS["term_cyc_clock"] * t_clk,
        "term_glottal_micro": V6_WEIGHTS["term_glottal_micro"] * t_glottal_micro,
        "term_onset_sharp": V6_WEIGHTS["term_onset_sharp"] * t_onset,
        "term_pct_bandpass": V6_WEIGHTS["term_pct_bandpass"] * t_pct_bp,
        "term_psht": V6_WEIGHTS["term_psht"] * t_psht,
        "term_midband_sharp": V6_WEIGHTS["term_midband_sharp"] * t_midsh,
        "term_frication_air_mod": V6_WEIGHTS["term_frication_air_mod"] * t_fric_mod,
        "term_utmos": V6_WEIGHTS["term_utmos"] * t_utmos,
        "term_wer": V6_WEIGHTS["term_wer"] * t_wer,
    }
    score = round(max(0.0, sum(raw_terms.values())), 4)
    terms = {k: round(max(0.0, v), 4) for k, v in raw_terms.items()}
    return score, terms


def compute_v6_super_loss_heldout(metrics: dict[str, Any]) -> float | None:
    """RT-13 & RT-34: Strictly UNTRAINED Goodhart-free sub-score (`tile_8pc + UTMOS22 + WER`, renormalized to 1.00).

    Excludes ALL terms trained by hvo6 (including F8 MaskedCyclicClockExcessLoss env & clock terms!).
    Returns `None` if ANY of the 3 required untrained inputs is `None` or non-finite.
    """
    ta = metrics.get("tier_a_common_band", metrics)
    pc = metrics.get("perceptual", metrics)

    def _req_float(src: dict[str, Any], key: str) -> float | None:
        v = src.get(key)
        if v is None:
            return None
        try:
            fv = float(v)
        except (TypeError, ValueError):
            return None
        return fv if math.isfinite(fv) else None

    tile_pct = _req_float(ta, "max_tile_8pc_hop_sweep_pct")
    utmos = _req_float(pc, "utmos22_mean")
    wer = _req_float(pc, "wer_pct")
    if any(v is None for v in (tile_pct, utmos, wer)):
        return None

    assert tile_pct is not None and utmos is not None and wer is not None
    raw_sum = (
        V6_WEIGHTS["term_tile"] * max(0.0, (tile_pct - RT27_TILE_8PC_FLOOR_PCT) / 20.0)
        + V6_WEIGHTS["term_utmos"] * max(0.0, (4.35 - utmos) / 0.80)
        + V6_WEIGHTS["term_wer"] * max(0.0, (wer - 3.5) / 5.0)
    )
    return round(max(0.0, raw_sum / _HELDOUT_RAW_SUM), 4)


def _check_finite(obj: Any, path: str, errors: list[str]) -> None:
    if isinstance(obj, float):
        if not math.isfinite(obj):
            errors.append(f"{path}: non-finite float {obj}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _check_finite(v, f"{path}.{k}", errors)
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _check_finite(v, f"{path}[{i}]", errors)


def validate_entry(
    data: dict[str, Any],
    filename: str,
    schema: dict[str, Any],
    *,
    enforce_scorer_commit: bool = False,
) -> list[str]:
    errs: list[str] = []
    _check_finite(data, filename, errs)

    try:
        import jsonschema  # type: ignore

        v = jsonschema.Draft202012Validator(schema)
        for e in sorted(v.iter_errors(data), key=str):
            loc = ".".join(str(p) for p in e.path) or "<root>"
            errs.append(f"{filename}:{loc}: {e.message}")
    except ImportError:
        req_top = set(schema["required"])
        all_top = set(schema["properties"].keys())
        missing = req_top - set(data.keys())
        extra = set(data.keys()) - all_top
        if missing:
            errs.append(f"{filename}: missing top keys {sorted(missing)}")
        if extra:
            errs.append(f"{filename}: unexpected top keys {sorted(extra)}")
        if data.get("schema_version") != SCHEMA_VERSION:
            errs.append(f"{filename}: invalid schema_version={data.get('schema_version')!r}")
        eid = data.get("engine_id", "")
        if not isinstance(eid, str) or not ENGINE_ID_RE.match(eid):
            errs.append(f"{filename}: invalid engine_id={eid!r}")
        if data.get("category") not in VALID_CATEGORIES:
            errs.append(f"{filename}: invalid category={data.get('category')!r}")
        perf = data.get("performance", {})
        if perf.get("hardware_class") not in VALID_HW:
            errs.append(f"{filename}: invalid hardware_class={perf.get('hardware_class')!r}")
        prov = data.get("provenance", {})
        if prov.get("scoring_mode") not in VALID_SCORING_MODES:
            errs.append(f"{filename}: invalid scoring_mode={prov.get('scoring_mode')!r}")
        if not SHA256_RE.match(str(prov.get("wav_manifest_sha256", ""))):
            errs.append(f"{filename}: invalid wav_manifest_sha256")

    # Cross-field semantic, RT-1..RT-9 invariants
    eid = data.get("engine_id", "")
    if filename != f"{eid}.json":
        errs.append(f"{filename}: filename must equal '<engine_id>.json' (expected {eid}.json)")

    af = data.get("audio_format", {})
    native_sr = af.get("native_sr_hz", 0)
    archive_sr = af.get("archive_sr_hz", native_sr)
    eff_sr = min(native_sr, archive_sr) if (isinstance(native_sr, int) and isinstance(archive_sr, int)) else 0

    sl = data.get("v6_super_loss", {})
    ta = sl.get("tier_a_common_band", {})
    tb = sl.get("tier_b_studio_fullband")
    sent = data.get("anti_goodhart_sentinel", {})
    pc = data.get("perceptual", {})
    prov = data.get("provenance", {})
    mode = prov.get("scoring_mode")

    # RT-31: Comparable TTFA check (audible_ttfa_ms == compute_ttfa_ms + lead_silence_ms_med)
    perf_chk = data.get("performance", {})
    if isinstance(perf_chk, dict):
        c_ttfa = perf_chk.get("compute_ttfa_ms")
        ls_ms = perf_chk.get("lead_silence_ms_med")
        a_ttfa = perf_chk.get("audible_ttfa_ms")
        if all(isinstance(v, (int, float)) for v in (c_ttfa, ls_ms, a_ttfa)):
            if abs(float(a_ttfa) - (float(c_ttfa) + float(ls_ms))) > 0.5:
                errs.append(
                    f"{filename}: RT-31: audible_ttfa_ms={a_ttfa} != compute_ttfa_ms({c_ttfa}) + lead_silence_ms_med({ls_ms})"
                )

    # RT-8: Zero /tmp paths permitted in receipts
    for pkey in ("source_receipt_path", "clip_manifest_path"):
        pval = prov.get(pkey)
        if isinstance(pval, str) and pval.startswith("/tmp/"):
            errs.append(f"{filename}: RT-8 violation: provenance.{pkey} must not point to /tmp/ ({pval})")

    # RT-9: Effective SR (min(native_sr_hz, archive_sr_hz)) gates Tier-B & JPC
    if isinstance(eff_sr, int) and eff_sr > 0:
        if eff_sr < 32000 and tb is not None:
            errs.append(f"{filename}: RT-9: tier_b_studio_fullband MUST be null when effective_sr_hz ({eff_sr}) < 32000")
        if eff_sr < 44100 and isinstance(tb, dict) and tb.get("tile_8pc_12_16k_pct") is not None:
            errs.append(f"{filename}: RT-9: tile_8pc_12_16k_pct MUST be null when effective_sr_hz ({eff_sr}) < 44100")
        if eff_sr < 44100 and isinstance(sent, dict):
            if sent.get("jpc_frozen_p_human_mean") is not None or sent.get("jpc_frozen_p_human_median") is not None:
                errs.append(f"{filename}: RT-9: jpc_frozen_p_human_* MUST be null when effective_sr_hz ({eff_sr}) < 44100")
        if eff_sr >= 32000 and mode == "waveform_measured":
            if not isinstance(tb, dict) or tb.get("air_12khz_ridge_db") is None:
                errs.append(f"{filename}: waveform_measured system with effective_sr_hz={eff_sr} >= 32000 must populate air_12khz_ridge_db")

    # Anti-Goodhart firewall invariant
    if not isinstance(sent, dict) or sent.get("excluded_from_training_target") is not True:
        errs.append(f"{filename}: anti_goodhart_sentinel.excluded_from_training_target MUST be true")

    for k in ("tile_8pc_10ms_pct", "max_tile_8pc_hop_sweep_pct"):
        val = ta.get(k)
        if isinstance(val, (int, float)) and not (0.0 <= val <= 100.0):
            errs.append(f"{filename}: {k}={val} out of [0, 100]")

    # RT-26: Exact formula version string & hash check
    # Ranked `waveform_measured` entries MUST strictly match pinned `/v3` FORMULA_VERSION & FORMULA_VERSION_SHA256.
    # Unranked `v5_migrated_pending_wav_rescore` entries awaiting fleet rescore may carry either `/v3` or the exact pinned legacy `/v2` hash.
    fv = sl.get("formula_version")
    fsha = sl.get("formula_version_sha256")
    if mode == "waveform_measured":
        if fv != FORMULA_VERSION:
            errs.append(
                f"{filename}: RT-26: v6_super_loss.formula_version={fv!r} != pinned {FORMULA_VERSION!r}"
            )
        if fsha != FORMULA_VERSION_SHA256:
            errs.append(
                f"{filename}: RT-26: v6_super_loss.formula_version_sha256={fsha!r} != pinned {FORMULA_VERSION_SHA256}"
            )
    else:
        valid_pending_pair = (fv == FORMULA_VERSION and fsha == FORMULA_VERSION_SHA256) or (
            isinstance(fv, str) and LEGACY_PENDING_FORMULA_HASHES.get(fv) == fsha
        )
        if not valid_pending_pair:
            errs.append(
                f"{filename}: RT-26: pending v6_super_loss (formula_version={fv!r}, sha={fsha!r}) "
                f"does not match pinned {FORMULA_VERSION!r} ({FORMULA_VERSION_SHA256}) or pinned legacy pending hash"
            )

    # RT-22: Enforce exact canonical clip counts (153 for Jenny test_153; 100 for all other ranked entries)
    if mode == "waveform_measured":
        n_utts = af.get("n_utts")
        expected_n = 153 if eid == "real_human_jenny_l0_48k" else 100
        if n_utts != expected_n:
            errs.append(
                f"{filename}: RT-22: waveform_measured n_utts={n_utts} != required {expected_n}"
            )
        for ci_key in ("composite_ci95", "heldout_ci95"):
            ci = sl.get(ci_key)
            if not (isinstance(ci, list) and len(ci) == 2 and all(isinstance(x, (int, float)) for x in ci) and 0.0 <= float(ci[0]) <= float(ci[1])):
                errs.append(f"{filename}: RT-22: waveform_measured requires valid [lo, hi] {ci_key} (got {ci!r})")
    else:
        for ci_key in ("composite_ci95", "heldout_ci95"):
            if sl.get(ci_key) is not None:
                errs.append(f"{filename}: RT-22: pending_rescore MUST have {ci_key}=null")

    # RT-1 + RT-3 + RT-5 fail-closed checks
    if isinstance(ta, dict) and isinstance(pc, dict):
        expected_score, expected_terms = compute_v6_super_loss({
            "tier_a_common_band": ta,
            "perceptual": pc,
        })
        expected_heldout = compute_v6_super_loss_heldout({
            "tier_a_common_band": ta,
            "perceptual": pc,
        })
        recorded = sl.get("composite_score")
        recorded_heldout = sl.get("heldout_composite_score")
        tbk = sl.get("term_breakdown")

        if mode == "waveform_measured":
            # RT-1 + RT-13: Ranked waveform_measured row MUST have all 11 required inputs & both full + heldout scores
            if expected_score is None or expected_terms is None or expected_heldout is None:
                errs.append(f"{filename}: RT-1: waveform_measured entry has missing required super-loss input(s); composite cannot be ranked")
            else:
                if not isinstance(recorded, (int, float)) or abs(float(recorded) - expected_score) > 1e-3:
                    errs.append(
                        f"{filename}: v6_super_loss.composite_score={recorded!r} != canonical compute_v6_super_loss={expected_score:.4f}"
                    )
                if not isinstance(recorded_heldout, (int, float)) or abs(float(recorded_heldout) - expected_heldout) > 1e-3:
                    errs.append(
                        f"{filename}: RT-13: v6_super_loss.heldout_composite_score={recorded_heldout!r} != canonical {expected_heldout:.4f}"
                    )
                if not isinstance(tbk, dict):
                    errs.append(f"{filename}: waveform_measured entry must include non-null term_breakdown")
                else:
                    for tk, exp_v in expected_terms.items():
                        got_v = tbk.get(tk)
                        if not isinstance(got_v, (int, float)) or abs(float(got_v) - exp_v) > 1e-3:
                            errs.append(f"{filename}: term_breakdown.{tk}={got_v} != expected {exp_v:.4f}")
            # RT-3: Single pinned WER & UTMOS judge check for waveform_measured rows
            if pc.get("wer_judge") != DEFAULT_WER_JUDGE:
                errs.append(f"{filename}: RT-3: waveform_measured wer_judge={pc.get('wer_judge')!r} != pinned {DEFAULT_WER_JUDGE!r}")
            if pc.get("utmos_judge") != DEFAULT_UTMOS_JUDGE:
                errs.append(f"{filename}: RT-3: waveform_measured utmos_judge={pc.get('utmos_judge')!r} != pinned {DEFAULT_UTMOS_JUDGE!r}")
            # RT-10: Require uid_list_sha256 for waveform_measured rows
            if not SHA256_RE.match(str(prov.get("uid_list_sha256") or "")):
                errs.append(f"{filename}: RT-10: waveform_measured entry requires 64-hex provenance.uid_list_sha256")
            # RT-62: Exact two-commit frozen scorer allowlist when strict on canonical roster / enforced
            if enforce_scorer_commit:
                gsha = str(prov.get("git_sha") or "").strip()
                if gsha not in ALLOWED_SCORER_COMMITS:
                    errs.append(
                        f"{filename}: RT-62: provenance.git_sha='{gsha}' not in allowed frozen scorer commits {sorted(ALLOWED_SCORER_COMMITS)}"
                    )
            # RT-5 + RT-11: Per-speaker multi-speaker 5-95% anchors excluding Jenny + LOCO
            if not SHA256_RE.match(str(prov.get("anchor_set_sha256") or "")):
                errs.append(f"{filename}: RT-5: waveform_measured entry requires 64-hex provenance.anchor_set_sha256")
            anchors = prov.get("anchor_corpus_ids")
            n_anc_spk = prov.get("n_anchor_speakers")
            if not isinstance(anchors, list) or len(anchors) < 1:
                errs.append(f"{filename}: RT-11: waveform_measured entry requires non-empty provenance.anchor_corpus_ids")
            else:
                if any("jenny" in str(a).lower() for a in anchors):
                    errs.append(f"{filename}: RT-11 violation: Jenny MUST be excluded from anchor_corpus_ids ({anchors})")
                if eid == "real_human_librittsr_24k" and any("libri" in str(a).lower() for a in anchors):
                    errs.append(f"{filename}: RT-11 LOCO violation: LibriTTS-R must exclude librittsr from its anchors ({anchors})")
                if eid == "real_human_hifitts_44k" and any("hifi" in str(a).lower() for a in anchors):
                    errs.append(f"{filename}: RT-11 LOCO violation: HiFi-TTS must exclude hifitts from its anchors ({anchors})")
                if data.get("category") == "real_human" and eid in anchors:
                    errs.append(f"{filename}: RT-5 LOCO violation: real_human {eid} must NOT appear in its own anchor_corpus_ids ({anchors})")
            if not isinstance(n_anc_spk, int) or n_anc_spk < 3:
                errs.append(f"{filename}: RT-11: waveform_measured entry requires provenance.n_anchor_speakers >= 3 (got {n_anc_spk})")
        else:
            # RT-1: Pending rescore rows MUST remain unranked (composite_score=None, term_breakdown=None)
            if recorded is not None:
                errs.append(f"{filename}: RT-1: pending_rescore entry MUST have composite_score=null (got {recorded})")
            if recorded_heldout is not None:
                errs.append(f"{filename}: RT-13: pending_rescore entry MUST have heldout_composite_score=null (got {recorded_heldout})")
            if tbk is not None:
                errs.append(f"{filename}: RT-1: pending_rescore entry MUST have term_breakdown=null")

    return errs


def _fmt(v: Any, spec: str = ".2f", na: str = "--") -> str:
    if v is None:
        return na
    try:
        return format(float(v), spec)
    except (TypeError, ValueError):
        return na


def _tex_escape(s: str) -> str:
    return (
        s.replace("\\", r"\textbackslash{}")
        .replace("_", r"\_")
        .replace("%", r"\%")
        .replace("&", r"\&")
        .replace("#", r"\#")
    )


def _macro_name(engine_id: str) -> str:
    parts = [p.capitalize() for p in engine_id.split("_") if p]
    out = "".join(parts)
    trans = str.maketrans("0123456789", "ABCDEFGHIJ")
    return "VSix" + out.translate(trans)


# Deterministic hardware power & self-hosted cloud inference cost model
# 950 chars/min = 15.8333 chars/s => 1M chars = 17.54386 audio-hrs
AUDIO_HRS_PER_1M_CHARS = 1_000_000.0 / (950.0 * 60.0)
MIN_CREDIBLE_ECONOMICS_RTFX = 0.1


def derive_economics(entry: dict[str, Any]) -> dict[str, Any] | None:
    """Compute deterministic speed -> duty/power/energy/battery/cloud-cost economics.

    RT-6 guard: When `rtfx_med < 0.1` (>10x slower than real-time), 1x RT continuous power &
    cloud-cost extrapolations are physically non-credible and are explicitly nulled with a footnote.
    """
    p = entry["performance"]
    hw = p["hardware_class"]
    host = str(p.get("host_device", ""))
    rtfx = p.get("rtfx_med")
    if hw == "ground_truth" or rtfx is None or float(rtfx) <= 0.0:
        return None
    r = float(rtfx)
    hl = host.lower()
    if hw == "gpu_cuda":
        pwr_w = 190.0 if "4090" in hl else 210.0
        inst, hr_usd, is_mobile = "AWS g5.xlarge (1 GPU)", 1.006, False
    elif hw == "gpu_metal":
        pwr_w = 28.0
        inst, hr_usd, is_mobile = "Apple Silicon Metal GPU", 0.650, True
    else:
        if "m3" in hl:
            pwr_w, inst, hr_usd, is_mobile = 5.5, "AWS c7g.large (1 ARM vCPU)", 0.0363, True
        elif "m4" in hl or "apple" in hl:
            pwr_w, inst, hr_usd, is_mobile = 4.5, "AWS c7g.large (1 ARM vCPU)", 0.0363, True
        else:
            pwr_w, inst, hr_usd, is_mobile = 10.0, "AWS c7i.large (1 x86 vCPU)", 0.0445, True

    if r < MIN_CREDIBLE_ECONOMICS_RTFX:
        return {
            "economics_method": ECONOMICS_METHOD,
            "active_duty_pct": None,
            "active_power_profile_w": pwr_w,
            "continuous_1x_rt_power_mw": None,
            "energy_mj_per_audio_sec": None,
            "est_70wh_battery_hours": None,
            "cloud_instance_type": inst,
            "cloud_hourly_usd": hr_usd,
            "cost_usd_per_1m_chars": None,
            "cost_usd_per_1000_audio_hrs": None,
            "economics_note": f"Excluded (RT-6): rtfx_med={r:.3f} < {MIN_CREDIBLE_ECONOMICS_RTFX} (non-real-time; 1x RT duty extrapolation invalid)",
        }

    duty_pct = 100.0 / r
    power_mw = (pwr_w * 1000.0) / r
    batt_hrs = (70_000.0 / power_mw) if (is_mobile and power_mw > 0.0) else None
    cost_1m = (AUDIO_HRS_PER_1M_CHARS / r) * hr_usd
    cost_1k_hrs = (1000.0 / r) * hr_usd
    return {
        "economics_method": ECONOMICS_METHOD,
        "active_duty_pct": round(duty_pct, 3),
        "active_power_profile_w": pwr_w,
        "continuous_1x_rt_power_mw": round(power_mw, 2),
        "energy_mj_per_audio_sec": round(power_mw, 2),
        "est_70wh_battery_hours": round(batt_hrs, 1) if batt_hrs is not None else None,
        "cloud_instance_type": inst,
        "cloud_hourly_usd": hr_usd,
        "cost_usd_per_1m_chars": round(cost_1m, 4),
        "cost_usd_per_1000_audio_hrs": round(cost_1k_hrs, 2),
        "economics_note": None,
    }


def _is_ranked(entry: dict[str, Any]) -> bool:
    return (
        entry.get("provenance", {}).get("scoring_mode") == "waveform_measured"
        and entry.get("v6_super_loss", {}).get("composite_score") is not None
    )


def compile_outputs(
    entries: list[dict[str, Any]],
    *,
    summary_dir: Path = SUMMARY_DIR,
    paper_data_dir: Path | None = PAPER_DATA_DIR,
) -> dict[str, Any]:
    summary_dir.mkdir(parents=True, exist_ok=True)
    if paper_data_dir is not None:
        paper_data_dir.mkdir(parents=True, exist_ok=True)

    # RT-1: Strictly separate ranked waveform-measured rows from unranked pending_rescore rows
    ranked_raw = [e for e in entries if _is_ranked(e)]
    pending_raw = [e for e in entries if not _is_ranked(e)]

    ranked_ordered = sorted(
        ranked_raw,
        key=lambda e: (0 if e["category"] == "real_human" else 1, float(e["v6_super_loss"]["composite_score"]), e["engine_id"]),
    )
    pending_ordered = sorted(pending_raw, key=lambda e: e["engine_id"])

    def _enrich(e: dict[str, Any], status: str) -> dict[str, Any]:
        ec = dict(e)
        ec["rank_status"] = status
        ec["economics"] = derive_economics(e)
        return ec

    ranked_enriched = [_enrich(e, "ranked") for e in ranked_ordered]
    pending_enriched = [_enrich(e, "pending_rescore") for e in pending_ordered]
    all_enriched = ranked_enriched + pending_enriched

    # 1. Master JSON index
    master = {
        "schema_version": "xsr.tts_benchmark_leaderboard/v6",
        "compiled_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "n_entries": len(all_enriched),
        "n_ranked": len(ranked_enriched),
        "n_pending_rescore": len(pending_enriched),
        "n_real_human": sum(1 for e in all_enriched if e["category"] == "real_human"),
        "n_waveform_measured": len(ranked_enriched),
        "formula_version": FORMULA_VERSION,
        "formula_version_sha256": FORMULA_VERSION_SHA256,
        "pinned_wer_judge": DEFAULT_WER_JUDGE,
        "pinned_utmos_judge": DEFAULT_UTMOS_JUDGE,
        "formula_weights": V6_WEIGHTS,
        "formula_spec": FORMULA_SPEC,
        "economics_model": {
            "economics_method": ECONOMICS_METHOD,
            "chars_per_min": 950,
            "audio_hrs_per_1m_chars": round(AUDIO_HRS_PER_1M_CHARS, 4),
            "min_credible_rtfx": MIN_CREDIBLE_ECONOMICS_RTFX,
            "commercial_api_refs_usd_per_1m_chars": {
                "openai_tts_1": 15.0,
                "elevenlabs_scale_to_creator": [165.0, 300.0],
            },
        },
        "entries": all_enriched,
        "ranked_entries": ranked_enriched,
        "pending_rescore_entries": pending_enriched,
    }
    (summary_dir / "leaderboard_v6_superloss.json").write_text(
        json.dumps(master, indent=2) + "\n", encoding="utf-8"
    )

    # 2. Flat CSV
    csv_cols = [
        "engine_id", "display_name", "category", "rank_status", "scoring_mode",
        "native_sr_hz", "archive_sr_hz", "n_utts",
        "hardware_class", "host_device", "speed_host_cpu_model", "speed_protocol",
        "foreign_load_pct", "speed_run_id",
        "rtfx_med", "compute_ttfa_ms", "lead_silence_ms_med", "audible_ttfa_ms", "true_ttfa_ms_med",
        "peak_rss_mb", "artifact_mb",
        "active_duty_pct", "continuous_1x_rt_power_mw", "energy_mj_per_audio_sec",
        "est_70wh_battery_hours", "cost_usd_per_1m_chars", "cost_usd_per_1000_audio_hrs",
        "v6_super_loss", "v6_super_loss_ci95_lo", "v6_super_loss_ci95_hi",
        "v6_super_loss_heldout", "v6_super_loss_heldout_ci95_lo", "v6_super_loss_heldout_ci95_hi",
        "clock_s_10ms", "max_clock_s_hop_sweep", "worst_clock_hop_ms",
        "env_100hz_db", "max_env_prom_db_60_250hz", "peak_env_freq_hz",
        "tile_8pc_10ms_pct", "max_tile_8pc_hop_sweep_pct",
        "fric_erb_dist", "tract_slope_dist", "gci_r_med", "pause_grid_db",
        "psht_periodicity_2_4k", "midband_cepstral_sharpness",
        "pct_joint_coupling_dist", "glottal_lpr_kurtosis_dist",
        "onset_rise20_ms_med", "onset_pre_echo_db_med",
        "lpc_phase_var_med", "glottal_asym_med", "cycle_jitter_pct_med", "cycle_shimmer_db_med",
        "glottal_micro_dist", "pct_bandpass_dist", "mod_gt_12_5hz_share",
        "air_12khz_ridge_db", "tile_8pc_8_12k_pct", "tile_8pc_12_16k_pct",
        "frozen_sentinel_p_human", "jpc_frozen_p_human_mean",
        "utmos22_mean", "utmos22_median", "utmos_judge", "wer_pct", "wer_judge",
        "anchor_set_sha256",
    ]
    with open(summary_dir / "leaderboard_v6_superloss.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=csv_cols)
        w.writeheader()
        for e in all_enriched:
            p = e["performance"]
            af = e["audio_format"]
            econ = e.get("economics") or {}
            ta = e["v6_super_loss"]["tier_a_common_band"]
            tb = e["v6_super_loss"]["tier_b_studio_fullband"] or {}
            sent = e["anti_goodhart_sentinel"]
            pc = e["perceptual"]
            prov = e["provenance"]
            w.writerow({
                "engine_id": e["engine_id"],
                "display_name": e["display_name"],
                "category": e["category"],
                "rank_status": e["rank_status"],
                "scoring_mode": prov["scoring_mode"],
                "native_sr_hz": af["native_sr_hz"],
                "archive_sr_hz": af["archive_sr_hz"],
                "n_utts": af["n_utts"],
                "hardware_class": p["hardware_class"],
                "host_device": p["host_device"],
                "speed_host_cpu_model": p.get("speed_host_cpu_model"),
                "speed_protocol": p.get("speed_protocol"),
                "foreign_load_pct": p.get("foreign_load_pct"),
                "speed_run_id": p.get("speed_run_id"),
                "rtfx_med": p["rtfx_med"],
                "compute_ttfa_ms": p.get("compute_ttfa_ms"),
                "lead_silence_ms_med": p.get("lead_silence_ms_med"),
                "audible_ttfa_ms": p.get("audible_ttfa_ms"),
                "true_ttfa_ms_med": p["true_ttfa_ms_med"],
                "peak_rss_mb": p["peak_rss_mb"],
                "artifact_mb": p["artifact_mb"],
                "active_duty_pct": econ.get("active_duty_pct"),
                "continuous_1x_rt_power_mw": econ.get("continuous_1x_rt_power_mw"),
                "energy_mj_per_audio_sec": econ.get("energy_mj_per_audio_sec"),
                "est_70wh_battery_hours": econ.get("est_70wh_battery_hours"),
                "cost_usd_per_1m_chars": econ.get("cost_usd_per_1m_chars"),
                "cost_usd_per_1000_audio_hrs": econ.get("cost_usd_per_1000_audio_hrs"),
                "v6_super_loss": e["v6_super_loss"]["composite_score"],
                "v6_super_loss_ci95_lo": (e["v6_super_loss"].get("composite_ci95") or [None, None])[0],
                "v6_super_loss_ci95_hi": (e["v6_super_loss"].get("composite_ci95") or [None, None])[1],
                "v6_super_loss_heldout": e["v6_super_loss"].get("heldout_composite_score"),
                "v6_super_loss_heldout_ci95_lo": (e["v6_super_loss"].get("heldout_ci95") or [None, None])[0],
                "v6_super_loss_heldout_ci95_hi": (e["v6_super_loss"].get("heldout_ci95") or [None, None])[1],
                "clock_s_10ms": ta["clock_s_10ms"],
                "max_clock_s_hop_sweep": ta["max_clock_s_hop_sweep"],
                "worst_clock_hop_ms": ta["worst_clock_hop_ms"],
                "env_100hz_db": ta["env_100hz_db"],
                "max_env_prom_db_60_250hz": ta["max_env_prom_db_60_250hz"],
                "peak_env_freq_hz": ta["peak_env_freq_hz"],
                "tile_8pc_10ms_pct": ta["tile_8pc_10ms_pct"],
                "max_tile_8pc_hop_sweep_pct": ta["max_tile_8pc_hop_sweep_pct"],
                "fric_erb_dist": ta["fric_erb_dist"],
                "tract_slope_dist": ta["tract_slope_dist"],
                "gci_r_med": ta["gci_r_med"],
                "pause_grid_db": ta["pause_grid_db"],
                "psht_periodicity_2_4k": ta["psht_periodicity_2_4k"],
                "midband_cepstral_sharpness": ta["midband_cepstral_sharpness"],
                "pct_joint_coupling_dist": ta["pct_joint_coupling_dist"],
                "glottal_lpr_kurtosis_dist": ta["glottal_lpr_kurtosis_dist"],
                "onset_rise20_ms_med": ta.get("onset_rise20_ms_med"),
                "onset_pre_echo_db_med": ta.get("onset_pre_echo_db_med"),
                "lpc_phase_var_med": ta.get("lpc_phase_var_med"),
                "glottal_asym_med": ta.get("glottal_asym_med"),
                "cycle_jitter_pct_med": ta.get("cycle_jitter_pct_med"),
                "cycle_shimmer_db_med": ta.get("cycle_shimmer_db_med"),
                "glottal_micro_dist": ta.get("glottal_micro_dist"),
                "pct_bandpass_dist": ta.get("pct_bandpass_dist"),
                "mod_gt_12_5hz_share": ta.get("mod_gt_12_5hz_share"),
                "air_12khz_ridge_db": tb.get("air_12khz_ridge_db"),
                "tile_8pc_8_12k_pct": tb.get("tile_8pc_8_12k_pct"),
                "tile_8pc_12_16k_pct": tb.get("tile_8pc_12_16k_pct"),
                "frozen_sentinel_p_human": sent.get("frozen_sentinel_p_human"),
                "jpc_frozen_p_human_mean": sent.get("jpc_frozen_p_human_mean"),
                "utmos22_mean": pc["utmos22_mean"],
                "utmos22_median": pc["utmos22_median"],
                "utmos_judge": pc.get("utmos_judge"),
                "wer_pct": pc["wer_pct"],
                "wer_judge": pc.get("wer_judge"),
                "anchor_set_sha256": prov.get("anchor_set_sha256"),
            })

    # 3. Markdown Leaderboard (Ranked table + strictly separated Pending Rescore table)
    def _md_row(e: dict[str, Any]) -> str:
        p = e["performance"]
        af = e["audio_format"]
        econ = e.get("economics") or {}
        ta = e["v6_super_loss"]["tier_a_common_band"]
        tb = e["v6_super_loss"]["tier_b_studio_fullband"] or {}
        sent = e["anti_goodhart_sentinel"]
        pc = e["perceptual"]
        sr_str = (
            f"{af['native_sr_hz'] / 1000:.1f}k".replace(".0k", "k")
            if af["native_sr_hz"] == af["archive_sr_hz"]
            else f"{af['native_sr_hz'] / 1000:.1f}k ({af['archive_sr_hz'] // 1000}k arch)".replace(".0k", "k")
        )
        rtfx_s = f"{_fmt(p['rtfx_med'], '.1f')}x" if p["rtfx_med"] is not None else "—"
        c_t = p.get("compute_ttfa_ms")
        a_t = p.get("audible_ttfa_ms")
        if c_t is not None and a_t is not None:
            ttfa_s = f"{c_t:.1f} / {a_t:.1f} ms"
        elif a_t is not None:
            ttfa_s = f"— / {a_t:.1f} ms"
        else:
            ttfa_s = "—"
        pwr_v = econ.get("continuous_1x_rt_power_mw")
        pwr_s = (f"{pwr_v / 1000.0:.2f} W" if pwr_v >= 1000.0 else f"{pwr_v:.0f} mW") if pwr_v is not None else "—"
        cost_v = econ.get("cost_usd_per_1m_chars")
        cost_s = (f"${cost_v:.4f}" if cost_v < 0.1 else f"${cost_v:.2f}") if cost_v is not None else "—"
        cs = e["v6_super_loss"]["composite_score"]
        cs_ci = e["v6_super_loss"].get("composite_ci95")
        hl_cs = e["v6_super_loss"].get("heldout_composite_score")
        sl_s = (
            f"**{cs:.3f}** [{cs_ci[0]:.3f}, {cs_ci[1]:.3f}]"
            if (cs is not None and isinstance(cs_ci, list) and len(cs_ci) == 2)
            else (f"**{cs:.3f}**" if cs is not None else "_pending_")
        )
        hl_s = f"{hl_cs:.3f}" if hl_cs is not None else "—"
        pct_val = ta.get("pct_bandpass_dist") if ta.get("pct_bandpass_dist") is not None else ta.get("pct_joint_coupling_dist")
        pct_s = _fmt(pct_val, ".3f", "—")
        psht_s = _fmt(ta.get("psht_periodicity_2_4k"), ".3f", "—")
        air_s = f"{_fmt(tb.get('air_12khz_ridge_db'), '.1f')} dB" if tb.get("air_12khz_ridge_db") is not None else "—"
        wer_s = f"{_fmt(pc['wer_pct'], '.2f')}%" if pc["wer_pct"] is not None else "—"
        sent_v = sent.get("frozen_sentinel_p_human")
        if sent_v is None:
            sent_v = sent.get("jpc_frozen_p_human_mean")
        sent_s = _fmt(sent_v, ".3f", "—")
        name = f"**{e['display_name']}**" if e["engine_id"].startswith(("xsr_v6", "real_human")) else e["display_name"]
        return (
            f"| {name} | `{e['category']}` | {sr_str} | {rtfx_s} | {ttfa_s} | {pwr_s} | {cost_s} | {sl_s} | {hl_s} | "
            f"+{_fmt(ta['max_env_prom_db_60_250hz'], '.2f')} dB | {_fmt(ta['max_tile_8pc_hop_sweep_pct'], '.1f')}% | "
            f"{pct_s} | {psht_s} | {air_s} | {_fmt(pc['utmos22_mean'], '.2f', '—')} | {wer_s} | {sent_s} |"
        )

    md_lines = [
        "# XSR v6.0.0 Cross-Engine `v6 Super-Loss`, Physiology, Intelligibility & Economics Leaderboard",
        "",
        f"_Auto-compiled from `benchmarks/v6/engines/*.json` ({len(all_enriched)} total systems: {len(ranked_enriched)} ranked waveform-measured, {len(pending_enriched)} unranked pending fleet rescore, {master['n_real_human']} real-human references; schema `{SCHEMA_VERSION}`, formula `{FORMULA_VERSION}`, sha `{FORMULA_VERSION_SHA256[:12]}`). Anchors: per-speaker 5–95% quantiles over LibriTTS-R + HiFi-TTS (Jenny excluded). Pinned judges: WER `{DEFAULT_WER_JUDGE}`, UTMOS `{DEFAULT_UTMOS_JUDGE}`. Low-RTFx (`< {MIN_CREDIBLE_ECONOMICS_RTFX}x`) economics are omitted (`—`)._",
        "",
        "## Ranked Leaderboard (Waveform-Measured, Pinned Judges)",
        "",
        "| System | Category | SR | RTFx ↑ | Compute / Audible TTFA ↓ | Modelled Power (assumed W) ↓ | Modelled $/1M Chars ↓ | v6 Super-Loss ↓ | Held-out (tile+UTMOS+WER) ↓ | Max Clock (4–7k) ↓ | 8-PC (4–7k) ↓ | PCT Dist ↓ | PSHT 2–4k | Air 12k ↓ | UTMOS ↑ | WER ↓ | Sentinel/JPC ↑ |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for e in ranked_enriched:
        md_lines.append(_md_row(e))

    if pending_enriched:
        md_lines.extend([
            "",
            f"## Pending Fleet Rescore — Unranked ({len(pending_enriched)} systems)",
            "",
            "_Unmeasured v6 physiological or pinned-judge perceptual terms are never scored as `0.0` (RT-1/RT-3). Rows move automatically to the ranked table once rescored across the 5-node fleet._",
            "",
            "| System | Category | SR | RTFx ↑ | Modelled Power (assumed W) ↓ | Modelled $/1M Chars ↓ | v6 Super-Loss ↓ | Held-out Loss ↓ | Max Clock (4–7k) ↓ | 8-PC (4–7k) ↓ | PCT Dist ↓ | PSHT 2–4k | Air 12k ↓ | UTMOS ↑ | WER ↓ | Sentinel/JPC ↑ |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for e in pending_enriched:
            md_lines.append(_md_row(e))

    (summary_dir / "leaderboard_v6_superloss.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    # 4. LaTeX Tables & Macros (prefix `VSix`, ranked rows ONLY in leaderboard table!)
    if paper_data_dir is not None:
        tex_rows = [
            "% Auto-generated by benchmarks/v6/validate_benchmarks.py — DO NOT EDIT BY HAND",
            r"\begin{tabular}{@{}l r r r r r r r r r@{}}",
            r"\toprule",
            r"\textbf{System} & \textbf{SR} & \textbf{RTFx$\uparrow$} & \textbf{Modelled Power$\downarrow$} & \textbf{Modelled \$/1M ch$\downarrow$} & \textbf{v6 Loss$\downarrow$} & \textbf{Max Clock$\downarrow$} & \textbf{PCT$\downarrow$} & \textbf{WER$\downarrow$} & \textbf{UTMOS$\uparrow$} \\",
            r"\midrule",
        ]
        econ_rows = [
            "% Auto-generated by benchmarks/v6/validate_benchmarks.py — DO NOT EDIT BY HAND",
            r"\begin{tabular}{@{}l l r r r r r r@{}}",
            r"\toprule",
            r"\textbf{System} & \textbf{Hardware} & \textbf{RTFx$\uparrow$} & \textbf{Audible TTFA$\downarrow$} & \textbf{Duty$\downarrow$} & \textbf{Modelled Power$\downarrow$} & \textbf{Modelled 70\,Wh$\uparrow$} & \textbf{Modelled \$/1M ch$\downarrow$} \\",
            r"\midrule",
        ]
        econ_groups: dict[str, list[str]] = {"1c x86": [], "1c ARM": [], "RTX GPU": [], "Metal GPU": []}
        macro_lines = [
            "% Auto-generated by benchmarks/v6/validate_benchmarks.py — DO NOT EDIT BY HAND",
            f"\\newcommand{{\\VSixBenchCount}}{{{len(all_enriched)}}}",
            f"\\newcommand{{\\VSixRankedCount}}{{{len(ranked_enriched)}}}",
            f"\\newcommand{{\\VSixPendingCount}}{{{len(pending_enriched)}}}",
            f"\\newcommand{{\\VSixHumanCount}}{{{master['n_real_human']}}}",
            f"\\newcommand{{\\VSixMeasuredCount}}{{{master['n_waveform_measured']}}}",
            f"\\newcommand{{\\VSixFormulaShaShort}}{{{FORMULA_VERSION_SHA256[:12]}}}",
        ]
        for e in ranked_enriched:
            p = e["performance"]
            af = e["audio_format"]
            econ = e.get("economics") or {}
            ta = e["v6_super_loss"]["tier_a_common_band"]
            tb = e["v6_super_loss"]["tier_b_studio_fullband"] or {}
            sent = e["anti_goodhart_sentinel"]
            pc = e["perceptual"]
            sr_k = f"{af['native_sr_hz'] / 1000:.0f}\\,kHz"
            rtfx = f"{p['rtfx_med']:.1f}\\x" if p["rtfx_med"] is not None else "---"
            ttfa = f"{p['true_ttfa_ms_med']:.1f}\\,ms" if p["true_ttfa_ms_med"] is not None else "---"
            utmos = _fmt(pc["utmos22_mean"], ".2f", "---")
            wer_tex = f"{pc['wer_pct']:.2f}\\%" if pc["wer_pct"] is not None else "---"
            pct_val_tex = ta.get("pct_bandpass_dist") if ta.get("pct_bandpass_dist") is not None else ta.get("pct_joint_coupling_dist")
            pct_tex = _fmt(pct_val_tex, ".2f", "---")
            pwr_v = econ.get("continuous_1x_rt_power_mw")
            pwr_tex = (f"{pwr_v / 1000.0:.2f}\\,W" if pwr_v >= 1000.0 else f"{pwr_v:.0f}\\,mW") if pwr_v is not None else "---"
            cost_v = econ.get("cost_usd_per_1m_chars")
            cost_tex = (f"\\${cost_v:.4f}" if cost_v < 0.1 else f"\\${cost_v:.2f}") if cost_v is not None else "---"
            disp = _tex_escape(e["display_name"])
            if e["engine_id"].startswith("xsr_v6"):
                disp = f"\\textbf{{{disp}}}"
            cs = float(e["v6_super_loss"]["composite_score"])
            is_legacy_xsr = e["engine_id"].startswith("xsr_v") and not e["engine_id"].startswith("xsr_v6")
            if not is_legacy_xsr:
                tex_rows.append(
                    f"{disp} & {sr_k} & {rtfx} & {pwr_tex} & {cost_tex} & {cs:.3f} & "
                    f"+{ta['max_env_prom_db_60_250hz']:.1f}\\,dB & {pct_tex} & {wer_tex} & {utmos} \\\\"
                )
            if not is_legacy_xsr and econ and econ.get("continuous_1x_rt_power_mw") is not None:
                hl = p["host_device"].lower()
                hw_short = (
                    "1c ARM" if ("m3" in hl or "m4" in hl)
                    else ("RTX GPU" if p["hardware_class"] == "gpu_cuda"
                          else ("Metal GPU" if p["hardware_class"] == "gpu_metal" else "1c x86"))
                )
                duty_tex = f"{econ['active_duty_pct']:.2f}\\%" if econ["active_duty_pct"] < 100.0 else f"{econ['active_duty_pct']:.0f}\\%"
                batt_tex = f"{econ['est_70wh_battery_hours']:.0f}\\,h" if econ.get("est_70wh_battery_hours") is not None else "---"
                econ_groups[hw_short].append(
                    f"{disp} & {hw_short} & {rtfx} & {ttfa} & {duty_tex} & {pwr_tex} & {batt_tex} & {cost_tex} \\\\"
                )
            m = _macro_name(e["engine_id"])
            macro_lines.append(f"\\newcommand{{\\{m}SuperLoss}}{{{cs:.3f}}}")
            hl_cs = e["v6_super_loss"].get("heldout_composite_score")
            if hl_cs is not None:
                macro_lines.append(f"\\newcommand{{\\{m}HeldoutLoss}}{{{float(hl_cs):.3f}}}")
            macro_lines.append(f"\\newcommand{{\\{m}MaxClockDb}}{{{ta['max_env_prom_db_60_250hz']:.2f}}}")
            macro_lines.append(f"\\newcommand{{\\{m}TileEightPc}}{{{ta['max_tile_8pc_hop_sweep_pct']:.1f}}}")
            if ta.get("pct_bandpass_dist") is not None:
                macro_lines.append(f"\\newcommand{{\\{m}PctDist}}{{{ta['pct_bandpass_dist']:.3f}}}")
            elif ta.get("pct_joint_coupling_dist") is not None:
                macro_lines.append(f"\\newcommand{{\\{m}PctDist}}{{{ta['pct_joint_coupling_dist']:.3f}}}")
            if ta.get("glottal_micro_dist") is not None:
                macro_lines.append(f"\\newcommand{{\\{m}GlottalMicroDist}}{{{ta['glottal_micro_dist']:.3f}}}")
            if ta.get("onset_rise20_ms_med") is not None:
                macro_lines.append(f"\\newcommand{{\\{m}OnsetRiseMs}}{{{ta['onset_rise20_ms_med']:.2f}}}")
            macro_lines.append(f"\\newcommand{{\\{m}PshtMid}}{{{ta['psht_periodicity_2_4k']:.3f}}}")
            if tb.get("air_12khz_ridge_db") is not None:
                macro_lines.append(f"\\newcommand{{\\{m}AirRidgeDb}}{{{tb['air_12khz_ridge_db']:.2f}}}")
            if sent.get("frozen_sentinel_p_human") is not None:
                macro_lines.append(f"\\newcommand{{\\{m}FrozenSentinel}}{{{sent['frozen_sentinel_p_human']:.3f}}}")
            if sent.get("jpc_frozen_p_human_mean") is not None:
                macro_lines.append(f"\\newcommand{{\\{m}JpcFrozen}}{{{sent['jpc_frozen_p_human_mean']:.3f}}}")
            if pc["utmos22_mean"] is not None:
                macro_lines.append(f"\\newcommand{{\\{m}Utmos}}{{{pc['utmos22_mean']:.2f}}}")
            if pc["wer_pct"] is not None:
                macro_lines.append(f"\\newcommand{{\\{m}WerPct}}{{{pc['wer_pct']:.2f}}}")
            if p["rtfx_med"] is not None:
                macro_lines.append(f"\\newcommand{{\\{m}Rtfx}}{{{p['rtfx_med']:.1f}}}")
            if pwr_v is not None:
                macro_lines.append(f"\\newcommand{{\\{m}PowerMw}}{{{pwr_v:.1f}}}")
            if cost_v is not None:
                macro_lines.append(f"\\newcommand{{\\{m}CostOneM}}{{{cost_v:.4f}}}")
        non_empty_econ = [econ_groups[k] for k in ("1c x86", "1c ARM", "RTX GPU", "Metal GPU") if econ_groups[k]]
        for idx_g, grp in enumerate(non_empty_econ):
            if idx_g > 0:
                econ_rows.append(r"\midrule")
            econ_rows.extend(grp)
        tex_rows.extend([r"\bottomrule", r"\end{tabular}", ""])
        econ_rows.extend([r"\bottomrule", r"\end{tabular}", ""])
        (paper_data_dir / "v6_superloss_table.tex").write_text("\n".join(tex_rows), encoding="utf-8")
        (paper_data_dir / "v6_economics_table.tex").write_text("\n".join(econ_rows), encoding="utf-8")
        (paper_data_dir / "v6_superloss_macros.tex").write_text("\n".join(macro_lines) + "\n", encoding="utf-8")

    return master


def validate_directory(
    engines_dir: Path = ENGINES_DIR,
    schema_path: Path = SCHEMA_PATH,
    *,
    strict: bool = False,
    require_ranked_humans: bool = False,
    require_scorer_commit: bool = False,
) -> tuple[list[dict[str, Any]], list[str]]:
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    files = (
        sorted(p for p in engines_dir.glob("*.json") if not p.name.endswith(".clips.json"))
        if engines_dir.exists()
        else []
    )
    if not files:
        return [], [f"No engine JSONs found in {engines_dir}"] if strict else []

    is_canonical_dir = engines_dir.resolve() == ENGINES_DIR.resolve()
    enforce_sc = bool(require_scorer_commit or (strict and is_canonical_dir))

    all_errors: list[str] = []
    entries: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for fp in files:
        try:
            data = json.loads(fp.read_text(encoding="utf-8"))
        except Exception as exc:
            all_errors.append(f"{fp.name}: JSON parse error: {exc}")
            continue
        errs = validate_entry(data, fp.name, schema, enforce_scorer_commit=enforce_sc)
        if errs:
            all_errors.extend(errs)
            continue
        eid = data["engine_id"]
        if eid in seen_ids:
            all_errors.append(f"{fp.name}: duplicate engine_id {eid}")
            continue
        seen_ids.add(eid)
        entries.append(data)

    if strict:
        humans = [e for e in entries if e["category"] == "real_human"]
        any_ranked = any(_is_ranked(e) for e in entries)
        if len(humans) < 2:
            all_errors.append(f"strict: at least 2 real_human calibration entries required (found {len(humans)})")
        for h in humans:
            ta = h["v6_super_loss"]["tier_a_common_band"]
            prov_h = h["provenance"]
            if ta.get("pct_joint_coupling_dist") is None or not SHA256_RE.match(str(prov_h.get("anchor_set_sha256") or "")):
                all_errors.append(f"strict: real_human {h['engine_id']} must have measured v6 waveform physics & anchor_set_sha256")
            if ta["max_env_prom_db_60_250hz"] > 3.5:
                all_errors.append(
                    f"strict: real_human {h['engine_id']} has unexpected max_env_prom_db_60_250hz={ta['max_env_prom_db_60_250hz']:.2f} > 3.5 dB"
                )
            # --require-ranked-humans still demands every human. Once any row is
            # ranked, a human that is waveform-measured is ceiling-checked, and an
            # explicitly unranked human may stay pending if two others are measured.
            measured_h = prov_h["scoring_mode"] == "waveform_measured"
            if require_ranked_humans or (any_ranked and measured_h):
                if not measured_h:
                    all_errors.append(f"strict: real_human {h['engine_id']} must be waveform_measured once any entry is ranked")
                    continue
                cs = h["v6_super_loss"]["composite_score"]
                if cs is None or float(cs) > 0.20:
                    all_errors.append(
                        f"strict: real_human {h['engine_id']} has LOCO composite_score={cs} > 0.20 human floor ceiling"
                    )
        if any_ranked and not require_ranked_humans:
            n_measured = sum(
                1
                for h in humans
                if h["provenance"]["scoring_mode"] == "waveform_measured"
                and h["v6_super_loss"].get("composite_score") is not None
            )
            if n_measured < 2:
                all_errors.append(
                    f"strict: a ranked roster needs at least 2 waveform-measured human references (found {n_measured})"
                )
        # Zero silent drops vs v5 roster when validating canonical benchmarks/v6/engines
        v5_dir = REPO_ROOT / "benchmarks" / "v5" / "engines"
        if engines_dir.resolve() == ENGINES_DIR.resolve() and v5_dir.is_dir():
            v5_ids = {p.stem for p in v5_dir.glob("*.json")}
            missing_roster = sorted(v5_ids - seen_ids)
            if missing_roster:
                all_errors.append(f"strict: silent roster drops vs benchmarks/v5/engines: {missing_roster}")
    return entries, all_errors


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--strict", action="store_true", help="Fail if <2 real-human references exist, roster drops occur, or calibration bounds fail")
    ap.add_argument("--require-ranked-humans", action="store_true", help="Require all real_human entries to be ranked waveform_measured (post-fleet-rescore)")
    ap.add_argument("--engines-dir", default=str(ENGINES_DIR))
    ap.add_argument("--summary-dir", default=str(SUMMARY_DIR))
    ap.add_argument("--paper-data-dir", default=str(PAPER_DATA_DIR))
    ap.add_argument("--skip-paper-tex", action="store_true", help="Compile benchmarks/v6/summary/* only without touching docs/paper/data/")
    ap.add_argument("--check", action="store_true", help="Verify compiled summary/LaTeX outputs are up to date without rewriting them")
    args = ap.parse_args()

    entries, errors = validate_directory(
        Path(args.engines_dir), SCHEMA_PATH, strict=args.strict, require_ranked_humans=args.require_ranked_humans,
    )
    if errors:
        print(f"[validate_benchmarks_v6] FAIL ({len(errors)} errors):", file=sys.stderr)
        for e in errors:
            print(f"  - {e}", file=sys.stderr)
        return 1
    if not entries:
        print(f"[validate_benchmarks_v6] No engine JSONs found in {args.engines_dir}")
        return 0

    paper_dir = None if args.skip_paper_tex else Path(args.paper_data_dir)
    if args.check:
        import tempfile

        with tempfile.TemporaryDirectory(prefix="xsr_v6_val_check_") as td:
            td_sum = Path(td) / "summary"
            td_tex = None if paper_dir is None else Path(td) / "paper_data"
            master = compile_outputs(entries, summary_dir=td_sum, paper_data_dir=td_tex)
            stale: list[str] = []
            for p_new in sorted(td_sum.iterdir()):
                p_old = Path(args.summary_dir) / p_new.name
                if not p_old.exists():
                    stale.append(str(p_old))
                elif p_new.name == "leaderboard_v6_superloss.json":
                    d_new = json.loads(p_new.read_text(encoding="utf-8"))
                    d_old = json.loads(p_old.read_text(encoding="utf-8"))
                    d_new.pop("compiled_utc", None)
                    d_old.pop("compiled_utc", None)
                    if d_new != d_old:
                        stale.append(str(p_old))
                elif p_old.read_bytes() != p_new.read_bytes():
                    stale.append(str(p_old))
            if td_tex is not None and paper_dir is not None:
                for p_new in sorted(td_tex.iterdir()):
                    p_old = paper_dir / p_new.name
                    if not p_old.exists() or p_old.read_bytes() != p_new.read_bytes():
                        stale.append(str(p_old))
            if stale:
                print(f"[validate_benchmarks_v6] FAIL (--check): stale compiled outputs: {stale}", file=sys.stderr)
                return 1
        print(
            f"[validate_benchmarks_v6] PASS (--check): validated {master['n_entries']} entries "
            f"({master['n_ranked']} ranked, {master['n_pending_rescore']} pending_rescore, {master['n_real_human']} real_human); "
            f"compiled outputs are up to date."
        )
        return 0

    master = compile_outputs(entries, summary_dir=Path(args.summary_dir), paper_data_dir=paper_dir)
    tex_msg = " + LaTeX (VSix)" if paper_dir is not None else " (paper TeX skipped)"
    print(
        f"[validate_benchmarks_v6] PASS: validated {master['n_entries']} entries "
        f"({master['n_ranked']} ranked, {master['n_pending_rescore']} pending_rescore, {master['n_real_human']} real_human) "
        f"& compiled JSON/CSV/MD{tex_msg}."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
