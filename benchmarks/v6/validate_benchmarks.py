#!/usr/bin/env python3
"""Fail-closed validator & compiler for XSR v6.0.0 standardized TTS benchmarks (`benchmarks/v6/`).

Validates every `benchmarks/v6/engines/*.json` against `tts_benchmark_entry.v6.schema.json`
(with jsonschema Draft202012Validator + pure-stdlib fallback), enforces physical, sample-rate,
Anti-Goodhart firewall, and exact `compute_v6_super_loss` formula invariants, and compiles:
  - `benchmarks/v6/summary/leaderboard_v6_superloss.json`
  - `benchmarks/v6/summary/leaderboard_v6_superloss.csv`
  - `benchmarks/v6/summary/leaderboard_v6_superloss.md`
  - `docs/paper/data/v6_superloss_table.tex`
  - `docs/paper/data/v6_economics_table.tex`
  - `docs/paper/data/v6_superloss_macros.tex` (LaTeX macro prefix `VSix`)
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
FORMULA_VERSION = "xsr.hpl_v6_superloss/v1"

VALID_CATEGORIES = {"real_human", "xsr", "oss_cpu", "oss_gpu"}
VALID_HW = {"ground_truth", "cpu_1core", "gpu_cuda", "gpu_metal"}
VALID_SCORING_MODES = {"waveform_measured", "v5_migrated_pending_wav_rescore"}
ENGINE_ID_RE = re.compile(r"^[a-z0-9_]+$")
SHA256_RE = re.compile(r"^[a-f0-9]{64}$")

# Exact convex weights (sum = 1.00) for `xsr.hpl_v6_superloss/v1`
V6_WEIGHTS: dict[str, float] = {
    "term_tile": 0.18,
    "term_env_clock": 0.18,
    "term_cyc_clock": 0.09,
    "term_pct_coupling": 0.12,
    "term_midband_clarity": 0.07,
    "term_glottal_lpr": 0.05,
    "term_fric_erb": 0.05,
    "term_tract": 0.03,
    "term_utmos": 0.09,
    "term_wer": 0.14,
}

# Canonical machine-readable formula specification & pinned SHA-256 for independent red-team verification
FORMULA_SPEC: dict[str, Any] = {
    "formula_version": FORMULA_VERSION,
    "weights": V6_WEIGHTS,
    "anchors": {
        "tile_8pc_floor_pct": 18.0,
        "tile_8pc_scale_pct": 20.0,
        "env_prom_floor_db": 1.6,
        "env_prom_scale_db": 3.0,
        "clock_s_floor": 0.018,
        "clock_s_scale": 0.028,
        "psht_band_lo": 0.21,
        "psht_band_hi": 0.39,
        "psht_scale": 0.20,
        "psht_subweight": 0.55,
        "midband_sharpness_floor_db": 3.40,
        "midband_sharpness_scale_db": 1.40,
        "midband_sharpness_subweight": 0.45,
        "utmos_ceiling": 4.35,
        "utmos_scale": 0.80,
        "wer_floor_pct": 3.5,
        "wer_scale_pct": 5.0,
    },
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
DEFAULT_UTMOS_JUDGE = "tarepan/SpeechMOS:utmos22_strong"
DEFAULT_WER_JUDGE = "mobiuslabsgmbh/faster-whisper-large-v3-turbo"


def compute_v6_super_loss(metrics: dict[str, Any]) -> tuple[float, dict[str, float]]:
    """Canonical `xsr.hpl_v6_superloss/v1` composite loss & transparent term breakdown.

    Strictly sample-rate fair over common bands (`<= 8 kHz`) + intelligibility (`wer_pct`)
    + perceptual naturalness (`utmos22_mean`). NEVER consumes `tier_b_studio_fullband` or
    `anti_goodhart_sentinel` (`frozen_sentinel_p_human`, `jpc_frozen_p_human_mean`).

    Accepts either a flat dict of metric keys or a nested `{tier_a_common_band, perceptual}` dict.
    """
    ta = metrics.get("tier_a_common_band", metrics)
    pc = metrics.get("perceptual", metrics)

    def _opt_float(src: dict[str, Any], key: str) -> float | None:
        v = src.get(key)
        if v is None:
            return None
        fv = float(v)
        return fv if math.isfinite(fv) else None

    tile_pct = _opt_float(ta, "max_tile_8pc_hop_sweep_pct") or 0.0
    env_db = _opt_float(ta, "max_env_prom_db_60_250hz") or 0.0
    clk_s = _opt_float(ta, "max_clock_s_hop_sweep") or 0.0
    fric_d = _opt_float(ta, "fric_erb_dist") or 0.0
    tract_d = _opt_float(ta, "tract_slope_dist") or 0.0
    pct_d = _opt_float(ta, "pct_joint_coupling_dist")
    psht = _opt_float(ta, "psht_periodicity_2_4k")
    mid_sh = _opt_float(ta, "midband_cepstral_sharpness")
    lpr_d = _opt_float(ta, "glottal_lpr_kurtosis_dist")
    utmos = _opt_float(pc, "utmos22_mean")
    wer = _opt_float(pc, "wer_pct")

    # Pillar 1: Hop-agnostic vocoder clock & frication tiling hygiene (0.45)
    t_tile = max(0.0, (tile_pct - 18.0) / 20.0)
    t_env = max(0.0, (env_db - 1.6) / 3.0)
    t_clk = max(0.0, (clk_s - 0.018) / 0.028)

    # Pillar 2: Physiological vocal-tract, midband & glottal coupling (0.32)
    t_pct = max(0.0, pct_d) if pct_d is not None else 0.0
    t_psht = (
        (max(0.0, 0.21 - psht) + max(0.0, psht - 0.39)) / 0.20
        if psht is not None
        else 0.0
    )
    t_midsh = max(0.0, (3.40 - mid_sh) / 1.40) if mid_sh is not None else 0.0
    t_midband = 0.55 * t_psht + 0.45 * t_midsh
    t_lpr = max(0.0, lpr_d) if lpr_d is not None else 0.0
    t_fric = max(0.0, fric_d)
    t_tract = max(0.0, tract_d)

    # Pillar 3: Perceptual naturalness (0.09)
    t_utmos = max(0.0, (4.35 - utmos) / 0.80) if utmos is not None else 0.0

    # Pillar 4: Intelligibility / WER penalty (0.14)
    t_wer = max(0.0, (wer - 3.5) / 5.0) if wer is not None else 0.0

    raw_terms = {
        "term_tile": V6_WEIGHTS["term_tile"] * t_tile,
        "term_env_clock": V6_WEIGHTS["term_env_clock"] * t_env,
        "term_cyc_clock": V6_WEIGHTS["term_cyc_clock"] * t_clk,
        "term_pct_coupling": V6_WEIGHTS["term_pct_coupling"] * t_pct,
        "term_midband_clarity": V6_WEIGHTS["term_midband_clarity"] * t_midband,
        "term_glottal_lpr": V6_WEIGHTS["term_glottal_lpr"] * t_lpr,
        "term_fric_erb": V6_WEIGHTS["term_fric_erb"] * t_fric,
        "term_tract": V6_WEIGHTS["term_tract"] * t_tract,
        "term_utmos": V6_WEIGHTS["term_utmos"] * t_utmos,
        "term_wer": V6_WEIGHTS["term_wer"] * t_wer,
    }
    score = round(max(0.0, sum(raw_terms.values())), 4)
    terms = {k: round(max(0.0, v), 4) for k, v in raw_terms.items()}
    return score, terms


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


def validate_entry(data: dict[str, Any], filename: str, schema: dict[str, Any]) -> list[str]:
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

    # Cross-field semantic & sample-rate fairness checks
    eid = data.get("engine_id", "")
    if filename != f"{eid}.json":
        errs.append(f"{filename}: filename must equal '<engine_id>.json' (expected {eid}.json)")

    af = data.get("audio_format", {})
    sr = af.get("native_sr_hz", 0)
    sl = data.get("v6_super_loss", {})
    tb = sl.get("tier_b_studio_fullband")
    sent = data.get("anti_goodhart_sentinel", {})
    prov = data.get("provenance", {})

    if isinstance(sr, int):
        if sr < 32000 and tb is not None:
            errs.append(f"{filename}: tier_b_studio_fullband MUST be null when native_sr_hz ({sr}) < 32000")
        if sr < 44100 and isinstance(tb, dict) and tb.get("tile_8pc_12_16k_pct") is not None:
            errs.append(f"{filename}: tile_8pc_12_16k_pct MUST be null when native_sr_hz ({sr}) < 44100")
        if sr < 44100 and isinstance(sent, dict):
            if sent.get("jpc_frozen_p_human_mean") is not None or sent.get("jpc_frozen_p_human_median") is not None:
                errs.append(f"{filename}: jpc_frozen_p_human_* MUST be null when native_sr_hz ({sr}) < 44100")
        if sr >= 32000 and prov.get("scoring_mode") == "waveform_measured":
            if not isinstance(tb, dict) or tb.get("air_12khz_ridge_db") is None:
                errs.append(f"{filename}: waveform_measured system with native_sr_hz={sr} >= 32000 must populate tier_b_studio_fullband.air_12khz_ridge_db")

    # Anti-Goodhart firewall invariant
    if not isinstance(sent, dict) or sent.get("excluded_from_training_target") is not True:
        errs.append(f"{filename}: anti_goodhart_sentinel.excluded_from_training_target MUST be true")

    ta = sl.get("tier_a_common_band", {})
    for k in ("tile_8pc_10ms_pct", "max_tile_8pc_hop_sweep_pct"):
        val = ta.get(k)
        if isinstance(val, (int, float)) and not (0.0 <= val <= 100.0):
            errs.append(f"{filename}: {k}={val} out of [0, 100]")

    # Exact formula version hash & reproducibility check (fail closed against drift or tampering)
    if sl.get("formula_version_sha256") != FORMULA_VERSION_SHA256:
        errs.append(
            f"{filename}: v6_super_loss.formula_version_sha256={sl.get('formula_version_sha256')!r} "
            f"!= pinned {FORMULA_VERSION_SHA256}"
        )
    if isinstance(ta, dict) and isinstance(data.get("perceptual"), dict) and isinstance(sl.get("composite_score"), (int, float)):
        expected_score, expected_terms = compute_v6_super_loss({
            "tier_a_common_band": ta,
            "perceptual": data["perceptual"],
        })
        recorded = float(sl["composite_score"])
        if abs(recorded - expected_score) > 1e-3:
            errs.append(
                f"{filename}: v6_super_loss.composite_score={recorded:.4f} != canonical compute_v6_super_loss={expected_score:.4f}"
            )
        tbk = sl.get("term_breakdown")
        if isinstance(tbk, dict):
            for tk, exp_v in expected_terms.items():
                got_v = tbk.get(tk)
                if not isinstance(got_v, (int, float)) or abs(float(got_v) - exp_v) > 1e-3:
                    errs.append(f"{filename}: term_breakdown.{tk}={got_v} != expected {exp_v:.4f}")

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


def derive_economics(entry: dict[str, Any]) -> dict[str, Any] | None:
    """Compute deterministic speed -> duty/power/energy/battery/cloud-cost economics."""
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

    duty_pct = 100.0 / r
    power_mw = (pwr_w * 1000.0) / r
    batt_hrs = (70_000.0 / power_mw) if (is_mobile and power_mw > 0.0) else None
    cost_1m = (AUDIO_HRS_PER_1M_CHARS / r) * hr_usd
    cost_1k_hrs = (1000.0 / r) * hr_usd
    return {
        "active_duty_pct": round(duty_pct, 3),
        "active_power_profile_w": pwr_w,
        "continuous_1x_rt_power_mw": round(power_mw, 2),
        "energy_mj_per_audio_sec": round(power_mw, 2),
        "est_70wh_battery_hours": round(batt_hrs, 1) if batt_hrs is not None else None,
        "cloud_instance_type": inst,
        "cloud_hourly_usd": hr_usd,
        "cost_usd_per_1m_chars": round(cost_1m, 4),
        "cost_usd_per_1000_audio_hrs": round(cost_1k_hrs, 2),
    }


def compile_outputs(
    entries: list[dict[str, Any]],
    *,
    summary_dir: Path = SUMMARY_DIR,
    paper_data_dir: Path | None = PAPER_DATA_DIR,
) -> dict[str, Any]:
    summary_dir.mkdir(parents=True, exist_ok=True)
    if paper_data_dir is not None:
        paper_data_dir.mkdir(parents=True, exist_ok=True)

    # Sort: real_human first, then ascending composite v6 Super-Loss
    def _sort_key(e: dict[str, Any]) -> tuple[int, float, str]:
        is_human = 0 if e["category"] == "real_human" else 1
        return (is_human, float(e["v6_super_loss"]["composite_score"]), e["engine_id"])

    ordered = sorted(entries, key=_sort_key)
    enriched: list[dict[str, Any]] = []
    for e in ordered:
        ec = dict(e)
        ec["economics"] = e.get("economics") or derive_economics(e)
        enriched.append(ec)

    # 1. Master JSON index
    master = {
        "schema_version": "xsr.tts_benchmark_leaderboard/v6",
        "compiled_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "n_entries": len(enriched),
        "n_real_human": sum(1 for e in enriched if e["category"] == "real_human"),
        "n_waveform_measured": sum(1 for e in enriched if e["provenance"]["scoring_mode"] == "waveform_measured"),
        "formula_version": FORMULA_VERSION,
        "formula_version_sha256": FORMULA_VERSION_SHA256,
        "formula_weights": V6_WEIGHTS,
        "formula_spec": FORMULA_SPEC,
        "economics_model": {
            "chars_per_min": 950,
            "audio_hrs_per_1m_chars": round(AUDIO_HRS_PER_1M_CHARS, 4),
            "commercial_api_refs_usd_per_1m_chars": {
                "openai_tts_1": 15.0,
                "elevenlabs_scale_to_creator": [165.0, 300.0],
            },
        },
        "entries": enriched,
    }
    (summary_dir / "leaderboard_v6_superloss.json").write_text(
        json.dumps(master, indent=2) + "\n", encoding="utf-8"
    )

    # 2. Flat CSV
    csv_cols = [
        "engine_id", "display_name", "category", "scoring_mode", "native_sr_hz", "n_utts",
        "hardware_class", "host_device", "rtfx_med", "true_ttfa_ms_med", "peak_rss_mb", "artifact_mb",
        "active_duty_pct", "continuous_1x_rt_power_mw", "energy_mj_per_audio_sec",
        "est_70wh_battery_hours", "cost_usd_per_1m_chars", "cost_usd_per_1000_audio_hrs",
        "v6_super_loss", "clock_s_10ms", "max_clock_s_hop_sweep", "worst_clock_hop_ms",
        "env_100hz_db", "max_env_prom_db_60_250hz", "peak_env_freq_hz",
        "tile_8pc_10ms_pct", "max_tile_8pc_hop_sweep_pct",
        "fric_erb_dist", "tract_slope_dist", "gci_r_med", "pause_grid_db",
        "psht_periodicity_2_4k", "midband_cepstral_sharpness",
        "pct_joint_coupling_dist", "glottal_lpr_kurtosis_dist",
        "air_12khz_ridge_db", "tile_8pc_8_12k_pct", "tile_8pc_12_16k_pct",
        "frozen_sentinel_p_human", "jpc_frozen_p_human_mean",
        "utmos22_mean", "utmos22_median", "wer_pct",
    ]
    with open(summary_dir / "leaderboard_v6_superloss.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=csv_cols)
        w.writeheader()
        for e in enriched:
            p = e["performance"]
            econ = e.get("economics") or {}
            ta = e["v6_super_loss"]["tier_a_common_band"]
            tb = e["v6_super_loss"]["tier_b_studio_fullband"] or {}
            sent = e["anti_goodhart_sentinel"]
            pc = e["perceptual"]
            w.writerow({
                "engine_id": e["engine_id"],
                "display_name": e["display_name"],
                "category": e["category"],
                "scoring_mode": e["provenance"]["scoring_mode"],
                "native_sr_hz": e["audio_format"]["native_sr_hz"],
                "n_utts": e["audio_format"]["n_utts"],
                "hardware_class": p["hardware_class"],
                "host_device": p["host_device"],
                "rtfx_med": p["rtfx_med"],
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
                "air_12khz_ridge_db": tb.get("air_12khz_ridge_db"),
                "tile_8pc_8_12k_pct": tb.get("tile_8pc_8_12k_pct"),
                "tile_8pc_12_16k_pct": tb.get("tile_8pc_12_16k_pct"),
                "frozen_sentinel_p_human": sent.get("frozen_sentinel_p_human"),
                "jpc_frozen_p_human_mean": sent.get("jpc_frozen_p_human_mean"),
                "utmos22_mean": pc["utmos22_mean"],
                "utmos22_median": pc["utmos22_median"],
                "wer_pct": pc["wer_pct"],
            })

    # 3. Markdown Leaderboard Table
    md_lines = [
        "# XSR v6.0.0 Cross-Engine `v6 Super-Loss`, Physiology, Intelligibility & Economics Leaderboard",
        "",
        f"_Auto-compiled from `benchmarks/v6/engines/*.json` ({len(enriched)} systems: {master['n_real_human']} real-human references, {master['n_waveform_measured']} waveform-measured, schema `{SCHEMA_VERSION}`, formula `{FORMULA_VERSION}`). Lower `v6 Super-Loss` = closer to clean, intelligible human speech; `JPC/Sentinel` is strictly held-out Anti-Goodhart and NEVER enters `v6 Super-Loss`._",
        "",
        "| System | Category | SR | RTFx ↑ | Power (1× RT) ↓ | $/1M Chars ↓ | v6 Super-Loss ↓ | Max Clock ↓ | 8-PC ↓ | PCT Dist ↓ | PSHT 2–4k | Air 12k ↓ | UTMOS ↑ | WER ↓ | Sentinel/JPC ↑ |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for e in enriched:
        p = e["performance"]
        econ = e.get("economics") or {}
        ta = e["v6_super_loss"]["tier_a_common_band"]
        tb = e["v6_super_loss"]["tier_b_studio_fullband"] or {}
        sent = e["anti_goodhart_sentinel"]
        pc = e["perceptual"]
        sr_khz = f"{e['audio_format']['native_sr_hz'] / 1000:.1f} kHz".replace(".0 ", " ")
        rtfx_s = f"{_fmt(p['rtfx_med'], '.1f')}x" if p["rtfx_med"] is not None else "—"
        pwr_v = econ.get("continuous_1x_rt_power_mw")
        pwr_s = (f"{pwr_v / 1000.0:.2f} W" if pwr_v >= 1000.0 else f"{pwr_v:.0f} mW") if pwr_v is not None else "—"
        cost_v = econ.get("cost_usd_per_1m_chars")
        cost_s = (f"${cost_v:.4f}" if cost_v < 0.1 else f"${cost_v:.2f}") if cost_v is not None else "—"
        pct_s = _fmt(ta.get("pct_joint_coupling_dist"), ".3f", "—")
        psht_s = _fmt(ta.get("psht_periodicity_2_4k"), ".3f", "—")
        air_s = f"{_fmt(tb.get('air_12khz_ridge_db'), '.1f')} dB" if tb.get("air_12khz_ridge_db") is not None else "—"
        wer_s = f"{_fmt(pc['wer_pct'], '.2f')}%" if pc["wer_pct"] is not None else "—"
        sent_v = sent.get("frozen_sentinel_p_human")
        if sent_v is None:
            sent_v = sent.get("jpc_frozen_p_human_mean")
        sent_s = _fmt(sent_v, ".3f", "—")
        name = f"**{e['display_name']}**" if e["engine_id"].startswith(("xsr_v6", "xsr_v5", "real_human")) else e["display_name"]
        md_lines.append(
            f"| {name} | `{e['category']}` | {sr_khz} | {rtfx_s} | {pwr_s} | {cost_s} | "
            f"**{_fmt(e['v6_super_loss']['composite_score'], '.3f')}** | "
            f"+{_fmt(ta['max_env_prom_db_60_250hz'], '.2f')} dB | "
            f"{_fmt(ta['max_tile_8pc_hop_sweep_pct'], '.1f')}% | "
            f"{pct_s} | {psht_s} | {air_s} | {_fmt(pc['utmos22_mean'], '.2f', '—')} | {wer_s} | {sent_s} |"
        )
    (summary_dir / "leaderboard_v6_superloss.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    # 4. LaTeX Tables & Macros (prefix `VSix`)
    if paper_data_dir is not None:
        tex_rows = [
            "% Auto-generated by benchmarks/v6/validate_benchmarks.py — DO NOT EDIT BY HAND",
            r"\begin{tabular}{@{}l r r r r r r r r r@{}}",
            r"\toprule",
            r"\textbf{System} & \textbf{SR} & \textbf{RTFx$\uparrow$} & \textbf{Power$\downarrow$} & \textbf{\$/1M ch$\downarrow$} & \textbf{v6 Loss$\downarrow$} & \textbf{Max Clock$\downarrow$} & \textbf{PCT$\downarrow$} & \textbf{WER$\downarrow$} & \textbf{UTMOS$\uparrow$} \\",
            r"\midrule",
        ]
        econ_rows = [
            "% Auto-generated by benchmarks/v6/validate_benchmarks.py — DO NOT EDIT BY HAND",
            r"\begin{tabular}{@{}l l r r r r r r@{}}",
            r"\toprule",
            r"\textbf{System} & \textbf{Hardware} & \textbf{RTFx$\uparrow$} & \textbf{TTFA$\downarrow$} & \textbf{Duty$\downarrow$} & \textbf{Power$\downarrow$} & \textbf{70\,Wh Batt$\uparrow$} & \textbf{\$/1M ch$\downarrow$} \\",
            r"\midrule",
        ]
        macro_lines = [
            "% Auto-generated by benchmarks/v6/validate_benchmarks.py — DO NOT EDIT BY HAND",
            f"\\newcommand{{\\VSixBenchCount}}{{{len(enriched)}}}",
            f"\\newcommand{{\\VSixHumanCount}}{{{master['n_real_human']}}}",
            f"\\newcommand{{\\VSixMeasuredCount}}{{{master['n_waveform_measured']}}}",
        ]
        for e in enriched:
            p = e["performance"]
            econ = e.get("economics") or {}
            ta = e["v6_super_loss"]["tier_a_common_band"]
            tb = e["v6_super_loss"]["tier_b_studio_fullband"] or {}
            sent = e["anti_goodhart_sentinel"]
            pc = e["perceptual"]
            sr_k = f"{e['audio_format']['native_sr_hz'] / 1000:.0f}\\,kHz"
            rtfx = f"{p['rtfx_med']:.1f}\\x" if p["rtfx_med"] is not None else "---"
            ttfa = f"{p['true_ttfa_ms_med']:.1f}\\,ms" if p["true_ttfa_ms_med"] is not None else "---"
            utmos = _fmt(pc["utmos22_mean"], ".2f", "---")
            wer_tex = f"{pc['wer_pct']:.2f}\\%" if pc["wer_pct"] is not None else "---"
            pct_tex = _fmt(ta.get("pct_joint_coupling_dist"), ".2f", "---")
            pwr_v = econ.get("continuous_1x_rt_power_mw")
            pwr_tex = (f"{pwr_v / 1000.0:.2f}\\,W" if pwr_v >= 1000.0 else f"{pwr_v:.0f}\\,mW") if pwr_v is not None else "---"
            cost_v = econ.get("cost_usd_per_1m_chars")
            cost_tex = (f"\\${cost_v:.4f}" if cost_v < 0.1 else f"\\${cost_v:.2f}") if cost_v is not None else "---"
            disp = _tex_escape(e["display_name"])
            if e["engine_id"].startswith(("xsr_v6", "xsr_v5")):
                disp = f"\\textbf{{{disp}}}"
            tex_rows.append(
                f"{disp} & {sr_k} & {rtfx} & {pwr_tex} & {cost_tex} & {e['v6_super_loss']['composite_score']:.3f} & "
                f"+{ta['max_env_prom_db_60_250hz']:.1f}\\,dB & {pct_tex} & {wer_tex} & {utmos} \\\\"
            )
            if econ:
                hl = p["host_device"].lower()
                hw_short = (
                    "1c ARM" if ("m3" in hl or "m4" in hl)
                    else ("RTX GPU" if p["hardware_class"] == "gpu_cuda"
                          else ("Metal GPU" if p["hardware_class"] == "gpu_metal" else "1c x86"))
                )
                duty_tex = f"{econ['active_duty_pct']:.2f}\\%" if econ["active_duty_pct"] < 100.0 else f"{econ['active_duty_pct']:.0f}\\%"
                batt_tex = f"{econ['est_70wh_battery_hours']:.0f}\\,h" if econ.get("est_70wh_battery_hours") is not None else "---"
                econ_rows.append(
                    f"{disp} & {hw_short} & {rtfx} & {ttfa} & {duty_tex} & {pwr_tex} & {batt_tex} & {cost_tex} \\\\"
                )
            m = _macro_name(e["engine_id"])
            macro_lines.append(f"\\newcommand{{\\{m}SuperLoss}}{{{e['v6_super_loss']['composite_score']:.3f}}}")
            macro_lines.append(f"\\newcommand{{\\{m}MaxClockDb}}{{{ta['max_env_prom_db_60_250hz']:.2f}}}")
            macro_lines.append(f"\\newcommand{{\\{m}TileEightPc}}{{{ta['max_tile_8pc_hop_sweep_pct']:.1f}}}")
            if ta.get("pct_joint_coupling_dist") is not None:
                macro_lines.append(f"\\newcommand{{\\{m}PctDist}}{{{ta['pct_joint_coupling_dist']:.3f}}}")
            if ta.get("psht_periodicity_2_4k") is not None:
                macro_lines.append(f"\\newcommand{{\\{m}PshtMid}}{{{ta['psht_periodicity_2_4k']:.3f}}}")
            if tb.get("air_12khz_ridge_db") is not None:
                macro_lines.append(f"\\newcommand{{\\{m}AirRidgeDb}}{{{tb['air_12khz_ridge_db']:.2f}}}")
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
) -> tuple[list[dict[str, Any]], list[str]]:
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    files = sorted(engines_dir.glob("*.json")) if engines_dir.exists() else []
    if not files:
        return [], [f"No engine JSONs found in {engines_dir}"] if strict else []

    all_errors: list[str] = []
    entries: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for fp in files:
        try:
            data = json.loads(fp.read_text(encoding="utf-8"))
        except Exception as exc:
            all_errors.append(f"{fp.name}: JSON parse error: {exc}")
            continue
        errs = validate_entry(data, fp.name, schema)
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
        if len(humans) < 2:
            all_errors.append(f"strict: at least 2 real_human calibration entries required (found {len(humans)})")
        for h in humans:
            ta = h["v6_super_loss"]["tier_a_common_band"]
            if ta["max_env_prom_db_60_250hz"] > 3.5:
                all_errors.append(
                    f"strict: real_human {h['engine_id']} has unexpected max_env_prom_db_60_250hz={ta['max_env_prom_db_60_250hz']:.2f} > 3.5 dB"
                )
            cs = float(h["v6_super_loss"]["composite_score"])
            if cs > 0.15:
                all_errors.append(
                    f"strict: real_human {h['engine_id']} has composite_score={cs:.4f} > 0.15 human floor ceiling"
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
    ap.add_argument("--strict", action="store_true", help="Fail if <2 real-human references exist or calibration bounds fail")
    ap.add_argument("--engines-dir", default=str(ENGINES_DIR))
    ap.add_argument("--summary-dir", default=str(SUMMARY_DIR))
    ap.add_argument("--paper-data-dir", default=str(PAPER_DATA_DIR))
    ap.add_argument("--skip-paper-tex", action="store_true", help="Compile benchmarks/v6/summary/* only without touching docs/paper/data/")
    args = ap.parse_args()

    entries, errors = validate_directory(Path(args.engines_dir), SCHEMA_PATH, strict=args.strict)
    if errors:
        print(f"[validate_benchmarks_v6] FAIL ({len(errors)} errors):", file=sys.stderr)
        for e in errors:
            print(f"  - {e}", file=sys.stderr)
        return 1
    if not entries:
        print(f"[validate_benchmarks_v6] No engine JSONs found in {args.engines_dir}")
        return 0

    paper_dir = None if args.skip_paper_tex else Path(args.paper_data_dir)
    master = compile_outputs(entries, summary_dir=Path(args.summary_dir), paper_data_dir=paper_dir)
    tex_msg = " + LaTeX (VSix)" if paper_dir is not None else " (paper TeX skipped)"
    print(
        f"[validate_benchmarks_v6] PASS: validated {master['n_entries']} entries "
        f"({master['n_real_human']} real_human, {master['n_waveform_measured']} waveform_measured) "
        f"& compiled JSON/CSV/MD{tex_msg}."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
