"""XSR-HSI / HSL v1 — Frozen, Versioned Holistic Authentic Human Speech KPI.

Computes a strict, weighted, multi-objective Holistic Speech Loss (`HSL >= 0`, lower is
closer to authentic studio human speech; Human Studio GT ~= 0.00-0.04) and companion
0-100 Human Speech Index (`HSI = 100 * exp(-0.85 * HSL)`).

All targets and tolerances are frozen under `SPEC_VERSION = "hsi/v1"` with an automatic
`SPEC_SHA256` digest so longitudinal release comparisons (`v1.1.0 -> v2_preview -> v2.0.0
-> v2.1.0 -> ...`) are strictly apples-to-apples and can never silently drift.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from typing import Any


SPEC_VERSION = "hsi/v1"
HSI_DECAY = 0.85


@dataclass(frozen=True)
class MetricRule:
    key: str
    mode: str  # "min" (x >= lo), "max" (x <= hi), "band" (lo <= x <= hi), "bool_true"
    lo: float | None
    hi: float | None
    scale: float
    weight: float = 1.0
    label: str = ""


@dataclass(frozen=True)
class PillarSpec:
    id: str
    name: str
    weight: float
    rules: tuple[MetricRule, ...]


# Frozen 8-pillar specification (sum of pillar weights == 1.000) calibrated on studio 48 kHz
# Human GT (Hi-Fi TTS spk=92 Cori Samuel) + all F1-F8 audit targets from tips/quality/v2/*.md.
PILLARS_V1: tuple[PillarSpec, ...] = (
    PillarSpec(
        id="P1_hygiene",
        name="Signal Hygiene & Broadcast Mastering",
        weight=0.10,
        rules=(
            MetricRule("lufs", "band", -18.5, -14.8, 1.5, 1.0, "Integrated LUFS"),
            MetricRule("true_peak_dbtp", "max", None, -1.4, 1.0, 1.2, "4x True Peak (dBTP)"),
            MetricRule("sub30_dbfs", "max", None, -75.0, 10.0, 1.3, "< 30 Hz Sub-Sonic (dBFS)"),
            MetricRule("sub50_dbfs", "max", None, -60.0, 8.0, 1.0, "< 50 Hz Rumble (dBFS)"),
            MetricRule("start_10ms_dbfs", "max", None, -65.0, 10.0, 1.0, "Start 10ms Edge (dBFS)"),
            MetricRule("end_10ms_dbfs", "max", None, -65.0, 10.0, 1.0, "End 10ms Edge (dBFS)"),
            MetricRule("pause_floor_dbfs", "max", None, -55.0, 5.0, 1.2, "Pause Floor (dBFS)"),
            MetricRule("dc_offset_abs", "max", None, 0.001, 0.005, 0.8, "|DC Offset|"),
        ),
    ),
    PillarSpec(
        id="P2_harmonics",
        name="Full-Band Glottal Harmonics & Micro-Voice",
        weight=0.20,
        rules=(
            MetricRule("periodicity_0_1k", "min", 0.96, None, 0.02, 1.0, "Periodicity 0-1 kHz"),
            MetricRule("periodicity_1_2k", "min", 0.72, None, 0.08, 1.8, "Periodicity 1-2 kHz"),
            MetricRule("periodicity_2_3k", "min", 0.40, None, 0.08, 1.6, "Periodicity 2-3 kHz"),
            MetricRule("periodicity_3_4k", "min", 0.31, None, 0.06, 1.2, "Periodicity 3-4 kHz"),
            MetricRule("periodicity_4_6k", "min", 0.23, None, 0.06, 1.0, "Periodicity 4-6 kHz"),
            MetricRule("hir_db_0_1k", "min", 25.0, None, 3.0, 1.0, "HIR 0-1 kHz (dB)"),
            MetricRule("hir_db_1_2k", "min", 13.5, None, 2.5, 1.6, "HIR 1-2 kHz (dB)"),
            MetricRule("hir_db_2_3k", "min", 7.2, None, 2.0, 1.4, "HIR 2-3 kHz (dB)"),
            MetricRule("hir_db_3_4k", "min", 6.0, None, 1.8, 1.0, "HIR 3-4 kHz (dB)"),
            MetricRule("hir_db_4_6k", "min", 4.8, None, 1.5, 0.9, "HIR 4-6 kHz (dB)"),
            MetricRule("jitter_local_pct", "band", 0.35, 2.00, 0.60, 1.2, "Glottal Jitter (%)"),
            MetricRule("shimmer_local_db", "band", 0.20, 1.05, 0.30, 1.2, "Glottal Shimmer (dB)"),
        ),
    ),
    PillarSpec(
        id="P3_formants",
        name="Vocal-Tract Formants, Tilt & Coarticulation",
        weight=0.12,
        rules=(
            MetricRule("formant_contrast_db", "min", 29.0, None, 2.0, 1.4, "Formant Contrast (dB)"),
            MetricRule("h1_a3_db", "band", 27.0, 31.8, 2.5, 1.2, "H1-A3 Spectral Tilt (dB)"),
            MetricRule("h1_h2_db", "band", 1.0, 8.5, 2.5, 1.0, "H1-H2 Open Quotient (dB)"),
            MetricRule("delta_mel_rms", "band", 1.35, 1.75, 0.15, 1.1, "Coarticulation dMel RMS"),
            MetricRule("delta2_mel_rms", "band", 1.55, 2.00, 0.18, 1.0, "Coarticulation d2Mel RMS"),
        ),
    ),
    PillarSpec(
        id="P4_transients_air",
        name="Plosive, Sibilant & 48 kHz Studio Air",
        weight=0.12,
        rules=(
            MetricRule("plosive_rise_ms_med", "max", None, 7.5, 1.5, 1.5, "Plosive Rise 10-90% (ms)"),
            MetricRule("sibilant_centroid_hz", "band", 5200.0, 8600.0, 1000.0, 1.0, "Sibilant Centroid (Hz)"),
            MetricRule("band_8_12k_dbfs", "band", -42.5, -36.5, 3.0, 1.2, "8-12 kHz Presence (dBFS)"),
            MetricRule("band_12_20k_dbfs", "band", -50.5, -44.0, 4.0, 1.3, "12-20 kHz Studio Air (dBFS)"),
            MetricRule("rolloff99_hz", "min", 6500.0, None, 1000.0, 1.0, "99% Spectral Roll-Off (Hz)"),
        ),
    ),
    PillarSpec(
        id="P5_phase_artifacts",
        name="Phase Coherence & Zero Vocoder Buzz",
        weight=0.10,
        rules=(
            MetricRule("hf_4_8k_env_sync", "min", 0.42, None, 0.06, 1.5, "4-8 kHz Pitch-Sync Env"),
            MetricRule("hop_max_100hz_db", "max", None, 4.0, 1.5, 1.6, "100 Hz Hop-Buzz Peak (dB)"),
            MetricRule("hop_max_93hz_db", "max", None, 4.2, 1.5, 1.0, "93.75 Hz Hop-Buzz Peak (dB)"),
        ),
    ),
    PillarSpec(
        id="P6_prosody_rhythm",
        name="Expressive Prosody, Rhythm & Pauses",
        weight=0.12,
        rules=(
            MetricRule("f0_iqr_st", "band", 3.0, 5.2, 0.8, 1.3, "F0 IQR Expressiveness (st)"),
            MetricRule("question_vs_statement_f0_delta_hz", "min", 6.0, None, 6.0, 1.2, "Question ? vs . Delta (Hz)"),
            MetricRule("pause_frac", "band", 0.12, 0.30, 0.06, 1.0, "Natural Pause Fraction"),
            MetricRule("rhythm_pvi", "band", 38.0, 68.0, 10.0, 1.1, "Syllable Rhythm nPVI"),
            MetricRule("crest_factor_db", "band", 11.5, 16.5, 2.5, 1.0, "Speech Crest Factor (dB)"),
        ),
    ),
    PillarSpec(
        id="P7_perceptual_intel",
        name="Perceptual Neural MOS, Intelligibility & Voice Fidelity",
        weight=0.18,
        rules=(
            MetricRule("utmos", "min", 4.15, None, 0.25, 1.8, "Neural UTMOS (1-5)"),
            MetricRule("whisper_test_wer_pct", "max", None, 3.5, 2.0, 1.6, "Whisper-v3-turbo WER (%)"),
            MetricRule("isosyll_test_wer_pct", "max", None, 6.0, 3.0, 1.0, "Isosyll Local WER (%)"),
            MetricRule("tech_acronym_pass_rate", "min", 0.95, None, 0.10, 1.2, "Tech/Acronym/Version Pass"),
            MetricRule("speaker_cos_sim", "min", 0.88, None, 0.05, 1.2, "Speaker Similarity (cos)"),
        ),
    ),
    PillarSpec(
        id="P8_realtime_guard",
        name="Pure-Rust Real-Time Speed & 0-ULP Determinism",
        weight=0.06,
        rules=(
            MetricRule("apple_1core_xrt", "min", 35.0, None, 10.0, 1.2, "Apple Silicon 1-Core xRT"),
            MetricRule("compute_ttfa_ms", "max", None, 15.0, 5.0, 1.2, "Compute TTFA (ms)"),
            MetricRule("cross_isa_0ulp", "bool_true", None, None, 1.0, 1.5, "Cross-ISA 0-ULP Bit-Exact"),
        ),
    ),
)


def _spec_digest() -> str:
    payload = [
        {
            "id": p.id,
            "weight": p.weight,
            "rules": [
                {"k": r.key, "m": r.mode, "lo": r.lo, "hi": r.hi, "s": r.scale, "w": r.weight}
                for r in p.rules
            ],
        }
        for p in PILLARS_V1
    ]
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]


SPEC_SHA256 = _spec_digest()


def _huber(u: float, delta: float = 1.0) -> float:
    a = abs(float(u))
    if a <= delta:
        return 0.5 * a * a
    return delta * (a - 0.5 * delta)


def rule_penalty(rule: MetricRule, value: Any) -> float:
    """Compute non-negative calibrated penalty for a single metric."""
    if rule.mode == "bool_true":
        return 0.0 if bool(value) else 1.5
    x = float(value)
    if not math.isfinite(x):
        return 2.0
    if rule.mode == "min":
        assert rule.lo is not None
        excess = max(0.0, rule.lo - x)
    elif rule.mode == "max":
        assert rule.hi is not None
        excess = max(0.0, x - rule.hi)
    elif rule.mode == "band":
        assert rule.lo is not None and rule.hi is not None
        excess = max(0.0, rule.lo - x) + max(0.0, x - rule.hi)
    else:
        raise ValueError(f"Unknown rule mode: {rule.mode}")
    return _huber(excess / max(rule.scale, 1e-9), delta=1.0)


def compute_hsi(metrics: dict[str, Any]) -> dict[str, Any]:
    """Compute frozen-spec XSR-HSI / HSL v1 from a flat metrics dictionary.

    Missing optional pillars/metrics (e.g., during fast training-time acoustic-only eval)
    are explicitly reported under `missing_metrics` while active weights are re-normalized
    cleanly — and full release evaluations verify `completeness == 1.0`!
    """
    m = dict(metrics)
    if "dc_offset" in m and "dc_offset_abs" not in m:
        m["dc_offset_abs"] = abs(float(m["dc_offset"]))

    pillar_results: dict[str, dict[str, Any]] = {}
    missing_metrics: list[str] = []
    weighted_loss_sum = 0.0
    active_weight_sum = 0.0
    total_rules = 0
    present_rules = 0

    for pillar in PILLARS_V1:
        p_num = 0.0
        p_den = 0.0
        rule_breakdown: dict[str, dict[str, Any]] = {}
        for r in pillar.rules:
            total_rules += 1
            if r.key not in m or m[r.key] is None:
                missing_metrics.append(r.key)
                continue
            present_rules += 1
            val = m[r.key]
            pen = rule_penalty(r, val)
            p_num += r.weight * pen
            p_den += r.weight
            rule_breakdown[r.key] = {
                "value": val,
                "penalty": round(pen, 4),
                "weight": r.weight,
                "label": r.label,
            }
        if p_den > 0.0:
            p_loss = p_num / p_den
            p_score = 100.0 * math.exp(-HSI_DECAY * p_loss)
            weighted_loss_sum += pillar.weight * p_loss
            active_weight_sum += pillar.weight
        else:
            p_loss = None
            p_score = None
        pillar_results[pillar.id] = {
            "name": pillar.name,
            "weight": pillar.weight,
            "loss": round(p_loss, 4) if p_loss is not None else None,
            "score": round(p_score, 2) if p_score is not None else None,
            "rules": rule_breakdown,
        }

    hsl = (weighted_loss_sum / active_weight_sum) if active_weight_sum > 0.0 else float("inf")
    hsi = 100.0 * math.exp(-HSI_DECAY * hsl) if math.isfinite(hsl) else 0.0
    active_losses = [v["loss"] for v in pillar_results.values() if v["loss"] is not None]
    worst_pillar_loss = max(active_losses) if active_losses else float("inf")

    # Acoustic-only subset (P1..P6) for apples-to-apples comparisons against raw WAV archives
    ac_num = sum(
        pillar_results[p.id]["loss"] * p.weight
        for p in PILLARS_V1[:6]
        if pillar_results[p.id]["loss"] is not None
    )
    ac_den = sum(p.weight for p in PILLARS_V1[:6] if pillar_results[p.id]["loss"] is not None)
    hsl_acoustic = (ac_num / ac_den) if ac_den > 0.0 else float("inf")
    hsi_acoustic = 100.0 * math.exp(-HSI_DECAY * hsl_acoustic) if math.isfinite(hsl_acoustic) else 0.0

    return {
        "spec_version": SPEC_VERSION,
        "spec_sha256": SPEC_SHA256,
        "hsl": round(hsl, 4),
        "hsi": round(hsi, 2),
        "hsl_acoustic_p1_p6": round(hsl_acoustic, 4),
        "hsi_acoustic_p1_p6": round(hsi_acoustic, 2),
        "worst_pillar_loss": round(worst_pillar_loss, 4),
        "completeness": round(present_rules / max(total_rules, 1), 3),
        "present_rules": present_rules,
        "total_rules": total_rules,
        "missing_metrics": missing_metrics,
        "pillars": pillar_results,
    }


def check_progression_gate(
    current: dict[str, Any],
    previous: dict[str, Any],
    *,
    max_single_pillar_regression: float = 0.08,
) -> tuple[bool, list[str]]:
    """Strict release gate: new version must lower HSL (raise HSI) without tanking any pillar."""
    reasons: list[str] = []
    if current["spec_version"] != previous["spec_version"] or current["spec_sha256"] != previous["spec_sha256"]:
        reasons.append(
            f"Spec mismatch: current={current['spec_version']}/{current['spec_sha256']} "
            f"vs prev={previous['spec_version']}/{previous['spec_sha256']}"
        )
    if current["hsl"] >= previous["hsl"]:
        reasons.append(f"HSL did not improve: {current['hsl']:.4f} >= prev {previous['hsl']:.4f}")
    if current["hsi"] <= previous["hsi"]:
        reasons.append(f"HSI did not improve: {current['hsi']:.2f} <= prev {previous['hsi']:.2f}")
    for pid, pcur in current["pillars"].items():
        pprev = previous["pillars"].get(pid)
        if not pprev or pcur["loss"] is None or pprev["loss"] is None:
            continue
        delta = pcur["loss"] - pprev["loss"]
        if delta > max_single_pillar_regression:
            reasons.append(
                f"Pillar {pid} regressed by +{delta:.4f} (>{max_single_pillar_regression:.2f}): "
                f"{pprev['loss']:.4f} -> {pcur['loss']:.4f}"
            )
    return (len(reasons) == 0), reasons


def format_hsi_table(result: dict[str, Any], title: str = "XSR-HSI / HSL v1 Report") -> str:
    lines = [
        f"=== {title} ({result['spec_version']} sha={result['spec_sha256']}) ===",
        f"  Overall  HSL = {result['hsl']:.4f} (lower=better)  |  HSI = {result['hsi']:.2f} / 100",
        f"  Acoustic HSL = {result['hsl_acoustic_p1_p6']:.4f} (P1-P6)         |  HSI = {result['hsi_acoustic_p1_p6']:.2f} / 100",
        f"  Worst Pillar = {result['worst_pillar_loss']:.4f}  |  Completeness = {result['present_rules']}/{result['total_rules']}",
        "-" * 74,
        f"{'Pillar':44s} {'Wt':>5s} {'Loss':>8s} {'Score':>8s}",
        "-" * 74,
    ]
    for p in PILLARS_V1:
        pr = result["pillars"][p.id]
        ls = f"{pr['loss']:.4f}" if pr["loss"] is not None else "  N/A "
        sc = f"{pr['score']:6.2f}" if pr["score"] is not None else "   N/A"
        lines.append(f"{p.id + ': ' + p.name:44s} {p.weight:5.2f} {ls:>8s} {sc:>8s}")
    lines.append("-" * 74)
    return "\n".join(lines)
