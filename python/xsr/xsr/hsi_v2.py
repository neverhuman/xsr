"""XSR-HSI v2 — Fail-Closed Forensic Human Speech Quality & HND Evaluator.

Key upgrades over `human_speech_kpi.py` (hsi/v1):
  1. Fail-Closed Completeness: missing or NaN required metrics yield `status="INVALID"`
     (never renormalizes partial weights to 100.0!).
  2. Two-Sided Bands & Human-Normalised Distance (HND): penalizes BOTH under- and
     over-periodicity (catching metallic 3-6 kHz buzz), BOTH monotone and sawtooth F0.
  3. Geometric-Mean Pillar Aggregation + p95 Tail Gating: one broken pillar drags down
     the composite score and cannot be masked by other pillars.
  4. Contiguous-Island Signal Analysis: never splices frames across pauses (`ya` bug).
  5. Direct v3 Forensic Detectors:
       - 50 Hz pause-comb autocorrelation (lag 20 ms +/- 1 ms in pauses)
       - 100 Hz hop-coherence dB in unvoiced fricatives & pauses
       - Unvoiced harmonic leakage (70-1000 Hz vs 3-8 kHz in voiceless segments)
       - Falling-ramp fraction on voiced stretches >= 80 ms
       - Inter-sentence pause CV, yes/no question terminal rise (st), valid plosive rise
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from typing import Any

import numpy as np
import scipy.signal as sig
from scipy.stats import wasserstein_distance


SPEC_VERSION_V2 = "hsi/v2"
HSI_V2_DECAY = 0.80


@dataclass(frozen=True)
class MetricRuleV2:
    key: str
    mode: str  # "min", "max", "band", "bool_true"
    lo: float | None
    hi: float | None
    scale: float
    weight: float = 1.0
    label: str = ""
    hard_limit: tuple[float | None, float | None] | None = None  # fail-closed veto bounds


@dataclass(frozen=True)
class PillarSpecV2:
    id: str
    name: str
    weight: float
    min_score_gate: float
    rules: tuple[MetricRuleV2, ...]


# Frozen 6-pillar v2 specification (sum of weights == 1.000) calibrated on 48 kHz studio female speech.
PILLARS_V2: tuple[PillarSpecV2, ...] = (
    PillarSpecV2(
        id="P1_perceptual",
        name="Held-Out Perceptual Neural MOS & Naturalness",
        weight=0.26,
        min_score_gate=82.0,
        rules=(
            MetricRuleV2("utmos22", "min", 4.15, None, 0.20, 2.2, "Held-Out UTMOS22 (1-5)"),
            MetricRuleV2("utmos22_gap_to_l0", "max", None, 0.20, 0.12, 1.8, "UTMOS22 Gap to Human L0"),
            MetricRuleV2("utmos22_p05", "min", 3.65, None, 0.25, 1.2, "UTMOS22 Worst-5% Tail"),
            MetricRuleV2("hnd_mean", "max", None, 1.20, 0.40, 1.4, "Mean Human-Norm Distance (HND)"),
        ),
    ),
    PillarSpecV2(
        id="P2_vocoder_physics",
        name="3-Component Vocoder Physics & Zero Comb/Buzz",
        weight=0.22,
        min_score_gate=82.0,
        rules=(
            MetricRuleV2("pause_comb_50hz_ac", "max", None, 0.30, 0.12, 2.0, "50 Hz Pause-Comb Autocorr", hard_limit=(None, 0.45)),
            MetricRuleV2("hop_coherence_100hz_db", "max", None, 10.5, 2.0, 2.0, "100 Hz Hop-Coherence (dB)", hard_limit=(None, 13.5)),
            MetricRuleV2("unvoiced_harm_leak_db", "max", None, -12.5, 3.0, 1.6, "Unvoiced 70-1kHz Harm Leak (dB)"),
            MetricRuleV2("periodicity_1_2k", "band", 0.65, 0.90, 0.08, 1.4, "Periodicity 1-2 kHz (2-sided)"),
            MetricRuleV2("periodicity_2_3k", "band", 0.34, 0.62, 0.08, 1.3, "Periodicity 2-3 kHz (2-sided)"),
            MetricRuleV2("periodicity_3_4k", "band", 0.22, 0.35, 0.05, 1.4, "Periodicity 3-4 kHz (2-sided)"),
            MetricRuleV2("periodicity_4_6k", "band", 0.14, 0.30, 0.06, 1.3, "Periodicity 4-6 kHz (2-sided)"),
            MetricRuleV2("plosive_rise_ms_med", "band", 1.0, 7.5, 1.5, 1.2, "Plosive Burst Rise 10-90% (ms)"),
            MetricRuleV2("delta_mel_rms", "band", 1.32, 1.85, 0.15, 1.2, "Coarticulation dMel RMS"),
        ),
    ),
    PillarSpecV2(
        id="P3_prosody_rhythm",
        name="Authentic Intonation, Phrasing & Non-Sawtooth F0",
        weight=0.18,
        min_score_gate=82.0,
        rules=(
            MetricRuleV2("falling_ramp_frac", "band", 0.48, 0.82, 0.07, 2.0, "Voiced Falling-Ramp Fraction", hard_limit=(0.30, 0.88)),
            MetricRuleV2("yn_question_rise_st", "min", 2.0, None, 1.2, 1.8, "Yes/No ? Terminal Rise (st)"),
            MetricRuleV2("f0_iqr_st", "band", 2.8, 6.2, 0.8, 1.3, "F0 IQR Expressiveness (st)"),
            MetricRuleV2("rhythm_pvi", "band", 38.0, 75.0, 10.0, 1.0, "Syllable Rhythm nPVI"),
            MetricRuleV2("chunk_shift_vowel_ms", "max", None, 8.0, 6.0, 1.2, "Chunk-Shift Vowel Drift (ms)"),
        ),
    ),
    PillarSpecV2(
        id="P4_pause_hygiene",
        name="Pause Dynamics, Breaths & Broadcast Mastering",
        weight=0.12,
        min_score_gate=82.0,
        rules=(
            MetricRuleV2("pause_cv", "band", 0.30, 1.05, 0.12, 1.6, "Inter-Sentence Pause CV"),
            MetricRuleV2("lufs", "band", -17.5, -14.8, 1.2, 1.1, "Integrated Loudness (LUFS)"),
            MetricRuleV2("true_peak_dbtp", "max", None, -1.4, 0.8, 1.3, "4x True Peak (dBTP)", hard_limit=(None, -0.5)),
            MetricRuleV2("sub30_dbfs", "max", None, -72.0, 8.0, 1.0, "< 30 Hz Sub-Sonic (dBFS)"),
            MetricRuleV2("pause_floor_dbfs", "band", -78.0, -52.0, 6.0, 1.1, "Pause Floor (dBFS)"),
            MetricRuleV2("limiter_gr_duty_pct", "max", None, 0.8, 0.8, 1.0, "Limiter GR Duty (%)"),
        ),
    ),
    PillarSpecV2(
        id="P5_intelligibility_semiotics",
        name="Dual-ASR Intelligibility & Typed Semiotic Normalization",
        weight=0.12,
        min_score_gate=85.0,
        rules=(
            MetricRuleV2("whisper_wer_pct", "max", None, 2.5, 1.5, 2.0, "Whisper-v3-turbo WER (%)", hard_limit=(None, 6.0)),
            MetricRuleV2("semiotic_500_pass_rate", "min", 0.99, None, 0.02, 1.8, "500-Case Semiotic Pass Rate", hard_limit=(0.95, None)),
            MetricRuleV2("question_asr_recall", "min", 0.80, None, 0.15, 1.2, "ASR Question-Mark Recall"),
        ),
    ),
    PillarSpecV2(
        id="P6_speaker_realtime",
        name="Neural Speaker Authenticity, Speed & 0-ULP Rust Guard",
        weight=0.10,
        min_score_gate=85.0,
        rules=(
            MetricRuleV2("speaker_sv_cos", "min", 0.85, None, 0.05, 1.8, "Neural Speaker SV Cosine"),
            MetricRuleV2("apple_1core_xrt", "min", 35.0, None, 8.0, 1.5, "Apple Silicon 1-Core xRT", hard_limit=(28.0, None)),
            MetricRuleV2("compute_ttfa_ms", "max", None, 8.0, 3.0, 1.4, "Streaming Compute TTFA (ms)"),
            MetricRuleV2("cross_isa_0ulp", "bool_true", None, None, 1.0, 1.5, "Cross-ISA 0-ULP Bit-Exact"),
        ),
    ),
)


def _spec_v2_digest() -> str:
    payload = [
        {
            "id": p.id,
            "w": p.weight,
            "gate": p.min_score_gate,
            "rules": [
                {"k": r.key, "m": r.mode, "lo": r.lo, "hi": r.hi, "s": r.scale, "w": r.weight, "hl": r.hard_limit}
                for r in p.rules
            ],
        }
        for p in PILLARS_V2
    ]
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]


SPEC_V2_SHA256 = _spec_v2_digest()


# ---------------------------------------------------------------------------
# Forensic Signal Analyzers (Contiguous-Island Safe, Zero Pause-Splice Bugs)
# ---------------------------------------------------------------------------

def _butter_bandpass(y: np.ndarray, sr: int, lo: float, hi: float, order: int = 4) -> np.ndarray:
    nyq = 0.5 * sr
    lo_n = max(1e-4, min(lo / nyq, 0.98))
    hi_n = max(lo_n + 1e-4, min(hi / nyq, 0.99))
    sos = sig.butter(order, [lo_n, hi_n], btype="bandpass", output="sos")
    return sig.sosfiltfilt(sos, y)


def _contiguous_runs(mask: np.ndarray, min_len: int) -> list[tuple[int, int]]:
    """Return list of [start, end) contiguous True spans of length >= min_len."""
    runs: list[tuple[int, int]] = []
    n = len(mask)
    i = 0
    while i < n:
        if mask[i]:
            j = i
            while j < n and mask[j]:
                j += 1
            if (j - i) >= min_len:
                runs.append((i, j))
            i = j
        else:
            i += 1
    return runs


def measure_50hz_pause_comb(y: np.ndarray, sr: int) -> float:
    """Measure max normalized autocorrelation at lag = 20 ms (+/- 1 ms -> 50 Hz) inside pauses.

    Catches the UpStem period-2 checkerboard / deterministic Z_res 50 Hz pause hum
    (v2.0.0 measured 0.91-0.93; clean studio human / stochastic noise < 0.12).
    """
    hop = int(round(0.010 * sr))
    n_f = len(y) // hop
    if n_f < 10:
        return 0.0
    frames = y[: n_f * hop].reshape(n_f, hop)
    rms = np.sqrt(np.mean(frames ** 2, axis=1) + 1e-14)
    ref = float(np.percentile(rms, 90))
    if ref < 1e-5:
        return 0.0
    # Quiet internal pause frames: < -28 dB below active speech
    quiet = rms < (ref * 0.04)
    runs = _contiguous_runs(quiet, min_len=8)  # >= 80 ms pauses
    lag_lo = int(round(0.019 * sr))
    lag_hi = int(round(0.021 * sr))
    acs: list[float] = []
    for a, b in runs:
        # Trim 10 ms margins to exclude speech decay/attack edges
        seg = y[(a + 1) * hop : (b - 1) * hop]
        if len(seg) < lag_hi + int(0.025 * sr):
            continue
        seg = seg - np.mean(seg)
        if np.std(seg) < 1e-6:
            # Pure silence (zero signal) has zero 50 Hz comb
            acs.append(0.0)
            continue
        best = 0.0
        for lag in range(lag_lo, lag_hi + 1, max(1, sr // 16000)):
            x0, x1 = seg[:-lag], seg[lag:]
            den = math.sqrt(float(np.dot(x0, x0) * np.dot(x1, x1)) + 1e-16)
            best = max(best, abs(float(np.dot(x0, x1)) / den))
        acs.append(best)
    return float(np.max(acs)) if acs else 0.0


def measure_100hz_hop_coherence_db(y: np.ndarray, sr: int, vuv: np.ndarray | None = None) -> float:
    """Measure excess 10 ms (100 Hz) frame-to-frame coherence in unvoiced fricatives & pauses.

    In true incoherent stochastic noise (human sibilants & room tone), consecutive non-overlapping
    10 ms hops (480 samples at 48 kHz) have near-zero normalized correlation (~1/sqrt(480) = 0.046).
    Deterministic Z_res repeats the same waveform every 480 samples -> 11-19 dB excess coherence!
    """
    hop = int(round(0.010 * sr))
    n_f = len(y) // hop
    if n_f < 12:
        return 0.0
    # High-pass >= 2.5 kHz so we isolate sibilant/fricative/aspiration & pause noise
    y_hf = _butter_bandpass(y, sr, 2500.0, min(14000.0, 0.46 * sr))
    frames = y_hf[: n_f * hop].reshape(n_f, hop)
    rms = np.sqrt(np.mean(frames ** 2, axis=1) + 1e-14)

    if vuv is not None:
        m = min(n_f, len(vuv))
        unvoiced = (vuv[:m] < 0.25)
    else:
        # Fallback: frames with moderate-to-high HF energy or quiet pauses
        unvoiced = np.ones(n_f, dtype=bool)

    m = len(unvoiced)
    frames = frames[:m]
    rms = rms[:m]
    # Look at consecutive pairs inside unvoiced spans with non-zero noise energy
    pair_corrs: list[float] = []
    for i in range(m - 1):
        if not (unvoiced[i] and unvoiced[i + 1]):
            continue
        if rms[i] < 1e-6 or rms[i + 1] < 1e-6:
            continue
        a = frames[i] - np.mean(frames[i])
        b = frames[i + 1] - np.mean(frames[i + 1])
        den = math.sqrt(float(np.dot(a, a) * np.dot(b, b)) + 1e-16)
        r = abs(float(np.dot(a, b)) / den)
        pair_corrs.append(r)

    if len(pair_corrs) < 4:
        return 0.0
    # Expected incoherent baseline for white/bandlimited noise of length hop: ~1.5 / sqrt(hop_eff)
    # Effective degrees of freedom for [2.5k, 14k] at 48k over 10 ms ~= 2 * 11500 * 0.010 = 230
    incoh_floor = math.sqrt(2.0 / math.pi) / math.sqrt(max(40.0, 2.0 * 11500.0 * 0.010))
    med_r = float(np.percentile(pair_corrs, 75))
    ratio_db = 20.0 * math.log10(max(med_r, incoh_floor) / incoh_floor)
    return max(0.0, ratio_db)


def measure_unvoiced_harm_leak_db(y: np.ndarray, sr: int, vuv: np.ndarray) -> float:
    """Measure low-band (70-1000 Hz) energy relative to HF (3-8 kHz) inside voiceless fricatives.

    Pure voiceless /s, f, theta, sh/ has strong 3-8 kHz energy and negligible 70-1000 Hz energy
    (<-30 dB). Leaking HNS harmonics (vuv > 0 never gated) raises this to -19 dB!
    """
    hop = int(round(0.010 * sr))
    n_f = min(len(y) // hop, len(vuv))
    if n_f < 10:
        return -40.0
    y_lo = _butter_bandpass(y, sr, 70.0, 1000.0)
    y_hi = _butter_bandpass(y, sr, 3000.0, min(8000.0, 0.45 * sr))
    e_lo = np.mean(y_lo[: n_f * hop].reshape(n_f, hop) ** 2, axis=1)
    e_hi = np.mean(y_hi[: n_f * hop].reshape(n_f, hop) ** 2, axis=1)
    hi_ref = float(np.percentile(e_hi, 85))
    # Interior unvoiced fricative frames (1-frame eroded to avoid voiced transition spillover)
    uv = vuv[:n_f] < 0.2
    uv_eroded = np.zeros_like(uv)
    if n_f >= 3:
        uv_eroded[1:-1] = uv[:-2] & uv[1:-1] & uv[2:]
    fric = uv_eroded & (e_hi >= 0.05 * hi_ref) & (e_hi > 1e-8)
    if np.sum(fric) < 3:
        return -40.0
    ratios = 10.0 * np.log10((e_lo[fric] + 1e-12) / (e_hi[fric] + 1e-12))
    return float(np.median(ratios))


def measure_falling_ramp_fraction(f0_hz: np.ndarray, vuv: np.ndarray, hop_s: float = 0.010) -> dict[str, float]:
    """Measure fraction of contiguous voiced stretches >= 80 ms with negative linear F0 slope.

    v2.0.0 exhibited 94% falling sawtooth ramps (median -19.8 st/s); authentic human speech
    sits around 50-72% with varied rising, flat, arched, and falling contours.
    """
    min_f = max(4, int(round(0.080 / hop_s)))
    voiced = (vuv > 0.5) & (f0_hz >= 65.0) & (f0_hz <= 600.0)
    runs = _contiguous_runs(voiced, min_len=min_f)
    if not runs:
        return {"falling_ramp_frac": float("nan"), "f0_slope_st_s_med": float("nan"), "n_voiced_runs": 0}
    slopes: list[float] = []
    r2s: list[float] = []
    for a, b in runs:
        st = 12.0 * np.log2(f0_hz[a:b] / 200.0)
        t = np.arange(b - a, dtype=np.float64) * hop_s
        t_c = t - np.mean(t)
        s_c = st - np.mean(st)
        denom = float(np.dot(t_c, t_c)) + 1e-12
        slope = float(np.dot(t_c, s_c) / denom)
        pred = slope * t_c
        ss_tot = float(np.dot(s_c, s_c)) + 1e-12
        ss_res = float(np.dot(s_c - pred, s_c - pred))
        r2 = max(0.0, 1.0 - ss_res / ss_tot)
        slopes.append(slope)
        r2s.append(r2)
    arr = np.asarray(slopes, dtype=np.float64)
    return {
        "falling_ramp_frac": float(np.mean(arr < 0.0)),
        "f0_slope_st_s_med": float(np.median(arr)),
        "linear_r2_gt09_frac": float(np.mean(np.asarray(r2s) > 0.9)),
        "n_voiced_runs": len(runs),
    }


def measure_pause_cv(y: np.ndarray, sr: int) -> dict[str, float]:
    """Measure internal pause duration distribution & CV (catches metronomic 467 +/- 29 ms pauses)."""
    hop = int(round(0.010 * sr))
    n_f = len(y) // hop
    if n_f < 20:
        return {"pause_cv": float("nan"), "pause_count": 0, "pause_med_ms": float("nan")}
    rms = np.sqrt(np.mean(y[: n_f * hop].reshape(n_f, hop) ** 2, axis=1) + 1e-14)
    ref = float(np.percentile(rms, 90))
    if ref < 1e-5:
        return {"pause_cv": float("nan"), "pause_count": 0, "pause_med_ms": float("nan")}
    active = rms >= (ref * 0.05)
    act_idx = np.flatnonzero(active)
    if act_idx.size < 4:
        return {"pause_cv": float("nan"), "pause_count": 0, "pause_med_ms": float("nan")}
    # Trim leading/trailing silence so we only measure internal pauses >= 60 ms
    internal_quiet = ~active[act_idx[0] : act_idx[-1] + 1]
    runs = _contiguous_runs(internal_quiet, min_len=6)
    if len(runs) < 2:
        return {"pause_cv": float("nan"), "pause_count": len(runs), "pause_med_ms": float("nan")}
    durs_ms = np.asarray([(b - a) * 10.0 for a, b in runs], dtype=np.float64)
    return {
        "pause_cv": float(np.std(durs_ms) / max(float(np.mean(durs_ms)), 1e-6)),
        "pause_count": len(runs),
        "pause_med_ms": float(np.median(durs_ms)),
    }


def measure_plosive_rise_ms_strict(y: np.ndarray, sr: int) -> float:
    """Strict 10-90% plosive burst rise time (ms) in 1.5-8 kHz; returns NaN if no burst found."""
    y_bp = _butter_bandpass(y, sr, 1500.0, min(8000.0, 0.45 * sr))
    win = max(4, int(round(0.001 * sr)))  # 1 ms RMS
    hop = max(2, int(round(0.0005 * sr)))  # 0.5 ms hop
    n_f = (len(y_bp) - win) // hop
    if n_f < 20:
        return float("nan")
    idx = np.arange(n_f)[:, None] * hop + np.arange(win)[None, :]
    env = np.sqrt(np.mean(y_bp[idx] ** 2, axis=1) + 1e-12)
    ref = float(np.percentile(env, 95))
    if ref < 1e-5:
        return float("nan")
    # Detect sharp bursts: quiet precursor (< 0.12*ref for >= 15 ms) -> peak (>= 0.35*ref)
    rises: list[float] = []
    pre_f = int(round(0.015 / 0.0005))  # 30 steps
    i = pre_f
    while i < n_f - 20:
        if env[i] >= 0.35 * ref and np.max(env[i - pre_f : i - 4]) < 0.12 * ref:
            # Find local peak within next 15 ms
            pk_rel = int(np.argmax(env[i : i + 30]))
            pk_idx = i + pk_rel
            pk_val = float(env[pk_idx])
            lo_thr = 0.10 * pk_val
            hi_thr = 0.90 * pk_val
            # Walk back from peak to find 90% and 10% crossings
            j90 = pk_idx
            while j90 > i - pre_f and env[j90] > hi_thr:
                j90 -= 1
            j10 = j90
            while j10 > i - pre_f and env[j10] > lo_thr:
                j10 -= 1
            rise_ms = max(0.5, (j90 - j10) * 0.5)
            if 0.5 <= rise_ms <= 20.0:
                rises.append(rise_ms)
            i = pk_idx + 40
        else:
            i += 1
    return float(np.median(rises)) if rises else float("nan")


def compute_hnd(syn_vals: list[float], human_vals: list[float]) -> float:
    """Two-sided Human-Normalised Distance: W1(S, H) / W1(H_a, H_b).

    HND <= 1.0 means the synthetic distribution is within natural split-half human variance.
    """
    s = np.asarray([v for v in syn_vals if math.isfinite(v)], dtype=np.float64)
    h = np.asarray([v for v in human_vals if math.isfinite(v)], dtype=np.float64)
    if len(s) < 4 or len(h) < 8:
        return float("nan")
    w_sh = float(wasserstein_distance(s, h))
    # Average over 5 deterministic split-halves of human samples for stable denominator
    rng = np.random.default_rng(20260301)
    hh_dists = []
    for _ in range(5):
        perm = rng.permutation(len(h))
        mid = len(h) // 2
        hh_dists.append(float(wasserstein_distance(h[perm[:mid]], h[perm[mid:]])))
    w_hh = max(float(np.mean(hh_dists)), 1e-4 * max(float(np.std(h)), 1e-4))
    return w_sh / w_hh


# ---------------------------------------------------------------------------
# Fail-Closed Geometric-Mean HSI v2 Aggregator
# ---------------------------------------------------------------------------

def _huber(u: float, delta: float = 1.0) -> float:
    a = abs(float(u))
    return 0.5 * a * a if a <= delta else delta * (a - 0.5 * delta)


def _rule_penalty_v2(rule: MetricRuleV2, val: Any) -> tuple[float, str | None]:
    if rule.mode == "bool_true":
        ok = bool(val)
        return (0.0 if ok else 2.0), (None if ok else f"{rule.key} must be True")
    x = float(val)
    if not math.isfinite(x):
        return 3.0, f"{rule.key} is non-finite ({val})"
    veto = None
    if rule.hard_limit is not None:
        hlo, hhi = rule.hard_limit
        if hlo is not None and x < hlo:
            veto = f"HARD VETO {rule.key}={x:.4f} < {hlo}"
        if hhi is not None and x > hhi:
            veto = f"HARD VETO {rule.key}={x:.4f} > {hhi}"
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
        raise ValueError(f"Unknown mode: {rule.mode}")
    return _huber(excess / max(rule.scale, 1e-9), delta=1.0), veto


def compute_hsi_v2(metrics: dict[str, Any], *, allow_partial: bool = False) -> dict[str, Any]:
    """Compute Fail-Closed Geometric-Mean XSR-HSI v2.

    If `allow_partial=False` (default, mandatory for release gating) and ANY metric is missing
    or non-finite, returns `status="INVALID"`, `gate_pass=False`, and `hsi_v2=0.0`.
    """
    missing: list[str] = []
    vetoes: list[str] = []
    pillar_results: dict[str, dict[str, Any]] = {}
    total_rules = 0
    present_rules = 0

    log_geo_num = 0.0
    geo_w_den = 0.0
    hsl_num = 0.0
    hsl_den = 0.0
    min_pillar_score = 100.0
    pillar_gate_failures: list[str] = []

    for pillar in PILLARS_V2:
        p_num = 0.0
        p_den = 0.0
        p_missing = 0
        rule_breakdown: dict[str, Any] = {}
        for r in pillar.rules:
            total_rules += 1
            val = metrics.get(r.key, None)
            if val is None or (isinstance(val, float) and not math.isfinite(val)):
                missing.append(r.key)
                p_missing += 1
                continue
            present_rules += 1
            pen, veto = _rule_penalty_v2(r, val)
            if veto:
                vetoes.append(veto)
            p_num += r.weight * pen
            p_den += r.weight
            rule_breakdown[r.key] = {
                "value": val,
                "penalty": round(pen, 4),
                "weight": r.weight,
                "label": r.label,
                "veto": veto,
            }

        if p_den > 0.0 and (p_missing == 0 or allow_partial):
            p_loss = p_num / p_den
            p_score = max(1.0, 100.0 * math.exp(-HSI_V2_DECAY * p_loss))
            log_geo_num += pillar.weight * math.log(p_score)
            geo_w_den += pillar.weight
            hsl_num += pillar.weight * p_loss
            hsl_den += pillar.weight
            min_pillar_score = min(min_pillar_score, p_score)
            if p_score < pillar.min_score_gate:
                pillar_gate_failures.append(f"{pillar.id} score {p_score:.2f} < gate {pillar.min_score_gate:.1f}")
        else:
            p_loss = None
            p_score = None
            pillar_gate_failures.append(f"{pillar.id} incomplete ({p_missing} missing)")

        pillar_results[pillar.id] = {
            "name": pillar.name,
            "weight": pillar.weight,
            "min_score_gate": pillar.min_score_gate,
            "loss": round(p_loss, 4) if p_loss is not None else None,
            "score": round(p_score, 2) if p_score is not None else None,
            "missing_count": p_missing,
            "rules": rule_breakdown,
        }

    completeness = present_rules / max(total_rules, 1)
    if missing and not allow_partial:
        status = "INVALID"
        hsi_v2 = 0.0
        hsl_v2 = float("inf")
        gate_pass = False
    else:
        status = "VALID" if not missing else "PARTIAL_DEV_ONLY"
        hsi_v2 = math.exp(log_geo_num / geo_w_den) if geo_w_den > 0.0 else 0.0
        hsl_v2 = (hsl_num / hsl_den) if hsl_den > 0.0 else float("inf")
        gate_pass = (
            status == "VALID"
            and len(vetoes) == 0
            and len(pillar_gate_failures) == 0
            and hsi_v2 >= 90.0
        )

    return {
        "spec_version": SPEC_VERSION_V2,
        "spec_sha256": SPEC_V2_SHA256,
        "status": status,
        "gate_pass": gate_pass,
        "hsi_v2": round(hsi_v2, 2),
        "hsl_v2": round(hsl_v2, 4) if math.isfinite(hsl_v2) else None,
        "min_pillar_score": round(min_pillar_score, 2) if geo_w_den > 0.0 else 0.0,
        "completeness": round(completeness, 4),
        "present_rules": present_rules,
        "total_rules": total_rules,
        "missing_metrics": missing,
        "vetoes": vetoes,
        "pillar_gate_failures": pillar_gate_failures,
        "pillars": pillar_results,
    }


def format_hsi_v2_table(res: dict[str, Any], title: str = "XSR-HSI v2 Report") -> str:
    lines = [
        f"=== {title} ({res['spec_version']} sha={res['spec_sha256']}) ===",
        f"  Status   : {res['status']}  |  Release Gate: {'PASS' if res['gate_pass'] else 'FAIL'}",
        f"  HSI v2   : {res['hsi_v2']:.2f} / 100 (geometric mean)  |  HSL v2: {res['hsl_v2']}",
        f"  MinPillar: {res['min_pillar_score']:.2f}  |  Completeness: {res['present_rules']}/{res['total_rules']}",
        "-" * 78,
        f"{'Pillar':46s} {'Wt':>5s} {'Gate':>5s} {'Loss':>8s} {'Score':>8s}",
        "-" * 78,
    ]
    for p in PILLARS_V2:
        pr = res["pillars"][p.id]
        ls = f"{pr['loss']:.4f}" if pr["loss"] is not None else "   N/A"
        sc = f"{pr['score']:6.2f}" if pr["score"] is not None else "   N/A"
        lines.append(f"{p.id + ': ' + p.name:46s} {p.weight:5.2f} {p.min_score_gate:5.1f} {ls:>8s} {sc:>8s}")
    lines.append("-" * 78)
    if res["vetoes"]:
        lines.append("  VETOES: " + "; ".join(res["vetoes"]))
    if res["missing_metrics"]:
        lines.append(f"  MISSING ({len(res['missing_metrics'])}): " + ", ".join(res["missing_metrics"][:12]))
    return "\n".join(lines)
