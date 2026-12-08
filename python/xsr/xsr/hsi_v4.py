"""XSR-HSI v4 — Fail-Closed Forensic Human Speech Index & Jenny L0 Reference Bank.

Measures every single acoustic, glottal, spectral, articulatory, prosodic, breath,
and pause-hygiene needle-in-a-haystack on native 48 kHz studio speech, and computes
Split-Half Dead-Zone Human-Normalised Distance (dHND) against held-out Jenny L0.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import pyworld as pw
import scipy.signal as sig
import soxr
from scipy.stats import wasserstein_distance

from xsr.audio_profile import V2_48K
from xsr.features import F0_MAX_HZ, F0_MIN_HZ, LOG_FLOOR, mel_filterbank
from xsr.hsi_v2 import (
    _butter_bandpass,
    _contiguous_runs,
    measure_50hz_pause_comb,
    measure_100hz_hop_coherence_db,
    measure_falling_ramp_fraction,
    measure_pause_cv,
    measure_unvoiced_harm_leak_db,
)

SPEC_VERSION_V4 = "hsi/v4"
_SR = V2_48K.sample_rate  # 48_000
_HOP = V2_48K.hop_samples  # 480 (10 ms)
_WIN = V2_48K.analysis_window  # 1920 (40 ms)
_FFT = V2_48K.fft_size  # 2048
_HANN_1920 = np.hanning(_WIN + 1)[:-1].astype(np.float64)
_FBANK_128 = mel_filterbank(n_mels=128, n_fft=_FFT, sr=_SR, fmin=20.0, fmax=_SR / 2.0).numpy()


def extract_f0_vuv_48k(y: np.ndarray, sr: int = _SR) -> tuple[np.ndarray, np.ndarray]:
    """Centered-grid Harvest + StoneMask F0 (Hz) and soft VUV on 10 ms hop."""
    y64 = np.ascontiguousarray(y, dtype=np.float64)
    n_frames = max(1, 1 + (len(y64) - _WIN) // _HOP)
    t_centers = (np.arange(n_frames, dtype=np.float64) * _HOP + 0.5 * _WIN) / float(sr)
    _f0, t_harv = pw.harvest(y64, sr, f0_floor=F0_MIN_HZ, f0_ceil=F0_MAX_HZ, frame_period=10.0)
    f0_raw = pw.stonemask(y64, _f0, t_harv, sr)
    idx_c = np.clip(np.round(t_centers * 100.0).astype(np.int64), 0, len(f0_raw) - 1)
    f0 = f0_raw[idx_c].astype(np.float64)
    # Reject isolated single-frame octave-halving spikes (< 115 Hz surrounded by > 165 Hz)
    for k in range(1, len(f0) - 1):
        if 0 < f0[k] < 115.0 and f0[k - 1] > 165.0 and f0[k + 1] > 165.0:
            f0[k] = 0.5 * (f0[k - 1] + f0[k + 1])
    vuv = ((f0 >= F0_MIN_HZ) & (f0 <= F0_MAX_HZ)).astype(np.float64)
    f0 = np.where(vuv > 0.5, f0, 0.0)
    return f0, vuv


def measure_glottal_phase_and_crest(
    y: np.ndarray, sr: int, f0_hz: np.ndarray, vuv: np.ndarray, max_harm: int = 12
) -> dict[str, float]:
    """Harmonic-indexed tau-invariant GCI phase coherence R, voiced crest, kurtosis, and CPP."""
    y64 = np.asarray(y, dtype=np.float64)
    n_frames = min(len(f0_hz), 1 + max(0, len(y64) - _WIN) // _HOP)
    if n_frames < 4:
        return {
            "glottal_phase_r": float("nan"),
            "voiced_crest": float("nan"),
            "voiced_kurtosis": float("nan"),
            "cpp_med_db": float("nan"),
            "cpp_sd_db": float("nan"),
        }

    rs: list[float] = []
    crests: list[float] = []
    kurts: list[float] = []
    cpps: list[float] = []

    df = float(sr) / 4096.0
    n_cep = 4096
    q_min = int(round(0.002 * sr))  # 2 ms (500 Hz)
    q_max = int(round(0.016 * sr))  # 16 ms (62.5 Hz)
    q_axis = np.arange(q_min, q_max, dtype=np.float64)
    q_mean = q_axis.mean()
    q_var = float(np.sum((q_axis - q_mean) ** 2)) + 1e-12

    win30 = int(round(0.030 * sr))
    off30 = (_WIN - win30) // 2

    for k in range(n_frames):
        if vuv[k] < 0.5 or f0_hz[k] < 90.0 or f0_hz[k] > 500.0:
            continue
        seg = y64[k * _HOP : k * _HOP + _WIN]
        if len(seg) < _WIN:
            continue
        # Voiced 30 ms crest & excess kurtosis
        s30 = seg[off30 : off30 + win30]
        s30 = s30 - np.mean(s30)
        rms = math.sqrt(float(np.mean(s30 ** 2)) + 1e-14)
        if rms < 1e-4:
            continue
        sn = s30 / rms
        crests.append(float(np.max(np.abs(sn))))
        kurts.append(float(np.mean(sn ** 4) - 3.0))

        # 4096-pt zero-padded FFT for harmonic phase curvature & CPP
        spec = np.fft.rfft(seg * _HANN_1920, n=n_cep)
        mag = np.abs(spec)
        unit = spec / (mag + 1e-12)

        # Fractional linear interpolation of unit phasor at harmonics h=1..max_harm
        f0 = float(f0_hz[k])
        u_h = []
        for h in range(1, max_harm + 1):
            bf = (h * f0) / df
            b0 = int(math.floor(bf))
            if b0 + 1 >= len(unit):
                break
            frac = bf - b0
            uh = (1.0 - frac) * unit[b0] + frac * unit[b0 + 1]
            uh_n = abs(uh)
            u_h.append(uh / (uh_n + 1e-12))
        if len(u_h) >= 6:
            u_arr = np.asarray(u_h, dtype=np.complex128)
            psi = u_arr[2:] * (np.conj(u_arr[1:-1]) ** 2) * u_arr[:-2]
            rs.append(float(np.abs(np.mean(psi))))

        # Cepstral Peak Prominence (dB)
        log_pow = 10.0 * np.log10(mag ** 2 + 1e-12)
        cep = np.fft.irfft(log_pow, n=n_cep)
        cep_q = cep[q_min:q_max]
        # Linear regression baseline over quefrency [2 ms, 16 ms]
        c_mean = float(np.mean(cep_q))
        slope = float(np.sum((q_axis - q_mean) * (cep_q - c_mean)) / q_var)
        base = c_mean + slope * (q_axis - q_mean)
        q0 = int(round(sr / f0))
        lo_q = max(q_min, int(round(q0 * 0.88)))
        hi_q = min(q_max - 1, int(round(q0 * 1.12)))
        if hi_q > lo_q:
            pk_idx = lo_q + int(np.argmax(cep[lo_q : hi_q + 1]))
            pk_val = float(cep[pk_idx])
            base_val = float(base[pk_idx - q_min])
            # Convert power-cepstrum prominence to standard dB scale (2x factor for real cepstrum)
            cpps.append(max(0.0, 2.0 * (pk_val - base_val)))

    return {
        "glottal_phase_r": float(np.median(rs)) if rs else float("nan"),
        "voiced_crest": float(np.median(crests)) if crests else float("nan"),
        "voiced_kurtosis": float(np.median(kurts)) if kurts else float("nan"),
        "cpp_med_db": float(np.median(cpps)) if cpps else float("nan"),
        "cpp_sd_db": float(np.std(cpps)) if len(cpps) >= 3 else float("nan"),
    }


def measure_subband_hnr_and_hf_sync(
    y: np.ndarray, sr: int, f0_hz: np.ndarray, vuv: np.ndarray
) -> dict[str, float]:
    """4-band voiced HNR (dB) and 5-band HF Hilbert-envelope pitch-synchrony r."""
    y64 = np.asarray(y, dtype=np.float64)
    n_frames = min(len(f0_hz), 1 + max(0, len(y64) - _WIN) // _HOP)
    out: dict[str, float] = {}

    # 1. Sub-band voiced HNR via pitch-lag normalized autocorrelation
    hnr_bands = [
        ("hnr_01_1k_db", 100.0, 1000.0),
        ("hnr_1_25k_db", 1000.0, 2500.0),
        ("hnr_25_4k_db", 2500.0, 4000.0),
        ("hnr_4_8k_db", 4000.0, 8000.0),
    ]
    win20 = int(round(0.020 * sr))  # 960 samples (FM-robust!)
    off20 = (_WIN - win20) // 2

    for name, lo, hi in hnr_bands:
        yb = _butter_bandpass(y64, sr, lo, hi, order=4)
        vals: list[float] = []
        for k in range(n_frames):
            if vuv[k] < 0.5 or f0_hz[k] < 90.0 or f0_hz[k] > 500.0:
                continue
            seg = yb[k * _HOP + off20 : k * _HOP + off20 + win20]
            if len(seg) < win20:
                continue
            seg = seg - np.mean(seg)
            e0 = float(np.dot(seg, seg))
            if e0 < 1e-10:
                continue
            lag0 = int(round(sr / float(f0_hz[k])))
            best_r = -1.0
            for dlag in range(-2, 3):
                lag = lag0 + dlag
                if lag <= 8 or lag >= win20 - 8:
                    continue
                a, b = seg[:-lag], seg[lag:]
                den = math.sqrt(float(np.dot(a, a) * np.dot(b, b)) + 1e-16)
                best_r = max(best_r, float(np.dot(a, b)) / den)
            if best_r > -0.9:
                r_c = float(np.clip(best_r, 0.01, 0.995))
                vals.append(10.0 * math.log10(r_c / (1.0 - r_c)))
        out[name] = float(np.median(vals)) if vals else float("nan")

    # 2. 5-band HF Hilbert-envelope pitch-synchrony
    sos_lp = sig.butter(3, 1500.0 / (0.5 * sr), btype="low", output="sos")
    hf_bands = [
        ("hf_sync_2_4k", 2000.0, 4000.0),
        ("hf_sync_4_8k", 4000.0, 8000.0),
        ("hf_sync_8_12k", 8000.0, 12000.0),
        ("hf_sync_12_16k", 12000.0, 16000.0),
        ("hf_sync_16_20k", 16000.0, min(20000.0, 0.48 * sr)),
    ]
    for name, lo, hi in hf_bands:
        yb = _butter_bandpass(y64, sr, lo, hi, order=4)
        env = np.abs(sig.hilbert(yb))
        env = sig.sosfiltfilt(sos_lp, env)
        vals = []
        for k in range(n_frames):
            if vuv[k] < 0.5 or f0_hz[k] < 90.0 or f0_hz[k] > 500.0:
                continue
            seg = env[k * _HOP + off20 : k * _HOP + off20 + win20]
            if len(seg) < win20:
                continue
            seg = seg - np.mean(seg)
            if float(np.dot(seg, seg)) < 1e-12:
                continue
            lag0 = int(round(sr / float(f0_hz[k])))
            best_r = -1.0
            for mult in (0.96, 0.98, 1.0, 1.02, 1.04):
                lag = int(round(lag0 * mult))
                if lag <= 8 or lag >= win20 - 8:
                    continue
                a, b = seg[:-lag], seg[lag:]
                den = math.sqrt(float(np.dot(a, a) * np.dot(b, b)) + 1e-16)
                best_r = max(best_r, float(np.dot(a, b)) / den)
            if best_r > -0.9:
                vals.append(best_r)
        out[name] = float(np.median(vals)) if vals else float("nan")
    return out


def measure_spectral_balance_and_slew(
    y: np.ndarray, sr: int, vuv: np.ndarray
) -> dict[str, float]:
    """Voiced mid/air balance, unvoiced sibilant tilt (8-12k vs 4-8k), slew spikes, and dMel RMS."""
    y64 = np.asarray(y, dtype=np.float64)
    n_frames = min(len(vuv), 1 + max(0, len(y64) - _WIN) // _HOP)
    if n_frames < 6:
        return {
            "fric_tilt_8_12_vs_4_8_db": float("nan"),
            "voiced_mid_1_4k_db": float("nan"),
            "voiced_air_12_16k_db": float("nan"),
            "voiced_air_16_20k_db": float("nan"),
            "delta_mel_rms": float("nan"),
            "slew_p999": float("nan"),
            "slew_spikes_per_min": float("nan"),
        }

    frames = np.lib.stride_tricks.sliding_window_view(y64, _WIN)[::_HOP][:n_frames]
    spec = np.fft.rfft(frames * _HANN_1920[None, :], n=_FFT, axis=1)
    power = (spec.real ** 2 + spec.imag ** 2)
    freqs = np.fft.rfftfreq(_FFT, d=1.0 / sr)

    def _band_db(m: np.ndarray) -> np.ndarray:
        return 10.0 * np.log10(np.mean(power[:, m], axis=1) + 1e-14)

    e_lo = _band_db((freqs >= 100.0) & (freqs < 1000.0))
    e_mid = _band_db((freqs >= 1000.0) & (freqs < 4000.0))
    e_4_8 = _band_db((freqs >= 4000.0) & (freqs < 8000.0))
    e_8_12 = _band_db((freqs >= 8000.0) & (freqs < 12000.0))
    e_12_16 = _band_db((freqs >= 12000.0) & (freqs < 16000.0))
    e_16_20 = _band_db((freqs >= 16000.0) & (freqs < 20000.0))

    v_mask = (vuv[:n_frames] > 0.5) & (e_lo > float(np.percentile(e_lo, 35)))
    uv_mask = (vuv[:n_frames] < 0.2) & (e_4_8 > float(np.percentile(e_4_8, 70)))

    # dMel RMS on active speech frames
    fb = _FBANK_128 if _FBANK_128.shape[0] == power.shape[1] else _FBANK_128.T
    mel = np.log(np.maximum(power.astype(np.float32) @ fb, LOG_FLOOR))
    rms_f = np.sqrt(np.mean(frames ** 2, axis=1) + 1e-14)
    act = rms_f >= (float(np.percentile(rms_f, 90)) * 0.08)
    dmel = np.diff(mel, axis=0)
    act_pair = act[:-1] & act[1:]
    dmel_rms = float(np.sqrt(np.mean(dmel[act_pair] ** 2))) if np.any(act_pair) else float("nan")

    # Slew rate |x[n] - x[n-1]|
    dx = np.abs(np.diff(y64))
    dur_min = max(len(y64) / float(sr) / 60.0, 1e-4)

    return {
        "fric_tilt_8_12_vs_4_8_db": float(np.median(e_8_12[uv_mask] - e_4_8[uv_mask])) if np.sum(uv_mask) >= 3 else float("nan"),
        "voiced_mid_1_4k_db": float(np.median(e_mid[v_mask] - e_lo[v_mask])) if np.sum(v_mask) >= 3 else float("nan"),
        "voiced_air_12_16k_db": float(np.median(e_12_16[v_mask] - e_lo[v_mask])) if np.sum(v_mask) >= 3 else float("nan"),
        "voiced_air_16_20k_db": float(np.median(e_16_20[v_mask] - e_lo[v_mask])) if np.sum(v_mask) >= 3 else float("nan"),
        "delta_mel_rms": dmel_rms,
        "slew_p999": float(np.percentile(dx, 99.9)) if len(dx) else float("nan"),
        "slew_spikes_per_min": float(np.sum(dx > 0.35) / dur_min),
    }


def measure_plosive_rise_and_preecho(y: np.ndarray, sr: int) -> dict[str, float]:
    """Strict plosive 10-90% rise time (ms) and pre-burst [-25, -6] ms energy (dB re peak)."""
    y_bp = _butter_bandpass(np.asarray(y, dtype=np.float64), sr, 300.0, min(16000.0, 0.45 * sr), order=4)
    w = max(4, int(round(0.001 * sr)))  # 1 ms window
    h = max(2, int(round(0.00025 * sr)))  # 0.25 ms hop (4 kHz envelope rate)
    n_f = 1 + max(0, len(y_bp) - w) // h
    if n_f < 200:
        return {"plosive_rise_ms_med": float("nan"), "plosive_preecho_db": float("nan"), "plosive_count": 0}
    env = np.sqrt(np.mean(np.lib.stride_tricks.sliding_window_view(y_bp, w)[::h][:n_f] ** 2, axis=1) + 1e-14)
    ref = float(np.percentile(env, 95))
    if ref < 1e-5:
        return {"plosive_rise_ms_med": float("nan"), "plosive_preecho_db": float("nan"), "plosive_count": 0}

    # Find sharp burst peaks preceded by a low closure (>= 20 ms quiet before burst)
    step_ms = 1000.0 * h / float(sr)  # 0.25 ms
    f_6ms = int(round(6.0 / step_ms))
    f_25ms = int(round(25.0 / step_ms))
    f_45ms = int(round(45.0 / step_ms))
    f_15ms = int(round(15.0 / step_ms))

    rises: list[float] = []
    preechos: list[float] = []
    i = f_45ms
    while i < n_f - f_15ms:
        # Local peak above 12% of ref
        if env[i] >= 0.12 * ref and env[i] == np.max(env[i - 8 : i + 9]):
            closure_rms = float(np.median(env[i - f_45ms : i - f_25ms]))
            if closure_rms < 0.04 * env[i]:
                # Measure 10% -> 90% rise time scanning backwards up to 20 ms
                t90 = i
                while t90 > i - f_25ms and env[t90] > 0.90 * env[i]:
                    t90 -= 1
                t10 = t90
                while t10 > i - f_25ms and env[t10] > 0.10 * env[i]:
                    t10 -= 1
                rise_ms = max(step_ms, (t90 - t10) * step_ms)
                pre_rms = float(np.sqrt(np.mean(env[i - f_25ms : i - f_6ms] ** 2) + 1e-16))
                preecho_db = 20.0 * math.log10((pre_rms + 1e-12) / (env[i] + 1e-12))
                rises.append(rise_ms)
                preechos.append(preecho_db)
                i += int(round(60.0 / step_ms))  # refractory 60 ms
                continue
        i += 1
    return {
        "plosive_rise_ms_med": float(np.median(rises)) if rises else float("nan"),
        "plosive_preecho_db": float(np.median(preechos)) if preechos else float("nan"),
        "plosive_count": len(rises),
    }


def measure_pause_grid_coherence_and_breaths(y: np.ndarray, sr: int) -> dict[str, float]:
    """Pause sample-grid coherence at P in {240, 480, 960, 1920}, pause-floor SD, and breath rate."""
    y64 = np.asarray(y, dtype=np.float64)
    hop = _HOP
    n_f = len(y64) // hop
    if n_f < 20:
        return {
            "pause_grid_coh_240_db": 0.0,
            "pause_grid_coh_480_db": 0.0,
            "pause_grid_coh_1920_db": 0.0,
            "pause_floor_dbfs": float("nan"),
            "pause_floor_sd_db": float("nan"),
            "breaths_per_min": 0.0,
        }
    frames = y64[: n_f * hop].reshape(n_f, hop)
    rms = np.sqrt(np.mean(frames ** 2, axis=1) + 1e-14)
    ref = float(np.percentile(rms, 90))
    quiet = rms < max(ref * 0.045, 1e-4)
    runs = _contiguous_runs(quiet, min_len=12)  # >= 120 ms

    # Pause floor levels & inter-pause SD
    p_levels: list[float] = []
    grid_vals: dict[int, list[float]] = {240: [], 480: [], 1920: []}
    for a, b in runs:
        seg = y64[(a + 2) * hop : (b - 2) * hop]
        if len(seg) < 2048:
            continue
        seg = seg - np.mean(seg)
        s_rms = math.sqrt(float(np.mean(seg ** 2)) + 1e-16)
        p_levels.append(20.0 * math.log10(max(s_rms, 1e-7)))
        if s_rms < 1e-6:
            for P in grid_vals:
                grid_vals[P].append(0.0)
            continue
        for P in (240, 480, 1920):
            m = len(seg) // P
            if m < 3:
                continue
            mat = seg[: m * P].reshape(m, P)
            # Excess coherent energy vs incoherent 1/m scaling
            coh_e = float(np.mean(np.mean(mat, axis=0) ** 2))
            tot_e = float(np.mean(mat ** 2)) + 1e-16
            ratio = (coh_e * m) / tot_e
            grid_vals[P].append(max(0.0, 10.0 * math.log10(max(ratio, 1.0))))

    # Audible studio breaths inside pauses >= 180 ms (1-6 kHz aspiration rise above quiet floor)
    y_asp = _butter_bandpass(y64, sr, 1000.0, 6000.0, order=4)
    asp_rms = np.sqrt(np.mean(y_asp[: n_f * hop].reshape(n_f, hop) ** 2, axis=1) + 1e-14)
    asp_floor = float(np.percentile(asp_rms, 8)) + 1e-7
    breath_runs = _contiguous_runs(rms < max(ref * 0.08, 2e-4), min_len=18)
    n_breaths = 0
    for a, b in breath_runs:
        if a == 0 or b == n_f:
            continue
        sub = asp_rms[a + 2 : b - 2]
        if len(sub) < 8:
            continue
        pk = float(np.percentile(sub, 85))
        if pk > asp_floor * 3.5 and pk < ref * 0.25:
            n_breaths += 1
    dur_min = max(len(y64) / float(sr) / 60.0, 1e-4)

    return {
        "pause_grid_coh_240_db": float(np.median(grid_vals[240])) if grid_vals[240] else 0.0,
        "pause_grid_coh_480_db": float(np.median(grid_vals[480])) if grid_vals[480] else 0.0,
        "pause_grid_coh_1920_db": float(np.median(grid_vals[1920])) if grid_vals[1920] else 0.0,
        "pause_floor_dbfs": float(np.median(p_levels)) if p_levels else float("nan"),
        "pause_floor_sd_db": float(np.std(p_levels)) if len(p_levels) >= 2 else float("nan"),
        "breaths_per_min": float(n_breaths / dur_min),
    }


def measure_syllabic_mod_and_lpc(
    y: np.ndarray, sr: int, vuv: np.ndarray
) -> dict[str, float]:
    """Syllabic modulation peak (Hz) and 16 kHz LPC formant bandwidths F1/F2/F3 (Hz)."""
    y64 = np.asarray(y, dtype=np.float64)
    # 1. Syllabic modulation peak (0.5 - 10 Hz) on 100 Hz speech envelope
    y_sp = _butter_bandpass(y64, sr, 200.0, 4000.0, order=3)
    n_f = len(y_sp) // _HOP
    mod_peak = float("nan")
    if n_f >= 120:
        env = np.sqrt(np.mean(y_sp[: n_f * _HOP].reshape(n_f, _HOP) ** 2, axis=1) + 1e-12)
        env = np.log(env + 1e-5)
        env = env - np.mean(env)
        nfft_m = max(512, 1 << int(math.ceil(math.log2(len(env)))))
        spec_m = np.abs(np.fft.rfft(env * np.hanning(len(env)), n=nfft_m)) ** 2
        freqs_m = np.fft.rfftfreq(nfft_m, d=0.010)
        band = (freqs_m >= 1.5) & (freqs_m <= 8.5)
        if np.any(band):
            # Centroid of top modulation band for stable estimate on short clips
            sub_f = freqs_m[band]
            sub_p = spec_m[band]
            mod_peak = float(sub_f[int(np.argmax(sub_p))])

    # 2. 16 kHz LPC formant bandwidths (Levinson-Durbin order 18 on voiced frames)
    y16 = soxr.resample(y64.astype(np.float32), sr, 16_000, quality="HQ").astype(np.float64)
    y16_pe = np.append(y16[0], y16[1:] - 0.97 * y16[:-1])
    hop16 = 160
    win16 = 400  # 25 ms
    n16 = min(len(vuv), 1 + max(0, len(y16_pe) - win16) // hop16)
    h16 = np.hamming(win16)
    order = 18
    bw1, bw2, bw3 = [], [], []
    step_k = max(1, n16 // 120)
    for k in range(0, n16, step_k):
        if vuv[k] < 0.5:
            continue
        seg = y16_pe[k * hop16 : k * hop16 + win16] * h16
        if float(np.dot(seg, seg)) < 1e-8:
            continue
        # Autocorrelation + Levinson-Durbin
        r = np.correlate(seg, seg, mode="full")[win16 - 1 : win16 + order]
        if r[0] < 1e-10:
            continue
        a = np.zeros(order + 1, dtype=np.float64)
        a[0] = 1.0
        err = r[0]
        ok = True
        for m in range(1, order + 1):
            acc = r[m] + float(np.dot(a[1:m], r[m - 1 : 0 : -1]))
            if abs(err) < 1e-12:
                ok = False
                break
            km = -acc / err
            a_new = a.copy()
            for j in range(1, m):
                a_new[j] = a[j] + km * a[m - j]
            a_new[m] = km
            a = a_new
            err *= (1.0 - km * km)
            if err <= 1e-12:
                ok = False
                break
        if not ok:
            continue
        roots = np.roots(a)
        roots = roots[np.imag(roots) > 0.0]
        if len(roots) < 3:
            continue
        ang = np.arctan2(np.imag(roots), np.real(roots))
        f_hz = ang * (16_000.0 / (2.0 * math.pi))
        bw_hz = -0.5 * (16_000.0 / (2.0 * math.pi)) * np.log(np.clip(np.abs(roots), 1e-6, 0.9999))
        valid = (f_hz >= 200.0) & (f_hz <= 4200.0) & (bw_hz >= 10.0) & (bw_hz <= 600.0)
        fv, bv = f_hz[valid], bw_hz[valid]
        if len(fv) < 3:
            continue
        ord_i = np.argsort(fv)
        bw1.append(float(bv[ord_i[0]]))
        bw2.append(float(bv[ord_i[1]]))
        bw3.append(float(bv[ord_i[2]]))

    return {
        "syllabic_mod_peak_hz": mod_peak,
        "lpc_f1_bw_hz": float(np.median(bw1)) if bw1 else float("nan"),
        "lpc_f2_bw_hz": float(np.median(bw2)) if bw2 else float("nan"),
        "lpc_f3_bw_hz": float(np.median(bw3)) if bw3 else float("nan"),
    }


def measure_prosody_and_micro_pert(
    y: np.ndarray, sr: int, f0_hz: np.ndarray, vuv: np.ndarray
) -> dict[str, float]:
    """F0 distribution, octave jumps, falling ramp fraction, and cycle jitter/shimmer."""
    voiced = (vuv > 0.5) & (f0_hz >= F0_MIN_HZ) & (f0_hz <= F0_MAX_HZ)
    vf0 = f0_hz[voiced]
    if len(vf0) < 5:
        return {
            "f0_med_hz": float("nan"),
            "f0_iqr_st": float("nan"),
            "f0_p90_p10_st": float("nan"),
            "octave_jumps": 0,
            "falling_ramp_frac": float("nan"),
            "jitter_pct": float("nan"),
            "shimmer_db": float("nan"),
        }
    st = 12.0 * np.log2(vf0 / 200.0)
    iqr = float(np.percentile(st, 75) - np.percentile(st, 25))
    p90_10 = float(np.percentile(st, 90) - np.percentile(st, 10))
    # Count frame-to-frame octave jumps on adjacent voiced frames
    jumps = 0
    for k in range(len(f0_hz) - 1):
        if voiced[k] and voiced[k + 1]:
            if abs(math.log2(f0_hz[k + 1] / f0_hz[k])) > 0.85:
                jumps += 1
    ramp = measure_falling_ramp_fraction(f0_hz, vuv, hop_s=0.010)

    # Local F0 jitter (%) and voiced frame-to-frame shimmer (dB)
    runs = _contiguous_runs(voiced, min_len=6)
    jits: list[float] = []
    shims: list[float] = []
    y64 = np.asarray(y, dtype=np.float64)
    n_f = len(y64) // _HOP
    rms = np.sqrt(np.mean(y64[: n_f * _HOP].reshape(n_f, _HOP) ** 2, axis=1) + 1e-14)
    for a, b in runs:
        t0 = 1.0 / f0_hz[a:b]
        if len(t0) >= 4:
            # RAP-like 3-point relative average perturbation (removes slow intonation slope!)
            mid = 0.5 * (t0[:-2] + t0[2:])
            jits.append(float(np.mean(np.abs(t0[1:-1] - mid)) / (np.mean(t0) + 1e-9) * 100.0))
        if b <= len(rms) and (b - a) >= 4:
            r_seg = rms[a:b]
            r_mid = 0.5 * (r_seg[:-2] + r_seg[2:])
            sh = float(np.mean(np.abs(20.0 * np.log10((r_seg[1:-1] + 1e-9) / (r_mid + 1e-9)))))
            shims.append(sh)

    return {
        "f0_med_hz": float(np.median(vf0)),
        "f0_iqr_st": iqr,
        "f0_p90_p10_st": p90_10,
        "octave_jumps": int(jumps),
        "falling_ramp_frac": float(ramp["falling_ramp_frac"]),
        "jitter_pct": float(np.median(jits)) if jits else float("nan"),
        "shimmer_db": float(np.median(shims)) if shims else float("nan"),
    }


def analyze_utterance_v4(y: np.ndarray, sr: int = _SR) -> dict[str, float]:
    """Compute all HSI-v4 forensic waveform metrics on a single 48 kHz clip."""
    y64 = np.asarray(y, dtype=np.float64)
    if y64.ndim > 1:
        y64 = y64.mean(axis=1)
    f0_hz, vuv = extract_f0_vuv_48k(y64, sr)
    m: dict[str, float] = {}
    m.update(measure_glottal_phase_and_crest(y64, sr, f0_hz, vuv))
    m.update(measure_subband_hnr_and_hf_sync(y64, sr, f0_hz, vuv))
    m.update(measure_spectral_balance_and_slew(y64, sr, vuv))
    m.update(measure_plosive_rise_and_preecho(y64, sr))
    m.update(measure_pause_grid_coherence_and_breaths(y64, sr))
    m.update(measure_syllabic_mod_and_lpc(y64, sr, vuv))
    m.update(measure_prosody_and_micro_pert(y64, sr, f0_hz, vuv))
    m["pause_comb_50hz_ac"] = float(measure_50hz_pause_comb(y64, sr))
    m["hop_coherence_100hz_db"] = float(measure_100hz_hop_coherence_db(y64, sr, vuv))
    m["unvoiced_harm_leak_db"] = float(measure_unvoiced_harm_leak_db(y64, sr, vuv))
    pcv = measure_pause_cv(y64, sr)
    m["pause_cv"] = float(pcv["pause_cv"])
    return m


def compute_split_half_dhnd(
    ref_samples: dict[str, np.ndarray],
    cand_samples: dict[str, np.ndarray],
    n_splits: int = 20,
    seed: int = 20260401,
) -> dict[str, Any]:
    """Split-Half Dead-Zone Human-Normalised Distance (dHND) with Minkowski p=3 pooling."""
    rng = np.random.default_rng(seed)
    per_metric: dict[str, dict[str, float]] = {}
    psis: list[float] = []
    for key, r_arr in ref_samples.items():
        if key not in cand_samples:
            continue
        r = r_arr[np.isfinite(r_arr)]
        c = cand_samples[key][np.isfinite(cand_samples[key])]
        if len(r) < 10 or len(c) < 3:
            continue
        # Estimate human-to-human split-half W1 scale s_H
        s_hs = []
        half = len(r) // 2
        for _ in range(n_splits):
            perm = rng.permutation(len(r))
            s_hs.append(float(wasserstein_distance(r[perm[:half]], r[perm[half : 2 * half]])))
        s_h = max(float(np.median(s_hs)), 1e-6)
        w1 = float(wasserstein_distance(r, c))
        d_norm = w1 / s_h
        # Dead-zone transform: strictly 0 inside human-to-human variance (d <= 1.0)
        excess = max(0.0, d_norm - 1.0)
        # Huber(delta=2.0)
        psi = 0.5 * (excess ** 2) / 2.0 if excess <= 2.0 else (excess - 1.0)
        per_metric[key] = {
            "w1": w1,
            "s_h": s_h,
            "d_norm": d_norm,
            "psi": psi,
            "ref_med": float(np.median(r)),
            "cand_med": float(np.median(c)),
        }
        psis.append(psi)
    if not psis:
        return {"dhnd_p3": float("nan"), "dhnd_mean": float("nan"), "metrics": per_metric}
    arr = np.asarray(psis, dtype=np.float64)
    return {
        "dhnd_p3": float(np.mean(arr ** 3) ** (1.0 / 3.0)),
        "dhnd_mean": float(np.mean(arr)),
        "metrics": per_metric,
    }
