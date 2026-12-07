#!/usr/bin/env python3
"""Comprehensive XSR v2.0.0 Speech Quality Diagnostic & Gate Harness.

Measures every objective acoustic defect from tips/quality/v2/*.md:
  F1 (Signal Hygiene):   RMS < 30 Hz & < 50 Hz (dBFS), pause floor RMS, start/end edge thump,
                         peak infrasonic wander frequency (Hz).
  F2 (Loudness):         ITU-R BS.1770-4 integrated LUFS, 4x oversampled True Peak (dBTP).
  F4 (Upper Harmonics):  Pitch-lag per-band periodicity (0-1, 1-2, 2-3, 3-4, 4-6 kHz),
                         Harmonic-to-interharmonic ratio (dB per band),
                         worst hop-harmonic prominence (100/200/300 Hz & native hop).
  F5 (Bandwidth):        95%/99% spectral roll-off (Hz), 8-12 kHz & 12-20 kHz active band power.
  F6 (Formants/Plosive): H1-A3 spectral tilt (dB), cepstral formant prominence (dB),
                         4-8 kHz pitch-synchronous amplitude modulation correlation,
                         plosive 10->90% rise time (ms).
  F7 (Prosody):          F0 mean / SD / semitone IQR, voiced ratio, pause fraction.

Usage:
  python3 scripts/audit_speech_quality.py file1.wav [file2.wav ...] --json out.json
  python3 scripts/audit_speech_quality.py --dir /path/to/wavs --json out.json
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import scipy.signal as sig
import soundfile as sf


def _db(x: float, floor: float = 1e-12) -> float:
    return float(20.0 * math.log10(max(float(x), floor)))


def _pdb(x: float, floor: float = 1e-24) -> float:
    return float(10.0 * math.log10(max(float(x), floor)))


def k_weighting_filter(y: np.ndarray, sr: int) -> np.ndarray:
    """ITU-R BS.1770-4 K-weighting (pre-filter high-shelf + RLB high-pass)."""
    # Exact bilinear transform from BS.1770-4 analog prototypes for arbitrary sample rate.
    # Stage 1: +4 dB high-shelf at ~1681.97 Hz
    f0 = 1681.974450955533
    G = 3.999843853973347
    Q = 0.7071752369554196
    K = math.tan(math.pi * f0 / sr)
    Vh = 10.0 ** (G / 20.0)
    Vb = Vh ** 0.4996667741545416
    a0 = 1.0 + K / Q + K * K
    b0 = (Vh + Vb * K / Q + K * K) / a0
    b1 = 2.0 * (K * K - Vh) / a0
    b2 = (Vh - Vb * K / Q + K * K) / a0
    a1 = 2.0 * (K * K - 1.0) / a0
    a2 = (1.0 - K / Q + K * K) / a0
    y1 = sig.lfilter([b0, b1, b2], [1.0, a1, a2], y)

    # Stage 2: RLB high-pass at ~38.14 Hz
    f0_hp = 38.13547087602444
    Q_hp = 0.5003270373238773
    K2 = math.tan(math.pi * f0_hp / sr)
    a0_2 = 1.0 + K2 / Q_hp + K2 * K2
    b_hp = [1.0 / a0_2, -2.0 / a0_2, 1.0 / a0_2]
    a_hp = [1.0, 2.0 * (K2 * K2 - 1.0) / a0_2, (1.0 - K2 / Q_hp + K2 * K2) / a0_2]
    return sig.lfilter(b_hp, a_hp, y1)


def integrated_lufs(y: np.ndarray, sr: int) -> float:
    """ITU-R BS.1770-4 gated integrated loudness (mono)."""
    yk = k_weighting_filter(y.astype(np.float64), sr)
    block = int(round(0.400 * sr))
    step = int(round(0.100 * sr))
    if len(yk) < block:
        ms = float(np.mean(yk * yk))
        return float(-0.691 + 10.0 * math.log10(max(ms, 1e-12)))
    n_blk = 1 + (len(yk) - block) // step
    z = np.empty(n_blk, dtype=np.float64)
    for i in range(n_blk):
        seg = yk[i * step : i * step + block]
        z[i] = float(np.mean(seg * seg))
    l_blk = -0.691 + 10.0 * np.log10(np.maximum(z, 1e-12))
    # Absolute gate: -70 LUFS
    m_abs = l_blk > -70.0
    if not np.any(m_abs):
        return -70.0
    z_abs = float(np.mean(z[m_abs]))
    gamma_r = -0.691 + 10.0 * math.log10(max(z_abs, 1e-12)) - 10.0
    m_rel = m_abs & (l_blk > gamma_r)
    z_final = float(np.mean(z[m_rel])) if np.any(m_rel) else z_abs
    return float(-0.691 + 10.0 * math.log10(max(z_final, 1e-12)))


def true_peak_dbtp(y: np.ndarray) -> float:
    """4x polyphase oversampled true peak in dBTP."""
    if len(y) == 0:
        return -120.0
    up = sig.resample_poly(y.astype(np.float64), 4, 1)
    return _db(float(np.max(np.abs(up))))


def band_rms_dbfs(y: np.ndarray, sr: int, lo_hz: float | None, hi_hz: float | None) -> float:
    nyq = 0.5 * sr
    y64 = y.astype(np.float64)
    if lo_hz is None and hi_hz is not None:
        if hi_hz >= nyq:
            return _db(math.sqrt(float(np.mean(y64 * y64))))
        sos = sig.butter(4, hi_hz / nyq, btype="low", output="sos")
    elif lo_hz is not None and hi_hz is None:
        if lo_hz >= nyq:
            return -120.0
        sos = sig.butter(4, lo_hz / nyq, btype="high", output="sos")
    else:
        assert lo_hz is not None and hi_hz is not None
        if lo_hz >= nyq:
            return -120.0
        hi_c = min(hi_hz, nyq * 0.995)
        if hi_c <= lo_hz:
            return -120.0
        sos = sig.butter(4, [lo_hz / nyq, hi_c / nyq], btype="band", output="sos")
    yf = sig.sosfiltfilt(sos, y64) if len(y64) > 32 else sig.sosfilt(sos, y64)
    return _db(math.sqrt(float(np.mean(yf * yf))))


def analyze_wav(y: np.ndarray, sr: int) -> dict[str, float]:
    """Run the complete F1-F7 acoustic quality suite on a mono float waveform."""
    y = np.asarray(y, dtype=np.float64)
    if y.ndim > 1:
        y = y.mean(axis=1)
    n = len(y)
    if n < int(0.1 * sr):
        return {"error": 1.0, "duration_s": n / float(sr)}

    dur_s = n / float(sr)
    out: dict[str, float] = {
        "sr": float(sr),
        "duration_s": round(dur_s, 4),
    }

    # --- F2: Loudness & True Peak ---
    out["lufs"] = round(integrated_lufs(y, sr), 2)
    out["true_peak_dbtp"] = round(true_peak_dbtp(y), 2)
    out["rms_dbfs"] = round(_db(math.sqrt(float(np.mean(y * y)))), 2)
    out["dc_offset"] = round(float(np.mean(y)), 6)

    # --- F1: Infrasonic Wander, Pause Floor, Edge Thumps ---
    out["sub30_dbfs"] = round(band_rms_dbfs(y, sr, None, 30.0), 2)
    out["sub50_dbfs"] = round(band_rms_dbfs(y, sr, None, 50.0), 2)

    edge_n = max(1, int(0.010 * sr))
    out["start_10ms_dbfs"] = round(_db(math.sqrt(float(np.mean(y[:edge_n] ** 2)))), 2)
    out["end_10ms_dbfs"] = round(_db(math.sqrt(float(np.mean(y[-edge_n:] ** 2)))), 2)

    # Frame-level RMS (20 ms win, 10 ms hop) for pause floor & active speech mask
    w20 = int(0.020 * sr)
    h10 = int(0.010 * sr)
    nf = max(1, 1 + (n - w20) // h10)
    frm_rms = np.array(
        [math.sqrt(float(np.mean(y[i * h10 : i * h10 + w20] ** 2))) for i in range(nf)],
        dtype=np.float64,
    )
    frm_db = 20.0 * np.log10(np.maximum(frm_rms, 1e-12))
    speech_ref = float(np.percentile(frm_db, 85))
    quiet_mask = frm_db < (speech_ref - 25.0)
    out["pause_frac"] = round(float(np.mean(quiet_mask)), 4)
    if np.any(quiet_mask):
        out["pause_floor_dbfs"] = round(float(np.median(frm_db[quiet_mask])), 2)
    else:
        out["pause_floor_dbfs"] = round(float(np.percentile(frm_db, 5)), 2)

    # Peak infrasonic frequency in 5..40 Hz
    nfft_lf = 1 << max(12, int(math.ceil(math.log2(min(n, sr * 4)))))
    psd_f, psd_p = sig.welch(y, fs=sr, nperseg=min(n, nfft_lf))
    lf_m = (psd_f >= 5.0) & (psd_f <= 40.0)
    if np.any(lf_m):
        idx_lf = int(np.argmax(psd_p[lf_m]))
        out["infrasonic_peak_hz"] = round(float(psd_f[lf_m][idx_lf]), 2)
    else:
        out["infrasonic_peak_hz"] = 0.0

    # --- F0 & Voicing (10 ms grid, Harvest + StoneMask fallback DIO) ---
    import pyworld as pw
    f0, t_pw = pw.dio(y, sr, f0_floor=65.0, f0_ceil=550.0, frame_period=10.0)
    f0 = pw.stonemask(y, f0, t_pw, sr)
    voiced = f0 > 0.0
    out["voiced_frac"] = round(float(np.mean(voiced)), 4)
    if np.sum(voiced) >= 5:
        vf0 = f0[voiced]
        out["f0_mean_hz"] = round(float(np.mean(vf0)), 2)
        out["f0_sd_hz"] = round(float(np.std(vf0)), 2)
        st = 12.0 * np.log2(vf0 / np.median(vf0))
        out["f0_iqr_st"] = round(float(np.percentile(st, 75) - np.percentile(st, 25)), 2)
    else:
        out["f0_mean_hz"] = 0.0
        out["f0_sd_hz"] = 0.0
        out["f0_iqr_st"] = 0.0

    # --- F4: Pitch-Lag Per-Band Periodicity & Harmonic-to-Interharmonic Ratio ---
    bands = [
        ("0_1k", 80.0, 1000.0),
        ("1_2k", 1000.0, 2000.0),
        ("2_3k", 2000.0, 3000.0),
        ("3_4k", 3000.0, 4000.0),
        ("4_6k", 4000.0, 6000.0),
    ]
    nyq = 0.5 * sr
    # Bandpass signals once
    bp_sigs: dict[str, np.ndarray] = {}
    for bname, lo, hi in bands:
        if hi < nyq * 0.98:
            sos = sig.butter(4, [lo / nyq, hi / nyq], btype="band", output="sos")
            bp_sigs[bname] = sig.sosfiltfilt(sos, y)

    # Evaluate on steady voiced frames (30 ms window centered on frame)
    w30 = int(0.030 * sr)
    half_w = w30 // 2
    per_vals: dict[str, list[float]] = {b[0]: [] for b in bands}
    hir_vals: dict[str, list[float]] = {b[0]: [] for b in bands}
    h1_a3_list: list[float] = []
    h1_h2_list: list[float] = []
    formant_contrast_list: list[float] = []
    hf_env_sync_list: list[float] = []

    # High-band (4-8 kHz) envelope for pitch-synchronous modulation check
    if 8000.0 < nyq * 0.98:
        sos_hf = sig.butter(4, [4000.0 / nyq, 8000.0 / nyq], btype="band", output="sos")
        y_hf_env = np.abs(sig.hilbert(sig.sosfiltfilt(sos_hf, y)))
    else:
        y_hf_env = None

    nfft_harm = 4096 if sr <= 24000 else 8192
    freqs_h = np.fft.rfftfreq(nfft_harm, d=1.0 / sr)
    win_h = np.hanning(w30)

    v_indices = np.flatnonzero(voiced)
    # Sample up to 120 voiced frames evenly for fast accurate analysis
    if len(v_indices) > 120:
        v_indices = v_indices[np.linspace(0, len(v_indices) - 1, 120, dtype=int)]

    for fi in v_indices:
        c = int(round(fi * 0.010 * sr))
        if c - half_w < 0 or c + half_w >= n:
            continue
        f0_i = float(f0[fi])
        lag = int(round(sr / f0_i))
        if lag < 8 or lag >= w30 - 8:
            continue
        # Require strong local energy (skip voicing edges)
        seg = y[c - half_w : c - half_w + w30]
        if _db(math.sqrt(float(np.mean(seg * seg)))) < speech_ref - 15.0:
            continue

        # 1) Pitch-lag normalized autocorrelation per frequency band (peak within ±2 samples of lag)
        for bname, yb in bp_sigs.items():
            s_b = yb[c - half_w : c - half_w + w30]
            best_r = -1.0
            for dl in (-2, -1, 0, 1, 2):
                L = lag + dl
                if 4 <= L < w30 - 4:
                    a = s_b[:-L]
                    b = s_b[L:]
                    denom = math.sqrt(float(np.dot(a, a) * np.dot(b, b))) + 1e-18
                    r = float(np.dot(a, b)) / denom
                    if r > best_r:
                        best_r = r
            if best_r > -0.9:
                per_vals[bname].append(best_r)

        # 2) High-band (4-8 kHz) envelope pitch-synchrony
        if y_hf_env is not None:
            eh = y_hf_env[c - half_w : c - half_w + w30]
            eh = eh - np.mean(eh)
            best_er = -1.0
            for dl in (-2, -1, 0, 1, 2):
                L = lag + dl
                if 4 <= L < w30 - 4:
                    a = eh[:-L]
                    b = eh[L:]
                    denom = math.sqrt(float(np.dot(a, a) * np.dot(b, b))) + 1e-18
                    r = float(np.dot(a, b)) / denom
                    if r > best_er:
                        best_er = r
            if best_er > -0.9:
                hf_env_sync_list.append(best_er)

        # 3) Narrowband spectrum for Harmonic-to-Interharmonic ratio, H1-A3, Formant Contrast
        spec = np.abs(np.fft.rfft(seg * win_h, n=nfft_harm)) ** 2
        spec_db = 10.0 * np.log10(np.maximum(spec, 1e-24))

        # Harmonic vs interharmonic (midway between k*f0 and (k+1)*f0)
        for bname, lo, hi in bands:
            if hi >= nyq * 0.98:
                continue
            k_lo = max(1, int(math.ceil(lo / f0_i)))
            k_hi = int(math.floor(hi / f0_i))
            ratios = []
            for k in range(k_lo, k_hi + 1):
                fk = k * f0_i
                fm = (k + 0.5) * f0_i
                if fm >= hi:
                    continue
                # Peak within ±0.15*f0 around harmonic, median in interharmonic ±0.15*f0
                bw = max(15.0, 0.15 * f0_i)
                mh = (freqs_h >= fk - bw) & (freqs_h <= fk + bw)
                mi = (freqs_h >= fm - bw) & (freqs_h <= fm + bw)
                if np.any(mh) and np.any(mi):
                    ratios.append(float(np.max(spec_db[mh]) - np.median(spec_db[mi])))
            if ratios:
                hir_vals[bname].append(float(np.median(ratios)))

        # H1-A3: peak near F0 vs peak in F3 band (2200-3400 Hz)
        m_h1 = (freqs_h >= f0_i * 0.8) & (freqs_h <= f0_i * 1.25)
        m_h2 = (freqs_h >= f0_i * 1.75) & (freqs_h <= f0_i * 2.25)
        m_a3 = (freqs_h >= 2200.0) & (freqs_h <= 3400.0)
        if np.any(m_h1) and np.any(m_a3):
            h1_a3_list.append(float(np.max(spec_db[m_h1]) - np.max(spec_db[m_a3])))
        if np.any(m_h1) and np.any(m_h2):
            h1_h2_list.append(float(np.max(spec_db[m_h1]) - np.max(spec_db[m_h2])))

        # Cepstral vocal-tract formant prominence (max - min of liftered log-spec in 300..3800 Hz)
        m_vt = (freqs_h >= 300.0) & (freqs_h <= 3800.0)
        if np.sum(m_vt) > 16:
            # Smooth log-spectrum with ~250 Hz median/gaussian envelope to isolate formants from harmonics
            df_bin = sr / float(nfft_harm)
            win_smooth = max(5, int(round(260.0 / df_bin)) | 1)
            env_db = sig.medfilt(spec_db, kernel_size=win_smooth)
            vt = env_db[m_vt]
            formant_contrast_list.append(float(np.percentile(vt, 95) - np.percentile(vt, 15)))

    for bname, _, _ in bands:
        out[f"periodicity_{bname}"] = round(float(np.median(per_vals[bname])), 3) if per_vals[bname] else 0.0
        out[f"hir_db_{bname}"] = round(float(np.median(hir_vals[bname])), 2) if hir_vals[bname] else 0.0

    out["h1_a3_db"] = round(float(np.median(h1_a3_list)), 2) if h1_a3_list else 0.0
    out["h1_h2_db"] = round(float(np.median(h1_h2_list)), 2) if h1_h2_list else 0.0
    out["formant_contrast_db"] = round(float(np.median(formant_contrast_list)), 2) if formant_contrast_list else 0.0
    out["hf_4_8k_env_sync"] = round(float(np.median(hf_env_sync_list)), 3) if hf_env_sync_list else 0.0

    # --- Glottal Micro-Perturbation: Cycle-by-Cycle Local Jitter (%) & Shimmer (dB) ---
    jitter_vals: list[float] = []
    shimmer_vals: list[float] = []
    sos_gl = sig.butter(4, [70.0 / nyq, min(600.0, nyq * 0.9) / nyq], btype="band", output="sos")
    y_gl = sig.sosfiltfilt(sos_gl, y) if len(y) > 64 else y
    # Walk contiguous voiced segments >= 60 ms
    v_run_start = None
    for fi in range(len(voiced) + 1):
        is_v = fi < len(voiced) and bool(voiced[fi])
        if is_v and v_run_start is None:
            v_run_start = fi
        elif not is_v and v_run_start is not None:
            if fi - v_run_start >= 6:
                s0 = int(round((v_run_start + 1) * 0.010 * sr))
                s1 = min(n, int(round((fi - 1) * 0.010 * sr)))
                med_f0 = float(np.median(f0[v_run_start:fi]))
                exp_lag = max(16, int(round(sr / max(med_f0, 65.0))))
                if s1 - s0 > 4 * exp_lag:
                    seg_g = y_gl[s0:s1]
                    # Locate glottal cycle positive peaks separated by ~exp_lag
                    min_dist = max(8, int(round(0.75 * exp_lag)))
                    pks, _ = sig.find_peaks(seg_g, distance=min_dist, height=float(np.percentile(seg_g, 65)) * 0.3)
                    if len(pks) >= 5:
                        periods = np.diff(pks).astype(np.float64)
                        amps = np.maximum(seg_g[pks], 1e-8)
                        # Keep only valid single-cycle intervals within ±25% of expected period
                        ok_p = (periods >= 0.75 * exp_lag) & (periods <= 1.25 * exp_lag)
                        if np.sum(ok_p) >= 4:
                            pv = periods[ok_p]
                            if len(pv) >= 3:
                                jitter_vals.append(float(100.0 * np.mean(np.abs(np.diff(pv))) / np.mean(pv)))
                            # Pair amplitudes across valid consecutive cycles
                            ad = np.abs(20.0 * np.log10(amps[1:] / amps[:-1]))[ok_p]
                            if len(ad) >= 3:
                                shimmer_vals.append(float(np.mean(ad)))
            v_run_start = None
    out["jitter_local_pct"] = round(float(np.median(jitter_vals)), 3) if jitter_vals else 0.0
    out["shimmer_local_db"] = round(float(np.median(shimmer_vals)), 3) if shimmer_vals else 0.0

    # --- F4b: Hop-Rate Modulation Buzz (100/200/300 Hz & 93.75/187.5/281.25 Hz in high-band envelope) ---
    # Compute 2-6 kHz Hilbert envelope PSD and measure prominence at hop harmonics
    if 6000.0 < nyq * 0.98:
        sos_hb = sig.butter(4, [2000.0 / nyq, 6000.0 / nyq], btype="band", output="sos")
        env_hb = np.abs(sig.hilbert(sig.sosfiltfilt(sos_hb, y)))
        # Downsample envelope to 2000 Hz for sharp 0..1000 Hz modulation spectrum
        dec = max(1, sr // 2000)
        env_ds = env_hb[::dec] - np.mean(env_hb[::dec])
        fs_env = sr / float(dec)
        fe, pe = sig.welch(env_ds, fs=fs_env, nperseg=min(len(env_ds), 2048))
        pe_db = 10.0 * np.log10(np.maximum(pe, 1e-24))

        def line_prom(target_hz: float) -> float:
            pk = (fe >= target_hz - 3.0) & (fe <= target_hz + 3.0)
            bg = ((fe >= target_hz - 20.0) & (fe <= target_hz - 5.0)) | (
                (fe >= target_hz + 5.0) & (fe <= target_hz + 20.0)
            )
            if np.any(pk) and np.any(bg):
                return float(np.max(pe_db[pk]) - np.median(pe_db[bg]))
            return 0.0

        hop100 = [line_prom(100.0), line_prom(200.0), line_prom(300.0)]
        hop93 = [line_prom(93.75), line_prom(187.5), line_prom(281.25)]
        out["hop_max_100hz_db"] = round(max(hop100), 2)
        out["hop_max_93hz_db"] = round(max(hop93), 2)
    else:
        out["hop_max_100hz_db"] = 0.0
        out["hop_max_93hz_db"] = 0.0

    # --- F6b: Plosive 10->90% Rise Time (ms) ---
    # Find sharp burst onsets in 1.5-8 kHz following brief low-energy closure
    hi_p = min(8000.0, nyq * 0.95)
    sos_pl = sig.butter(4, [1500.0 / nyq, hi_p / nyq], btype="band", output="sos")
    y_pl = sig.sosfiltfilt(sos_pl, y)
    # 0.5 ms RMS envelope
    w_sm = max(3, int(round(0.0005 * sr)))
    env_pl = np.sqrt(np.convolve(y_pl * y_pl, np.ones(w_sm) / w_sm, mode="same") + 1e-18)
    thr_hi = float(np.percentile(env_pl, 95)) * 0.35
    thr_lo = thr_hi * 0.12
    rise_times_ms: list[float] = []
    # Scan for upward crossings past thr_hi preceded by quiet closure
    step_scan = max(1, int(0.001 * sr))
    i = int(0.030 * sr)
    win_pre = int(0.025 * sr)
    win_post = int(0.015 * sr)
    while i < n - win_post:
        if env_pl[i] >= thr_hi and np.min(env_pl[i - win_pre : i]) <= thr_lo:
            pk_idx = i + int(np.argmax(env_pl[i : i + win_post]))
            pk_val = float(env_pl[pk_idx])
            v90 = 0.90 * pk_val
            v10 = 0.10 * pk_val
            # Walk backward from peak
            j90 = pk_idx
            while j90 > i - win_pre and env_pl[j90] > v90:
                j90 -= 1
            j10 = j90
            while j10 > i - win_pre and env_pl[j10] > v10:
                j10 -= 1
            rt_ms = 1000.0 * (j90 - j10) / float(sr)
            if 0.2 <= rt_ms <= 25.0:
                rise_times_ms.append(rt_ms)
            i = pk_idx + int(0.050 * sr)
        else:
            i += step_scan
    out["plosive_rise_ms_med"] = round(float(np.median(rise_times_ms)), 2) if rise_times_ms else 0.0
    out["plosive_count"] = float(len(rise_times_ms))

    # --- F5: Bandwidth & Spectral Roll-off (Active Speech) ---
    # Only measure PSD on active speech frames
    active_samples = []
    for fi in range(nf):
        if frm_db[fi] >= speech_ref - 20.0:
            active_samples.append(y[fi * h10 : fi * h10 + h10])
    ya = np.concatenate(active_samples) if active_samples else y
    f_bw, p_bw = sig.welch(ya, fs=sr, nperseg=min(len(ya), 2048))
    # Exclude < 80 Hz from roll-off calculation
    m_sp = f_bw >= 80.0
    f_sp, p_sp = f_bw[m_sp], p_bw[m_sp]
    csum = np.cumsum(p_sp)
    tot_p = float(csum[-1]) + 1e-24
    out["rolloff95_hz"] = round(float(f_sp[np.searchsorted(csum, 0.95 * tot_p)]), 1)
    out["rolloff99_hz"] = round(float(f_sp[np.searchsorted(csum, 0.99 * tot_p)]), 1)
    out["band_8_12k_dbfs"] = round(band_rms_dbfs(ya, sr, 8000.0, 12000.0), 2)
    out["band_12_20k_dbfs"] = round(band_rms_dbfs(ya, sr, 12000.0, 20000.0), 2) if sr >= 32000 else -120.0

    # --- Active-Speech Crest Factor (Natural Micro-Dynamics) ---
    ya_rms = math.sqrt(float(np.mean(ya * ya))) + 1e-12
    ya_pk = float(np.percentile(np.abs(ya), 99.9)) + 1e-12
    out["crest_factor_db"] = round(float(20.0 * math.log10(ya_pk / ya_rms)), 2)

    # --- Coarticulation Dynamics (Delta & Delta-Delta Log-Mel RMS on 10 ms Grid) ---
    nfft_c = 2048 if sr >= 32000 else 1024
    win_c = int(round(0.025 * sr))
    hop_c = h10
    _, _, Zc = sig.stft(y, fs=sr, nperseg=min(win_c, n), noverlap=max(0, min(win_c, n) - hop_c), nfft=nfft_c)
    P_c = (np.abs(Zc) ** 2) + 1e-12  # (F, T)
    f_c = np.fft.rfftfreq(nfft_c, d=1.0 / sr)
    # 64-band mel projection (80 Hz .. min(12 kHz, nyq))
    mel_lo = 2595.0 * math.log10(1.0 + 80.0 / 700.0)
    mel_hi = 2595.0 * math.log10(1.0 + min(12000.0, nyq * 0.98) / 700.0)
    m_pts = np.linspace(mel_lo, mel_hi, 66)
    hz_pts = 700.0 * (10.0 ** (m_pts / 2595.0) - 1.0)
    fb = np.zeros((64, len(f_c)), dtype=np.float64)
    for m_i in range(64):
        fl, fc_m, fr = hz_pts[m_i], hz_pts[m_i + 1], hz_pts[m_i + 2]
        up = (f_c - fl) / max(fc_m - fl, 1e-6)
        dn = (fr - f_c) / max(fr - fc_m, 1e-6)
        fb[m_i] = np.maximum(0.0, np.minimum(up, dn))
    mel_e = np.log(np.maximum(fb @ P_c, 1e-12))  # (64, T)
    T_c = mel_e.shape[1]
    act_c = np.zeros(T_c, dtype=bool)
    n_align = min(T_c, len(frm_db))
    act_c[:n_align] = frm_db[:n_align] >= (speech_ref - 20.0)
    if np.sum(act_c) >= 6:
        d1 = np.diff(mel_e, n=1, axis=1)
        d2 = np.diff(mel_e, n=2, axis=1)
        m1 = act_c[:-1] & act_c[1:]
        m2 = act_c[:-2] & act_c[1:-1] & act_c[2:]
        out["delta_mel_rms"] = round(float(np.sqrt(np.mean(d1[:, m1] ** 2))), 4) if np.any(m1) else 0.0
        out["delta2_mel_rms"] = round(float(np.sqrt(np.mean(d2[:, m2] ** 2))), 4) if np.any(m2) else 0.0
    else:
        out["delta_mel_rms"] = 0.0
        out["delta2_mel_rms"] = 0.0

    # --- Sibilant / Fricative Spectral Centroid (2-16 kHz on Unvoiced High-Freq Frames) ---
    m_sib = (f_c >= 2000.0) & (f_c <= min(16000.0, nyq * 0.98))
    m_lo_f = (f_c >= 80.0) & (f_c < 2000.0)
    sib_cents: list[float] = []
    n_vf = min(T_c, len(voiced), len(frm_db))
    for ti in range(n_vf):
        if (not voiced[ti]) and frm_db[ti] >= (speech_ref - 28.0):
            e_hi = float(np.sum(P_c[m_sib, ti]))
            e_lo = float(np.sum(P_c[m_lo_f, ti]))
            if e_hi > e_lo and e_hi > 1e-10:
                sib_cents.append(float(np.sum(f_c[m_sib] * P_c[m_sib, ti]) / e_hi))
    out["sibilant_centroid_hz"] = round(float(np.median(sib_cents)), 1) if sib_cents else 0.0

    # --- Stress-Timed Speech Rhythm Variance (Normalized Pairwise Variability Index, nPVI) ---
    if len(frm_rms) >= 25:
        # Smooth 100 Hz frame RMS envelope to syllable modulation band (~12 Hz)
        k_syl = np.hanning(9)
        k_syl /= np.sum(k_syl)
        syl_env = np.convolve(frm_rms, k_syl, mode="same")
        p90_e = float(np.percentile(syl_env, 90))
        syl_pks, _ = sig.find_peaks(syl_env, distance=9, prominence=max(1e-6, 0.12 * p90_e))
        if len(syl_pks) >= 4:
            ioi = np.diff(syl_pks).astype(np.float64)
            ioi = ioi[ioi <= 80.0]  # exclude long sentence breaks > 800 ms
            if len(ioi) >= 3:
                npvi = 100.0 * np.mean(np.abs(np.diff(ioi)) / (0.5 * (ioi[:-1] + ioi[1:]) + 1e-9))
                out["rhythm_pvi"] = round(float(npvi), 2)
            else:
                out["rhythm_pvi"] = 0.0
        else:
            out["rhythm_pvi"] = 0.0
    else:
        out["rhythm_pvi"] = 0.0

    return out


def aggregate(rows: list[dict[str, float]]) -> dict[str, float]:
    keys = [k for k in rows[0].keys() if k not in ("file", "uid", "error")]
    summary = {"n_files": float(len(rows))}
    for k in keys:
        vals = [float(r[k]) for r in rows if k in r and isinstance(r[k], (int, float)) and math.isfinite(r[k])]
        if vals:
            summary[k] = round(float(np.median(vals)), 3)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="XSR v2.0.0 Speech Quality Diagnostic Harness")
    ap.add_argument("files", nargs="*", help="WAV/FLAC files to audit")
    ap.add_argument("--dir", type=str, default=None, help="Directory of WAV/FLAC files")
    ap.add_argument("--max-files", type=int, default=100)
    ap.add_argument("--json", type=str, default=None, help="Save JSON report")
    args = ap.parse_args()

    paths: list[str] = list(args.files)
    if args.dir:
        for ext in ("*.wav", "*.flac"):
            paths.extend(sorted(glob.glob(os.path.join(args.dir, ext))))
    paths = paths[: args.max_files]
    if not paths:
        print("No audio files provided.", file=sys.stderr)
        sys.exit(1)

    rows = []
    for p in paths:
        y, sr = sf.read(p, dtype="float64")
        m = analyze_wav(y, sr)
        m["file"] = os.path.basename(p)
        rows.append(m)

    summary = aggregate(rows)
    print(json.dumps({"summary": summary, "sample_rows": rows[:5]}, indent=2))
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        with open(args.json, "w") as f:
            json.dump({"summary": summary, "rows": rows}, f, indent=2)


if __name__ == "__main__":
    main()
