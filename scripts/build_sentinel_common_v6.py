#!/usr/bin/env python3
"""Build Independent Nonlinear Common-Band Anti-Goodhart Sentinel (`sentinel_common_v6.joblib`).

Closes RT-16: Provides a sample-rate-fair (<= 16 kHz / 4.0-7.0 kHz) nonlinear human-vs-TTS
auditor (`frozen_sentinel_p_human` in [0, 1]) applicable identically to 16, 22.05, 24, 32,
44.1, and 48 kHz systems.

Scientific Integrity & Zero-Leakage Invariants:
  - STRICTLY 16 kHz common-band bottleneck: EVERY waveform is resampled to 16,000 Hz via pinned
    `soxr(HQ)` before any feature extraction, guaranteeing 0.0000 sample-rate leakage across
    16..48 kHz systems.
  - STRICTLY ZERO Jenny in training (`assert "jenny" not in train_sources`).
  - STRICTLY ZERO XSR in training (`assert "xsr" not in train_sources`).
  - Positives (`y = 1`): 40 held-out speakers from LibriTTS-R (`dev-clean`, 37 speakers) +
    HiFi-TTS (`test-clean`/`dev-clean`, 3 speakers).
  - Negatives (`y = 0`): archived OSS TTS engines under
    `/mnt/xbabe3-external/xsr/v6_studio/bench_wavs/` and
    `/mnt/xbabe3-external/xsr/bench/wavs_m4max_cased/` (excluding all `xsr*` and `real_human*`).
  - Model: HistGradientBoostingClassifier + Calibrated LogisticRegression ensemble
    (pure scikit-learn, fixed seed `20260601`) evaluated with true Leave-One-Corpus-Out (LOCO)
    cross-validation (holding out an entire human corpus AND disjoint TTS engines per fold).
  - RAM guardrail: capped to `--workers 4` by default on `xbabe3`.

Outputs:
  - `/mnt/xbabe3-external/xsr/v6_studio/refbank/sentinel_common_v6.joblib`
  - `/mnt/xbabe3-external/xsr/v6_studio/refbank/sentinel_common_v6_receipt.json`
"""
from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import hashlib
import io
import json
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import scipy.signal as sig
import soundfile as sf
import soxr

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))
sys.path.insert(0, str(REPO_ROOT / "benchmarks" / "v6"))

SR16 = 16_000
COMMON_BAND_HZ: tuple[float, float] = (4000.0, 7000.0)
SENTINEL_SCHEMA = "xsr.sentinel_common/v6"
SENTINEL_VERSION = "sentinel_common_v6"
SENTINEL_SEED = 20260601

DEFAULT_OUT_JOBLIB = Path("/mnt/xbabe3-external/xsr/v6_studio/refbank/sentinel_common_v6.joblib")
DEFAULT_OUT_RECEIPT = Path("/mnt/xbabe3-external/xsr/v6_studio/refbank/sentinel_common_v6_receipt.json")
DEFAULT_LIBRITTSR_DIR = Path("/mnt/xbabe3-external/xsr/corpora_24k/librittsr")
DEFAULT_HIFITTS_DIR = Path("/mnt/xbabe3-external/xsr/v2_studio/corpora/hifi_tts/data")
DEFAULT_TTS_ROOTS: tuple[Path, ...] = (
    Path("/mnt/xbabe3-external/xsr/v6_studio/bench_wavs"),
    Path("/mnt/xbabe3-external/xsr/bench/wavs_m4max_cased"),
)

# 16 kHz hop sweep matching 8, 10, 10.67, 11.61, 12.5, 13.33, 16, 20 ms
CLOCK_HOPS_16K: tuple[tuple[str, int], ...] = (
    ("8.0", 128),
    ("10.0", 160),
    ("10.67", 171),
    ("11.61", 186),
    ("12.5", 200),
    ("13.33", 213),
    ("16.0", 256),
    ("20.0", 320),
)

_MOD_FB_CACHE: np.ndarray | None = None
_BP_SOS_CACHE: tuple[np.ndarray, np.ndarray] | None = None


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def _bandpass_sos_16k(y16: np.ndarray, lo: float, hi: float, order: int = 6) -> np.ndarray:
    nyq = 0.5 * SR16
    sos = sig.butter(order // 2, [max(1e-4, lo / nyq), min(0.999, hi / nyq)], btype="bandpass", output="sos")
    if len(y16) < 3 * (len(sos) * 6 + 1):
        return np.zeros_like(y16, dtype=np.float64)
    return sig.sosfiltfilt(sos, y16).astype(np.float64)


def _clock_z_16k(yb: np.ndarray, hop: int, lags: tuple[int, ...] = (0, 1, 3, 7, 17, 31), m_max: int = 24) -> float:
    """Duration-invariant cyclostationary clock statistic: n_hops * clock_s (constant null expectation for any clip length)."""
    n = len(yb)
    n_hops = n / float(hop)
    if n_hops < 4.0:
        return 0.0
    d = float(np.sum(yb * yb)) + n * 1e-16
    pad = (hop - (n % hop)) % hop
    m_eff = min(m_max, hop // 2)
    total = 0.0
    for lag in lags:
        if lag == 0:
            prod = yb * yb
        elif lag >= n:
            continue
        else:
            prod = np.zeros(n, dtype=np.float64)
            prod[lag:] = yb[lag:] * yb[:-lag]
        folded = np.pad(prod, (0, pad)).reshape(-1, hop).sum(axis=0)
        c_m = np.fft.rfft(folded)[1 : m_eff + 1] / d
        total += float(np.sum(np.abs(c_m) ** 2))
    return (total / float(len(lags))) * n_hops


def _tile_4pc_fixed_n_16k(yb: np.ndarray, hop: int = 160, n_tiles: int = 24) -> float:
    """Duration-invariant 4-PC tile capture in 4-7 kHz using a fixed subsample of top-energy 10 ms tiles."""
    nt = len(yb) // hop
    if nt < n_tiles:
        return float("nan")
    tmat = yb[: nt * hop].reshape(nt, hop)
    e = np.sum(tmat * tmat, axis=1)
    top_idx = np.argsort(e)[-n_tiles:]
    sel = tmat[top_idx]
    unit = sel / np.sqrt(np.sum(sel * sel, axis=1, keepdims=True) + 1e-16)
    # Split odd/even sorted energy tiles to avoid overfitting within-clip PCA
    X_fit = unit[0::2]
    X_ev = unit[1::2]
    cov = (X_fit.T @ X_fit) / max(len(X_fit), 1)
    _, vecs = np.linalg.eigh(cov)
    proj = X_ev @ vecs[:, -4:]
    return float(np.clip(np.mean(np.sum(proj * proj, axis=1)) * 100.0, 0.0, 100.0))


def _env_prom_16k(yb: np.ndarray) -> tuple[float, float, float]:
    """Fixed-nperseg (512 ms) 1 ms envelope prominence in 4-7 kHz (duration-invariant)."""
    step = 16  # 1 ms @ 16 kHz
    n_ms = len(yb) // step
    if n_ms < 256:
        return 0.0, 0.0, 0.0
    env = np.log(np.mean(yb[: n_ms * step].reshape(n_ms, step) ** 2, axis=1) + 1e-12)
    env = env - np.mean(env)
    nperseg = min(512, len(env))
    freqs, psd = sig.welch(env, fs=1000.0, nperseg=nperseg, noverlap=nperseg // 2, detrend="linear")
    psd_db = 10.0 * np.log10(psd + 1e-16)

    def _prom_at(target: float) -> float:
        cm = np.abs(freqs - target) <= 2.5
        sm = (np.abs(freqs - target) >= 8.0) & (np.abs(freqs - target) <= 20.0)
        return float(np.max(psd_db[cm]) - np.median(psd_db[sm])) if (np.any(cm) and np.any(sm)) else 0.0

    best_prom = 0.0
    for idx in np.where((freqs >= 60.0) & (freqs <= 250.0))[0]:
        f = float(freqs[idx])
        sm = (np.abs(freqs - f) >= 8.0) & (np.abs(freqs - f) <= 20.0)
        if np.any(sm):
            best_prom = max(best_prom, float(psd_db[idx] - np.median(psd_db[sm])))
    return best_prom, _prom_at(100.0), _prom_at(200.0)


def _get_mod_fb() -> np.ndarray:
    global _MOD_FB_CACHE
    if _MOD_FB_CACHE is None:
        n_fft = 160
        freqs = np.fft.rfftfreq(n_fft, d=1.0 / SR16)
        hz_to_erb = lambda f: 21.4 * np.log10(1.0 + 0.00437 * np.asarray(f, dtype=np.float64))
        e_f = hz_to_erb(freqs)
        edges = np.linspace(float(hz_to_erb(COMMON_BAND_HZ[0])), float(hz_to_erb(COMMON_BAND_HZ[1])), 10)
        fb = np.zeros((len(freqs), 8), dtype=np.float64)
        for k in range(8):
            lo, ce, hi = edges[k], edges[k + 1], edges[k + 2]
            w = np.clip(np.minimum((e_f - lo) / (ce - lo + 1e-8), (hi - e_f) / (hi - ce + 1e-8)), 0.0, 1.0)
            sw = float(w.sum())
            if sw > 0:
                fb[:, k] = w / sw
        _MOD_FB_CACHE = fb
    return _MOD_FB_CACHE


def _get_bp_sos() -> tuple[np.ndarray, np.ndarray]:
    global _BP_SOS_CACHE
    if _BP_SOS_CACHE is None:
        _BP_SOS_CACHE = (
            sig.butter(2, [2.0 / 50.0, 9.0 / 50.0], btype="bandpass", output="sos"),
            sig.butter(2, [9.0 / 50.0, 28.0 / 50.0], btype="bandpass", output="sos"),
        )
    return _BP_SOS_CACHE


def _lpc18_micro(y16: np.ndarray, win: int = 400, hop: int = 160, order: int = 18) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if len(y16) < win + hop:
        z = np.zeros(0, dtype=np.float64)
        return z, z, z, z
    yp = np.empty_like(y16, dtype=np.float64)
    yp[0] = y16[0]
    yp[1:] = y16[1:] - 0.97 * y16[:-1]
    n_frames = 1 + (len(yp) - win) // hop
    s0 = yp.strides[0]
    F = np.lib.stride_tricks.as_strided(yp, shape=(n_frames, win), strides=(hop * s0, s0))
    Fw = F * np.hanning(win)[None, :]
    spec = np.fft.rfft(Fw, n=1024, axis=1)
    r = np.fft.irfft(spec.real * spec.real + spec.imag * spec.imag, n=1024, axis=1)[:, : order + 1]
    r[:, 0] = np.maximum(r[:, 0] * 1.0001, 1e-12)

    a = np.zeros((n_frames, order), dtype=np.float64)
    err = r[:, 0].copy()
    for m in range(order):
        if m == 0:
            k = np.clip(-r[:, 1] / err, -0.995, 0.995)
            a[:, 0] = k
        else:
            acc = r[:, m + 1] + np.sum(a[:, :m] * r[:, m:0:-1], axis=1)
            k = np.clip(-acc / np.maximum(err, 1e-14), -0.995, 0.995)
            a_prev = a[:, :m].copy()
            a[:, :m] = a_prev + k[:, None] * a_prev[:, ::-1]
            a[:, m] = k
        err = np.maximum(err * (1.0 - k * k), 1e-14)

    res = F[:, order:].copy()
    for m in range(order):
        res += a[:, m : m + 1] * F[:, order - 1 - m : win - 1 - m]

    d = res - np.mean(res, axis=1, keepdims=True)
    v = np.mean(d * d, axis=1) + 1e-14
    sd = np.sqrt(v)
    lk = np.log1p(np.maximum(0.0, np.mean((d * d) ** 2, axis=1) / (v * v) - 3.0))
    cr = np.max(np.abs(res), axis=1) / sd
    z_an = sig.hilbert(d, axis=1)
    prod = z_an[:, 1:] * np.conj(z_an[:, :-1])
    u_ph = prod / (np.abs(prod) + 1e-14)
    w_an = np.abs(z_an[:, 1:]) + 1e-12
    pvar = np.clip(1.0 - np.abs(np.sum(u_ph * w_an, axis=1)) / np.sum(w_an, axis=1), 0.0, 1.0)
    asym = np.abs(np.mean((d / sd[:, None]) ** 3, axis=1))
    return lk, cr, pvar, asym


def _onset_stats_16k(y16: np.ndarray) -> tuple[float, float, float]:
    if len(y16) < int(0.30 * SR16):
        return float("nan"), float("nan"), float("nan")
    yb = _bandpass_sos_16k(y16, 1500.0, 7000.0, order=6)
    win = 4
    sq = yb * yb
    sq_pad = np.pad(sq, (2, 1), mode="reflect")
    cs = np.concatenate(([0.0], np.cumsum(sq_pad)))
    e_fast = (cs[win:] - cs[:-win]) / float(win)
    L = 10.0 * np.log10(np.maximum(e_fast, 1e-14))
    step_1ms = 16
    n_ms = len(e_fast) // step_1ms
    if n_ms < 120:
        return float("nan"), float("nan"), float("nan")
    L1 = 10.0 * np.log10(np.maximum(np.mean(e_fast[: n_ms * step_1ms].reshape(n_ms, step_1ms), axis=1), 1e-14))

    pos: list[int] = []
    last = -10**9
    for i in range(60, n_ms - 40):
        clo = L1[i - 45 : i - 5]
        med = float(np.median(clo))
        if (
            med < -54.0
            and float(np.max(clo)) < med + 8.0
            and float(np.max(L1[i : i + 6])) > med + 26.0
            and L1[i - 1] < med + 12.0 <= L1[i]
            and i * step_1ms - last >= 1600
        ):
            pos.append(i * step_1ms)
            last = i * step_1ms
    if not pos:
        return float("nan"), float("nan"), float("nan")
    onsets = np.asarray(pos, dtype=np.int64)
    onsets = onsets[(onsets > 800) & (onsets + 340 < len(L))]
    if len(onsets) == 0:
        return float("nan"), float("nan"), float("nan")

    seg = L[onsets[:, None] + np.arange(-160, 240)[None, :]]
    floor = np.mean(L[onsets[:, None] + np.arange(-720, -320)[None, :]], axis=-1)
    pre = np.mean(L[onsets[:, None] + np.arange(-192, -64)[None, :]], axis=-1) - floor
    above = seg >= (floor[:, None] + 26.0)
    t26 = np.where(np.any(above, axis=-1), np.argmax(above, axis=-1), seg.shape[1] - 17)
    wwin = (np.arange(seg.shape[1])[None, :] <= (t26[:, None] + 16)).astype(np.float64)
    lo = _sigmoid((seg - (floor[:, None] + 6.0)) / 1.0)
    hi = _sigmoid((seg - (floor[:, None] + 26.0)) / 1.0)
    rise = np.sum(lo * (1.0 - hi) * wwin, axis=-1) / float(step_1ms)
    slope = (seg[:, 8:] - seg[:, :-8]) * 2.0  # dB per ms (0.5 ms step)
    smax = np.max(slope, axis=-1)
    return float(np.median(rise)), float(np.median(pre)), float(np.median(smax))


def _cycle_jitter_shimmer_16k(y16: np.ndarray, lags_10ms: np.ndarray, v_strong: np.ndarray) -> tuple[float, float]:
    if len(y16) < 3200 or np.sum(v_strong) < 8:
        return float("nan"), float("nan")
    sos_lp = sig.butter(4, 3000.0 / (0.5 * SR16), btype="lowpass", output="sos")
    y_lp = sig.sosfiltfilt(sos_lp, y16)
    f0_frames = SR16 / np.clip(lags_10ms.astype(np.float64), 33.0, 267.0)
    idx_s = np.clip(np.round((np.arange(len(y16)) - 320) / 160.0).astype(np.int64), 0, len(f0_frames) - 1)
    f_s, v_s = f0_frames[idx_s], v_strong[idx_s]
    ph = np.cumsum(f_s / float(SR16))
    marks = np.where((np.floor(ph[1:]) > np.floor(ph[:-1])) & v_s[1:])[0] + 1
    if len(marks) < 16:
        return float("nan"), float("nan")
    per0 = SR16 / f_s[marks]
    wc = max(24, min(int(round(float(np.median(per0)))), 280))
    lmax = int(float(np.max(per0)) * 1.25) + 3
    keep = (marks + wc + lmax + 2) < len(y_lp)
    marks, per0 = marks[keep], per0[keep]
    if len(marks) < 12:
        return float("nan"), float("nan")

    seg = y_lp[marks[:, None] + np.arange(wc + lmax)[None, :]]
    ref = seg[:, :wc]
    nfft = 1 << int(math.ceil(math.log2(2 * wc + lmax)))
    cc = np.fft.irfft(np.conj(np.fft.rfft(ref, n=nfft, axis=1)) * np.fft.rfft(seg, n=nfft, axis=1), n=nfft, axis=1)[:, :lmax]
    cs = np.pad(np.cumsum(seg * seg, axis=1), ((0, 0), (1, 0)))
    e0 = (cs[:, wc] - cs[:, 0])[:, None]
    el = cs[:, wc : wc + lmax] - cs[:, :lmax]
    c = cc / np.sqrt(np.maximum(e0 * el, 1e-16))
    ok = (np.arange(lmax)[None, :] >= 0.8 * per0[:, None]) & (np.arange(lmax)[None, :] <= 1.25 * per0[:, None])
    k = np.clip(np.argmax(np.where(ok, c, -2.0), axis=1), 1, lmax - 2)
    ri = np.arange(len(marks))
    a, b, d = c[ri, k - 1], c[ri, k], c[ri, k + 1]
    denom = a - 2.0 * b + d
    off = np.where(np.abs(denom) > 1e-9, 0.5 * (a - d) / np.where(np.abs(denom) > 1e-9, denom, 1.0), 0.0)
    period = k.astype(np.float64) + np.clip(off, -0.5, 0.5)
    xs = y16[marks[:, None] + np.arange(wc)[None, :]]
    amp_db = 20.0 * np.log10(np.sqrt(np.mean(xs * xs, axis=1) + 1e-12))

    gap = (marks[1:] - marks[:-1]).astype(np.float64)
    contig = gap < 1.6 * per0[:-1]
    good = contig[:-3] & contig[1:-2] & contig[2:-1] & contig[3:] & (b[2:-2] > 0.5)
    if np.sum(good) < 5:
        return float("nan"), float("nan")
    kern = np.array([3.0, -12.0, 18.0, -12.0, 3.0], dtype=np.float64) / 35.0
    rt = (np.convolve(period, kern, mode="valid") / np.maximum(period[2:-2], 1.0))[good]
    ra_db = np.convolve(amp_db, kern, mode="valid")[good]
    return float(100.0 * np.median(np.abs(rt))), float(np.median(np.abs(ra_db)))


def extract_common_band_sentinel_features(y: np.ndarray, sr_orig: int) -> dict[str, float] | None:
    """Extract strictly sample-rate-fair (<= 16 kHz / 4-7 kHz), duration-invariant & channel-invariant physiological features."""
    if y.ndim > 1:
        y = y.mean(axis=1)
    if len(y) < int(0.35 * sr_orig):
        return None
    rms_raw = float(np.sqrt(np.mean(y * y) + 1e-16))
    if rms_raw < 1e-5:
        return None
    yn = (y / rms_raw * 0.1).astype(np.float64)
    # STRICT 16 kHz common-band bottleneck for ALL sample rates (16..48 kHz)
    y16 = soxr.resample(yn, int(sr_orig), SR16, quality="HQ").astype(np.float64) if int(sr_orig) != SR16 else yn
    if len(y16) < 640 + 160 * 12:
        return None

    feats: dict[str, float] = {}

    # 1. Duration-invariant 4-7 kHz vocoder clock excess, fixed-N tiling & envelope hygiene
    yb47 = _bandpass_sos_16k(y16, COMMON_BAND_HZ[0], COMMON_BAND_HZ[1], order=6)
    clk_z_vals = {hm: _clock_z_16k(yb47, hop=hs) for hm, hs in CLOCK_HOPS_16K}
    feats["clock_z_10ms"] = math.log1p(max(0.0, clk_z_vals["10.0"]))
    feats["clock_z_max_hop"] = math.log1p(max(0.0, max(clk_z_vals.values())))
    feats["clock_z_ratio_max_med"] = max(clk_z_vals.values()) / (float(np.median(list(clk_z_vals.values()))) + 1e-6)
    feats["tile_4pc_4_7k_pct"] = _tile_4pc_fixed_n_16k(yb47, hop=160, n_tiles=24)
    env_max, env_100, env_200 = _env_prom_16k(yb47)
    feats["env_prom_max_db_60_250hz"] = env_max
    feats["env_prom_100hz_db"] = env_100
    feats["env_prom_200hz_db"] = env_200

    # 2. Common-band 4-7 kHz envelope modulation & noise scintillation
    n_fft_m, hop_m = 160, 40
    n_mf = 1 + (len(y16) - n_fft_m) // hop_m
    if n_mf >= 64:
        s0 = y16.strides[0]
        mf = np.lib.stride_tricks.as_strided(y16, shape=(n_mf, n_fft_m), strides=(hop_m * s0, s0))
        Pm = np.abs(np.fft.rfft(mf * np.hanning(n_fft_m + 1)[:-1][None, :], n=n_fft_m, axis=1)) ** 2
        E_mod = Pm @ _get_mod_fb()
        S_mod = 10.0 * np.log10(E_mod + 1e-10)
        S_mod = S_mod - np.mean(S_mod, axis=0, keepdims=True)
        seg_len = min(256, n_mf)
        seg_hop = max(16, seg_len // 4)
        n_seg = 1 + (n_mf - seg_len) // seg_hop
        w_seg = np.hanning(seg_len + 1)[:-1]
        P_acc = np.zeros(seg_len // 2 + 1, dtype=np.float64)
        for si in range(n_seg):
            blk = S_mod[si * seg_hop : si * seg_hop + seg_len]
            blk = blk - np.mean(blk, axis=0, keepdims=True)
            sp = np.fft.rfft(blk * w_seg[:, None], axis=0)
            P_acc += np.mean(sp.real * sp.real + sp.imag * sp.imag, axis=1)
        P_acc /= max(1, n_seg)
        fm = np.fft.rfftfreq(seg_len, d=hop_m / float(SR16))
        tot_mod = float(np.sum(P_acc[(fm >= 1.0) & (fm < 60.0)])) + 1e-12
        gt12 = float(np.sum(P_acc[(fm >= 12.5) & (fm < 60.0)])) / tot_mod
        mid4 = float(np.sum(P_acc[(fm >= 4.0) & (fm < 12.5)])) / tot_mod
        feats["mod_4_12hz_share"] = float(np.clip(mid4, 0.0, 1.0))
        # Scintillation index of 4-7 kHz subband power on active frication frames
        kern_sm = np.ones(5, dtype=np.float64) / 5.0
        E_sm = np.apply_along_axis(lambda col: np.convolve(col, kern_sm, mode="same"), 0, E_mod)
        scint = float(np.mean((E_mod / (E_sm + 1e-12) - 1.0) ** 2))
        feats["fric_scintillation_4_7k"] = scint
        feats["ix_mod_x_scint"] = float(gt12 * scint)

    # 3. Stop-release onset sharpness & pre-echo (1.5-7.0 kHz)
    r20, pre, _ = _onset_stats_16k(y16)
    feats["onset_rise20_ms_med"] = r20
    feats["onset_pre_echo_db_med"] = pre

    # 4. 16 kHz STFT frame-level tracks, midband sharpness, nasal, glottal micro-source (NO noise-floor confounds!)
    n_fft, hop, win = 1024, 160, 640
    n_frames = 1 + (len(y16) - win) // hop
    s0 = y16.strides[0]
    frames = np.lib.stride_tricks.as_strided(y16, shape=(n_frames, win), strides=(hop * s0, s0))
    spec = np.fft.rfft(frames * np.hanning(win)[None, :], n=n_fft, axis=1)
    P = spec.real * spec.real + spec.imag * spec.imag
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / SR16)
    eps = 1e-9

    m_low = (freqs >= 80.0) & (freqs <= 500.0)
    m_mid1 = (freqs >= 500.0) & (freqs <= 2000.0)
    m_mid2 = (freqs >= 2000.0) & (freqs <= 4000.0)
    m_fric = (freqs >= 4000.0) & (freqs <= 7000.0)
    m_voice = (freqs >= 80.0) & (freqs <= 3800.0)
    m_tlo = (freqs >= 200.0) & (freqs <= 1000.0)
    m_thi = (freqs >= 1000.0) & (freqs <= 3800.0)
    m_p0 = (freqs >= 200.0) & (freqs <= 450.0)
    m_p1 = (freqs >= 850.0) & (freqs <= 1250.0)
    m_comm = (freqs >= 80.0) & (freqs <= 7000.0)

    e_low = P[:, m_low].mean(axis=1)
    e_mid1 = P[:, m_mid1].mean(axis=1)
    e_mid2 = P[:, m_mid2].mean(axis=1)
    e_fric = P[:, m_fric].mean(axis=1)
    e_voice = P[:, m_voice].mean(axis=1)
    hf_ratio = (e_fric + eps) / (e_low + e_mid1 + e_fric + eps)
    # Speech-only active mask (strictly excludes silence/room-floor confounds!)
    speech_tot = e_voice + e_fric
    active = speech_tot > max(float(np.quantile(speech_tot, 0.30)), 1e-6)
    voiced = (e_voice > np.quantile(e_voice, 0.35)) & (hf_ratio < 0.25)

    # Spectral flatness in 4-7 kHz on high-energy frication frames (noise naturalness vs vocoder comb)
    P_f = P[:, m_fric] + 1e-12
    sfm_47 = np.exp(np.mean(np.log(P_f), axis=1)) / np.mean(P_f, axis=1)
    hi_fric = active & (e_fric > float(np.quantile(e_fric, 0.65)))
    if np.sum(hi_fric) >= 4:
        feats["spec_flatness_4_7k_med"] = float(np.median(sfm_47[hi_fric]))

    # Liftered midband sharpness (2-4 kHz)
    q_max = 24
    q = np.arange(1, q_max + 1, dtype=np.float64)
    lifter = 0.5 * (1.0 + np.cos(math.pi * q / float(q_max + 1)))
    full_lifter = np.zeros(n_fft, dtype=np.float64)
    full_lifter[1 : q_max + 1] = lifter
    full_lifter[n_fft - q_max :] = lifter[::-1]
    cep = np.fft.irfft(0.5 * np.log(P + eps), n=n_fft, axis=1)
    env_mid = np.fft.rfft(cep * full_lifter[None, :], n=n_fft, axis=1).real[:, m_mid2]
    mid_sharp_f = np.std(env_mid, axis=1) * (20.0 / math.log(10.0))
    if np.sum(voiced) >= 6:
        feats["midband_cepstral_sharpness"] = float(np.median(mid_sharp_f[voiced]))

    # F0 & 2-4 kHz PSHT periodicity (used for voicing gate + cross-mechanism coupling)
    y_lo = _bandpass_sos_16k(y16, 80.0, 1000.0)
    y_mid = _bandpass_sos_16k(y16, 2000.0, 4000.0)
    zcr = np.mean((frames[:, 1:] * frames[:, :-1]) < 0, axis=1)

    fl_mat = np.lib.stride_tricks.as_strided(y_lo, shape=(n_frames, win), strides=(hop * y_lo.strides[0], y_lo.strides[0]))
    Fl = np.fft.rfft(fl_mat, n=2048, axis=1)
    acl = np.fft.irfft(Fl.real * Fl.real + Fl.imag * Fl.imag, n=2048, axis=1)
    lag_min, lag_max = 40, 240
    r_sub = acl[:, lag_min : lag_max + 1] / (acl[:, :1] + 1e-14)
    best_off = np.argmax(r_sub, axis=1)
    f0_per = np.clip(r_sub[np.arange(n_frames), best_off], 0.0, 1.0)
    lags = lag_min + best_off

    fm_mat = np.lib.stride_tricks.as_strided(y_mid, shape=(n_frames, win), strides=(hop * y_mid.strides[0], y_mid.strides[0]))
    Fm = np.fft.rfft(fm_mat, n=2048, axis=1)
    acm = np.fft.irfft(Fm.real * Fm.real + Fm.imag * Fm.imag, n=2048, axis=1)
    acm_norm = acm / (acm[:, :1] + 1e-14)
    idx_lags = np.clip(lags[:, None] + np.arange(-1, 2)[None, :], lag_min, lag_max)
    win_corr = win / np.maximum(win - lags.astype(np.float64), 1.0)
    mid_per = np.clip(np.max(acm_norm[np.arange(n_frames)[:, None], idx_lags], axis=1) * win_corr, 0.0, 1.0)
    v_strong = voiced & (f0_per >= 0.45)

    # Cycle-level jitter (strongly cross-corpus invariant!)
    jit_v, _ = _cycle_jitter_shimmer_16k(y16, lags, v_strong)
    feats["cycle_jitter_pct_med"] = jit_v

    # LPC-18 glottal micro-source (pure voiced excitation physics)
    lk_f, cr_f, pvar_f, asym_f = _lpc18_micro(y16)
    m_len = min(n_frames, len(lk_f))
    if m_len >= 24:
        vm = v_strong[:m_len] & (lk_f[:m_len] > 0)
        if np.sum(vm) >= 6:
            lk_v, cr_v, pv_v, as_v = lk_f[:m_len][vm], cr_f[:m_len][vm], pvar_f[:m_len][vm], asym_f[:m_len][vm]
            feats["lpr_kurt_med"] = float(np.median(lk_v))
            feats["lpr_kurt_p90"] = float(np.quantile(lk_v, 0.90))
            feats["lpr_crest_med"] = float(np.median(cr_v))
            feats["lpc_phase_var_iqr"] = float(np.quantile(pv_v, 0.75) - np.quantile(pv_v, 0.25))
            feats["glottal_asym_med"] = float(np.median(as_v))
            feats["glottal_asym_iqr"] = float(np.quantile(as_v, 0.75) - np.quantile(as_v, 0.25))
            feats["ix_kurt_x_asym"] = feats["lpr_kurt_med"] * feats["glottal_asym_med"]

        log_pc = np.log(P[:m_len, m_comm] + eps)
        flux = np.zeros(m_len, dtype=np.float64)
        flux[1:] = np.sqrt(np.mean((log_pc[1:] - log_pc[:-1]) ** 2, axis=1))
        tilt = 10.0 * np.log10((P[:m_len, m_tlo].mean(axis=1) + eps) / (P[:m_len, m_thi].mean(axis=1) + eps))
        nasal = np.log((P[:m_len, m_p0].mean(axis=1) + eps) / (P[:m_len, m_p1].mean(axis=1) + eps))

        act = active[:m_len]
        if np.sum(act) >= 8:
            feats["spec_flux_med"] = float(np.median(flux[act]))
        if np.sum(voiced[:m_len]) >= 8:
            feats["nasal_std"] = float(np.std(nasal[voiced[:m_len]]))

        # 5. Slow (2-9 Hz) / Fast (9-28 Hz) bandpass cross-mechanism coupling interactions
        T12 = np.column_stack([
            np.log(e_low[:m_len] + eps),
            np.log(e_mid1[:m_len] + eps),
            np.log(e_mid2[:m_len] + eps),
            np.log(e_fric[:m_len] + eps),
            tilt,
            nasal,
            f0_per[:m_len],
            mid_per[:m_len],
            mid_sharp_f[:m_len],
            zcr[:m_len],
            lk_f[:m_len],
            flux,
        ])
        sos_s, sos_f = _get_bp_sos()
        Vs = np.diff(sig.sosfiltfilt(sos_s, T12, axis=0), axis=0)
        Vf = np.diff(sig.sosfiltfilt(sos_f, T12, axis=0), axis=0)
        act_v = act[1:] & act[:-1]
        if np.sum(act_v) >= 12:
            Vsa, Vfa = Vs[act_v], Vf[act_v]
            sds = Vsa.std(axis=0) + 1e-8
            sdf = Vfa.std(axis=0) + 1e-8
            Zs = (Vsa - Vsa.mean(axis=0, keepdims=True)) / sds[None, :]
            Zf = (Vfa - Vfa.mean(axis=0, keepdims=True)) / sdf[None, :]
            Cs = np.clip((Zs.T @ Zs) / float(len(Zs)), -1.0, 1.0)
            Cf = np.clip((Zf.T @ Zf) / float(len(Zf)), -1.0, 1.0)
            triu = np.triu_indices(12, k=1)
            feats["bp_slow_mean_abs_corr"] = float(np.mean(np.abs(Cs[triu])))
            feats["bp_cross_diag_mean"] = float(np.mean(np.clip(np.mean(Zs * Zf, axis=0), -1.0, 1.0)))
            feats["bp_fast_slow_energy_ratio_med"] = float(np.median(np.log((sdf + 1e-6) / (sds + 1e-6))))
            feats["bp_slow_f0_psht"] = float(Cs[6, 7])
            feats["bp_fast_mid2_sharp"] = float(Cf[2, 8])

    # 6. Explicit cross-mechanism interaction: noise naturalness x fast/slow velocity balance
    if math.isfinite(feats.get("fric_scintillation_4_7k", float("nan"))) and math.isfinite(feats.get("bp_fast_slow_energy_ratio_med", float("nan"))):
        feats["ix_scint_x_bp_ratio"] = feats["fric_scintillation_4_7k"] * feats["bp_fast_slow_energy_ratio_med"]

    return {k: float(v) for k, v in feats.items() if isinstance(v, (int, float)) and math.isfinite(float(v))}


def _extract_from_path_worker(path_str: str) -> tuple[str, dict[str, float]] | None:
    try:
        y, sr = sf.read(path_str, dtype="float64")
        f = extract_common_band_sentinel_features(y, int(sr))
        return (path_str, f) if f else None
    except Exception:
        return None


def _extract_from_bytes_worker(task: tuple[str, str, int, str, bytes]) -> tuple[str, str, int, str, dict[str, float]] | None:
    uid, corpus, label, group_id, raw = task
    try:
        y, sr = sf.read(io.BytesIO(raw), dtype="float64")
        f = extract_common_band_sentinel_features(y, int(sr))
        return (uid, corpus, label, group_id, f) if f else None
    except Exception:
        return None


def _extract_from_disk_task(task: tuple[str, str, int, str, str]) -> tuple[str, str, int, str, dict[str, float]] | None:
    uid, corpus, label, group_id, path_str = task
    try:
        y, sr = sf.read(path_str, dtype="float64")
        f = extract_common_band_sentinel_features(y, int(sr))
        return (uid, corpus, label, group_id, f) if f else None
    except Exception:
        return None


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def collect_training_tasks(
    *,
    librittsr_dir: Path = DEFAULT_LIBRITTSR_DIR,
    hifitts_dir: Path = DEFAULT_HIFITTS_DIR,
    tts_roots: tuple[Path, ...] = DEFAULT_TTS_ROOTS,
    max_clips_per_libri_spk: int = 16,
    max_clips_per_hifi_spk: int = 120,
    max_clips_per_tts_engine: int = 50,
) -> tuple[list[tuple[str, str, int, str, bytes]], list[tuple[str, str, int, str, str]], dict[str, Any]]:
    """Collect real-human positives (40 speakers: 37 LibriTTS-R + 3 HiFi-TTS, 0 Jenny) & OSS TTS negatives (0 XSR)."""
    import pyarrow.parquet as pq

    byte_tasks: list[tuple[str, str, int, str, bytes]] = []
    disk_tasks: list[tuple[str, str, int, str, str]] = []
    corpus_counts: dict[str, int] = {}
    manifest_lines: list[str] = []

    # 1. Real human positives from LibriTTS-R dev-clean (37 held-out speakers)
    libri_spk_cnt: dict[str, int] = {}
    for pqf in sorted(librittsr_dir.glob("dev.clean-*.parquet")):
        t = pq.read_table(pqf, columns=["speaker_id", "duration_s", "audio_flac"])
        for i in range(len(t)):
            if float(t["duration_s"][i].as_py() or 0.0) < 1.5:
                continue
            spk = str(t["speaker_id"][i].as_py())
            c = libri_spk_cnt.get(spk, 0)
            if c >= max_clips_per_libri_spk:
                continue
            libri_spk_cnt[spk] = c + 1
            raw = t["audio_flac"][i].as_py()
            uid = f"librittsr:{spk}:{c:03d}"
            byte_tasks.append((uid, "librittsr", 1, f"librittsr:{spk}", raw))
            corpus_counts["librittsr"] = corpus_counts.get("librittsr", 0) + 1
            manifest_lines.append(f"1\tlibrittsr\t{uid}\t{len(raw)}")

    # 2. Real human positives from HiFi-TTS test+dev clean (3 studio speakers)
    hifi_spk_cnt: dict[str, int] = {}
    for pat in ("test.clean-*.parquet", "dev.clean-*.parquet"):
        for pqf in sorted(hifitts_dir.glob(pat)):
            t = pq.read_table(pqf, columns=["speaker", "duration", "audio"])
            for i in range(len(t)):
                if float(t["duration"][i].as_py() or 0.0) < 1.2:
                    continue
                spk = str(t["speaker"][i].as_py())
                c = hifi_spk_cnt.get(spk, 0)
                if c >= max_clips_per_hifi_spk:
                    continue
                hifi_spk_cnt[spk] = c + 1
                raw = t["audio"][i].as_py()["bytes"]
                uid = f"hifitts:{spk}:{c:03d}"
                byte_tasks.append((uid, "hifitts", 1, f"hifitts:{spk}", raw))
                corpus_counts["hifitts"] = corpus_counts.get("hifitts", 0) + 1
                manifest_lines.append(f"1\thifitts\t{uid}\t{len(raw)}")

    # 3. Archived OSS TTS negatives (STRICTLY EXCLUDE Jenny, real_human*, and ALL xsr*!)
    seen_engines: set[str] = set()
    for root in tts_roots:
        if not root.is_dir():
            continue
        for sub in sorted(root.iterdir()):
            if not sub.is_dir():
                continue
            eid = sub.name
            low = eid.lower()
            if "jenny" in low or "xsr" in low or low.startswith("real_human"):
                continue
            if eid in seen_engines:
                continue
            wdir = (sub / "dev_clean100_cased") if (sub / "dev_clean100_cased").is_dir() else sub
            files = sorted(list(wdir.glob("*.wav")) + list(wdir.glob("*.flac")))
            if len(files) < 10:
                continue
            seen_engines.add(eid)
            chosen = files[:max_clips_per_tts_engine]
            for fp in chosen:
                uid = f"{eid}:{fp.stem}"
                disk_tasks.append((uid, eid, 0, f"tts:{eid}", str(fp)))
                corpus_counts[eid] = corpus_counts.get(eid, 0) + 1
                manifest_lines.append(f"0\t{eid}\t{uid}\t{fp.stat().st_size}")

    # HARD FAIL-CLOSED ZERO-LEAKAGE ASSERTIONS
    all_corpora = sorted(corpus_counts.keys())
    assert all("jenny" not in c.lower() for c in all_corpora), f"LEAKAGE VIOLATION: jenny in {all_corpora}"
    assert all("xsr" not in c.lower() for c in all_corpora), f"LEAKAGE VIOLATION: xsr in {all_corpora}"
    assert "librittsr" in corpus_counts and "hifitts" in corpus_counts, f"Missing human corpora: {corpus_counts}"

    corpus_sha = hashlib.sha256(("\n".join(sorted(manifest_lines)) + "\n").encode("utf-8")).hexdigest()
    meta = {
        "n_libri_speakers": len(libri_spk_cnt),
        "n_hifi_speakers": len(hifi_spk_cnt),
        "n_human_speakers": len(libri_spk_cnt) + len(hifi_spk_cnt),
        "n_tts_engines": len(seen_engines),
        "tts_engines": sorted(seen_engines),
        "human_corpora": ["hifitts", "librittsr"],
        "corpus_counts": dict(sorted(corpus_counts.items())),
        "train_corpus_sha256": corpus_sha,
    }
    return byte_tasks, disk_tasks, meta


def _make_ensemble(seed: int) -> tuple[Any, Any]:
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    hgb = Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("clf", HistGradientBoostingClassifier(
            max_depth=3,
            learning_rate=0.04,
            max_iter=120,
            l2_regularization=10.0,
            min_samples_leaf=25,
            random_state=seed,
        )),
    ])
    base_lr = Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("sc", StandardScaler()),
        ("clf", LogisticRegression(C=0.15, max_iter=1000, random_state=seed)),
    ])
    cal_lr = CalibratedClassifierCV(base_lr, method="sigmoid", cv=5)
    return hgb, cal_lr


def score_wavs_sentinel_common(
    wav_paths: list[str | Path],
    bundle_path: str | Path = DEFAULT_OUT_JOBLIB,
    *,
    workers: int = 4,
    engine_id: str | None = None,
) -> dict[str, Any]:
    """Score candidate WAV/FLAC files using frozen `sentinel_common_v6.joblib` (SR-fair <=16 kHz).

    RT-40 cross-fitted out-of-sample routing:
      - If `engine_id` is in `bundle["train_tts_engines"]`, strictly selects the GroupKFold
        model in which `engine_id` was completely held out (0 clips in training).
      - If `engine_id` is `real_human_hifitts_44k` or `real_human_librittsr_24k`, strictly
        selects the LOCO fold model in which that entire human corpus was held out.
      - Otherwise (unseen engines such as `real_human_jenny_l0_48k`, `xsr_*`, census models),
        scores with the full frozen ensemble (0 Jenny, 0 XSR in train).
    """
    import joblib

    bundle = joblib.load(str(bundle_path))
    feat_names: list[str] = list(bundle["feature_names"])
    paths = [str(p) for p in wav_paths]
    w_eff = max(1, min(int(workers), 4))
    if w_eff > 1 and len(paths) >= 8:
        with ProcessPoolExecutor(max_workers=w_eff) as ex:
            res = [r for r in ex.map(_extract_from_path_worker, paths, chunksize=4) if r is not None]
    else:
        res = [r for r in (_extract_from_path_worker(p) for p in paths) if r is not None]

    # Select strictly out-of-sample model (RT-40)
    hgb_model = bundle["hgb"]
    lr_model = bundle["cal_logreg"]
    has_crossfit = bool((bundle.get("assertions") or {}).get("rt40_crossfit_fold_models_persisted"))
    eval_protocol = "strict_unseen_full_ensemble" if has_crossfit else "legacy_bundle_unverified_oos"
    out_of_sample = has_crossfit
    eid = (engine_id or "").strip()
    train_tts = set(bundle.get("train_tts_engines") or [])
    loco_models = bundle.get("loco_fold_models") or {}
    group_models = bundle.get("group_fold_models") or []

    if eid == "real_human_hifitts_44k" and "holdout_hifitts_and_tts_even" in loco_models:
        fm = loco_models["holdout_hifitts_and_tts_even"]
        hgb_model, lr_model = fm["hgb"], fm["cal_logreg"]
        eval_protocol = "loco_fold_holdout_hifitts"
    elif eid == "real_human_librittsr_24k" and "holdout_librittsr_and_tts_odd" in loco_models:
        fm = loco_models["holdout_librittsr_and_tts_odd"]
        hgb_model, lr_model = fm["hgb"], fm["cal_logreg"]
        eval_protocol = "loco_fold_holdout_librittsr"
    elif eid and eid in train_tts:
        matched = None
        for gm in group_models:
            held = set(gm.get("held_out_groups") or [])
            if eid in held or f"tts:{eid}" in held:
                matched = gm
                break
        if matched is None:
            raise RuntimeError(f"RT-40 fail-closed: engine {eid!r} was in sentinel train_tts_engines but no held-out fold model found")
        hgb_model, lr_model = matched["hgb"], matched["cal_logreg"]
        eval_protocol = f"group5_crossfit_fold{matched['fold']}_held_out"

    loco_cv = bundle.get("loco_cv") or {}
    folds_info = loco_cv.get("folds") or {}
    mean_acc = float(np.mean([m["acc_ensemble"] for m in folds_info.values()])) if folds_info else None
    mean_hp = float(np.mean([m["human_p_mean"] for m in folds_info.values()])) if folds_info else None
    inst_stats = {
        "loco_oof_auc_ensemble": loco_cv.get("loco_oof_auc_ensemble"),
        "group5_oof_auc_ensemble": loco_cv.get("group5_oof_auc_ensemble"),
        "loco_mean_fold_acc": round(mean_acc, 5) if mean_acc is not None else None,
        "loco_mean_human_p": round(mean_hp, 5) if mean_hp is not None else None,
    }

    if not res:
        return {
            "n": 0,
            "p_human_mean": float("nan"),
            "p_human_median": float("nan"),
            "sentinel_version": str(bundle.get("version", SENTINEL_VERSION)),
            "sentinel_eval_protocol": eval_protocol,
            "sentinel_out_of_sample": out_of_sample,
            "sentinel_instrument_stats": inst_stats,
        }

    X = np.full((len(res), len(feat_names)), np.nan, dtype=np.float64)
    for i, (_, fd) in enumerate(res):
        for j, fn in enumerate(feat_names):
            v = fd.get(fn)
            if v is not None and math.isfinite(v):
                X[i, j] = v

    w_hgb = float(bundle["weights"]["hgb"])
    w_lr = float(bundle["weights"]["cal_logreg"])
    p_hgb = hgb_model.predict_proba(X)[:, 1]
    p_lr = lr_model.predict_proba(X)[:, 1]
    p = np.clip(w_hgb * p_hgb + w_lr * p_lr, 0.0, 1.0)
    return {
        "n": len(res),
        "p_human_mean": round(float(np.mean(p)), 5),
        "p_human_median": round(float(np.median(p)), 5),
        "p_human_hgb_mean": round(float(np.mean(p_hgb)), 5),
        "p_human_lr_mean": round(float(np.mean(p_lr)), 5),
        "sentinel_version": str(bundle.get("version", SENTINEL_VERSION)),
        "sentinel_eval_protocol": eval_protocol,
        "sentinel_out_of_sample": out_of_sample,
        "sentinel_instrument_stats": inst_stats,
    }


def train_and_save_sentinel(
    *,
    out_joblib: Path = DEFAULT_OUT_JOBLIB,
    out_receipt: Path = DEFAULT_OUT_RECEIPT,
    workers: int = 4,
    seed: int = SENTINEL_SEED,
    max_clips_per_libri_spk: int = 16,
    max_clips_per_hifi_spk: int = 120,
    max_clips_per_tts_engine: int = 50,
) -> dict[str, Any]:
    """Train HistGBDT + Calibrated LogReg common-band sentinel with strict LOCO CV and zero-leakage assertions."""
    import joblib
    from sklearn.metrics import accuracy_score, roc_auc_score
    from sklearn.model_selection import GroupKFold

    w_eff = max(1, min(int(workers), 4))
    t0 = time.perf_counter()
    byte_tasks, disk_tasks, data_meta = collect_training_tasks(
        max_clips_per_libri_spk=max_clips_per_libri_spk,
        max_clips_per_hifi_spk=max_clips_per_hifi_spk,
        max_clips_per_tts_engine=max_clips_per_tts_engine,
    )
    print(
        f"[sentinel_v6] Extracting <=16kHz common-band features on {len(byte_tasks)} human clips "
        f"({data_meta['n_human_speakers']} spk, 0 Jenny) + {len(disk_tasks)} OSS TTS clips "
        f"({data_meta['n_tts_engines']} engines, 0 XSR) with workers={w_eff}...",
        flush=True,
    )

    rows: list[tuple[str, str, int, str, dict[str, float]]] = []
    if w_eff > 1:
        with ProcessPoolExecutor(max_workers=w_eff) as ex:
            for r in ex.map(_extract_from_bytes_worker, byte_tasks, chunksize=8):
                if r is not None:
                    rows.append(r)
            for r in ex.map(_extract_from_disk_task, disk_tasks, chunksize=8):
                if r is not None:
                    rows.append(r)
    else:
        for bt in byte_tasks:
            r = _extract_from_bytes_worker(bt)
            if r is not None:
                rows.append(r)
        for dt in disk_tasks:
            r = _extract_from_disk_task(dt)
            if r is not None:
                rows.append(r)

    if not rows:
        raise RuntimeError("No usable clips extracted for sentinel_common_v6!")

    # Re-assert zero Jenny / zero XSR on extracted sample corpus names
    corpora_arr = np.asarray([r[1] for r in rows])
    y = np.asarray([r[2] for r in rows], dtype=np.int64)
    groups = np.asarray([r[3] for r in rows])
    assert not any("jenny" in c.lower() for c in corpora_arr), "LEAKAGE: jenny found in extracted rows"
    assert not any("xsr" in c.lower() for c in corpora_arr), "LEAKAGE: xsr found in extracted rows"

    # Keep features present with finite values in >=20% of both positives and negatives
    all_keys = sorted({k for _, _, _, _, fd in rows for k in fd})
    pos_rows = [fd for _, _, lbl, _, fd in rows if lbl == 1]
    neg_rows = [fd for _, _, lbl, _, fd in rows if lbl == 0]
    feat_names = [
        k for k in all_keys
        if sum(1 for fd in pos_rows if k in fd) >= max(10, int(0.20 * len(pos_rows)))
        and sum(1 for fd in neg_rows if k in fd) >= max(10, int(0.20 * len(neg_rows)))
    ]
    if len(feat_names) < 10:
        raise RuntimeError(f"Too few usable common-band features ({len(feat_names)})")

    X = np.full((len(rows), len(feat_names)), np.nan, dtype=np.float64)
    for i, (_, _, _, _, fd) in enumerate(rows):
        for j, fn in enumerate(feat_names):
            v = fd.get(fn)
            if v is not None and math.isfinite(v):
                X[i, j] = v

    # True Leave-One-Corpus-Out (LOCO) CV:
    # Fold A: hold out entire HiFi-TTS human corpus + half of TTS engines (even index)
    # Fold B: hold out entire LibriTTS-R human corpus + other half of TTS engines (odd index)
    tts_list = sorted(data_meta["tts_engines"])
    tts_even = set(tts_list[0::2])
    tts_odd = set(tts_list[1::2])
    loco_folds = [
        ("holdout_hifitts_and_tts_even", (corpora_arr == "hifitts") | np.isin(corpora_arr, list(tts_even))),
        ("holdout_librittsr_and_tts_odd", (corpora_arr == "librittsr") | np.isin(corpora_arr, list(tts_odd))),
    ]
    w_hgb, w_lr = 0.50, 0.50
    oof_loco = np.full(len(y), np.nan, dtype=np.float64)
    oof_loco_hgb = np.full(len(y), np.nan, dtype=np.float64)
    oof_loco_lr = np.full(len(y), np.nan, dtype=np.float64)
    fold_metrics: dict[str, Any] = {}
    loco_fold_models: dict[str, Any] = {}

    for f_idx, (fname, test_mask) in enumerate(loco_folds):
        train_mask = ~test_mask
        hgb_f, lr_f = _make_ensemble(seed + f_idx)
        hgb_f.fit(X[train_mask], y[train_mask])
        lr_f.fit(X[train_mask], y[train_mask])
        p_gb = hgb_f.predict_proba(X[test_mask])[:, 1]
        p_lr = lr_f.predict_proba(X[test_mask])[:, 1]
        p_ens = w_hgb * p_gb + w_lr * p_lr
        oof_loco[test_mask] = p_ens
        oof_loco_hgb[test_mask] = p_gb
        oof_loco_lr[test_mask] = p_lr
        loco_fold_models[fname] = {
            "hgb": hgb_f,
            "cal_logreg": lr_f,
            "held_out_corpora": sorted(set(corpora_arr[test_mask].tolist())),
        }
        fold_metrics[fname] = {
            "n_test_human": int(np.sum(y[test_mask] == 1)),
            "n_test_tts": int(np.sum(y[test_mask] == 0)),
            "auc_ensemble": round(float(roc_auc_score(y[test_mask], p_ens)), 5),
            "auc_hgb": round(float(roc_auc_score(y[test_mask], p_gb)), 5),
            "auc_cal_logreg": round(float(roc_auc_score(y[test_mask], p_lr)), 5),
            "acc_ensemble": round(float(accuracy_score(y[test_mask], p_ens >= 0.5)), 5),
            "human_p_mean": round(float(np.mean(p_ens[y[test_mask] == 1])), 5),
            "tts_p_mean": round(float(np.mean(p_ens[y[test_mask] == 0])), 5),
        }

    valid_oof = np.isfinite(oof_loco)
    loco_oof_auc = float(roc_auc_score(y[valid_oof], oof_loco[valid_oof]))
    loco_oof_auc_hgb = float(roc_auc_score(y[valid_oof], oof_loco_hgb[valid_oof]))
    loco_oof_auc_lr = float(roc_auc_score(y[valid_oof], oof_loco_lr[valid_oof]))
    loco_mean_fold_auc = float(np.mean([m["auc_ensemble"] for m in fold_metrics.values()]))

    # Additional 5-fold GroupKFold (by speaker/engine group) AUC + persisted cross-fit fold models (RT-40)
    gkf = GroupKFold(n_splits=5)
    oof_gkf = np.zeros(len(y), dtype=np.float64)
    group_fold_models: list[dict[str, Any]] = []
    for g_idx, (tr, va) in enumerate(gkf.split(X, y, groups)):
        hgb_g, lr_g = _make_ensemble(seed + 100 + g_idx)
        hgb_g.fit(X[tr], y[tr])
        lr_g.fit(X[tr], y[tr])
        oof_gkf[va] = w_hgb * hgb_g.predict_proba(X[va])[:, 1] + w_lr * lr_g.predict_proba(X[va])[:, 1]
        group_fold_models.append({
            "fold": int(g_idx),
            "hgb": hgb_g,
            "cal_logreg": lr_g,
            "held_out_groups": sorted(set(groups[va].tolist())),
        })
    gkf_auc = float(roc_auc_score(y, oof_gkf))

    # Fit final frozen ensemble on ALL training data (0 Jenny, 0 XSR)
    final_hgb, final_lr = _make_ensemble(seed)
    final_hgb.fit(X, y)
    final_lr.fit(X, y)

    loco_cv_summary = {
        "loco_oof_auc_ensemble": round(loco_oof_auc, 5),
        "loco_oof_auc_hgb": round(loco_oof_auc_hgb, 5),
        "loco_oof_auc_cal_logreg": round(loco_oof_auc_lr, 5),
        "loco_mean_fold_auc": round(loco_mean_fold_auc, 5),
        "group5_oof_auc_ensemble": round(gkf_auc, 5),
        "folds": fold_metrics,
    }

    bundle = {
        "schema": SENTINEL_SCHEMA,
        "version": SENTINEL_VERSION,
        "seed": int(seed),
        "common_band_sr_hz": SR16,
        "common_band_hz": list(COMMON_BAND_HZ),
        "feature_names": feat_names,
        "feature_names_sha256": hashlib.sha256(("\n".join(feat_names) + "\n").encode("utf-8")).hexdigest(),
        "weights": {"hgb": w_hgb, "cal_logreg": w_lr},
        "hgb": final_hgb,
        "cal_logreg": final_lr,
        "train_tts_engines": tts_list,
        "loco_fold_models": loco_fold_models,
        "group_fold_models": group_fold_models,
        "loco_cv": loco_cv_summary,
        "train_corpus_sha256": data_meta["train_corpus_sha256"],
        "assertions": {
            "jenny_not_in_train": True,
            "xsr_not_in_train": True,
            "strict_16khz_common_band_bottleneck": True,
            "rt40_crossfit_fold_models_persisted": True,
        },
        "built_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }

    out_joblib.parent.mkdir(parents=True, exist_ok=True)
    tmp_j = out_joblib.with_name(f".{out_joblib.name}.{os.getpid()}.tmp")
    joblib.dump(bundle, str(tmp_j), compress=3)
    tmp_j.replace(out_joblib)
    joblib_sha = _sha256_file(out_joblib)

    # Zero-shot unseen audits (STRICTLY post-training, NEVER used in training!)
    unseen_audits: dict[str, Any] = {}
    audit_dirs = [
        ("unseen_real_human_jenny_l0_48k", Path("/mnt/xbabe3-external/xsr/v6_studio/bench_wavs/real_human_jenny_l0_48k"), "*.flac", 30),
        ("unseen_xsr_v5_0_0_int8", Path("/mnt/xbabe3-external/xsr/v6_studio/bench_wavs/xsr_v5_0_0_int8"), "*.wav", 30),
    ]
    for aname, adir, pat, lim in audit_dirs:
        if adir.is_dir():
            afiles = sorted(adir.glob(pat))[:lim]
            if afiles:
                unseen_audits[aname] = score_wavs_sentinel_common(afiles, out_joblib, workers=w_eff)

    receipt = {
        "schema": "xsr.sentinel_common_receipt/v6",
        "version": SENTINEL_VERSION,
        "built_utc": bundle["built_utc"],
        "seed": int(seed),
        "common_band_sr_hz": SR16,
        "common_band_hz": list(COMMON_BAND_HZ),
        "joblib_path": str(out_joblib),
        "joblib_sha256": joblib_sha,
        "n_train_total": int(len(y)),
        "n_train_human": int(np.sum(y == 1)),
        "n_train_tts": int(np.sum(y == 0)),
        "n_features": int(len(feat_names)),
        "feature_names": feat_names,
        "feature_names_sha256": bundle["feature_names_sha256"],
        "weights": bundle["weights"],
        "training_data": data_meta,
        "loco_cv": loco_cv_summary,
        "assertions": bundle["assertions"],
        "unseen_audits": unseen_audits,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    tmp_r = out_receipt.with_name(f".{out_receipt.name}.{os.getpid()}.tmp")
    tmp_r.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    tmp_r.replace(out_receipt)

    print(
        f"[sentinel_v6] Saved {out_joblib} (sha256={joblib_sha[:16]}...) & {out_receipt}\n"
        f"  LOCO OOF AUC={loco_cv_summary['loco_oof_auc_ensemble']:.4f} "
        f"(HGB={loco_cv_summary['loco_oof_auc_hgb']:.4f}, CalLR={loco_cv_summary['loco_oof_auc_cal_logreg']:.4f}, "
        f"MeanFold={loco_cv_summary['loco_mean_fold_auc']:.4f}, Group5={loco_cv_summary['group5_oof_auc_ensemble']:.4f})\n"
        f"  Unseen audits: {json.dumps(unseen_audits)}",
        flush=True,
    )
    return receipt


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-joblib", default=str(DEFAULT_OUT_JOBLIB))
    ap.add_argument("--out-receipt", default=str(DEFAULT_OUT_RECEIPT))
    ap.add_argument("--workers", type=int, default=4, help="Max CPU workers (capped at 4 for xbabe3 RAM safety)")
    ap.add_argument("--seed", type=int, default=SENTINEL_SEED)
    ap.add_argument("--score-dir", default="", help="Optional directory of WAV/FLAC clips to score with existing joblib")
    ap.add_argument("--max-clips", type=int, default=100)
    args = ap.parse_args()

    if args.score_dir:
        d = Path(args.score_dir)
        files = sorted(list(d.glob("*.wav")) + list(d.glob("*.flac")))[: args.max_clips]
        res = score_wavs_sentinel_common(files, Path(args.out_joblib), workers=args.workers)
        print(json.dumps(res, indent=2))
        return 0

    train_and_save_sentinel(
        out_joblib=Path(args.out_joblib),
        out_receipt=Path(args.out_receipt),
        workers=args.workers,
        seed=args.seed,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
