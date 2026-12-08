#!/usr/bin/env python3
"""Phase 0A Day-1 Forensic Audit of Native Lossless 48 kHz Jenny L0 vs Shipped XSR v4.0.0.

Measures exact ground-truth L0 physics currently flagged [verify-L0] across v5 specs:
  1. Band-HNR & harmonic-to-noise crossover frequency f_h,max (0-16 kHz)
  2. Full 0-24 kHz LTAS by phone class (voiced / unvoiced-frication / pause)
  3. 8-template 10 ms (480-sample) tile capture in 4-8, 8-12, 12-16 kHz (L0 vs v4)
  4. Shift-invariant cyclostationary clock-texture score S (hop=480, lags={0,1,3,7,17,31,61,113})
  5. 1 ms envelope Welch PSD clock-line prominence at 100/200/300 Hz (L0 vs v4)
  6. Pause-interior RMS, SD, and quiet-frame fraction (L0 vs v4)
"""
from __future__ import annotations

import argparse
import glob
import io
import json
import os
import re
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import scipy.signal as sig
import soundfile as sf


SR = 48_000
HOP = 480


def bandpass_sos(y: np.ndarray, lo: float, hi: float, order: int = 6) -> np.ndarray:
    nyq = 0.5 * SR
    lo_n = max(1e-4, lo / nyq)
    hi_n = min(0.999, hi / nyq)
    sos = sig.butter(order // 2, [lo_n, hi_n], btype="bandpass", output="sos")
    if len(y) < 3 * (len(sos) * 6 + 1):
        return np.zeros_like(y)
    return sig.sosfiltfilt(sos, y).astype(np.float64)


def clock_texture_score(y_band: np.ndarray, hop: int = HOP, lags=(0, 1, 3, 7, 17, 31, 61, 113), m_max: int = 32) -> float:
    """Exact O(N) shift-invariant cyclostationary clock score via modulo-hop folding + rFFT."""
    n = len(y_band)
    if n < hop * 4:
        return 0.0
    d = float(np.sum(y_band * y_band)) + n * 1e-16
    total = 0.0
    for lag in lags:
        if lag == 0:
            prod = y_band * y_band
        else:
            prod = np.zeros(n, dtype=np.float64)
            prod[lag:] = y_band[lag:] * y_band[:-lag]
        # Fold modulo hop (mathematically identical to sum_n prod[n] exp(-2pi i m n / hop)!)
        rem = n % hop
        pad = (hop - rem) % hop
        folded = np.pad(prod, (0, pad)).reshape(-1, hop).sum(axis=0)
        c_m = np.fft.rfft(folded)[1 : m_max + 1] / d
        total += float(np.sum(np.abs(c_m) ** 2))
    return total / len(lags)


def tile_8pc_capture(wavs: list[np.ndarray], lo: float, hi: float, top_q: float = 0.80) -> tuple[float, int]:
    """Fit top-8 uncentered PCs on first half of wavs, evaluate held-out capture on second half."""
    tiles_fit = []
    tiles_eval = []
    half = max(1, len(wavs) // 2)
    for wi, y in enumerate(wavs):
        yb = bandpass_sos(y, lo, hi)
        nt = len(yb) // HOP
        if nt < 5:
            continue
        tmat = yb[: nt * HOP].reshape(nt, HOP)
        e = np.sum(tmat * tmat, axis=1)
        thr = float(np.quantile(e, top_q))
        sel = tmat[e >= max(thr, 1e-10)]
        norms = np.sqrt(np.sum(sel * sel, axis=1, keepdims=True) + 1e-16)
        unit = sel / norms
        if wi < half:
            tiles_fit.append(unit)
        else:
            tiles_eval.append(unit)
    if not tiles_fit or not tiles_eval:
        return 0.0, 0
    X_fit = np.concatenate(tiles_fit, axis=0)
    X_ev = np.concatenate(tiles_eval, axis=0)
    # Uncentered second-moment top-8 eigenvectors
    cov = (X_fit.T @ X_fit) / max(len(X_fit), 1)
    vals, vecs = np.linalg.eigh(cov)
    top8 = vecs[:, -8:]  # [480, 8]
    proj = X_ev @ top8
    cap = float(np.mean(np.sum(proj * proj, axis=1)))
    return cap, len(X_ev)


def envelope_clock_prominence_db(wavs: list[np.ndarray], lo: float, hi: float) -> dict[str, float]:
    """1 ms log-envelope Welch PSD prominence at 100, 200, 300 Hz vs +-6..15 Hz surround."""
    segs = []
    for y in wavs:
        yb = bandpass_sos(y, lo, hi)
        n_ms = len(yb) // 48  # 1 ms = 48 samples @ 48 kHz
        if n_ms < 256:
            continue
        env = np.log(np.mean(yb[: n_ms * 48].reshape(n_ms, 48) ** 2, axis=1) + 1e-12)
        env = env - np.mean(env)
        segs.append(env)
    if not segs:
        return {"100hz_db": 0.0, "200hz_db": 0.0, "300hz_db": 0.0}
    cat = np.concatenate(segs)
    nperseg = min(4096, len(cat))
    freqs, psd = sig.welch(cat, fs=1000.0, nperseg=nperseg, noverlap=nperseg // 2, detrend="linear")
    psd_db = 10.0 * np.log10(psd + 1e-16)
    out = {}
    for target in (100.0, 200.0, 300.0):
        c_mask = np.abs(freqs - target) <= 1.5
        s_mask = (np.abs(freqs - target) >= 6.0) & (np.abs(freqs - target) <= 15.0)
        if np.any(c_mask) and np.any(s_mask):
            out[f"{int(target)}hz_db"] = float(np.max(psd_db[c_mask]) - np.median(psd_db[s_mask]))
        else:
            out[f"{int(target)}hz_db"] = 0.0
    return out


def band_hnr_and_ltas(wavs: list[np.ndarray]) -> dict:
    """Measure pitch-lag autocorrelation periodicity & LTAS by voiced / fricative / pause frames."""
    bands_hnr = [(80, 1000), (1000, 2000), (2000, 4000), (4000, 6000), (6000, 8000), (8000, 10000), (10000, 12000), (12000, 16000)]
    bands_ltas = [(0, 4000), (4000, 8000), (8000, 12000), (12000, 16000), (16000, 20000), (20000, 24000)]
    hnr_vals: dict[str, list[float]] = {f"{a}_{b}": [] for a, b in bands_hnr}
    ltas_voiced = np.zeros(len(bands_ltas), dtype=np.float64)
    ltas_fric = np.zeros(len(bands_ltas), dtype=np.float64)
    ltas_pause = np.zeros(len(bands_ltas), dtype=np.float64)
    n_v = n_f = n_p = 0
    pause_rms_db = []

    freqs = np.fft.rfftfreq(2048, d=1.0 / SR)
    bmasks = [(freqs >= a) & (freqs < b) for a, b in bands_ltas]
    hann = np.hanning(1920)

    for y in wavs[:60]:
        if len(y) < 4096:
            continue
        # Low-band voicing & pitch lag detection at 48 kHz (lags 96..640 -> 75..500 Hz)
        y_lo = bandpass_sos(y, 70, 1000)
        b_sigs = {f"{a}_{b}": bandpass_sos(y, a, b) for a, b in bands_hnr}
        n_frames = (len(y) - 1920) // HOP
        for fi in range(0, n_frames, 2):
            s0 = fi * HOP
            seg = y[s0 : s0 + 1920]
            rms_db = 10.0 * np.log10(float(np.mean(seg * seg)) + 1e-16)
            spec = np.abs(np.fft.rfft(seg * hann, n=2048)) ** 2
            be = np.array([float(np.sum(spec[m])) for m in bmasks], dtype=np.float64)
            tot_e = float(np.sum(be)) + 1e-16

            if rms_db < -42.0:
                ltas_pause += be
                n_p += 1
                pause_rms_db.append(rms_db)
                continue

            # Autocorrelation on y_lo[s0:s0+1280] for lags 96..640
            seg_lo = y_lo[s0 : s0 + 1280]
            ac = sig.correlate(seg_lo, seg_lo, mode="full")[len(seg_lo) - 1 :]
            r0 = float(ac[0]) + 1e-16
            r_norm = ac[96:640] / r0
            pk_idx = int(np.argmax(r_norm))
            pk_val = float(r_norm[pk_idx])
            lag = 96 + pk_idx

            hf_frac = float(np.sum(be[1:4])) / tot_e
            if pk_val >= 0.65:
                ltas_voiced += be
                n_v += 1
                # Compute band periodicity r(lag) -> HNR_dB = 10 log10(r / (1-r))
                for k, bs in b_sigs.items():
                    s_b = bs[s0 : s0 + 1280]
                    a_b = s_b[: len(s_b) - lag]
                    b_b = s_b[lag:]
                    num = float(np.dot(a_b, b_b))
                    den = float(np.sqrt(np.dot(a_b, a_b) * np.dot(b_b, b_b)) + 1e-16)
                    r = np.clip(num / den, 1e-4, 0.9999)
                    hnr_vals[k].append(10.0 * np.log10(r / (1.0 - r)))
            elif pk_val < 0.35 and hf_frac > 0.25:
                ltas_fric += be
                n_f += 1

    def _rel_4_12(arr: np.ndarray, cnt: int) -> dict[str, float]:
        if cnt == 0:
            return {}
        ref = float(arr[1] + arr[2]) + 1e-16  # 4-12 kHz
        return {
            f"{a//1000}_{b//1000}k_re_4_12_db": round(float(10.0 * np.log10((arr[i] + 1e-16) / ref)), 2)
            for i, (a, b) in enumerate(bands_ltas)
        }

    return {
        "counts": {"voiced": n_v, "fricative": n_f, "pause": n_p},
        "band_hnr_median_db": {k: round(float(np.median(v)), 2) if v else None for k, v in hnr_vals.items()},
        "ltas_voiced": _rel_4_12(ltas_voiced, n_v),
        "ltas_fricative": _rel_4_12(ltas_fric, n_f),
        "pause_floor_db": {
            "p10": round(float(np.percentile(pause_rms_db, 10)), 2) if pause_rms_db else None,
            "p50": round(float(np.percentile(pause_rms_db, 50)), 2) if pause_rms_db else None,
            "p90": round(float(np.percentile(pause_rms_db, 90)), 2) if pause_rms_db else None,
            "sd": round(float(np.std(pause_rms_db)), 2) if pause_rms_db else None,
        },
    }


def load_jenny_l0_test(jenny_dir: str, limit: int = 80) -> list[np.ndarray]:
    shards = sorted(glob.glob(os.path.join(jenny_dir, "data", "train-*.parquet")))
    wavs = []
    for sp in shards:
        tbl = pq.read_table(sp, columns=["file_name", "audio"])
        for fn, au in zip(tbl["file_name"].to_pylist(), tbl["audio"].to_pylist()):
            m = re.search(r"(\d+)$", str(fn))
            seq_id = int(m.group(1)) if m else -1
            if 18500 <= seq_id < 18750:
                y, sr = sf.read(io.BytesIO(au["bytes"]), dtype="float64")
                if y.ndim > 1:
                    y = y.mean(axis=1)
                if sr == SR:
                    wavs.append(y)
                    if len(wavs) >= limit:
                        return wavs
    return wavs


def load_wav_dir(wav_dir: str, limit: int = 80) -> list[np.ndarray]:
    paths = sorted(glob.glob(os.path.join(wav_dir, "*.wav")))[:limit]
    out = []
    for p in paths:
        y, sr = sf.read(p, dtype="float64")
        if y.ndim > 1:
            y = y.mean(axis=1)
        if sr == SR:
            out.append(y)
    return out


def audit_set(name: str, wavs: list[np.ndarray]) -> dict:
    print(f"[Audit] Running {name} ({len(wavs)} clips, {sum(len(w) for w in wavs)/SR:.1f}s)...", flush=True)
    cap_4_8, n_4_8 = tile_8pc_capture(wavs, 4000, 8000)
    cap_8_12, _ = tile_8pc_capture(wavs, 8000, 12000)
    cap_12_16, _ = tile_8pc_capture(wavs, 12000, 16000)
    clk_4_8 = float(np.median([clock_texture_score(bandpass_sos(w, 4000, 8000)) for w in wavs[:30]]))
    clk_8_12 = float(np.median([clock_texture_score(bandpass_sos(w, 8000, 12000)) for w in wavs[:30]]))
    env_4_8 = envelope_clock_prominence_db(wavs[:40], 4000, 8000)
    env_8_12 = envelope_clock_prominence_db(wavs[:40], 8000, 12000)
    phys = band_hnr_and_ltas(wavs)
    return {
        "n_clips": len(wavs),
        "total_s": round(sum(len(w) for w in wavs) / SR, 1),
        "tile_8pc_capture_pct": {
            "4_8k": round(cap_4_8 * 100.0, 2),
            "8_12k": round(cap_8_12 * 100.0, 2),
            "12_16k": round(cap_12_16 * 100.0, 2),
            "n_eval_tiles": n_4_8,
        },
        "clock_score_S_median": {
            "4_8k": round(clk_4_8, 5),
            "8_12k": round(clk_8_12, 5),
        },
        "env_clock_prominence": {
            "4_8k": {k: round(v, 2) for k, v in env_4_8.items()},
            "8_12k": {k: round(v, 2) for k, v in env_8_12.items()},
        },
        **phys,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--jenny-dir", default="/mnt/xbabe3-external/xsr/v2_studio/corpora/jenny")
    ap.add_argument("--v4-wav-dir", default="/mnt/xbabe3-external/xsr/evals/v4_claude/release/v4_test/s0")
    ap.add_argument("--v3-wav-dir", default="/mnt/xbabe3-external/xsr/evals/v4_claude/release/v3_test/s0")
    ap.add_argument("--limit", type=int, default=80)
    ap.add_argument("--out-json", default="/mnt/xbabe3-external/xsr/v5_studio/audit_jenny_l0_v5.json")
    args = ap.parse_args()

    res = {}
    l0 = load_jenny_l0_test(args.jenny_dir, args.limit)
    res["jenny_L0"] = audit_set("Jenny L0 (test)", l0)

    if os.path.isdir(args.v4_wav_dir):
        v4 = load_wav_dir(args.v4_wav_dir, args.limit)
        if v4:
            res["xsr_v4_0_0"] = audit_set("XSR v4.0.0 (test s0)", v4)
    if os.path.isdir(args.v3_wav_dir):
        v3 = load_wav_dir(args.v3_wav_dir, args.limit)
        if v3:
            res["xsr_v3_0_0"] = audit_set("XSR v3.0.0 (test s0)", v3)

    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))
    print(f"\nWrote Day-1 L0 Audit -> {out_p}")


if __name__ == "__main__":
    main()
