#!/usr/bin/env python3
"""Build the XSR v5.0.0 `train_only` Reference Bank & Sealed 30% Hold-Out `JPC-frozen` Auditor.

Guarantees zero train/eval leakage and anti-Goodhart separation:
  1. Reads `/mnt/xbabe3-external/xsr/v5_studio/cache` (`manifest_train.jsonl`, `manifest_dev.jsonl`,
     `manifest_test.jsonl`) and strictly excludes EVERY UID in
     `/mnt/xbabe3-external/xsr/evals/v4_claude/panels/panel_uids_exclude_from_training.txt`
     (plus all dev/test UIDs) from the `train_only` reference bank.
  2. Extracts track descriptors (`xsr.hvo4.exact.track_descriptors`, when alignment exists) +
     v4/v5 audio physics descriptors (clock score S, 1 ms env clock prominence, A1-P0/A1-P1
     velopharyngeal nasalization flux, liftered formant cepstrum, 48 kHz HF air balance,
     pause-floor stats, HSI-v4 features).
  3. Deterministically splits audio features per physiological family into:
       - 70% training features -> written into `refbank_v5.safetensors` + `refbank_v5_meta.json` (SHA-256)
       - 30% SEALED hold-out features -> NEVER enter `refbank_v5.safetensors` or training!
  4. Fits the sealed `JPC-frozen` anti-Goodhart criterion (regularized LogisticRegression +
     HistGradientBoostingClassifier ensemble) on real Jenny `L0` vs `v4_test` renders using ONLY
     the 30% sealed features, writing `jpc_frozen_v5.joblib` + `jpc_frozen_v5_meta.json` (SHA-256).

Usage:
  python scripts/build_v5_refbank.py \\
      --cache /mnt/xbabe3-external/xsr/v5_studio/cache \\
      --out /mnt/xbabe3-external/xsr/v5_studio/refbank_v5 \\
      --null-check
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import math
import os
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
import scipy.signal as sig
import soundfile as sf

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "python" / "xsr"))

REF_VERSION = "v5.0.0"
SR = 48_000
HOP = 480
WIN = 1920
N_FFT = 2048
EPS = 1e-9

DEFAULT_CACHE = "/mnt/xbabe3-external/xsr/v5_studio/cache"
DEFAULT_EXCLUDE_UIDS = "/mnt/xbabe3-external/xsr/evals/v4_claude/panels/panel_uids_exclude_from_training.txt"
DEFAULT_V4_WAV_DIR = "/mnt/xbabe3-external/xsr/evals/v4_claude/release/v4_test/s0"


def _remap(path: str, cache: str) -> str:
    if path and os.path.exists(path):
        return path
    i = path.find("/cache/")
    return os.path.join(cache, path[i + len("/cache/"):]) if i >= 0 else path


def _bandpass_sos(y: np.ndarray, lo: float, hi: float, sr: int = SR, order: int = 6) -> np.ndarray:
    nyq = 0.5 * sr
    lo_n = max(1e-4, lo / nyq)
    hi_n = min(0.999, hi / nyq)
    sos = sig.butter(order // 2, [lo_n, hi_n], btype="bandpass", output="sos")
    if len(y) < 3 * (len(sos) * 6 + 1):
        return np.zeros_like(y, dtype=np.float64)
    return sig.sosfiltfilt(sos, y).astype(np.float64)


def _clock_score_np(y_band: np.ndarray, hop: int = HOP, lags=(0, 1, 3, 7, 17, 31, 61, 113), m_max: int = 32) -> float:
    n = len(y_band)
    if n < hop * 4:
        return 0.0
    d = float(np.sum(y_band * y_band)) + n * 1e-16
    total = 0.0
    rem = n % hop
    pad = (hop - rem) % hop
    for lag in lags:
        if lag == 0:
            prod = y_band * y_band
        else:
            prod = np.zeros(n, dtype=np.float64)
            prod[lag:] = y_band[lag:] * y_band[:-lag]
        folded = np.pad(prod, (0, pad)).reshape(-1, hop).sum(axis=0)
        c_m = np.fft.rfft(folded)[1 : m_max + 1] / d
        total += float(np.sum(np.abs(c_m) ** 2))
    return total / float(len(lags))


def _env_clock_prominence_single(y: np.ndarray, lo: float, hi: float, sr: int = SR) -> tuple[float, float]:
    yb = _bandpass_sos(y, lo, hi, sr=sr)
    step = max(1, sr // 1000)  # 1 ms = 48 samples @ 48 kHz
    n_ms = len(yb) // step
    if n_ms < 256:
        return 0.0, 0.0
    env = np.log(np.mean(yb[: n_ms * step].reshape(n_ms, step) ** 2, axis=1) + 1e-12)
    env = env - np.mean(env)
    nperseg = min(2048, len(env))
    freqs, psd = sig.welch(env, fs=1000.0, nperseg=nperseg, noverlap=nperseg // 2, detrend="linear")
    psd_db = 10.0 * np.log10(psd + 1e-16)
    vals = []
    for target in (100.0, 200.0):
        c_mask = np.abs(freqs - target) <= 1.5
        s_mask = (np.abs(freqs - target) >= 6.0) & (np.abs(freqs - target) <= 15.0)
        if np.any(c_mask) and np.any(s_mask):
            vals.append(float(np.max(psd_db[c_mask]) - np.median(psd_db[s_mask])))
        else:
            vals.append(0.0)
    return vals[0], vals[1]


def extract_v5_audio_features(y: np.ndarray, sr: int = SR) -> dict[str, float]:
    """Compute full v4 HSI + v5 waveform-physics, nasalization, tract, HF & pause features on 48 kHz audio."""
    y64 = np.asarray(y, dtype=np.float64)
    if y64.ndim > 1:
        y64 = y64.mean(axis=1)
    feats: dict[str, float] = {}

    # 1. HSI-v4 baseline audio descriptors
    try:
        from xsr.hsi_v4 import analyze_utterance_v4

        for k, v in analyze_utterance_v4(y64, sr).items():
            if isinstance(v, (int, float)) and math.isfinite(float(v)):
                feats[f"a.{k}"] = float(v)
    except Exception:
        pass

    if len(y64) < WIN + HOP:
        return feats

    # 2. v5 Cyclostationary clock score S & 1 ms envelope prominence
    for tag, (lo, hi) in (("4_8k", (4000.0, 8000.0)), ("8_12k", (8000.0, 12000.0)), ("12_16k", (12000.0, 16000.0))):
        yb = _bandpass_sos(y64, lo, hi, sr=sr)
        feats[f"a.v5_clock_s_{tag}"] = float(_clock_score_np(yb, hop=HOP))
    p100, p200 = _env_clock_prominence_single(y64, 4000.0, 12000.0, sr=sr)
    feats["a.v5_env_100hz_db"] = p100
    feats["a.v5_env_200hz_db"] = p200

    # 3. STFT frame-level features: Nasalization (A1-P0/P1), Liftered Formant Cepstrum, HF LTAS, Pause Floor
    n_frames = 1 + (len(y64) - WIN) // HOP
    if n_frames < 4:
        return feats
    hann = np.hanning(WIN + 1)[:-1]
    frames = np.lib.stride_tricks.sliding_window_view(y64, WIN)[::HOP][:n_frames]
    spec = np.fft.rfft(frames * hann[None, :], n=N_FFT, axis=1)
    pwr = spec.real * spec.real + spec.imag * spec.imag  # [T, F]
    freqs = np.fft.rfftfreq(N_FFT, d=1.0 / float(sr))

    rms_db = 10.0 * np.log10(np.mean(frames * frames, axis=1) + 1e-16)
    voice_m = (freqs >= 80.0) & (freqs <= 4000.0)
    active = (np.mean(pwr[:, voice_m], axis=1) > 1e-8) & (rms_db > -38.0)

    # Velopharyngeal nasalization flux A1-P0 / A1-P1 with strict +1e-9 silence floor
    p0_m = (freqs >= 200.0) & (freqs <= 450.0)
    p1_m = (freqs >= 850.0) & (freqs <= 1250.0)
    e_p0 = np.mean(pwr[:, p0_m], axis=1)
    e_p1 = np.mean(pwr[:, p1_m], axis=1)
    ratio = np.log((e_p0 + EPS) / (e_p1 + EPS))
    if np.sum(active) >= 4:
        r_act = ratio[active]
        feats["a.v5_nasal_a1p0_mean"] = float(np.mean(r_act))
        feats["a.v5_nasal_a1p0_std"] = float(np.std(r_act))
        pair = active[1:] & active[:-1]
        if np.sum(pair) >= 3:
            flux = np.diff(ratio)[pair]
            feats["a.v5_nasal_flux_std"] = float(np.std(flux))
            feats["a.v5_nasal_flux_iqr"] = float(np.percentile(flux, 75) - np.percentile(flux, 25))

        # Liftered formant cepstrum (q=1..64)
        log_m = 0.5 * np.log(pwr[active] + EPS)
        cep = np.fft.irfft(log_m, n=N_FFT, axis=1)[:, 1:65]
        feats["a.v5_tract_cep_sd"] = float(np.mean(np.std(cep, axis=0)))
        if len(cep) >= 3:
            feats["a.v5_tract_dcep_rms"] = float(np.sqrt(np.mean(np.diff(cep, axis=0) ** 2) + EPS))

    # 48 kHz High-band air balance (re 4-12 kHz)
    m_4_12 = (freqs >= 4000.0) & (freqs < 12000.0)
    m_12_16 = (freqs >= 12000.0) & (freqs < 16000.0)
    m_16_20 = (freqs >= 16000.0) & (freqs < 20000.0)
    m_20_24 = (freqs >= 20000.0) & (freqs <= 24000.0)
    e_ref = float(np.sum(pwr[:, m_4_12])) + 1e-16
    feats["a.v5_hf_12_16_re_4_12_db"] = float(10.0 * np.log10((float(np.sum(pwr[:, m_12_16])) + 1e-16) / e_ref))
    feats["a.v5_hf_16_20_re_4_12_db"] = float(10.0 * np.log10((float(np.sum(pwr[:, m_16_20])) + 1e-16) / e_ref))
    feats["a.v5_hf_20_24_re_4_12_db"] = float(10.0 * np.log10((float(np.sum(pwr[:, m_20_24])) + 1e-16) / e_ref))

    # Pause floor hygiene
    p_frames = rms_db[rms_db < -42.0]
    if len(p_frames) >= 4:
        feats["a.v5_pause_rms_p50_db"] = float(np.median(p_frames))
        feats["a.v5_pause_rms_sd_db"] = float(np.std(p_frames))
        feats["a.v5_pause_quiet_lt72_frac"] = float(np.mean(p_frames < -72.0))

    return {k: v for k, v in feats.items() if math.isfinite(v)}


def _feature_family(feat_name: str) -> str:
    n = feat_name.lower()
    if "clock" in n or "hop" in n or "100hz" in n or "200hz" in n or "comb" in n:
        return "clock_grid"
    if "nasal" in n or "tract" in n or "cep" in n or "formant" in n:
        return "tract_nasal"
    if "glottal" in n or "cpp" in n or "hnr" in n or "jitter" in n or "shimmer" in n or "crest" in n or "kurt" in n:
        return "glottal_source"
    if "hf_" in n or "tilt" in n or "flat" in n or "flux" in n or "roll" in n or "mel" in n or "spec" in n:
        return "spectral_hf"
    if "pause" in n or "breath" in n or "sil" in n or "ramp" in n:
        return "pause_breath"
    if "f0" in n or "rate" in n or "mod" in n or "syll" in n or "rhythm" in n:
        return "prosody_rhythm"
    return "other"


def split_features_70_30(
    audio_feature_names: list[str],
    holdout_frac: float = 0.30,
    seed: int = 20261208,
) -> tuple[list[str], list[str], dict[str, dict[str, list[str]]]]:
    """Deterministic per-family 70/30 anti-Goodhart split: 30% sealed ONLY for JPC-frozen!"""
    by_fam: dict[str, list[str]] = defaultdict(list)
    for f in sorted(set(audio_feature_names)):
        by_fam[_feature_family(f)].append(f)

    rng = np.random.default_rng(seed)
    train_feats: list[str] = []
    sealed_feats: list[str] = []
    fam_map: dict[str, dict[str, list[str]]] = {}

    for fam in sorted(by_fam):
        items = list(by_fam[fam])
        perm = rng.permutation(len(items))
        n_hold = max(1, int(round(len(items) * holdout_frac))) if len(items) >= 2 else 0
        hold = sorted(items[i] for i in perm[:n_hold])
        keep = sorted(items[i] for i in perm[n_hold:])
        train_feats.extend(keep)
        sealed_feats.extend(hold)
        fam_map[fam] = {"train": keep, "sealed_jpc": hold}

    train_feats.sort()
    sealed_feats.sort()
    assert not (set(train_feats) & set(sealed_feats)), "Overlap between train and sealed JPC features!"
    return train_feats, sealed_feats, fam_map


def _extract_train_item(task: tuple) -> tuple[str, dict[str, list[float]]] | None:
    uid, feat_path, wav_path, phone_ids, durs, do_audio = task
    out: dict[str, list[float]] = {}
    try:
        if phone_ids is not None and durs is not None and feat_path and os.path.exists(feat_path):
            from xsr.hvo4.exact import track_descriptors

            with np.load(feat_path) as z:
                out.update(track_descriptors(phone_ids, durs, z["f0_hz"], z["vuv"], z["log_e_raw"]))
        if do_audio and wav_path and os.path.exists(wav_path):
            y, sr = sf.read(wav_path, dtype="float64")
            for k, v in extract_v5_audio_features(y, sr).items():
                out[k] = [float(v)]
        return (uid, out) if out else None
    except Exception as e:
        print(f"[build_v5_refbank] skip {uid}: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
        return None


def _extract_wav_audio_only(wav_path: str) -> tuple[str, dict[str, float]] | None:
    try:
        y, sr = sf.read(wav_path, dtype="float64")
        feats = extract_v5_audio_features(y, sr)
        return (Path(wav_path).stem, feats) if feats else None
    except Exception as e:
        print(f"[jpc_frozen] skip {wav_path}: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
        return None


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _sha256_list(items: list[str]) -> str:
    h = hashlib.sha256()
    for it in sorted(items):
        h.update(it.encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def fit_jpc_frozen(
    real_wavs: list[str],
    v4_wavs: list[str],
    sealed_features: list[str],
    *,
    workers: int = 6,
    seed: int = 20261208,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Fit sealed 30% hold-out JPC-frozen anti-Goodhart criterion (LogReg + HistGBDT ensemble)."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, roc_auc_score
    from sklearn.model_selection import StratifiedKFold
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    print(
        f"[JPC-frozen] Extracting {len(sealed_features)} sealed features on "
        f"{len(real_wavs)} real Jenny L0 vs {len(v4_wavs)} v4 renders...",
        flush=True,
    )
    with ProcessPoolExecutor(max_workers=workers) as ex:
        real_res = [r for r in ex.map(_extract_wav_audio_only, real_wavs, chunksize=4) if r is not None]
        v4_res = [r for r in ex.map(_extract_wav_audio_only, v4_wavs, chunksize=4) if r is not None]

    if len(real_res) < 10 or len(v4_res) < 10:
        raise RuntimeError(f"Insufficient clips for JPC-frozen: real={len(real_res)}, v4={len(v4_res)}")

    # Keep only sealed features with finite observations in both real & v4 sets
    usable_feats = [
        f
        for f in sealed_features
        if any(f in d for _, d in real_res) and any(f in d for _, d in v4_res)
    ]
    if not usable_feats:
        raise RuntimeError("No usable sealed features found across real L0 and v4 renders!")

    def _to_matrix(rows: list[tuple[str, dict[str, float]]]) -> np.ndarray:
        X = np.full((len(rows), len(usable_feats)), np.nan, dtype=np.float64)
        for i, (_, d) in enumerate(rows):
            for j, fn in enumerate(usable_feats):
                if fn in d and math.isfinite(d[fn]):
                    X[i, j] = d[fn]
        return X

    X_real = _to_matrix(real_res)
    X_v4 = _to_matrix(v4_res)
    X = np.vstack([X_real, X_v4])
    y = np.concatenate([np.ones(len(X_real), dtype=np.int64), np.zeros(len(X_v4), dtype=np.int64)])

    def _make_models(rs: int):
        logreg = Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
            ("clf", LogisticRegression(C=0.5, max_iter=1000, random_state=rs)),
        ])
        hgb = Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("clf", HistGradientBoostingClassifier(
                max_depth=3,
                learning_rate=0.05,
                max_iter=120,
                l2_regularization=1.0,
                min_samples_leaf=8,
                random_state=rs,
            )),
        ])
        return logreg, hgb

    n_splits = min(5, int(np.min(np.bincount(y))))
    skf = StratifiedKFold(n_splits=max(2, n_splits), shuffle=True, random_state=seed)
    oof_p = np.zeros(len(y), dtype=np.float64)
    oof_p_lr = np.zeros(len(y), dtype=np.float64)
    oof_p_gb = np.zeros(len(y), dtype=np.float64)

    for fold, (tr, va) in enumerate(skf.split(X, y)):
        lr_m, gb_m = _make_models(seed + fold)
        lr_m.fit(X[tr], y[tr])
        gb_m.fit(X[tr], y[tr])
        p_lr = lr_m.predict_proba(X[va])[:, 1]
        p_gb = gb_m.predict_proba(X[va])[:, 1]
        oof_p_lr[va] = p_lr
        oof_p_gb[va] = p_gb
        oof_p[va] = 0.5 * p_lr + 0.5 * p_gb

    cv_auc = float(roc_auc_score(y, oof_p))
    cv_auc_lr = float(roc_auc_score(y, oof_p_lr))
    cv_auc_gb = float(roc_auc_score(y, oof_p_gb))
    cv_acc = float(accuracy_score(y, oof_p >= 0.5))
    l0_oof_p = float(np.mean(oof_p[y == 1]))
    v4_oof_p = float(np.mean(oof_p[y == 0]))

    # Fit final frozen models on full calibration set
    final_lr, final_gb = _make_models(seed)
    final_lr.fit(X, y)
    final_gb.fit(X, y)

    bundle = {
        "schema": "xsr.jpc_frozen/v5",
        "version": REF_VERSION,
        "sealed_features": usable_feats,
        "sealed_features_sha256": _sha256_list(usable_feats),
        "logreg": final_lr,
        "hgb": final_gb,
        "weights": {"logreg": 0.5, "hgb": 0.5},
        "v4_oof_p_human": v4_oof_p,
        "l0_oof_p_human": l0_oof_p,
        "cv_auc": cv_auc,
    }
    meta = {
        "schema": "xsr.jpc_frozen_meta/v5",
        "version": REF_VERSION,
        "n_real_l0": int(len(X_real)),
        "n_v4_renders": int(len(X_v4)),
        "n_sealed_features": int(len(usable_feats)),
        "sealed_features": usable_feats,
        "sealed_features_sha256": _sha256_list(usable_feats),
        "cv_auc_ensemble": round(cv_auc, 5),
        "cv_auc_logreg": round(cv_auc_lr, 5),
        "cv_auc_hgb": round(cv_auc_gb, 5),
        "cv_acc": round(cv_acc, 5),
        "l0_oof_p_human": round(l0_oof_p, 5),
        "v4_oof_p_human": round(v4_oof_p, 5),
        "v5_target_p_human": round(max(0.60, 3.0 * v4_oof_p), 5),
    }
    return bundle, meta


def score_wavs_jpc_frozen(wav_paths: list[str | Path], jpc_bundle_path: str | Path, workers: int = 4) -> dict[str, Any]:
    """Score candidate WAV files with a sealed `jpc_frozen_v5.joblib` auditor."""
    import joblib

    bundle = joblib.load(str(jpc_bundle_path))
    feats = list(bundle["sealed_features"])
    paths = [str(p) for p in wav_paths]
    if workers > 1 and len(paths) >= 8:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            res = [r for r in ex.map(_extract_wav_audio_only, paths, chunksize=4) if r is not None]
    else:
        res = [r for r in (_extract_wav_audio_only(p) for p in paths) if r is not None]

    if not res:
        return {"n": 0, "p_human_mean": float("nan"), "p_human_median": float("nan")}

    X = np.full((len(res), len(feats)), np.nan, dtype=np.float64)
    for i, (_, d) in enumerate(res):
        for j, fn in enumerate(feats):
            if fn in d and math.isfinite(d[fn]):
                X[i, j] = d[fn]

    w_lr = float(bundle["weights"]["logreg"])
    w_gb = float(bundle["weights"]["hgb"])
    p_lr = bundle["logreg"].predict_proba(X)[:, 1]
    p_gb = bundle["hgb"].predict_proba(X)[:, 1]
    p = w_lr * p_lr + w_gb * p_gb
    return {
        "n": len(res),
        "p_human_mean": round(float(np.mean(p)), 5),
        "p_human_median": round(float(np.median(p)), 5),
        "p_human_logreg_mean": round(float(np.mean(p_lr)), 5),
        "p_human_hgb_mean": round(float(np.mean(p_gb)), 5),
        "v4_oof_p_human": bundle.get("v4_oof_p_human"),
        "l0_oof_p_human": bundle.get("l0_oof_p_human"),
        "sealed_features_sha256": bundle.get("sealed_features_sha256"),
    }


def _load_manifest_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s:
                rows.append(json.loads(s))
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache", default=DEFAULT_CACHE, help="v5 cache dir (manifest_train/dev/test.jsonl, feat/, wav48/)")
    ap.add_argument("--align-json", default="", help="Optional align_v5.json / align_v4.json (auto-detected if omitted)")
    ap.add_argument("--exclude-uids", default=DEFAULT_EXCLUDE_UIDS, help="Panel UIDs strictly excluded from train")
    ap.add_argument("--v4-wav-dir", default=DEFAULT_V4_WAV_DIR, help="Directory of v4_test WAV renders for JPC-frozen")
    ap.add_argument("--out", required=True, help="Output directory for refbank_v5.safetensors & jpc_frozen_v5.joblib")
    ap.add_argument("--mod", type=int, default=10, help="Train bank slice modulo (use 1 to include all eligible train)")
    ap.add_argument("--rem", type=int, default=7, help="Train bank slice remainder (ignored if --mod 1)")
    ap.add_argument("--limit", type=int, default=0, help="Optional cap on train utterances (0 = all in slice)")
    ap.add_argument("--jpc-limit", type=int, default=160, help="Max real L0 & v4 renders for JPC-frozen fitting")
    ap.add_argument("--holdout-frac", type=float, default=0.30, help="Sealed feature hold-out fraction for JPC-frozen")
    ap.add_argument("--min-count", type=int, default=200)
    ap.add_argument("--no-audio", action="store_true", help="Skip audio descriptors (not recommended; disables JPC-frozen)")
    ap.add_argument("--skip-jpc", action="store_true", help="Build refbank_v5 only, skip JPC-frozen classifier")
    ap.add_argument("--null-check", action="store_true", help="Run half/half null calibration check")
    ap.add_argument("--null-splits", type=int, default=40)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=20261208)
    args = ap.parse_args()

    from xsr.hvo4.bank import ReferenceBank
    from xsr.hvo4.dhnd import exact_dhnd

    cache = Path(args.cache)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    train_manifest = cache / "manifest_train.jsonl"
    dev_manifest = cache / "manifest_dev.jsonl"
    test_manifest = cache / "manifest_test.jsonl"
    if not train_manifest.exists():
        print(f"ERROR: missing {train_manifest}", file=sys.stderr)
        return 2

    train_rows = _load_manifest_jsonl(train_manifest)
    dev_rows = _load_manifest_jsonl(dev_manifest)
    test_rows = _load_manifest_jsonl(test_manifest)

    dev_uids = {r["uid"] for r in dev_rows}
    test_uids = {r["uid"] for r in test_rows}

    exclude_uids: set[str] = set()
    ex_path = Path(args.exclude_uids) if args.exclude_uids else None
    if ex_path is not None:
        if not ex_path.exists():
            print(f"ERROR: required exclusion list missing: {ex_path}", file=sys.stderr)
            return 2
        exclude_uids = {ln.strip() for ln in ex_path.read_text(encoding="utf-8").splitlines() if ln.strip()}
    forbidden_uids = exclude_uids | dev_uids | test_uids

    # Strict train_only filtering
    n_train_raw = len(train_rows)
    eligible_train = [
        r for r in train_rows
        if r.get("split", "train") == "train" and r["uid"] not in forbidden_uids
    ]
    n_excluded_from_train = n_train_raw - len(eligible_train)
    assert not ({r["uid"] for r in eligible_train} & forbidden_uids), "Leakage detected in eligible_train!"

    if args.mod > 1:
        sliced_rows = [r for r in eligible_train if int(r.get("seq_id", 0)) % args.mod == args.rem]
    else:
        sliced_rows = list(eligible_train)
    if args.limit > 0:
        sliced_rows = sliced_rows[: args.limit]

    # Auto-detect alignment file if present
    align_path: Path | None = None
    if args.align_json:
        align_path = Path(args.align_json)
    else:
        for cand in ("align_v5.json", "align_v4.json"):
            if (cache / cand).exists():
                align_path = cache / cand
                break
    align = json.loads(align_path.read_text(encoding="utf-8")) if (align_path and align_path.exists()) else {}

    do_audio = not args.no_audio
    tasks = []
    for r in sliced_rows:
        uid = r["uid"]
        al = align.get(uid)
        pids = al["phone_ids"] if al else None
        durs = al["durs_100"] if al else None
        fp = _remap(r.get("feat_path", ""), str(cache))
        wp = _remap(r.get("wav_path", ""), str(cache))
        if (pids is not None) or do_audio:
            tasks.append((uid, fp, wp, pids, durs, do_audio))
    del align

    print(
        f"[v5-RefBank] train_raw={n_train_raw}, excluded={n_excluded_from_train} "
        f"(panel={len(exclude_uids)}, dev={len(dev_uids)}, test={len(test_uids)}), "
        f"bank_slice={len(tasks)} (mod={args.mod}, rem={args.rem}), audio={do_audio}",
        flush=True,
    )

    per_utt: dict[str, dict[str, list[float]]] = {}
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for i, res in enumerate(ex.map(_extract_train_item, tasks, chunksize=8)):
            if res is not None:
                per_utt[res[0]] = res[1]
            if (i + 1) % 200 == 0:
                print(f"  processed {i + 1}/{len(tasks)}", flush=True)

    uids = sorted(per_utt)
    if not uids:
        print("ERROR: zero utterances extracted for refbank_v5!", file=sys.stderr)
        return 1

    # Discover all audio features (`a.*`) and apply strict deterministic 70/30 anti-Goodhart split!
    all_audio_feats = sorted({k for d in per_utt.values() for k in d if k.startswith("a.")})
    train_audio_feats, sealed_jpc_feats, fam_split = split_features_70_30(
        all_audio_feats, holdout_frac=args.holdout_frac, seed=args.seed
    )
    sealed_set = set(sealed_jpc_feats)

    def pool(sel_uids: list[str], *, exclude_sealed: bool = True) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
        acc: dict[str, list[float]] = defaultdict(list)
        grp: dict[str, list[int]] = defaultdict(list)
        for gi, u in enumerate(sel_uids):
            for k, v in per_utt[u].items():
                if exclude_sealed and k in sealed_set:
                    continue
                acc[k].extend(v)
                grp[k].extend([gi] * len(v))
        return (
            {k: np.asarray(v, dtype=np.float64) for k, v in acc.items()},
            {k: np.asarray(v, dtype=np.int64) for k, v in grp.items()},
        )

    hours = sum(float(r.get("dur_s", 0.0)) for r in sliced_rows if r["uid"] in per_utt) / 3600.0
    samples, groups = pool(uids, exclude_sealed=True)
    # Double-check ZERO sealed features entered samples
    assert not (set(samples.keys()) & sealed_set), "Sealed JPC feature leaked into refbank_v5!"

    extra_meta = {
        "refbank_version": REF_VERSION,
        "train_only": True,
        "n_utts": len(uids),
        "hours": round(hours, 3),
        "audio": bool(do_audio),
        "excluded_panel_uids_file": str(ex_path) if ex_path else "",
        "excluded_panel_uids_count": len(exclude_uids),
        "excluded_from_train_count": n_excluded_from_train,
        "dev_test_overlap_count": 0,
        "holdout_frac": float(args.holdout_frac),
        "train_audio_features": train_audio_feats,
        "sealed_jpc_features": sealed_jpc_feats,
        "sealed_jpc_features_sha256": _sha256_list(sealed_jpc_feats),
        "feature_family_split": fam_split,
    }
    bank = ReferenceBank.build(
        samples,
        groups=groups,
        source=f"train_only seq_id%{args.mod}=={args.rem}" if args.mod > 1 else "train_only all",
        min_count=args.min_count,
        seed=args.seed,
        extra_meta=extra_meta,
    )
    bank_path = out / "refbank_v5.safetensors"
    bank.save(str(bank_path))
    bank_file_sha = _sha256_file(bank_path)
    bank.meta["safetensors_file_sha256"] = bank_file_sha

    (out / "refbank_v5_uids.txt").write_text("\n".join(uids) + "\n", encoding="utf-8")
    (out / "refbank_v5_meta.json").write_text(json.dumps(bank.meta, indent=2, sort_keys=True), encoding="utf-8")
    print(
        f"[v5-RefBank] Saved {bank_path} ({len(bank.keys())} keys from {len(uids)} train_only utts, {hours:.2f} h) "
        f"| 70/30 split: {len(train_audio_feats)} train / {len(sealed_jpc_feats)} sealed JPC-frozen "
        f"| values_sha256={bank.meta['sha256'][:16]}",
        flush=True,
    )

    if args.null_check:
        rng = np.random.default_rng(args.seed)
        tables = bank.tables()
        ds: dict[str, list[float]] = defaultdict(list)
        totals: list[float] = []
        for _ in range(args.null_splits):
            perm = rng.permutation(len(uids))
            a = [uids[i] for i in perm[: len(uids) // 2]]
            b = [uids[i] for i in perm[len(uids) // 2 :]]
            ref = {k: v for k, v in pool(a, exclude_sealed=True)[0].items() if k in tables}
            cand = {k: v for k, v in pool(b, exclude_sealed=True)[0].items() if k in tables}
            res = exact_dhnd(ref, cand, tables=tables)
            if math.isfinite(res["dhnd"]):
                totals.append(res["dhnd"])
            for k, r in res["descriptors"].items():
                ds[k].append(r["d"])
        rows_out = sorted(((k, float(np.median(v)), float(np.percentile(v, 95))) for k, v in ds.items()), key=lambda x: -x[1])
        bad = [r for r in rows_out if not (0.6 <= r[1] <= 1.5)]
        null_rec = {
            "refbank_sha256": bank.meta["sha256"],
            "splits": args.null_splits,
            "dhnd_median": float(np.median(totals)) if totals else float("nan"),
            "dhnd_p95": float(np.percentile(totals, 95)) if totals else float("nan"),
            "keys": {k: {"d_median": m, "d_p95": p} for k, m, p in rows_out},
            "miscalibrated": [r[0] for r in bad],
        }
        (out / "refbank_v5_null.json").write_text(json.dumps(null_rec, indent=2), encoding="utf-8")
        print(
            f"[v5-RefBank] Null check ({args.null_splits} splits): dHND median={null_rec['dhnd_median']:.3f} "
            f"p95={null_rec['dhnd_p95']:.3f} | miscalibrated={len(bad)}",
            flush=True,
        )

    # Fit sealed 30% hold-out JPC-frozen anti-Goodhart criterion
    if not args.skip_jpc and do_audio and sealed_jpc_feats:
        v4_wavs = sorted(glob.glob(os.path.join(args.v4_wav_dir, "*.wav")))[: args.jpc_limit] if os.path.isdir(args.v4_wav_dir) else []
        # Real Jenny L0 wavs from dev + test manifests
        l0_rows = (test_rows + dev_rows)[: args.jpc_limit]
        real_wavs = [_remap(r.get("wav_path", ""), str(cache)) for r in l0_rows]
        real_wavs = [p for p in real_wavs if p and os.path.exists(p)]

        if real_wavs and v4_wavs:
            import joblib

            bundle, jpc_meta = fit_jpc_frozen(
                real_wavs, v4_wavs, sealed_jpc_feats, workers=args.workers, seed=args.seed
            )
            jpc_path = out / "jpc_frozen_v5.joblib"
            joblib.dump(bundle, str(jpc_path))
            jpc_meta["joblib_sha256"] = _sha256_file(jpc_path)
            jpc_meta["refbank_sha256"] = bank.meta["sha256"]
            (out / "jpc_frozen_v5_meta.json").write_text(json.dumps(jpc_meta, indent=2), encoding="utf-8")
            print(
                f"[JPC-frozen] Saved sealed auditor -> {jpc_path} | CV AUC={jpc_meta['cv_auc_ensemble']:.4f} "
                f"| L0 P(human)={jpc_meta['l0_oof_p_human']:.3f} vs v4 P(human)={jpc_meta['v4_oof_p_human']:.3f} "
                f"| v5 target >= {jpc_meta['v5_target_p_human']:.3f}",
                flush=True,
            )
        else:
            print(
                f"[JPC-frozen] Skipped (need real L0 wavs [{len(real_wavs)}] and v4_wav_dir [{len(v4_wavs)}])",
                flush=True,
            )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
