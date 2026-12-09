#!/usr/bin/env python3
"""Sample-Rate-Fair, Hop-Agnostic XSR v6.0.0 Competitor Super-Loss & Physiology Evaluator.

Pure-CPU (`CUDA_VISIBLE_DEVICES=""`), parallelized with `ProcessPoolExecutor` (`OMP_NUM_THREADS=1`,
bounded worker pool so GPU training dataloaders are never starved), supporting multi-host sharding
(`--host-tag`, `--engines`, `--wav-root`, `--ref-profile-json`) across `xbabe0`, `xbabe2`, `xbabe3`.

Emits strict atomic JSON receipts conforming to `benchmarks/v6/schema/tts_benchmark_entry.v6.schema.json`
(`schema_version: "xsr.tts_benchmark_entry/v6"`, `formula_version: "xsr.hpl_v6_superloss/v1"`):
  - `benchmarks/v6/engines/<engine_id>.json`
  - `/mnt/xbabe3-external/xsr/v6_studio/diagnostics/competitor_v6_superloss_receipt.json`
  - `/mnt/xbabe3-external/xsr/v6_studio/refbank/human_ref_profiles_v6.json` (shared reference manifold)
"""
from __future__ import annotations

import os

# STRICT ZERO-GPU CONTENTION & BOUNDED BLAS THREADS PER WORKER
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import argparse
import csv
import fcntl
import hashlib
import json
import math
import platform
import socket
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
try:
    from zoneinfo import ZoneInfo
    _MT_TZ = ZoneInfo("America/Denver")
except Exception:
    _MT_TZ = timezone(timedelta(hours=-7))

import numpy as np
import scipy.signal as sig
import soundfile as sf
import soxr

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = Path(__file__).resolve().parent
V6_BENCH_DIR = REPO_ROOT / "benchmarks" / "v6"
V5_ENGINES_DIR = REPO_ROOT / "benchmarks" / "v5" / "engines"

sys.path.insert(0, str(REPO_ROOT / "python" / "xsr"))
sys.path.insert(0, str(SCRIPTS_DIR))
sys.path.insert(0, str(V6_BENCH_DIR))

from validate_benchmarks import (  # noqa: E402
    DEFAULT_UTMOS_JUDGE,
    DEFAULT_WER_JUDGE,
    FORMULA_VERSION,
    FORMULA_VERSION_SHA256,
    SCHEMA_VERSION,
    compute_v6_super_loss,
    derive_economics,
)

SR = 48_000
SR16 = 16_000
HOP_10MS = 480
DEFAULT_LAGS: tuple[int, ...] = (0, 1, 3, 7, 17, 31, 61, 113)

CLOCK_HOPS_MS: tuple[tuple[float, int], ...] = (
    (8.0, 384),
    (10.0, 480),
    (10.67, 512),
    (11.61, 557),
    (12.5, 600),
    (13.33, 640),
    (16.0, 768),
    (20.0, 960),
)

TILE_HOPS_MS: tuple[tuple[float, int], ...] = (
    (8.0, 384),
    (10.0, 480),
    (10.67, 512),
    (11.61, 557),
    (12.5, 600),
)

DEFAULT_ENGINES_DIR = V6_BENCH_DIR / "engines"
DEFAULT_RECEIPT = Path("/mnt/xbabe3-external/xsr/v6_studio/diagnostics/competitor_v6_superloss_receipt.json")
DEFAULT_REF_PROFILE = Path("/mnt/xbabe3-external/xsr/v6_studio/refbank/human_ref_profiles_v6.json")
DEFAULT_SHARD_MANIFEST = Path("/mnt/xbabe3-external/xsr/v6_studio/bench/shard_manifest.tsv")
DEFAULT_JPC = Path("/mnt/xbabe3-external/xsr/v5_studio/refbank/jpc_frozen_v5.joblib")
DEFAULT_SENTINEL = Path("/mnt/xbabe3-external/xsr/v6_studio/refbank/sentinel_common_v6.joblib")

SHARD_MANIFEST_COLS: tuple[str, ...] = (
    "engine_id",
    "stage",
    "host",
    "workers",
    "wav_root",
    "status",
    "receipt_path",
    "sha256",
    "started_mt",
    "finished_mt",
)
VALID_STAGES: tuple[str, ...] = ("synth", "score", "speed")

# 5-node XSR fleet CPU profiles for deterministic multi-host sharding
FLEET_HOSTS: dict[str, dict[str, Any]] = {
    "xbabe0": {"shard_index": 0, "cores": 128, "default_workers": 8, "default_engine_parallel": 4, "arch": "x86_64"},
    "xbabe1": {"shard_index": 1, "cores": 102, "default_workers": 8, "default_engine_parallel": 4, "arch": "x86_64"},
    "xbabe2": {"shard_index": 2, "cores": 128, "default_workers": 8, "default_engine_parallel": 4, "arch": "x86_64"},
    "xbabe3": {"shard_index": 3, "cores": 128, "default_workers": 6, "default_engine_parallel": 3, "arch": "x86_64"},
    "xbabe4": {"shard_index": 4, "cores": 32,  "default_workers": 4, "default_engine_parallel": 2, "arch": "arm64"},
}


def _now_mt() -> str:
    return datetime.now(_MT_TZ).strftime("%Y-%m-%dT%H:%M:%S%z")


def _atomic_write_json(path: Path, payload: Any) -> None:
    """Lock-free atomic JSON write via same-directory temporary file + POSIX rename."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{time.time_ns()}.tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def read_shard_manifest(manifest_path: Path = DEFAULT_SHARD_MANIFEST) -> dict[tuple[str, str], dict[str, str]]:
    """Load `(engine_id, stage) -> row` from `shard_manifest.tsv`."""
    rows: dict[tuple[str, str], dict[str, str]] = {}
    if not manifest_path.is_file():
        return rows
    with open(manifest_path, "r", encoding="utf-8", newline="") as f:
        r = csv.DictReader(f, delimiter="\t")
        for row in r:
            eid = (row.get("engine_id") or "").strip()
            stg = (row.get("stage") or "").strip()
            if eid and stg:
                rows[(eid, stg)] = {c: str(row.get(c, "")) for c in SHARD_MANIFEST_COLS}
    return rows


def upsert_shard_manifest(
    manifest_path: Path,
    *,
    engine_id: str,
    stage: str,
    host: str,
    workers: int,
    wav_root: str,
    status: str,
    receipt_path: str,
    sha256: str,
    started_mt: str,
    finished_mt: str,
) -> None:
    """Flock-protected atomic TSV upsert into `shard_manifest.tsv` with exact §7 schema."""
    if stage not in VALID_STAGES:
        raise ValueError(f"Invalid shard manifest stage {stage!r}; expected one of {VALID_STAGES}")
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = manifest_path.with_suffix(".lock")
    with open(lock_path, "a+", encoding="utf-8") as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        try:
            rows = read_shard_manifest(manifest_path)
            rows[(engine_id, stage)] = {
                "engine_id": engine_id,
                "stage": stage,
                "host": host,
                "workers": str(workers),
                "wav_root": wav_root,
                "status": status,
                "receipt_path": receipt_path,
                "sha256": sha256,
                "started_mt": started_mt,
                "finished_mt": finished_mt,
            }
            tmp = manifest_path.with_name(f".{manifest_path.name}.{os.getpid()}.{time.time_ns()}.tmp")
            with open(tmp, "w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(SHARD_MANIFEST_COLS), delimiter="\t")
                w.writeheader()
                for key in sorted(rows.keys()):
                    w.writerow(rows[key])
            tmp.replace(manifest_path)
        finally:
            fcntl.flock(lf.fileno(), fcntl.LOCK_UN)


def can_resume_skip(
    engine_id: str,
    wav_paths: list[Path],
    engines_dir: Path,
    *,
    max_clips: int,
) -> tuple[bool, str]:
    """Return `(True, sha256)` if an existing waveform-measured receipt matches current WAVs & formula pin."""
    ep = engines_dir / f"{engine_id}.json"
    if not ep.is_file() or not wav_paths:
        return False, ""
    try:
        existing = json.loads(ep.read_text(encoding="utf-8"))
    except Exception:
        return False, ""
    if existing.get("provenance", {}).get("scoring_mode") != "waveform_measured":
        return False, ""
    if existing.get("v6_super_loss", {}).get("formula_version_sha256") != FORMULA_VERSION_SHA256:
        return False, ""
    cur_sha = _wav_manifest_sha256(sorted(wav_paths)[:max_clips])
    rec_sha = existing.get("provenance", {}).get("wav_manifest_sha256", "")
    return (rec_sha == cur_sha and len(cur_sha) == 64), cur_sha


def assign_fleet_shards(
    engine_ids: list[str],
    *,
    shard_total: int = 5,
    weights: list[int] | None = None,
) -> list[list[str]]:
    """Deterministically partition sorted `engine_ids` across `shard_total` fleet nodes.

    When `weights` are supplied (e.g. host core counts across xbabe0..xbabe4), assigns engines
    proportionally to host capacity while guaranteeing 100% disjoint full coverage.
    """
    ordered = sorted(dict.fromkeys(engine_ids))
    n = max(1, int(shard_total))
    buckets: list[list[str]] = [[] for _ in range(n)]
    if not ordered:
        return buckets
    if weights is None or len(weights) != n or any(w <= 0 for w in weights):
        for idx, eid in enumerate(ordered):
            buckets[idx % n].append(eid)
        return buckets
    # Weighted deficit round-robin (deterministic, proportional to host CPU cores)
    loads = [0.0] * n
    inv_w = [1.0 / float(w) for w in weights]
    for eid in ordered:
        best_i = min(range(n), key=lambda i: (loads[i] + inv_w[i], i))
        buckets[best_i].append(eid)
        loads[best_i] += inv_w[best_i]
    return buckets

# Extra metadata for newly discovered v6 real-human corpora (all v5 engines inherit metadata from benchmarks/v5/engines)
EXTRA_CATALOG: dict[str, dict[str, Any]] = {
    "real_human_hifitts_44k": {
        "display_name": "Real Human HiFi-TTS test-clean (44.1 kHz)",
        "category": "real_human",
        "panel_name": "hifitts_test_clean100_44k",
        "architecture": {
            "family": "Human Multi-Speaker Studio Recording",
            "vocoder_type": "Natural Vocal Tract (44.1 kHz Studio FLAC)",
            "params_m": None,
            "precision": "PCM16/FLAC",
            "license": "CC-BY-4.0",
            "source_id": "nvidia/hifi_tts (cached /mnt/xbabe3-external/xsr/v2_studio/corpora/hifi_tts)",
        },
        "performance": {
            "hardware_class": "ground_truth",
            "host_device": "Human Studio Multi-Speaker (44.1 kHz HiFi-TTS)",
            "threads": None,
            "streaming": None,
            "rtfx_med": None,
            "rtfx_pooled": None,
            "ttfb_ms_med": None,
            "lead_silence_ms_med": None,
            "true_ttfa_ms_med": None,
            "peak_rss_mb": None,
            "artifact_mb": None,
        },
    },
}


def _git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=str(REPO_ROOT), text=True).strip()
    except Exception:
        return "unknown"


def _wav_manifest_sha256(paths: list[Path]) -> str:
    h = hashlib.sha256()
    for p in sorted(paths):
        fh = hashlib.sha256()
        with open(p, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                fh.update(chunk)
        h.update(f"{p.name}:{p.stat().st_size}:{fh.hexdigest()}\n".encode("utf-8"))
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Pure-NumPy / SciPy Core Signal Physics (v5 hop-agnostic + v6 physiological)
# ---------------------------------------------------------------------------

def _bandpass_sos(y: np.ndarray, lo: float, hi: float, sr: int = SR, order: int = 6) -> np.ndarray:
    nyq = 0.5 * sr
    sos = sig.butter(order // 2, [max(1e-4, lo / nyq), min(0.999, hi / nyq)], btype="bandpass", output="sos")
    if len(y) < 3 * (len(sos) * 6 + 1):
        return np.zeros_like(y, dtype=np.float64)
    return sig.sosfiltfilt(sos, y).astype(np.float64)


def _clock_texture_score(
    y_band: np.ndarray,
    hop: int = HOP_10MS,
    lags: tuple[int, ...] = DEFAULT_LAGS,
    m_max: int = 32,
) -> float:
    n = len(y_band)
    if n < hop * 4:
        return 0.0
    d = float(np.sum(y_band * y_band)) + n * 1e-16
    total = 0.0
    pad = (hop - (n % hop)) % hop
    m_eff = min(m_max, hop // 2)
    for lag in lags:
        if lag == 0:
            prod = y_band * y_band
        elif lag >= n:
            continue
        else:
            prod = np.zeros(n, dtype=np.float64)
            prod[lag:] = y_band[lag:] * y_band[:-lag]
        folded = np.pad(prod, (0, pad)).reshape(-1, hop).sum(axis=0)
        c_m = np.fft.rfft(folded)[1 : m_eff + 1] / d
        total += float(np.sum(np.abs(c_m) ** 2))
    return total / float(len(lags))


def _tile_8pc_capture_for_hop(
    band_wavs: list[np.ndarray],
    hop: int,
    top_q: float = 0.80,
) -> tuple[float, int]:
    tiles_fit, tiles_eval = [], []
    half = max(1, len(band_wavs) // 2)
    for wi, yb in enumerate(band_wavs):
        nt = len(yb) // hop
        if nt < 5:
            continue
        tmat = yb[: nt * hop].reshape(nt, hop)
        e = np.sum(tmat * tmat, axis=1)
        thr = float(np.quantile(e, top_q))
        sel = tmat[e >= max(thr, 1e-10)]
        if len(sel) == 0:
            continue
        unit = sel / np.sqrt(np.sum(sel * sel, axis=1, keepdims=True) + 1e-16)
        (tiles_fit if wi < half else tiles_eval).append(unit)
    if not tiles_fit or not tiles_eval:
        return 0.0, 0
    X_fit = np.concatenate(tiles_fit, axis=0)
    X_ev = np.concatenate(tiles_eval, axis=0)
    cov = (X_fit.T @ X_fit) / max(len(X_fit), 1)
    _, vecs = np.linalg.eigh(cov)
    proj = X_ev @ vecs[:, -8:]
    return float(np.clip(np.mean(np.sum(proj * proj, axis=1)) * 100.0, 0.0, 100.0)), len(X_ev)


def _envelope_prominence_analysis(band_wavs: list[np.ndarray]) -> dict[str, float]:
    segs = []
    for yb in band_wavs:
        n_ms = len(yb) // 48
        if n_ms < 256:
            continue
        env = np.log(np.mean(yb[: n_ms * 48].reshape(n_ms, 48) ** 2, axis=1) + 1e-12)
        segs.append(env - np.mean(env))
    if not segs:
        return {"env_100hz_db": 0.0, "env_200hz_db": 0.0, "env_300hz_db": 0.0, "max_env_prom_db": 0.0, "peak_env_freq_hz": 0.0}
    cat = np.concatenate(segs)
    nperseg = min(4096, len(cat))
    freqs, psd = sig.welch(cat, fs=1000.0, nperseg=nperseg, noverlap=nperseg // 2, detrend="linear")
    psd_db = 10.0 * np.log10(psd + 1e-16)

    def _prom_at(target_hz: float) -> float:
        c_mask = np.abs(freqs - target_hz) <= 1.5
        s_mask = (np.abs(freqs - target_hz) >= 6.0) & (np.abs(freqs - target_hz) <= 15.0)
        return float(np.max(psd_db[c_mask]) - np.median(psd_db[s_mask])) if (np.any(c_mask) and np.any(s_mask)) else 0.0

    best_prom, best_freq = 0.0, 0.0
    for idx in np.where((freqs >= 60.0) & (freqs <= 250.0))[0]:
        f = float(freqs[idx])
        s_mask = (np.abs(freqs - f) >= 6.0) & (np.abs(freqs - f) <= 15.0)
        if np.any(s_mask):
            prom = float(psd_db[idx] - np.median(psd_db[s_mask]))
            if prom > best_prom:
                best_prom, best_freq = prom, f

    return {
        "env_100hz_db": round(_prom_at(100.0), 3),
        "env_200hz_db": round(_prom_at(200.0), 3),
        "env_300hz_db": round(_prom_at(300.0), 3),
        "max_env_prom_db": round(best_prom, 3),
        "peak_env_freq_hz": round(best_freq, 2),
    }


def _batch_lpc_residual_kurtosis(y16: np.ndarray, win: int = 400, hop: int = 160, order: int = 18) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized batch Levinson-Durbin 18th-order LPC residual excess kurtosis & crest at 16 kHz (SR-fair)."""
    if len(y16) < win + hop:
        return np.zeros(0), np.zeros(0)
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
    k_ex = np.mean((d * d) ** 2, axis=1) / (v * v) - 3.0
    return np.log1p(np.maximum(0.0, k_ex)), np.max(np.abs(res), axis=1) / np.sqrt(v)


_ERB_CACHE: tuple[np.ndarray, np.ndarray] | None = None


def _get_erb_fb() -> tuple[np.ndarray, np.ndarray]:
    global _ERB_CACHE
    if _ERB_CACHE is None:
        n_fft = 2048
        fmin, fmax = 50.0, 23_500.0
        freqs = np.fft.rfftfreq(n_fft, d=1.0 / SR)
        hz_to_erb = lambda f: 21.4 * np.log10(1.0 + 0.00437 * np.asarray(f, dtype=np.float64))
        erb_to_hz = lambda e: (10.0 ** (np.asarray(e, dtype=np.float64) / 21.4) - 1.0) / 0.00437
        c_lo = erb_to_hz(np.linspace(float(hz_to_erb(fmin)), float(hz_to_erb(8000.0)), 49))[:-1]
        c_mid = np.linspace(8000.0, 16000.0, 33)[:-1]
        c_hi = np.linspace(16000.0, fmax, 17)[1:]
        centers = np.concatenate([c_lo, c_mid, c_hi], axis=0)
        edges = np.concatenate([[max(20.0, fmin - 20.0)], centers, [min(SR * 0.5, fmax + 400.0)]])
        fb = np.zeros((len(freqs), len(centers)), dtype=np.float64)
        for m in range(len(centers)):
            fl, fc, fr = edges[m], edges[m + 1], edges[m + 2]
            w = np.minimum(np.clip((freqs - fl) / (fc - fl + 1e-6), 0.0, 1.0), np.clip((fr - freqs) / (fr - fc + 1e-6), 0.0, 1.0))
            s = float(w.sum())
            if s > 0:
                fb[:, m] = w / s
        mask = (centers >= 4000.0) & (centers <= 7600.0)
        fb_sub = fb[:, mask]
        fb_sub = fb_sub / np.maximum(fb_sub.sum(axis=0, keepdims=True), 1e-8)
        _ERB_CACHE = (fb_sub, centers[mask])
    return _ERB_CACHE


def _extract_fric_and_tract_profile(wavs_48: list[np.ndarray]) -> dict[str, Any]:
    fb, _ = _get_erb_fb()
    n_fft, hop, win = 2048, 480, 1920
    hann = np.hanning(win)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / SR)
    voice_m = (freqs >= 80.0) & (freqs <= 3800.0)
    low_m = (freqs >= 200.0) & (freqs <= 1000.0)
    mid_m = (freqs >= 1000.0) & (freqs <= 3800.0)
    p0_m = (freqs >= 200.0) & (freqs <= 450.0)
    p1_m = (freqs >= 850.0) & (freqs <= 1250.0)
    form_m = (freqs >= 200.0) & (freqs <= 3800.0)
    hi_m = (freqs >= 4000.0) & (freqs <= 7600.0)
    lo_fric_m = (freqs >= 80.0) & (freqs <= 2000.0)

    q_max = 32
    q = np.arange(1, q_max + 1, dtype=np.float64)
    lifter = 0.5 * (1.0 + np.cos(math.pi * q / float(q_max + 1)))
    full_lifter = np.zeros(n_fft, dtype=np.float64)
    full_lifter[1 : q_max + 1] = lifter
    full_lifter[n_fft - q_max :] = lifter[::-1]

    fric_shape_rows, fric_hf_ratios = [], []
    fric_pool_stds: dict[int, list[float]] = {1: [], 2: [], 4: [], 8: []}
    tract_tilts, tract_sharpness, tract_cep_vecs = [], [], []
    nasal_stds, nasal_flux_stds, nasal_means = [], [], []
    eps = 1e-9

    for y in wavs_48[:60]:
        if len(y) < win + hop * 8:
            continue
        rms = float(np.sqrt(np.mean(y * y) + 1e-16))
        if rms < 1e-5:
            continue
        yn = y / rms * 0.1
        n_frames = 1 + (len(yn) - win) // hop
        s0 = yn.strides[0]
        frames = np.lib.stride_tricks.as_strided(yn, shape=(n_frames, win), strides=(hop * s0, s0))
        spec = np.fft.rfft(frames * hann[None, :], n=n_fft, axis=1)
        P = spec.real * spec.real + spec.imag * spec.imag

        e_voice = P[:, voice_m].mean(axis=1)
        e_hi = P[:, hi_m].mean(axis=1)
        e_lo = P[:, lo_fric_m].mean(axis=1)
        hf_ratio = (e_hi + eps) / (e_lo + e_hi + eps)
        active_hi = (e_hi > np.quantile(e_hi, 0.70)) & (hf_ratio > 0.08)
        erb_p = P @ fb
        if np.sum(active_hi) >= 6:
            log_erb = 10.0 * np.log10(erb_p[active_hi] + eps)
            fric_shape_rows.append(np.mean(log_erb - np.mean(log_erb, axis=1, keepdims=True), axis=0))
            fric_hf_ratios.append(float(np.median(10.0 * np.log10(hf_ratio[active_hi] + eps))))

        active_any = (e_voice + e_hi) > 1e-7
        if np.sum(active_any) >= 16:
            erb_act = erb_p[active_any]
            for k in (1, 2, 4, 8):
                if len(erb_act) < k * 3:
                    continue
                ep_k = erb_act if k == 1 else erb_act[: (len(erb_act) // k) * k].reshape(-1, k, erb_act.shape[1]).mean(axis=1)
                fric_pool_stds[k].append(float(np.mean(np.std(10.0 * np.log10(ep_k + eps), axis=0))))

        voiced = (e_voice > np.quantile(e_voice, 0.35)) & (hf_ratio < 0.20)
        if np.sum(voiced) >= 10:
            Pv = P[voiced]
            tract_tilts.append(float(np.median(10.0 * np.log10((Pv[:, low_m].mean(axis=1) + eps) / (Pv[:, mid_m].mean(axis=1) + eps)))))
            cep = np.fft.irfft(0.5 * np.log(Pv + eps), n=n_fft, axis=1)
            tract_cep_vecs.append(np.mean(cep[:, 1 : q_max + 1] * lifter[None, :], axis=0))
            env = np.fft.rfft(cep * full_lifter[None, :], n=n_fft, axis=1).real[:, form_m]
            tract_sharpness.append(float(np.median(np.std(env, axis=1))))
            r_nasal = np.log((P[:, p0_m].mean(axis=1) + eps) / (P[:, p1_m].mean(axis=1) + eps))
            rv = r_nasal[voiced]
            nasal_means.append(float(np.mean(rv)))
            nasal_stds.append(float(np.std(rv)))
            vp = voiced[1:] & voiced[:-1]
            if np.sum(vp) >= 6:
                nasal_flux_stds.append(float(np.std(np.diff(r_nasal)[vp])))

    return {
        "fric_erb_shape": [round(x, 4) for x in (np.mean(fric_shape_rows, axis=0).tolist() if fric_shape_rows else [0.0] * fb.shape[1])],
        "fric_pool_std_db": {str(k): round(float(np.median(v)), 4) if v else 0.0 for k, v in fric_pool_stds.items()},
        "fric_hf_ratio_db": round(float(np.median(fric_hf_ratios)), 3) if fric_hf_ratios else -20.0,
        "tract_tilt_db": round(float(np.median(tract_tilts)), 3) if tract_tilts else 0.0,
        "tract_sharpness": round(float(np.median(tract_sharpness)), 4) if tract_sharpness else 0.0,
        "tract_cep_mean": [round(x, 5) for x in (np.mean(tract_cep_vecs, axis=0).tolist() if tract_cep_vecs else [0.0] * q_max)],
        "nasal_mean": round(float(np.median(nasal_means)), 4) if nasal_means else 0.0,
        "nasal_std": round(float(np.median(nasal_stds)), 4) if nasal_stds else 0.0,
        "nasal_flux_std": round(float(np.median(nasal_flux_stds)), 4) if nasal_flux_stds else 0.0,
    }


def _analyze_clip_v6_worker(args: tuple[str, bool, bool]) -> dict[str, Any] | None:
    path_str, run_hsi, run_v6_phys = args
    try:
        y, sr_orig = sf.read(path_str, dtype="float64")
    except Exception:
        return None
    if y.ndim > 1:
        y = y.mean(axis=1)
    if len(y) < int(0.20 * sr_orig):
        return None
    dur_s = float(len(y) / float(sr_orig))
    rms_raw = float(np.sqrt(np.mean(y * y) + 1e-16))
    if rms_raw < 1e-5:
        return None
    yn_orig = y / rms_raw * 0.1

    y48 = soxr.resample(y, sr_orig, SR, quality="HQ").astype(np.float64) if sr_orig != SR else y
    yb_48 = _bandpass_sos(y48, 4000.0, 8000.0, SR)
    clk_48 = {str(hm): _clock_texture_score(yb_48, hop=hs) for hm, hs in CLOCK_HOPS_MS}

    clk_812 = None
    air_psd = None
    if sr_orig >= 32_000:
        yb_812 = _bandpass_sos(y48, 8000.0, 12000.0, SR)
        clk_812 = {str(hm): _clock_texture_score(yb_812, hop=hs) for hm, hs in CLOCK_HOPS_MS}
        y48_n = y48 / (float(np.sqrt(np.mean(y48 * y48) + 1e-16))) * 0.1
        _, air_psd = sig.welch(y48_n, fs=SR, nperseg=2048, noverlap=1024)

    gci_r = float("nan")
    pause_grid = float("nan")
    if run_hsi:
        try:
            from xsr.hsi_v4 import (
                extract_f0_vuv_48k,
                measure_glottal_phase_and_crest,
                measure_pause_grid_coherence_and_breaths,
            )

            f0_hz, vuv = extract_f0_vuv_48k(y48, SR)
            gci_r = float(measure_glottal_phase_and_crest(y48, SR, f0_hz, vuv).get("glottal_phase_r", float("nan")))
            pause_grid = float(measure_pause_grid_coherence_and_breaths(y48, SR).get("pause_grid_coh_480_db", float("nan")))
        except Exception:
            pass

    # Strictly common-band 16 kHz v6 physiological suite (PSHT, midband sharpness, 12-track PCT, glottal LPR)
    psht = float("nan")
    mid_sh = float("nan")
    lpr_lk = np.zeros(0, dtype=np.float64)
    lpr_cr = np.zeros(0, dtype=np.float64)
    t_act = np.zeros((0, 12), dtype=np.float64)
    t_prev = np.zeros((0, 12), dtype=np.float64)
    t_next = np.zeros((0, 12), dtype=np.float64)

    if run_v6_phys:
        y16 = soxr.resample(yn_orig, sr_orig, SR16, quality="HQ").astype(np.float64) if sr_orig != SR16 else yn_orig
        n_fft, hop, win = 1024, 160, 640
        if len(y16) >= win + hop * 10:
            hann = np.hanning(win)
            freqs = np.fft.rfftfreq(n_fft, d=1.0 / SR16)
            eps = 1e-9
            m_low = (freqs >= 80.0) & (freqs <= 500.0)
            m_mid1 = (freqs >= 500.0) & (freqs <= 2000.0)
            m_mid2 = (freqs >= 2000.0) & (freqs <= 4000.0)
            m_fric = (freqs >= 4000.0) & (freqs <= 7600.0)
            m_voice = (freqs >= 80.0) & (freqs <= 3800.0)
            m_tlo = (freqs >= 200.0) & (freqs <= 1000.0)
            m_thi = (freqs >= 1000.0) & (freqs <= 3800.0)
            m_p0 = (freqs >= 200.0) & (freqs <= 450.0)
            m_p1 = (freqs >= 850.0) & (freqs <= 1250.0)
            m_comm = (freqs >= 80.0) & (freqs <= 7600.0)

            q_max = 24
            q = np.arange(1, q_max + 1, dtype=np.float64)
            lifter = 0.5 * (1.0 + np.cos(math.pi * q / float(q_max + 1)))
            full_lifter = np.zeros(n_fft, dtype=np.float64)
            full_lifter[1 : q_max + 1] = lifter
            full_lifter[n_fft - q_max :] = lifter[::-1]

            n_frames = 1 + (len(y16) - win) // hop
            s0 = y16.strides[0]
            frames = np.lib.stride_tricks.as_strided(y16, shape=(n_frames, win), strides=(hop * s0, s0))
            spec = np.fft.rfft(frames * hann[None, :], n=n_fft, axis=1)
            P = spec.real * spec.real + spec.imag * spec.imag

            e_low = P[:, m_low].mean(axis=1)
            e_mid1 = P[:, m_mid1].mean(axis=1)
            e_mid2 = P[:, m_mid2].mean(axis=1)
            e_fric = P[:, m_fric].mean(axis=1)
            e_voice = P[:, m_voice].mean(axis=1)
            hf_ratio = (e_fric + eps) / (e_low + e_mid1 + e_fric + eps)
            active = (e_voice + e_fric) > max(float(np.quantile(e_voice + e_fric, 0.20)), 1e-7)
            voiced_mask = (e_voice > np.quantile(e_voice, 0.35)) & (hf_ratio < 0.25)

            cep = np.fft.irfft(0.5 * np.log(P + eps), n=n_fft, axis=1)
            env_mid = np.fft.rfft(cep * full_lifter[None, :], n=n_fft, axis=1).real[:, m_mid2]
            mid_sharp_f = np.std(env_mid, axis=1) * (20.0 / math.log(10.0))
            if np.sum(voiced_mask) >= 6:
                mid_sh = float(np.median(mid_sharp_f[voiced_mask]))

            y_lo = _bandpass_sos(y16, 80.0, 1000.0, SR16)
            y_mid = _bandpass_sos(y16, 2000.0, 4000.0, SR16)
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
            v_strong = voiced_mask & (f0_per >= 0.45)
            if np.sum(v_strong) >= 6:
                psht = float(np.median(mid_per[v_strong]))

            lk_f, cr_f = _batch_lpc_residual_kurtosis(y16, win=400, hop=160, order=18)
            m_len = min(n_frames, len(lk_f))
            if m_len >= 12:
                vm = v_strong[:m_len] & (lk_f[:m_len] > 0)
                if np.sum(vm) >= 6:
                    lpr_lk = lk_f[:m_len][vm]
                    lpr_cr = cr_f[:m_len][vm]
                log_pc = np.log(P[:m_len, m_comm] + eps)
                flux = np.zeros(m_len, dtype=np.float64)
                flux[1:] = np.sqrt(np.mean((log_pc[1:] - log_pc[:-1]) ** 2, axis=1))
                tilt = 10.0 * np.log10((P[:m_len, m_tlo].mean(axis=1) + eps) / (P[:m_len, m_thi].mean(axis=1) + eps))
                nasal = np.log((P[:m_len, m_p0].mean(axis=1) + eps) / (P[:m_len, m_p1].mean(axis=1) + eps))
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
                act = active[:m_len]
                if np.sum(act) >= 12:
                    t_act = T12[act]
                both = act[1:] & act[:-1]
                if np.sum(both) >= 8:
                    t_prev = T12[:-1][both]
                    t_next = T12[1:][both]

    return {
        "path": path_str,
        "sr_orig": int(sr_orig),
        "dur_s": dur_s,
        "clk_48": clk_48,
        "clk_812": clk_812,
        "air_psd": air_psd,
        "gci_r": gci_r,
        "pause_grid": pause_grid,
        "psht": psht,
        "mid_sh": mid_sh,
        "lpr_lk": lpr_lk,
        "lpr_cr": lpr_cr,
        "t_act": t_act,
        "t_prev": t_prev,
        "t_next": t_next,
    }


def _compute_human_distances_v6(
    prof: dict[str, Any],
    human_profiles: list[dict[str, Any]],
) -> tuple[float, float, float, float]:
    """Compute human-range-anchored distances: (fric_erb_dist, tract_slope_dist, pct_joint_coupling_dist, glottal_lpr_kurtosis_dist)."""
    if not human_profiles:
        return 0.0, 0.0, 0.0, 0.0

    def _range_excess(val: float, hvals: list[float], scale: float) -> float:
        lo, hi = min(hvals), max(hvals)
        pad = 0.15 * (hi - lo)
        if val < lo - pad:
            return (lo - pad - val) / max(scale, 1e-6)
        if val > hi + pad:
            return (val - (hi + pad)) / max(scale, 1e-6)
        return 0.0

    def _vec_range_excess(vec: list[float], hvecs: list[list[float]], scale: float, min_pad: float = 0.0) -> float:
        arr = np.asarray(vec, dtype=np.float64)
        harr = np.asarray(hvecs, dtype=np.float64)
        lo, hi = harr.min(axis=0), harr.max(axis=0)
        pad = 0.15 * (hi - lo) + min_pad
        ex = np.maximum(0.0, lo - pad - arr) + np.maximum(0.0, arr - (hi + pad))
        return float(np.mean(ex)) / max(scale, 1e-6)

    d_shape = _vec_range_excess(prof["fric_erb_shape"], [h["fric_erb_shape"] for h in human_profiles], scale=2.5)
    d_pools = float(np.mean([
        _range_excess(prof["fric_pool_std_db"][k], [h["fric_pool_std_db"][k] for h in human_profiles], scale=1.5)
        for k in ("1", "2", "4", "8")
    ]))
    d_hf = _range_excess(prof["fric_hf_ratio_db"], [h["fric_hf_ratio_db"] for h in human_profiles], scale=3.5)
    fric_dist = round(max(0.0, 0.45 * d_shape + 0.35 * d_pools + 0.20 * d_hf), 4)

    d_tilt = _range_excess(prof["tract_tilt_db"], [h["tract_tilt_db"] for h in human_profiles], scale=4.0)
    d_sharp = _range_excess(prof["tract_sharpness"], [h["tract_sharpness"] for h in human_profiles], scale=0.20)
    d_cep = _vec_range_excess(prof["tract_cep_mean"], [h["tract_cep_mean"] for h in human_profiles], scale=0.04)
    d_nstd = _range_excess(prof["nasal_std"], [h["nasal_std"] for h in human_profiles], scale=0.30)
    d_nflux = _range_excess(prof["nasal_flux_std"], [h["nasal_flux_std"] for h in human_profiles], scale=0.15)
    tract_dist = round(max(0.0, 0.25 * d_tilt + 0.25 * d_sharp + 0.20 * d_cep + 0.15 * d_nstd + 0.15 * d_nflux), 4)

    d_c0 = _vec_range_excess(prof["pct_c0_triu"], [h["pct_c0_triu"] for h in human_profiles], scale=0.05, min_pad=0.015)
    d_c1 = _vec_range_excess(prof["pct_c1_flat"], [h["pct_c1_flat"] for h in human_profiles], scale=0.05, min_pad=0.015)
    pct_dist = round(max(0.0, 0.60 * d_c0 + 0.40 * d_c1), 4)

    lpr_dist = round(max(0.0, _vec_range_excess(prof["lpr_vec"], [h["lpr_vec"] for h in human_profiles], scale=0.35, min_pad=0.015)), 4)
    return fric_dist, tract_dist, pct_dist, lpr_dist


def evaluate_engine_audio_v6(
    name: str,
    wav_paths: list[Path],
    *,
    workers: int = 8,
    max_clips: int = 100,
    jpc_joblib: Path | None = DEFAULT_JPC,
    sentinel_joblib: Path | None = DEFAULT_SENTINEL,
    run_jpc: bool = True,
) -> dict[str, Any]:
    """Run full v6 Tier A (universal <= 8 kHz), Tier B (>= 32 kHz studio), and Anti-Goodhart Sentinel."""
    paths = sorted(wav_paths)[:max_clips]
    if not paths:
        raise ValueError(f"No audio files for engine {name}")

    t0 = time.perf_counter()
    manifest_sha = _wav_manifest_sha256(paths)
    hsi_idxs = set(np.linspace(0, len(paths) - 1, min(12, len(paths)), dtype=int).tolist())
    phys_idxs = set(np.linspace(0, len(paths) - 1, min(32, len(paths)), dtype=int).tolist())
    tasks = [(str(p), i in hsi_idxs, i in phys_idxs) for i, p in enumerate(paths)]

    if workers > 1 and len(tasks) >= 4:
        max_pool = min(workers, max(1, (os.cpu_count() or 8) // 2))
        with ProcessPoolExecutor(max_workers=max_pool) as ex:
            clip_res = [r for r in ex.map(_analyze_clip_v6_worker, tasks, chunksize=2) if r is not None]
    else:
        clip_res = [r for r in (_analyze_clip_v6_worker(t) for t in tasks) if r is not None]

    if not clip_res:
        raise RuntimeError(f"All audio clips failed to load for {name}")

    native_sr = int(np.median([r["sr_orig"] for r in clip_res]))
    total_s = round(float(sum(r["dur_s"] for r in clip_res)), 2)

    clk_48_meds = {
        str(hm): round(float(np.median([r["clk_48"][str(hm)] for r in clip_res])), 5)
        for hm, _ in CLOCK_HOPS_MS
    }
    best_clk_hop = max(clk_48_meds, key=lambda k: clk_48_meds[k])
    max_clock_s = clk_48_meds[best_clk_hop]
    clock_s_10 = clk_48_meds["10.0"]

    gci_vals = [r["gci_r"] for r in clip_res if math.isfinite(r["gci_r"])]
    pg_vals = [r["pause_grid"] for r in clip_res if math.isfinite(r["pause_grid"])]
    gci_r_med = round(float(np.clip(np.median(gci_vals), 0.0, 1.0)), 4) if gci_vals else None
    pause_grid_db = round(max(0.0, float(np.median(pg_vals))), 3) if pg_vals else 0.0

    # Aggregate v6 physiological metrics
    psht_vals = [r["psht"] for r in clip_res if math.isfinite(r["psht"])]
    msh_vals = [r["mid_sh"] for r in clip_res if math.isfinite(r["mid_sh"])]
    psht_med = round(float(np.clip(np.median(psht_vals), 0.0, 1.0)), 4) if psht_vals else None
    mid_sh_med = round(max(0.0, float(np.median(msh_vals))), 3) if msh_vals else None

    t_act_list = [r["t_act"] for r in clip_res if len(r["t_act"]) > 0]
    if t_act_list:
        X = np.concatenate(t_act_list, axis=0)
        Xs = (X - X.mean(axis=0, keepdims=True)) / (X.std(axis=0, keepdims=True) + 1e-8)
        C0 = np.clip((Xs.T @ Xs) / max(len(Xs), 1), -1.0, 1.0)
        c0_triu = [round(float(v), 5) for v in C0[np.triu_indices(12, k=1)]]
    else:
        c0_triu = [0.0] * 66

    t_prev_list = [r["t_prev"] for r in clip_res if len(r["t_prev"]) > 0]
    t_next_list = [r["t_next"] for r in clip_res if len(r["t_next"]) > 0]
    if t_prev_list and t_next_list:
        Xp = np.concatenate(t_prev_list, axis=0)
        Xn = np.concatenate(t_next_list, axis=0)
        Xps = (Xp - Xp.mean(axis=0, keepdims=True)) / (Xp.std(axis=0, keepdims=True) + 1e-8)
        Xns = (Xn - Xn.mean(axis=0, keepdims=True)) / (Xn.std(axis=0, keepdims=True) + 1e-8)
        C1 = np.clip((Xps.T @ Xns) / max(len(Xps), 1), -1.0, 1.0)
        c1_flat = [round(float(v), 5) for v in C1.ravel()]
    else:
        c1_flat = [0.0] * 144

    lk_list = [r["lpr_lk"] for r in clip_res if len(r["lpr_lk"]) > 0]
    cr_list = [r["lpr_cr"] for r in clip_res if len(r["lpr_cr"]) > 0]
    if lk_list and cr_list:
        lk_all = np.concatenate(lk_list)
        cr_all = np.concatenate(cr_list)
        lpr_vec = [
            round(float(np.median(lk_all)), 4),
            round(float(np.quantile(lk_all, 0.75) - np.quantile(lk_all, 0.25)), 4),
            round(float(np.quantile(lk_all, 0.90)), 4),
            round(float(np.median(cr_all)), 4),
        ]
    else:
        lpr_vec = [0.0, 0.0, 0.0, 0.0]

    # Pooled 48 kHz waveform analysis (tile 8-PC, envelope prominence, ERB/tract profile)
    pool_paths = [Path(r["path"]) for r in clip_res[:40]]
    wavs_48: list[np.ndarray] = []
    for p in pool_paths:
        y, sro = sf.read(str(p), dtype="float64")
        if y.ndim > 1:
            y = y.mean(axis=1)
        if sro != SR:
            y = soxr.resample(y, sro, SR, quality="HQ").astype(np.float64)
        wavs_48.append(y)

    yb_48_list = [_bandpass_sos(w, 4000.0, 8000.0, SR) for w in wavs_48]
    env_48 = _envelope_prominence_analysis(yb_48_list)
    tile_by_hop = {str(hm): round(_tile_8pc_capture_for_hop(yb_48_list, hs)[0], 2) for hm, hs in TILE_HOPS_MS}
    best_tile_hop = max(tile_by_hop, key=lambda k: tile_by_hop[k])

    profile = _extract_fric_and_tract_profile(wavs_48)
    profile["pct_c0_triu"] = c0_triu
    profile["pct_c1_flat"] = c1_flat
    profile["lpr_vec"] = lpr_vec

    # Tier B: STRICTLY null whenever native_sr < 32000; 12-16 kHz tile only >= 44100
    tier_b: dict[str, Any] | None = None
    if native_sr >= 32_000:
        yb_812_list = [_bandpass_sos(w, 8000.0, 12000.0, SR) for w in wavs_48]
        env_812 = _envelope_prominence_analysis(yb_812_list)
        t812_10, _ = _tile_8pc_capture_for_hop(yb_812_list, HOP_10MS)
        t1216_10: float | None = None
        if native_sr >= 44_100:
            yb_1216_list = [_bandpass_sos(w, 12000.0, 16000.0, SR) for w in wavs_48]
            t1216_10 = round(_tile_8pc_capture_for_hop(yb_1216_list, HOP_10MS)[0], 2)
        clk_812_vals = [r["clk_812"]["10.0"] for r in clip_res if r["clk_812"]]
        clk_812_10 = round(float(np.median(clk_812_vals)), 5) if clk_812_vals else None

        air_rows = [r["air_psd"] for r in clip_res if r["air_psd"] is not None]
        air_12k = None
        if air_rows:
            freqs48 = np.fft.rfftfreq(2048, d=1.0 / SR)
            psd_db = 10.0 * np.log10(np.mean(air_rows, axis=0) + 1e-16)
            f_lo_m = (freqs48 >= 9000.0) & (freqs48 <= 10500.0)
            f_mid_m = (freqs48 >= 11200.0) & (freqs48 <= 13200.0)
            f_hi_m = (freqs48 >= 13800.0) & (freqs48 <= (15200.0 if native_sr >= 44_100 else 15000.0))
            fl_c, fh_c = float(np.mean(freqs48[f_lo_m])), float(np.mean(freqs48[f_hi_m]))
            yl, yh = float(np.median(psd_db[f_lo_m])), float(np.median(psd_db[f_hi_m]))
            y_lin = yl + (yh - yl) * ((freqs48[f_mid_m] - fl_c) / max(fh_c - fl_c, 1.0))
            y_mid = np.convolve(psd_db[f_mid_m], np.ones(5) / 5.0, mode="same")
            air_12k = round(max(0.0, float(np.max(np.abs(y_mid[2:-2] - y_lin[2:-2])))), 3)

        tier_b = {
            "air_12khz_ridge_db": air_12k,
            "tile_8pc_8_12k_pct": round(t812_10, 2),
            "tile_8pc_12_16k_pct": t1216_10,
            "clock_s_8_12k": clk_812_10,
            "env_100hz_8_12k_db": env_812["env_100hz_db"],
        }

    # Strictly separated Anti-Goodhart Sentinels (NEVER part of v6_super_loss or training!)
    jpc_mean = jpc_med = None
    frozen_sent = None
    sent_ver_parts: list[str] = []
    if run_jpc and native_sr >= 44_100 and jpc_joblib and jpc_joblib.exists():
        try:
            from build_v5_refbank import score_wavs_jpc_frozen

            jr = score_wavs_jpc_frozen([str(p) for p in paths[:32]], jpc_joblib, workers=min(workers, 8))
            if math.isfinite(float(jr["p_human_mean"])):
                jpc_mean = round(float(np.clip(jr["p_human_mean"], 0.0, 1.0)), 4)
                jpc_med = round(float(np.clip(jr["p_human_median"], 0.0, 1.0)), 4)
                sent_ver_parts.append("jpc_frozen_v5")
        except Exception as exc:
            print(f"[eval_v6] JPC-frozen warning for {name}: {exc}", flush=True)

    if sentinel_joblib and sentinel_joblib.exists():
        try:
            import joblib  # type: ignore

            model = joblib.load(str(sentinel_joblib))
            if hasattr(model, "score_wavs"):
                sr_out = model.score_wavs([str(p) for p in paths[:60]])
                val = float(sr_out["p_human_mean"] if isinstance(sr_out, dict) else sr_out)
                if math.isfinite(val):
                    frozen_sent = round(float(np.clip(val, 0.0, 1.0)), 4)
                    sent_ver_parts.append("sentinel_common_v6")
        except Exception as exc:
            print(f"[eval_v6] Common sentinel warning for {name}: {exc}", flush=True)

    elapsed_s = round(time.perf_counter() - t0, 2)
    print(
        f"[eval_v6] {name:26s} n={len(clip_res):3d} sr={native_sr:5d} "
        f"maxEnv={env_48['max_env_prom_db']:5.2f}dB maxTile={tile_by_hop[best_tile_hop]:5.1f}% "
        f"psht={str(psht_med):>6s} midSh={str(mid_sh_med):>5s}dB "
        f"air12={str(tier_b['air_12khz_ridge_db'] if tier_b else None):>6s} ({elapsed_s:.1f}s)",
        flush=True,
    )

    return {
        "n_utts": len(clip_res),
        "total_audio_sec": total_s,
        "native_sr_hz": native_sr,
        "wav_manifest_sha256": manifest_sha,
        "tier_a": {
            "clock_s_10ms": clock_s_10,
            "max_clock_s_hop_sweep": max_clock_s,
            "worst_clock_hop_ms": float(best_clk_hop),
            "env_100hz_db": env_48["env_100hz_db"],
            "env_200hz_db": env_48["env_200hz_db"],
            "env_300hz_db": env_48["env_300hz_db"],
            "max_env_prom_db_60_250hz": env_48["max_env_prom_db"],
            "peak_env_freq_hz": env_48["peak_env_freq_hz"],
            "tile_8pc_10ms_pct": tile_by_hop["10.0"],
            "max_tile_8pc_hop_sweep_pct": tile_by_hop[best_tile_hop],
            "fric_erb_dist": 0.0,
            "tract_slope_dist": 0.0,
            "gci_r_med": gci_r_med,
            "pause_grid_db": pause_grid_db,
            "psht_periodicity_2_4k": psht_med,
            "midband_cepstral_sharpness": mid_sh_med,
            "pct_joint_coupling_dist": 0.0,
            "glottal_lpr_kurtosis_dist": 0.0,
        },
        "tier_b": tier_b,
        "anti_goodhart_sentinel": {
            "excluded_from_training_target": True,
            "sentinel_version": "+".join(sent_ver_parts) if sent_ver_parts else None,
            "frozen_sentinel_p_human": frozen_sent,
            "jpc_frozen_p_human_mean": jpc_mean,
            "jpc_frozen_p_human_median": jpc_med,
        },
        "profile": profile,
        "diagnostics": {
            "clock_by_hop_4_8k": clk_48_meds,
            "tile_by_hop_4_8k": tile_by_hop,
            "best_tile_hop_ms": float(best_tile_hop),
        },
    }


def load_v5_entries(v5_dir: Path = V5_ENGINES_DIR) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    if not v5_dir.exists():
        return out
    for fp in sorted(v5_dir.glob("*.json")):
        try:
            d = json.loads(fp.read_text(encoding="utf-8"))
            out[d["engine_id"]] = d
        except Exception:
            continue
    return out


def discover_local_wav_sources(extra_wav_roots: list[Path] | None = None) -> dict[str, dict[str, Any]]:
    """Locate all waveform directories available on this host across local NVMe & shared external storage."""
    sources: dict[str, dict[str, Any]] = {}

    def _reg(eid: str, wdir: Path, pat: str, is_human: bool = False) -> None:
        if eid in sources or not wdir.is_dir():
            return
        files = sorted(wdir.glob(pat))
        if len(files) >= 5:
            sources[eid] = {"engine_id": eid, "wav_dir": str(wdir), "glob": pat, "is_human": is_human}

    # 1. Local NVMe /tmp/xsr_v6_bench_wavs + shared /mnt/xbabe3-external/xsr/v6_studio/bench_wavs
    for root in [Path("/tmp/xsr_v6_bench_wavs"), Path("/mnt/xbabe3-external/xsr/v6_studio/bench_wavs")] + list(extra_wav_roots or []):
        if not root.is_dir():
            continue
        for sub in sorted(root.iterdir()):
            if not sub.is_dir():
                continue
            is_h = sub.name.startswith("real_human_")
            if len(list(sub.glob("*.flac"))) >= 5:
                _reg(sub.name, sub, "*.flac", is_human=is_h)
            elif len(list(sub.glob("*.wav"))) >= 5:
                _reg(sub.name, sub, "*.wav", is_human=is_h)

    # 2. Cached OSS competitors from M4 Max & GPU benchmark suites
    cached_dirs = [
        ("kokoro_82m", "/mnt/xbabe3-external/xsr/bench/wavs_m4max_cased/kokoro_82m/dev_clean100_cased"),
        ("kokoro_82m_gpu", "/mnt/xbabe3-external/xsr/bench/wavs_gpu/kokoro_82m_gpu/dev_clean100_cased"),
        ("piper_vits", "/mnt/xbabe3-external/xsr/bench/wavs_m4max_cased/piper_vits/dev_clean100_cased"),
        ("kitten_nano", "/mnt/xbabe3-external/xsr/bench/wavs_m4max_cased/kitten_nano/dev_clean100_cased"),
        ("supertonic_3", "/mnt/xbabe3-external/xsr/bench/wavs_m4max_cased/supertonic_3/dev_clean100_cased"),
        ("qwen3_tts_06b_mlx", "/mnt/xbabe3-external/xsr/bench/wavs_m4max_cased/qwen3_tts_06b_mlx/dev_clean100_cased"),
        ("soprano_1_1_gpu", "/mnt/xbabe3-external/xsr/bench/wavs_gpu/soprano_1_1_gpu/dev_clean100_cased"),
        ("phonon_31m", "/mnt/xbabe3-external/xsr/bench/wavs_m4max_cased/phonon_31m/dev_clean100_cased"),
        ("nano_edge_v23", "/mnt/xbabe3-external/xsr/bench/wavs_m4max_cased/nano_edge_v23/dev_clean100_cased"),
        ("pivo_1_4m", "/mnt/xbabe3-external/xsr/bench/wavs_m4max_cased/pivo_1_4m/dev_clean100_cased"),
    ]
    for eid, wd in cached_dirs:
        _reg(eid, Path(wd), "*.wav", is_human=False)

    # 3. Any additional v5 competitor wavs directory if present on this shard host
    v5_wav_root = Path("/mnt/xbabe3-external/xsr/v5_studio/competitor_bench/wavs")
    if v5_wav_root.is_dir():
        for sub in sorted(v5_wav_root.iterdir()):
            if sub.is_dir():
                _reg(sub.name, sub, "*.wav", is_human=sub.name.startswith(("human_", "real_human_")))

    return sources


def build_v6_entry_from_waveform(
    engine_id: str,
    ev: dict[str, Any],
    *,
    v5_base: dict[str, Any] | None,
    git_sha: str,
    measured_utc: str,
    host_tag: str,
    overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    ov = overrides or {}
    extra = EXTRA_CATALOG.get(engine_id, {})
    base = v5_base or {}

    display_name = ov.get("display_name") or base.get("display_name") or extra.get("display_name") or engine_id
    category = ov.get("category") or base.get("category") or extra.get("category") or "oss_cpu"
    panel_name = ov.get("panel_name") or base.get("audio_format", {}).get("panel_name") or extra.get("panel_name") or "dev_clean100_cased"

    arch = dict(base.get("architecture") or extra.get("architecture") or {
        "family": "Open-Source Neural TTS",
        "vocoder_type": f"Neural Vocoder ({ev['native_sr_hz'] / 1000:.1f} kHz)",
        "params_m": None,
        "precision": "FP32",
        "license": "unknown",
        "source_id": engine_id,
    })

    perf = dict(base.get("performance") or extra.get("performance") or {
        "hardware_class": "cpu_1core",
        "host_device": f"{host_tag} ({platform.machine()} 1T)",
        "threads": 1,
        "streaming": False,
        "rtfx_med": None,
        "rtfx_pooled": None,
        "ttfb_ms_med": None,
        "lead_silence_ms_med": None,
        "true_ttfa_ms_med": None,
        "peak_rss_mb": None,
        "artifact_mb": None,
    })
    for k in ("rtfx_med", "rtfx_pooled", "ttfb_ms_med", "lead_silence_ms_med", "true_ttfa_ms_med", "peak_rss_mb", "artifact_mb"):
        if ov.get(k) is not None:
            perf[k] = ov[k]

    base_pc = base.get("perceptual") or {}
    utmos_val = ov["utmos22_mean"] if ov.get("utmos22_mean") is not None else base_pc.get("utmos22_mean")
    wer_val = ov["wer_pct"] if ov.get("wer_pct") is not None else base_pc.get("wer_pct")
    perceptual = {
        "utmos22_mean": utmos_val,
        "utmos22_median": ov["utmos22_median"] if ov.get("utmos22_median") is not None else base_pc.get("utmos22_median"),
        "utmos22_p10": base_pc.get("utmos22_p10"),
        "utmos22_max": base_pc.get("utmos22_max"),
        "utmos_judge": ov.get("utmos_judge") or base_pc.get("utmos_judge") or (DEFAULT_UTMOS_JUDGE if utmos_val is not None else None),
        "wer_pct": wer_val,
        "wer_judge": ov.get("wer_judge") or base_pc.get("wer_judge") or (DEFAULT_WER_JUDGE if wer_val is not None else None),
    }

    ta = ev["tier_a"]
    tb = ev["tier_b"] if ev["native_sr_hz"] >= 32_000 else None
    sent = dict(ev["anti_goodhart_sentinel"])
    # Preserve verified v5 JPC-frozen if newly unavailable (e.g. missing joblib on shard) and native_sr >= 44100
    if ev["native_sr_hz"] >= 44_100 and sent["jpc_frozen_p_human_mean"] is None and base:
        b_tb = (base.get("v5_super_loss") or {}).get("tier_b_studio_fullband") or {}
        if b_tb.get("jpc_frozen_p_human_mean") is not None:
            sent["jpc_frozen_p_human_mean"] = b_tb["jpc_frozen_p_human_mean"]
            sent["jpc_frozen_p_human_median"] = b_tb.get("jpc_frozen_p_human_median")
            sent["sentinel_version"] = sent["sentinel_version"] or "jpc_frozen_v5"

    score, terms = compute_v6_super_loss({"tier_a_common_band": ta, "perceptual": perceptual})
    entry = {
        "schema_version": SCHEMA_VERSION,
        "engine_id": engine_id,
        "display_name": display_name,
        "category": category,
        "architecture": arch,
        "audio_format": {
            "native_sr_hz": int(ev["native_sr_hz"]),
            "panel_name": panel_name,
            "n_utts": int(ev["n_utts"]),
            "total_audio_sec": float(ev["total_audio_sec"]),
        },
        "performance": perf,
        "v6_super_loss": {
            "formula_version": FORMULA_VERSION,
            "formula_version_sha256": FORMULA_VERSION_SHA256,
            "composite_score": score,
            "term_breakdown": terms,
            "tier_a_common_band": ta,
            "tier_b_studio_fullband": tb,
        },
        "anti_goodhart_sentinel": sent,
        "perceptual": perceptual,
        "provenance": {
            "measured_utc": measured_utc,
            "git_sha": git_sha,
            "host_os_arch": f"{platform.system()}/{platform.machine()}",
            "host_tag": host_tag,
            "scoring_mode": "waveform_measured",
            "source_receipt_path": str(ev.get("wav_dir") or base.get("provenance", {}).get("source_receipt_path", "")),
            "wav_manifest_sha256": ev["wav_manifest_sha256"],
            "notes": (
                f"Waveform-measured on {ev['n_utts']} clips ({ev['total_audio_sec']:.1f}s) with CPU-only "
                f"v6 Super-Loss & 12-track PCT evaluator on host '{host_tag}'."
            ),
        },
    }
    entry["economics"] = derive_economics(entry)
    return entry


def migrate_v5_entry_to_v6(
    v5_entry: dict[str, Any],
    *,
    git_sha: str,
    measured_utc: str,
    host_tag: str,
) -> dict[str, Any]:
    """Losslessly migrate a verified v5 receipt to v6 schema when raw WAVs live on another shard host.

    Unmeasured v6 waveform-only fields are explicitly set to `null` (NEVER fabricated) and
    `provenance.scoring_mode` is stamped as `v5_migrated_pending_wav_rescore`.
    """
    v5_ta = v5_entry["v5_super_loss"]["tier_a_common_band_4_8k"]
    v5_tb = v5_entry["v5_super_loss"].get("tier_b_studio_fullband")
    sr = int(v5_entry["audio_format"]["native_sr_hz"])

    ta = {
        "clock_s_10ms": v5_ta["clock_s_10ms"],
        "max_clock_s_hop_sweep": v5_ta["max_clock_s_hop_sweep"],
        "worst_clock_hop_ms": v5_ta["worst_clock_hop_ms"],
        "env_100hz_db": v5_ta["env_100hz_db"],
        "env_200hz_db": v5_ta["env_200hz_db"],
        "env_300hz_db": v5_ta["env_300hz_db"],
        "max_env_prom_db_60_250hz": v5_ta["max_env_prom_db_60_250hz"],
        "peak_env_freq_hz": v5_ta["peak_env_freq_hz"],
        "tile_8pc_10ms_pct": v5_ta["tile_8pc_10ms_pct"],
        "max_tile_8pc_hop_sweep_pct": v5_ta["max_tile_8pc_hop_sweep_pct"],
        "fric_erb_dist": v5_ta["fric_erb_dist"],
        "tract_slope_dist": v5_ta["tract_slope_dist"],
        "gci_r_med": v5_ta.get("gci_r_med"),
        "pause_grid_db": v5_ta.get("pause_grid_db"),
        "psht_periodicity_2_4k": None,
        "midband_cepstral_sharpness": None,
        "pct_joint_coupling_dist": None,
        "glottal_lpr_kurtosis_dist": None,
    }
    tb = None
    if sr >= 32_000 and v5_tb is not None:
        tb = {
            "air_12khz_ridge_db": None,
            "tile_8pc_8_12k_pct": v5_tb.get("tile_8pc_8_12k_pct"),
            "tile_8pc_12_16k_pct": v5_tb.get("tile_8pc_12_16k_pct") if sr >= 44_100 else None,
            "clock_s_8_12k": v5_tb.get("clock_s_8_12k"),
            "env_100hz_8_12k_db": v5_tb.get("env_100hz_8_12k_db"),
        }

    jpc_m = v5_tb.get("jpc_frozen_p_human_mean") if (sr >= 44_100 and isinstance(v5_tb, dict)) else None
    jpc_med = v5_tb.get("jpc_frozen_p_human_median") if (sr >= 44_100 and isinstance(v5_tb, dict)) else None
    sent = {
        "excluded_from_training_target": True,
        "sentinel_version": "jpc_frozen_v5" if jpc_m is not None else None,
        "frozen_sentinel_p_human": None,
        "jpc_frozen_p_human_mean": jpc_m,
        "jpc_frozen_p_human_median": jpc_med,
    }

    pc = dict(v5_entry["perceptual"])
    pc.setdefault("utmos_judge", DEFAULT_UTMOS_JUDGE if pc.get("utmos22_mean") is not None else None)
    if pc.get("wer_pct") is not None and not pc.get("wer_judge"):
        pc["wer_judge"] = DEFAULT_WER_JUDGE
    score, terms = compute_v6_super_loss({"tier_a_common_band": ta, "perceptual": pc})
    orig_prov = v5_entry["provenance"]
    entry = {
        "schema_version": SCHEMA_VERSION,
        "engine_id": v5_entry["engine_id"],
        "display_name": v5_entry["display_name"],
        "category": v5_entry["category"],
        "architecture": dict(v5_entry["architecture"]),
        "audio_format": dict(v5_entry["audio_format"]),
        "performance": dict(v5_entry["performance"]),
        "v6_super_loss": {
            "formula_version": FORMULA_VERSION,
            "formula_version_sha256": FORMULA_VERSION_SHA256,
            "composite_score": score,
            "term_breakdown": terms,
            "tier_a_common_band": ta,
            "tier_b_studio_fullband": tb,
        },
        "anti_goodhart_sentinel": sent,
        "perceptual": pc,
        "provenance": {
            "measured_utc": orig_prov.get("measured_utc", measured_utc),
            "git_sha": orig_prov.get("git_sha", git_sha),
            "host_os_arch": orig_prov.get("host_os_arch", f"{platform.system()}/{platform.machine()}"),
            "host_tag": host_tag,
            "scoring_mode": "v5_migrated_pending_wav_rescore",
            "source_receipt_path": f"benchmarks/v5/engines/{v5_entry['engine_id']}.json",
            "wav_manifest_sha256": orig_prov["wav_manifest_sha256"],
            "notes": (
                f"Migrated from verified v5 receipt with canonical v6 WER+clock composite; "
                f"awaiting shard WAV rescore for PCT/PSHT/LPR/air_12khz. ({orig_prov.get('notes', '')})"
            ).strip(),
        },
    }
    entry["economics"] = derive_economics(entry)
    return entry


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--engines-dir", default=str(DEFAULT_ENGINES_DIR))
    ap.add_argument("--out-json", default=str(DEFAULT_RECEIPT))
    ap.add_argument("--ref-profile-json", default=str(DEFAULT_REF_PROFILE))
    ap.add_argument("--shard-manifest", default=str(DEFAULT_SHARD_MANIFEST), help="Path to §7 shard_manifest.tsv")
    ap.add_argument("--stage", default="score", choices=list(VALID_STAGES), help="Pipeline stage logged to shard_manifest.tsv")
    ap.add_argument("--resume", action="store_true", help="Skip engines whose waveform-measured receipt SHA-256 & formula pin already match")
    ap.add_argument("--wav-root", action="append", default=[], help="Additional WAV root(s) containing <engine_id>/*.{wav,flac}")
    ap.add_argument("--host-tag", default=socket.gethostname(), help="Shard worker host tag (e.g., xbabe0..xbabe4)")
    ap.add_argument(
        "--fleet-host",
        default="",
        choices=[""] + sorted(FLEET_HOSTS.keys()),
        help="Auto-configure 5-node fleet sharding preset (xbabe0 128c, xbabe1 102c, xbabe2 128c, xbabe3 128c, xbabe4 32c)",
    )
    ap.add_argument("--shard-index", type=int, default=0, help="0-based fleet shard index when --shard-total > 1")
    ap.add_argument("--shard-total", type=int, default=1, help="Total number of fleet shards (e.g. 5 across xbabe0..xbabe4)")
    ap.add_argument("--engine-parallel", type=int, default=0, help="Concurrent engines per host (0 = auto from --fleet-host or 1)")
    ap.add_argument("--list-shards", action="store_true", help="Print deterministic fleet shard assignment and exit")
    ap.add_argument("--engines", default="", help="Comma-separated shard subset of engine_ids to evaluate")
    ap.add_argument("--seed-from-v5", action="store_true", help="Migrate any v5 engines without local WAVs cleanly as pending rescore")
    ap.add_argument("--workers", type=int, default=0, help="Clip workers per engine (0 = auto from --fleet-host or 8)")
    ap.add_argument("--max-clips", type=int, default=100)
    ap.add_argument("--jpc-joblib", default=str(DEFAULT_JPC))
    ap.add_argument("--sentinel-joblib", default=str(DEFAULT_SENTINEL))
    ap.add_argument("--recompute-jpc", action="store_true", help="Recompute JPC-frozen even when verified v5 JPC score exists")
    ap.add_argument("--validate", action="store_true")
    ap.add_argument("--skip-paper-tex", action="store_true")
    # Incremental single-engine drop-in mode
    ap.add_argument("--add-engine", default="")
    ap.add_argument("--add-dir", default="")
    ap.add_argument("--add-label", default="")
    ap.add_argument("--add-category", default="xsr", choices=["real_human", "xsr", "oss_cpu", "oss_gpu"])
    ap.add_argument("--add-utmos", type=float, default=None)
    ap.add_argument("--add-wer", type=float, default=None)
    ap.add_argument("--add-rtfx", type=float, default=None)
    ap.add_argument("--add-ttfa", type=float, default=None)
    ap.add_argument("--add-mb", type=float, default=None)
    args = ap.parse_args()

    # Apply 5-node fleet host preset cleanly if specified
    fleet_weights: list[int] | None = None
    if args.fleet_host:
        fh = FLEET_HOSTS[args.fleet_host]
        args.host_tag = args.fleet_host
        if args.shard_total == 1:
            args.shard_total = len(FLEET_HOSTS)
            args.shard_index = fh["shard_index"]
        if args.workers <= 0:
            args.workers = fh["default_workers"]
        if args.engine_parallel <= 0:
            args.engine_parallel = fh["default_engine_parallel"]
        fleet_weights = [FLEET_HOSTS[h]["cores"] for h in sorted(FLEET_HOSTS.keys())]
    else:
        if args.workers <= 0:
            args.workers = 8
        if args.engine_parallel <= 0:
            args.engine_parallel = 1
        if args.shard_total == len(FLEET_HOSTS):
            fleet_weights = [FLEET_HOSTS[h]["cores"] for h in sorted(FLEET_HOSTS.keys())]

    if not (0 <= args.shard_index < max(1, args.shard_total)):
        raise SystemExit(f"--shard-index ({args.shard_index}) must be in [0, {args.shard_total - 1}]")

    engines_dir = Path(args.engines_dir)
    engines_dir.mkdir(parents=True, exist_ok=True)
    ref_path = Path(args.ref_profile_json)
    manifest_path = Path(args.shard_manifest) if args.shard_manifest else None
    out_json = Path(args.out_json)
    if (args.shard_total > 1 or args.engines) and args.out_json == str(DEFAULT_RECEIPT):
        out_json = DEFAULT_RECEIPT.with_name(f"competitor_v6_superloss_receipt__{args.host_tag}.json")
    jpc_path = Path(args.jpc_joblib) if args.jpc_joblib else None
    sent_path = Path(args.sentinel_joblib) if args.sentinel_joblib else None
    git_sha = _git_sha()
    measured_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    v5_entries = load_v5_entries()

    # Incremental single-engine mode
    if args.add_engine:
        if not args.add_dir or not os.path.isdir(args.add_dir):
            raise SystemExit("--add-engine requires a valid --add-dir")
        if not ref_path.exists():
            raise SystemExit(f"Human reference profiles JSON required at {ref_path}")
        human_profiles = list(json.loads(ref_path.read_text(encoding="utf-8")).values())
        wavs = sorted(list(Path(args.add_dir).glob("*.wav")) + list(Path(args.add_dir).glob("*.flac")))
        ev = evaluate_engine_audio_v6(
            args.add_engine, wavs, workers=args.workers, max_clips=args.max_clips,
            jpc_joblib=jpc_path, sentinel_joblib=sent_path,
        )
        ev["wav_dir"] = args.add_dir
        fric_d, tract_d, pct_d, lpr_d = _compute_human_distances_v6(ev["profile"], human_profiles)
        ev["tier_a"]["fric_erb_dist"] = fric_d
        ev["tier_a"]["tract_slope_dist"] = tract_d
        ev["tier_a"]["pct_joint_coupling_dist"] = pct_d
        ev["tier_a"]["glottal_lpr_kurtosis_dist"] = lpr_d
        ov = {
            "display_name": args.add_label or None,
            "category": args.add_category,
            "utmos22_mean": args.add_utmos,
            "utmos22_median": args.add_utmos,
            "wer_pct": args.add_wer,
            "rtfx_med": args.add_rtfx,
            "rtfx_pooled": args.add_rtfx,
            "true_ttfa_ms_med": args.add_ttfa,
            "ttfb_ms_med": args.add_ttfa,
            "artifact_mb": args.add_mb,
        }
        entry = build_v6_entry_from_waveform(
            args.add_engine, ev, v5_base=v5_entries.get(args.add_engine),
            git_sha=git_sha, measured_utc=measured_utc, host_tag=args.host_tag, overrides=ov,
        )
        ep = engines_dir / f"{args.add_engine}.json"
        _atomic_write_json(ep, entry)
        print(f"[eval_v6] Wrote incremental v6 entry -> {ep} (v6_super_loss={entry['v6_super_loss']['composite_score']:.4f})")
        return 0

    # Batch / multi-host sharded evaluation mode
    sources = discover_local_wav_sources([Path(w) for w in args.wav_root])
    all_known_nonhuman = sorted(
        (set(sources.keys()) | set(v5_entries.keys()))
        - {eid for eid, info in sources.items() if info["is_human"]}
        - {eid for eid, ve in v5_entries.items() if ve.get("category") == "real_human"}
    )
    shard_total_eff = args.shard_total if args.shard_total > 1 else (len(FLEET_HOSTS) if args.list_shards else 1)
    weights_eff = fleet_weights or ([FLEET_HOSTS[h]["cores"] for h in sorted(FLEET_HOSTS.keys())] if shard_total_eff == len(FLEET_HOSTS) else None)
    shard_buckets = assign_fleet_shards(all_known_nonhuman, shard_total=shard_total_eff, weights=weights_eff)

    if args.list_shards:
        host_names = sorted(FLEET_HOSTS.keys()) if shard_total_eff == len(FLEET_HOSTS) else [f"shard_{i}" for i in range(shard_total_eff)]
        print(f"[eval_v6] Deterministic {shard_total_eff}-node fleet shard plan ({len(all_known_nonhuman)} non-human engines):")
        for idx, b in enumerate(shard_buckets):
            hn = host_names[idx]
            cores = FLEET_HOSTS[hn]["cores"] if hn in FLEET_HOSTS else "?"
            print(f"  shard {idx} ({hn:6s}, {str(cores):>3s}c): {len(b):2d} engines -> {','.join(b)}")
        return 0

    if args.engines:
        shard_filter: set[str] | None = {s.strip() for s in args.engines.split(",") if s.strip()}
    elif args.shard_total > 1:
        shard_filter = set(shard_buckets[args.shard_index])
        if args.shard_index == 0:
            shard_filter |= {eid for eid, info in sources.items() if info["is_human"]}
    else:
        shard_filter = None

    # Pass 1: Evaluate or load human reference profiles
    human_profiles_map: dict[str, dict[str, Any]] = {}
    if ref_path.exists():
        try:
            human_profiles_map = json.loads(ref_path.read_text(encoding="utf-8"))
        except Exception:
            human_profiles_map = {}

    def _needs_jpc(eid: str) -> bool:
        if args.recompute_jpc:
            return True
        b = v5_entries.get(eid)
        if not b:
            return True
        b_tb = (b.get("v5_super_loss") or {}).get("tier_b_studio_fullband") or {}
        return b_tb.get("jpc_frozen_p_human_mean") is None

    eval_cache: dict[str, dict[str, Any]] = {}
    human_ids = [eid for eid, info in sources.items() if info["is_human"]]
    for eid in sorted(human_ids):
        if shard_filter is not None and eid not in shard_filter and eid in human_profiles_map:
            continue
        info = sources[eid]
        wavs = sorted(Path(info["wav_dir"]).glob(info["glob"]))
        ev = evaluate_engine_audio_v6(
            eid, wavs, workers=args.workers, max_clips=args.max_clips,
            jpc_joblib=jpc_path, sentinel_joblib=sent_path, run_jpc=_needs_jpc(eid),
        )
        ev["wav_dir"] = info["wav_dir"]
        eval_cache[eid] = ev
        human_profiles_map[eid] = ev["profile"]

    if not human_profiles_map:
        raise SystemExit("No real-human reference corpora available to anchor v6 physiological distances!")

    _atomic_write_json(ref_path, human_profiles_map)
    human_profiles = list(human_profiles_map.values())

    written_entries: list[dict[str, Any]] = []

    def _emit_engine(eid: str, ev: dict[str, Any], started_mt: str = "") -> None:
        fric_d, tract_d, pct_d, lpr_d = _compute_human_distances_v6(ev["profile"], human_profiles)
        ev["tier_a"]["fric_erb_dist"] = fric_d
        ev["tier_a"]["tract_slope_dist"] = tract_d
        ev["tier_a"]["pct_joint_coupling_dist"] = pct_d
        ev["tier_a"]["glottal_lpr_kurtosis_dist"] = lpr_d
        entry = build_v6_entry_from_waveform(
            eid, ev, v5_base=v5_entries.get(eid),
            git_sha=git_sha, measured_utc=measured_utc, host_tag=args.host_tag,
        )
        ep = engines_dir / f"{eid}.json"
        _atomic_write_json(ep, entry)
        written_entries.append(entry)
        if manifest_path is not None:
            upsert_shard_manifest(
                manifest_path,
                engine_id=eid,
                stage=args.stage,
                host=args.host_tag,
                workers=args.workers,
                wav_root=str(ev.get("wav_dir", "")),
                status="done",
                receipt_path=str(ep),
                sha256=entry["provenance"]["wav_manifest_sha256"],
                started_mt=started_mt or _now_mt(),
                finished_mt=_now_mt(),
            )

    # Flush evaluated human references immediately
    for eid in sorted(eval_cache.keys()):
        _emit_engine(eid, eval_cache[eid])

    # Pass 2: Evaluate non-human local WAV sources (with optional --resume skip & engine-level parallelism)
    nonhuman_todo = [
        eid for eid in sorted(sources.keys())
        if eid not in eval_cache and not sources[eid]["is_human"] and (shard_filter is None or eid in shard_filter)
    ]

    def _run_one_engine(eid: str) -> tuple[str, dict[str, Any] | None, str]:
        info = sources[eid]
        wavs = sorted(Path(info["wav_dir"]).glob(info["glob"]))
        t_start_mt = _now_mt()
        if args.resume:
            skip_ok, cur_sha = can_resume_skip(eid, wavs, engines_dir, max_clips=args.max_clips)
            if skip_ok:
                print(f"[eval_v6] RESUME SKIP {eid:26s} (sha256={cur_sha[:12]} matches receipt & formula pin)", flush=True)
                if manifest_path is not None:
                    upsert_shard_manifest(
                        manifest_path,
                        engine_id=eid,
                        stage=args.stage,
                        host=args.host_tag,
                        workers=args.workers,
                        wav_root=info["wav_dir"],
                        status="skipped_cached",
                        receipt_path=str(engines_dir / f"{eid}.json"),
                        sha256=cur_sha,
                        started_mt=t_start_mt,
                        finished_mt=_now_mt(),
                    )
                return eid, None, t_start_mt
        ev = evaluate_engine_audio_v6(
            eid, wavs, workers=args.workers, max_clips=args.max_clips,
            jpc_joblib=jpc_path, sentinel_joblib=sent_path, run_jpc=_needs_jpc(eid),
        )
        ev["wav_dir"] = info["wav_dir"]
        return eid, ev, t_start_mt

    if args.engine_parallel > 1 and len(nonhuman_todo) > 1:
        with ThreadPoolExecutor(max_workers=min(args.engine_parallel, len(nonhuman_todo))) as tex:
            for eid, ev, t_start_mt in tex.map(_run_one_engine, nonhuman_todo):
                if ev is not None:
                    eval_cache[eid] = ev
                    _emit_engine(eid, ev, started_mt=t_start_mt)
    else:
        for eid in nonhuman_todo:
            eid, ev, t_start_mt = _run_one_engine(eid)
            if ev is not None:
                eval_cache[eid] = ev
                _emit_engine(eid, ev, started_mt=t_start_mt)

    # Pass 4: Optionally migrate remaining v5 entries cleanly without fabricating unmeasured v6 fields
    if args.seed_from_v5:
        for eid, v5_e in sorted(v5_entries.items()):
            if eid in eval_cache:
                continue
            if shard_filter is not None and eid not in shard_filter:
                continue
            ep = engines_dir / f"{eid}.json"
            # Never overwrite an already waveform-measured entry with a migrated one
            if ep.exists():
                try:
                    existing = json.loads(ep.read_text(encoding="utf-8"))
                    if existing.get("provenance", {}).get("scoring_mode") == "waveform_measured":
                        continue
                except Exception:
                    pass
            entry = migrate_v5_entry_to_v6(v5_e, git_sha=git_sha, measured_utc=measured_utc, host_tag=args.host_tag)
            _atomic_write_json(ep, entry)
            written_entries.append(entry)

    # Diagnostic receipt
    receipt = {
        "schema_version": SCHEMA_VERSION,
        "formula_version": FORMULA_VERSION,
        "measured_utc": measured_utc,
        "host_tag": args.host_tag,
        "shard_index": args.shard_index,
        "shard_total": args.shard_total,
        "git_sha": git_sha,
        "human_corpora": sorted(human_profiles_map.keys()),
        "n_written": len(written_entries),
        "n_waveform_measured": len(eval_cache),
        "entries": [
            {
                "engine_id": e["engine_id"],
                "scoring_mode": e["provenance"]["scoring_mode"],
                "v6_super_loss": e["v6_super_loss"]["composite_score"],
                "term_breakdown": e["v6_super_loss"]["term_breakdown"],
            }
            for e in sorted(written_entries, key=lambda x: x["v6_super_loss"]["composite_score"])
        ],
    }
    _atomic_write_json(out_json, receipt)
    print(f"[eval_v6] Completed: wrote {len(written_entries)} entries ({len(eval_cache)} waveform-measured) -> {engines_dir}")

    if args.validate:
        cmd = [sys.executable, str(V6_BENCH_DIR / "validate_benchmarks.py"), "--strict"]
        if args.skip_paper_tex:
            cmd.append("--skip-paper-tex")
        rc = subprocess.call(cmd, cwd=str(REPO_ROOT))
        if rc != 0:
            return rc
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
