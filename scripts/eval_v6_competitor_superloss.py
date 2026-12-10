#!/usr/bin/env python3
"""Sample-Rate-Fair, Hop-Agnostic XSR v6.0.0 Competitor Super-Loss & Physiology Evaluator.

Addresses ALL red-team invariants (RT-1 through RT-9) and Jepson §7 fleet sharding:
  - Pure-CPU (`CUDA_VISIBLE_DEVICES=""`), bounded BLAS threads (`OMP_NUM_THREADS=1`), multi-node
    5-host fleet sharding (`xbabe0` 128c, `xbabe1` 102c, `xbabe2` 128c, `xbabe3` 128c, `xbabe4` 32c)
    with `--fleet-host`, `--shard-index`/`--shard-total`, `--engine-parallel`, `--resume`, and
    flock-protected atomic `/mnt/xbabe3-external/xsr/v6_studio/bench/shard_manifest.tsv`.
  - RT-1: Fail-closed `compute_v6_super_loss` (returns `None` if ANY of 11 inputs is missing; pending
          rows are never scored as 0.0 and stay unranked).
  - RT-3: Single pinned WER judge (`mobiuslabsgmbh/faster-whisper-large-v3-turbo`) + single pinned
          UTMOS judge (`tarepan/SpeechMOS:v1.2.0:utmos22_strong`); NEVER copies mixed-judge WER.
          Supports `--score-perceptual` to run both pinned judges on the exact manifest clip list.
  - RT-4: Full 100-clip coverage on canonical `benchmarks/v6/dev_clean100_cased_ids.txt` across EVERY
          forensic family (zero subsampling to 48/32/12).
  - RT-5: Leave-One-Corpus-Out (LOCO) human calibration + pinned `anchor_set_sha256` & `anchor_corpus_ids`.
  - RT-6: Hardware speed provenance (`speed_host_cpu_model`, `speed_protocol`) + low-RTFx guard.
  - RT-8: Persistent `/mnt/xbabe3-external/xsr/v6_studio/bench_wavs/` only (ZERO `/tmp/` paths) +
          per-clip SHA-256 manifests under `/mnt/xbabe3-external/xsr/v6_studio/bench/clip_manifests/`.
  - RT-9: Separate `native_sr_hz` vs `archive_sr_hz`; Tier-B & JPC gated by `min(native, archive)`.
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
import re
import socket
import subprocess
import sys
import threading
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
import scipy.linalg as sla
import scipy.signal as sig
import soundfile as sf
import soxr

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = Path(__file__).resolve().parent
V6_BENCH_DIR = REPO_ROOT / "benchmarks" / "v6"
V5_ENGINES_DIR = REPO_ROOT / "benchmarks" / "v5" / "engines"
CANONICAL_IDS_PATH = V6_BENCH_DIR / "dev_clean100_cased_ids.txt"
CANONICAL_PROMPTS_PATH = REPO_ROOT / "docs" / "paper" / "data" / "prompts" / "dev_clean100_cased.json"

sys.path.insert(0, str(REPO_ROOT / "python" / "xsr"))
sys.path.insert(0, str(SCRIPTS_DIR))
sys.path.insert(0, str(V6_BENCH_DIR))

from validate_benchmarks import (  # noqa: E402
    BOOTSTRAP_N_BOOT,
    BOOTSTRAP_SEED,
    DEFAULT_UTMOS_JUDGE,
    DEFAULT_WER_JUDGE,
    FORMULA_VERSION,
    FORMULA_VERSION_SHA256,
    PINNED_UTMOS_REPO,
    PINNED_WHISPER_HF_REVISION,
    SCHEMA_VERSION,
    assert_pinned_runtime_versions,
    compute_v6_super_loss,
    compute_v6_super_loss_heldout,
    derive_economics,
)

SR = 48_000
SR16 = 16_000
HOP_10MS = 480
TIER_A_BAND_HZ: tuple[float, float] = (4000.0, 7000.0)  # RT-18: <=0.875 * 8 kHz Nyquist (below 16 kHz resampler roll-off!)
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
DEFAULT_CLIP_MANIFEST_DIR = Path("/mnt/xbabe3-external/xsr/v6_studio/bench/clip_manifests")
DEFAULT_JPC = Path("/mnt/xbabe3-external/xsr/v5_studio/refbank/jpc_frozen_v5.joblib")
DEFAULT_SENTINEL = Path("/mnt/xbabe3-external/xsr/v6_studio/refbank/sentinel_common_v6.joblib")

# RT-41: Pinned 40-speaker LOCO /v3 human anchor bank SHAs (fail-closed on load; NEVER silently rebuilt).
V3_ANCHOR_BANK_FILE_SHA256 = "130edad77290ea9b1d545bff4acabf47276ddac770a3e1ca319053f428ef2411"
V3_ANCHOR_BANK_FULL_SHA256 = "c1618c0f64b862d8fa7ebbc831b1244a95d8fbc10390eb162555b3bf6f8e3df2"

SHARD_MANIFEST_COLS: tuple[str, ...] = (
    "engine_id",
    "stage",
    "host",
    "workers",
    "wav_root",
    "status",
    "receipt_path",
    "sha256",
    "scorer_commit",
    "started_mt",
    "finished_mt",
)
VALID_STAGES: tuple[str, ...] = ("synth", "score", "speed")

# RT-14 + G-1: The 15 OSS engines whose v5 WAVs are no longer on disk -> must be scheduled at stage=synth
MISSING_WAV_SYNTH_ENGINES: frozenset[str] = frozenset({
    "bark_small",
    "coqui_vits_ljs",
    "f5_tts",
    "kokoro_v1_sherpa",
    "matcha_vocos",
    "melotts",
    "mms_tts",
    "parler_mini_v1",
    "piper_amy_medium",
    "piper_ryan_high",
    "pivo_1_4m",
    "pocket_tts",
    "silero_v3",
    "speecht5",
    "vits_ljs_sherpa",
    "vits_vctk_sherpa",
})
PERSISTENT_BENCH_WAVS_ROOT = Path("/mnt/xbabe3-external/xsr/v6_studio/bench_wavs")

# 5-node XSR fleet CPU profiles for deterministic multi-host sharding
FLEET_HOSTS: dict[str, dict[str, Any]] = {
    "xbabe0": {"shard_index": 0, "cores": 128, "default_workers": 8, "default_engine_parallel": 4, "arch": "x86_64"},
    "xbabe1": {"shard_index": 1, "cores": 102, "default_workers": 8, "default_engine_parallel": 4, "arch": "x86_64"},
    "xbabe2": {"shard_index": 2, "cores": 128, "default_workers": 8, "default_engine_parallel": 4, "arch": "x86_64"},
    "xbabe3": {"shard_index": 3, "cores": 128, "default_workers": 4, "default_engine_parallel": 1, "arch": "x86_64"},
    "xbabe4": {"shard_index": 4, "cores": 32,  "default_workers": 4, "default_engine_parallel": 2, "arch": "arm64"},
}

# RT-9: True model native sample rates (Hz) where cached M4 Max/GPU archives were saved at 16 kHz
TRUE_NATIVE_SR_MAP: dict[str, int] = {
    "kokoro_82m": 24_000,
    "kokoro_82m_gpu": 24_000,
    "piper_vits": 22_050,
    "kitten_nano": 24_000,
    "supertonic_3": 44_100,
    "qwen3_tts_06b_mlx": 24_000,
    "soprano_1_1_gpu": 32_000,
    "phonon_31m": 24_000,
    "nano_edge_v23": 24_000,
    "pivo_1_4m": 16_000,
}

# C-5: Canonical metadata fixups applied identically during waveform scoring & v5 migration
METADATA_FIXUPS: dict[str, dict[str, Any]] = {
    "kokoro_v1_sherpa": {
        "display_name": "Kokoro v1.0 Multi-Lang FP32 (Sherpa-ONNX, 24 kHz)",
        "architecture": {
            "source_id": "k2-fsa/sherpa-onnx:kokoro-multi-lang-v1_0",
        },
    },
    "phonon_31m": {
        "display_name": "Phonon-31M (Q8 GGUF)",
        "architecture": {
            "precision": "Q8 GGUF",
        },
    },
}


def _normalize_cpu_label(label: str | None) -> str | None:
    """C-5: Ensure Threadripper PRO 3995WX is always labeled Zen 2 (never Zen 3)."""
    if not isinstance(label, str):
        return label
    out = re.sub(r"(3995WX[^)]*)\bZen\s*3\b", r"\1Zen 2", label, flags=re.IGNORECASE)
    if "3995WX" in out and "zen 2" not in out.lower():
        out = out.replace("3995WX 64-Cores", "3995WX (Zen 2)")
        if "zen 2" not in out.lower():
            out = out.replace("3995WX", "3995WX (Zen 2)")
    return out


def _apply_metadata_fixups(
    engine_id: str,
    display_name: str,
    arch: dict[str, Any],
    perf: dict[str, Any],
) -> str:
    fx = METADATA_FIXUPS.get(engine_id)
    if fx:
        if "display_name" in fx:
            display_name = str(fx["display_name"])
        for ak, av in (fx.get("architecture") or {}).items():
            arch[ak] = av
    if isinstance(perf.get("host_device"), str):
        perf["host_device"] = _normalize_cpu_label(perf["host_device"])
    if isinstance(perf.get("speed_host_cpu_model"), str):
        perf["speed_host_cpu_model"] = _normalize_cpu_label(perf["speed_host_cpu_model"])
    return display_name


EXTRA_CATALOG: dict[str, dict[str, Any]] = {
    "real_human_hifitts_44k": {
        "display_name": "Real Human HiFi-TTS test-clean (44.1 kHz)",
        "category": "real_human",
        "panel_name": "hifitts_test_clean100_balanced_44k",
        "architecture": {
            "family": "Human Multi-Speaker Studio Recording",
            "vocoder_type": "Natural Vocal Tract (44.1 kHz Studio FLAC)",
            "params_m": None,
            "precision": "PCM16/FLAC",
            "license": "CC-BY-4.0",
            "source_id": "nvidia/hifi_tts (speaker-balanced 34/33/33 across spk 6097/9017/92)",
        },
        "performance": {
            "hardware_class": "ground_truth",
            "host_device": "Human Studio Multi-Speaker (44.1 kHz HiFi-TTS)",
            "speed_host_cpu_model": None,
            "speed_protocol": "ground_truth",
            "threads": None,
            "streaming": None,
            "rtfx_med": None,
            "rtfx_pooled": None,
            "ttfb_ms_med": None,
            "compute_ttfa_ms": None,
            "lead_silence_ms_med": None,
            "audible_ttfa_ms": None,
            "true_ttfa_ms_med": None,
            "peak_rss_mb": None,
            "artifact_mb": None,
            "foreign_load_pct": None,
            "speed_run_id": None,
        },
    },
}


def _now_mt() -> str:
    return datetime.now(_MT_TZ).strftime("%Y-%m-%dT%H:%M:%S%z")


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{time.time_ns()}.tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def _infer_speed_metadata(perf: dict[str, Any]) -> tuple[str | None, str]:
    """RT-6: Derive explicit `speed_host_cpu_model` and `speed_protocol` from hardware_class & host_device."""
    hw = str(perf.get("hardware_class") or "")
    host = str(perf.get("host_device") or "")
    if hw == "ground_truth":
        return None, "ground_truth"
    if hw == "gpu_cuda":
        return host, "CUDA single-stream"
    if hw == "gpu_metal":
        return host, "Metal GPU"
    # cpu_1core
    m = re.search(r"\(([^)]+)\)", host)
    cpu_model = m.group(1) if (m and "core" not in m.group(1).lower() and "1c" not in m.group(1).lower()) else host
    return cpu_model, "1-thread taskset pinned core"


def read_shard_manifest(manifest_path: Path = DEFAULT_SHARD_MANIFEST) -> dict[tuple[str, str], dict[str, str]]:
    rows: dict[tuple[str, str], dict[str, str]] = {}
    if not manifest_path.is_file():
        return rows
    with open(manifest_path, "r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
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
    scorer_commit: str,
    started_mt: str,
    finished_mt: str,
) -> None:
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
                "scorer_commit": scorer_commit,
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


def assign_fleet_shards(
    engine_ids: list[str],
    *,
    shard_total: int = 5,
    weights: list[int] | None = None,
) -> list[list[str]]:
    ordered = sorted(dict.fromkeys(engine_ids))
    n = max(1, int(shard_total))
    buckets: list[list[str]] = [[] for _ in range(n)]
    if not ordered:
        return buckets
    if weights is None or len(weights) != n or any(w <= 0 for w in weights):
        for idx, eid in enumerate(ordered):
            buckets[idx % n].append(eid)
        return buckets
    loads = [0.0] * n
    inv_w = [1.0 / float(w) for w in weights]
    for eid in ordered:
        best_i = min(range(n), key=lambda i: (loads[i] + inv_w[i], i))
        buckets[best_i].append(eid)
        loads[best_i] += inv_w[best_i]
    return buckets


def _git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=str(REPO_ROOT), text=True).strip()
    except Exception:
        return "unknown"


def _wav_manifest_with_clips(paths: list[Path], manifest_out: Path | None = None) -> tuple[str, list[tuple[str, int, str]]]:
    """RT-8: Deterministic SHA-256 + per-clip `(filename, size_bytes, sha256)` manifest."""
    h = hashlib.sha256()
    clip_rows: list[tuple[str, int, str]] = []
    for p in sorted(paths):
        fh = hashlib.sha256()
        with open(p, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                fh.update(chunk)
        sz = p.stat().st_size
        dig = fh.hexdigest()
        clip_rows.append((p.name, sz, dig))
        h.update(f"{p.name}:{sz}:{dig}\n".encode("utf-8"))
    if manifest_out is not None:
        manifest_out.parent.mkdir(parents=True, exist_ok=True)
        tmp = manifest_out.with_name(f".{manifest_out.name}.{os.getpid()}.{time.time_ns()}.tmp")
        with open(tmp, "w", encoding="utf-8", newline="") as f:
            f.write("filename\tsize_bytes\tsha256\n")
            for fn, sz, dig in clip_rows:
                f.write(f"{fn}\t{sz}\t{dig}\n")
        tmp.replace(manifest_out)
    return h.hexdigest(), clip_rows


def _wav_manifest_sha256(paths: list[Path]) -> str:
    sha, _ = _wav_manifest_with_clips(paths, manifest_out=None)
    return sha


def load_canonical_utterance_ids() -> list[str]:
    if CANONICAL_IDS_PATH.is_file():
        return [ln.strip() for ln in CANONICAL_IDS_PATH.read_text(encoding="utf-8").splitlines() if ln.strip()]
    return []


def select_canonical_clips(wav_paths: list[Path], max_clips: int = 100, wav_dir: Path | None = None) -> list[Path]:
    """RT-4 & RT-10: Use local `uids.txt` (e.g. locked Jenny `test_153_uids`) or canonical `dev_clean100_cased_ids.txt`."""
    if wav_dir is not None and (wav_dir / "uids.txt").is_file():
        local_ids = [ln.strip() for ln in (wav_dir / "uids.txt").read_text(encoding="utf-8").splitlines() if ln.strip()]
        by_stem = {p.stem: p for p in wav_paths}
        matched = [by_stem[u] for u in local_ids if u in by_stem]
        if matched:
            return matched[:max_clips]
    canon_ids = load_canonical_utterance_ids()
    if canon_ids:
        by_stem = {p.stem: p for p in wav_paths}
        matched = [by_stem[u] for u in canon_ids if u in by_stem]
        if len(matched) >= min(10, len(wav_paths)):
            return matched[:max_clips]
    return sorted(wav_paths)[:max_clips]


def compute_uid_list_sha256(paths: list[Path]) -> str:
    uids = [p.stem for p in paths]
    return hashlib.sha256(("\n".join(uids) + "\n").encode("utf-8")).hexdigest()


def can_resume_skip(
    engine_id: str,
    wav_paths: list[Path],
    engines_dir: Path,
    *,
    max_clips: int,
    expected_scorer_commit: str,
    wav_root: str = "",
) -> tuple[bool, str]:
    """RT-14 + G-2: Skip ONLY when (a) receipt SHA & formula pin match, (b) scorer_commit matches, AND (c) WAVs exist on disk outside /tmp/."""
    ep = engines_dir / f"{engine_id}.json"
    if not ep.is_file() or not wav_paths:
        return False, ""
    if wav_root.startswith("/tmp/"):
        return False, ""
    try:
        existing = json.loads(ep.read_text(encoding="utf-8"))
    except Exception:
        return False, ""
    prov = existing.get("provenance", {})
    if prov.get("scoring_mode") != "waveform_measured":
        return False, ""
    if prov.get("git_sha") != expected_scorer_commit:
        return False, ""
    if str(prov.get("source_receipt_path", "")).startswith("/tmp/"):
        return False, ""
    if existing.get("v6_super_loss", {}).get("formula_version_sha256") != FORMULA_VERSION_SHA256:
        return False, ""
    pc = existing.get("perceptual", {})
    if pc.get("wer_judge") != DEFAULT_WER_JUDGE or pc.get("utmos_judge") != DEFAULT_UTMOS_JUDGE:
        return False, ""
    wdir = Path(wav_root) if wav_root else (wav_paths[0].parent if wav_paths else None)
    chosen = select_canonical_clips(wav_paths, max_clips=max_clips, wav_dir=wdir)
    if not chosen or not all(p.is_file() and not str(p).startswith("/tmp/") for p in chosen):
        return False, ""
    cur_sha = _wav_manifest_sha256(chosen)
    rec_sha = prov.get("wav_manifest_sha256", "")
    return (rec_sha == cur_sha and len(cur_sha) == 64), cur_sha


# ---------------------------------------------------------------------------
# Pure-NumPy / SciPy Core Signal Physics (Full 100-Clip Coverage — RT-4)
# ---------------------------------------------------------------------------

def _sigmoid_np(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def _bandpass_sos(y: np.ndarray, lo: float, hi: float, sr: int = SR, order: int = 6) -> np.ndarray:
    nyq = 0.5 * sr
    sos = sig.butter(order // 2, [max(1e-4, lo / nyq), min(0.999, hi / nyq)], btype="bandpass", output="sos")
    if len(y) < 3 * (len(sos) * 6 + 1):
        return np.zeros_like(y, dtype=np.float64)
    return sig.sosfiltfilt(sos, y).astype(np.float64)


def _extract_onset_sharpness_16k(y16: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """SR-fair stop-release 0.25 ms fast-envelope 20 dB rise time & 8 ms pre-echo in 1.5-7.0 kHz (on 16 kHz copy)."""
    if len(y16) < int(0.30 * SR16):
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)
    yb = _bandpass_sos(y16, 1500.0, 7000.0, SR16, order=6)
    win = 4  # 0.25 ms @ 16 kHz
    sq = yb * yb
    pad_l = win // 2
    pad_r = win - 1 - pad_l
    sq_pad = np.pad(sq, (pad_l, pad_r), mode="reflect")
    cs = np.concatenate(([0.0], np.cumsum(sq_pad)))
    e_fast = (cs[win:] - cs[:-win]) / float(win)
    L = 10.0 * np.log10(np.maximum(e_fast, 1e-14))

    step_1ms = 16  # 1 ms @ 16 kHz
    n_ms = len(e_fast) // step_1ms
    if n_ms < 120:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)
    L1 = 10.0 * np.log10(np.maximum(np.mean(e_fast[: n_ms * step_1ms].reshape(n_ms, step_1ms), axis=1), 1e-14))

    closure_db = -54.0
    jump_db = 26.0
    pos: list[int] = []
    last = -10**9
    for i in range(60, n_ms - 40):
        clo = L1[i - 45 : i - 5]
        med = float(np.median(clo))
        if (
            med < closure_db
            and float(np.max(clo)) < med + 8.0
            and float(np.max(L1[i : i + 6])) > med + jump_db
            and L1[i - 1] < med + 12.0 <= L1[i]
            and i * step_1ms - last >= 1600
        ):
            pos.append(i * step_1ms)
            last = i * step_1ms

    if not pos:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)
    onsets = np.asarray(pos, dtype=np.int64)
    ok = (onsets > 800) & (onsets + 340 < len(L))
    onsets = onsets[ok]
    if len(onsets) == 0:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)

    seg = L[onsets[:, None] + np.arange(-160, 240)[None, :]]            # -10..+15 ms
    floor = np.mean(L[onsets[:, None] + np.arange(-720, -320)[None, :]], axis=-1)  # -45..-20 ms
    # 8 ms pre-onset pre-echo window (-12..-4 ms = -192..-64 samples = 128 samples = 8.0 ms)
    pre_echo = np.mean(L[onsets[:, None] + np.arange(-192, -64)[None, :]], axis=-1) - floor

    above = seg >= (floor[:, None] + 26.0)
    t26 = np.where(np.any(above, axis=-1), np.argmax(above, axis=-1), seg.shape[1] - 17)
    tgrid = np.arange(seg.shape[1])[None, :]
    wwin = (tgrid <= (t26[:, None] + 16)).astype(np.float64)
    lo = _sigmoid_np((seg - (floor[:, None] + 6.0)) / 1.0)
    hi = _sigmoid_np((seg - (floor[:, None] + 26.0)) / 1.0)
    rise20_ms = np.sum(lo * (1.0 - hi) * wwin, axis=-1) / float(step_1ms)
    return rise20_ms.astype(np.float64), pre_echo.astype(np.float64)


def _extract_cycle_jitter_shimmer_16k(
    y16: np.ndarray,
    lags_10ms: np.ndarray,
    v_strong_10ms: np.ndarray,
) -> tuple[float, float]:
    """SR-fair detrended cycle-level jitter (%) & shimmer (dB) on 16 kHz voiced runs."""
    if len(y16) < 3200 or np.sum(v_strong_10ms) < 8:
        return float("nan"), float("nan")
    sos_lp = sig.butter(4, 3000.0 / (0.5 * SR16), btype="lowpass", output="sos")
    y_lp = sig.sosfiltfilt(sos_lp, y16)
    hop, t0 = 160, 320
    f0_frames = SR16 / np.clip(lags_10ms.astype(np.float64), 33.0, 267.0)
    idx_s = np.clip(np.round((np.arange(len(y16)) - t0) / float(hop)).astype(np.int64), 0, len(f0_frames) - 1)
    f_s = f0_frames[idx_s]
    v_s = v_strong_10ms[idx_s]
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
    cc = np.fft.irfft(
        np.conj(np.fft.rfft(ref, n=nfft, axis=1)) * np.fft.rfft(seg, n=nfft, axis=1),
        n=nfft,
        axis=1,
    )[:, :lmax]
    cs = np.pad(np.cumsum(seg * seg, axis=1), ((0, 0), (1, 0)))
    e0 = (cs[:, wc] - cs[:, 0])[:, None]
    el = cs[:, wc : wc + lmax] - cs[:, :lmax]
    c = cc / np.sqrt(np.maximum(e0 * el, 1e-16))
    lags_grid = np.arange(lmax)[None, :]
    ok = (lags_grid >= 0.8 * per0[:, None]) & (lags_grid <= 1.25 * per0[:, None])
    k = np.clip(np.argmax(np.where(ok, c, -2.0), axis=1), 1, lmax - 2)
    rows_idx = np.arange(len(marks))
    a, b, d = c[rows_idx, k - 1], c[rows_idx, k], c[rows_idx, k + 1]
    denom = a - 2.0 * b + d
    offset = np.where(np.abs(denom) > 1e-9, 0.5 * (a - d) / np.where(np.abs(denom) > 1e-9, denom, 1.0), 0.0)
    period = k.astype(np.float64) + np.clip(offset, -0.5, 0.5)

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


_MOD_ERB_16K_CACHE: np.ndarray | None = None


def _get_mod_erb_16k_fb() -> np.ndarray:
    global _MOD_ERB_16K_CACHE
    if _MOD_ERB_16K_CACHE is None:
        n_fft = 160  # 10 ms @ 16 kHz
        freqs = np.fft.rfftfreq(n_fft, d=1.0 / SR16)
        hz_to_erb = lambda f: 21.4 * np.log10(1.0 + 0.00437 * np.asarray(f, dtype=np.float64))
        e_f = hz_to_erb(freqs)
        edges = np.linspace(float(hz_to_erb(TIER_A_BAND_HZ[0])), float(hz_to_erb(TIER_A_BAND_HZ[1])), 10)
        fb = np.zeros((len(freqs), 8), dtype=np.float64)
        for k in range(8):
            lo, ce, hi = edges[k], edges[k + 1], edges[k + 2]
            w = np.clip(np.minimum((e_f - lo) / (ce - lo + 1e-8), (hi - e_f) / (hi - ce + 1e-8)), 0.0, 1.0)
            sw = float(w.sum())
            if sw > 0:
                fb[:, k] = w / sw
        _MOD_ERB_16K_CACHE = fb
    return _MOD_ERB_16K_CACHE


def _extract_mod_gt_12_5hz_share_16k(y16: np.ndarray) -> float:
    """SR-fair envelope modulation power share >12.5 Hz in the common 4.0-7.0 kHz band (on 16 kHz copy)."""
    n_fft, hop = 160, 40  # 10 ms win, 2.5 ms hop -> 400 Hz envelope rate
    if len(y16) < n_fft + hop * 64:
        return float("nan")
    n_frames = 1 + (len(y16) - n_fft) // hop
    s0 = y16.strides[0]
    frames = np.lib.stride_tricks.as_strided(y16, shape=(n_frames, n_fft), strides=(hop * s0, s0))
    hann = np.hanning(n_fft + 1)[:-1]
    P = np.abs(np.fft.rfft(frames * hann[None, :], n=n_fft, axis=1)) ** 2
    E = P @ _get_mod_erb_16k_fb()
    S = 10.0 * np.log10(E + 1e-10)
    S = S - np.mean(S, axis=0, keepdims=True)
    seg_len = min(256, n_frames)
    seg_hop = max(16, seg_len // 4)
    n_seg = 1 + (n_frames - seg_len) // seg_hop
    if n_seg < 1:
        return float("nan")
    w_seg = np.hanning(seg_len + 1)[:-1]
    Pm_acc = np.zeros(seg_len // 2 + 1, dtype=np.float64)
    for s_i in range(n_seg):
        blk = S[s_i * seg_hop : s_i * seg_hop + seg_len]
        blk = blk - np.mean(blk, axis=0, keepdims=True)
        spec_m = np.fft.rfft(blk * w_seg[:, None], axis=0)
        Pm_acc += np.mean(spec_m.real * spec_m.real + spec_m.imag * spec_m.imag, axis=1)
    Pm = Pm_acc / float(n_seg)
    fm = np.fft.rfftfreq(seg_len, d=hop / float(SR16))
    num = float(np.sum(Pm[(fm >= 12.5) & (fm < 60.0)]))
    den = float(np.sum(Pm[(fm >= 1.0) & (fm < 60.0)])) + 1e-12
    return float(np.clip(num / den, 0.0, 1.0))


_PCT_BP_SOS_CACHE: tuple[np.ndarray, np.ndarray] | None = None


def _get_pct_bandpass_sos() -> tuple[np.ndarray, np.ndarray]:
    """2nd-order Butterworth bandpass SOS filters at fs_track = 100 Hz: slow (2-9 Hz) & fast (9-28 Hz)."""
    global _PCT_BP_SOS_CACHE
    if _PCT_BP_SOS_CACHE is None:
        sos_slow = sig.butter(2, [2.0 / 50.0, 9.0 / 50.0], btype="bandpass", output="sos")
        sos_fast = sig.butter(2, [9.0 / 50.0, 28.0 / 50.0], btype="bandpass", output="sos")
        _PCT_BP_SOS_CACHE = (sos_slow, sos_fast)
    return _PCT_BP_SOS_CACHE


def _extract_pct_bandpass_velocities(T12: np.ndarray, act: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute slow (2-9 Hz) and fast (9-28 Hz) bandpass-filtered track velocities on active frames."""
    if len(T12) < 24:
        return np.zeros((0, 12), dtype=np.float64), np.zeros((0, 12), dtype=np.float64)
    sos_slow, sos_fast = _get_pct_bandpass_sos()
    t_slow = sig.sosfiltfilt(sos_slow, T12, axis=0)
    t_fast = sig.sosfiltfilt(sos_fast, T12, axis=0)
    v_slow = np.diff(t_slow, axis=0)
    v_fast = np.diff(t_fast, axis=0)
    act_v = act[1:] & act[:-1]
    if np.sum(act_v) < 8:
        return np.zeros((0, 12), dtype=np.float64), np.zeros((0, 12), dtype=np.float64)
    return v_slow[act_v], v_fast[act_v]


def _pct_bandpass_vec_from_velocities(
    vs_list: list[np.ndarray],
    vf_list: list[np.ndarray],
) -> list[float]:
    """Build 156-dim slow/fast bandpass PCT manifold vector: 66 slow triu + 66 fast triu + 12 cross diag + 12 log std ratio."""
    if not vs_list or not vf_list:
        return [0.0] * 156
    Vs = np.concatenate(vs_list, axis=0)
    Vf = np.concatenate(vf_list, axis=0)
    if len(Vs) < 8 or len(Vf) != len(Vs):
        return [0.0] * 156
    mu_s, mu_f = Vs.mean(axis=0, keepdims=True), Vf.mean(axis=0, keepdims=True)
    sd_s, sd_f = Vs.std(axis=0, keepdims=True) + 1e-8, Vf.std(axis=0, keepdims=True) + 1e-8
    Z_s = (Vs - mu_s) / sd_s
    Z_f = (Vf - mu_f) / sd_f
    n = float(len(Vs))
    C_s = np.clip((Z_s.T @ Z_s) / n, -1.0, 1.0)
    C_f = np.clip((Z_f.T @ Z_f) / n, -1.0, 1.0)
    triu = np.triu_indices(12, k=1)
    cross_d = np.clip(np.mean(Z_s * Z_f, axis=0), -1.0, 1.0)
    e_ratio = np.log((sd_f[0] + 1e-6) / (sd_s[0] + 1e-6))
    vec = np.concatenate([C_s[triu], C_f[triu], cross_d, e_ratio], axis=0)
    return [round(float(x), 5) for x in vec]


def _clock_texture_score(y_band: np.ndarray, hop: int = HOP_10MS, lags: tuple[int, ...] = DEFAULT_LAGS, m_max: int = 32) -> float:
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


def _extract_top_unit_tiles(yb: np.ndarray, hop: int, top_q: float = 0.80) -> np.ndarray:
    nt = len(yb) // hop
    if nt < 5:
        return np.zeros((0, hop), dtype=np.float32)
    tmat = yb[: nt * hop].reshape(nt, hop)
    e = np.sum(tmat * tmat, axis=1)
    thr = float(np.quantile(e, top_q))
    sel = tmat[e >= max(thr, 1e-10)]
    if len(sel) == 0:
        return np.zeros((0, hop), dtype=np.float32)
    unit = sel / np.sqrt(np.sum(sel * sel, axis=1, keepdims=True) + 1e-16)
    return unit.astype(np.float32)


def _tile_8pc_from_clip_tiles(clip_tiles: list[np.ndarray]) -> tuple[float, int]:
    half = max(1, len(clip_tiles) // 2)
    tiles_fit = [t.astype(np.float64) for t in clip_tiles[:half] if len(t) > 0]
    tiles_eval = [t.astype(np.float64) for t in clip_tiles[half:] if len(t) > 0]
    if not tiles_fit or not tiles_eval:
        return 0.0, 0
    X_fit = np.concatenate(tiles_fit, axis=0)
    X_ev = np.concatenate(tiles_eval, axis=0)
    cov = (X_fit.T @ X_fit) / max(len(X_fit), 1)
    _, vecs = np.linalg.eigh(cov)
    proj = X_ev @ vecs[:, -8:]
    return float(np.clip(np.mean(np.sum(proj * proj, axis=1)) * 100.0, 0.0, 100.0)), len(X_ev)


def _env_seg_1ms(yb: np.ndarray) -> np.ndarray:
    n_ms = len(yb) // 48
    if n_ms < 256:
        return np.zeros(0, dtype=np.float32)
    env = np.log(np.mean(yb[: n_ms * 48].reshape(n_ms, 48) ** 2, axis=1) + 1e-12)
    return (env - np.mean(env)).astype(np.float32)


def _envelope_prominence_from_segs(segs: list[np.ndarray]) -> dict[str, float]:
    valid = [s.astype(np.float64) for s in segs if len(s) >= 256]
    if not valid:
        return {"env_100hz_db": 0.0, "env_200hz_db": 0.0, "env_300hz_db": 0.0, "max_env_prom_db": 0.0, "peak_env_freq_hz": 0.0}
    cat = np.concatenate(valid)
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


def _batch_lpc_residual_kurtosis(
    y16: np.ndarray,
    win: int = 400,
    hop: int = 160,
    order: int = 18,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return per-frame (log1p_kurtosis, crest, hilbert_phase_var, glottal_asym) of LPC-18 residual on 16 kHz audio."""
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
    k_ex = np.mean((d * d) ** 2, axis=1) / (v * v) - 3.0
    lk = np.log1p(np.maximum(0.0, k_ex))
    cr = np.max(np.abs(res), axis=1) / sd

    # Analytic Hilbert phase variance of LP residual (amplitude-weighted circular dispersion of dphi)
    z_an = sig.hilbert(d, axis=1)
    prod = z_an[:, 1:] * np.conj(z_an[:, :-1])
    u_ph = prod / (np.abs(prod) + 1e-14)
    w_an = np.abs(z_an[:, 1:]) + 1e-12
    phase_var = np.clip(1.0 - np.abs(np.sum(u_ph * w_an, axis=1)) / np.sum(w_an, axis=1), 0.0, 1.0)

    # Polarity-invariant glottal open/close asymmetry: standardized |skewness| of LP residual
    glottal_asym = np.abs(np.mean((d / sd[:, None]) ** 3, axis=1))
    return lk, cr, phase_var, glottal_asym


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


def _extract_fric_tract_clip(y48: np.ndarray) -> dict[str, Any]:
    """Per-clip ERB frication & vocal-tract statistics computed in parallel inside worker."""
    fb, _ = _get_erb_fb()
    n_fft, hop, win = 2048, 480, 1920
    if len(y48) < win + hop * 8:
        return {}
    rms = float(np.sqrt(np.mean(y48 * y48) + 1e-16))
    if rms < 1e-5:
        return {}
    yn = y48 / rms * 0.1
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
    eps = 1e-9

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

    out: dict[str, Any] = {"pool_stds": {}}
    if np.sum(active_hi) >= 6:
        log_erb = 10.0 * np.log10(erb_p[active_hi] + eps)
        out["fric_shape"] = np.mean(log_erb - np.mean(log_erb, axis=1, keepdims=True), axis=0)
        out["fric_hf"] = float(np.median(10.0 * np.log10(hf_ratio[active_hi] + eps)))

    active_any = (e_voice + e_hi) > 1e-7
    if np.sum(active_any) >= 16:
        erb_act = erb_p[active_any]
        for k in (1, 2, 4, 8):
            if len(erb_act) >= k * 3:
                ep_k = erb_act if k == 1 else erb_act[: (len(erb_act) // k) * k].reshape(-1, k, erb_act.shape[1]).mean(axis=1)
                out["pool_stds"][k] = float(np.mean(np.std(10.0 * np.log10(ep_k + eps), axis=0)))

    voiced = (e_voice > np.quantile(e_voice, 0.35)) & (hf_ratio < 0.20)
    if np.sum(voiced) >= 10:
        Pv = P[voiced]
        out["tract_tilt"] = float(np.median(10.0 * np.log10((Pv[:, low_m].mean(axis=1) + eps) / (Pv[:, mid_m].mean(axis=1) + eps))))
        cep = np.fft.irfft(0.5 * np.log(Pv + eps), n=n_fft, axis=1)
        out["tract_cep"] = np.mean(cep[:, 1 : q_max + 1] * lifter[None, :], axis=0)
        env = np.fft.rfft(cep * full_lifter[None, :], n=n_fft, axis=1).real[:, form_m]
        out["tract_sharp"] = float(np.median(np.std(env, axis=1)))
        r_nasal = np.log((P[:, p0_m].mean(axis=1) + eps) / (P[:, p1_m].mean(axis=1) + eps))
        rv = r_nasal[voiced]
        out["nasal_mean"] = float(np.mean(rv))
        out["nasal_std"] = float(np.std(rv))
        vp = voiced[1:] & voiced[:-1]
        if np.sum(vp) >= 6:
            out["nasal_flux"] = float(np.std(np.diff(r_nasal)[vp]))
    return out


def _aggregate_fric_tract(clip_ft: list[dict[str, Any]]) -> dict[str, Any]:
    fb, _ = _get_erb_fb()
    fric_shape_rows = [d["fric_shape"] for d in clip_ft if "fric_shape" in d]
    fric_hf_ratios = [d["fric_hf"] for d in clip_ft if "fric_hf" in d]
    pool_stds = {k: [d["pool_stds"][k] for d in clip_ft if k in d.get("pool_stds", {})] for k in (1, 2, 4, 8)}
    tract_tilts = [d["tract_tilt"] for d in clip_ft if "tract_tilt" in d]
    tract_sharpness = [d["tract_sharp"] for d in clip_ft if "tract_sharp" in d]
    tract_cep_vecs = [d["tract_cep"] for d in clip_ft if "tract_cep" in d]
    nasal_means = [d["nasal_mean"] for d in clip_ft if "nasal_mean" in d]
    nasal_stds = [d["nasal_std"] for d in clip_ft if "nasal_std" in d]
    nasal_flux_stds = [d["nasal_flux"] for d in clip_ft if "nasal_flux" in d]
    return {
        "fric_erb_shape": [round(x, 4) for x in (np.mean(fric_shape_rows, axis=0).tolist() if fric_shape_rows else [0.0] * fb.shape[1])],
        "fric_pool_std_db": {str(k): round(float(np.median(v)), 4) if v else 0.0 for k, v in pool_stds.items()},
        "fric_hf_ratio_db": round(float(np.median(fric_hf_ratios)), 3) if fric_hf_ratios else -20.0,
        "tract_tilt_db": round(float(np.median(tract_tilts)), 3) if tract_tilts else 0.0,
        "tract_sharpness": round(float(np.median(tract_sharpness)), 4) if tract_sharpness else 0.0,
        "tract_cep_mean": [round(x, 5) for x in (np.mean(tract_cep_vecs, axis=0).tolist() if tract_cep_vecs else [0.0] * 32)],
        "nasal_mean": round(float(np.median(nasal_means)), 4) if nasal_means else 0.0,
        "nasal_std": round(float(np.median(nasal_stds)), 4) if nasal_stds else 0.0,
        "nasal_flux_std": round(float(np.median(nasal_flux_stds)), 4) if nasal_flux_stds else 0.0,
    }


def _measure_lead_silence_ms(y: np.ndarray, sr: int, threshold_dbfs: float = -40.0) -> float:
    """RT-31: Uniform -40 dBFS sample-onset leading-silence detector applied identically to every engine (including XSR)."""
    if len(y) == 0 or sr <= 0:
        return 0.0
    thr = 10.0 ** (threshold_dbfs / 20.0)
    idx = np.where(np.abs(y) >= thr)[0]
    if len(idx) == 0:
        return round(1000.0 * len(y) / float(sr), 2)
    return round(1000.0 * int(idx[0]) / float(sr), 2)


def _analyze_clip_v6_worker(path_str: str) -> dict[str, Any] | None:
    """RT-4 & RT-31: Runs ALL forensic families + -40 dBFS lead silence on EVERY clip."""
    try:
        y, sr_orig = sf.read(path_str, dtype="float64")
    except Exception:
        return None
    if y.ndim > 1:
        y = y.mean(axis=1)
    if len(y) < int(0.20 * sr_orig):
        return None
    dur_s = float(len(y) / float(sr_orig))
    lead_silence_ms = _measure_lead_silence_ms(y, int(sr_orig), threshold_dbfs=-40.0)
    rms_raw = float(np.sqrt(np.mean(y * y) + 1e-16))
    if rms_raw < 1e-5:
        return None
    yn_orig = y / rms_raw * 0.1

    y48 = soxr.resample(y, sr_orig, SR, quality="HQ").astype(np.float64) if sr_orig != SR else y
    yb_48 = _bandpass_sos(y48, TIER_A_BAND_HZ[0], TIER_A_BAND_HZ[1], SR)
    clk_48 = {str(hm): _clock_texture_score(yb_48, hop=hs) for hm, hs in CLOCK_HOPS_MS}
    env_48_seg = _env_seg_1ms(yb_48)
    tiles_48 = {str(hm): _extract_top_unit_tiles(yb_48, hs) for hm, hs in TILE_HOPS_MS}
    fric_tract = _extract_fric_tract_clip(y48)

    clk_812 = None
    env_812_seg = None
    tiles_812 = None
    tiles_1216 = None
    air_psd = None
    if sr_orig >= 32_000:
        yb_812 = _bandpass_sos(y48, 8000.0, 12000.0, SR)
        clk_812 = {str(hm): _clock_texture_score(yb_812, hop=hs) for hm, hs in CLOCK_HOPS_MS}
        env_812_seg = _env_seg_1ms(yb_812)
        tiles_812 = _extract_top_unit_tiles(yb_812, HOP_10MS)
        y48_n = y48 / float(np.sqrt(np.mean(y48 * y48) + 1e-16)) * 0.1
        _, air_psd = sig.welch(y48_n, fs=SR, nperseg=2048, noverlap=1024)
        if sr_orig >= 44_100:
            yb_1216 = _bandpass_sos(y48, 12000.0, 16000.0, SR)
            tiles_1216 = _extract_top_unit_tiles(yb_1216, HOP_10MS)

    gci_r = float("nan")
    pause_grid = float("nan")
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

    psht = float("nan")
    mid_sh = float("nan")
    lpr_lk = np.zeros(0, dtype=np.float64)
    lpr_cr = np.zeros(0, dtype=np.float64)
    lpr_pvar = np.zeros(0, dtype=np.float64)
    lpr_asym = np.zeros(0, dtype=np.float64)
    onset_r20 = np.zeros(0, dtype=np.float64)
    onset_pre = np.zeros(0, dtype=np.float64)
    cycle_jitter_pct = float("nan")
    cycle_shimmer_db = float("nan")
    mod_gt_12_5hz = float("nan")
    t_act = np.zeros((0, 12), dtype=np.float64)
    t_prev = np.zeros((0, 12), dtype=np.float64)
    t_next = np.zeros((0, 12), dtype=np.float64)
    bp_vs = np.zeros((0, 12), dtype=np.float64)
    bp_vf = np.zeros((0, 12), dtype=np.float64)

    y16 = soxr.resample(yn_orig, sr_orig, SR16, quality="HQ").astype(np.float64) if sr_orig != SR16 else yn_orig
    onset_r20, onset_pre = _extract_onset_sharpness_16k(y16)
    mod_gt_12_5hz = _extract_mod_gt_12_5hz_share_16k(y16)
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
        cycle_jitter_pct, cycle_shimmer_db = _extract_cycle_jitter_shimmer_16k(y16, lags, v_strong)

        lk_f, cr_f, pvar_f, gasym_f = _batch_lpc_residual_kurtosis(y16, win=400, hop=160, order=18)
        m_len = min(n_frames, len(lk_f))
        if m_len >= 12:
            vm = v_strong[:m_len] & (lk_f[:m_len] > 0)
            if np.sum(vm) >= 6:
                lpr_lk = lk_f[:m_len][vm]
                lpr_cr = cr_f[:m_len][vm]
                lpr_pvar = pvar_f[:m_len][vm]
                lpr_asym = gasym_f[:m_len][vm]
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
            bp_vs, bp_vf = _extract_pct_bandpass_velocities(T12, act)

    return {
        "path": path_str,
        "sr_orig": int(sr_orig),
        "dur_s": dur_s,
        "lead_silence_ms": lead_silence_ms,
        "clk_48": clk_48,
        "env_48_seg": env_48_seg,
        "tiles_48": tiles_48,
        "fric_tract": fric_tract,
        "clk_812": clk_812,
        "env_812_seg": env_812_seg,
        "tiles_812": tiles_812,
        "tiles_1216": tiles_1216,
        "air_psd": air_psd,
        "gci_r": gci_r,
        "pause_grid": pause_grid,
        "psht": psht,
        "mid_sh": mid_sh,
        "lpr_lk": lpr_lk,
        "lpr_cr": lpr_cr,
        "lpr_pvar": lpr_pvar,
        "lpr_asym": lpr_asym,
        "onset_r20": onset_r20,
        "onset_pre": onset_pre,
        "cycle_jitter_pct": cycle_jitter_pct,
        "cycle_shimmer_db": cycle_shimmer_db,
        "mod_gt_12_5hz": mod_gt_12_5hz,
        "t_act": t_act,
        "t_prev": t_prev,
        "t_next": t_next,
        "bp_vs": bp_vs,
        "bp_vf": bp_vf,
    }


def compute_anchor_set_sha256(anchor_speakers: dict[str, dict[str, Any]]) -> str:
    canonical = json.dumps(anchor_speakers, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def load_pinned_anchor_bank(
    ref_path: Path,
    *,
    expected_file_sha256: str = V3_ANCHOR_BANK_FILE_SHA256,
    expected_anchor_set_sha256: str = V3_ANCHOR_BANK_FULL_SHA256,
) -> dict[str, Any]:
    """RT-41: Fail-closed loader for the frozen 40-speaker /v3 human anchor bank.

    NEVER silently rebuilds or overwrites `ref_path` on error. Any missing file, parse
    failure, schema mismatch, or SHA-256 drift raises `SystemExit` immediately so fleet
    shards can never diverge mid-run.
    """
    if not ref_path.is_file():
        raise SystemExit(
            f"[eval_v6] RT-41 FATAL: pinned anchor bank missing at {ref_path}. "
            "Pass --rebuild-refbank / --rebuild-anchors explicitly to construct a new bank."
        )
    try:
        raw = ref_path.read_bytes()
    except OSError as exc:
        raise SystemExit(f"[eval_v6] RT-41 FATAL: failed reading anchor bank {ref_path}: {exc}") from exc
    actual_file_sha = hashlib.sha256(raw).hexdigest()
    if expected_file_sha256 and actual_file_sha != expected_file_sha256:
        raise SystemExit(
            f"[eval_v6] RT-41 FATAL: anchor bank file SHA-256 mismatch at {ref_path}: "
            f"got {actual_file_sha}, expected {expected_file_sha256}"
        )
    try:
        loaded = json.loads(raw.decode("utf-8"))
    except Exception as exc:
        raise SystemExit(f"[eval_v6] RT-41 FATAL: invalid JSON in anchor bank {ref_path}: {exc}") from exc
    if (
        not isinstance(loaded, dict)
        or loaded.get("anchor_protocol") != "per_speaker_q05_q95_no_jenny"
        or not isinstance(loaded.get("hinge_floors_4_7khz"), dict)
        or not isinstance(loaded.get("physiology_anchors_v3"), dict)
        or not isinstance(loaded.get("speakers"), dict)
        or len(loaded["speakers"]) < 10
    ):
        raise SystemExit(f"[eval_v6] RT-41 FATAL: anchor bank schema/protocol invalid at {ref_path}")
    actual_set_sha = compute_anchor_set_sha256(loaded["speakers"])
    if expected_anchor_set_sha256 and actual_set_sha != expected_anchor_set_sha256:
        raise SystemExit(
            f"[eval_v6] RT-41 FATAL: anchor_set_sha256 mismatch at {ref_path}: "
            f"got {actual_set_sha}, expected {expected_anchor_set_sha256}"
        )
    return loaded


def _speaker_profile_from_audio_items(items: list[tuple[np.ndarray, int]]) -> dict[str, Any] | None:
    """Compute one speaker's physiological profile (FRIC + TRACT + PCT + BP-PCT + LPR/Glottal + Onset + Mod) AND 4-7 kHz Tier-A stats."""
    ft_list: list[dict[str, Any]] = []
    t_act_list: list[np.ndarray] = []
    t_prev_list: list[np.ndarray] = []
    t_next_list: list[np.ndarray] = []
    bp_vs_list: list[np.ndarray] = []
    bp_vf_list: list[np.ndarray] = []
    lk_list: list[np.ndarray] = []
    cr_list: list[np.ndarray] = []
    pvar_list: list[np.ndarray] = []
    asym_list: list[np.ndarray] = []
    psht_list: list[float] = []
    msh_list: list[float] = []
    onset_r20_list: list[np.ndarray] = []
    onset_pre_list: list[np.ndarray] = []
    jitter_list: list[float] = []
    shimmer_list: list[float] = []
    mod_list: list[float] = []
    clk_48_rows: list[dict[str, float]] = []
    env_48_segs: list[np.ndarray] = []
    tiles_48_by_hop: dict[str, list[np.ndarray]] = {str(hm): [] for hm, _ in TILE_HOPS_MS}

    n_fft, hop, win = 1024, 160, 640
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

    for y, sr_orig in items:
        if y.ndim > 1:
            y = y.mean(axis=1)
        if len(y) < int(0.30 * sr_orig):
            continue
        rms_raw = float(np.sqrt(np.mean(y * y) + 1e-16))
        if rms_raw < 1e-5:
            continue
        yn = y / rms_raw * 0.1
        y48 = soxr.resample(yn, sr_orig, SR, quality="HQ").astype(np.float64) if sr_orig != SR else yn
        yb48 = _bandpass_sos(y48, TIER_A_BAND_HZ[0], TIER_A_BAND_HZ[1], SR)
        clk_48_rows.append({str(hm): _clock_texture_score(yb48, hop=hs) for hm, hs in CLOCK_HOPS_MS})
        env_48_segs.append(_env_seg_1ms(yb48))
        for hm, hs in TILE_HOPS_MS:
            tiles_48_by_hop[str(hm)].append(_extract_top_unit_tiles(yb48, hs))
        ft = _extract_fric_tract_clip(y48)
        if ft:
            ft_list.append(ft)
        y16 = soxr.resample(yn, sr_orig, SR16, quality="HQ").astype(np.float64) if sr_orig != SR16 else yn
        r20, pre = _extract_onset_sharpness_16k(y16)
        if len(r20) > 0:
            onset_r20_list.append(r20)
            onset_pre_list.append(pre)
        ms_v = _extract_mod_gt_12_5hz_share_16k(y16)
        if math.isfinite(ms_v):
            mod_list.append(ms_v)
        if len(y16) < win + hop * 10:
            continue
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
            msh_list.append(float(np.median(mid_sharp_f[voiced_mask])))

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
            psht_list.append(float(np.median(mid_per[v_strong])))
        jit_v, shim_v = _extract_cycle_jitter_shimmer_16k(y16, lags, v_strong)
        if math.isfinite(jit_v):
            jitter_list.append(jit_v)
        if math.isfinite(shim_v):
            shimmer_list.append(shim_v)

        lk_f, cr_f, pvar_f, gasym_f = _batch_lpc_residual_kurtosis(y16, win=400, hop=160, order=18)
        m_len = min(n_frames, len(lk_f))
        if m_len < 12:
            continue
        vm = v_strong[:m_len] & (lk_f[:m_len] > 0)
        if np.sum(vm) >= 6:
            lk_list.append(lk_f[:m_len][vm])
            cr_list.append(cr_f[:m_len][vm])
            pvar_list.append(pvar_f[:m_len][vm])
            asym_list.append(gasym_f[:m_len][vm])
        log_pc = np.log(P[:m_len, m_comm] + eps)
        flux = np.zeros(m_len, dtype=np.float64)
        flux[1:] = np.sqrt(np.mean((log_pc[1:] - log_pc[:-1]) ** 2, axis=1))
        tilt = 10.0 * np.log10((P[:m_len, m_tlo].mean(axis=1) + eps) / (P[:m_len, m_thi].mean(axis=1) + eps))
        nasal = np.log((P[:m_len, m_p0].mean(axis=1) + eps) / (P[:m_len, m_p1].mean(axis=1) + eps))
        T12 = np.column_stack([
            np.log(e_low[:m_len] + eps), np.log(e_mid1[:m_len] + eps), np.log(e_mid2[:m_len] + eps),
            np.log(e_fric[:m_len] + eps), tilt, nasal, f0_per[:m_len], mid_per[:m_len],
            mid_sharp_f[:m_len], zcr[:m_len], lk_f[:m_len], flux,
        ])
        act = active[:m_len]
        if np.sum(act) >= 12:
            t_act_list.append(T12[act])
        both = act[1:] & act[:-1]
        if np.sum(both) >= 8:
            t_prev_list.append(T12[:-1][both])
            t_next_list.append(T12[1:][both])
        bvs, bvf = _extract_pct_bandpass_velocities(T12, act)
        if len(bvs) > 0:
            bp_vs_list.append(bvs)
            bp_vf_list.append(bvf)

    if not ft_list or not t_act_list or not lk_list:
        return None
    prof = _aggregate_fric_tract(ft_list)
    X = np.concatenate(t_act_list, axis=0)
    Xs = (X - X.mean(axis=0, keepdims=True)) / (X.std(axis=0, keepdims=True) + 1e-8)
    C0 = np.clip((Xs.T @ Xs) / max(len(Xs), 1), -1.0, 1.0)
    prof["pct_c0_triu"] = [round(float(v), 5) for v in C0[np.triu_indices(12, k=1)]]
    Xp = np.concatenate(t_prev_list, axis=0)
    Xn = np.concatenate(t_next_list, axis=0)
    Xps = (Xp - Xp.mean(axis=0, keepdims=True)) / (Xp.std(axis=0, keepdims=True) + 1e-8)
    Xns = (Xn - Xn.mean(axis=0, keepdims=True)) / (Xn.std(axis=0, keepdims=True) + 1e-8)
    C1 = np.clip((Xps.T @ Xns) / max(len(Xps), 1), -1.0, 1.0)
    prof["pct_c1_flat"] = [round(float(v), 5) for v in C1.ravel()]
    prof["pct_bandpass_slow_fast"] = _pct_bandpass_vec_from_velocities(bp_vs_list, bp_vf_list)
    lk_all = np.concatenate(lk_list)
    cr_all = np.concatenate(cr_list)
    prof["lpr_vec"] = [
        round(float(np.median(lk_all)), 4),
        round(float(np.quantile(lk_all, 0.75) - np.quantile(lk_all, 0.25)), 4),
        round(float(np.quantile(lk_all, 0.90)), 4),
        round(float(np.median(cr_all)), 4),
    ]
    prof["psht_periodicity_2_4k"] = round(float(np.median(psht_list)), 4) if psht_list else None
    prof["midband_cepstral_sharpness"] = round(float(np.median(msh_list)), 4) if msh_list else None
    prof["onset_rise20_ms"] = round(float(np.median(np.concatenate(onset_r20_list))), 4) if onset_r20_list else None
    prof["onset_pre_echo_db"] = round(float(np.median(np.concatenate(onset_pre_list))), 4) if onset_pre_list else None
    prof["lpc_phase_var"] = round(float(np.median(np.concatenate(pvar_list))), 4) if pvar_list else None
    prof["glottal_asym"] = round(float(np.median(np.concatenate(asym_list))), 4) if asym_list else None
    prof["cycle_jitter_pct"] = round(float(np.median(jitter_list)), 4) if jitter_list else None
    prof["cycle_shimmer_db"] = round(float(np.median(shimmer_list)), 4) if shimmer_list else None
    prof["mod_gt_12_5hz_share"] = round(float(np.median(mod_list)), 4) if mod_list else None
    if clk_48_rows:
        clk_meds = {str(hm): float(np.median([r[str(hm)] for r in clk_48_rows])) for hm, _ in CLOCK_HOPS_MS}
        env_spk = _envelope_prominence_from_segs(env_48_segs)
        tile_meds = {str(hm): _tile_8pc_from_clip_tiles(tiles_48_by_hop[str(hm)])[0] for hm, _ in TILE_HOPS_MS}
        prof["tier_a_4_7khz"] = {
            "n_clips": len(clk_48_rows),
            "max_tile_8pc_hop_sweep_pct": round(max(tile_meds.values()), 2),
            "max_env_prom_db_60_250hz": round(float(env_spk["max_env_prom_db"]), 3),
            "max_clock_s_hop_sweep": round(max(clk_meds.values()), 5),
        }
    return prof


def _build_speaker_worker(args: tuple[str, list[bytes]]) -> tuple[str, dict[str, Any] | None]:
    import io
    spk_key, raw_list = args
    items: list[tuple[np.ndarray, int]] = []
    for raw in raw_list:
        try:
            y, sr = sf.read(io.BytesIO(raw), dtype="float64")
            items.append((y, int(sr)))
        except Exception:
            continue
    return spk_key, _speaker_profile_from_audio_items(items)


def build_multispeaker_anchor_bank(
    workers: int = 12,
    max_clips_per_spk: int = 64,
    min_clips_per_spk: int = 10,
) -> dict[str, Any]:
    """RT-11 & RT-27: Build per-speaker anchor bank + 4-7 kHz P90 hinge floors over LibriTTS-R dev-clean + HiFi-TTS, EXCLUDING Jenny."""
    import pyarrow.parquet as pq

    spk_blobs: dict[str, list[bytes]] = {}
    # 1. LibriTTS-R dev-clean (held-out speakers)
    libri_dir = Path("/mnt/xbabe3-external/xsr/corpora_24k/librittsr")
    for pqf in sorted(libri_dir.glob("dev.clean-*.parquet")):
        t = pq.read_table(pqf, columns=["speaker_id", "duration_s", "audio_flac"])
        for i in range(len(t)):
            if float(t["duration_s"][i].as_py() or 0.0) < 1.5:
                continue
            key = f"librittsr:{t['speaker_id'][i].as_py()}"
            buf = spk_blobs.setdefault(key, [])
            if len(buf) < max_clips_per_spk:
                buf.append(t["audio_flac"][i].as_py())

    # 2. HiFi-TTS test+dev clean (all studio speakers on disk)
    hifi_dir = Path("/mnt/xbabe3-external/xsr/v2_studio/corpora/hifi_tts/data")
    for pat in ("test.clean-*.parquet", "dev.clean-*.parquet"):
        for pqf in sorted(hifi_dir.glob(pat)):
            t = pq.read_table(pqf, columns=["speaker", "duration", "audio"])
            for i in range(len(t)):
                if float(t["duration"][i].as_py() or 0.0) < 1.2:
                    continue
                key = f"hifitts:{t['speaker'][i].as_py()}"
                buf = spk_blobs.setdefault(key, [])
                if len(buf) < max_clips_per_spk:
                    buf.append(t["audio"][i].as_py()["bytes"])

    tasks = [(k, v) for k, v in sorted(spk_blobs.items()) if len(v) >= min_clips_per_spk]
    t0 = time.perf_counter()
    speakers: dict[str, dict[str, Any]] = {}
    max_pool = min(workers, max(1, (os.cpu_count() or 8) // 2))
    with ProcessPoolExecutor(max_workers=max_pool) as ex:
        for k, prof in ex.map(_build_speaker_worker, tasks):
            if prof is not None:
                speakers[k] = prof
    n_libri = sum(1 for k in speakers if k.startswith("librittsr:"))
    n_hifi = sum(1 for k in speakers if k.startswith("hifitts:"))

    # RT-27: Recompute 4-7 kHz hinge floors directly as P90 across held-out human speakers (no Jenny)
    ta_rows = [v["tier_a_4_7khz"] for v in speakers.values() if "tier_a_4_7khz" in v]
    tiles_arr = np.asarray([r["max_tile_8pc_hop_sweep_pct"] for r in ta_rows], dtype=np.float64)
    envs_arr = np.asarray([r["max_env_prom_db_60_250hz"] for r in ta_rows], dtype=np.float64)
    clks_arr = np.asarray([r["max_clock_s_hop_sweep"] for r in ta_rows], dtype=np.float64)
    tile_p90 = round(float(np.quantile(tiles_arr, 0.90)), 2) if len(tiles_arr) else 25.0
    env_p90 = round(float(np.quantile(envs_arr, 0.90)), 3) if len(envs_arr) else 2.2
    clk_p90 = round(float(np.quantile(clks_arr, 0.90)), 5) if len(clks_arr) else 0.025
    hinge_floors = {
        "rule": "p90_over_heldout_multispeaker_human_anchors_4_7khz_no_jenny",
        "band_hz": [TIER_A_BAND_HZ[0], TIER_A_BAND_HZ[1]],
        "n_speakers": len(ta_rows),
        "max_clips_per_speaker": max_clips_per_spk,
        "min_clips_per_speaker": min_clips_per_spk,
        "tile_8pc_floor_pct": tile_p90,
        "env_prom_floor_db": env_p90,
        "clock_s_floor": clk_p90,
        "speakers_above_zero": {
            "tile_8pc": int(np.sum(tiles_arr > tile_p90)),
            "env_prom_db": int(np.sum(envs_arr > env_p90)),
            "clock_s": int(np.sum(clks_arr > clk_p90)),
        },
        "p50_summary": {
            "tile_8pc_pct": round(float(np.quantile(tiles_arr, 0.50)), 2) if len(tiles_arr) else None,
            "env_prom_db": round(float(np.quantile(envs_arr, 0.50)), 3) if len(envs_arr) else None,
            "clock_s": round(float(np.quantile(clks_arr, 0.50)), 5) if len(clks_arr) else None,
        },
    }
    # /v3 Calibrated Speech-Authenticity Physiology Anchors (40 held-out speakers, 0 Jenny)
    def _q_summary(key: str) -> dict[str, Any]:
        vals = [
            float(v[key]) for v in speakers.values()
            if v.get(key) is not None and math.isfinite(float(v[key]))
        ]
        if not vals:
            return {"n": 0}
        arr = np.asarray(vals, dtype=np.float64)
        p05, p10, p25, p50, p75, p90, p95 = [float(np.quantile(arr, q)) for q in (0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95)]
        return {
            "n": len(vals),
            "p05": round(p05, 4),
            "p10": round(p10, 4),
            "p25": round(p25, 4),
            "p50": round(p50, 4),
            "p75": round(p75, 4),
            "p90": round(p90, 4),
            "p95": round(p95, 4),
            "iqr": round(max(p75 - p25, 1e-4), 4),
            "std": round(float(np.std(arr)), 4),
        }

    physiology_anchors_v3 = {
        k: _q_summary(k)
        for k in (
            "psht_periodicity_2_4k",
            "midband_cepstral_sharpness",
            "onset_rise20_ms",
            "onset_pre_echo_db",
            "lpc_phase_var",
            "glottal_asym",
            "cycle_jitter_pct",
            "cycle_shimmer_db",
            "mod_gt_12_5hz_share",
        )
    }

    print(
        f"[eval_v6] Built RT-11/RT-27/v3 anchor bank: {len(speakers)} spk (librittsr={n_libri}, hifitts={n_hifi}, jenny=0) "
        f"4-7kHz P90 floors: tile={tile_p90}%, env={env_p90}dB, clk={clk_p90} "
        f"(n>floor={hinge_floors['speakers_above_zero']}) in {time.perf_counter()-t0:.1f}s",
        flush=True,
    )
    return {
        "anchor_protocol": "per_speaker_q05_q95_no_jenny",
        "excluded_corpora": ["real_human_jenny_l0_48k"],
        "n_speakers": len(speakers),
        "hinge_floors_4_7khz": hinge_floors,
        "physiology_anchors_v3": physiology_anchors_v3,
        "speakers": speakers,
    }


def _build_whitened_pct_bandpass_metric(human_profiles: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Precompute ridge-shrunk whitened joint correlation parameters for 156-dim slow/fast bandpass PCT."""
    vecs = [h["pct_bandpass_slow_fast"] for h in human_profiles if h.get("pct_bandpass_slow_fast")]
    if len(vecs) < 3:
        return None
    H = np.asarray(vecs, dtype=np.float64)
    n_spk, dim = H.shape
    q05 = np.quantile(H, 0.05, axis=0)
    q95 = np.quantile(H, 0.95, axis=0)
    mu = np.mean(H, axis=0)
    sigma = np.maximum(np.std(H, axis=0), 0.05)
    Z_h = (H - mu[None, :]) / sigma[None, :]
    C_h = (Z_h.T @ Z_h) / max(n_spk - 1, 1)
    alpha = max(0.35, min(0.85, 10.0 / float(n_spk + 10)))
    sigma_reg = (1.0 - alpha) * C_h + alpha * np.eye(dim, dtype=np.float64)
    sigma_inv = np.linalg.inv(sigma_reg)
    return {"q05": q05, "q95": q95, "sigma": sigma, "sigma_inv": sigma_inv, "dim": dim}


def _eval_whitened_pct_bandpass(vec: list[float], metric: dict[str, Any]) -> float:
    arr = np.asarray(vec, dtype=np.float64)
    excess = arr - np.clip(arr, metric["q05"], metric["q95"])
    z_e = excess / metric["sigma"]
    q_form = max(0.0, float(z_e @ (metric["sigma_inv"] @ z_e)))
    return round(float(math.sqrt(q_form / float(metric["dim"]))), 4)


def compute_human_distances_v3(
    prof: dict[str, Any],
    anchor_bank: dict[str, Any],
    *,
    exclude_corpus: str | None = None,
    _bp_metric_cache: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """RT-11 + /v3: Per-speaker 5-95% quantile distances + whitened bandpass PCT + glottal micro-source distance (LOCO, 0 Jenny)."""
    all_spks: dict[str, dict[str, Any]] = anchor_bank["speakers"]
    anchor_spks = {
        k: v for k, v in sorted(all_spks.items())
        if "jenny" not in k.lower() and (not exclude_corpus or not k.startswith(f"{exclude_corpus}:"))
    }
    if len(anchor_spks) < 3:
        raise ValueError(f"RT-11 requires >=3 anchor speakers after excluding {exclude_corpus!r} (got {len(anchor_spks)})")
    anchor_corpora = sorted({k.split(":", 1)[0] for k in anchor_spks})
    anchor_sha = compute_anchor_set_sha256(anchor_spks)
    human_profiles = list(anchor_spks.values())

    def _q_excess(val: float, hvals: list[float], scale: float) -> float:
        arr_h = np.asarray(hvals, dtype=np.float64)
        lo = float(np.quantile(arr_h, 0.05))
        hi = float(np.quantile(arr_h, 0.95))
        if val < lo:
            return (lo - val) / max(scale, 1e-6)
        if val > hi:
            return (val - hi) / max(scale, 1e-6)
        return 0.0

    def _q_excess_iqr(val: float | None, hvals: list[float], min_scale: float = 1e-3) -> float:
        if val is None or not math.isfinite(float(val)) or len(hvals) < 3:
            return 0.0
        arr_h = np.asarray(hvals, dtype=np.float64)
        lo = float(np.quantile(arr_h, 0.05))
        hi = float(np.quantile(arr_h, 0.95))
        iqr = float(np.quantile(arr_h, 0.75) - np.quantile(arr_h, 0.25))
        scale = max(iqr, float(np.std(arr_h)), min_scale)
        fv = float(val)
        if fv < lo:
            return (lo - fv) / scale
        if fv > hi:
            return (fv - hi) / scale
        return 0.0

    def _vec_q_excess(vec: list[float], hvecs: list[list[float]], scale: float) -> float:
        arr = np.asarray(vec, dtype=np.float64)
        harr = np.asarray(hvecs, dtype=np.float64)
        lo = np.quantile(harr, 0.05, axis=0)
        hi = np.quantile(harr, 0.95, axis=0)
        ex = np.maximum(0.0, lo - arr) + np.maximum(0.0, arr - hi)
        return float(np.mean(ex)) / max(scale, 1e-6)

    d_shape = _vec_q_excess(prof["fric_erb_shape"], [h["fric_erb_shape"] for h in human_profiles], scale=2.5)
    d_pools = float(np.mean([
        _q_excess(prof["fric_pool_std_db"][k], [h["fric_pool_std_db"][k] for h in human_profiles], scale=1.5)
        for k in ("1", "2", "4", "8")
    ]))
    d_hf = _q_excess(prof["fric_hf_ratio_db"], [h["fric_hf_ratio_db"] for h in human_profiles], scale=3.5)
    fric_dist = round(max(0.0, 0.45 * d_shape + 0.35 * d_pools + 0.20 * d_hf), 4)

    d_tilt = _q_excess(prof["tract_tilt_db"], [h["tract_tilt_db"] for h in human_profiles], scale=4.0)
    d_sharp = _q_excess(prof["tract_sharpness"], [h["tract_sharpness"] for h in human_profiles], scale=0.20)
    d_cep = _vec_q_excess(prof["tract_cep_mean"], [h["tract_cep_mean"] for h in human_profiles], scale=0.04)
    d_nstd = _q_excess(prof["nasal_std"], [h["nasal_std"] for h in human_profiles], scale=0.30)
    d_nflux = _q_excess(prof["nasal_flux_std"], [h["nasal_flux_std"] for h in human_profiles], scale=0.15)
    tract_dist = round(max(0.0, 0.25 * d_tilt + 0.25 * d_sharp + 0.20 * d_cep + 0.15 * d_nstd + 0.15 * d_nflux), 4)

    d_c0 = _vec_q_excess(prof["pct_c0_triu"], [h["pct_c0_triu"] for h in human_profiles], scale=0.05)
    d_c1 = _vec_q_excess(prof["pct_c1_flat"], [h["pct_c1_flat"] for h in human_profiles], scale=0.05)
    pct_dist = round(max(0.0, 0.60 * d_c0 + 0.40 * d_c1), 4)

    lpr_dist = round(max(0.0, _vec_q_excess(prof["lpr_vec"], [h["lpr_vec"] for h in human_profiles], scale=0.35)), 4)

    # /v3 Whitened slow (2-9 Hz) / fast (9-28 Hz) bandpass PCT joint manifold distance
    bp_metric = _bp_metric_cache if _bp_metric_cache is not None else _build_whitened_pct_bandpass_metric(human_profiles)
    if bp_metric is not None and prof.get("pct_bandpass_slow_fast"):
        pct_bp_dist = _eval_whitened_pct_bandpass(prof["pct_bandpass_slow_fast"], bp_metric)
    else:
        pct_bp_dist = pct_dist

    # /v3 Combined Glottal Micro-Source Distance (LPR kurtosis + Hilbert phase var + glottal asym + cycle jitter/shimmer)
    micro_terms: list[float] = []
    for fk, mscale in (
        ("lpc_phase_var", 0.02),
        ("glottal_asym", 0.10),
        ("cycle_jitter_pct", 0.03),
        ("cycle_shimmer_db", 0.02),
    ):
        h_vals = [float(h[fk]) for h in human_profiles if h.get(fk) is not None and math.isfinite(float(h[fk]))]
        if len(h_vals) >= 3 and prof.get(fk) is not None:
            micro_terms.append(_q_excess_iqr(prof.get(fk), h_vals, min_scale=mscale))
    if micro_terms:
        glottal_micro_dist = round(max(0.0, 0.40 * lpr_dist + 0.60 * float(np.mean(micro_terms))), 4)
    else:
        glottal_micro_dist = lpr_dist

    return {
        "fric_erb_dist": fric_dist,
        "tract_slope_dist": tract_dist,
        "pct_joint_coupling_dist": pct_dist,
        "glottal_lpr_kurtosis_dist": lpr_dist,
        "glottal_micro_dist": glottal_micro_dist,
        "pct_bandpass_dist": pct_bp_dist,
        "anchor_corpus_ids": anchor_corpora,
        "n_anchor_speakers": len(anchor_spks),
        "anchor_set_sha256": anchor_sha,
    }


def compute_human_distances_q05_q95(
    prof: dict[str, Any],
    anchor_bank: dict[str, Any],
    *,
    exclude_corpus: str | None = None,
) -> tuple[float, float, float, float, list[str], int, str]:
    """Backward-compatible RT-11 tuple wrapper over `compute_human_distances_v3`."""
    d = compute_human_distances_v3(prof, anchor_bank, exclude_corpus=exclude_corpus)
    return (
        d["fric_erb_dist"],
        d["tract_slope_dist"],
        d["pct_joint_coupling_dist"],
        d["glottal_lpr_kurtosis_dist"],
        d["anchor_corpus_ids"],
        d["n_anchor_speakers"],
        d["anchor_set_sha256"],
    )


# ---------------------------------------------------------------------------
# RT-3: Single Pinned Perceptual Judges (faster-whisper-large-v3-turbo + UTMOS22)
# ---------------------------------------------------------------------------

def _norm_words(txt: str) -> list[str]:
    clean = re.sub(r"[^a-z0-9'\s]", " ", txt.lower())
    clean = re.sub(r"\s+", " ", clean).strip()
    return clean.split() if clean else []


def _edit_dist(a: list[str], b: list[str]) -> int:
    n, m = len(a), len(b)
    dp = list(range(m + 1))
    for i in range(1, n + 1):
        prev = dp[0]
        dp[0] = i
        ai = a[i - 1]
        for j in range(1, m + 1):
            cur = dp[j]
            dp[j] = prev if ai == b[j - 1] else 1 + min(prev, dp[j], dp[j - 1])
            prev = cur
    return dp[m]


def _load_transcripts_for_dir(wav_dir: Path) -> dict[str, str]:
    local_tr = wav_dir / "transcripts.json"
    if local_tr.is_file():
        rows = json.loads(local_tr.read_text(encoding="utf-8"))
        return {str(r["uid"]): str(r["text"]) for r in rows if "uid" in r and "text" in r}
    if CANONICAL_PROMPTS_PATH.is_file():
        rows = json.loads(CANONICAL_PROMPTS_PATH.read_text(encoding="utf-8"))
        return {str(r["uid"]): str(r["text"]) for r in rows if "uid" in r and "text" in r}
    return {}


_UTMOS_LOCK = threading.Lock()
_WHISPER_INIT_LOCK = threading.Lock()
_WHISPER_TRANSCRIBE_LOCK = threading.Lock()
_UTMOS_SINGLETON: Any = None
_WHISPER_SINGLETON: Any = None
PINNED_WHISPER_CPU_THREADS = 4
PINNED_WHISPER_NUM_WORKERS = 1


def score_perceptual_pinned(
    wav_paths: list[Path],
    wav_dir: Path,
    *,
    cpu_threads: int = 8,
    whisper_workers: int = 4,
) -> dict[str, Any]:
    """RT-3: Score EXACT clip list with single pinned UTMOS22 + faster-whisper-large-v3-turbo on CPU."""
    global _UTMOS_SINGLETON, _WHISPER_SINGLETON
    import importlib.machinery
    import importlib.util
    import types
    import torch
    from faster_whisper import WhisperModel  # type: ignore
    import faster_whisper  # type: ignore

    transcripts = _load_transcripts_for_dir(wav_dir)
    wer_ver = f"faster-whisper=={getattr(faster_whisper, '__version__', 'unknown')}"
    # 1. UTMOS22 (tarepan/SpeechMOS:v1.2.0:utmos22_strong) — serialized model init & forward for thread safety
    with _UTMOS_LOCK:
        torch.set_num_threads(max(1, min(cpu_threads, 8)))
        if importlib.util.find_spec("torchaudio") is None:
            ta_mod = types.ModuleType("torchaudio")
            ta_mod.__spec__ = importlib.machinery.ModuleSpec("torchaudio", None)
            ta_f = types.ModuleType("torchaudio.functional")
            ta_f.__spec__ = importlib.machinery.ModuleSpec("torchaudio.functional", None)
            ta_f.resample = lambda w, orig_freq, new_freq: (
                w if orig_freq == new_freq
                else torch.from_numpy(soxr.resample(w.squeeze(0).cpu().numpy(), orig_freq, new_freq, quality="HQ")).unsqueeze(0).to(w.device, w.dtype)
            )
            ta_mod.functional = ta_f
            sys.modules["torchaudio"] = ta_mod
            sys.modules["torchaudio.functional"] = ta_f
        if _UTMOS_SINGLETON is None:
            _UTMOS_SINGLETON = torch.hub.load(PINNED_UTMOS_REPO, "utmos22_strong", trust_repo=True)
            _UTMOS_SINGLETON.eval()
        utmos_model = _UTMOS_SINGLETON
        mos_scores: list[float] = []
        mos_per_clip: list[float | None] = []
        with torch.no_grad():
            for p in wav_paths:
                y, sr = sf.read(str(p), dtype="float32")
                if y.ndim > 1:
                    y = y.mean(axis=1)
                if sr != SR16:
                    y = soxr.resample(y, sr, SR16, quality="HQ").astype(np.float32)
                t = torch.from_numpy(y).unsqueeze(0)
                s = float(utmos_model(t, SR16).item())
                if math.isfinite(s):
                    sv = float(np.clip(s, 1.0, 5.0))
                    mos_scores.append(sv)
                    mos_per_clip.append(sv)
                else:
                    mos_per_clip.append(None)

    # 2. WER (mobiuslabsgmbh/faster-whisper-large-v3-turbo, pinned HF revision & deterministic CPU threads=4, num_workers=1 — C-1)
    wer_pct: float | None = None
    wer_per_clip: list[tuple[int, int] | None] = []
    if transcripts:
        with _WHISPER_INIT_LOCK:
            if _WHISPER_SINGLETON is None:
                model_source = DEFAULT_WER_JUDGE
                try:
                    import inspect as _insp

                    sig_params = _insp.signature(WhisperModel.__init__).parameters
                    if "revision" in sig_params:
                        _WHISPER_SINGLETON = WhisperModel(
                            model_source,
                            device="cpu",
                            compute_type="int8",
                            cpu_threads=PINNED_WHISPER_CPU_THREADS,
                            num_workers=PINNED_WHISPER_NUM_WORKERS,
                            revision=PINNED_WHISPER_HF_REVISION,
                        )
                    else:
                        from huggingface_hub import snapshot_download  # type: ignore

                        snap_dir = snapshot_download(model_source, revision=PINNED_WHISPER_HF_REVISION)
                        _WHISPER_SINGLETON = WhisperModel(
                            snap_dir,
                            device="cpu",
                            compute_type="int8",
                            cpu_threads=PINNED_WHISPER_CPU_THREADS,
                            num_workers=PINNED_WHISPER_NUM_WORKERS,
                        )
                except TypeError:
                    from huggingface_hub import snapshot_download  # type: ignore

                    snap_dir = snapshot_download(model_source, revision=PINNED_WHISPER_HF_REVISION)
                    _WHISPER_SINGLETON = WhisperModel(
                        snap_dir,
                        device="cpu",
                        compute_type="int8",
                        cpu_threads=PINNED_WHISPER_CPU_THREADS,
                        num_workers=PINNED_WHISPER_NUM_WORKERS,
                    )
        wmodel = _WHISPER_SINGLETON
        tot_edits = 0
        tot_words = 0
        with _WHISPER_TRANSCRIBE_LOCK:
            for p in wav_paths:
                ref_txt = transcripts.get(p.stem)
                if not ref_txt:
                    wer_per_clip.append(None)
                    continue
                segs, _ = wmodel.transcribe(str(p), language="en", beam_size=1, vad_filter=False)
                hyp_txt = " ".join(seg.text for seg in segs)
                rw = _norm_words(ref_txt)
                hw = _norm_words(hyp_txt)
                if rw:
                    ed = _edit_dist(rw, hw)
                    tot_edits += ed
                    tot_words += len(rw)
                    wer_per_clip.append((ed, len(rw)))
                else:
                    wer_per_clip.append(None)
        if tot_words > 0:
            wer_pct = round(float(np.clip(100.0 * tot_edits / float(tot_words), 0.0, 100.0)), 3)
    else:
        wer_per_clip = [None] * len(wav_paths)

    return {
        "utmos22_mean": round(float(np.mean(mos_scores)), 4) if mos_scores else None,
        "utmos22_median": round(float(np.median(mos_scores)), 4) if mos_scores else None,
        "utmos22_p10": round(float(np.quantile(mos_scores, 0.10)), 4) if mos_scores else None,
        "utmos22_max": round(float(np.max(mos_scores)), 4) if mos_scores else None,
        "utmos_judge": DEFAULT_UTMOS_JUDGE if mos_scores else None,
        "utmos_judge_version": f"torch=={torch.__version__};{PINNED_UTMOS_REPO}" if mos_scores else None,
        "wer_pct": wer_pct,
        "wer_judge": DEFAULT_WER_JUDGE if wer_pct is not None else None,
        "wer_judge_version": f"{wer_ver};hf_rev={PINNED_WHISPER_HF_REVISION}" if wer_pct is not None else None,
        "mos_per_clip": mos_per_clip,
        "wer_per_clip": wer_per_clip,
    }


def evaluate_engine_audio_v6(
    name: str,
    wav_paths: list[Path],
    *,
    workers: int = 8,
    max_clips: int = 100,
    jpc_joblib: Path | None = DEFAULT_JPC,
    sentinel_joblib: Path | None = DEFAULT_SENTINEL,
    run_jpc: bool = True,
    clip_manifest_dir: Path | None = DEFAULT_CLIP_MANIFEST_DIR,
) -> dict[str, Any]:
    """Run full-manifest v6 Tier A (all clips <= 8 kHz), Tier B (eff_sr >= 32 kHz), & Anti-Goodhart Sentinel."""
    wdir = wav_paths[0].parent if wav_paths else None
    paths = select_canonical_clips(wav_paths, max_clips=max_clips, wav_dir=wdir)
    if not paths:
        raise ValueError(f"No audio files for engine {name}")

    t0 = time.perf_counter()
    clip_manifest_path = (clip_manifest_dir / f"{name}.sha256.tsv") if clip_manifest_dir else None
    manifest_sha, _ = _wav_manifest_with_clips(paths, manifest_out=clip_manifest_path)
    uid_list_sha = compute_uid_list_sha256(paths)

    # RT-4: Run ALL forensic families on ALL selected clips (no 48/32/12 subsampling!)
    tasks = [str(p) for p in paths]
    if workers > 1 and len(tasks) >= 4:
        max_pool = min(workers, max(1, (os.cpu_count() or 8) // 2))
        with ProcessPoolExecutor(max_workers=max_pool) as ex:
            clip_res = [r for r in ex.map(_analyze_clip_v6_worker, tasks, chunksize=2) if r is not None]
    else:
        clip_res = [r for r in (_analyze_clip_v6_worker(t) for t in tasks) if r is not None]

    if not clip_res:
        raise RuntimeError(f"All audio clips failed to load for {name}")

    archive_sr = int(np.median([r["sr_orig"] for r in clip_res]))
    native_sr = TRUE_NATIVE_SR_MAP.get(name, archive_sr)
    eff_sr = min(native_sr, archive_sr)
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
    pvar_list = [r["lpr_pvar"] for r in clip_res if len(r["lpr_pvar"]) > 0]
    asym_list = [r["lpr_asym"] for r in clip_res if len(r["lpr_asym"]) > 0]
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

    lpc_phase_var_med = round(float(np.median(np.concatenate(pvar_list))), 4) if pvar_list else None
    glottal_asym_med = round(float(np.median(np.concatenate(asym_list))), 4) if asym_list else None

    r20_list = [r["onset_r20"] for r in clip_res if len(r["onset_r20"]) > 0]
    pre_list = [r["onset_pre"] for r in clip_res if len(r["onset_pre"]) > 0]
    onset_rise20_ms_med = round(float(np.median(np.concatenate(r20_list))), 4) if r20_list else None
    onset_pre_echo_db_med = round(float(np.median(np.concatenate(pre_list))), 4) if pre_list else None

    jit_vals = [r["cycle_jitter_pct"] for r in clip_res if math.isfinite(r["cycle_jitter_pct"])]
    shim_vals = [r["cycle_shimmer_db"] for r in clip_res if math.isfinite(r["cycle_shimmer_db"])]
    cycle_jitter_pct_med = round(float(np.median(jit_vals)), 4) if jit_vals else None
    cycle_shimmer_db_med = round(float(np.median(shim_vals)), 4) if shim_vals else None

    mod_vals = [r["mod_gt_12_5hz"] for r in clip_res if math.isfinite(r["mod_gt_12_5hz"])]
    mod_gt_12_5hz_share = round(float(np.clip(np.median(mod_vals), 0.0, 1.0)), 4) if mod_vals else None

    bp_vs_list = [r["bp_vs"] for r in clip_res if len(r["bp_vs"]) > 0]
    bp_vf_list = [r["bp_vf"] for r in clip_res if len(r["bp_vf"]) > 0]
    pct_bp_vec = _pct_bandpass_vec_from_velocities(bp_vs_list, bp_vf_list)

    # Single-pass parallel aggregation across ALL clips (ZERO duplicate sequential reads/resampling!)
    env_48 = _envelope_prominence_from_segs([r["env_48_seg"] for r in clip_res])
    tile_by_hop = {
        str(hm): round(_tile_8pc_from_clip_tiles([r["tiles_48"][str(hm)] for r in clip_res])[0], 2)
        for hm, _ in TILE_HOPS_MS
    }
    best_tile_hop = max(tile_by_hop, key=lambda k: tile_by_hop[k])

    profile = _aggregate_fric_tract([r["fric_tract"] for r in clip_res])
    profile["pct_c0_triu"] = c0_triu
    profile["pct_c1_flat"] = c1_flat
    profile["pct_bandpass_slow_fast"] = pct_bp_vec
    profile["lpr_vec"] = lpr_vec
    profile["psht_periodicity_2_4k"] = psht_med
    profile["midband_cepstral_sharpness"] = mid_sh_med
    profile["onset_rise20_ms"] = onset_rise20_ms_med
    profile["onset_pre_echo_db"] = onset_pre_echo_db_med
    profile["lpc_phase_var"] = lpc_phase_var_med
    profile["glottal_asym"] = glottal_asym_med
    profile["cycle_jitter_pct"] = cycle_jitter_pct_med
    profile["cycle_shimmer_db"] = cycle_shimmer_db_med
    profile["mod_gt_12_5hz_share"] = mod_gt_12_5hz_share

    # RT-9: Tier B gated strictly on effective_sr = min(native_sr, archive_sr)
    tier_b: dict[str, Any] | None = None
    if eff_sr >= 32_000:
        env_812 = _envelope_prominence_from_segs([r["env_812_seg"] for r in clip_res if r["env_812_seg"] is not None])
        t812_10, _ = _tile_8pc_from_clip_tiles([r["tiles_812"] for r in clip_res if r["tiles_812"] is not None])
        t1216_10: float | None = None
        if eff_sr >= 44_100:
            t1216_10 = round(_tile_8pc_from_clip_tiles([r["tiles_1216"] for r in clip_res if r["tiles_1216"] is not None])[0], 2)
        clk_812_vals = [r["clk_812"]["10.0"] for r in clip_res if r["clk_812"]]
        clk_812_10 = round(float(np.median(clk_812_vals)), 5) if clk_812_vals else None

        air_rows = [r["air_psd"] for r in clip_res if r["air_psd"] is not None]
        air_12k = None
        if air_rows:
            freqs48 = np.fft.rfftfreq(2048, d=1.0 / SR)
            psd_db = 10.0 * np.log10(np.mean(air_rows, axis=0) + 1e-16)
            f_lo_m = (freqs48 >= 9000.0) & (freqs48 <= 10500.0)
            f_mid_m = (freqs48 >= 11200.0) & (freqs48 <= 13200.0)
            f_hi_m = (freqs48 >= 13800.0) & (freqs48 <= (15200.0 if eff_sr >= 44_100 else 15000.0))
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

    # Strictly separated Anti-Goodhart Sentinels
    jpc_mean = jpc_med = None
    frozen_sent = None
    sent_ver_parts: list[str] = []
    if run_jpc and eff_sr >= 44_100 and jpc_joblib and jpc_joblib.exists():
        try:
            from build_v5_refbank import score_wavs_jpc_frozen

            jr = score_wavs_jpc_frozen([str(p) for p in paths], jpc_joblib, workers=min(workers, 8))
            if math.isfinite(float(jr["p_human_mean"])):
                jpc_mean = round(float(np.clip(jr["p_human_mean"], 0.0, 1.0)), 4)
                jpc_med = round(float(np.clip(jr["p_human_median"], 0.0, 1.0)), 4)
                sent_ver_parts.append("jpc_frozen_v5")
        except Exception as exc:
            print(f"[eval_v6] JPC-frozen warning for {name}: {exc}", flush=True)

    sent_eval_protocol: str | None = None
    sent_out_of_sample: bool | None = None
    if sentinel_joblib and sentinel_joblib.exists():
        try:
            try:
                from build_sentinel_common_v6 import score_wavs_sentinel_common

                sr_out = score_wavs_sentinel_common(
                    [str(p) for p in paths],
                    sentinel_joblib,
                    workers=min(workers, 4),
                    engine_id=name,
                )
                val = float(sr_out["p_human_mean"])
                if math.isfinite(val):
                    frozen_sent = round(float(np.clip(val, 0.0, 1.0)), 4)
                    sent_ver_parts.append(str(sr_out.get("sentinel_version") or "sentinel_common_v6"))
                    sent_eval_protocol = sr_out.get("sentinel_eval_protocol")
                    sent_out_of_sample = sr_out.get("sentinel_out_of_sample")
            except ImportError:
                import joblib  # type: ignore

                model = joblib.load(str(sentinel_joblib))
                if hasattr(model, "score_wavs"):
                    sr_out = model.score_wavs([str(p) for p in paths])
                    val = float(sr_out["p_human_mean"] if isinstance(sr_out, dict) else sr_out)
                    if math.isfinite(val):
                        frozen_sent = round(float(np.clip(val, 0.0, 1.0)), 4)
                        sent_ver_parts.append("sentinel_common_v6")
        except Exception as exc:
            print(f"[eval_v6] Common sentinel warning for {name}: {exc}", flush=True)

    elapsed_s = round(time.perf_counter() - t0, 2)
    print(
        f"[eval_v6] {name:26s} n={len(clip_res):3d} nat={native_sr:5d} arch={archive_sr:5d} "
        f"maxEnv={env_48['max_env_prom_db']:5.2f}dB maxTile={tile_by_hop[best_tile_hop]:5.1f}% "
        f"psht={str(psht_med):>6s} midSh={str(mid_sh_med):>5s}dB rise20={str(onset_rise20_ms_med):>5s}ms "
        f"mod12.5={str(mod_gt_12_5hz_share):>5s} sent={str(frozen_sent):>6s} ({elapsed_s:.1f}s)",
        flush=True,
    )

    return {
        "n_utts": len(clip_res),
        "total_audio_sec": total_s,
        "lead_silence_ms_med": round(float(np.median([r["lead_silence_ms"] for r in clip_res])), 2),
        "native_sr_hz": native_sr,
        "archive_sr_hz": archive_sr,
        "wav_manifest_sha256": manifest_sha,
        "uid_list_sha256": uid_list_sha,
        "clip_manifest_path": str(clip_manifest_path) if clip_manifest_path else None,
        "selected_paths": paths,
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
            "fric_erb_dist": None,
            "tract_slope_dist": None,
            "gci_r_med": gci_r_med,
            "pause_grid_db": pause_grid_db,
            "psht_periodicity_2_4k": psht_med,
            "midband_cepstral_sharpness": mid_sh_med,
            "pct_joint_coupling_dist": None,
            "glottal_lpr_kurtosis_dist": None,
            "onset_rise20_ms_med": onset_rise20_ms_med,
            "onset_pre_echo_db_med": onset_pre_echo_db_med,
            "lpc_phase_var_med": lpc_phase_var_med,
            "glottal_asym_med": glottal_asym_med,
            "cycle_jitter_pct_med": cycle_jitter_pct_med,
            "cycle_shimmer_db_med": cycle_shimmer_db_med,
            "glottal_micro_dist": None,
            "pct_bandpass_dist": None,
            "mod_gt_12_5hz_share": mod_gt_12_5hz_share,
        },
        "tier_b": tier_b,
        "anti_goodhart_sentinel": {
            "excluded_from_training_target": True,
            "sentinel_version": "+".join(sent_ver_parts) if sent_ver_parts else None,
            "frozen_sentinel_p_human": frozen_sent,
            "sentinel_eval_protocol": sent_eval_protocol,
            "sentinel_out_of_sample": sent_out_of_sample,
            "jpc_frozen_p_human_mean": jpc_mean,
            "jpc_frozen_p_human_median": jpc_med,
        },
        "profile": profile,
        "_clip_res": clip_res,
    }


def compute_bootstrap_ci_v6(
    clip_res: list[dict[str, Any]],
    anchor_bank: dict[str, Any],
    *,
    exclude_corpus: str | None = None,
    mos_per_clip: list[float | None] | None = None,
    wer_per_clip: list[tuple[int, int] | None] | None = None,
    fallback_utmos: float | None = None,
    fallback_wer: float | None = None,
    n_boot: int = BOOTSTRAP_N_BOOT,
    seed: int = BOOTSTRAP_SEED,
    draws_out: dict[str, Any] | None = None,
) -> tuple[list[float] | None, list[float] | None]:
    """RT-22: Exact clip-level bootstrap (n_boot=200, fixed seed=20260601) across ALL /v3 super-loss inputs."""
    n = len(clip_res)
    if n < 2:
        return None, None

    # Precompute anchor whitened bandpass PCT metric once
    all_spks: dict[str, dict[str, Any]] = anchor_bank["speakers"]
    anc_profiles = [
        v for k, v in sorted(all_spks.items())
        if "jenny" not in k.lower() and (not exclude_corpus or not k.startswith(f"{exclude_corpus}:"))
    ]
    bp_metric_cache = _build_whitened_pct_bandpass_metric(anc_profiles)

    # Precompute compact per-clip sufficient statistics for O(1) bootstrap aggregation
    clk_mat = np.asarray([[r["clk_48"][str(hm)] for hm, _ in CLOCK_HOPS_MS] for r in clip_res], dtype=np.float64)
    psht_arr = np.asarray([r["psht"] for r in clip_res], dtype=np.float64)
    msh_arr = np.asarray([r["mid_sh"] for r in clip_res], dtype=np.float64)
    jit_arr = np.asarray([r.get("cycle_jitter_pct", float("nan")) for r in clip_res], dtype=np.float64)
    shim_arr = np.asarray([r.get("cycle_shimmer_db", float("nan")) for r in clip_res], dtype=np.float64)
    mod_arr = np.asarray([r.get("mod_gt_12_5hz", float("nan")) for r in clip_res], dtype=np.float64)
    env_segs = [r["env_48_seg"] for r in clip_res]
    ft_clips = [r["fric_tract"] for r in clip_res]
    lpr_lk_clips = [r["lpr_lk"] for r in clip_res]
    lpr_cr_clips = [r["lpr_cr"] for r in clip_res]
    lpr_pvar_clips = [r.get("lpr_pvar", np.zeros(0, dtype=np.float64)) for r in clip_res]
    lpr_asym_clips = [r.get("lpr_asym", np.zeros(0, dtype=np.float64)) for r in clip_res]
    onset_r20_clips = [r.get("onset_r20", np.zeros(0, dtype=np.float64)) for r in clip_res]
    onset_pre_clips = [r.get("onset_pre", np.zeros(0, dtype=np.float64)) for r in clip_res]

    # Exact PCT & slow/fast bandpass PCT sufficient stats per clip
    c0_n = np.zeros(n, dtype=np.float64)
    c0_s = np.zeros((n, 12), dtype=np.float64)
    c0_g = np.zeros((n, 12, 12), dtype=np.float64)
    c1_n = np.zeros(n, dtype=np.float64)
    c1_sp = np.zeros((n, 12), dtype=np.float64)
    c1_sn = np.zeros((n, 12), dtype=np.float64)
    c1_qp = np.zeros((n, 12), dtype=np.float64)
    c1_qn = np.zeros((n, 12), dtype=np.float64)
    c1_g = np.zeros((n, 12, 12), dtype=np.float64)
    bp_n = np.zeros(n, dtype=np.float64)
    bp_ss = np.zeros((n, 12), dtype=np.float64)
    bp_sf = np.zeros((n, 12), dtype=np.float64)
    bp_gss = np.zeros((n, 12, 12), dtype=np.float64)
    bp_gff = np.zeros((n, 12, 12), dtype=np.float64)
    bp_dsf = np.zeros((n, 12), dtype=np.float64)
    for i, r in enumerate(clip_res):
        Xa = r["t_act"].astype(np.float64)
        if len(Xa) > 0:
            c0_n[i] = float(len(Xa))
            c0_s[i] = Xa.sum(axis=0)
            c0_g[i] = Xa.T @ Xa
        Xp = r["t_prev"].astype(np.float64)
        Xn = r["t_next"].astype(np.float64)
        if len(Xp) > 0 and len(Xn) == len(Xp):
            c1_n[i] = float(len(Xp))
            c1_sp[i] = Xp.sum(axis=0)
            c1_sn[i] = Xn.sum(axis=0)
            c1_qp[i] = (Xp * Xp).sum(axis=0)
            c1_qn[i] = (Xn * Xn).sum(axis=0)
            c1_g[i] = Xp.T @ Xn
        Vs = r.get("bp_vs", np.zeros((0, 12), dtype=np.float64)).astype(np.float64)
        Vf = r.get("bp_vf", np.zeros((0, 12), dtype=np.float64)).astype(np.float64)
        if len(Vs) > 0 and len(Vf) == len(Vs):
            bp_n[i] = float(len(Vs))
            bp_ss[i] = Vs.sum(axis=0)
            bp_sf[i] = Vf.sum(axis=0)
            bp_gss[i] = Vs.T @ Vs
            bp_gff[i] = Vf.T @ Vf
            bp_dsf[i] = (Vs * Vf).sum(axis=0)

    # Precompute bootstrap draw indices once (deterministic seed)
    rng = np.random.default_rng(int(seed))
    boot_indices = rng.integers(0, n, size=(int(n_boot), n))

    # Exact 8-PC tile variance per hop via Gram matrix cyclic-trace identity + parallel BLAS/LAPACK threads:
    half = max(1, n // 2)
    nb = int(n_boot)
    w_fit = np.zeros((nb, n), dtype=np.float32)
    w_ev = np.zeros((nb, n), dtype=np.float32)
    for b in range(nb):
        idx = boot_indices[b]
        w_fit[b] = np.bincount(idx[:half], minlength=n)
        w_ev[b] = np.bincount(idx[half:], minlength=n)

    def _boot_tile_one_hop(hop_pair: tuple[float, int]) -> np.ndarray:
        hm, h_dim = hop_pair
        hk = str(hm)
        g_flat = np.zeros((n, h_dim * h_dim), dtype=np.float32)
        cnts = np.zeros(n, dtype=np.float32)
        for i, r in enumerate(clip_res):
            t_arr = r["tiles_48"][hk]
            if len(t_arr) > 0:
                td = t_arr.astype(np.float32)
                g_flat[i] = (td.T @ td).ravel()
                cnts[i] = float(len(td))
        nf_all = w_fit @ cnts
        ne_all = w_ev @ cnts
        out_b = np.zeros(nb, dtype=np.float64)
        for b in range(nb):
            nf = float(nf_all[b])
            ne = float(ne_all[b])
            if nf <= 0.0 or ne <= 0.0:
                continue
            c_fit = (w_fit[b] @ g_flat).reshape(h_dim, h_dim).astype(np.float64) / nf
            c_ev = (w_ev[b] @ g_flat).reshape(h_dim, h_dim).astype(np.float64) / ne
            _, v8 = sla.eigh(c_fit, subset_by_index=[h_dim - 8, h_dim - 1], driver="evr", check_finite=False)
            out_b[b] = float(np.clip(np.sum(v8 * (c_ev @ v8)) * 100.0, 0.0, 100.0))
        return out_b

    with ThreadPoolExecutor(max_workers=len(TILE_HOPS_MS)) as hop_ex:
        hop_curves = list(hop_ex.map(_boot_tile_one_hop, TILE_HOPS_MS))
    boot_max_tile = np.max(np.stack(hop_curves, axis=0), axis=0)

    triu_idx = np.triu_indices(12, k=1)
    comp_draws: list[float] = []
    held_draws: list[float] = []
    tile_draws: list[float] = []
    utmos_draws: list[float | None] = []
    wer_draws: list[float | None] = []
    for b in range(int(n_boot)):
        idx = boot_indices[b]
        max_clk_b = float(np.max(np.median(clk_mat[idx], axis=0)))
        env_b = float(_envelope_prominence_from_segs([env_segs[i] for i in idx])["max_env_prom_db"])
        tile_b = float(boot_max_tile[b])

        ps_sub = psht_arr[idx]
        ps_sub = ps_sub[np.isfinite(ps_sub)]
        psht_b = float(np.clip(np.median(ps_sub), 0.0, 1.0)) if len(ps_sub) else None
        ms_sub = msh_arr[idx]
        ms_sub = ms_sub[np.isfinite(ms_sub)]
        msh_b = max(0.0, float(np.median(ms_sub))) if len(ms_sub) else None

        jit_sub = jit_arr[idx]
        jit_sub = jit_sub[np.isfinite(jit_sub)]
        jit_b = float(np.median(jit_sub)) if len(jit_sub) else None
        shim_sub = shim_arr[idx]
        shim_sub = shim_sub[np.isfinite(shim_sub)]
        shim_b = float(np.median(shim_sub)) if len(shim_sub) else None
        mod_sub = mod_arr[idx]
        mod_sub = mod_sub[np.isfinite(mod_sub)]
        mod_b = float(np.clip(np.median(mod_sub), 0.0, 1.0)) if len(mod_sub) else None

        r20_sub = [onset_r20_clips[i] for i in idx if len(onset_r20_clips[i]) > 0]
        pre_sub = [onset_pre_clips[i] for i in idx if len(onset_pre_clips[i]) > 0]
        r20_b = float(np.median(np.concatenate(r20_sub))) if r20_sub else None
        pre_b = float(np.median(np.concatenate(pre_sub))) if pre_sub else None

        prof_b = _aggregate_fric_tract([ft_clips[i] for i in idx])
        n0 = float(c0_n[idx].sum())
        if n0 > 1.0:
            s0 = c0_s[idx].sum(axis=0)
            g0 = c0_g[idx].sum(axis=0)
            mu0 = s0 / n0
            cov0 = g0 / n0 - np.outer(mu0, mu0)
            std0 = np.sqrt(np.maximum(np.diag(cov0), 0.0)) + 1e-8
            C0 = np.clip(cov0 / np.outer(std0, std0), -1.0, 1.0)
            prof_b["pct_c0_triu"] = C0[triu_idx].tolist()
        else:
            prof_b["pct_c0_triu"] = [0.0] * 66

        n1 = float(c1_n[idx].sum())
        if n1 > 1.0:
            sp = c1_sp[idx].sum(axis=0)
            sn = c1_sn[idx].sum(axis=0)
            mup = sp / n1
            mun = sn / n1
            stdp = np.sqrt(np.maximum(c1_qp[idx].sum(axis=0) / n1 - mup * mup, 0.0)) + 1e-8
            stdn = np.sqrt(np.maximum(c1_qn[idx].sum(axis=0) / n1 - mun * mun, 0.0)) + 1e-8
            cov1 = c1_g[idx].sum(axis=0) / n1 - np.outer(mup, mun)
            C1 = np.clip(cov1 / np.outer(stdp, stdn), -1.0, 1.0)
            prof_b["pct_c1_flat"] = C1.ravel().tolist()
        else:
            prof_b["pct_c1_flat"] = [0.0] * 144

        nbp = float(bp_n[idx].sum())
        if nbp > 1.0:
            mus = bp_ss[idx].sum(axis=0) / nbp
            muf = bp_sf[idx].sum(axis=0) / nbp
            covs = bp_gss[idx].sum(axis=0) / nbp - np.outer(mus, mus)
            covf = bp_gff[idx].sum(axis=0) / nbp - np.outer(muf, muf)
            sds = np.sqrt(np.maximum(np.diag(covs), 0.0)) + 1e-8
            sdf = np.sqrt(np.maximum(np.diag(covf), 0.0)) + 1e-8
            Cs = np.clip(covs / np.outer(sds, sds), -1.0, 1.0)
            Cf = np.clip(covf / np.outer(sdf, sdf), -1.0, 1.0)
            cross_d = np.clip((bp_dsf[idx].sum(axis=0) / nbp - mus * muf) / (sds * sdf), -1.0, 1.0)
            e_ratio = np.log((sdf + 1e-6) / (sds + 1e-6))
            prof_b["pct_bandpass_slow_fast"] = np.concatenate([Cs[triu_idx], Cf[triu_idx], cross_d, e_ratio]).tolist()
        else:
            prof_b["pct_bandpass_slow_fast"] = [0.0] * 156

        lk_sub = [lpr_lk_clips[i] for i in idx if len(lpr_lk_clips[i]) > 0]
        cr_sub = [lpr_cr_clips[i] for i in idx if len(lpr_cr_clips[i]) > 0]
        if lk_sub and cr_sub:
            lka = np.concatenate(lk_sub)
            cra = np.concatenate(cr_sub)
            prof_b["lpr_vec"] = [
                float(np.median(lka)),
                float(np.quantile(lka, 0.75) - np.quantile(lka, 0.25)),
                float(np.quantile(lka, 0.90)),
                float(np.median(cra)),
            ]
        else:
            prof_b["lpr_vec"] = [0.0, 0.0, 0.0, 0.0]
        pv_sub = [lpr_pvar_clips[i] for i in idx if len(lpr_pvar_clips[i]) > 0]
        as_sub = [lpr_asym_clips[i] for i in idx if len(lpr_asym_clips[i]) > 0]
        prof_b["lpc_phase_var"] = float(np.median(np.concatenate(pv_sub))) if pv_sub else None
        prof_b["glottal_asym"] = float(np.median(np.concatenate(as_sub))) if as_sub else None
        prof_b["cycle_jitter_pct"] = jit_b
        prof_b["cycle_shimmer_db"] = shim_b

        dist_b = compute_human_distances_v3(
            prof_b, anchor_bank, exclude_corpus=exclude_corpus, _bp_metric_cache=bp_metric_cache,
        )

        if mos_per_clip is not None and len(mos_per_clip) == n:
            ms_vals = [mos_per_clip[i] for i in idx if mos_per_clip[i] is not None]
            utmos_b = float(np.mean(ms_vals)) if ms_vals else fallback_utmos
        else:
            utmos_b = fallback_utmos

        if wer_per_clip is not None and len(wer_per_clip) == n:
            ed_s = sum(wer_per_clip[i][0] for i in idx if wer_per_clip[i] is not None)
            wd_s = sum(wer_per_clip[i][1] for i in idx if wer_per_clip[i] is not None)
            wer_b = float(np.clip(100.0 * ed_s / float(wd_s), 0.0, 100.0)) if wd_s > 0 else fallback_wer
        else:
            wer_b = fallback_wer

        m_b = {
            "tier_a_common_band": {
                "max_tile_8pc_hop_sweep_pct": tile_b,
                "max_env_prom_db_60_250hz": env_b,
                "max_clock_s_hop_sweep": max_clk_b,
                "pct_joint_coupling_dist": dist_b["pct_joint_coupling_dist"],
                "pct_bandpass_dist": dist_b["pct_bandpass_dist"],
                "psht_periodicity_2_4k": psht_b,
                "midband_cepstral_sharpness": msh_b,
                "glottal_lpr_kurtosis_dist": dist_b["glottal_lpr_kurtosis_dist"],
                "glottal_micro_dist": dist_b["glottal_micro_dist"],
                "onset_rise20_ms_med": r20_b,
                "onset_pre_echo_db_med": pre_b,
                "fric_erb_dist": dist_b["fric_erb_dist"],
                "tract_slope_dist": dist_b["tract_slope_dist"],
                "mod_gt_12_5hz_share": mod_b,
            },
            "perceptual": {
                "utmos22_mean": utmos_b,
                "wer_pct": wer_b,
            },
        }
        sc_b, _ = compute_v6_super_loss(m_b)
        hl_b = compute_v6_super_loss_heldout(m_b)
        tile_draws.append(round(float(tile_b), 4))
        utmos_draws.append(round(float(utmos_b), 5) if utmos_b is not None else None)
        wer_draws.append(round(float(wer_b), 4) if wer_b is not None else None)
        if sc_b is not None:
            comp_draws.append(sc_b)
        if hl_b is not None:
            held_draws.append(hl_b)

    if isinstance(draws_out, dict):
        draws_out.update({
            "seed": int(seed),
            "n_boot": int(n_boot),
            "n_clips": int(n),
            "composite_draws": [round(float(v), 6) for v in comp_draws] if len(comp_draws) == int(n_boot) else None,
            "heldout_draws": [round(float(v), 6) for v in held_draws] if len(held_draws) == int(n_boot) else None,
            "tile_max_hop_draws": tile_draws if len(tile_draws) == int(n_boot) else None,
            "utmos_draws": utmos_draws if (len(utmos_draws) == int(n_boot) and all(v is not None for v in utmos_draws)) else None,
            "wer_pooled_draws": wer_draws if (len(wer_draws) == int(n_boot) and all(v is not None for v in wer_draws)) else None,
        })

    comp_ci = (
        [round(float(np.quantile(comp_draws, 0.025)), 4), round(float(np.quantile(comp_draws, 0.975)), 4)]
        if len(comp_draws) >= 20
        else None
    )
    held_ci = (
        [round(float(np.quantile(held_draws, 0.025)), 4), round(float(np.quantile(held_draws, 0.975)), 4)]
        if len(held_draws) >= 20
        else None
    )
    return comp_ci, held_ci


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
    """RT-8: Locate persistent WAV sources ONLY (never `/tmp/`)."""
    sources: dict[str, dict[str, Any]] = {}

    def _reg(eid: str, wdir: Path, pat: str, is_human: bool = False) -> None:
        if eid in sources or not wdir.is_dir() or str(wdir).startswith("/tmp/"):
            return
        if len(list(wdir.glob(pat))) >= 5:
            sources[eid] = {"engine_id": eid, "wav_dir": str(wdir), "glob": pat, "is_human": is_human}

    # 1. Persistent shared /mnt/xbabe3-external/xsr/v6_studio/bench_wavs + explicit --wav-root
    for root in [Path("/mnt/xbabe3-external/xsr/v6_studio/bench_wavs")] + list(extra_wav_roots or []):
        if not root.is_dir() or str(root).startswith("/tmp/"):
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

    return sources


def build_v6_entry_from_waveform(
    engine_id: str,
    ev: dict[str, Any],
    *,
    v5_base: dict[str, Any] | None,
    perceptual_fresh: dict[str, Any] | None,
    anchor_corpus_ids: list[str],
    n_anchor_speakers: int,
    anchor_set_sha256: str,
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
        "compute_ttfa_ms": None,
        "lead_silence_ms_med": None,
        "audible_ttfa_ms": None,
        "true_ttfa_ms_med": None,
        "peak_rss_mb": None,
        "artifact_mb": None,
        "foreign_load_pct": None,
        "speed_run_id": None,
    })
    for k in ("rtfx_med", "rtfx_pooled", "ttfb_ms_med", "compute_ttfa_ms", "lead_silence_ms_med", "audible_ttfa_ms", "true_ttfa_ms_med", "peak_rss_mb", "artifact_mb"):
        if ov.get(k) is not None:
            perf[k] = ov[k]
    cpu_mod, spd_proto = _infer_speed_metadata(perf)
    perf.setdefault("speed_host_cpu_model", cpu_mod)
    perf.setdefault("speed_protocol", spd_proto)
    perf.setdefault("foreign_load_pct", None)
    perf.setdefault("speed_run_id", None)
    if not ov.get("display_name"):
        display_name = _apply_metadata_fixups(engine_id, display_name, arch, perf)
    else:
        _apply_metadata_fixups(engine_id, display_name, arch, perf)
    # RT-31: Uniform -40 dBFS lead silence + explicit compute_ttfa_ms vs audible_ttfa_ms on EVERY engine (including XSR!)
    meas_ls = ev.get("lead_silence_ms_med")
    if category == "real_human":
        perf["compute_ttfa_ms"] = None
        perf["lead_silence_ms_med"] = meas_ls
        perf["audible_ttfa_ms"] = None
        perf["true_ttfa_ms_med"] = None
    else:
        c_ttfa = perf.get("compute_ttfa_ms")
        if c_ttfa is None:
            c_ttfa = perf.get("ttfb_ms_med")
        ls_eff = meas_ls if meas_ls is not None else perf.get("lead_silence_ms_med")
        perf["compute_ttfa_ms"] = round(float(c_ttfa), 2) if c_ttfa is not None else None
        perf["lead_silence_ms_med"] = round(float(ls_eff), 2) if ls_eff is not None else None
        if perf["compute_ttfa_ms"] is not None and perf["lead_silence_ms_med"] is not None:
            perf["audible_ttfa_ms"] = round(perf["compute_ttfa_ms"] + perf["lead_silence_ms_med"], 2)
            perf["true_ttfa_ms_med"] = perf["audible_ttfa_ms"]
        else:
            perf["audible_ttfa_ms"] = perf.get("true_ttfa_ms_med")

    # RT-3: NEVER silently copy mixed-judge WER OR cross-manifest perceptual scores from v5!
    base_pc = base.get("perceptual") or {}
    base_wav_sha = (base.get("provenance") or {}).get("wav_manifest_sha256")
    same_manifest = bool(base_wav_sha and base_wav_sha == ev.get("wav_manifest_sha256"))
    if perceptual_fresh is not None:
        perceptual = {k: v for k, v in perceptual_fresh.items() if k not in ("mos_per_clip", "wer_per_clip")}
    else:
        v5_wer_judge = base_pc.get("wer_judge")
        wer_ok = same_manifest and v5_wer_judge == DEFAULT_WER_JUDGE and base_pc.get("wer_pct") is not None
        utmos_ok = same_manifest and base_pc.get("utmos22_mean") is not None
        perceptual = {
            "utmos22_mean": base_pc.get("utmos22_mean") if utmos_ok else None,
            "utmos22_median": base_pc.get("utmos22_median") if utmos_ok else None,
            "utmos22_p10": base_pc.get("utmos22_p10") if utmos_ok else None,
            "utmos22_max": base_pc.get("utmos22_max") if utmos_ok else None,
            "utmos_judge": DEFAULT_UTMOS_JUDGE if utmos_ok else None,
            "utmos_judge_version": "tarepan/SpeechMOS:v1.2.0" if utmos_ok else None,
            "wer_pct": base_pc.get("wer_pct") if wer_ok else None,
            "wer_judge": DEFAULT_WER_JUDGE if wer_ok else None,
            "wer_judge_version": "faster-whisper==1.2.1" if wer_ok else None,
        }
    if ov.get("utmos22_mean") is not None:
        perceptual["utmos22_mean"] = ov["utmos22_mean"]
        perceptual["utmos22_median"] = ov.get("utmos22_median", ov["utmos22_mean"])
        perceptual["utmos_judge"] = DEFAULT_UTMOS_JUDGE
        perceptual["utmos_judge_version"] = perceptual.get("utmos_judge_version") or "tarepan/SpeechMOS:v1.2.0"
    if ov.get("wer_pct") is not None:
        perceptual["wer_pct"] = ov["wer_pct"]
        perceptual["wer_judge"] = ov.get("wer_judge") or DEFAULT_WER_JUDGE
        perceptual["wer_judge_version"] = perceptual.get("wer_judge_version") or "faster-whisper==1.2.1"

    ta = ev["tier_a"]
    eff_sr = min(int(ev["native_sr_hz"]), int(ev["archive_sr_hz"]))
    tb = ev["tier_b"] if eff_sr >= 32_000 else None
    sent = dict(ev["anti_goodhart_sentinel"])
    if eff_sr >= 44_100 and sent["jpc_frozen_p_human_mean"] is None and base:
        b_tb = (base.get("v5_super_loss") or {}).get("tier_b_studio_fullband") or {}
        if b_tb.get("jpc_frozen_p_human_mean") is not None:
            sent["jpc_frozen_p_human_mean"] = b_tb["jpc_frozen_p_human_mean"]
            sent["jpc_frozen_p_human_median"] = b_tb.get("jpc_frozen_p_human_median")
            sent["sentinel_version"] = sent["sentinel_version"] or "jpc_frozen_v5"

    # RT-1 + RT-3 + RT-13 + RT-22: Ranked ONLY when all 11 terms & pinned judges are complete!
    score, terms = compute_v6_super_loss({"tier_a_common_band": ta, "perceptual": perceptual})
    heldout_score = compute_v6_super_loss_heldout({"tier_a_common_band": ta, "perceptual": perceptual})
    judges_ok = (perceptual.get("wer_judge") == DEFAULT_WER_JUDGE) and (perceptual.get("utmos_judge") == DEFAULT_UTMOS_JUDGE)
    comp_ci95 = ev.get("composite_ci95")
    held_ci95 = ev.get("heldout_ci95")
    if score is not None and terms is not None and heldout_score is not None and judges_ok:
        scoring_mode = "waveform_measured"
    else:
        scoring_mode = "v5_migrated_pending_wav_rescore"
        score, terms, heldout_score, comp_ci95, held_ci95 = None, None, None, None, None

    splits_note = ""
    if engine_id == "real_human_jenny_l0_48k":
        sp_path = Path("/mnt/xbabe3-external/xsr/v6_studio/refbank/splits_v6.json")
        if sp_path.is_file():
            try:
                sp_sha = json.loads(sp_path.read_text(encoding="utf-8")).get("manifest_sha256", "")
                if sp_sha:
                    splits_note = f" splits_v6.manifest_sha256={sp_sha}."
            except Exception:
                pass

    entry = {
        "schema_version": SCHEMA_VERSION,
        "engine_id": engine_id,
        "display_name": display_name,
        "category": category,
        "architecture": arch,
        "audio_format": {
            "native_sr_hz": int(ev["native_sr_hz"]),
            "archive_sr_hz": int(ev["archive_sr_hz"]),
            "panel_name": panel_name,
            "n_utts": int(ev["n_utts"]),
            "total_audio_sec": float(ev["total_audio_sec"]),
        },
        "performance": perf,
        "v6_super_loss": {
            "formula_version": FORMULA_VERSION,
            "formula_version_sha256": FORMULA_VERSION_SHA256,
            "composite_score": score,
            "composite_ci95": comp_ci95,
            "heldout_composite_score": heldout_score,
            "heldout_ci95": held_ci95,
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
            "scoring_mode": scoring_mode,
            "source_receipt_path": str(ev.get("wav_dir") or base.get("provenance", {}).get("source_receipt_path", "")),
            "wav_manifest_sha256": ev["wav_manifest_sha256"],
            "uid_list_sha256": ev.get("uid_list_sha256"),
            "clip_manifest_path": ev.get("clip_manifest_path"),
            "anchor_set_sha256": anchor_set_sha256,
            "anchor_corpus_ids": anchor_corpus_ids,
            "n_anchor_speakers": n_anchor_speakers,
            "notes": (
                f"{'Ranked waveform_measured' if scoring_mode == 'waveform_measured' else 'Waveform physics measured; pending pinned-judge perceptual rescore'} "
                f"on {ev['n_utts']} clips ({ev['total_audio_sec']:.1f}s) on host '{host_tag}' "
                f"(q05-q95 anchors: {','.join(anchor_corpus_ids)}, {n_anchor_speakers} spk, Jenny excluded).{splits_note}"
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
    """RT-1/RT-3/RT-9 lossless migration for engines awaiting 5-node fleet rescore (strictly unranked, composite=null)."""
    eid = v5_entry["engine_id"]
    v5_ta = v5_entry["v5_super_loss"]["tier_a_common_band_4_8k"]
    v5_tb = v5_entry["v5_super_loss"].get("tier_b_studio_fullband")
    archive_sr = int(v5_entry["audio_format"]["native_sr_hz"])
    native_sr = TRUE_NATIVE_SR_MAP.get(eid, archive_sr)
    eff_sr = min(native_sr, archive_sr)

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
        "onset_rise20_ms_med": None,
        "onset_pre_echo_db_med": None,
        "lpc_phase_var_med": None,
        "glottal_asym_med": None,
        "cycle_jitter_pct_med": None,
        "cycle_shimmer_db_med": None,
        "glottal_micro_dist": None,
        "pct_bandpass_dist": None,
        "mod_gt_12_5hz_share": None,
    }
    tb = None
    if eff_sr >= 32_000 and v5_tb is not None:
        tb = {
            "air_12khz_ridge_db": None,
            "tile_8pc_8_12k_pct": v5_tb.get("tile_8pc_8_12k_pct"),
            "tile_8pc_12_16k_pct": v5_tb.get("tile_8pc_12_16k_pct") if eff_sr >= 44_100 else None,
            "clock_s_8_12k": v5_tb.get("clock_s_8_12k"),
            "env_100hz_8_12k_db": v5_tb.get("env_100hz_8_12k_db"),
        }

    jpc_m = v5_tb.get("jpc_frozen_p_human_mean") if (eff_sr >= 44_100 and isinstance(v5_tb, dict)) else None
    jpc_med = v5_tb.get("jpc_frozen_p_human_median") if (eff_sr >= 44_100 and isinstance(v5_tb, dict)) else None
    sent = {
        "excluded_from_training_target": True,
        "sentinel_version": "jpc_frozen_v5" if jpc_m is not None else None,
        "frozen_sentinel_p_human": None,
        "jpc_frozen_p_human_mean": jpc_m,
        "jpc_frozen_p_human_median": jpc_med,
    }

    # RT-3: Do NOT claim mixed-judge v5 WER as pinned v6 WER; preserve historical judge label honestly while unranked
    orig_pc = v5_entry["perceptual"]
    pc = {
        "utmos22_mean": orig_pc.get("utmos22_mean"),
        "utmos22_median": orig_pc.get("utmos22_median"),
        "utmos22_p10": orig_pc.get("utmos22_p10"),
        "utmos22_max": orig_pc.get("utmos22_max"),
        "utmos_judge": DEFAULT_UTMOS_JUDGE if orig_pc.get("utmos22_mean") is not None else None,
        "utmos_judge_version": "tarepan/SpeechMOS:v1.2.0" if orig_pc.get("utmos22_mean") is not None else None,
        "wer_pct": orig_pc.get("wer_pct") if orig_pc.get("wer_judge") == DEFAULT_WER_JUDGE else None,
        "wer_judge": DEFAULT_WER_JUDGE if orig_pc.get("wer_judge") == DEFAULT_WER_JUDGE else None,
        "wer_judge_version": "faster-whisper==1.2.1" if orig_pc.get("wer_judge") == DEFAULT_WER_JUDGE else None,
    }

    perf = dict(v5_entry["performance"])
    cpu_mod, spd_proto = _infer_speed_metadata(perf)
    perf["speed_host_cpu_model"] = cpu_mod
    perf["speed_protocol"] = spd_proto
    perf.setdefault("foreign_load_pct", None)
    perf.setdefault("speed_run_id", None)
    c_ttfa = perf.get("ttfb_ms_med")
    ls_ms = perf.get("lead_silence_ms_med")
    perf["compute_ttfa_ms"] = round(float(c_ttfa), 2) if c_ttfa is not None else None
    if perf["compute_ttfa_ms"] is not None and ls_ms is not None:
        perf["audible_ttfa_ms"] = round(perf["compute_ttfa_ms"] + float(ls_ms), 2)
        perf["true_ttfa_ms_med"] = perf["audible_ttfa_ms"]
    else:
        perf["audible_ttfa_ms"] = perf.get("true_ttfa_ms_med")

    af = dict(v5_entry["audio_format"])
    af["native_sr_hz"] = native_sr
    af["archive_sr_hz"] = archive_sr

    orig_prov = v5_entry["provenance"]
    arch_mig = dict(v5_entry["architecture"])
    disp_mig = _apply_metadata_fixups(eid, str(v5_entry["display_name"]), arch_mig, perf)
    entry = {
        "schema_version": SCHEMA_VERSION,
        "engine_id": eid,
        "display_name": disp_mig,
        "category": v5_entry["category"],
        "architecture": arch_mig,
        "audio_format": af,
        "performance": perf,
        "v6_super_loss": {
            "formula_version": FORMULA_VERSION,
            "formula_version_sha256": FORMULA_VERSION_SHA256,
            "composite_score": None,
            "composite_ci95": None,
            "heldout_composite_score": None,
            "heldout_ci95": None,
            "term_breakdown": None,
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
            "source_receipt_path": f"benchmarks/v5/engines/{eid}.json",
            "wav_manifest_sha256": orig_prov["wav_manifest_sha256"],
            "uid_list_sha256": None,
            "clip_manifest_path": None,
            "anchor_set_sha256": None,
            "anchor_corpus_ids": None,
            "n_anchor_speakers": None,
            "notes": f"Pending 5-node fleet {'synth+score' if eid in MISSING_WAV_SYNTH_ENGINES else 'rescore'} (unranked; RT-1/RT-3 fail-closed). Migrated from benchmarks/v5/engines/{eid}.json.",
        },
    }
    entry["economics"] = derive_economics(entry)
    return entry


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--engines-dir", default=str(DEFAULT_ENGINES_DIR))
    ap.add_argument("--out-json", default=str(DEFAULT_RECEIPT))
    ap.add_argument("--ref-profile-json", default=str(DEFAULT_REF_PROFILE))
    ap.add_argument("--shard-manifest", default=str(DEFAULT_SHARD_MANIFEST))
    ap.add_argument("--clip-manifest-dir", default=str(DEFAULT_CLIP_MANIFEST_DIR))
    ap.add_argument("--stage", default="score", choices=list(VALID_STAGES))
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--score-perceptual", action="store_true", help="RT-3: Re-score UTMOS22 + faster-whisper-large-v3-turbo on exact clip list")
    ap.add_argument("--wav-root", action="append", default=[])
    ap.add_argument("--host-tag", default=socket.gethostname())
    ap.add_argument("--fleet-host", default="", choices=[""] + sorted(FLEET_HOSTS.keys()))
    ap.add_argument("--shard-index", type=int, default=0)
    ap.add_argument("--shard-total", type=int, default=1)
    ap.add_argument("--engine-parallel", type=int, default=0)
    ap.add_argument("--list-shards", action="store_true")
    ap.add_argument("--engines", default="")
    ap.add_argument("--seed-from-v5", action="store_true")
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--max-clips", type=int, default=200)
    ap.add_argument("--jpc-joblib", default=str(DEFAULT_JPC))
    ap.add_argument("--sentinel-joblib", default=str(DEFAULT_SENTINEL))
    ap.add_argument("--recompute-jpc", action="store_true")
    ap.add_argument("--rebuild-refbank", "--rebuild-anchors", dest="rebuild_refbank", action="store_true", help="Explicitly rebuild 40-speaker LOCO human_ref_profiles_v6.json and exit (RT-41)")
    ap.add_argument("--validate", action="store_true")
    ap.add_argument("--skip-paper-tex", action="store_true")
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

    # RT-25: Fail-closed startup verification of hard-coded runtime pins
    if not args.list_shards:
        assert_pinned_runtime_versions(check_perceptual=args.score_perceptual)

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
    clip_mdir = Path(args.clip_manifest_dir) if args.clip_manifest_dir else None
    out_json = Path(args.out_json)
    if (args.shard_total > 1 or args.engines) and args.out_json == str(DEFAULT_RECEIPT):
        out_json = DEFAULT_RECEIPT.with_name(f"competitor_v6_superloss_receipt__{args.host_tag}.json")
    jpc_path = Path(args.jpc_joblib) if args.jpc_joblib else None
    sent_path = Path(args.sentinel_joblib) if args.sentinel_joblib else None
    git_sha = _git_sha()
    measured_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    v5_entries = load_v5_entries()

    # Rebuild 40-speaker LOCO human anchor bank (capped to --workers, 0 Jenny)
    if args.rebuild_refbank:
        bank_new = build_multispeaker_anchor_bank(workers=args.workers)
        _atomic_write_json(ref_path, bank_new)
        full_sha = compute_anchor_set_sha256(bank_new["speakers"])
        libri_only = {k: v for k, v in bank_new["speakers"].items() if not k.startswith("hifitts:")}
        hifi_only = {k: v for k, v in bank_new["speakers"].items() if not k.startswith("librittsr:")}
        print(f"[eval_v6] Wrote rebuilt anchor bank -> {ref_path}", flush=True)
        print(f"  anchor_set_sha256 (full 40 spk):          {full_sha}", flush=True)
        print(f"  anchor_set_sha256 (LOCO excl hifitts 37): {compute_anchor_set_sha256(libri_only)}", flush=True)
        print(f"  anchor_set_sha256 (LOCO excl librittsr 3):{compute_anchor_set_sha256(hifi_only)}", flush=True)
        print(f"  hinge_floors_4_7khz: {json.dumps(bank_new['hinge_floors_4_7khz'], indent=2)}", flush=True)
        print(f"  physiology_anchors_v3: {json.dumps(bank_new['physiology_anchors_v3'], indent=2)}", flush=True)
        return 0

    # Incremental drop-in mode
    if args.add_engine:
        if not args.add_dir or not os.path.isdir(args.add_dir) or args.add_dir.startswith("/tmp/"):
            raise SystemExit("--add-engine requires a persistent non-/tmp --add-dir (RT-8)")
        if not ref_path.exists():
            raise SystemExit(f"RT-11 per-speaker anchor bank JSON required at {ref_path}")
        anchor_bank = json.loads(ref_path.read_text(encoding="utf-8"))
        wavs = sorted(list(Path(args.add_dir).glob("*.wav")) + list(Path(args.add_dir).glob("*.flac")))
        ev = evaluate_engine_audio_v6(
            args.add_engine, wavs, workers=args.workers, max_clips=args.max_clips,
            jpc_joblib=jpc_path, sentinel_joblib=sent_path, clip_manifest_dir=clip_mdir,
        )
        ev["wav_dir"] = args.add_dir
        excl_c = "librittsr" if "librittsr" in args.add_engine else ("hifitts" if "hifitts" in args.add_engine else None)
        dists = compute_human_distances_v3(ev["profile"], anchor_bank, exclude_corpus=excl_c)
        ev["tier_a"]["fric_erb_dist"] = dists["fric_erb_dist"]
        ev["tier_a"]["tract_slope_dist"] = dists["tract_slope_dist"]
        ev["tier_a"]["pct_joint_coupling_dist"] = dists["pct_joint_coupling_dist"]
        ev["tier_a"]["glottal_lpr_kurtosis_dist"] = dists["glottal_lpr_kurtosis_dist"]
        ev["tier_a"]["glottal_micro_dist"] = dists["glottal_micro_dist"]
        ev["tier_a"]["pct_bandpass_dist"] = dists["pct_bandpass_dist"]
        anchor_ids, n_anc_spk, anchor_sha = dists["anchor_corpus_ids"], dists["n_anchor_speakers"], dists["anchor_set_sha256"]
        perc_fresh = score_perceptual_pinned(ev["selected_paths"], Path(args.add_dir), cpu_threads=args.workers) if args.score_perceptual else None
        comp_ci, held_ci = compute_bootstrap_ci_v6(
            ev.pop("_clip_res", []), anchor_bank, exclude_corpus=excl_c,
            mos_per_clip=perc_fresh.get("mos_per_clip") if perc_fresh else None,
            wer_per_clip=perc_fresh.get("wer_per_clip") if perc_fresh else None,
            fallback_utmos=args.add_utmos, fallback_wer=args.add_wer,
        )
        ev["composite_ci95"] = comp_ci
        ev["heldout_ci95"] = held_ci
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
            perceptual_fresh=perc_fresh, anchor_corpus_ids=anchor_ids,
            n_anchor_speakers=n_anc_spk, anchor_set_sha256=anchor_sha,
            git_sha=git_sha, measured_utc=measured_utc, host_tag=args.host_tag, overrides=ov,
        )
        ep = engines_dir / f"{args.add_engine}.json"
        _atomic_write_json(ep, entry)
        print(f"[eval_v6] Wrote incremental v6 entry -> {ep} (mode={entry['provenance']['scoring_mode']}, score={entry['v6_super_loss']['composite_score']})")
        return 0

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

    # RT-11 & RT-27 & RT-41 & /v3: Fail-closed load of pinned 40-speaker anchor bank (NEVER silently rebuild!)
    anchor_bank = load_pinned_anchor_bank(ref_path)

    def _needs_jpc(eid: str) -> bool:
        if args.recompute_jpc:
            return True
        b = v5_entries.get(eid)
        if not b:
            return True
        b_tb = (b.get("v5_super_loss") or {}).get("tier_b_studio_fullband") or {}
        return b_tb.get("jpc_frozen_p_human_mean") is None

    eval_cache: dict[str, dict[str, Any]] = {}
    written_entries: list[dict[str, Any]] = []

    def _emit_engine(eid: str, ev: dict[str, Any], started_mt: str = "") -> None:
        excl_c = "librittsr" if eid == "real_human_librittsr_24k" else ("hifitts" if eid == "real_human_hifitts_44k" else None)
        dists = compute_human_distances_v3(ev["profile"], anchor_bank, exclude_corpus=excl_c)
        ev["tier_a"]["fric_erb_dist"] = dists["fric_erb_dist"]
        ev["tier_a"]["tract_slope_dist"] = dists["tract_slope_dist"]
        ev["tier_a"]["pct_joint_coupling_dist"] = dists["pct_joint_coupling_dist"]
        ev["tier_a"]["glottal_lpr_kurtosis_dist"] = dists["glottal_lpr_kurtosis_dist"]
        ev["tier_a"]["glottal_micro_dist"] = dists["glottal_micro_dist"]
        ev["tier_a"]["pct_bandpass_dist"] = dists["pct_bandpass_dist"]
        anchor_ids, n_anc_spk, anchor_sha = dists["anchor_corpus_ids"], dists["n_anchor_speakers"], dists["anchor_set_sha256"]

        perc_fresh = None
        if args.score_perceptual:
            perc_fresh = score_perceptual_pinned(
                ev["selected_paths"], Path(ev["wav_dir"]),
                cpu_threads=args.workers,
                whisper_workers=max(1, args.engine_parallel),
            )

        base_pc_fb = (v5_entries.get(eid) or {}).get("perceptual") or {}
        base_sha_fb = ((v5_entries.get(eid) or {}).get("provenance") or {}).get("wav_manifest_sha256")
        same_sha_fb = bool(base_sha_fb and base_sha_fb == ev.get("wav_manifest_sha256"))
        can_boot = perc_fresh is not None or (
            same_sha_fb and base_pc_fb.get("wer_judge") == DEFAULT_WER_JUDGE and base_pc_fb.get("utmos22_mean") is not None
        )
        clip_res_list = ev.pop("_clip_res", [])
        boot_draws: dict[str, Any] = {}
        if can_boot:
            t_boot0 = time.perf_counter()
            comp_ci, held_ci = compute_bootstrap_ci_v6(
                clip_res_list, anchor_bank, exclude_corpus=excl_c,
                mos_per_clip=perc_fresh.get("mos_per_clip") if perc_fresh else None,
                wer_per_clip=perc_fresh.get("wer_per_clip") if perc_fresh else None,
                fallback_utmos=(perc_fresh.get("utmos22_mean") if perc_fresh else base_pc_fb.get("utmos22_mean")),
                fallback_wer=(perc_fresh.get("wer_pct") if perc_fresh else base_pc_fb.get("wer_pct")),
                draws_out=boot_draws,
            )
            ev["composite_ci95"] = comp_ci
            ev["heldout_ci95"] = held_ci
            print(
                f"[eval_v6] {eid:26s} bootstrap({BOOTSTRAP_N_BOOT}, seed={BOOTSTRAP_SEED}): "
                f"comp_ci95={comp_ci} heldout_ci95={held_ci} ({time.perf_counter()-t_boot0:.1f}s)",
                flush=True,
            )
        else:
            ev["composite_ci95"] = None
            ev["heldout_ci95"] = None

        entry = build_v6_entry_from_waveform(
            eid, ev, v5_base=v5_entries.get(eid), perceptual_fresh=perc_fresh,
            anchor_corpus_ids=anchor_ids, n_anchor_speakers=n_anc_spk, anchor_set_sha256=anchor_sha,
            git_sha=git_sha, measured_utc=measured_utc, host_tag=args.host_tag,
        )
        ep = engines_dir / f"{eid}.json"
        # RT-61: Pure additive per-clip & exact system-level paired bootstrap artifact (<eid>.clips.json)
        if clip_res_list:
            sel_paths = list(ev.get("selected_paths") or [])
            mos_list = list(perc_fresh.get("mos_per_clip") or []) if perc_fresh else []
            wer_list = list(perc_fresh.get("wer_per_clip") or []) if perc_fresh else []
            uids_canon = [Path(p).stem for p in sel_paths] if len(sel_paths) == len(clip_res_list) else [f"clip_{i:04d}" for i in range(len(clip_res_list))]
            per_clip_rows: list[dict[str, Any]] = []
            for idx_c, cr in enumerate(clip_res_list):
                t_by_hop = {
                    str(hm): round(_tile_8pc_from_clip_tiles([cr["tiles_48"][str(hm)]])[0], 2)
                    for hm, _ in TILE_HOPS_MS
                }
                t_max_c = max(t_by_hop.values()) if t_by_hop else None
                w_pair = wer_list[idx_c] if idx_c < len(wer_list) else None
                per_clip_rows.append({
                    "uid": uids_canon[idx_c],
                    "dur_s": round(float(cr.get("dur_s", 0.0)), 4),
                    "utmos": round(float(mos_list[idx_c]), 5) if (idx_c < len(mos_list) and mos_list[idx_c] is not None) else None,
                    "wer_edits": int(w_pair[0]) if w_pair is not None else None,
                    "wer_ref_words": int(w_pair[1]) if w_pair is not None else None,
                    "tile_pct_by_hop": t_by_hop,
                    "tile_max_hop_pct": t_max_c,
                    "psht": round(float(cr["psht"]), 4) if math.isfinite(cr.get("psht", float("nan"))) else None,
                    "midband_sharp": round(float(cr["mid_sh"]), 3) if math.isfinite(cr.get("mid_sh", float("nan"))) else None,
                })
            clips_payload = {
                "schema": "xsr.v6_clips/v1",
                "engine_id": eid,
                "formula_version": FORMULA_VERSION,
                "formula_version_sha256": FORMULA_VERSION_SHA256,
                "uid_list_sha256": ev.get("uid_list_sha256"),
                "wav_manifest_sha256": ev.get("wav_manifest_sha256"),
                "n_clips": len(per_clip_rows),
                "uids": uids_canon,
                "tile_statistic_note": (
                    "Receipt max_tile_8pc_hop_sweep_pct is a corpus-level max over hop-sweep Gram eigenvalues; "
                    "paired_bootstrap_draws.tile_max_hop_draws reproduces that exact corpus-level statistic on every bootstrap draw, "
                    "while per_clip[].tile_max_hop_pct records the single-clip hop-sweep max for per-clip diagnostics."
                ),
                "per_clip": per_clip_rows,
                "paired_bootstrap_draws": (
                    {**boot_draws, "uid_list_sha256": ev.get("uid_list_sha256")} if boot_draws else None
                ),
            }
            clips_path = engines_dir / f"{eid}.clips.json"
            _atomic_write_json(clips_path, clips_payload)
            entry["provenance"]["clips_json_path"] = str(clips_path.name)
            entry["provenance"]["clips_json_sha256"] = hashlib.sha256(clips_path.read_bytes()).hexdigest()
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
                status="done" if entry["provenance"]["scoring_mode"] == "waveform_measured" else "pending_perceptual_rescore",
                receipt_path=f"benchmarks/v6/engines/{eid}.json",
                sha256=entry["provenance"]["wav_manifest_sha256"],
                scorer_commit=git_sha,
                started_mt=started_mt or _now_mt(),
                finished_mt=_now_mt(),
            )

    # Evaluate selected local WAV sources (human + non-human) with optional --resume & engine parallelism
    todo_ids = [
        eid for eid in sorted(sources.keys())
        if shard_filter is None or eid in shard_filter
    ]

    def _run_one_engine(eid: str) -> tuple[str, dict[str, Any] | None, str]:
        info = sources[eid]
        wavs = sorted(Path(info["wav_dir"]).glob(info["glob"]))
        t_start_mt = _now_mt()
        if args.resume:
            skip_ok, cur_sha = can_resume_skip(
                eid, wavs, engines_dir, max_clips=args.max_clips,
                expected_scorer_commit=git_sha, wav_root=info["wav_dir"],
            )
            if skip_ok:
                print(f"[eval_v6] RESUME SKIP {eid:26s} (sha256={cur_sha[:12]}, commit={git_sha})", flush=True)
                if manifest_path is not None:
                    upsert_shard_manifest(
                        manifest_path, engine_id=eid, stage=args.stage, host=args.host_tag,
                        workers=args.workers, wav_root=info["wav_dir"], status="skipped_cached",
                        receipt_path=f"benchmarks/v6/engines/{eid}.json", sha256=cur_sha,
                        scorer_commit=git_sha, started_mt=t_start_mt, finished_mt=_now_mt(),
                    )
                return eid, None, t_start_mt
        ev = evaluate_engine_audio_v6(
            eid, wavs, workers=args.workers, max_clips=args.max_clips,
            jpc_joblib=jpc_path, sentinel_joblib=sent_path, run_jpc=_needs_jpc(eid),
            clip_manifest_dir=clip_mdir,
        )
        ev["wav_dir"] = info["wav_dir"]
        _emit_engine(eid, ev, started_mt=t_start_mt)
        return eid, ev, t_start_mt

    if args.engine_parallel > 1 and len(todo_ids) > 1:
        with ThreadPoolExecutor(max_workers=min(args.engine_parallel, len(todo_ids))) as tex:
            for eid, ev, _ in tex.map(_run_one_engine, todo_ids):
                if ev is not None:
                    eval_cache[eid] = ev
    else:
        for eid in todo_ids:
            eid, ev, _ = _run_one_engine(eid)
            if ev is not None:
                eval_cache[eid] = ev

    # Pass 3: Migrate remaining v5 entries cleanly; schedule stage=synth for the 15 missing-WAV engines (RT-14 + G-1)
    if args.seed_from_v5:
        for eid, v5_e in sorted(v5_entries.items()):
            if eid in eval_cache:
                continue
            if shard_filter is not None and eid not in shard_filter:
                continue
            ep = engines_dir / f"{eid}.json"
            if ep.exists():
                try:
                    existing = json.loads(ep.read_text(encoding="utf-8"))
                    if existing.get("provenance", {}).get("scoring_mode") == "waveform_measured" and existing.get("v6_super_loss", {}).get("formula_version_sha256") == FORMULA_VERSION_SHA256:
                        continue
                except Exception:
                    pass
            entry = migrate_v5_entry_to_v6(v5_e, git_sha=git_sha, measured_utc=measured_utc, host_tag=args.host_tag)
            _atomic_write_json(ep, entry)
            written_entries.append(entry)
            if manifest_path is not None:
                now_mt = _now_mt()
                src_info = sources.get(eid)
                src_n_wavs = len(list(Path(src_info["wav_dir"]).glob(src_info["glob"]))) if src_info else 0
                is_missing_wav = (eid in MISSING_WAV_SYNTH_ENGINES) or (src_n_wavs < 100)
                upsert_shard_manifest(
                    manifest_path,
                    engine_id=eid,
                    stage="synth" if is_missing_wav else "score",
                    host=args.host_tag,
                    workers=0,
                    wav_root=str(PERSISTENT_BENCH_WAVS_ROOT / eid) if is_missing_wav else str(sources.get(eid, {}).get("wav_dir", f"benchmarks/v5/engines/{eid}.json")),
                    status="pending_synth" if is_missing_wav else "pending_score",
                    receipt_path=f"benchmarks/v6/engines/{eid}.json",
                    sha256=entry["provenance"]["wav_manifest_sha256"],
                    scorer_commit=git_sha,
                    started_mt=now_mt,
                    finished_mt=now_mt,
                )

    receipt = {
        "schema_version": SCHEMA_VERSION,
        "formula_version": FORMULA_VERSION,
        "formula_version_sha256": FORMULA_VERSION_SHA256,
        "anchor_protocol": anchor_bank["anchor_protocol"],
        "anchor_set_sha256_full": compute_anchor_set_sha256(anchor_bank["speakers"]),
        "n_anchor_speakers": anchor_bank["n_speakers"],
        "measured_utc": measured_utc,
        "host_tag": args.host_tag,
        "shard_index": args.shard_index,
        "shard_total": args.shard_total,
        "git_sha": git_sha,
        "n_written": len(written_entries),
        "n_waveform_measured": sum(1 for e in written_entries if e["provenance"]["scoring_mode"] == "waveform_measured"),
    }
    _atomic_write_json(out_json, receipt)
    print(f"[eval_v6] Completed: wrote {len(written_entries)} entries ({receipt['n_waveform_measured']} ranked waveform_measured) -> {engines_dir}")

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
