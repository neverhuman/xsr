#!/usr/bin/env python3
"""Phase 0 Jenny L0 Calibration & Reference Bank Builder (`jenny_refbank_v4.safetensors`).

Measures EVERY HSI-v4 forensic axis directly on held-out lossless 48 kHz Studio Jenny L0
(dev: seq_id 18000..18249, test: seq_id 18500..18749) — ZERO training leakage — and saves:
  1. `jenny_l0_baseline.json`: exact Jenny L0 percentiles (p10, p25, med, p75, p90, mean, sd)
     and split-half human self-distances `s_H` for every HSI-v4 axis.
  2. `jenny_refbank_v4.safetensors`: 101-point quantile tables + split-half `s_H` + exact
     per-voice Jenny prosody whitening stats (`log_f0_mean/std`, `log_e_mean/std`,
     `ap_logit_mean/std`, `vuv_logit_mean/std`) used by `LivingVoiceLoss v4` and `PackProsodyFlow`.
"""
from __future__ import annotations

import argparse
import glob
import io
import json
import math
import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import scipy.signal as sig
import soundfile as sf
import soxr
import torch
from safetensors.torch import save_file
from scipy.stats import wasserstein_distance

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "python" / "xsr"))

from xsr.audio_profile import V2_48K
from xsr.features import F0_MAX_HZ, F0_MIN_HZ
from xsr.hsi_v4 import analyze_utterance_v4, extract_f0_vuv_48k

_SR = V2_48K.sample_rate
_HOP = V2_48K.hop_samples
_WIN = V2_48K.analysis_window
_FFT = V2_48K.fft_size
_SOS_HPF50 = sig.butter(4, 50.0 / (_SR / 2.0), btype="high", output="sos")
_HANN = np.hanning(_WIN + 1)[:-1].astype(np.float32)
_FREQS = np.fft.rfftfreq(_FFT, d=1.0 / _SR).astype(np.float32)
_AP_MASKS = [
    (_FREQS >= 80.0) & (_FREQS < 1000.0),
    (_FREQS >= 1000.0) & (_FREQS < 2000.0),
    (_FREQS >= 2000.0) & (_FREQS < 4000.0),
    (_FREQS >= 4000.0) & (_FREQS <= 8000.0),
]


def _analyze_one(task: tuple) -> dict | None:
    uid, split, audio_bytes, gain_lin = task
    try:
        y_raw, sr_in = sf.read(io.BytesIO(audio_bytes), dtype="float64")
        if y_raw.ndim > 1:
            y_raw = y_raw.mean(axis=1)
        y = soxr.resample(y_raw, sr_in, _SR, quality="VHQ") if sr_in != _SR else y_raw.copy()
        if len(y) > 64:
            y = sig.sosfiltfilt(_SOS_HPF50, y)
        y = y * gain_lin
        pk = float(np.max(np.abs(y)))
        if pk > 0.891:
            y = y * (0.891 / pk)
        dur_s = len(y) / float(_SR)
        if dur_s < 1.0 or dur_s > 22.0:
            return None

        metrics = analyze_utterance_v4(y, _SR)

        # Also extract frame-level prosody stats for exact Jenny per-voice whitening
        f0_hz, vuv = extract_f0_vuv_48k(y, _SR)
        n_f = len(f0_hz)
        y32 = y.astype(np.float32)
        frames = np.lib.stride_tricks.sliding_window_view(y32, _WIN)[::_HOP][:n_f]
        spec = np.fft.rfft(frames * _HANN[None, :], n=_FFT, axis=1)
        power = spec.real ** 2 + spec.imag ** 2
        voiced = (f0_hz >= F0_MIN_HZ) & (f0_hz <= F0_MAX_HZ)
        f0_safe = np.where(voiced, f0_hz, 185.0).astype(np.float32)
        phase_comb = np.pi * _FREQS[None, :] / f0_safe[:, None]
        mh, mi = np.cos(phase_comb) ** 2, np.sin(phase_comb) ** 2
        ap = np.ones((n_f, 4), dtype=np.float32)
        for bi, bm in enumerate(_AP_MASKS):
            eh = (power[:, bm] * mh[:, bm]).sum(axis=1)
            ei = (power[:, bm] * mi[:, bm]).sum(axis=1)
            ap[:, bi] = np.where(voiced, np.clip((2.0 * ei) / (eh + ei + 1e-10), 0.0, 1.0), 1.0)
        soft_vuv = np.where(voiced, np.clip(1.0 - 0.85 * ap[:, 0], 0.25, 1.0), 0.0)
        vuv_logit = np.log(np.clip(soft_vuv, 0.02, 0.98) / (1.0 - np.clip(soft_vuv, 0.02, 0.98)))
        ap_logit = np.log(np.clip(ap, 0.02, 0.98) / (1.0 - np.clip(ap, 0.02, 0.98)))
        rms = np.sqrt(np.mean(frames ** 2, axis=1) + 1e-10)
        log_e = np.log(np.maximum(rms, 1e-5))
        log_f0_v = np.log(np.clip(f0_hz[voiced], F0_MIN_HZ, F0_MAX_HZ)) if np.any(voiced) else np.array([], dtype=np.float64)

        return {
            "uid": uid,
            "split": split,
            "dur_s": dur_s,
            "metrics": metrics,
            "log_f0_v": log_f0_v.astype(np.float32),
            "log_e": log_e.astype(np.float32),
            "vuv_logit": vuv_logit.astype(np.float32),
            "ap_logit": ap_logit.astype(np.float32),
        }
    except Exception:
        return None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--jenny-dir", default="/mnt/xbabe3-external/xsr/v2_studio/corpora/jenny")
    ap.add_argument("--out-dir", default="/mnt/xbabe3-external/xsr/v4_studio")
    ap.add_argument("--workers", type=int, default=32)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    shards = sorted(glob.glob(os.path.join(args.jenny_dir, "data", "train-*.parquet")))
    assert shards, f"No Jenny parquet shards in {args.jenny_dir}"

    # Match exact v3 global static gain
    sample_rms = []
    t0 = pq.read_table(shards[0])
    for i in range(min(200, len(t0))):
        au = t0["audio"][i].as_py()
        y, _ = sf.read(io.BytesIO(au["bytes"]), dtype="float64")
        if y.ndim > 1:
            y = y.mean(axis=1)
        r = math.sqrt(float(np.mean(y ** 2)) + 1e-12)
        if r > 1e-4:
            sample_rms.append(r)
    med_rms = float(np.median(sample_rms))
    gain_lin = float(np.clip((10.0 ** (-19.0 / 20.0)) / max(med_rms, 1e-5), 0.5, 4.0))

    tasks = []
    idx = 0
    for sp in shards:
        tbl = pq.read_table(sp, columns=["file_name", "audio"])
        for fn, au in zip(tbl["file_name"].to_pylist(), tbl["audio"].to_pylist()):
            m = re.search(r"(\d+)$", str(fn))
            seq_id = int(m.group(1)) if m else idx
            idx += 1
            if 18000 <= seq_id < 18250:
                tasks.append((f"jenny_{seq_id:05d}", "dev", au["bytes"], gain_lin))
            elif 18500 <= seq_id < 18750:
                tasks.append((f"jenny_{seq_id:05d}", "test", au["bytes"], gain_lin))

    print(f"Calibrating Jenny L0 on {len(tasks)} held-out (dev+test) lossless 48 kHz clips (gain={gain_lin:.3f})...", flush=True)
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for res in ex.map(_analyze_one, tasks, chunksize=4):
            if res is not None:
                rows.append(res)

    print(f"Analyzed {len(rows)}/{len(tasks)} held-out Jenny L0 utterances.", flush=True)
    metric_keys = sorted(rows[0]["metrics"].keys())
    rng = np.random.default_rng(20260401)
    summary: dict[str, Any] = {
        "n_utts": len(rows),
        "global_gain_lin": gain_lin,
        "metrics": {},
    }
    st_tensors: dict[str, torch.Tensor] = {}
    q_grid = np.linspace(0.0, 100.0, 101)

    for k in metric_keys:
        vals = np.asarray([r["metrics"][k] for r in rows], dtype=np.float64)
        vals = vals[np.isfinite(vals)]
        if len(vals) < 10:
            continue
        # Split-half self-distance s_H over 20 random splits
        half = len(vals) // 2
        s_hs = []
        for _ in range(20):
            perm = rng.permutation(len(vals))
            s_hs.append(float(wasserstein_distance(vals[perm[:half]], vals[perm[half : 2 * half]])))
        s_h = max(float(np.median(s_hs)), 1e-6)
        qs = np.percentile(vals, q_grid).astype(np.float32)
        st_tensors[f"q101.{k}"] = torch.from_numpy(qs)
        st_tensors[f"sh.{k}"] = torch.tensor([s_h], dtype=torch.float32)
        summary["metrics"][k] = {
            "n": int(len(vals)),
            "p10": round(float(np.percentile(vals, 10)), 4),
            "p25": round(float(np.percentile(vals, 25)), 4),
            "med": round(float(np.median(vals)), 4),
            "p75": round(float(np.percentile(vals, 75)), 4),
            "p90": round(float(np.percentile(vals, 90)), 4),
            "mean": round(float(np.mean(vals)), 4),
            "sd": round(float(np.std(vals)), 4),
            "s_h": round(s_h, 5),
        }

    # Exact per-voice Jenny prosody whitening stats (fixing the 0.18% F0 gradient starvation bug!)
    all_lf0 = np.concatenate([r["log_f0_v"] for r in rows if len(r["log_f0_v"]) > 0])
    all_le = np.concatenate([r["log_e"] for r in rows])
    all_vuv = np.concatenate([r["vuv_logit"] for r in rows])
    all_ap = np.concatenate([r["ap_logit"] for r in rows], axis=0)

    whitening = {
        "log_f0_mean": float(np.mean(all_lf0)),
        "log_f0_std": float(max(np.std(all_lf0), 0.05)),
        "log_e_mean": float(np.mean(all_le)),
        "log_e_std": float(max(np.std(all_le), 0.25)),
        "vuv_logit_mean": float(np.mean(all_vuv)),
        "vuv_logit_std": float(max(np.std(all_vuv), 0.5)),
        "ap_logit_mean": [float(x) for x in np.mean(all_ap, axis=0)],
        "ap_logit_std": [float(max(x, 0.5)) for x in np.std(all_ap, axis=0)],
    }
    summary["jenny_whitening"] = whitening
    st_tensors["whiten.log_f0"] = torch.tensor([whitening["log_f0_mean"], whitening["log_f0_std"]], dtype=torch.float32)
    st_tensors["whiten.log_e"] = torch.tensor([whitening["log_e_mean"], whitening["log_e_std"]], dtype=torch.float32)
    st_tensors["whiten.vuv_logit"] = torch.tensor([whitening["vuv_logit_mean"], whitening["vuv_logit_std"]], dtype=torch.float32)
    st_tensors["whiten.ap_logit_mean"] = torch.tensor(whitening["ap_logit_mean"], dtype=torch.float32)
    st_tensors["whiten.ap_logit_std"] = torch.tensor(whitening["ap_logit_std"], dtype=torch.float32)

    out_json = out_dir / "jenny_l0_baseline.json"
    out_st = out_dir / "jenny_refbank_v4.safetensors"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    save_file(st_tensors, str(out_st))
    print(f"\nSaved Jenny L0 Baseline -> {out_json}")
    print(f"Saved Jenny RefBank v4  -> {out_st}")
    print("\n=== Jenny L0 Per-Voice Whitening Stats ===")
    print(json.dumps(whitening, indent=2))
    print("\n=== Key Jenny L0 Forensic Anchors (median [p10..p90]) ===")
    for k in [
        "glottal_phase_r", "voiced_crest", "voiced_kurtosis", "cpp_med_db", "cpp_sd_db",
        "hnr_01_1k_db", "hnr_1_25k_db", "hnr_25_4k_db", "hnr_4_8k_db",
        "hf_sync_2_4k", "hf_sync_4_8k", "hf_sync_8_12k", "hf_sync_12_16k", "hf_sync_16_20k",
        "fric_tilt_8_12_vs_4_8_db", "voiced_mid_1_4k_db", "voiced_air_12_16k_db", "voiced_air_16_20k_db",
        "plosive_rise_ms_med", "plosive_preecho_db",
        "pause_grid_coh_240_db", "pause_grid_coh_480_db", "pause_grid_coh_1920_db",
        "unvoiced_harm_leak_db", "pause_floor_dbfs", "pause_floor_sd_db", "breaths_per_min",
        "delta_mel_rms", "syllabic_mod_peak_hz", "lpc_f1_bw_hz", "lpc_f2_bw_hz", "lpc_f3_bw_hz",
        "f0_med_hz", "f0_iqr_st", "f0_p90_p10_st", "falling_ramp_frac", "jitter_pct", "shimmer_db",
        "slew_p999", "slew_spikes_per_min",
    ]:
        if k in summary["metrics"]:
            d = summary["metrics"][k]
            print(f"  {k:28s}: {d['med']:8.3f}  [{d['p10']:7.3f} .. {d['p90']:7.3f}]  (s_H={d['s_h']:.4f})")


if __name__ == "__main__":
    main()
