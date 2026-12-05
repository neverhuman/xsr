#!/usr/bin/env python3
"""Compute exact 100-bin 24 kHz GlobalCMVN & speaker inventory across LibriTTS-R Parquet shards.

Runs across 64-96 CPU workers with zero GPU contention (uses pure NumPy/SciPy, no PyTorch needed!).
"""
from __future__ import annotations

import argparse
import glob
import io
import json
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf

from xsr.audio_profile import NATIVE_V2

SR = NATIVE_V2.sample_rate
N_FFT = NATIVE_V2.fft_size
WIN = NATIVE_V2.analysis_window
HOP = NATIVE_V2.hop_samples
N_MELS = NATIVE_V2.n_mels
FMIN = 0.0
FMAX = SR / 2
LOG_FLOOR = 1e-6


def _mel_fb_np() -> np.ndarray:
    freqs = np.linspace(0.0, SR / 2.0, N_FFT // 2 + 1, dtype=np.float64)
    mel = 1127.0 * np.log1p(freqs / 700.0)
    edges = np.linspace(
        1127.0 * math.log1p(FMIN / 700.0),
        1127.0 * math.log1p(FMAX / 700.0),
        N_MELS + 2,
        dtype=np.float64,
    )
    lo, mid, hi = edges[:-2], edges[1:-1], edges[2:]
    up = (mel[:, None] - lo[None, :]) / (mid - lo)[None, :]
    down = (hi[None, :] - mel[:, None]) / (hi - mid)[None, :]
    return np.clip(np.minimum(up, down), 0.0, None).astype(np.float32)


_FB = _mel_fb_np()
_WIN = np.hanning(WIN + 1)[:-1].astype(np.float32)  # exact periodic Hann!


def _shard_stats(shard_path: str) -> tuple[np.ndarray, np.ndarray, int, dict[str, int]]:
    tbl = pq.read_table(shard_path, columns=["speaker_id", "audio_flac"])
    spks = tbl.column("speaker_id").to_pylist()
    auds = tbl.column("audio_flac").to_pylist()
    sum1 = np.zeros(N_MELS, dtype=np.float64)
    sum2 = np.zeros(N_MELS, dtype=np.float64)
    n_frames = 0
    spk_counts: dict[str, int] = {}
    for spk, raw in zip(spks, auds, strict=True):
        spk_counts[str(spk)] = spk_counts.get(str(spk), 0) + 1
        wav, sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=False)
        if sr != SR or len(wav) < WIN:
            continue
        nf = 1 + (len(wav) - WIN) // HOP
        stride = wav.strides[0]
        frames = np.lib.stride_tricks.as_strided(wav, shape=(nf, WIN), strides=(HOP * stride, stride)).copy()
        frames -= frames.mean(axis=1, keepdims=True)
        frames *= _WIN
        spec = np.abs(np.fft.rfft(frames, n=N_FFT, axis=1)) ** 2
        lm = np.log(spec @ _FB + LOG_FLOOR).astype(np.float64)
        sum1 += lm.sum(axis=0)
        sum2 += (lm * lm).sum(axis=0)
        n_frames += nf
    return sum1, sum2, n_frames, spk_counts


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--parquet-root", required=True)
    ap.add_argument("--splits", nargs="+", default=["train.clean.100", "train.clean.360"])
    ap.add_argument("--out-npz", required=True)
    ap.add_argument("--out-speakers", required=True)
    ap.add_argument("--workers", type=int, default=min(64, os.cpu_count() or 8))
    a = ap.parse_args()

    if any(not split.startswith("train.") for split in a.splits):
        ap.error("compute CMVN from training splits")
    shards = []
    for sp in a.splits:
        shards.extend(sorted(glob.glob(os.path.join(a.parquet_root, f"{sp}-*.parquet"))))
    if not shards:
        raise FileNotFoundError(f"No shards found under {a.parquet_root} for {a.splits}")
    t0 = time.time()
    print(f"[cmvn24k] Processing {len(shards)} shards across {a.workers} workers...", flush=True)
    tot1 = np.zeros(N_MELS, dtype=np.float64)
    tot2 = np.zeros(N_MELS, dtype=np.float64)
    tot_n = 0
    spk_counts: dict[str, int] = {}
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for s1, s2, nf, sc in ex.map(_shard_stats, shards):
            tot1 += s1
            tot2 += s2
            tot_n += nf
            for k, v in sc.items():
                spk_counts[k] = spk_counts.get(k, 0) + v

    mean = (tot1 / max(1, tot_n)).astype(np.float32)
    var = np.maximum(tot2 / max(1, tot_n) - mean.astype(np.float64) ** 2, 1e-6)
    istd = (1.0 / np.sqrt(var)).astype(np.float32)
    os.makedirs(os.path.dirname(os.path.abspath(a.out_npz)), exist_ok=True)
    np.savez(a.out_npz, mean=mean, istd=istd, n_frames=np.int64(tot_n), sample_rate=np.int32(SR))

    ranked = sorted(spk_counts.items(), key=lambda kv: (-kv[1], kv[0]))
    spk_map = {k: i for i, (k, _) in enumerate(ranked)}
    with open(a.out_speakers, "w", encoding="utf-8") as fh:
        json.dump(
            {
                "n_speakers": len(spk_map),
                "n_frames": tot_n,
                "hours": round(tot_n * HOP / (SR * 3600.0), 3),
                "top10_speakers": ranked[:10],
                "speaker_to_id": spk_map,
            },
            fh,
            indent=2,
        )
    print(
        f"[cmvn24k] Done in {time.time()-t0:.1f}s: frames={tot_n} ({tot_n*HOP/(SR*3600):.2f} hrs), "
        f"speakers={len(spk_map)}, mean_range=[{mean.min():.2f}, {mean.max():.2f}] -> {a.out_npz}",
        flush=True,
    )


if __name__ == "__main__":
    main()
