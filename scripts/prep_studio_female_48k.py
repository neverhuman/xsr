#!/usr/bin/env python3
"""Prepare Single-Female 48 kHz Studio Corpus (Hi-Fi TTS spk=92 Cori Samuel + optional Jenny extra).

Outputs to `--out-dir` (default: `/mnt/xbabe3-external/xsr/v2_studio/cache/spk92_48k`):
  - `wav48/<split>/<uid>.flac`   : Clean 48 kHz mono FLAC (50 Hz zero-phase HPF, static -18 LUFS gain,
                                   natural breaths & internal pauses preserved, outer silence <= 120 ms)
  - `feat/<split>/<uid>.npz`     : Exact 100.0 Hz (`hop=480, win=1920, fft=2048`) 128-bin HTK log-mel,
                                   DIO+StoneMask log_f0_norm, vuv, log_e_norm (float16)
  - `mfa_stage/<uid>.{wav,lab}`  : 16 kHz mono WAV + clean normalized transcript for MFA 3.4.5 alignment
  - `manifest_{train,dev,test}.jsonl` : Exact metadata + paths + durations
  - `cmvn_48k.json`              : Train-only 128-bin mean & istd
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
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pyworld as pw
import scipy.signal as sig
import soundfile as sf
import soxr
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "python" / "xsr"))

from xsr.audio_profile import V2_48K
from xsr.features import (
    F0_MAX_HZ,
    F0_MIN_HZ,
    LOG_ENERGY_MEAN,
    LOG_ENERGY_STD,
    LOG_F0_MEAN,
    LOG_F0_STD,
    LOG_FLOOR,
    mel_filterbank,
)

# Precomputed module-level constants for fast worker processes
_SR = V2_48K.sample_rate  # 48_000
_HOP = V2_48K.hop_samples  # 480 (exact 10.0 ms)
_WIN = V2_48K.analysis_window  # 1920
_FFT = V2_48K.fft_size  # 2048
_NMELS = V2_48K.n_mels  # 128
_SOS_HPF50 = sig.butter(4, 50.0 / (_SR / 2.0), btype="high", output="sos")
_HANN_WIN = torch.hann_window(_WIN, periodic=True, dtype=torch.float32).numpy()
_FBANK = mel_filterbank(n_mels=_NMELS, n_fft=_FFT, sr=_SR, fmin=20.0, fmax=_SR / 2.0).numpy()

# Static speaker gain for Hi-Fi TTS spk=92 (median -22.5 LUFS -> -18.0 LUFS, preserves dynamics!)
_GAIN_DB_SPK92 = 4.5
_GAIN_LIN_SPK92 = 10.0 ** (_GAIN_DB_SPK92 / 20.0)


def _trim_outer_silence(y: np.ndarray, sr: int, max_pad_ms: int = 120) -> np.ndarray:
    """Trim ONLY dead outer silence beyond `max_pad_ms`, keeping natural breaths & internal pauses."""
    w = int(0.010 * sr)
    n = len(y)
    if n < 4 * w:
        return y
    n_f = n // w
    rms = np.sqrt(np.mean(y[: n_f * w].reshape(n_f, w) ** 2, axis=1) + 1e-12)
    ref = float(np.percentile(rms, 90))
    thr = max(ref * 0.015, 1e-4)  # ~ -36 dB below speech level (preserves breaths!)
    active = np.flatnonzero(rms >= thr)
    if active.size == 0:
        return y
    pad_f = max_pad_ms // 10
    s0 = max(0, (int(active[0]) - pad_f) * w)
    s1 = min(n, (int(active[-1]) + 1 + pad_f) * w)
    return y[s0:s1]


def _clean_mfa_text(text: str) -> str:
    """Clean ASCII words for MFA .lab while keeping apostrophes inside contractions."""
    s = text.replace("\u2019", "'").replace("\u2018", "'").replace("-", " ")
    s = re.sub(r"[^A-Za-z'\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip().upper()
    return s


def _process_one(task: tuple) -> dict | None:
    uid, split, text_norm, audio_bytes, out_root, gain_lin, stage_mfa = task
    try:
        y_raw, sr_in = sf.read(io.BytesIO(audio_bytes), dtype="float64")
        if y_raw.ndim > 1:
            y_raw = y_raw.mean(axis=1)
        if sr_in != _SR:
            y = soxr.resample(y_raw, sr_in, _SR, quality="VHQ")
        else:
            y = y_raw.copy()

        # Zero-phase 50 Hz 4th-order Butterworth HPF -> kills studio rumble (< -75 dBFS < 30 Hz)
        if len(y) > 64:
            y = sig.sosfiltfilt(_SOS_HPF50, y)

        # Trim ONLY excess outer silence > 120 ms
        y = _trim_outer_silence(y, _SR, max_pad_ms=120)

        dur_s = len(y) / float(_SR)
        if dur_s < 0.75 or dur_s > 16.0:
            return None

        # Static global speaker loudness gain (never per-utterance AGC!) with soft peak guard at -1 dBFS
        y = y * gain_lin
        pk = float(np.max(np.abs(y)))
        if pk > 0.891:  # -1.0 dBFS ceiling
            y = y * (0.891 / pk)

        # Ensure exact frame coverage: align to at least 4 frames (1 pack = 40 ms)
        n_frames = 1 + (len(y) - _WIN) // _HOP
        if n_frames < 12:
            return None
        # Trim to exact sample length covered by n_frames (cleanly matches LogMel & iSTFT)
        n_samp = _WIN + (n_frames - 1) * _HOP
        y = y[:n_samp]

        # Extract exact 128-bin HTK Log-Mel (20 Hz - 24 kHz, 100.0 Hz)
        y32 = y.astype(np.float32)
        stride = y32.strides[0]
        frames = np.lib.stride_tricks.as_strided(
            y32, shape=(n_frames, _WIN), strides=(_HOP * stride, stride)
        )
        frames_dc = frames - frames.mean(axis=1, keepdims=True)
        spec_pow = np.abs(np.fft.rfft(frames_dc * _HANN_WIN[None, :], n=_FFT, axis=1)) ** 2
        mel = np.log(spec_pow @ _FBANK + LOG_FLOOR).astype(np.float32)  # (T, 128)

        # Log-energy on exact causal analysis windows
        rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-10)
        log_e_norm = ((np.log(rms + 1e-5) - LOG_ENERGY_MEAN) / LOG_ENERGY_STD).astype(np.float32)

        # Exact 10.0 ms DIO + StoneMask F0 on 48 kHz waveform (octave-stable female range 75-550 Hz)
        f0, t_pw = pw.dio(y, _SR, f0_floor=75.0, f0_ceil=550.0, frame_period=10.0)
        f0 = pw.stonemask(y, f0, t_pw, _SR)
        if len(f0) >= n_frames:
            f0 = f0[:n_frames]
        else:
            f0 = np.pad(f0, (0, n_frames - len(f0)), mode="edge")

        vuv = (f0 > 0.0).astype(np.float32)
        v_idx = np.flatnonzero(f0 > 0.0)
        if v_idx.size >= 2:
            vf = np.log(np.clip(f0[v_idx], F0_MIN_HZ, F0_MAX_HZ)).astype(np.float32)
            log_f0 = np.interp(np.arange(n_frames, dtype=np.float32), v_idx, vf).astype(np.float32)
        elif v_idx.size == 1:
            log_f0 = np.full(n_frames, math.log(float(np.clip(f0[v_idx[0]], F0_MIN_HZ, F0_MAX_HZ))), dtype=np.float32)
        else:
            return None  # drop purely unvoiced/noise clip
        log_f0_norm = ((log_f0 - LOG_F0_MEAN) / LOG_F0_STD).astype(np.float32)

        # Save 48 kHz clean FLAC & feature .npz
        out_p = Path(out_root)
        flac_rel = f"wav48/{split}/{uid}.flac"
        feat_rel = f"feat/{split}/{uid}.npz"
        sf.write(out_p / flac_rel, y32, _SR, subtype="PCM_16", format="FLAC")
        np.savez(
            out_p / feat_rel,
            mel=mel.astype(np.float16),
            log_f0=log_f0_norm.astype(np.float16),
            vuv=vuv.astype(np.float16),
            log_e=log_e_norm.astype(np.float16),
        )

        # Stage 16 kHz WAV + .lab for MFA 3.4.5 alignment (only for primary speaker splits)
        if stage_mfa:
            mfa_lab = _clean_mfa_text(text_norm)
            if mfa_lab:
                y16 = soxr.resample(y, _SR, 16_000, quality="HQ").astype(np.float32)
                sf.write(out_p / "mfa_stage" / f"{uid}.wav", y16, 16_000, subtype="PCM_16")
                (out_p / "mfa_stage" / f"{uid}.lab").write_text(mfa_lab + "\n", encoding="utf-8")

        return {
            "uid": uid,
            "split": split,
            "speaker": 0,
            "text": text_norm,
            "duration_s": round(n_samp / float(_SR), 4),
            "n_samples": int(n_samp),
            "n_frames": int(n_frames),
            "flac": flac_rel,
            "feat": feat_rel,
            "mel_sum": mel.astype(np.float64).sum(axis=0).tolist(),
            "mel_sq": (mel.astype(np.float64) ** 2).sum(axis=0).tolist(),
        }
    except Exception:
        return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hifi-dir", default="/mnt/xbabe3-external/xsr/v2_studio/corpora/hifi_tts/data")
    ap.add_argument("--speaker", default="92")
    ap.add_argument("--out-dir", default="/mnt/xbabe3-external/xsr/v2_studio/cache/spk92_48k")
    ap.add_argument("--workers", type=int, default=48)
    ap.add_argument("--use-procs", action="store_true", help="Use ProcessPoolExecutor (blazing fast on ext4 + free /dev/shm)")
    ap.add_argument("--stage-mfa", action="store_true", default=True)
    args = ap.parse_args()

    out_root = Path(args.out_dir)
    for split in ("train", "dev", "test"):
        (out_root / "wav48" / split).mkdir(parents=True, exist_ok=True)
        (out_root / "feat" / split).mkdir(parents=True, exist_ok=True)
    if args.stage_mfa:
        (out_root / "mfa_stage").mkdir(parents=True, exist_ok=True)

    split_map = {
        "train": sorted(glob.glob(os.path.join(args.hifi_dir, "train.clean*.parquet"))),
        "dev": sorted(glob.glob(os.path.join(args.hifi_dir, "dev.clean*.parquet"))),
        "test": sorted(glob.glob(os.path.join(args.hifi_dir, "test.clean*.parquet"))),
    }

    cmvn_sum = np.zeros(_NMELS, dtype=np.float64)
    cmvn_sq = np.zeros(_NMELS, dtype=np.float64)
    cmvn_frames = 0

    for split, files in split_map.items():
        print(f"=== Preparing split={split} ({len(files)} parquet shards) ===", flush=True)
        manifest_rows = []
        total_seen = 0
        exec_cls = ProcessPoolExecutor if args.use_procs else ThreadPoolExecutor
        with exec_cls(max_workers=args.workers) as pool:
            for shard_idx, pf in enumerate(files):
                spk_col = pq.read_table(pf, columns=["speaker"])["speaker"].to_pylist()
                if str(args.speaker) not in {str(x) for x in spk_col}:
                    continue
                print(f"  [{split}] reading matching shard {shard_idx+1}/{len(files)}: {os.path.basename(pf)}", flush=True)
                tbl = pq.read_table(pf, columns=["speaker", "file", "text_normalized", "text", "audio"])
                tasks = []
                spks = tbl["speaker"].to_pylist()
                fns = tbl["file"].to_pylist()
                tns = tbl["text_normalized"].to_pylist()
                txs = tbl["text"].to_pylist()
                auds = tbl["audio"].to_pylist()
                for idx, s in enumerate(spks):
                    if str(s) != str(args.speaker):
                        continue
                    total_seen += 1
                    txt = (tns[idx] or txs[idx] or "").strip()
                    if not txt:
                        continue
                    aud = auds[idx]
                    ab = aud["bytes"] if isinstance(aud, dict) else aud
                    stem = Path(fns[idx]).stem
                    uid = f"spk{args.speaker}_{split}_{stem}"
                    tasks.append((uid, split, txt, ab, str(out_root), _GAIN_LIN_SPK92, args.stage_mfa))

                if not tasks:
                    continue
                for res in pool.map(_process_one, tasks):
                    if res is None:
                        continue
                    if split == "train":
                        cmvn_sum += np.array(res.pop("mel_sum"), dtype=np.float64)
                        cmvn_sq += np.array(res.pop("mel_sq"), dtype=np.float64)
                        cmvn_frames += res["n_frames"]
                    else:
                        res.pop("mel_sum", None)
                        res.pop("mel_sq", None)
                    manifest_rows.append(res)
                hrs = sum(r["duration_s"] for r in manifest_rows) / 3600.0
                print(
                    f"  [{split}] shard {shard_idx+1}/{len(files)} | kept {len(manifest_rows)}/{total_seen} utts ({hrs:.2f} h)",
                    flush=True,
                )

        mpath = out_root / f"manifest_{split}.jsonl"
        with open(mpath, "w", encoding="utf-8") as f:
            for row in manifest_rows:
                f.write(json.dumps(row) + "\n")
        hrs = sum(r["duration_s"] for r in manifest_rows) / 3600.0
        print(f"Wrote {mpath}: {len(manifest_rows)} utts, {hrs:.2f} hours", flush=True)

    mean = cmvn_sum / max(cmvn_frames, 1)
    var = np.maximum(cmvn_sq / max(cmvn_frames, 1) - mean * mean, 1e-6)
    istd = 1.0 / np.sqrt(var)
    cmvn_path = out_root / "cmvn_48k.json"
    with open(cmvn_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "profile": "v2_48k",
                "sample_rate": _SR,
                "hop_samples": _HOP,
                "n_mels": _NMELS,
                "n_frames": int(cmvn_frames),
                "mean": mean.astype(float).tolist(),
                "istd": istd.astype(float).tolist(),
            },
            f,
            indent=2,
        )
    print(f"Wrote {cmvn_path} (total train frames={cmvn_frames:,})", flush=True)


if __name__ == "__main__":
    main()
