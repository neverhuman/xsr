#!/usr/bin/env python3
"""6-Rung Attribution Ladder (L0 -> L1 -> L2 -> L3 -> L4 -> L4') + Fail-Closed XSR-HSI v2.

Isolates exact perceptual & acoustic gaps across every stage of the TTS stack:
  L0  : Real Human Studio Audio (ceiling)
  L1  : Vocoder Copy-Synthesis from GT Mel + GT F0/VUV (pure vocoder loss)
  L2  : Acoustic Decoder with GT Durations + GT Prosody (acoustic spectral/flow loss)
  L3  : Acoustic Decoder with GT Durations + Predicted Prosody (prosody loss)
  L4  : Full Free-Running Acoustic + Vocoder from GT Phones (duration + free-run loss)
  L4' : Full Pure-Rust Binary from Raw Text (text frontend + chunking + DSP loss)

Also runs the new Fail-Closed Forensic XSR-HSI v2 diagnostics (50 Hz pause comb, 100 Hz
hop-coherence, unvoiced harmonic leak, falling-ramp fraction, pause CV, plosive rise).
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pyworld as pw
import soundfile as sf
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "python" / "xsr"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from audit_speech_quality import aggregate, analyze_wav
from xsr.hsi_v2 import (
    compute_hnd,
    compute_hsi_v2,
    format_hsi_v2_table,
    measure_50hz_pause_comb,
    measure_100hz_hop_coherence_db,
    measure_falling_ramp_fraction,
    measure_pause_cv,
    measure_plosive_rise_ms_strict,
    measure_unvoiced_harm_leak_db,
)


def analyze_wav_v2_forensics(y: np.ndarray, sr: int) -> dict[str, float]:
    """Run base acoustic microscope + all v3 forensic detectors on one waveform."""
    y64 = np.asarray(y, dtype=np.float64)
    if y64.ndim > 1:
        y64 = y64.mean(axis=1)
    base = analyze_wav(y64, sr)

    # Extract clean 10 ms DIO+StoneMask F0/VUV for contiguous-island v3 detectors
    _f0, t = pw.dio(y64, sr, f0_floor=65.0, f0_ceil=550.0, frame_period=10.0)
    f0 = pw.stonemask(y64, _f0, t, sr)
    vuv = (f0 > 65.0).astype(np.float64)

    base["pause_comb_50hz_ac"] = round(measure_50hz_pause_comb(y64, sr), 4)
    base["hop_coherence_100hz_db"] = round(measure_100hz_hop_coherence_db(y64, sr, vuv), 3)
    base["unvoiced_harm_leak_db"] = round(measure_unvoiced_harm_leak_db(y64, sr, vuv), 2)
    ramp = measure_falling_ramp_fraction(f0, vuv)
    base["falling_ramp_frac"] = round(ramp["falling_ramp_frac"], 4) if math.isfinite(ramp["falling_ramp_frac"]) else float("nan")
    base["f0_slope_st_s_med"] = round(ramp["f0_slope_st_s_med"], 2) if math.isfinite(ramp["f0_slope_st_s_med"]) else float("nan")
    pcv = measure_pause_cv(y64, sr)
    base["pause_cv"] = round(pcv["pause_cv"], 4) if math.isfinite(pcv["pause_cv"]) else float("nan")
    pr = measure_plosive_rise_ms_strict(y64, sr)
    base["plosive_rise_ms_med"] = round(pr, 3) if math.isfinite(pr) else float("nan")
    return base


def summarize_dir(wav_dir: Path, label: str, max_files: int = 40) -> tuple[dict[str, float], list[dict[str, float]]]:
    paths = sorted(list(wav_dir.glob("*.wav")) + list(wav_dir.glob("*.flac")))[:max_files]
    per_utt = []
    for p in paths:
        y, sr = sf.read(p, dtype="float64")
        m = analyze_wav_v2_forensics(y, sr)
        m["uid"] = p.stem
        per_utt.append(m)
    agg = aggregate(per_utt) if per_utt else {}
    # Aggregate v3 forensic keys with robust medians/means ignoring NaN
    for k in (
        "pause_comb_50hz_ac",
        "hop_coherence_100hz_db",
        "unvoiced_harm_leak_db",
        "falling_ramp_frac",
        "f0_slope_st_s_med",
        "pause_cv",
        "plosive_rise_ms_med",
    ):
        vals = [u[k] for u in per_utt if k in u and isinstance(u[k], (int, float)) and math.isfinite(u[k])]
        agg[k] = round(float(np.median(vals)), 4) if vals else float("nan")
    print(
        f"[{label:12s}] n={len(per_utt):2d} | 50Hz_comb={agg.get('pause_comb_50hz_ac'):.3f} "
        f"| 100Hz_coh={agg.get('hop_coherence_100hz_db'):.2f}dB "
        f"| uv_leak={agg.get('unvoiced_harm_leak_db'):.1f}dB "
        f"| fall_ramp={agg.get('falling_ramp_frac'):.3f} "
        f"| pause_cv={agg.get('pause_cv'):.3f} "
        f"| per3-4k={agg.get('periodicity_3_4k', float('nan')):.3f} "
        f"| dMel={agg.get('delta_mel_rms', float('nan')):.3f}"
    )
    return agg, per_utt


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--wav-dir", action="append", default=[], help="LABEL=/path/to/wavs (repeatable)")
    ap.add_argument("--human-label", default="L0_human", help="Label for human reference distribution (HND)")
    ap.add_argument("--max-files", type=int, default=40)
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    results: dict[str, dict] = {}
    per_utt_all: dict[str, list[dict]] = {}
    for spec in args.wav_dir:
        label, path_s = spec.split("=", 1)
        agg, utts = summarize_dir(Path(path_s), label, max_files=args.max_files)
        results[label] = agg
        per_utt_all[label] = utts

    # Compute two-sided Human-Normalised Distance (HND) vs human reference if present
    hnd_keys = [
        "periodicity_1_2k", "periodicity_2_3k", "periodicity_3_4k", "periodicity_4_6k",
        "delta_mel_rms", "f0_iqr_st", "falling_ramp_frac", "hop_coherence_100hz_db",
        "unvoiced_harm_leak_db", "pause_comb_50hz_ac",
    ]
    if args.human_label in per_utt_all:
        h_utts = per_utt_all[args.human_label]
        for label, utts in per_utt_all.items():
            hnds = {}
            for k in hnd_keys:
                sv = [u[k] for u in utts if k in u and isinstance(u[k], (int, float)) and math.isfinite(u[k])]
                hv = [u[k] for u in h_utts if k in u and isinstance(u[k], (int, float)) and math.isfinite(u[k])]
                d = compute_hnd(sv, hv)
                if math.isfinite(d):
                    hnds[k] = round(d, 3)
            results[label]["hnd_breakdown"] = hnds
            results[label]["hnd_mean"] = round(float(np.mean(list(hnds.values()))), 3) if hnds else float("nan")
            rep = compute_hsi_v2(results[label], allow_partial=True)
            results[label]["hsi_v2_partial"] = rep
            print(f"  -> {label} Mean HND = {results[label]['hnd_mean']} | Partial HSI v2 = {rep['hsi_v2']} ({rep['status']})")

    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved attribution ladder report -> {out_p}")


if __name__ == "__main__":
    main()
