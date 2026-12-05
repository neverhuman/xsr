#!/usr/bin/env python3
"""Build randomized, loudness-matched pairs from a pinned playback manifest."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pyloudnorm as pyln
import soundfile as sf
from scipy.signal import resample_poly


def load_audio(path: Path, rate: int):
    wav, sr = sf.read(path, dtype="float64")
    if not len(wav) or wav.ndim != 1 or not np.isfinite(wav).all():
        raise ValueError(f"Expected finite mono PCM in {path}")
    divisor = math.gcd(sr, rate)
    return resample_poly(wav, rate // divisor, sr // divisor) if sr != rate else wav


def match_loudness(wavs, rate, target):
    meter = pyln.Meter(rate)
    loudness = [meter.integrated_loudness(np.pad(w, (0, max(0, math.ceil(rate * 0.4) - len(w)))))
                for w in wavs]
    if not all(math.isfinite(value) for value in loudness):
        raise ValueError("Cannot normalize a silent or near-silent rendition")
    # A common headroom adjustment preserves the match when either side peaks.
    normalized = [w * 10 ** ((target - value) / 20) for w, value in zip(wavs, loudness, strict=True)]
    factor = min(1.0, 10 ** (-1 / 20) / max(np.abs(w).max() for w in normalized))
    return [w * factor for w in normalized]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", type=Path, required=True, help="JSON array with prompt_id, voice, suite, v1, v2")
    ap.add_argument("--out-audio", type=Path, required=True)
    ap.add_argument("--key", type=Path, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--rate", type=int, default=48_000)
    ap.add_argument("--lufs", type=float, default=-23.0)
    a = ap.parse_args()
    if a.out_audio.resolve() in a.key.resolve().parents:
        ap.error("keep the presentation key outside the distributed audio directory")
    rows = json.loads(a.manifest.read_text())
    identities = [(r["prompt_id"], r["voice"], r["suite"]) for r in rows]
    if not rows or len(set(identities)) != len(rows):
        ap.error("supply distinct, nonempty pair definitions")
    a.out_audio.mkdir(parents=True)
    rng = np.random.default_rng(a.seed)
    key = []
    for pair_id, index in enumerate(rng.permutation(len(rows)), 1):
        row = rows[index]
        sides = ["A", "B"]
        rng.shuffle(sides)
        paths = [a.manifest.parent / row[version] for version in ("v1", "v2")]
        wavs = match_loudness([load_audio(path, a.rate) for path in paths], a.rate, a.lufs)
        key.append({
            "pair_id": f"{pair_id:04}", "prompt_id": row["prompt_id"], "voice": row["voice"],
            "suite": row["suite"], "v2_side": sides[1],
            "v1_sha256": hashlib.sha256(paths[0].read_bytes()).hexdigest(),
            "v2_sha256": hashlib.sha256(paths[1].read_bytes()).hexdigest(),
        })
        for side, wav in zip(sides, wavs, strict=True):
            sf.write(a.out_audio / f"{pair_id:04}-{side}.wav", wav, a.rate, subtype="PCM_24")
    with a.key.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(key[0]))
        writer.writeheader()
        writer.writerows(key)


if __name__ == "__main__":
    main()
