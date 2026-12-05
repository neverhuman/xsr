#!/usr/bin/env python3
"""Materialize the frozen 20-hour training selection at the release audio rate."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import scipy
import soundfile as sf
import torch
from scipy.signal import resample_poly

from xsr.audio_profile import LEGACY
from xsr.data import acoustic_rows
from xsr.export import sha256_file
from xsr.features import make_logmel, pcm_to_float


def convert(job):
    source, output, alignment_dir, records = job
    logmel = make_logmel(LEGACY)
    sum_mel = np.zeros(LEGACY.n_mels, dtype=np.float64)
    sum_sq = sum_mel.copy()
    frames = 0
    rows, hashes = [], {}
    for uid, text, speaker, raw in acoustic_rows(str(source)):
        if uid not in records:
            continue
        original = records[uid]
        pcm, sr = sf.read(io.BytesIO(raw), dtype="int16")
        digest = hashlib.sha256(pcm.astype("<i2").tobytes()).hexdigest()
        if sr != 24000 or (text, speaker, digest) != (
            original["transcript"], original["speaker"], original["pcm16le_sha256"],
        ):
            raise ValueError(f"Pilot clip changed: {uid}")
        pcm = np.rint(resample_poly(pcm.astype(np.float64), 2, 3)).clip(-32768, 32767).astype("<i2")
        hashes[uid] = hashlib.sha256(pcm.tobytes()).hexdigest()
        mel = logmel(pcm_to_float(pcm)).numpy().astype(np.float64)
        frames += len(mel)
        sum_mel += mel.sum(axis=0)
        sum_sq += np.square(mel).sum(axis=0)
        encoded = io.BytesIO()
        sf.write(encoded, pcm, LEGACY.sample_rate, format="FLAC", subtype="PCM_16")
        rows.append({"utt_id": uid, "text": text, "speaker_id": speaker,
                     "duration_s": len(pcm) / LEGACY.sample_rate, "audio_flac": encoded.getvalue()})
        if alignment_dir:
            base = alignment_dir / str(speaker) / uid
            base.parent.mkdir(parents=True, exist_ok=True)
            sf.write(base.with_suffix(".wav"), pcm, LEGACY.sample_rate, subtype="PCM_16")
            base.with_suffix(".lab").write_text(text + "\n")
    if hashes.keys() != records.keys() or len(rows) != len(records):
        raise ValueError(f"Pilot selection not covered by {source}")
    pq.write_table(pa.Table.from_pylist(rows), output)
    return hashes, frames, sum_mel, sum_sq


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--inventory", type=Path, required=True)
    ap.add_argument("--speakers", type=Path, required=True, help="Speaker mapping for the exact seed checkpoint")
    ap.add_argument("--lexicon", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--stage-mfa", action="store_true")
    a = ap.parse_args()
    manifest = json.loads(a.inventory.read_text())
    train = [row for row in manifest["records"] if row["split"] == "train"]
    if manifest["schema"] != "xsr.librittsr-pilot/v1" or not train:
        ap.error("expected a frozen LibriTTS-R pilot inventory")
    mapping = json.loads(a.speakers.read_text())["id_to_idx"]
    missing = sorted({str(r["speaker"]) for r in train} - mapping.keys())
    if missing:
        ap.error(f"seed speaker mapping lacks {len(missing)} pilot speakers: {', '.join(missing[:12])}")
    a.out.mkdir(parents=True)
    cache, corpus = (a.out / "cache"), (a.out / "parquet")
    cache.mkdir()
    corpus.mkdir()
    shutil.copyfile(a.lexicon, cache / "lexicon.tsv")
    shutil.copyfile(a.speakers, cache / "speakers.json")
    uids = a.out / "train-uids.txt"
    uids.write_text("".join(f"{r['uid']}\n" for r in sorted(train, key=lambda r: r["uid"])))
    by_shard = {}
    for row in train:
        by_shard.setdefault(row["shard"], {})[row["uid"]] = row
    jobs = [
        (a.root / name, corpus / name, a.out / "mfa-corpus" if a.stage_mfa else None, rows)
        for name, rows in sorted(by_shard.items())
    ]
    torch.set_num_threads(1)
    pcm_hashes = {}
    frames = 0
    sum_mel = np.zeros(LEGACY.n_mels, dtype=np.float64)
    sum_sq = sum_mel.copy()
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for hashes, n, sums, squares in pool.map(convert, jobs):
            pcm_hashes.update(hashes)
            frames += n
            sum_mel += sums
            sum_sq += squares
    mean = sum_mel / frames
    istd = np.maximum(sum_sq / frames - np.square(mean), 1e-8) ** -0.5
    cmvn = cache / "global_cmvn.npz"
    np.savez(cmvn, mean=mean.astype(np.float32), istd=istd.astype(np.float32), frames=np.int64(frames))
    receipt = {
        "inventory_sha256": sha256_file(a.inventory), "sample_rate": LEGACY.sample_rate,
        "resampler": f"scipy {scipy.__version__} resample_poly 2/3",
        "train_uids_sha256": sha256_file(uids), "cmvn_sha256": sha256_file(cmvn),
        "pcm16le_sha256": pcm_hashes,
        "shards_sha256": {path.name: sha256_file(path) for path in sorted(corpus.glob("*.parquet"))},
        "speakers_sha256": sha256_file(cache / "speakers.json"),
        "lexicon_sha256": sha256_file(cache / "lexicon.tsv"),
    }
    (a.out / "conversion.json").write_text(json.dumps(receipt, sort_keys=True, indent=2) + "\n")


if __name__ == "__main__":
    main()
