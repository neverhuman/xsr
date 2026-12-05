#!/usr/bin/env python3
"""Inventory local LibriTTS-R shards and select a deterministic, deduplicated pilot."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
from collections import Counter, defaultdict, deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf

from xsr.audio_profile import NATIVE_V2


def audit_shard(path: Path) -> dict:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while block := fh.read(1 << 20):
            h.update(block)
    digest = h.hexdigest()
    rows = []
    rejected = Counter()
    window = np.hanning(2048)
    cutoff = round(8000 * len(window) / NATIVE_V2.sample_rate)
    columns = ["utt_id", "speaker_id", "text", "duration_s", "audio_flac"]
    for batch in pq.ParquetFile(path).iter_batches(batch_size=128, columns=columns):
        for row in batch.to_pylist():
            if not row["text"] or not row["text"].strip():
                rejected["empty_text"] += 1
                continue
            try:
                wav, sr = sf.read(io.BytesIO(row["audio_flac"]), dtype="int16")
            except (RuntimeError, TypeError):
                rejected["decode_error"] += 1
                continue
            if sr != NATIVE_V2.sample_rate or wav.ndim != 1 or len(wav) < len(window):
                rejected["geometry"] += 1
                continue
            seconds = len(wav) / sr
            if abs(seconds - (row["duration_s"] or 0.0)) > 0.05:
                rejected["duration_mismatch"] += 1
                continue
            uid = row["utt_id"]
            chapter = "_".join(uid.split("_")[:2])
            starts = np.linspace(0, len(wav) - len(window), 5, dtype=int)
            probes = np.stack([wav[i:i + len(window)] for i in starts])
            spec = np.abs(np.fft.rfft(probes * window, axis=-1)) ** 2
            spec[:, 0] = 0
            high_ratio = float(spec[:, cutoff:].sum() / max(1.0, spec.sum()))
            pcm_digest = hashlib.sha256(wav.astype("<i2", copy=False).tobytes()).hexdigest()
            text_digest = hashlib.sha256(row["text"].encode("utf-8")).hexdigest()
            rows.append((uid, str(row["speaker_id"]), chapter, seconds, high_ratio, pcm_digest, text_digest))
    return {"file": path.name, "sha256": digest, "rejected": dict(rejected), "rows": rows}


def stable_order(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def select_pilot(rows: list, hours: float):
    by_speaker = defaultdict(list)
    for row in rows:
        by_speaker[row[1]].append(row)
    ranked = {spk: sorted(items, key=lambda u: stable_order(u[0])) for spk, items in by_speaker.items()}
    held_speakers = set(sorted(ranked, key=stable_order)[19::20])
    fixed_voice, generalization, training = [], [], {}
    for speaker, items in ranked.items():
        if speaker in held_speakers:
            generalization.extend(row[0] for row in items)
            continue
        chapters = sorted({row[2] for row in items}, key=stable_order)
        hold_chapter = chapters[0] if len(chapters) >= 2 else None
        fixed_voice.extend(row[0] for row in items if row[2] == hold_chapter)
        training[speaker] = deque(row for row in items if row[2] != hold_chapter)

    pilot, seconds = [], 0.0
    queue = deque(training[spk] for spk in sorted(training, key=stable_order))
    while queue and seconds < hours * 3600:
        items = queue.popleft()
        if items:
            uid, _, _, duration, *_ = items.popleft()
            pilot.append(uid)
            seconds += duration
        if items:
            queue.append(items)
    return pilot, fixed_voice, generalization, seconds


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--pilot-hours", type=float, default=20)
    ap.add_argument("--splits", nargs="+", default=["dev.clean", "train.clean.100", "train.clean.360"])
    args = ap.parse_args()
    shards = {split: sorted(args.root.glob(f"{split}-*.parquet")) for split in args.splits}
    if any(not files for files in shards.values()):
        ap.error("each requested split must contain parquet shards")
    args.out.mkdir(parents=True, exist_ok=True)
    seen_pcm, seen_uids = set(), set()
    evaluated_speakers = set()
    training = []
    report = {}
    partial = args.out / "audit.partial.json"
    for split in sorted(shards, key=lambda s: (s.startswith("train."), s)):
        unique = []
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for result in pool.map(audit_shard, shards[split]):
                rows = result.pop("rows")
                result["decoded_hours"] = sum(row[3] for row in rows) / 3600
                result["decoded_utterances"] = len(rows)
                report.setdefault(split, {"shards": []})["shards"].append(result)
                for row in rows:
                    uid, speaker, _, _, _, pcm_digest, _ = row
                    if uid in seen_uids or pcm_digest in seen_pcm:
                        continue
                    seen_uids.add(uid)
                    seen_pcm.add(pcm_digest)
                    if not split.startswith("train."):
                        evaluated_speakers.add(speaker)
                    elif speaker in evaluated_speakers:
                        continue
                    unique.append(row)
        report[split]["unique_utterances"] = len(unique)
        report[split]["unique_hours"] = sum(row[3] for row in unique) / 3600
        report[split]["over_8khz_energy_db_percentiles"] = (
            np.percentile(10 * np.log10(np.maximum([row[4] for row in unique], 1e-12)), [10, 50, 90]).tolist()
            if unique else None
        )
        if split.startswith("train."):
            training.extend(unique)
        partial.write_text(json.dumps(report, indent=2) + "\n")
        print(f"{split}: {len(unique)} unique, {report[split]['unique_hours']:.2f} h", flush=True)
    pilot, fixed, general, seconds = select_pilot(training, args.pilot_hours)
    for name, ids in (("pilot", pilot), ("fixed_voice_holdout", fixed), ("speaker_holdout", general)):
        (args.out / f"{name}.txt").write_text("".join(f"{uid}\n" for uid in sorted(ids)))
    report["pilot"] = {"utterances": len(pilot), "hours": seconds / 3600}
    partial.write_text(json.dumps(report, indent=2) + "\n")
    partial.replace(args.out / "audit.json")


if __name__ == "__main__":
    main()
