#!/usr/bin/env python3
"""Prepare a stratified native panel and compare JSR boundaries with MFA JSON."""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import sqlite3
from collections import defaultdict, deque
from contextlib import closing
from itertools import groupby
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf

from xsr.audio_profile import NATIVE_V2
from xsr.g2p import ID_TO_SYM, MFA_PHONES, PHONE_OFFSET


def stage_panel(root: Path, out: Path, count: int):
    shards = sorted(root.glob("dev.clean-*.parquet"))
    strata = defaultdict(list)
    for shard in shards:
        summary = pq.read_table(shard, columns=["utt_id", "speaker_id", "duration_s"])
        for uid, speaker, seconds in zip(*[summary[name].to_pylist() for name in summary.column_names], strict=True):
            if 1.5 <= seconds <= 15:
                bucket = int(np.searchsorted([3, 6, 9], seconds))
                strata[str(speaker), bucket].append((uid, shard, str(speaker), seconds))
    order = lambda value: hashlib.sha256(repr(value).encode()).digest()
    queues = deque(deque(sorted(strata[key], key=lambda r: order(r[0]))) for key in sorted(strata, key=order))
    selected = {}
    while queues and len(selected) < count:
        component = queues.popleft()
        uid, shard, speaker, seconds = component.popleft()
        selected[uid] = (shard, speaker, seconds)
        if component:
            queues.append(component)
    if len(selected) != count:
        raise ValueError(f"Only {len(selected)} eligible clips for a {count}-clip panel")
    out.mkdir(parents=True)
    rows = []
    for shard in sorted({row[0] for row in selected.values()}):
        for batch in pq.ParquetFile(shard).iter_batches(
            columns=["utt_id", "text", "audio_flac"], batch_size=128,
        ):
            for row in batch.to_pylist():
                uid = row["utt_id"]
                if uid not in selected:
                    continue
                _, speaker, seconds = selected[uid]
                base = out / "audio" / speaker / uid
                base.parent.mkdir(parents=True, exist_ok=True)
                pcm, sr = sf.read(io.BytesIO(row["audio_flac"]), dtype="int16")
                if sr != NATIVE_V2.sample_rate or pcm.ndim != 1:
                    raise ValueError(f"Bad native clip: {uid}")
                wav = base.with_suffix(".wav")
                sf.write(wav, pcm, sr, subtype="PCM_16")
                transcript = " ".join(row["text"].split())
                base.with_suffix(".lab").write_text(transcript + "\n")
                rows.append({
                    "uid": uid, "speaker": speaker, "duration_s": seconds, "text": transcript,
                    "path": str(wav.relative_to(out)), "sha256": hashlib.sha256(wav.read_bytes()).hexdigest(),
                })
    rows.sort(key=lambda row: row["uid"])
    (out / "panel.json").write_text(json.dumps(rows, indent=2) + "\n")
    with (out / "jsr.tsv").open("w") as stream:
        for row in rows:
            stream.write(f'{row["uid"]}\t{out / row["path"]}\t{NATIVE_V2.sample_rate}\t\t{row["text"]}\n')


def parse_mfa(path: Path):
    tiers = json.loads(path.read_text())["tiers"]
    def entries(name):
        names = [key for key in tiers if key == name or key.endswith(f" - {name}")]
        if len(names) != 1:
            raise ValueError(f"{path} has {len(names)} {name} tiers")
        return tiers[names[0]]["entries"]

    words = [(s, e) for s, e, w in entries("words") if w and w not in ("sil", "sp")]
    result = []
    for s, e, label in entries("phones"):
        if label.lower() in ("sil", "sp", ""):
            continue
        mid = (s + e) / 2
        word = next((i for i, (lo, hi) in enumerate(words) if lo <= mid <= hi), -1)
        result.append((label.upper() if label.lower() != "spn" else "spn", s, e, word))
    return result


def compare(panel, jsr_path, mfa_root, out, reference_name):
    with jsr_path.open() as f:
        jsr = {row["utt_id"]: row for row in csv.DictReader(f, delimiter="\t")}
    mfa_files = {file.stem: file for file in mfa_root.rglob("*.json") if file.stem in panel}
    results = []
    errors = []
    frame_seconds = 1 / NATIVE_V2.frame_rate
    for uid, metadata in panel.items():
        record = {"uid": uid, "speaker": metadata["speaker"], "audio": metadata["path"]}
        results.append(record)
        if uid not in jsr or uid not in mfa_files:
            record["status"] = "missing_jsr" if uid not in jsr else "missing_independent"
            continue
        row = jsr[uid]
        ids = [int(value) for value in row["phone_ids_csv"].split(",")]
        durs = [int(value) for value in row["durs_csv"].split(",")]
        stops = np.cumsum([0] + durs) * frame_seconds
        candidate = [(ID_TO_SYM[p], stops[i], stops[i + 1]) for i, p in enumerate(ids)
                     if PHONE_OFFSET <= p < PHONE_OFFSET + len(MFA_PHONES)]
        reference = parse_mfa(mfa_files[uid])
        normalized = lambda phones: [p[0].rstrip("012") for p in phones]
        if not candidate or normalized(candidate) != normalized(reference):
            record.update(status="phone_sequence_mismatch", jsr=normalized(candidate), reference=normalized(reference))
            continue
        predicted = np.array([p[1:3] for p in candidate])
        actual = np.array([p[1:3] for p in reference])
        deltas = np.abs(predicted - actual) / frame_seconds
        errors.extend(deltas.ravel())
        phone, edge = np.unravel_index(deltas.argmax(), deltas.shape)
        median, p95 = np.percentile(deltas, [50, 95]).tolist()
        record.update(
            status="measured", median_frames=median, p95_frames=p95,
            max_frames=float(deltas[phone, edge]), phone=candidate[phone][0],
            boundary=("start", "end")[edge], jsr_s=float(predicted[phone, edge]),
            reference_s=float(actual[phone, edge]),
        )
    measured = [row for row in results if row["status"] == "measured"]
    median, p95 = np.percentile(errors, [50, 95]).tolist() if errors else (None, None)
    passed = len(panel) == 200 and len(mfa_files) == len(panel) and bool(errors) and median <= 1 and p95 <= 3
    fallback = {
        row["uid"] for row in results
        if not passed or row["status"] != "measured" or row["median_frames"] > 1 or row["p95_frames"] > 3
    }
    report = {
        "reference_aligner": reference_name,
        "clips": len(panel), "comparable_clips": len(measured), "boundaries": len(errors),
        "frame_ms": 1000 * frame_seconds, "median_frames": median, "p95_frames": p95,
        "numeric_gate_passed": passed, "manual_review_pending": bool(measured),
        "largest_disagreements": sorted(measured, key=lambda row: -row["max_frames"])[:20],
        "use_independent": sorted(fallback & mfa_files.keys()),
        "needs_independent_alignment": sorted(fallback - mfa_files.keys()), "results": results,
    }
    out.write_text(json.dumps(report, indent=2) + "\n")


def mfa_db_records(path: Path):
    """Read the completed alignment workflow when MFA's export was interrupted."""
    with closing(sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)) as db:
        if not db.execute(
            "SELECT 1 FROM corpus_workflow WHERE workflow_type = 'alignment' AND alignments_collected = 1"
        ).fetchone():
            raise ValueError(f"Missing collected MFA alignments: {path}")
        rows = db.execute("""
            WITH spoken_words AS (
                SELECT wi.id, ROW_NUMBER() OVER (PARTITION BY wi.utterance_id ORDER BY wi.begin, wi.id) - 1 AS idx
                FROM word_interval wi JOIN word w ON w.id = wi.word_id
                WHERE w.word_type != 'silence'
            )
            SELECT f.name, p.phone, i.begin, i.end, COALESCE(w.idx, -1)
            FROM phone_interval i
            JOIN phone p ON p.id = i.phone_id
            JOIN utterance u ON u.id = i.utterance_id
            JOIN file f ON f.id = u.file_id
            LEFT JOIN spoken_words w ON w.id = i.word_interval_id
            WHERE p.phone_type != 'silence'
            ORDER BY f.name, i.begin, i.id
            """)
        for uid, intervals in groupby(rows, key=lambda row: row[0]):
            yield uid, [row[1:] for row in intervals]


def export_mfa(records, out):
    phone_index = {label: i for i, label in enumerate(MFA_PHONES)}
    uids, offsets = [], [0]
    ids, starts, stops, word_ids = [], [], [], []
    for uid, phones in records:
        if not phones or any(label not in phone_index for label, *_ in phones):
            continue
        uids.append(uid.encode("ascii"))
        for phone, start, stop, word in phones:
            ids.append(phone_index[phone])
            starts.append(round(1000 * start))
            stops.append(round(1000 * stop))
            word_ids.append(word)
        offsets.append(len(ids))
    if len(set(uids)) != len(uids) or not uids:
        raise ValueError("No distinct XSR-compatible MFA records")
    np.savez_compressed(
        out, uids=np.array(uids), phone_inventory=np.array(MFA_PHONES),
        phone_offsets=np.array(offsets, dtype=np.int64), phone_id=np.array(ids, dtype=np.uint8),
        phone_start_ms=np.array(starts, dtype=np.int32), phone_end_ms=np.array(stops, dtype=np.int32),
        phone_word=np.array(word_ids, dtype=np.int32),
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="command", required=True)
    stage = sub.add_parser("stage")
    stage.add_argument("--root", required=True, type=Path)
    stage.add_argument("--out", required=True, type=Path)
    stage.add_argument("--count", type=int, default=200)
    score = sub.add_parser("compare")
    score.add_argument("--panel", required=True, type=Path)
    score.add_argument("--jsr", required=True, type=Path)
    score.add_argument("--reference", "--mfa", required=True, type=Path)
    score.add_argument("--reference-name", default="Montreal Forced Aligner")
    score.add_argument("--out", required=True, type=Path)
    pack = sub.add_parser("pack-mfa")
    source = pack.add_mutually_exclusive_group(required=True)
    source.add_argument("--mfa", type=Path)
    source.add_argument("--mfa-db", type=Path, nargs="+")
    pack.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    if a.command == "stage":
        stage_panel(a.root, a.out.resolve(), a.count)
    elif a.command == "compare":
        panel = {r["uid"]: r for r in json.loads(a.panel.read_text())}
        compare(panel, a.jsr, a.reference, a.out, a.reference_name)
    else:
        if a.mfa_db:
            records = (row for source in a.mfa_db for row in mfa_db_records(source))
        else:
            records = ((path.stem, parse_mfa(path)) for path in sorted(a.mfa.rglob("*.json")))
        export_mfa(records, a.out)


if __name__ == "__main__":
    main()
