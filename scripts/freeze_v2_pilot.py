#!/usr/bin/env python3
"""Freeze the audited LibriTTS-R selection and attach verified training inputs."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import soundfile as sf

from xsr.data import acoustic_rows, parquet_shards
from xsr.export import sha256_file
from xsr.g2p import MfaPhoneStore


ROLES = {
    "pilot": "train",
    "fixed_voice_holdout": "held_chapters",
    "speaker_holdout": "held_speakers",
}


def inventory_shard(job):
    source, expected_hash, split, roles = job
    source_hash = sha256_file(source)
    if expected_hash is not None and source_hash != expected_hash:
        raise ValueError(f"Changed corpus shard: {source}")
    records = []
    for uid, transcript, speaker, compressed in acoustic_rows(str(source)):
        if uid not in roles:
            continue
        pcm, sr = sf.read(io.BytesIO(compressed), dtype="int16")
        if sr != 24_000 or pcm.ndim != 1 or not transcript.strip():
            raise ValueError(f"Invalid audio geometry or transcript: {uid}")
        records.append({
            "uid": uid, "split": roles[uid], "source_split": split, "shard": source.name,
            "speaker": speaker, "chapter": "_".join(uid.split("_")[:2]),
            "samples": len(pcm), "pcm16le_sha256": hashlib.sha256(pcm.astype("<i2").tobytes()).hexdigest(),
            "transcript": transcript,
        })
    return split, source.name, source_hash, records


def freeze(root: Path, audit_dir: Path, workers: int, resharded: bool = False) -> dict:
    roles = {}
    lists = {}
    for name, role in ROLES.items():
        path = audit_dir / f"{name}.txt"
        lists[role] = sha256_file(path)
        for uid in path.read_text().splitlines():
            if not uid or uid in roles:
                raise ValueError(f"Invalid or repeated selected ID: {uid!r}")
            roles[uid] = role
    audit = audit_dir / "audit.json"
    receipt = json.loads(audit.read_text())
    jobs, hashes = [], {}
    for split, info in sorted(receipt.items()):
        if not split.startswith("train."):
            continue
        hashes[split] = {row["file"]: row["sha256"] for row in info["shards"]}
        for path in parquet_shards(str(root), split):
            source = Path(path)
            jobs.append((source, None if resharded else hashes[split][source.name], split, roles))
    actual_shards = {}
    records = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for split, source, digest, rows in pool.map(inventory_shard, jobs):
            actual_shards.setdefault(split, {})[source] = digest
            records.extend(rows)
    by_uid = {row["uid"]: row for row in records}
    if len(by_uid) != len(records) or by_uid.keys() != roles.keys():
        missing = sorted(roles.keys() - by_uid.keys())
        raise ValueError(f"Selection coverage mismatch ({len(missing)} missing): {missing[:10]}")
    if len({r["pcm16le_sha256"] for r in records}) != len(records):
        raise ValueError("Duplicate PCM in the audited selection")
    train = [r for r in records if r["split"] == "train"]
    if {r["speaker"] for r in train} & {r["speaker"] for r in records if r["split"] == "held_speakers"}:
        raise ValueError("Held-out speaker appears in training")
    if {r["chapter"] for r in train} & {r["chapter"] for r in records if r["split"] != "train"}:
        raise ValueError("Held-out chapter appears in training")
    return {
        "schema": "xsr.librittsr-pilot/v1", "state": "inventory",
        "source_audio_rate": 24_000, "audit_sha256": sha256_file(audit),
        "selection_sha256": lists, "source_shards_sha256": actual_shards,
        "resharded_selection": resharded,
        "train_seconds": sum(row["samples"] for row in train) / 24_000,
        "records": sorted(records, key=lambda row: row["uid"]),
    }


def attach_training_inputs(manifest, alignment: Path, cmvn: Path, cmvn_uids: Path, method: str, conversion: Path):
    train = {r["uid"] for r in manifest["records"] if r["split"] == "train"}
    cmvn_ids = cmvn_uids.read_text().splitlines()
    if len(cmvn_ids) != len(train) or set(cmvn_ids) != train:
        raise ValueError("CMVN input IDs must equal the frozen training IDs")
    store = MfaPhoneStore(str(alignment))
    missing = sorted(train - store.index.keys())
    if missing:
        raise ValueError(f"{len(missing)} train clips lack an alignment: {missing[:10]}")
    converted = json.loads(conversion.read_text())
    cmvn_hash = sha256_file(cmvn)
    ids_hash = sha256_file(cmvn_uids)
    if (converted["pcm16le_sha256"].keys() != train or converted["cmvn_sha256"] != cmvn_hash
            or converted["train_uids_sha256"] != ids_hash or not converted.get("shards_sha256")):
        raise ValueError("Conversion receipt does not pin the selected audio and CMVN")
    manifest["training_alignment"] = {"sha256": sha256_file(alignment), "method": method}
    manifest["train_cmvn"] = {"sha256": cmvn_hash, "input_ids_sha256": ids_hash}
    manifest["training_conversion_sha256"] = sha256_file(conversion)
    for uid in train:
        i = store.index[uid]
        lo, hi = (int(v) for v in store.offsets[i:i + 2])
        if lo >= hi:
            raise ValueError(f"Empty phone alignment: {uid}")
    manifest["state"] = "training_inputs_attached"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path)
    ap.add_argument("--audit-dir", type=Path)
    ap.add_argument("--inventory", type=Path, help="Previously frozen audio inventory")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--resharded", action="store_true", help="Freeze the same audited IDs from a re-sharded copy")
    ap.add_argument("--alignment", type=Path)
    ap.add_argument("--alignment-method")
    ap.add_argument("--cmvn", type=Path)
    ap.add_argument("--cmvn-uids", type=Path)
    ap.add_argument("--conversion", type=Path)
    a = ap.parse_args()
    if not a.inventory and not (a.root and a.audit_dir):
        ap.error("provide either an inventory or the corpus root and audit directory")
    inputs = (a.alignment, a.cmvn, a.cmvn_uids, a.alignment_method, a.conversion)
    if any(inputs) and not all(inputs):
        ap.error("provide the alignment, its method, CMVN, CMVN IDs and conversion receipt together")
    manifest = json.loads(a.inventory.read_text()) if a.inventory else freeze(a.root, a.audit_dir, a.workers, a.resharded)
    if all(inputs):
        if not a.inventory or sha256_file(a.inventory) != json.loads(a.conversion.read_text())["inventory_sha256"]:
            ap.error("conversion must refer to the input inventory being frozen")
        attach_training_inputs(manifest, a.alignment, a.cmvn, a.cmvn_uids, a.alignment_method, a.conversion)
    with a.out.open("x") as stream:
        json.dump(manifest, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
