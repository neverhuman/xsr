#!/usr/bin/env python3
"""Launch the three matched 16 kHz pilot variants on the allocated device."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from xsr.export import sha256_file


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed-checkpoint", type=Path, required=True)
    ap.add_argument("--pilot", type=Path, required=True, help="Output of prep_v2_pilot_16k.py")
    ap.add_argument("--manifest", type=Path, required=True, help="Frozen pilot with verified alignment and CMVN")
    ap.add_argument("--alignment", type=Path, required=True)
    ap.add_argument("--jsr-checkpoint", type=Path, required=True)
    ap.add_argument("--jsr-tokenizer", type=Path, required=True)
    ap.add_argument("--rust-bin", type=Path, required=True)
    ap.add_argument("--device", choices=("cuda", "mps", "cpu"), required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--steps", type=int, default=10_000)
    ap.add_argument("--free-running-weight", type=float, default=0.25)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    if a.steps < 1 or a.free_running_weight <= 0:
        ap.error("steps and free-running weight must be positive")
    manifest = json.loads(a.manifest.read_text())
    if manifest.get("state") != "training_inputs_attached":
        ap.error("the pilot manifest still needs training alignments and train-only CMVN")
    corpus = a.pilot / "parquet"
    cache = a.pilot / "cache"
    uids = a.pilot / "train-uids.txt"
    conversion = a.pilot / "conversion.json"
    if not conversion.is_file() or sha256_file(conversion) != manifest["training_conversion_sha256"]:
        ap.error("pilot conversion receipt differs from the frozen manifest")
    prepared = json.loads(conversion.read_text())
    shards = prepared["shards_sha256"]
    if shards.keys() != {path.name for path in corpus.glob("*.parquet")}:
        ap.error("training shards differ from the frozen pilot")
    pins = {
        a.alignment: manifest["training_alignment"]["sha256"],
        cache / "global_cmvn.npz": manifest["train_cmvn"]["sha256"],
        cache / "speakers.json": prepared["speakers_sha256"],
        cache / "lexicon.tsv": prepared["lexicon_sha256"],
        uids: manifest["train_cmvn"]["input_ids_sha256"],
        **{corpus / name: digest for name, digest in shards.items()},
    }
    for path, digest in pins.items():
        if not path.is_file() or sha256_file(path) != digest:
            ap.error(f"training input differs from the frozen receipt: {path}")
    for path in (a.seed_checkpoint, a.jsr_checkpoint, a.jsr_tokenizer, a.rust_bin):
        if not path.is_file():
            ap.error(f"missing input: {path}")
    if a.out.exists() and not a.dry_run:
        ap.error("choose a fresh output directory")
    common = [
        sys.executable, "-m", "xsr.train_e2e", "--init-e2e-ckpt", str(a.seed_checkpoint),
        "--parquet-root", str(corpus), "--mfa", str(a.alignment), "--cache-dir", str(cache),
        "--uid-list", str(uids), "--data-manifest", str(a.manifest), "--train-cmvn",
        "--prefetch-workers", "1", "--seed", str(a.seed), "--steps", str(a.steps),
        "--crop-frames", "48", "--past-ctx-frames", "48", "--max-lead-sil-ms", "30",
        "--qat-int8", "--export-int8-bin", str(a.rust_bin.resolve()),
        "--add-punctuation-prosody", "--device", a.device,
    ]
    conditioned = ["--add-vocoder-prosody"]
    # Apply the same aligned content guard to all three runs.
    common.extend(("--jsr-critic-ckpt", str(a.jsr_checkpoint), "--jsr-tokenizer", str(a.jsr_tokenizer)))
    variants = {
        "retrained_control": [],
        "conditioned": conditioned,
        "conditioned_free_running": conditioned + [
            "--free-running-weight", str(a.free_running_weight),
        ],
    }
    commands = {name: common + ["--out", str(a.out / name)] + extra for name, extra in variants.items()}
    if a.dry_run:
        print(json.dumps(commands, indent=2))
        return
    a.out.mkdir(parents=True)
    (a.out / "commands.json").write_text(json.dumps(commands, indent=2) + "\n")
    for name, cmd in commands.items():
        print(f"[pilot] {name}", flush=True)
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
