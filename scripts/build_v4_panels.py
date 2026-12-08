#!/usr/bin/env python3
"""Build the fixed evaluation panels for v4 from the manifests.

The corpus is ordered by source: novels, news, legal text, transcripts, chat, song lyrics,
recipes. The official dev split (seq 18000-18242) is lyrics plus recipes and test (18500-18749)
is recipes, so neither represents the corpus. This script adds panels that do:

  spread     one run of consecutive sentences every N seq_ids across all of train
             (single sentences; recordings exist for every item)
  passages   the same runs joined into long-form text: two paragraphs of `run // 2` sentences,
             separated by a blank line (recordings exist per sentence, not for the joins)

Items of these panels are in the training split of the existing checkpoints. The uid list is
written so that future training runs can exclude them; until then results on them are
"seen text" and are reported next to dev/test, not instead of them.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--runs", type=int, default=48)
    ap.add_argument("--run-len", type=int, default=8)
    args = ap.parse_args()

    rows = [json.loads(l) for l in open(Path(args.cache) / "manifest_train.jsonl")]
    by_seq = {r["seq_id"]: r for r in rows}
    align = json.load(open(Path(args.cache) / "align_v4.json"))
    lo, hi = min(by_seq), max(by_seq)
    ok_sentence = re.compile(r"^[\"'(\[]?[A-Z0-9].*[.!?][\"')\]]?$")

    def good(r: dict) -> bool:
        t = r["text"].strip()
        return (r["uid"] in align and 1.2 <= r["dur_s"] <= 14.0 and 4 <= len(t.split()) <= 40
                and bool(ok_sentence.match(t)) and "[" not in t and ">>" not in t)

    runs = []
    step = (hi - lo) / args.runs
    for k in range(args.runs):
        start = int(lo + k * step)
        for s in range(start, int(lo + (k + 1) * step) - args.run_len):
            seq = [by_seq.get(s + j) for j in range(args.run_len)]
            if all(x is not None and good(x) for x in seq):
                runs.append(seq)
                break
    spread = [{"uid": r["uid"], "seq_id": r["seq_id"], "text": r["text"]} for run in runs for r in run]
    passages = []
    for i, run in enumerate(runs):
        h = args.run_len // 2
        text = " ".join(r["text"].strip() for r in run[:h]) + "\n\n" + " ".join(r["text"].strip() for r in run[h:])
        passages.append({"id": f"passage_{i:03d}", "uids": [r["uid"] for r in run], "text": text,
                         "human_speech_s": round(sum(r["dur_s"] for r in run), 2)})
    blob = json.dumps({"spread": spread, "passages": passages}, sort_keys=True)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    res = {"format": "xsr.v4.panels/1", "sha256": hashlib.sha256(blob.encode()).hexdigest(), "runs": len(runs),
           "run_len": args.run_len, "spread": spread, "passages": passages}
    (out / "panels_v4.json").write_text(json.dumps(res, indent=1))
    (out / "panel_uids_exclude_from_training.txt").write_text("\n".join(x["uid"] for x in spread) + "\n")
    print(f"{len(runs)} runs of {args.run_len} -> {len(spread)} sentences, {len(passages)} passages, sha256 {res['sha256'][:16]}")
    for p in passages[:: max(1, len(passages) // 8)]:
        print("  ", p["id"], "|", p["text"][:110].replace("\n", " ¶ "))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
