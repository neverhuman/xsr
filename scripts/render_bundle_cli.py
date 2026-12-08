#!/usr/bin/env python3
"""Render a list of texts with a shipped bundle through the Rust CLI (`xsr speak`).

  python scripts/render_bundle_cli.py --xsr <bin> --model <bundle dir> --items <json> --out <dir> \
      [--seeds 3] [--jobs 8] [--extra "--breath-rate 1.0"]

`--items` is a JSON list of {"id": ..., "text": ...} or a manifest .jsonl (uid/text).
Writes <out>/s<seed>/<id>.wav and <out>/render.json (binary hash, bundle MANIFEST hash, command).
Seed for item n, seed s: 1000*s + n + 1 (same rule as the v3 baseline renders).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shlex
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def load_items(p: str) -> list[dict]:
    if p.endswith(".jsonl"):
        return [{"id": r["uid"], "text": r["text"]} for r in map(json.loads, open(p))]
    return json.load(open(p))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--xsr", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--items", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--extra", default="")
    ap.add_argument("--stdin", action="store_true", help="use `xsr stream --stdin` (blank lines -> paragraph breaks)")
    args = ap.parse_args()
    items = load_items(args.items)
    out = Path(args.out)
    jobs = []
    for s in range(args.seeds):
        (out / f"s{s}").mkdir(parents=True, exist_ok=True)
        for n, it in enumerate(items):
            p = out / f"s{s}" / f"{it['id']}.wav"
            if not p.exists():
                jobs.append((s, n, it, p))
    errors = []

    def run(job):
        s, n, it, p = job
        if args.stdin:
            cmd = ["nice", "-n", "10", args.xsr, "stream", "--model", args.model, "--stdin", "-o", str(p), "--seed", str(1000 * s + n + 1)]
            c = subprocess.run(cmd + shlex.split(args.extra), input=it["text"], capture_output=True, text=True)
        else:
            cmd = ["nice", "-n", "10", args.xsr, "speak", "--model", args.model, "--text", it["text"], "-o", str(p), "--seed", str(1000 * s + n + 1)]
            c = subprocess.run(cmd + shlex.split(args.extra), capture_output=True, text=True)
        if c.returncode != 0 or not p.exists():
            errors.append({"id": it["id"], "seed": s, "stderr": c.stderr[-400:]})

    with ThreadPoolExecutor(max_workers=args.jobs) as ex:
        list(ex.map(run, jobs))
    h = hashlib.sha256(open(args.xsr, "rb").read()).hexdigest()
    mh = hashlib.sha256((Path(args.model) / "MANIFEST.json").read_bytes()).hexdigest() if (Path(args.model) / "MANIFEST.json").exists() else None
    (out / "render.json").write_text(json.dumps({"xsr_sha256": h, "model": args.model, "manifest_sha256": mh, "items": args.items,
                                                 "n_items": len(items), "seeds": args.seeds, "extra": args.extra, "stdin": args.stdin,
                                                 "errors": errors}, indent=1))
    print(f"rendered {len(jobs) - len(errors)} new files, {len(errors)} errors -> {out}")
    for e in errors[:3]:
        print("ERR", e)
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
