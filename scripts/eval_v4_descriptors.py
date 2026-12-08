#!/usr/bin/env python3
"""Score rendered audio against recordings of the same items, descriptor by descriptor.

  python scripts/eval_v4_descriptors.py --repo /home/ubuntu/xsr --human <dir> \
      --system name=<dir> [--system name2=<dir2> ...] --out <json>

Every directory holds <uid>.wav. For each file the 45 utterance-level descriptors of
`xsr.hsi_v4.analyze_utterance_v4` are computed (cached next to the audio as descriptors.json).
For each descriptor the system's values are compared with the recordings' values of the same
uids (`xsr.hvo4.dhnd.exact_dhnd`). The limit for a descriptor is the 95th percentile of the
distance between random halves of the recordings; a system is OUT when it exceeds it.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np


def _one(path: str) -> tuple[str, dict[str, float]] | None:
    import soundfile as sf
    from xsr.hsi_v4 import analyze_utterance_v4

    try:
        y, sr = sf.read(path, dtype="float32")
        if y.ndim > 1:
            y = y.mean(axis=1)
        d = analyze_utterance_v4(y, sr)
        return Path(path).stem, {k: float(v) for k, v in d.items() if np.isfinite(v)} | {"_dur_s": len(y) / sr}
    except Exception as e:  # noqa: BLE001
        print(f"skip {path}: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
        return None


def analyze_dir(d: Path, workers: int) -> dict[str, dict[str, float]]:
    cache = d / "descriptors.json"
    have: dict[str, dict[str, float]] = json.loads(cache.read_text()) if cache.exists() else {}
    todo = [str(p) for p in sorted(d.glob("*.wav")) if p.stem not in have]
    if todo:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for res in ex.map(_one, todo, chunksize=4):
                if res is not None:
                    have[res[0]] = res[1]
        cache.write_text(json.dumps(have))
    return have


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--human", required=True)
    ap.add_argument("--system", action="append", default=[], help="name=dir (repeatable)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--min-count", type=int, default=60)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    sys.path.insert(0, str(Path(args.repo) / "python" / "xsr"))
    os.environ["PYTHONPATH"] = os.pathsep.join([str(Path(args.repo) / "python" / "xsr"), os.environ.get("PYTHONPATH", "")])
    import xsr

    xsr.__path__.append(str(Path(__file__).resolve().parent.parent / "python" / "xsr" / "xsr"))
    from xsr.hvo4.bank import ReferenceBank
    from xsr.hvo4.dhnd import exact_dhnd

    human = analyze_dir(Path(args.human), args.workers)
    systems = {}
    for spec in args.system:
        name, d = spec.split("=", 1)
        systems[name] = analyze_dir(Path(d), args.workers)
    uids = sorted(set(human).intersection(*[set(v) for v in systems.values()])) if systems else sorted(human)
    print(f"{len(uids)} items common to the recordings and {len(systems)} systems", flush=True)

    def pool(table: dict[str, dict[str, float]], which: list[str]) -> dict[str, np.ndarray]:
        acc: dict[str, list[float]] = defaultdict(list)
        for u in which:
            for k, v in table[u].items():
                acc[k].append(v)
        return {k: np.asarray(v) for k, v in acc.items()}

    hs = pool(human, uids)
    bank = ReferenceBank.build(hs, source="recordings of the same items", min_count=args.min_count)
    ref, tables = bank.as_samples(), bank.tables()
    rng = np.random.default_rng(20261208)
    ds: dict[str, list[float]] = defaultdict(list)
    for _ in range(60):
        perm = rng.permutation(len(uids))
        a = [uids[i] for i in perm[: len(uids) // 2]]
        b = [uids[i] for i in perm[len(uids) // 2:]]
        for k, r in exact_dhnd(pool(human, a), pool(human, b), tables=tables, min_ref=20)["descriptors"].items():
            ds[k].append(r["d"])
    limit = {k: float(np.percentile(v, 95)) for k, v in ds.items() if k in ref}

    res = {"n_items": len(uids), "limits": limit, "human_median": {k: float(np.median(v)) for k, v in hs.items()}, "systems": {}}
    for name, table in systems.items():
        r = exact_dhnd(ref, pool(table, uids), tables=tables)
        rows = {k: {"d": v["d"], "median": v["cand_median"], "out": bool(k in limit and v["d"] > limit[k])} for k, v in r["descriptors"].items()}
        res["systems"][name] = {"dhnd": r["dhnd"], "n_out": int(sum(x["out"] for x in rows.values())), "n_keys": len(rows), "descriptors": rows}
    Path(args.out).write_text(json.dumps(res, indent=1))

    names = list(systems)
    keys = sorted(limit, key=lambda k: -max([res["systems"][n]["descriptors"].get(k, {"d": 0})["d"] / limit[k] for n in names] or [0]))
    print(f"{'descriptor':28s} {'human':>9s} {'limit':>6s} " + " ".join(f"{n[:16]:>22s}" for n in names))
    for k in keys:
        cells = []
        for n in names:
            x = res["systems"][n]["descriptors"].get(k)
            cells.append(f"{x['median']:9.3f} d={x['d']:5.1f}{' OUT' if x['out'] else '    '}" if x else " " * 22)
        print(f"{k:28s} {res['human_median'][k]:9.3f} {limit[k]:6.2f} " + " ".join(f"{c:>22s}" for c in cells))
    for n in names:
        s = res["systems"][n]
        print(f"{n}: {s['n_out']} of {s['n_keys']} descriptors outside the human limit; distance {s['dhnd']:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
