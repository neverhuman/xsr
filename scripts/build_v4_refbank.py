#!/usr/bin/env python3
"""Build the HVO-4 human reference bank from a slice of the TRAIN split.

Supersedes `calibrate_jenny_l0_v4.py`, whose bank is drawn from dev + test (the gate set).
The bank slice is `seq_id % MOD == REM` over `manifest_train.jsonl`; the uid list is written
next to the bank so a gate can prove no gate item was used.

Descriptors:
  * track descriptors (`xsr.hvo4.exact.track_descriptors`) from the cached 100 Hz F0 / voicing /
    energy tracks and the token alignment, per clause and per pause, with contexts;
  * audio descriptors (`xsr.hsi_v4.analyze_utterance_v4`), one value per utterance (`--audio`).

`--null-check` scores random human halves against each other; a descriptor whose median distance
is not near 1 has a miscalibrated noise floor and must not be trained on.

  python scripts/build_v4_refbank.py --cache /mnt/.../v4_studio/cache --out <dir> --audio --null-check
"""
from __future__ import annotations

import argparse
import json
import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):   # one thread per worker process
    os.environ.setdefault(_v, "1")
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np


def _remap(path: str, cache: str) -> str:
    if os.path.exists(path):
        return path
    i = path.find("/cache/")
    return os.path.join(cache, path[i + len("/cache/"):]) if i >= 0 else path


def _one(task: tuple) -> tuple[str, dict[str, list[float]]] | None:
    uid, feat_path, wav_path, phone_ids, durs, audio = task
    from xsr.hvo4.exact import track_descriptors

    try:
        z = np.load(feat_path)
        out = track_descriptors(phone_ids, durs, z["f0_hz"], z["vuv"], z["log_e_raw"])
        if audio:
            import soundfile as sf
            from xsr.hsi_v4 import analyze_utterance_v4

            y, sr = sf.read(wav_path, dtype="float32")
            if y.ndim > 1:
                y = y.mean(axis=1)
            for k, v in analyze_utterance_v4(y, sr).items():
                if np.isfinite(v):
                    out[f"a.{k}"] = [float(v)]
        return uid, out
    except Exception as e:  # noqa: BLE001 - report and continue; the count is in the manifest
        print(f"skip {uid}: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
        return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True, help="v4 cache dir (manifest_train.jsonl, align_v4.json, feat/, wav48/)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--repo", default=None, help="checkout providing xsr.hsi_v4 (for --audio)")
    ap.add_argument("--mod", type=int, default=10)
    ap.add_argument("--rem", type=int, default=7)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--audio", action="store_true")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--min-count", type=int, default=200)
    ap.add_argument("--null-check", action="store_true")
    ap.add_argument("--null-splits", type=int, default=40)
    args = ap.parse_args()

    here = Path(__file__).resolve().parent.parent / "python" / "xsr"
    sys.path.insert(0, str(here))
    if args.repo:
        import xsr

        xsr.__path__.append(str(Path(args.repo) / "python" / "xsr" / "xsr"))
        os.environ["PYTHONPATH"] = os.pathsep.join([str(here), os.environ.get("PYTHONPATH", "")])
    from xsr.hvo4.bank import ReferenceBank
    from xsr.hvo4.dhnd import exact_dhnd

    rows = [json.loads(l) for l in open(os.path.join(args.cache, "manifest_train.jsonl"))]
    assert all(r["split"] == "train" for r in rows)
    rows = [r for r in rows if r["seq_id"] % args.mod == args.rem]
    if args.limit:
        rows = rows[: args.limit]
    align = json.load(open(os.path.join(args.cache, "align_v4.json")))
    tasks = [(r["uid"], _remap(r["feat_path"], args.cache), _remap(r["wav_path"], args.cache),
              align[r["uid"]]["phone_ids"], align[r["uid"]]["durs_100"], args.audio)
             for r in rows if r["uid"] in align]
    del align
    print(f"bank slice: {len(tasks)} train utterances (seq_id % {args.mod} == {args.rem}), audio={args.audio}", flush=True)

    per_utt: dict[str, dict[str, list[float]]] = {}
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for i, res in enumerate(ex.map(_one, tasks, chunksize=8)):
            if res is not None:
                per_utt[res[0]] = res[1]
            if (i + 1) % 200 == 0:
                print(f"  {i + 1}/{len(tasks)}", flush=True)

    def pool(uids: list[str]) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
        acc: dict[str, list[float]] = defaultdict(list)
        grp: dict[str, list[int]] = defaultdict(list)
        for gi, u in enumerate(uids):
            for k, v in per_utt[u].items():
                acc[k].extend(v)
                grp[k].extend([gi] * len(v))
        return ({k: np.asarray(v, dtype=np.float64) for k, v in acc.items()},
                {k: np.asarray(v, dtype=np.int64) for k, v in grp.items()})

    uids = sorted(per_utt)
    hours = sum(r["dur_s"] for r in rows if r["uid"] in per_utt) / 3600.0
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    samples, groups = pool(uids)
    bank = ReferenceBank.build(samples, groups=groups, source=f"train seq_id%{args.mod}=={args.rem}", min_count=args.min_count,
                               extra_meta={"n_utts": len(uids), "hours": round(hours, 3), "audio": bool(args.audio)})
    bank.save(str(out / "refbank_hvo4.safetensors"))
    (out / "refbank_hvo4_uids.txt").write_text("\n".join(uids) + "\n")
    (out / "refbank_hvo4.json").write_text(json.dumps(bank.meta, indent=1, sort_keys=True))
    print(f"bank: {len(bank.keys())} keys from {len(uids)} utterances ({hours:.2f} h), "
          f"{len(bank.meta['dropped'])} dropped for low count, sha256 {bank.meta['sha256'][:16]}", flush=True)

    if args.null_check:
        # Calibration: over random half/half splits by utterance, a human half scored against the
        # other half must give d with median near 1 for every key (that is what s_H means). The
        # p95 of d under the null is stored: it is the tightest threshold a gate may use.
        rng = np.random.default_rng(20261208)
        tables = bank.tables()
        ds: dict[str, list[float]] = defaultdict(list)
        totals: list[float] = []
        for _ in range(args.null_splits):
            perm = rng.permutation(len(uids))
            a = [uids[i] for i in perm[: len(uids) // 2]]
            b = [uids[i] for i in perm[len(uids) // 2:]]
            ref = {k: v for k, v in pool(a)[0].items() if k in tables}
            res = exact_dhnd(ref, {k: v for k, v in pool(b)[0].items() if k in tables}, tables=tables)
            totals.append(res["dhnd"])
            for k, r in res["descriptors"].items():
                ds[k].append(r["d"])
        rows_out = sorted(((k, float(np.median(v)), float(np.percentile(v, 95))) for k, v in ds.items()), key=lambda x: -x[1])
        bad = [r for r in rows_out if not (0.6 <= r[1] <= 1.5)]
        print(f"null check, {args.null_splits} half/half splits: dHND median {np.median(totals):.3f} p95 {np.percentile(totals, 95):.3f}; "
              f"per-key median d in [{rows_out[-1][1]:.2f}, {rows_out[0][1]:.2f}], largest p95 {max(r[2] for r in rows_out):.2f}; "
              f"{len(bad)} keys miscalibrated")
        for k, m, p in rows_out[:6] + rows_out[-3:]:
            print(f"   median d={m:5.2f}  p95={p:5.2f}  {k}")
        null = {"splits": args.null_splits, "dhnd_median": float(np.median(totals)), "dhnd_p95": float(np.percentile(totals, 95)),
                "keys": {k: {"d_median": m, "d_p95": p} for k, m, p in rows_out}}
        (out / "refbank_hvo4_null.json").write_text(json.dumps(null, indent=1))
        if bad:
            print("NULL CHECK FAILED for: " + ", ".join(r[0] for r in bad))
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
