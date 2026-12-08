#!/usr/bin/env python3
"""Score an acoustic checkpoint's FREE-RUNNING prosody and timing against the human bank.

For every item of a manifest split the model is run through `forward_closed_loop` (predicted
durations, sampled prosody; no teacher forcing) on the same tokens the recording was aligned
with. The exact track descriptors of the output are pooled and compared with the bank
(`xsr.hvo4.dhnd.exact_dhnd`). The recordings of the same items are scored the same way as the
control: they must land near d = 1.

  python scripts/eval_v4_freerun_tracks.py --repo /home/ubuntu/xsr --ckpt <acoustic.pt> \
      --cache <v4 cache> --bank <refbank_hvo4.safetensors> --split dev --seeds 3 --out <json>
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True, help="checkout providing xsr.models (v4)")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--bank", required=True)
    ap.add_argument("--split", default="dev")
    ap.add_argument("--preset", default="XSR_V4_48K_STUDIO")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--out", required=True)
    ap.add_argument("--reference", choices=("bank", "same-items"), default="same-items")
    ap.add_argument("--min-count", type=int, default=100)
    ap.add_argument("--reuse-values", action="store_true", help="rescore values saved by an earlier run")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    sys.path.insert(0, str(Path(args.repo) / "python" / "xsr"))
    import xsr

    xsr.__path__.append(str(Path(__file__).resolve().parent.parent / "python" / "xsr" / "xsr"))
    from xsr.hvo4.bank import ReferenceBank
    from xsr.hvo4.dhnd import exact_dhnd
    from xsr.hvo4.exact import track_descriptors
    from xsr.models.acoustic import ACOUSTIC_PRESETS, XsrAcousticModel

    bank = ReferenceBank.load(args.bank)
    bank_uids = set()
    up = Path(args.bank).with_name("refbank_hvo4_uids.txt")
    if up.exists():
        bank_uids = set(up.read_text().split())
    cmvn = json.loads((Path(args.cache) / "cmvn_48k.json").read_text())
    wh = cmvn["prosody_whitening"]
    f0_mean, f0_std = float(wh["log_f0_mean"]), float(wh["log_f0_std"])
    e_mean, e_std = float(wh["log_e_mean"]), float(wh["log_e_std"])

    ac = XsrAcousticModel(ACOUSTIC_PRESETS[args.preset])
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    sd = ck.get("ema", ck.get("acoustic", ck.get("model", ck)))
    missing, unexpected = ac.load_state_dict(sd, strict=False)
    ac.set_cmvn(torch.tensor(cmvn["mean"], dtype=torch.float32), torch.tensor(cmvn["istd"], dtype=torch.float32))
    ac.set_prosody_whitening(wh)
    ac.eval()
    print(f"loaded {args.ckpt}: missing={len(missing)} unexpected={len(unexpected)}", flush=True)

    rows = [json.loads(l) for l in open(Path(args.cache) / f"manifest_{args.split}.jsonl")]
    rows = [r for r in rows if r["uid"] not in bank_uids]
    if args.limit:
        rows = rows[: args.limit]
    align = json.load(open(Path(args.cache) / "align_v4.json"))

    human: dict[str, list[float]] = defaultdict(list)
    human_g: dict[str, list[int]] = defaultdict(list)
    model: list[dict[str, list[float]]] = [defaultdict(list) for _ in range(args.seeds)]
    values_path = Path(args.out).with_suffix(".values.json")
    if args.reuse_values and values_path.exists():
        saved = json.loads(values_path.read_text())
        human, human_g, model, rows = saved["human"], saved["human_groups"], saved["model"], []
        per_item_range_saved, n_saved = saved["per_item_range"], saved["n_items"]
    per_item_range: list[list[float]] = []
    n_ok = 0
    for n, r in enumerate(rows):
        a = align.get(r["uid"])
        if a is None:
            continue
        z = np.load(Path(args.cache) / "feat" / args.split / f"{r['uid']}.npz")
        for k, v in track_descriptors(a["phone_ids"], a["durs_100"], z["f0_hz"], z["vuv"], z["log_e_raw"]).items():
            human[k].extend(v)
            human_g[k].extend([n] * len(v))
        ids = torch.tensor([a["phone_ids"]], dtype=torch.long)
        ranges = []
        for s in range(args.seeds):
            torch.manual_seed(1000 * s + n)
            with torch.no_grad():
                o = ac.forward_closed_loop(ids, torch.tensor([ids.shape[1]]), torch.zeros(1, dtype=torch.long))
            t = int(o["len_100"][0])
            vp = o["vocoder_prosody"][0, :t].float()
            f0 = torch.exp(vp[:, 0] * f0_std + f0_mean).numpy()
            edges = torch.round(torch.cumsum(o["pred_durs"][0].float(), 0)).long()
            durs = torch.diff(edges, prepend=edges.new_zeros(1)).tolist()
            d = track_descriptors(a["phone_ids"], durs, f0, vp[:, 1].numpy(), (vp[:, 2] * e_std + e_mean).numpy())
            for k, v in d.items():
                model[s][k].extend(v)
            ranges.append(d.get("utt_f0_range_st", [float("nan")])[0])
        per_item_range.append(ranges)
        n_ok += 1
        if (n + 1) % 50 == 0:
            print(f"  {n + 1}/{len(rows)}", flush=True)

    if not rows and args.reuse_values:
        per_item_range, n_ok = per_item_range_saved, n_saved
    else:
        values_path.parent.mkdir(parents=True, exist_ok=True)
        values_path.write_text(json.dumps({"human": human, "human_groups": human_g, "model": model,
                                           "per_item_range": per_item_range, "n_items": n_ok}))

    null_p95: dict[str, float] = {}
    if args.reference == "same-items":
        # Reference = the recordings of the very items that were synthesised (same text, same part
        # of the corpus). The corpus drifts along seq_id, so a bank drawn from elsewhere measures
        # the material as much as the model.
        hs = {k: np.asarray(v, dtype=np.float64) for k, v in human.items()}
        hg = {k: np.asarray(v) for k, v in human_g.items()}
        local = ReferenceBank.build(hs, groups=hg, source=f"{args.split} recordings", min_count=args.min_count)
        ref, tables = local.as_samples(), local.tables()
        rng = np.random.default_rng(20261208)
        items = np.unique(np.concatenate([hg[k] for k in ref]))
        ds: dict[str, list[float]] = defaultdict(list)
        for _ in range(40):
            pick = set(rng.permutation(items)[: len(items) // 2].tolist())
            a_ = {k: hs[k][[g in pick for g in hg[k]]] for k in ref}
            b_ = {k: hs[k][[g not in pick for g in hg[k]]] for k in ref}
            for k, r_ in exact_dhnd(a_, b_, tables=tables, min_ref=10)["descriptors"].items():
                ds[k].append(r_["d"])
        null_p95 = {k: float(np.percentile(v, 95)) for k, v in ds.items()}
    else:
        ref, tables = bank.as_samples(), bank.tables()

    def score(samples: dict[str, list[float]]) -> dict:
        return exact_dhnd(ref, {k: np.asarray(v) for k, v in samples.items()}, tables=tables)

    h = score(human)
    ms = [score(m) for m in model]
    keys = sorted(h["descriptors"], key=lambda k: -np.mean([m["descriptors"].get(k, {"d": 0})["d"] for m in ms]))
    table = []
    for k in keys:
        md = [m["descriptors"][k] for m in ms if k in m["descriptors"]]
        if not md:
            continue
        table.append({"key": k, "null_p95": null_p95.get(k), "n_human": h["descriptors"][k]["n"], "d_human": h["descriptors"][k]["d"],
                      "d_model": float(np.mean([x["d"] for x in md])),
                      "bank_median": h["descriptors"][k]["ref_median"],
                      "human_median": h["descriptors"][k]["cand_median"],
                      "model_median": float(np.mean([x["cand_median"] for x in md]))})
    pr = np.asarray(per_item_range, dtype=np.float64)
    seed_spread = float(np.nanmedian(np.nanstd(pr, axis=1))) if args.seeds > 1 else float("nan")
    res = {"ckpt": args.ckpt, "split": args.split, "n_items": n_ok, "seeds": args.seeds,
           "bank_sha256": bank.meta["sha256"], "reference": args.reference, "dhnd_human": h["dhnd"], "dhnd_model": [m["dhnd"] for m in ms],
           "median_across_seed_sd_of_utt_f0_range_st": seed_spread, "table": table}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=1))
    print(f"\n{n_ok} items x {args.seeds} seeds | dHND human {h['dhnd']:.3f} | model {np.mean(res['dhnd_model']):.3f}")
    print(f"{'descriptor':34s} {'d model':>8s} {'limit':>6s} {'human med':>9s} {'model med':>9s}")
    for t in table:
        lim = t["null_p95"]
        flag = "" if lim is None or t["d_model"] <= lim else "  OUT"
        print(f"{t['key']:34s} {t['d_model']:8.2f} {(lim if lim is not None else float('nan')):6.2f} {t['human_median']:9.3f} {t['model_median']:9.3f}{flag}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
