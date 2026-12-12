#!/usr/bin/env python3
"""Dump teacher-forced (GTA) 128-mel spectrograms for Jenny train split using v6.1 acoustic model.

Strictly restricted to `splits["train"]` (minus `--exclude-uids`) so controller_dev,
model_select, and locked_test are NEVER touched. Outputs `<out-dir>/<uid>.npy` (float16, (T, 128)).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "python" / "xsr"))

from xsr.hvo6 import assert_train_eval_disjoint, load_and_verify_splits
from xsr.models.acoustic import AcousticConfig, XsrAcousticModel


def pad_1d(arr: np.ndarray, n: int) -> np.ndarray:
    if len(arr) >= n:
        return arr[:n]
    return np.concatenate([arr, np.repeat(arr[-1:], n - len(arr), axis=0)], axis=0)


def pad_2d(arr: np.ndarray, n: int) -> np.ndarray:
    if arr.shape[0] >= n:
        return arr[:n]
    return np.concatenate([arr, np.repeat(arr[-1:, :], n - arr.shape[0], axis=0)], axis=0)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--splits-json", required=True)
    ap.add_argument("--splits-sha256", default="")
    ap.add_argument("--exclude-uids", default="")
    ap.add_argument("--align-json", required=True)
    ap.add_argument("--acoustic-ckpt", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--prosody-temp", type=float, default=0.78)
    ap.add_argument("--seed", type=int, default=20260630)
    ap.add_argument("--resume", action="store_true", help="Skip already-existing <uid>.npy files")
    args = ap.parse_args()

    t0 = time.time()
    device = torch.device(args.device if (args.device == "cuda" and torch.cuda.is_available()) else "cpu")
    cache_dir = Path(args.cache_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    splits = load_and_verify_splits(args.splits_json, expected_sha256=args.splits_sha256 or None)
    excl: set[str] = set()
    if args.exclude_uids:
        excl = {ln.strip() for ln in Path(args.exclude_uids).read_text().splitlines() if ln.strip()}
    allowed = set(splits["splits"]["train"]) - excl

    rows = [
        json.loads(ln)
        for ln in (cache_dir / "manifest_train.jsonl").read_text().splitlines()
        if ln.strip()
    ]
    rows = [r for r in rows if r["uid"] in allowed]
    assert_train_eval_disjoint([r["uid"] for r in rows], splits, label="gta_train_dump")

    align_map = json.loads(Path(args.align_json).read_text())
    cmvn = json.loads((cache_dir / "cmvn_48k.json").read_text())
    pw = cmvn["prosody_whitening"]
    lf0_m, lf0_s = float(pw["log_f0_mean"]), max(float(pw["log_f0_std"]), 0.05)
    le_m, le_s = float(pw["log_e_mean"]), max(float(pw["log_e_std"]), 0.25)

    ck = torch.load(args.acoustic_ckpt, map_location="cpu", weights_only=False)
    ac = XsrAcousticModel(AcousticConfig.from_dict(ck["cfg"]))
    sd = ck.get("ema") or ck.get("model")
    assert sd is not None
    miss, unexp = ac.load_state_dict(sd, strict=True)
    assert not miss and not unexp, f"Strict load failed: {miss}/{unexp}"
    ac.eval().to(device)

    n_ok = n_skip = n_missing_align = 0
    with torch.no_grad():
        for idx, r in enumerate(rows):
            uid = r["uid"]
            out_p = out_dir / f"{uid}.npy"
            if args.resume and out_p.is_file():
                n_skip += 1
                continue
            ent = align_map.get(uid)
            if not ent or not ent.get("phone_ids") or not ent.get("durs_100"):
                n_missing_align += 1
                continue
            fp = cache_dir / "feat" / r["split"] / f"{uid}.npz"
            with np.load(str(fp)) as z:
                T_gt = int(z["mel"].shape[0])
                lf0_z = (z["log_f0_hz"].astype(np.float32) - lf0_m) / lf0_s
                vuv = z["vuv"].astype(np.float32)
                le_z = (z["log_e_raw"].astype(np.float32) - le_m) / le_s
                ap = z["ap_4band"].astype(np.float32)
            p_seq = ent["phone_ids"]
            d_seq = ent["durs_100"]
            cp_seq = ent.get("clause_plans")
            T_pad = ((max(T_gt, int(sum(d_seq))) + 3) // 4) * 4

            pt = torch.tensor([p_seq], dtype=torch.long, device=device)
            pl = torch.tensor([len(p_seq)], dtype=torch.long, device=device)
            sp = torch.zeros(1, dtype=torch.long, device=device)
            dt = torch.tensor([d_seq], dtype=torch.long, device=device)
            cp = torch.tensor([cp_seq], dtype=torch.float32, device=device) if cp_seq is not None else None
            lf0_t = torch.from_numpy(pad_1d(lf0_z, T_pad)).unsqueeze(0).to(device)
            vuv_t = torch.from_numpy(pad_1d(vuv, T_pad)).unsqueeze(0).to(device)
            le_t = torch.from_numpy(pad_1d(le_z, T_pad)).unsqueeze(0).to(device)
            ap_t = torch.from_numpy(pad_2d(ap, T_pad)).unsqueeze(0).to(device)

            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                out = ac(
                    pt, pl, sp,
                    durs_100=dt, log_f0=lf0_t, vuv=vuv_t, log_e=le_t,
                    ap_4band=ap_t, clause_plan=cp,
                    use_pred_prosody=False, prosody_temp=args.prosody_temp, seed=args.seed + idx,
                )
            mel_gta = out["mel_raw"][0, :T_gt].detach().float().cpu().numpy().astype(np.float16)
            np.save(str(out_p), mel_gta)
            n_ok += 1
            if (idx + 1) % 2000 == 0 or (idx + 1) == len(rows):
                el = time.time() - t0
                rate = max(1, n_ok) / max(el, 1e-3)
                print(f"[gta] {idx + 1}/{len(rows)} ok={n_ok} skip={n_skip} miss={n_missing_align} ({rate:.1f} utt/s, {el:.1f}s)", flush=True)

    receipt = {
        "schema": "xsr.v62.gta_train_dump/v1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "acoustic_ckpt": args.acoustic_ckpt,
        "splits_sha256": splits["manifest_sha256"],
        "n_rows": len(rows),
        "n_written": n_ok,
        "n_skipped": n_skip,
        "n_missing_align": n_missing_align,
    }
    (out_dir / "gta_manifest.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(f"[gta] COMPLETE in {time.time() - t0:.1f}s -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
