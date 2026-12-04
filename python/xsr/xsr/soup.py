"""Stochastic Weight Averaging / Top-K Checkpoint Soup for XSR Acoustic & Vocos models.

Mirrors `~/jsr/python/ultra/train/average.py` (which produced JSR's `avg-45-55k.pt`).
Averages FP32 parameters across the top-K lowest-WER checkpoints cleanly, preserving buffers
and config metadata so the averaged checkpoint loads directly into `xsr.export`.
"""
from __future__ import annotations

import argparse
import os

import torch


def average_checkpoints(ckpt_paths: list[str], out_path: str, key: str = "ema") -> str:
    if not ckpt_paths:
        raise ValueError("ckpt_paths cannot be empty")
    ck0 = torch.load(ckpt_paths[0], map_location="cpu", weights_only=False)
    use_key = key if key in ck0 else ("model" if "model" in ck0 else "gen_ema")
    acc: dict[str, torch.Tensor] = {}
    for k, v in ck0[use_key].items():
        acc[k] = v.detach().float().clone() if v.is_floating_point() else v.detach().clone()

    max_step = int(ck0.get("step", 0))
    for path in ckpt_paths[1:]:
        ck = torch.load(path, map_location="cpu", weights_only=False)
        max_step = max(max_step, int(ck.get("step", 0)))
        sd = ck.get(use_key, ck.get("model", ck.get("gen")))
        for k, v in sd.items():
            if k in acc and acc[k].is_floating_point():
                acc[k].add_(v.detach().float())

    n = float(len(ckpt_paths))
    for k, v in acc.items():
        if v.is_floating_point():
            v.div_(n)

    out_ck = {k: v for k, v in ck0.items() if k not in ("opt", "opt_g", "opt_d")}
    out_ck["step"] = max_step
    out_ck[use_key] = acc
    if "model" in out_ck:
        out_ck["model"] = acc
    if "ema" in out_ck:
        out_ck["ema"] = acc
    out_ck["soup_sources"] = [os.path.basename(p) for p in ckpt_paths]

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    tmp = out_path + ".tmp"
    torch.save(out_ck, tmp)
    os.replace(tmp, out_path)
    return out_path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpts", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--key", default="ema")
    a = ap.parse_args()
    out = average_checkpoints(a.ckpts, a.out, key=a.key)
    print(f"[soup] Averaged {len(a.ckpts)} checkpoints -> {out}", flush=True)


if __name__ == "__main__":
    main()
