#!/usr/bin/env python3
"""Multi-Node DiLoCo / Periodic EMA Weight-Averaging & Top-K Checkpoint Soup for XSR v3.0.0.

Averages acoustic (`ema`/`model`) and optionally vocoder (`voc_ema`/`voc_model`) state dicts
across heterogeneous CUDA (xbabe1) + MPS (xbabe4) checkpoints in exact FP64 accumulation.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch


def _avg_state_dicts(dicts: list[dict[str, torch.Tensor]], weights: list[float]) -> dict[str, torch.Tensor]:
    w_sum = sum(weights)
    ws = [w / w_sum for w in weights]
    out: dict[str, torch.Tensor] = {}
    keys = list(dicts[0].keys())
    for k in keys:
        t0 = dicts[0][k]
        if not torch.is_floating_point(t0):
            out[k] = t0.clone()
            continue
        acc = torch.zeros_like(t0, dtype=torch.float64)
        for d, w in zip(dicts, ws):
            acc.add_(d[k].to(torch.float64), alpha=w)
        out[k] = acc.to(t0.dtype)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpts", nargs="+", required=True, help="Checkpoint .pt paths to average")
    ap.add_argument("--weights", nargs="*", type=float, default=None, help="Optional weights matching --ckpts")
    ap.add_argument("--out", required=True, help="Output souped .pt path")
    args = ap.parse_args()

    ckpts = [torch.load(p, map_location="cpu", weights_only=False) for p in args.ckpts]
    ws = args.weights if args.weights else [1.0] * len(ckpts)
    assert len(ws) == len(ckpts), "weights length must match ckpts"

    base = dict(ckpts[0])
    if "ema" in ckpts[0]:
        ema_avg = _avg_state_dicts([c.get("ema", c["model"]) for c in ckpts], ws)
        base["ema"] = ema_avg
        base["model"] = ema_avg
    elif "model" in ckpts[0]:
        base["model"] = _avg_state_dicts([c["model"] for c in ckpts], ws)

    if all("voc_ema" in c or "voc_model" in c for c in ckpts):
        v_avg = _avg_state_dicts([c.get("voc_ema", c["voc_model"]) for c in ckpts], ws)
        base["voc_ema"] = v_avg
        base["voc_model"] = v_avg

    base["souped_from"] = [str(p) for p in args.ckpts]
    base["soup_weights"] = [w / sum(ws) for w in ws]
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    torch.save(base, out_p)
    print(f"Saved souped checkpoint ({len(ckpts)} models, weights={base['soup_weights']}) -> {out_p}")


if __name__ == "__main__":
    main()
