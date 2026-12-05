#!/usr/bin/env python3
"""Uniform EMA Basin Model Soup across the top-K cosine-annealed Joint E2E hub checkpoints."""
from __future__ import annotations

import argparse
import os
import torch


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpts", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    loaded = [torch.load(p, map_location="cpu", weights_only=False) for p in a.ckpts]
    base = loaded[-1]
    sds = [ck.get("ema", ck["model"]) for ck in loaded]
    keys = list(sds[0].keys())
    soup: dict[str, torch.Tensor] = {}
    for k in keys:
        t0 = sds[0][k]
        if t0.is_floating_point():
            acc = sum(sd[k].double() for sd in sds) / float(len(sds))
            soup[k] = acc.to(t0.dtype)
        else:
            soup[k] = t0.clone()

    out = {
        **{k: v for k, v in base.items() if k not in ("model", "ema", "opt")},
        "model": soup,
        "ema": soup,
        "soup_sources": [os.path.basename(p) for p in a.ckpts],
    }
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    torch.save(out, a.out)
    print(f"[soup_e2e] Souped {len(loaded)} checkpoints ({out['soup_sources']}) -> {a.out}")


if __name__ == "__main__":
    main()
