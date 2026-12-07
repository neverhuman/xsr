#!/usr/bin/env python3
"""Uniform double-precision weight soup for XSR v2.0.0 Studio checkpoints.

Supports:
  - Stage 3 NSF-Vocos-48H checkpoints (`{"cfg", "gen", ...}`)
  - Stage 4a Acoustic checkpoints (`{"cfg", "acoustic", ...}`)
  - Stage 4b/4c Joint E2E checkpoints (`{"acoustic_cfg", "vocos_cfg", "acoustic", "vocos", ...}`)
"""
from __future__ import annotations

import argparse
import os
import torch


def soup_state_dicts(sds: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    for k in sds[0].keys():
        t0 = sds[0][k]
        if t0.is_floating_point():
            acc = sum(sd[k].detach().cpu().double() for sd in sds) / float(len(sds))
            out[k] = acc.to(t0.dtype)
        else:
            out[k] = t0.detach().cpu().clone()
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpts", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    loaded = [torch.load(p, map_location="cpu", weights_only=False) for p in args.ckpts]
    base = loaded[-1]
    sources = [os.path.basename(p) for p in args.ckpts]

    if "acoustic" in base and "vocos" in base:
        out = {
            "step": base.get("step", 0),
            "acoustic_cfg": base["acoustic_cfg"],
            "vocos_cfg": base["vocos_cfg"],
            "acoustic": soup_state_dicts([ck["acoustic"] for ck in loaded]),
            "vocos": soup_state_dicts([ck["vocos"] for ck in loaded]),
            "qat": bool(base.get("qat", False)),
            "soup_sources": sources,
        }
        kind = "e2e"
    elif "gen" in base:
        out = {
            "step": base.get("step", 0),
            "cfg": base["cfg"],
            "gen": soup_state_dicts([ck["gen"] for ck in loaded]),
            "soup_sources": sources,
        }
        kind = "vocos"
    elif "acoustic" in base:
        out = {
            "step": base.get("step", 0),
            "cfg": base["cfg"],
            "acoustic": soup_state_dicts([ck["acoustic"] for ck in loaded]),
            "soup_sources": sources,
        }
        kind = "acoustic"
    else:
        raise ValueError(f"Unrecognized checkpoint keys: {sorted(base.keys())}")

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    torch.save(out, args.out)
    print(f"[soup_v2] Souped {len(loaded)} {kind} checkpoints ({sources}) -> {args.out}")


if __name__ == "__main__":
    main()
