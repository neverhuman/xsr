#!/usr/bin/env python3
"""Multi-Node DiLoCo EMA Model Soup for XSR v4.0.0 checkpoints (CUDA + MPS heterogeneous soup)."""
from __future__ import annotations

import argparse
from pathlib import Path
import torch


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpts", nargs="+", required=True)
    ap.add_argument("--weights", nargs="*", type=float, default=[])
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    ws = args.weights if args.weights else [1.0 / len(args.ckpts)] * len(args.ckpts)
    assert len(ws) == len(args.ckpts)
    s = sum(ws)
    ws = [w / s for w in ws]

    loaded = [torch.load(p, map_location="cpu", weights_only=False) for p in args.ckpts]
    # Strip stale optimizer/discriminator state from souped output!
    base = {k: v for k, v in loaded[0].items() if k not in ("opt_g", "opt_d", "sched_g", "sched_d", "disc", "pros_disc", "mel_disc", "wav_disc")}

    for key in ("ema", "model", "acoustic", "vocoder_ema", "vocoder"):
        if all(key in ck for ck in loaded):
            avg = {}
            for k in loaded[0][key].keys():
                t0 = loaded[0][key][k]
                if t0.is_floating_point():
                    acc = torch.zeros_like(t0, dtype=torch.float64)
                    for ck, w in zip(loaded, ws):
                        tk = ck[key][k]
                        assert tk.shape == t0.shape, f"Shape mismatch on {key}.{k}: {tk.shape} vs {t0.shape}"
                        assert torch.isfinite(tk).all(), f"Non-finite values in {key}.{k}!"
                        acc += tk.double() * w
                    assert torch.isfinite(acc).all(), f"Non-finite soup result in {key}.{k}!"
                    avg[k] = acc.to(t0.dtype)
                else:
                    avg[k] = t0.clone()
            base[key] = avg

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(base, args.out)
    print(f"Souped {len(args.ckpts)} v4 checkpoints (weights={[round(w, 3) for w in ws]}) -> {args.out}")


if __name__ == "__main__":
    main()
