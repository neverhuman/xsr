#!/usr/bin/env python3
"""True Iterative DiLoCo Outer Optimizer (Douillard et al., 2023) for XSR v4.0.0.

Performs heterogeneous cross-node (CUDA RTX 4090 + RTX 3090 + Apple M3 Ultra MPS)
Outer Nesterov Momentum updates over pseudo-gradients:

    Delta_k = theta_anchor - theta_worker_k
    Delta_bar = sum_k w_k * Delta_k
    v_{r+1} = mu * v_r + Delta_bar
    theta_{r+1} = theta_anchor - lr_outer * (mu * v_{r+1} + Delta_bar)

Operates in float64 precision on both acoustic (`ema`/`model`) and vocoder
(`vocoder_ema`/`vocoder`) weight dictionaries, persists outer Nesterov velocity
across rounds, validates 100% finite tensors, and emits a slim broadcastable
checkpoint (~185 MB) for the next DiLoCo round.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import torch


def _extract_state(ck: dict, keys: tuple[str, ...]) -> dict[str, torch.Tensor] | None:
    for k in keys:
        if k in ck and isinstance(ck[k], dict):
            return ck[k]
    return None


def _nesterov_outer_update(
    anchor: dict[str, torch.Tensor],
    workers: list[dict[str, torch.Tensor]],
    weights: list[float],
    vel_state: dict[str, torch.Tensor],
    outer_lr: float,
    outer_momentum: float,
    prefix: str,
) -> tuple[dict[str, torch.Tensor], dict[str, float]]:
    updated: dict[str, torch.Tensor] = {}
    sq_delta_sum = 0.0
    sq_step_sum = 0.0
    n_float_params = 0

    for k, t_anc in anchor.items():
        if not t_anc.is_floating_point():
            updated[k] = t_anc.clone()
            continue

        anc64 = t_anc.double()
        delta_bar = torch.zeros_like(anc64)
        for wk, w in zip(workers, weights):
            tw = wk[k]
            assert tw.shape == t_anc.shape, f"Shape mismatch on {prefix}.{k}: {tw.shape} vs {t_anc.shape}"
            assert torch.isfinite(tw).all(), f"Non-finite worker tensor on {prefix}.{k}!"
            delta_bar.add_(anc64 - tw.double(), alpha=w)

        vk = f"{prefix}.{k}"
        if vk in vel_state and vel_state[vk].shape == anc64.shape:
            v_prev = vel_state[vk].double()
        else:
            v_prev = torch.zeros_like(anc64)

        v_new = outer_momentum * v_prev + delta_bar
        nesterov_grad = outer_momentum * v_new + delta_bar
        step_vec = outer_lr * nesterov_grad
        t_new = anc64 - step_vec

        assert torch.isfinite(t_new).all(), f"Non-finite DiLoCo outer update on {prefix}.{k}!"

        vel_state[vk] = v_new.to(torch.float32)
        updated[k] = t_new.to(t_anc.dtype)
        sq_delta_sum += float(delta_bar.square().sum().item())
        sq_step_sum += float(step_vec.square().sum().item())
        n_float_params += t_anc.numel()

    stats = {
        "params": n_float_params,
        "pseudo_grad_l2": round(sq_delta_sum ** 0.5, 6),
        "outer_step_l2": round(sq_step_sum ** 0.5, 6),
    }
    return updated, stats


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--anchor-acoustic", default="", help="Round r shared acoustic anchor checkpoint (omit with --vocoder-only)")
    ap.add_argument("--anchor-vocoder", default="", help="Optional separate round r vocoder anchor (or sole anchor with --vocoder-only)")
    ap.add_argument("--vocoder-only", action="store_true", help="Run Stage 1B vocoder-only Iterative DiLoCo outer Nesterov update")
    ap.add_argument("--acoustic-only", action="store_true", help="Run Stage 2 acoustic-only Iterative DiLoCo outer Nesterov update")
    ap.add_argument("--workers", nargs="+", required=True, help="Worker checkpoints from end of round r")
    ap.add_argument("--weights", nargs="*", type=float, default=[], help="Optional worker weights (default: uniform)")
    ap.add_argument("--vel-in", default="", help="Optional outer Nesterov velocity state from previous round")
    ap.add_argument("--vel-out", required=True, help="Path to save updated outer Nesterov velocity state")
    ap.add_argument("--out", required=True, help="Path to save slim synced round r+1 checkpoint")
    ap.add_argument("--outer-lr", type=float, default=0.7, help="DiLoCo outer Nesterov LR (Douillard et al. default: 0.7)")
    ap.add_argument("--outer-momentum", type=float, default=0.9, help="DiLoCo outer Nesterov momentum (default: 0.9)")
    ap.add_argument("--round", type=int, default=1, help="DiLoCo outer round index (1-based)")
    ap.add_argument("--receipt", default="", help="Optional JSON receipt output path")
    args = ap.parse_args()

    ws = args.weights if args.weights else [1.0 / len(args.workers)] * len(args.workers)
    assert len(ws) == len(args.workers), "len(weights) must match len(workers)"
    s = sum(ws)
    assert s > 0.0
    ws = [w / s for w in ws]

    vel_state: dict[str, torch.Tensor] = {}
    if args.vel_in and Path(args.vel_in).exists():
        vel_state = torch.load(args.vel_in, map_location="cpu", weights_only=False)

    worker_cks = [torch.load(p, map_location="cpu", weights_only=False) for p in args.workers]

    if args.vocoder_only:
        assert args.anchor_vocoder, "--vocoder-only requires --anchor-vocoder"
        anc_voc_ck = torch.load(args.anchor_vocoder, map_location="cpu", weights_only=False)
        anc_voc = _extract_state(anc_voc_ck, ("ema", "model", "vocoder_ema", "vocoder"))
        assert anc_voc is not None, f"Could not find vocoder state in {args.anchor_vocoder}"
        worker_vocs = []
        for p, ck in zip(args.workers, worker_cks):
            v_sd = _extract_state(ck, ("ema", "model", "vocoder_ema", "vocoder"))
            assert v_sd is not None, f"Missing vocoder state in worker {p}"
            worker_vocs.append(v_sd)
        new_voc, voc_stats = _nesterov_outer_update(
            anc_voc, worker_vocs, ws, vel_state, args.outer_lr, args.outer_momentum, prefix="voc"
        )
        out_ck = {
            "diloco_round": args.round,
            "outer_lr": args.outer_lr,
            "outer_momentum": args.outer_momentum,
            "worker_weights": [round(w, 4) for w in ws],
            "model": new_voc,
            "ema": new_voc,
        }
        for meta_k in ("preset", "cfg"):
            if meta_k in worker_cks[0]:
                out_ck[meta_k] = worker_cks[0][meta_k]
            elif meta_k in anc_voc_ck:
                out_ck[meta_k] = anc_voc_ck[meta_k]
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.vel_out).parent.mkdir(parents=True, exist_ok=True)
        torch.save(out_ck, args.out)
        torch.save(vel_state, args.vel_out)
        summary = {
            "round": args.round,
            "mode": "vocoder_only",
            "n_workers": len(args.workers),
            "weights": [round(w, 4) for w in ws],
            "outer_lr": args.outer_lr,
            "outer_momentum": args.outer_momentum,
            "vocoder": voc_stats,
            "out": str(args.out),
        }
        print(f"[DiLoCo Outer Nesterov Vocoder Round {args.round}] {json.dumps(summary)}", flush=True)
        if args.receipt:
            Path(args.receipt).parent.mkdir(parents=True, exist_ok=True)
            Path(args.receipt).write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return

    assert args.anchor_acoustic, "--anchor-acoustic is required unless --vocoder-only is set"
    anc_ac_ck = torch.load(args.anchor_acoustic, map_location="cpu", weights_only=False)
    anc_ac = _extract_state(anc_ac_ck, ("ema", "model", "acoustic"))
    assert anc_ac is not None, f"Could not find acoustic state in {args.anchor_acoustic}"

    anc_voc = None
    if not args.acoustic_only:
        if args.anchor_vocoder:
            anc_voc_ck = torch.load(args.anchor_vocoder, map_location="cpu", weights_only=False)
            anc_voc = _extract_state(anc_voc_ck, ("vocoder_ema", "vocoder", "ema", "model"))
        else:
            anc_voc = _extract_state(anc_ac_ck, ("vocoder_ema", "vocoder"))

    worker_acs = []
    worker_vocs = []
    for p, ck in zip(args.workers, worker_cks):
        ac_sd = _extract_state(ck, ("ema", "model", "acoustic"))
        assert ac_sd is not None, f"Missing acoustic state in worker {p}"
        worker_acs.append(ac_sd)
        if anc_voc is not None:
            v_sd = _extract_state(ck, ("vocoder_ema", "vocoder"))
            assert v_sd is not None, f"Missing vocoder state in worker {p}"
            worker_vocs.append(v_sd)

    new_ac, ac_stats = _nesterov_outer_update(
        anc_ac, worker_acs, ws, vel_state, args.outer_lr, args.outer_momentum, prefix="ac"
    )
    out_ck = {
        "diloco_round": args.round,
        "outer_lr": args.outer_lr,
        "outer_momentum": args.outer_momentum,
        "worker_weights": [round(w, 4) for w in ws],
        "model": new_ac,
        "ema": new_ac,
    }
    for meta_k in ("cfg", "prosody_whitening", "vocoder_cfg"):
        if meta_k in worker_cks[0]:
            out_ck[meta_k] = worker_cks[0][meta_k]
        elif meta_k in anc_ac_ck:
            out_ck[meta_k] = anc_ac_ck[meta_k]

    voc_stats = None
    if anc_voc is not None and worker_vocs:
        new_voc, voc_stats = _nesterov_outer_update(
            anc_voc, worker_vocs, ws, vel_state, args.outer_lr, args.outer_momentum, prefix="voc"
        )
        out_ck["vocoder"] = new_voc
        out_ck["vocoder_ema"] = new_voc

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.vel_out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(out_ck, args.out)
    torch.save(vel_state, args.vel_out)

    summary = {
        "round": args.round,
        "n_workers": len(args.workers),
        "weights": [round(w, 4) for w in ws],
        "outer_lr": args.outer_lr,
        "outer_momentum": args.outer_momentum,
        "acoustic": ac_stats,
        "vocoder": voc_stats,
        "out": str(args.out),
    }
    print(f"[DiLoCo Outer Nesterov Round {args.round}] {json.dumps(summary)}", flush=True)
    if args.receipt:
        Path(args.receipt).parent.mkdir(parents=True, exist_ok=True)
        Path(args.receipt).write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
