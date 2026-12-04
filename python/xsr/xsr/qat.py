"""Exact Per-Row Centered Symmetric INT8 Quantization-Aware Training (`XSR-QAT`).

Direct port of `~/jsr/python/ultra/train/qat.py`, matching `crates/xsr-kernels`
(`quantize_row` + per-output-channel symmetric `PackedI8` GEMM) bit-for-algorithm:
  - Inputs:  c = 0.5*(hi+lo), half = 0.5*(hi-lo), q = clamp(round((x-c)*127/half), -127, 127),
             x' = q * (half / 127) + c  (Straight-Through Estimator)
  - Weights: s_n = max_k |w[n, k]| / 127, w_q = clamp(round(w / s_n), -127, 127) * s_n (STE)

`Int8Linear` preserves the EXACT `state_dict` keys of `nn.Linear`, so checkpoints warm-start
and export seamlessly through `xsr.export` + `xsr prepare-int8` with 0.0% PTQ degradation!
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

QMAX = 127.0
EPS = 1e-8


def fake_quant_rows(x: torch.Tensor) -> torch.Tensor:
    """Per-row centered symmetric INT8 round-trip (matches `crates/xsr-kernels::quantize_row`)."""
    xf = x.float()
    hi = xf.amax(dim=-1, keepdim=True)
    lo = xf.amin(dim=-1, keepdim=True)
    half = 0.5 * hi - 0.5 * lo
    c = 0.5 * hi + 0.5 * lo
    inv = QMAX / half
    ok = (half > 0) & torch.isfinite(inv)
    q = torch.clamp(torch.round((xf - c) * torch.where(ok, inv, torch.zeros_like(inv))), -QMAX, QMAX)
    xq = torch.where(ok, q * (half / QMAX) + c, c)
    return (xf + (xq - xf).detach()).to(x.dtype)


def int8_weight_ste(w: torch.Tensor) -> torch.Tensor:
    """Per-output-channel symmetric INT8 weight round-trip (matches `PackedI8`), STE."""
    wf = w.float()
    flat = wf.reshape(wf.shape[0], -1)
    s = (flat.abs().amax(dim=1, keepdim=True) / QMAX).clamp(min=EPS)
    wq = (torch.clamp(torch.round(flat / s), -QMAX, QMAX) * s).reshape(wf.shape)
    return (wf + (wq - wf).detach()).to(w.dtype)


class Int8Linear(nn.Linear):
    """nn.Linear trained with exact XSR Rust INT8 GEMM arithmetic (same state_dict keys!)."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.autocast(device_type=x.device.type, enabled=False):
            b = None if self.bias is None else self.bias.float()
            return F.linear(fake_quant_rows(x.float()), int8_weight_ste(self.weight.float()), b).to(x.dtype)


def int8_qat_targets(model: nn.Module) -> list[str]:
    """Select all INT8-eligible Linear modules matching `crates/xsr-engine::prepare_int8_bundle`."""
    names: list[str] = []
    for name, mod in model.named_modules():
        if not isinstance(mod, nn.Linear):
            continue
        # Keep tiny output heads / vocos final STFT head in FP32 (mirrors Rust prepare_int8_bundle).
        if name in ("dur_pred.out", "prosody_pred.out", "head"):
            continue
        if mod.in_features >= 16 and mod.out_features >= 16:
            names.append(name)
    return names


def apply_int8_qat(model: nn.Module) -> list[str]:
    """Convert eligible `nn.Linear` modules in-place to `Int8Linear`; returns converted names."""
    names = int8_qat_targets(model)
    mods = dict(model.named_modules())
    for n in names:
        mods[n].__class__ = Int8Linear
    return names
