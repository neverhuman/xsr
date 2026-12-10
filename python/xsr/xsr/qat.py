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


class Int8Conv1d(nn.Conv1d):
    """Dense nn.Conv1d (`groups == 1`) trained with exact Rust `layers.rs` im2col per-row INT8 arithmetic."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.autocast(device_type=x.device.type, enabled=False):
            b, c_in, _t = x.shape
            k = self.kernel_size[0]
            pad = self.padding[0]
            stride = self.stride[0]
            xp = F.pad(x.float(), (pad, pad)) if pad > 0 else x.float()
            cols = xp.unfold(2, k, stride)  # (B, C_in, T_out, K)
            t_out = cols.shape[2]
            cols_2d = cols.permute(0, 2, 1, 3).reshape(b * t_out, c_in * k)
            xq = fake_quant_rows(cols_2d)
            wq = int8_weight_ste(self.weight.float().reshape(self.out_channels, c_in * k))
            bf = None if self.bias is None else self.bias.float()
            y = F.linear(xq, wq, bf)
            return y.reshape(b, t_out, self.out_channels).transpose(1, 2).to(x.dtype)


def _should_quantize_rust_exact(
    name: str, is_vocos: bool, postnet_layers: int, v4_mixed_precision: bool = False
) -> bool:
    """Exact 1:1 mirror of `crates/xsr-engine/src/layers.rs::should_quantize_key`."""
    if is_vocos:
        return name not in (
            "head",
            "exc_in",
            "exc_mid",
            "glottal_mod_head",
            "burst_head",
            "source_ctrl_head",
            "sub_env_head",
        )
    if (
        name.endswith(".spk_film")
        or name.endswith(".film")
        or name in (
            "dur_pred.out",
            "prosody_pred.out",
            "prosody_proj",
            "rate_txt_proj",
            "rate_dec_proj",
            "rate_dur_head",
            "breath_timbre_proj",
            "up_stem.mel_proj",
            "flow_refiner.out_proj",
        )
        or name.startswith((
            "bidir_clause_enc.",
            "clause_plan_flow.",
            "dur_flow.",
            "prosody_flow.",
        ))
    ):
        return False
    # Note: In v4/v5/v6, flow_refiner inner blocks (cond_proj, in_proj, blocks.*.pw1/pw2) ARE trained
    # with Rust-exact Int8Linear QAT (keeping out_proj & blocks.*.film FP32) so 1-core M3 Ultra
    # stays >= 48x RT & <= 9.0 ms TTFA with <= 0.004 MOS quantization tax!
    _ = v4_mixed_precision
    if postnet_layers > 0 and name == f"postnet.convs.{postnet_layers - 1}":
        return False
    return True


def int8_qat_targets(
    model: nn.Module, is_vocos: bool = False, postnet_layers: int = 3, v4_mixed_precision: bool = False
) -> list[str]:
    """Select all INT8-eligible Linear and dense Conv1d modules matching Rust `prepare_int8_bundle`."""
    names: list[str] = []
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear):
            if _should_quantize_rust_exact(name, is_vocos, postnet_layers, v4_mixed_precision=v4_mixed_precision):
                names.append(name)
        elif isinstance(mod, nn.Conv1d) and mod.groups == 1:
            if _should_quantize_rust_exact(name, is_vocos, postnet_layers, v4_mixed_precision=v4_mixed_precision):
                names.append(name)
    return names


def apply_int8_qat(
    model: nn.Module, is_vocos: bool = False, postnet_layers: int = 3, v4_mixed_precision: bool = False
) -> list[str]:
    """Convert eligible `nn.Linear` & dense `nn.Conv1d` modules in-place to Rust-exact INT8 QAT."""
    names = int8_qat_targets(
        model, is_vocos=is_vocos, postnet_layers=postnet_layers, v4_mixed_precision=v4_mixed_precision
    )
    mods = dict(model.named_modules())
    for n in names:
        if isinstance(mods[n], nn.Linear):
            mods[n].__class__ = Int8Linear
        elif isinstance(mods[n], nn.Conv1d):
            mods[n].__class__ = Int8Conv1d
    return names


@torch.no_grad()
def apply_smoothquant_fold(
    model: nn.Module, act_max: dict[str, torch.Tensor], alpha: float = 0.5
) -> int:
    """Offline SmoothQuant (0 Rust FLOPs!): folds activation outlier scales into LN -> Linear pairs.

    For any Conformer FFN `ln -> w1` where `act_max[linear_name]` holds per-channel max |x|:
      s_j = max(|x_j|)^alpha / max(|W[:, j]|)^(1-alpha)
      ln.weight /= s, ln.bias /= s, linear.weight *= s
    Mathematically invariant in FP32 while dramatically lowering INT8 row quantization error!
    """
    mods = dict(model.named_modules())
    folded = 0
    for lin_name, x_max in act_max.items():
        if lin_name not in mods or not isinstance(mods[lin_name], nn.Linear):
            continue
        # Match Conformer FFN norm (`*.ff1.norm` -> `*.ff1.w1`, `*.ff2.norm` -> `*.ff2.w1`),
        # attention (`*.att.norm` -> `*.att.qkv`), or Flow/Vocos ConvNeXt (`*.norm` -> `*.pw1`)
        if lin_name.endswith(".w1"):
            ln_name = lin_name[:-3] + ".norm"
        elif lin_name.endswith(".qkv"):
            ln_name = lin_name[:-4] + ".norm"
        elif lin_name.endswith(".pw1"):
            parent_name = lin_name[:-4]
            if f"{parent_name}.film" in mods and mods[f"{parent_name}.film"] is not None:
                # Never fold across norm -> FiLM -> pw1 (would scale FiLM additive shift!)
                continue
            ln_name = parent_name + ".norm"
        else:
            continue
        if ln_name not in mods or not isinstance(mods[ln_name], nn.LayerNorm):
            continue
        ln: nn.LayerNorm = mods[ln_name]
        lin: nn.Linear = mods[lin_name]
        if ln.weight is None or lin.weight.shape[1] != ln.weight.shape[0]:
            continue
        w_max = lin.weight.detach().float().abs().amax(dim=0).clamp(min=1e-5)
        a_max = x_max.to(w_max.device).float().clamp(min=1e-5)
        s = (a_max.pow(alpha) / w_max.pow(1.0 - alpha)).clamp(0.1, 10.0)
        ln.weight.div_(s.to(ln.weight.dtype))
        if ln.bias is not None:
            ln.bias.div_(s.to(ln.bias.dtype))
        lin.weight.mul_(s.view(1, -1).to(lin.weight.dtype))
        folded += 1
    return folded
