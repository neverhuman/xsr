#!/usr/bin/env python3
"""Surgically warm-start XSR v5.0.0 (`NSF_VOCOS_48K_V5` or `NSF_VOCOS_48K_V4_NOSMOOTH`) from v4.0.0 archive.

Why surgical warm-start instead of blind copy:
  - In shipped v4.0.0 (`v4_0_0_champion_archive.pt`), the backbone (`in_conv`, `in_norm`,
    `exc_in`, `exc_mid`, `blocks.0..7.*`, `final_norm`, `ap_alpha_raw`, `room_floor_log`,
    `glottal_mod_head`) and harmonic complex filter rows `m_re[0:427], m_im[0:427]` (0..10 kHz)
    are high-quality and converged (4.265 UTMOS22).
  - However, v4's `g_erb` rows collapsed to -80 dBFS (`0%` unvoiced share), whereas shipped
    v3 (`models/xsr-v3.0.0-jenny-48k/vocos.int8.safetensors`) kept `N` genuinely alive
    (97-99% unvoiced 4-12 kHz energy!).
  - This script copies the v4 FP32 backbone + retained `0..10 kHz` harmonic filter 1:1,
    transplants & 1D-interpolates v3's ALIVE `g_erb` rows (`80 -> 96` ERB) with neutral
    calibration under v5's per-band energy-normalized noise filter, and keeps
    `source_ctrl_head` at exact zero-residual identity!
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "python" / "xsr"))

from xsr.models.vocos import VOCOS_PRESETS, XsrVocos


def _dequant_v3_head(v3_st_path: str) -> tuple[torch.Tensor, torch.Tensor]:
    raw = load_file(v3_st_path)
    if "head.weight" in raw:
        w = raw["head.weight"].float()
    else:
        q = raw["head.q"].float()
        s = raw["head.scale"].float()
        w = q.view(s.numel(), -1) * s.view(-1, 1)
    b = raw["head.bias"].float()
    return w, b


def _interp_erb_rows(w_erb: torch.Tensor, b_erb: torch.Tensor, target_erb: int) -> tuple[torch.Tensor, torch.Tensor]:
    """1D linear interpolation of ERB rows from (E_src, C) -> (E_dst, C)."""
    e_src = w_erb.shape[0]
    if e_src == target_erb:
        return w_erb.clone(), b_erb.clone()
    w_out = F.interpolate(w_erb.T.unsqueeze(0), size=target_erb, mode="linear", align_corners=True).squeeze(0).T.contiguous()
    b_out = F.interpolate(b_erb.view(1, 1, e_src), size=target_erb, mode="linear", align_corners=True).view(target_erb).contiguous()
    return w_out, b_out


def build_vocoder_warmstart(
    v4_archive: str,
    preset: str,
    out_path: str,
    v3_vocos_st: str = "",
    erb_bias_offset: float = 0.25,
) -> dict:
    ck = torch.load(v4_archive, map_location="cpu", weights_only=False)
    v4_sd = ck.get("vocoder_ema", ck.get("vocoder", ck.get("ema", ck.get("model", ck))))
    assert isinstance(v4_sd, dict), f"Could not extract vocoder state dict from {v4_archive}"

    cfg = VOCOS_PRESETS[preset]
    voc = XsrVocos(cfg)
    tgt_sd = voc.state_dict()

    copied: list[str] = []
    skipped: list[str] = []
    for k, v in v4_sd.items():
        if k in ("head.weight", "head.bias"):
            continue
        if k in tgt_sd and tgt_sd[k].shape == v.shape:
            tgt_sd[k] = v.float().clone()
            copied.append(k)
        else:
            skipped.append(k)

    # Extract v4 head (3168, 256): [t_a(768), t_b(768), m_re(768), m_im(768), g_erb(96)]
    v4_hw = v4_sd["head.weight"].float()
    v4_hb = v4_sd["head.bias"].float()
    hb4 = 768
    erb4 = 96
    assert v4_hw.shape[0] == 4 * hb4 + erb4, f"Unexpected v4 head shape: {tuple(v4_hw.shape)}"

    # Load alive v3 g_erb if available (v3 head is 4*683 + 80 = 2812)
    v3_erb_w = v3_erb_b = None
    if v3_vocos_st and os.path.exists(v3_vocos_st):
        v3_hw, v3_hb = _dequant_v3_head(v3_vocos_st)
        hb3 = 683
        if v3_hw.shape[0] == 4 * hb3 + 80:
            v3_erb_w, v3_erb_b = _interp_erb_rows(v3_hw[4 * hb3 :], v3_hb[4 * hb3 :], cfg.n_erb_noise)
            print(
                f"[warmstart-v5] Loaded ALIVE v3 g_erb from {v3_vocos_st}: "
                f"mean_bias={float(v3_erb_b.mean()):.3f} -> +{erb_bias_offset:.2f} shift",
                flush=True,
            )

    w_new = tgt_sd["head.weight"].clone()
    b_new = tgt_sd["head.bias"].clone()
    hb_tgt = voc.harm_bins
    erb_tgt = voc.n_erb_noise

    if cfg.source_true_v5:
        # V5 head layout: [m_re(harm_bins), m_im(harm_bins), g_erb(n_erb_noise)] -> 2*427 + 96 = 950
        assert w_new.shape[0] == 2 * hb_tgt + erb_tgt
        n_copy = min(hb_tgt, hb4)
        w_new[0:n_copy] = v4_hw[2 * hb4 : 2 * hb4 + n_copy]
        b_new[0:n_copy] = v4_hb[2 * hb4 : 2 * hb4 + n_copy]
        w_new[hb_tgt : hb_tgt + n_copy] = v4_hw[3 * hb4 : 3 * hb4 + n_copy]
        b_new[hb_tgt : hb_tgt + n_copy] = v4_hb[3 * hb4 : 3 * hb4 + n_copy]

        if v3_erb_w is not None and v3_erb_b is not None:
            # v3 used softplus(x - 3.5)*0.25; v5 uses softplus(x - 2.0)*0.30 on unit-RMS ERB bands
            # Scale down weights slightly to prevent initial noise surge, keep bias gently alive (~0.12 RMS)
            w_new[2 * hb_tgt :] = v3_erb_w * 0.5
            b_new[2 * hb_tgt :] = v3_erb_b.clamp(-4.0, 2.0) * 0.5 + erb_bias_offset
        else:
            w_new[2 * hb_tgt :].normal_(0.0, 0.02)
            b_new[2 * hb_tgt :].fill_(-0.5 + erb_bias_offset)
    else:
        # Arm V1 (`NSF_VOCOS_48K_V4_NOSMOOTH`): exact 1:1 v4 head + revived g_erb so N can wake up!
        assert w_new.shape == v4_hw.shape
        w_new.copy_(v4_hw)
        b_new.copy_(v4_hb)
        if v3_erb_w is not None and v3_erb_b is not None:
            w_new[4 * hb_tgt :] = v3_erb_w * 0.6
            b_new[4 * hb_tgt :] = v3_erb_b.clamp(-4.0, 2.0) * 0.6 + erb_bias_offset
        else:
            w_new[4 * hb_tgt :].normal_(0.0, 0.02)
            b_new[4 * hb_tgt :].fill_(-0.5 + erb_bias_offset)

    tgt_sd["head.weight"] = w_new
    tgt_sd["head.bias"] = b_new

    voc.load_state_dict(tgt_sd, strict=True)

    # Sanity check forward pass (finite & non-zero N branch)
    with torch.no_grad():
        mel = torch.zeros(1, 24, cfg.n_mels)
        pros = torch.zeros(1, 24, 3)
        ap = torch.full((1, 24, 4), 0.3)
        f0 = torch.full((1, 24), 180.0)
        f0[:, 12:] = 0.0
        vuv = (f0 > 0).float()
        y = voc(mel, prosody=pros, ap_4band=ap, f0_hz=f0, vuv=vuv, seed=0x5853_5235)
        assert torch.isfinite(y).all(), "Warm-started vocoder emitted non-finite samples!"
        rms_v = float(y[0, : 12 * cfg.hop_samples].pow(2).mean().sqrt().item())
        rms_uv = float(y[0, 12 * cfg.hop_samples :].pow(2).mean().sqrt().item())

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "preset": preset,
        "cfg": cfg.to_dict(),
        "model": voc.state_dict(),
        "ema": voc.state_dict(),
        "warmstart_source": str(v4_archive),
        "v3_erb_donor": str(v3_vocos_st) if v3_erb_w is not None else "",
    }
    torch.save(payload, out_p)
    info = {
        "preset": preset,
        "params": voc.num_params(),
        "copied_tensors": len(copied),
        "skipped_v4_tensors": skipped,
        "sanity_rms_voiced": round(rms_v, 5),
        "sanity_rms_unvoiced": round(rms_uv, 5),
        "out": str(out_p),
    }
    print(f"[warmstart-v5] Saved {out_p} | {info}", flush=True)
    return info


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--v4-archive", default="/mnt/xbabe3-external/xsr/v4_0_0_champion_archive.pt")
    ap.add_argument("--v3-vocos", default=str(REPO_ROOT / "models/xsr-v3.0.0-jenny-48k/vocos.int8.safetensors"))
    ap.add_argument("--preset", default="NSF_VOCOS_48K_V5", choices=["NSF_VOCOS_48K_V5", "NSF_VOCOS_48K_V4_NOSMOOTH"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--erb-bias-offset", type=float, default=0.25)
    args = ap.parse_args()
    build_vocoder_warmstart(
        v4_archive=args.v4_archive,
        preset=args.preset,
        out_path=args.out,
        v3_vocos_st=args.v3_vocos,
        erb_bias_offset=args.erb_bias_offset,
    )


if __name__ == "__main__":
    main()
