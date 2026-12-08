#!/usr/bin/env python3
"""Surgically warm-start XSR v4.0.0 (NSF_VOCOS_48K_V4 + XSR_V4_48K_STUDIO) from shipped v3.0.0!

Transfers:
  1. Vocoder (`models/xsr-v3.0.0-jenny-48k/vocos.fp32.safetensors` -> `NSF_VOCOS_48K_V4`):
     - 76/76 backbone tensors exact 1:1 FP32 copy (`in_conv`, `in_norm`, `exc_in`, `exc_mid`,
       `blocks.0..7.{dw,norm,pw1,pw2}`, `final_norm`).
     - Restores `blocks.0..7.gamma = ones` (exact mathematical inverse of `folded_layerscale`).
     - Surgically slice-maps `head.{weight,bias}` (`2812 -> 3168`):
         * `t_a[0:683]`, `t_b[0:683]`: exact 1:1 copy (0..16 kHz); `[683:768]` zero-init.
         * `m_re[0:683]`, `m_im[0:683]`: calibrated directional copy (auto-calibrated against
           real Jenny dev utterances to minimize Step-0 multi-scale mel L1 under v4's
           `exp(r - 1.5)` harmonic gain nonlinearity!); `[683:768]` zero-init.
         * `g_erb` (`80 -> 96` ERB bands): 1D linear interpolation + `-1.5` bias shift
           matching `softplus(x - 3.5)*0.25 -> softplus(x - 2.0)*0.30`.
     - Leaves new v4-only residuals (`burst_head`, `glottal_mod_head`, `room_floor_log`,
       `ap_alpha_raw`) at neutral/zero-residual initialization.

  2. Acoustic (`models/xsr-v3.0.0-jenny-48k/acoustic.int8.safetensors` -> `XSR_V4_48K_STUDIO`):
     - Exact INT8 -> FP32 per-row dequantization (`q * scale`, preserving Conv1d 3D shapes).
     - Copies 94.5% of params (`spk_emb`, `text_encoder.*`, `dur_flow.*`, `lr.*`,
       `prosody_proj.*`, `decoder.*`, `up_stem.*`) 1:1 in FP32.
     - Restores all 56 `ls_{ff1,att,conv,ff2} = ones` (exact inverse of `folded_layerscale`).
     - Copies `phone_emb[0:89]` verbatim and initializes v4 tokens `[89:96]` from their
       closest trained semantic twins (`BREATH_SOFT <- BREATH`, `B_COLON <- B_SEMI`,
       `LIST_ITEM <- B_COMMA`, `EMPH <- EXCLAMATION`, `CONTRAST <- B_COMMA`,
       `QUOTE_OPEN/CLOSE <- PT_DECL`) + `N(0, 0.02)`.
     - Intentionally resets `prosody_flow.*` (fresh whitened `N(0,1)` coordinate system with
       68.7% F0 gradient share!) and `flow_refiner.*` (`192x4` Shortcut Flow + Acoustic FiLM
       with small-init `out_proj`), while `bidir_clause_enc` and `clause_plan_flow` start as
       zero-initialized exact identity residuals!
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from safetensors.torch import load_file

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python", "xsr"))

from xsr.audio_profile import V2_48K
from xsr.export import export_bundle
from xsr.g2p import (
    B_COLON_ID,
    B_COMMA_ID,
    B_SEMI_ID,
    BREATH_ID,
    BREATH_SOFT_ID,
    CONTRAST_ID,
    EMPH_ID,
    EXCLAMATION_ID,
    LIST_ITEM_ID,
    PT_DECL_ID,
    QUOTE_CLOSE_ID,
    QUOTE_OPEN_ID,
)
from xsr.models.acoustic import ACOUSTIC_PRESETS, XsrAcousticModel
from xsr.models.vocos import VOCOS_PRESETS, MultiScaleMelLoss, XsrVocos


def dequantize_safetensors_to_fp32(path: str, target_sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Load an FP32 or Rust-packed INT8 safetensors file and dequantize all `.q`/`.scale` tensors to FP32."""
    raw = load_file(path)
    out: dict[str, torch.Tensor] = {}
    q_bases = [k[:-2] for k in raw if k.endswith(".q")]
    for base in q_bases:
        q = raw[f"{base}.q"].float()
        s = raw[f"{base}.scale"].float()
        w_key = f"{base}.weight"
        out_ch = s.numel()
        in_flat = q.numel() // max(1, out_ch)
        if w_key in target_sd and target_sd[w_key].ndim == 3:
            shape3 = tuple(target_sd[w_key].shape)
            if shape3[0] == out_ch and shape3[1] * shape3[2] == in_flat:
                out[w_key] = (q.view(shape3) * s.view(out_ch, 1, 1)).contiguous()
                continue
        out[w_key] = (q.view(out_ch, in_flat) * s.view(out_ch, 1)).contiguous()
    for k, v in raw.items():
        if k.endswith(".q") or k.endswith(".scale") or k.endswith(".wsum"):
            continue
        out[k] = v.float().contiguous()
    return out


def _apply_vocoder_head_transplant(
    voc: XsrVocos,
    v3_hw: torch.Tensor,
    v3_hb: torch.Tensor,
    m_scale: float,
    m_bias_shift: float = 0.0,
) -> None:
    """Surgically map v3 `head` (2812, 256) into v4 `head` (3168, 256)."""
    hb3, erb3 = 683, 80
    hb4, erb4 = voc.harm_bins, voc.n_erb_noise
    assert v3_hw.shape == (4 * hb3 + erb3, voc.head.weight.shape[1]), f"unexpected v3 head shape {v3_hw.shape}"
    assert voc.head.weight.shape == (4 * hb4 + erb4, voc.head.weight.shape[1])

    w4 = torch.zeros_like(voc.head.weight)
    b4 = torch.zeros_like(voc.head.bias)

    # 1. Transient residual t_a, t_b: exact 1:1 on 0..16 kHz (0..683); zero on 16..18 kHz
    w4[0:hb3] = v3_hw[0:hb3]
    b4[0:hb3] = v3_hb[0:hb3]
    w4[hb4 : hb4 + hb3] = v3_hw[hb3 : 2 * hb3]
    b4[hb4 : hb4 + hb3] = v3_hb[hb3 : 2 * hb3]

    # 2. Harmonic complex filter m_re, m_im: calibrated directional copy on 0..683
    w4[2 * hb4 : 2 * hb4 + hb3] = v3_hw[2 * hb3 : 3 * hb3] * float(m_scale)
    b4[2 * hb4 : 2 * hb4 + hb3] = v3_hb[2 * hb3 : 3 * hb3] * float(m_scale) + float(m_bias_shift)
    w4[3 * hb4 : 3 * hb4 + hb3] = v3_hw[3 * hb3 : 4 * hb3] * float(m_scale)
    b4[3 * hb4 : 3 * hb4 + hb3] = v3_hb[3 * hb3 : 4 * hb3] * float(m_scale)

    # 3. ERB noise gains: 1D linear interpolation 80 -> 96 + bias shift (-1.5)
    #    v3: softplus(raw - 3.5) * 0.25  vs  v4: softplus(raw - 2.0) * 0.30
    w_erb3 = v3_hw[4 * hb3 : 4 * hb3 + erb3].transpose(0, 1).unsqueeze(0)  # [1, C, 80]
    w_erb4 = F.interpolate(w_erb3, size=erb4, mode="linear", align_corners=True).squeeze(0).transpose(0, 1)
    b_erb3 = v3_hb[4 * hb3 : 4 * hb3 + erb3].view(1, 1, erb3)
    b_erb4 = F.interpolate(b_erb3, size=erb4, mode="linear", align_corners=True).view(erb4) - 1.5
    w4[4 * hb4 : 4 * hb4 + erb4] = w_erb4
    b4[4 * hb4 : 4 * hb4 + erb4] = b_erb4

    with torch.no_grad():
        voc.head.weight.copy_(w4)
        voc.head.bias.copy_(b4)


def _eval_vocoder_mel_l1(
    voc: XsrVocos,
    samples: list[dict[str, torch.Tensor]],
    ms_mel: MultiScaleMelLoss,
) -> float:
    voc.eval()
    errs = []
    with torch.no_grad():
        for s in samples:
            wav_hat = voc(s["mel"], prosody=s["pros"], f0_hz=s["f0"], vuv=s["vuv"], ap_4band=s["ap"])
            n = min(wav_hat.shape[-1], s["wav"].shape[-1])
            errs.append(float(ms_mel(wav_hat[:, :n], s["wav"][:, :n]).item()))
    return float(np.mean(errs))


def load_dev_samples(
    cache_dir: Path, cmvn: dict, max_utts: int = 4, crop_frames: int = 160
) -> list[dict[str, torch.Tensor]]:
    """Load a few real Jenny 48 kHz dev utterances for Step-0 calibration & verification."""
    man = cache_dir / "manifest_dev.jsonl"
    if not man.exists():
        return []
    wh = cmvn["prosody_whitening"]
    lf0_m, lf0_s = float(wh["log_f0_mean"]), float(wh["log_f0_std"])
    le_m, le_s = float(wh["log_e_mean"]), float(wh["log_e_std"])
    samples = []
    for line in man.read_text(encoding="utf-8").splitlines():
        if len(samples) >= max_utts:
            break
        r = json.loads(line)
        fp = cache_dir / r["feat_path"]
        wp = cache_dir / r["wav_path"]
        if not (fp.exists() and wp.exists()):
            continue
        d = np.load(fp)
        mel = d["mel"].astype(np.float32)
        T = min(len(mel), crop_frames)
        T = (T // 4) * 4
        if T < 64:
            continue
        mel = mel[:T]
        f0 = d["f0_hz"].astype(np.float32)[:T]
        vuv = d["vuv"].astype(np.float32)[:T]
        ap = d["ap_4band"].astype(np.float32)[:T]
        lf0_z = ((d["log_f0_hz"].astype(np.float32)[:T] - lf0_m) / max(lf0_s, 1e-4)) * vuv
        le_z = (d["log_e_raw"].astype(np.float32)[:T] - le_m) / max(le_s, 1e-4)
        pros = np.stack([lf0_z, vuv, le_z], axis=-1)
        wav, _ = sf.read(str(wp), dtype="float32")
        need = (T - 1) * 480 + 1920
        if len(wav) < need:
            wav = np.pad(wav, (0, need - len(wav)))
        wav = wav[:need]
        samples.append({
            "uid": r["uid"],
            "mel": torch.from_numpy(mel).unsqueeze(0),
            "pros": torch.from_numpy(pros).unsqueeze(0),
            "f0": torch.from_numpy(f0).unsqueeze(0),
            "vuv": torch.from_numpy(vuv).unsqueeze(0),
            "ap": torch.from_numpy(ap).unsqueeze(0),
            "wav": torch.from_numpy(wav).unsqueeze(0),
        })
    return samples


def transplant_vocoder(
    v3_dir: Path,
    cmvn: dict,
    dev_samples: list[dict[str, torch.Tensor]],
) -> tuple[XsrVocos, dict]:
    v3_arch = json.loads((v3_dir / "arch.json").read_text(encoding="utf-8"))
    folded_ls = bool(v3_arch.get("folded_layerscale", False))
    v3_voc_path = v3_dir / "vocos.fp32.safetensors"
    v3_sd = load_file(str(v3_voc_path))

    cfg = VOCOS_PRESETS["NSF_VOCOS_48K_V4"]
    voc_rand = XsrVocos(cfg).eval()
    voc_rand.set_cmvn(torch.tensor(cmvn["mean"], dtype=torch.float32), torch.tensor(cmvn["istd"], dtype=torch.float32))

    voc = XsrVocos(cfg).eval()
    v4_sd = voc.state_dict()
    transferred_keys: list[str] = []
    exact_params = 0
    total_params = sum(p.numel() for p in voc.parameters())

    with torch.no_grad():
        for k, t in v4_sd.items():
            if k in ("head.weight", "head.bias", "cmvn.mean", "cmvn.istd", "inv_cmvn.mean", "inv_cmvn.std"):
                continue
            if k in v3_sd and tuple(v3_sd[k].shape) == tuple(t.shape):
                t.copy_(v3_sd[k].to(t.dtype))
                transferred_keys.append(k)
                if k in dict(voc.named_parameters()):
                    exact_params += t.numel()
        if folded_ls:
            for i, blk in enumerate(voc.blocks):
                if hasattr(blk, "gamma") and blk.gamma is not None:
                    blk.gamma.fill_(1.0)
                    transferred_keys.append(f"blocks.{i}.gamma(ones_unfold)")

        # Neutral / zero-residual init on v4-only modules
        if voc.glottal_mod_head is not None:
            voc.glottal_mod_head.weight.zero_()
            voc.glottal_mod_head.bias.zero_()
            voc.glottal_mod_head.bias[0].fill_(-3.0)  # small initial glottal noise mod
        if voc.burst_head is not None:
            voc.burst_head.weight.zero_()
            voc.burst_head.bias.zero_()
            voc.burst_head.bias[0].fill_(-4.0)  # gate ~0.018 at Step 0
        if voc.room_floor_log is not None:
            voc.room_floor_log.fill_(-8.5)  # ~ -74 dBFS Jenny studio room tone
        if voc.ap_alpha_raw is not None:
            voc.ap_alpha_raw.zero_()

    voc.set_cmvn(torch.tensor(cmvn["mean"], dtype=torch.float32), torch.tensor(cmvn["istd"], dtype=torch.float32))

    # Calibrate harmonic filter scale on real Jenny dev utterances (if available)
    best_scale = 0.65
    best_l1 = float("nan")
    rand_l1 = float("nan")
    if dev_samples:
        ms_mel = MultiScaleMelLoss(V2_48K)
        rand_l1 = _eval_vocoder_mel_l1(voc_rand, dev_samples, ms_mel)
        best_l1 = 1e9
        for sc in [0.35, 0.50, 0.65, 0.85, 1.00, 1.25]:
            _apply_vocoder_head_transplant(voc, v3_sd["head.weight"], v3_sd["head.bias"], m_scale=sc)
            l1 = _eval_vocoder_mel_l1(voc, dev_samples, ms_mel)
            print(f"  [Vocos head cal] m_scale={sc:.2f} -> Step-0 ms_mel_l1={l1:.4f} (rand={rand_l1:.4f})", flush=True)
            if l1 < best_l1:
                best_l1 = l1
                best_scale = sc
    _apply_vocoder_head_transplant(voc, v3_sd["head.weight"], v3_sd["head.bias"], m_scale=best_scale)
    transferred_keys.extend(["head.weight(sliced_683+erb80->96)", "head.bias(sliced_683+erb80->96)"])

    # Count surgically transplanted head rows (4*683 + 80 = 2812 rows * 256 + 2812 bias)
    head_transferred = 2812 * voc.head.weight.shape[1] + 2812
    pct = 100.0 * (exact_params + head_transferred) / max(1, total_params)
    report = {
        "total_params": total_params,
        "transferred_params": exact_params + head_transferred,
        "transferred_pct": round(pct, 2),
        "folded_layerscale_restored": folded_ls,
        "head_m_scale": best_scale,
        "step0_ms_mel_l1": round(best_l1, 4) if np.isfinite(best_l1) else None,
        "rand_ms_mel_l1": round(rand_l1, 4) if np.isfinite(rand_l1) else None,
        "transferred_keys": transferred_keys,
    }
    return voc, report


def transplant_acoustic(
    v3_dir: Path,
    cmvn: dict,
) -> tuple[XsrAcousticModel, dict]:
    v3_arch = json.loads((v3_dir / "arch.json").read_text(encoding="utf-8"))
    folded_ls = bool(v3_arch.get("folded_layerscale", False))
    ac_path = v3_dir / "acoustic.fp32.safetensors"
    if not ac_path.exists():
        ac_path = v3_dir / "acoustic.int8.safetensors"

    cfg = ACOUSTIC_PRESETS["XSR_V4_48K_STUDIO"]
    ac = XsrAcousticModel(cfg).eval()
    v4_sd = ac.state_dict()
    v3_sd = dequantize_safetensors_to_fp32(str(ac_path), v4_sd)

    # Modules intentionally kept fresh in v4:
    # - prosody_flow.*: switched to whitened N(0,1) coords with 68.7% F0 gradient share!
    # - flow_refiner.*: upgraded to 192x4 dilated Shortcut Self-Consistency Flow + Acoustic FiLM!
    # - bidir_clause_enc.* & clause_plan_flow.*: new v4 zero-residual modules!
    skip_prefixes = ("prosody_flow.", "flow_refiner.", "bidir_clause_enc.", "clause_plan_flow.")

    transferred_keys: list[str] = []
    exact_params = 0
    total_params = sum(p.numel() for p in ac.parameters())
    named_params = dict(ac.named_parameters())

    with torch.no_grad():
        for k, t in v4_sd.items():
            if k.startswith(skip_prefixes):
                continue
            if k in ("phone_emb.weight", "cmvn.mean", "cmvn.istd", "inv_cmvn.mean", "inv_cmvn.std"):
                continue
            if k in v3_sd and tuple(v3_sd[k].shape) == tuple(t.shape):
                t.copy_(v3_sd[k].to(t.dtype))
                transferred_keys.append(k)
                if k in named_params:
                    exact_params += t.numel()

        # Exact inverse of fold_conformer_layerscale: set ls_ff1/att/conv/ff2 = 1.0!
        if folded_ls:
            ls_count = 0
            for k, p in ac.named_parameters():
                if (k.startswith("text_encoder.") or k.startswith("decoder.")) and (
                    k.endswith(".ls_ff1") or k.endswith(".ls_att") or k.endswith(".ls_conv") or k.endswith(".ls_ff2")
                ):
                    p.fill_(1.0)
                    ls_count += 1
                    transferred_keys.append(f"{k}(ones_unfold)")
            print(f"  [Acoustic] Restored {ls_count} folded LayerScale vectors to 1.0!", flush=True)

        # Phone embeddings: exact copy [0:89], semantic twin init [89:96]
        v3_emb = v3_sd["phone_emb.weight"]
        n_v3 = v3_emb.shape[0]
        assert n_v3 == 89 and ac.phone_emb.weight.shape[0] == 96
        ac.phone_emb.weight[:n_v3].copy_(v3_emb)
        exact_params += v3_emb.numel()
        transferred_keys.append("phone_emb.weight[0:89]")

        gen = torch.Generator().manual_seed(20260401)
        proto_map = {
            QUOTE_OPEN_ID: PT_DECL_ID,
            QUOTE_CLOSE_ID: PT_DECL_ID,
            B_COLON_ID: B_SEMI_ID,
            LIST_ITEM_ID: B_COMMA_ID,
            EMPH_ID: EXCLAMATION_ID,
            CONTRAST_ID: B_COMMA_ID,
            BREATH_SOFT_ID: BREATH_ID,
        }
        for new_id, src_id in proto_map.items():
            noise = torch.randn(ac.phone_emb.weight.shape[1], generator=gen) * 0.02
            ac.phone_emb.weight[new_id].copy_(v3_emb[src_id] + noise)

        # Keep Shortcut FlowRefiner out_proj tiny at Step 0 so up_stem.mel_proj dominates initially
        if ac.flow_refiner is not None:
            ac.flow_refiner.out_proj.weight.mul_(0.05)
            ac.flow_refiner.out_proj.bias.zero_()

    ac.set_cmvn(torch.tensor(cmvn["mean"], dtype=torch.float32), torch.tensor(cmvn["istd"], dtype=torch.float32))
    ac.set_prosody_whitening(cmvn["prosody_whitening"])

    pct = 100.0 * exact_params / max(1, total_params)
    report = {
        "source_file": str(ac_path),
        "total_params": total_params,
        "transferred_params": exact_params,
        "transferred_pct": round(pct, 2),
        "folded_layerscale_restored": folded_ls,
        "fresh_modules": ["prosody_flow", "flow_refiner", "bidir_clause_enc", "clause_plan_flow"],
        "transferred_key_count": len(transferred_keys),
    }
    return ac, report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--v3-bundle", default="models/xsr-v3.0.0-jenny-48k")
    ap.add_argument("--cmvn", required=True)
    ap.add_argument("--cache-dir", default="", help="Optional v4 cache dir for Step-0 Jenny dev calibration")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--export-smoke-bundle", default="", help="Optional path to export Step-0 v4 FP32 bundle")
    ap.add_argument("--lexicon", default="")
    ap.add_argument("--oov-g2p", default="")
    args = ap.parse_args()

    v3_dir = Path(args.v3_bundle)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cmvn = json.loads(Path(args.cmvn).read_text(encoding="utf-8"))

    dev_samples = load_dev_samples(Path(args.cache_dir), cmvn) if args.cache_dir else []
    print(f"[WarmStart v3->v4] Source={v3_dir} | dev_cal_samples={len(dev_samples)}", flush=True)

    voc, voc_rep = transplant_vocoder(v3_dir, cmvn, dev_samples)
    ac, ac_rep = transplant_acoustic(v3_dir, cmvn)

    # Check every parameter is finite
    for name, mod in [("vocoder", voc), ("acoustic", ac)]:
        for k, p in mod.named_parameters():
            assert torch.isfinite(p).all(), f"Non-finite parameter in {name}.{k}!"

    voc_out = out_dir / "v4_vocoder_from_v3.pt"
    ac_out = out_dir / "v4_acoustic_from_v3.pt"
    torch.save({
        "model": voc.state_dict(),
        "ema": voc.state_dict(),
        "cfg": voc.cfg.to_dict(),
        "warmstart_source": str(v3_dir),
        "warmstart_report": voc_rep,
    }, voc_out)
    torch.save({
        "acoustic": ac.state_dict(),
        "ema": ac.state_dict(),
        "cfg": ac.cfg.to_dict(),
        "warmstart_source": str(v3_dir),
        "warmstart_report": ac_rep,
    }, ac_out)

    summary = {"vocoder": voc_rep, "acoustic": ac_rep}
    (out_dir / "warmstart_report.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n=== Warm-Start v3 -> v4 Summary ===", flush=True)
    print(f"  Vocoder : {voc_rep['transferred_params']/1e6:.3f}M / {voc_rep['total_params']/1e6:.3f}M "
          f"({voc_rep['transferred_pct']:.2f}%) | m_scale={voc_rep['head_m_scale']} | "
          f"Step-0 ms_mel_l1={voc_rep['step0_ms_mel_l1']} (rand={voc_rep['rand_ms_mel_l1']})", flush=True)
    print(f"  Acoustic: {ac_rep['transferred_params']/1e6:.3f}M / {ac_rep['total_params']/1e6:.3f}M "
          f"({ac_rep['transferred_pct']:.2f}%) | fresh={ac_rep['fresh_modules']}", flush=True)
    print(f"  Saved   : {voc_out}\n            {ac_out}", flush=True)

    # Save 1 Step-0 copy-synth WAV sample if dev samples exist
    if dev_samples:
        s0 = dev_samples[0]
        with torch.no_grad():
            w0 = voc(s0["mel"], prosody=s0["pros"], f0_hz=s0["f0"], vuv=s0["vuv"], ap_4band=s0["ap"])[0].cpu().numpy()
        sf.write(str(out_dir / "step0_vocoder_copysynth.wav"), np.clip(w0, -0.99, 0.99), 48_000, subtype="PCM_16")
        print(f"  Sample  : {out_dir / 'step0_vocoder_copysynth.wav'}", flush=True)

    if args.export_smoke_bundle:
        post = {
            "hpf_hz": 68.0,
            "voice_gain_db": 0.0,
            "limiter_ceiling_dbtp": -1.5,
            "fade_in_ms": 6.0,
            "fade_out_ms": 25.0,
            "tpdf_dither": True,
        }
        catalog = {
            "default": "jenny",
            "voices": [{"id": "jenny", "name": "Jenny (Studio 48 kHz)", "speaker": 0}],
        }
        export_bundle(
            ac, voc, args.export_smoke_bundle,
            lexicon_path=args.lexicon if args.lexicon and os.path.exists(args.lexicon) else None,
            oov_g2p_path=args.oov_g2p if args.oov_g2p and os.path.exists(args.oov_g2p) else None,
            voice_catalog=catalog,
            post=post,
        )
        print(f"  Bundle  : {args.export_smoke_bundle}", flush=True)


if __name__ == "__main__":
    main()
