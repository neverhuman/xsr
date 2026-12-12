#!/usr/bin/env python3
"""Render TTS screen WAVs pairing v6.1 acoustic model with any v6.2 vocoder checkpoint (Arm A or Arm B).

Supports `model_select` (first N clips or all 118) and `controller_dev` (all 119),
writing 48 kHz PCM_16 WAVs + `meta.json` ready for the frozen `/v3` scorer.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "python" / "xsr"))

from xsr.models.acoustic import AcousticConfig, XsrAcousticModel
from xsr.models.vocoder_v62 import (
    ComplexVocos48kV62,
    ComplexVocosV62Config,
    Pqmf4Vocoder48kV62,
    Pqmf4VocoderV62Config,
)
from xsr.models.vocos import VocosConfig, XsrVocos
from xsr.qat import apply_int8_qat


def load_any_vocoder(ckpt_path: str, device: torch.device, use_ema: bool = True) -> torch.nn.Module:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg_d: dict[str, Any] = ck.get("cfg") or ck.get("vocoder_cfg")
    assert isinstance(cfg_d, dict), f"Missing cfg/vocoder_cfg in {ckpt_path}"
    arch_type = cfg_d.get("arch_type", "")
    if arch_type == "complex_vocos_v62":
        valid = {f.name for f in dataclasses.fields(ComplexVocosV62Config)}
        cfg = ComplexVocosV62Config(**{k: v for k, v in cfg_d.items() if k in valid})
        mod: torch.nn.Module = ComplexVocos48kV62(cfg)
    elif arch_type == "pqmf4_v62":
        valid = {f.name for f in dataclasses.fields(Pqmf4VocoderV62Config)}
        d = {k: v for k, v in cfg_d.items() if k in valid}
        for tk in ("upsample_rates", "upsample_kernels", "resblock_kernels"):
            if tk in d and isinstance(d[tk], list):
                d[tk] = tuple(d[tk])
        if "resblock_dilations" in d and isinstance(d["resblock_dilations"], list):
            d["resblock_dilations"] = tuple(tuple(x) for x in d["resblock_dilations"])
        cfg = Pqmf4VocoderV62Config(**d)
        mod = Pqmf4Vocoder48kV62(cfg)
    else:
        valid = {f.name for f in dataclasses.fields(VocosConfig)}
        cfg = VocosConfig(**{k: v for k, v in cfg_d.items() if k in valid})
        mod = XsrVocos(cfg)
    sd = (ck.get("ema") if use_ema else None) or ck.get("vocoder_ema") or ck.get("model")
    assert sd is not None, f"No weights in {ckpt_path}"
    miss, unexp = mod.load_state_dict(sd, strict=True)
    assert not miss and not unexp, f"Strict load failed: {miss}/{unexp}"
    mod.eval().to(device)
    return mod


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--acoustic-ckpt", default="")
    ap.add_argument("--vocoder-ckpt", required=True)
    ap.add_argument("--frozen-mel-dir", default="", help="Optional dir of frozen <uid>.npz files (e.g. v62_gateB/mels/freerun_v61)")
    ap.add_argument("--uids-file", default="", help="Optional explicit newline-delimited UIDs file (e.g. screen30_uids.txt)")
    ap.add_argument("--splits-json", default="")
    ap.add_argument("--align-json", default="")
    ap.add_argument("--manifest-dev", default="")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--split", default="model_select", choices=["model_select", "controller_dev"])
    ap.add_argument("--max-clips", type=int, default=30, help="30 for quick screen, 0 for all clips in split")
    ap.add_argument("--prosody-temp", type=float, default=0.78)
    ap.add_argument("--seed", type=int, default=1000)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--int8-sim", action="store_true", help="Apply Rust-exact INT8 fake-quant (xsr.qat.apply_int8_qat) before rendering")
    args = ap.parse_args()

    t0 = time.time()
    device = torch.device(args.device if (args.device == "cuda" and torch.cuda.is_available()) else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    voc = load_any_vocoder(args.vocoder_ckpt, device=device, use_ema=True)
    if args.int8_sim:
        qnames = apply_int8_qat(voc, is_vocos=True)
        print(f"[tts-screen] Applied Rust-exact INT8 simulation to {len(qnames)} vocoder layers", flush=True)
    dev_rows = {}
    if args.manifest_dev and Path(args.manifest_dev).is_file():
        dev_rows = {
            r["uid"]: r
            for r in (json.loads(ln) for ln in Path(args.manifest_dev).read_text().splitlines() if ln.strip())
        }

    rendered = []
    if args.frozen_mel_dir:
        fdir = Path(args.frozen_mel_dir)
        if args.uids_file:
            uids = [ln.strip() for ln in Path(args.uids_file).read_text().splitlines() if ln.strip()]
        else:
            uids = sorted(p.stem for p in fdir.glob("*.npz"))
        with torch.no_grad():
            for uid in uids:
                with np.load(str(fdir / f"{uid}.npz")) as z:
                    mel_t = torch.from_numpy(z["mel_raw"].astype(np.float32)).unsqueeze(0).to(device)
                    vp = torch.from_numpy(z["prosody"].astype(np.float32)).unsqueeze(0).to(device)
                    va = torch.from_numpy(z["ap_4band"].astype(np.float32)).unsqueeze(0).to(device)
                    f0 = torch.from_numpy(z["f0_hz"].astype(np.float32)).unsqueeze(0).to(device)
                    vuv = torch.from_numpy(z["vuv"].astype(np.float32)).unsqueeze(0).to(device)
                wav = voc(
                    mel_t, prosody=vp, ap_4band=va, f0_hz=f0, vuv=vuv,
                    seed=args.seed, return_result=True,
                ).waveform[0].detach().float().cpu().numpy()
                wav = np.clip(wav, -1.0, 1.0)
                wp = out_dir / f"{uid}.wav"
                sf.write(str(wp), wav, 48_000, subtype="PCM_16")
                rendered.append({"uid": uid, "text": dev_rows.get(uid, {}).get("text", ""), "wav": str(wp), "samples": int(len(wav))})
    else:
        splits = json.loads(Path(args.splits_json).read_text())
        uids = list(splits["splits"][args.split])
        if args.max_clips > 0:
            uids = uids[: args.max_clips]
        align_map = json.loads(Path(args.align_json).read_text())
        ack = torch.load(args.acoustic_ckpt, map_location="cpu", weights_only=False)
        ac = XsrAcousticModel(AcousticConfig.from_dict(ack["cfg"]))
        ac.load_state_dict(ack.get("ema") or ack["model"], strict=True)
        ac.eval().to(device)
        with torch.no_grad():
            for uid in uids:
                ent = align_map.get(uid)
                if not ent or not ent.get("phone_ids"):
                    continue
                p_seq = ent["phone_ids"]
                pt = torch.tensor([p_seq], dtype=torch.long, device=device)
                pl = torch.tensor([len(p_seq)], dtype=torch.long, device=device)
                sp = torch.zeros(1, dtype=torch.long, device=device)
                of = ac(pt, pl, sp, durs_100=None, use_pred_prosody=True, prosody_temp=args.prosody_temp, seed=args.seed)
                cf = min(int(of["mel_raw"].shape[1]), 1200)
                vp = of["vocoder_prosody"][:, :cf].float()
                va = of["vocoder_ap"][:, :cf].float()
                f0 = torch.exp((vp[..., 0] * ac.wh_lf0_std + ac.wh_lf0_mean).clamp(4.1, 6.4))
                vuv = vp[..., 1].clamp(0.0, 1.0)
                wav = voc(
                    of["mel_raw"][:, :cf].float(),
                    prosody=vp, ap_4band=va, f0_hz=f0, vuv=vuv,
                    seed=args.seed, return_result=True,
                ).waveform[0].detach().float().cpu().numpy()
                wav = np.clip(wav, -1.0, 1.0)
                wp = out_dir / f"{uid}.wav"
                sf.write(str(wp), wav, 48_000, subtype="PCM_16")
                rendered.append({"uid": uid, "text": dev_rows.get(uid, {}).get("text", ""), "wav": str(wp), "samples": int(len(wav))})

    meta = {
        "schema": "xsr.v62.tts_screen/v1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "split": ("frozen_mel_dir" if args.frozen_mel_dir else args.split),
        "n_clips": len(rendered),
        "acoustic_ckpt": args.acoustic_ckpt,
        "vocoder_ckpt": args.vocoder_ckpt,
        "frozen_mel_dir": args.frozen_mel_dir,
        "seed": args.seed,
        "prosody_temp": args.prosody_temp,
        "clips": rendered,
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"[tts-screen] Rendered {len(rendered)} clips in {time.time() - t0:.1f}s -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
