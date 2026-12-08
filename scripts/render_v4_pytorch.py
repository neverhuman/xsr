#!/usr/bin/env python3
"""Render a manifest split with the PyTorch v4 models (FP32), for evaluation.

Two conditions per item, both on the tokens the recording was aligned with:
  copy    vocoder only: the recording's mel, F0, voicing, energy, aperiodicity -> waveform
  free    acoustic model free-running (`forward_closed_loop`) -> vocoder; one file per seed

Writes <out>/copy/<uid>.wav, <out>/free_s<seed>/<uid>.wav, <out>/human/<uid>.wav (the recording,
linked or copied), and <out>/render.json (checkpoints, items, seeds). Resumable: existing files
are skipped.

  python scripts/render_v4_pytorch.py --repo /home/ubuntu/xsr --acoustic <pt> --vocoder <pt> \
      --cache <v4 cache> --split dev --seeds 3 --out <dir>
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch


def _remap(path: str, cache: str) -> str:
    if os.path.exists(path):
        return path
    i = path.find("/cache/")
    return os.path.join(cache, path[i + len("/cache/"):]) if i >= 0 else path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--acoustic", required=True)
    ap.add_argument("--vocoder", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--split", default="dev")
    ap.add_argument("--preset", default="XSR_V4_48K_STUDIO")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    sys.path.insert(0, str(Path(args.repo) / "python" / "xsr"))
    import soundfile as sf
    from xsr.models.acoustic import ACOUSTIC_PRESETS, XsrAcousticModel
    from xsr.models.vocos import VOCOS_PRESETS, VocosConfig, XsrVocos

    cache = Path(args.cache)
    cmvn = json.loads((cache / "cmvn_48k.json").read_text())
    wh = cmvn["prosody_whitening"]
    mean, istd = torch.tensor(cmvn["mean"], dtype=torch.float32), torch.tensor(cmvn["istd"], dtype=torch.float32)

    ac = XsrAcousticModel(ACOUSTIC_PRESETS[args.preset])
    ck = torch.load(args.acoustic, map_location="cpu", weights_only=False)
    miss, unexp = ac.load_state_dict(ck.get("ema", ck.get("acoustic", ck.get("model", ck))), strict=False)
    ac.set_cmvn(mean, istd)
    ac.set_prosody_whitening(wh)
    ac.eval()
    vck = torch.load(args.vocoder, map_location="cpu", weights_only=False)
    vcfg_d = vck.get("vocoder_cfg", vck.get("cfg"))
    voc = XsrVocos(VocosConfig(**vcfg_d) if vcfg_d is not None else VOCOS_PRESETS["NSF_VOCOS_48K_V4"])
    vmiss, vunexp = voc.load_state_dict(vck.get("vocoder_ema", vck.get("vocoder", vck.get("ema", vck.get("model", vck)))), strict=False)
    voc.set_cmvn(mean, istd)
    voc.eval()
    print(f"acoustic missing={len(miss)} unexpected={len(unexp)} | vocoder missing={len(vmiss)} unexpected={len(vunexp)} "
          f"step={vck.get('step')}", flush=True)

    rows = [json.loads(l) for l in open(cache / f"manifest_{args.split}.jsonl")]
    if args.limit:
        rows = rows[: args.limit]
    align = json.load(open(cache / "align_v4.json"))
    out = Path(args.out)
    for d in ["copy", "human"] + [f"free_s{s}" for s in range(args.seeds)]:
        (out / d).mkdir(parents=True, exist_ok=True)

    def save(path: Path, wav: torch.Tensor) -> None:
        y = wav.detach().float().reshape(-1).clamp(-1.0, 1.0).numpy()
        sf.write(str(path), y, 48000, subtype="PCM_24")

    done = []
    for n, r in enumerate(rows):
        uid = r["uid"]
        a = align.get(uid)
        if a is None:
            continue
        hp = out / "human" / f"{uid}.wav"
        if not hp.exists():
            y, sr = sf.read(_remap(r["wav_path"], str(cache)), dtype="float32")
            assert sr == 48000
            sf.write(str(hp), y, sr, subtype="PCM_24")
        cp = out / "copy" / f"{uid}.wav"
        if not cp.exists():
            z = np.load(_remap(r["feat_path"], str(cache)))
            t = lambda k: torch.from_numpy(z[k].astype(np.float32))[None]
            pros = torch.stack([t("log_f0_z")[0], t("vuv")[0], t("log_e_z")[0]], dim=-1)[None]
            with torch.no_grad():
                w = voc(t("mel"), prosody=pros, ap_4band=t("ap_4band"), f0_hz=t("f0_hz"), vuv=t("vuv").clamp(0, 1))
            save(cp, w)
        ids = torch.tensor([a["phone_ids"]], dtype=torch.long)
        for s in range(args.seeds):
            fp = out / f"free_s{s}" / f"{uid}.wav"
            if fp.exists():
                continue
            torch.manual_seed(1000 * s + n)
            with torch.no_grad():
                o = ac.forward_closed_loop(ids, torch.tensor([ids.shape[1]]), torch.zeros(1, dtype=torch.long))
                T = int(o["len_100"][0])
                vp = o["vocoder_prosody"][:, :T]
                f0 = torch.exp((vp[..., 0].float() * ac.wh_lf0_std + ac.wh_lf0_mean).clamp(4.1, 6.4))
                w = voc(o["mel_raw"][:, :T], prosody=vp, ap_4band=o["vocoder_ap"][:, :T] if "vocoder_ap" in o else None,
                        f0_hz=f0, vuv=vp[..., 1].float().clamp(0, 1))
            save(fp, w)
        done.append(uid)
        if (n + 1) % 20 == 0:
            print(f"  {n + 1}/{len(rows)}", flush=True)
    (out / "render.json").write_text(json.dumps({"acoustic": args.acoustic, "vocoder": args.vocoder, "vocoder_step": vck.get("step"),
                                                 "split": args.split, "seeds": args.seeds, "uids": done}, indent=1))
    print(f"rendered {len(done)} items -> {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
