"""Export trained XSR Acoustic + Vocos checkpoints to the pure-Rust `xsr-engine` bundle format.

Bundle contract (`xsr.bundle/v1`, mirroring JSR's SHA-256 safetensors contract):
  - `acoustic.fp32.safetensors`  (LayerScale folded into w2/out/pw2; zero runtime overhead)
  - `vocos.fp32.safetensors`     (LayerScale `gamma` folded into ConvNeXt `pw2`)
  - `arch.json`                  full AcousticConfig + VocosConfig + schema version
  - `lexicon.tsv`                optional canonical MFA pronunciation lexicon
  - `MANIFEST.json`              SHA-256 checksum & byte size for every file in the bundle

`xsr prepare-int8` in Rust quantizes all eligible linear layers offline into per-row centered
`PackedI8` (`acoustic.int8.safetensors` + `vocos.int8.safetensors`), or `--int8` exports them directly.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil

import torch
from safetensors.torch import save_file

from xsr.models.acoustic import AcousticConfig, XsrAcousticModel
from xsr.models.vocos import VocosConfig, XsrVocos

SCHEMA = "xsr.bundle/v1"


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while chunk := fh.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def fold_conformer_layerscale(sd: dict[str, torch.Tensor], prefix: str) -> dict[str, torch.Tensor]:
    """Fold `ls_ff1`, `ls_att`, `ls_conv`, `ls_ff2` into the preceding Linear weight & bias."""
    out = {k: v.detach().float().cpu().contiguous() for k, v in sd.items()}
    ls_map = [
        ("ls_ff1", "ff1.w2"),
        ("ls_att", "att.out"),
        ("ls_conv", "conv.pw2"),
        ("ls_ff2", "ff2.w2"),
    ]
    keys = list(out.keys())
    for k in keys:
        if not k.startswith(prefix):
            continue
        for ls_name, lin_name in ls_map:
            suffix = f".{ls_name}"
            if k.endswith(suffix):
                base = k[: -len(suffix)]
                scale = out.pop(k)
                wk = f"{base}.{lin_name}.weight"
                bk = f"{base}.{lin_name}.bias"
                if wk in out:
                    out[wk] = (out[wk] * scale[:, None]).contiguous()
                if bk in out:
                    out[bk] = (out[bk] * scale).contiguous()
    return out


def fold_vocos_layerscale(sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Fold CausalConvNeXtBlock `gamma` into `pw2.weight` and `pw2.bias`."""
    out = {k: v.detach().float().cpu().contiguous() for k, v in sd.items()}
    for k in list(out.keys()):
        if k.endswith(".gamma"):
            base = k[: -len(".gamma")]
            scale = out.pop(k)
            wk = f"{base}.pw2.weight"
            bk = f"{base}.pw2.bias"
            if wk in out:
                out[wk] = (out[wk] * scale[:, None]).contiguous()
            if bk in out:
                out[bk] = (out[bk] * scale).contiguous()
    return out


def export_bundle(
    acoustic: XsrAcousticModel,
    vocos: XsrVocos,
    out_dir: str,
    lexicon_path: str | None = None,
) -> dict:
    os.makedirs(out_dir, exist_ok=True)
    ac_sd = fold_conformer_layerscale(acoustic.state_dict(), "text_encoder.")
    ac_sd = fold_conformer_layerscale(ac_sd, "decoder.")
    voc_sd = fold_vocos_layerscale(vocos.state_dict())

    ac_file = os.path.join(out_dir, "acoustic.fp32.safetensors")
    voc_file = os.path.join(out_dir, "vocos.fp32.safetensors")
    save_file(ac_sd, ac_file)
    save_file(voc_sd, voc_file)

    arch = {
        "schema": SCHEMA,
        "folded_layerscale": True,
        "acoustic": acoustic.cfg.to_dict(),
        "vocos": vocos.cfg.to_dict(),
    }
    arch_file = os.path.join(out_dir, "arch.json")
    with open(arch_file, "w", encoding="utf-8") as fh:
        json.dump(arch, fh, indent=2, sort_keys=True)

    files = ["arch.json", "acoustic.fp32.safetensors", "vocos.fp32.safetensors"]
    if lexicon_path and os.path.exists(lexicon_path):
        shutil.copy2(lexicon_path, os.path.join(out_dir, "lexicon.tsv"))
        files.append("lexicon.tsv")

    manifest = {
        "schema": SCHEMA,
        "precision": "fp32",
        "files": {
            fn: {
                "bytes": os.path.getsize(os.path.join(out_dir, fn)),
                "sha256": sha256_file(os.path.join(out_dir, fn)),
            }
            for fn in files
        },
    }
    with open(os.path.join(out_dir, "MANIFEST.json"), "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2, sort_keys=True)
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--acoustic-ckpt", default="")
    ap.add_argument("--vocoder-ckpt", default="")
    ap.add_argument("--e2e-ckpt", default="")
    ap.add_argument("--lexicon", default="")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    if a.e2e_ckpt:
        ck = torch.load(a.e2e_ckpt, map_location="cpu", weights_only=False)
        if "acoustic_cfg" in ck and "vocos_cfg" in ck:
            ac_cfg_d, voc_cfg_d = ck["acoustic_cfg"], ck["vocos_cfg"]
            ac_sd, voc_sd = ck["acoustic"], ck["vocos"]
        elif "cfg" in ck and "acoustic_cfg" in ck["cfg"] and "vocos_cfg" in ck["cfg"]:
            ac_cfg_d, voc_cfg_d = ck["cfg"]["acoustic_cfg"], ck["cfg"]["vocos_cfg"]
            src = ck.get("ema", ck["model"])
            ac_sd = {k[len("acoustic.") :]: v for k, v in src.items() if k.startswith("acoustic.")}
            voc_sd = {k[len("vocos.") :]: v for k, v in src.items() if k.startswith("vocos.")}
        else:
            raise ValueError(f"Unrecognized e2e checkpoint keys: {sorted(ck.keys())}")
        ac = XsrAcousticModel(AcousticConfig.from_dict(ac_cfg_d)).eval()
        ac.load_state_dict(ac_sd)
        voc = XsrVocos(VocosConfig(**voc_cfg_d)).eval()
        voc.load_state_dict(voc_sd)
    else:
        if not a.acoustic_ckpt or not a.vocoder_ckpt:
            raise ValueError("pass either --e2e-ckpt or both --acoustic-ckpt and --vocoder-ckpt")
        ack = torch.load(a.acoustic_ckpt, map_location="cpu", weights_only=False)
        vck = torch.load(a.vocoder_ckpt, map_location="cpu", weights_only=False)
        ac = XsrAcousticModel(AcousticConfig.from_dict(ack["cfg"])).eval()
        ac.load_state_dict(ack.get("ema", ack["model"]))
        voc = XsrVocos(VocosConfig(**vck["cfg"])).eval()
        voc.load_state_dict(vck.get("gen_ema", vck.get("gen", vck.get("ema", vck.get("model")))))

    manifest = export_bundle(ac, voc, a.out, lexicon_path=a.lexicon or None)
    print(f"[export] Wrote {SCHEMA} bundle -> {a.out}")
    for fn, meta in manifest["files"].items():
        print(f"  {fn:30s} {meta['bytes']:10d} B  sha256={meta['sha256'][:16]}...")


if __name__ == "__main__":
    main()
