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
import re
import shutil

import torch
from safetensors.torch import save_file

from xsr.models.acoustic import AcousticConfig, XsrAcousticModel
from xsr.models.vocos import VocosConfig, XsrVocos

SCHEMA = "xsr.bundle/v1"
SCHEMA_V2 = "xsr.bundle/v2"
SCHEMA_V3 = "xsr.bundle/v3"
SCHEMA_V4 = "xsr.bundle/v4"
SCHEMA_V5 = "xsr.bundle/v5"
SCHEMA_V6 = "xsr.bundle/v6"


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
    oov_g2p_path: str | None = None,
    voice_catalog: dict | None = None,
    provenance: dict | None = None,
    post: dict | None = None,
) -> dict:
    if acoustic.cfg.n_mels != vocos.cfg.n_mels:
        raise ValueError("acoustic and vocoder mel dimensions must match")
    is_v6 = bool(
        getattr(vocos.cfg, "source_true_v6", False)
        or getattr(vocos.cfg, "lookahead_blocks", 0) > 0
        or getattr(vocos.cfg, "exc_stride", 1) > 1
        or getattr(acoustic.cfg, "learned_rate_elastic", False)
        or getattr(acoustic.cfg, "refiner_lookahead", 0) > 0
        or getattr(acoustic.cfg, "breath_timbre_dim", 0) > 0
    )
    is_v5 = bool(is_v6 or getattr(vocos.cfg, "source_true_v5", False) or getattr(acoustic.cfg, "rate_aware_elastic", False))
    is_v4 = bool(is_v5 or getattr(acoustic.cfg, "v4_textplan", False) or getattr(vocos.cfg, "four_comp_v4", False))
    is_v3 = bool(acoustic.cfg.v3_textplan or vocos.cfg.three_comp_v3)
    schema = (
        SCHEMA_V6
        if is_v6
        else (
            SCHEMA_V5
            if is_v5
            else (SCHEMA_V4 if is_v4 else (SCHEMA_V3 if is_v3 else (SCHEMA_V2 if voice_catalog is not None else SCHEMA)))
        )
    )
    if voice_catalog is not None:
        from xsr.audio_profile import NATIVE_V2, V2_24K, V2_48K

        cfg = vocos.cfg
        prof = cfg.feature_profile
        if (prof not in (NATIVE_V2, V2_24K, V2_48K) or cfg.win_samples != prof.synthesis_window
                or not cfg.periodic_hann or not cfg.soft_cubic_head):
            raise ValueError("a v2 voice catalog requires a native v2 audio profile")
        voices = voice_catalog["voices"]
        ids = [v["id"] for v in voices]
        speakers = [v["speaker"] for v in voices]
        if (len(set(ids)) != len(ids) or voice_catalog["default"] not in ids
                or len(set(speakers)) != len(speakers)
                or any(not 0 <= i < acoustic.cfg.num_speakers for i in speakers)
                or any(not re.fullmatch(r"[a-z0-9-]+", v["id"]) or not v["name"].strip() for v in voices)):
            raise ValueError("invalid v2 voice catalog")
    os.makedirs(out_dir, exist_ok=True)
    ac_sd = fold_conformer_layerscale(acoustic.state_dict(), "text_encoder.")
    ac_sd = fold_conformer_layerscale(ac_sd, "decoder.")
    voc_sd = fold_vocos_layerscale(vocos.state_dict())

    ac_file = os.path.join(out_dir, "acoustic.fp32.safetensors")
    voc_file = os.path.join(out_dir, "vocos.fp32.safetensors")
    save_file(ac_sd, ac_file)
    save_file(voc_sd, voc_file)

    arch = {
        "schema": schema,
        "folded_layerscale": True,
        "acoustic": acoustic.cfg.to_dict(),
        "vocos": vocos.cfg.to_dict(),
    }
    if is_v4 and hasattr(acoustic, "wh_lf0_mean"):
        arch["prosody_whitening"] = {
            "log_f0_mean": float(acoustic.wh_lf0_mean.item()),
            "log_f0_std": float(acoustic.wh_lf0_std.item()),
            "log_e_mean": float(acoustic.wh_le_mean.item()),
            "log_e_std": float(acoustic.wh_le_std.item()),
            "vuv_logit_mean": float(acoustic.wh_vuv_mean.item()),
            "vuv_logit_std": float(acoustic.wh_vuv_std.item()),
            "ap_logit_mean": [float(x) for x in acoustic.wh_ap_mean.tolist()],
            "ap_logit_std": [float(x) for x in acoustic.wh_ap_std.tolist()],
        }
    if voice_catalog is not None:
        arch["voice_catalog"] = voice_catalog
    if post is not None:
        arch["post"] = post
    arch_file = os.path.join(out_dir, "arch.json")
    with open(arch_file, "w", encoding="utf-8") as fh:
        json.dump(arch, fh, indent=2, sort_keys=True)

    files = ["arch.json", "acoustic.fp32.safetensors", "vocos.fp32.safetensors"]
    if provenance is not None:
        with open(os.path.join(out_dir, "provenance.json"), "w", encoding="utf-8") as fh:
            json.dump(provenance, fh, indent=2, sort_keys=True)
        files.append("provenance.json")
    if lexicon_path and os.path.exists(lexicon_path):
        shutil.copy2(lexicon_path, os.path.join(out_dir, "lexicon.tsv"))
        files.append("lexicon.tsv")
    if oov_g2p_path and os.path.exists(oov_g2p_path):
        shutil.copy2(oov_g2p_path, os.path.join(out_dir, "oov_g2p.safetensors"))
        files.append("oov_g2p.safetensors")

    manifest = {
        "schema": schema,
        "precision": "fp32",
        "files": {
            fn: {
                "bytes": os.path.getsize(os.path.join(out_dir, fn)),
                "sha256": sha256_file(os.path.join(out_dir, fn)),
            }
            for fn in files
        },
    }
    manifest_path = os.path.join(out_dir, "MANIFEST.json")
    with open(manifest_path, "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2, sort_keys=True)
    # Enforce world-readable 0644 permissions on all bundle files (prevents 0600 umask leaks!)
    for fn in [*files, "MANIFEST.json"]:
        fp = os.path.join(out_dir, fn)
        if os.path.exists(fp):
            os.chmod(fp, 0o644)
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--acoustic-ckpt", default="")
    ap.add_argument("--vocoder-ckpt", default="")
    ap.add_argument("--e2e-ckpt", default="")
    ap.add_argument("--lexicon", default="")
    ap.add_argument("--oov-g2p", default="", help="Optional v4 TinyNeuralOovG2P safetensors file")
    ap.add_argument("--out", required=True)
    ap.add_argument("--provenance", help="JSON training provenance")
    ap.add_argument("--voice-catalog", help="JSON catalog for a native xsr.bundle/v2 export")
    ap.add_argument("--post-json", help="JSON Tier-0 broadcast post-processing config")
    a = ap.parse_args()

    if a.e2e_ckpt:
        ck = torch.load(a.e2e_ckpt, map_location="cpu", weights_only=False)
        if "acoustic_cfg" in ck and "vocos_cfg" in ck:
            ac_cfg_d, voc_cfg_d = ck["acoustic_cfg"], ck["vocos_cfg"]
            ac_sd, voc_sd = ck.get("ema", ck["acoustic"]), ck.get("vocoder_ema", ck["vocos"])
        elif "cfg" in ck and "vocoder_cfg" in ck:
            # XSR v4.0.0 Stage 3 / QAT E2E checkpoint format
            ac_cfg_d, voc_cfg_d = ck["cfg"], ck["vocoder_cfg"]
            ac_sd = ck.get("ema") or ck.get("acoustic") or ck.get("model")
            voc_sd = ck.get("vocoder_ema") or ck.get("vocoder") or ck.get("vocos")
        elif "cfg" in ck and "acoustic_cfg" in ck["cfg"] and "vocos_cfg" in ck["cfg"]:
            ac_cfg_d, voc_cfg_d = ck["cfg"]["acoustic_cfg"], ck["cfg"]["vocos_cfg"]
            src = ck.get("ema", ck["model"])
            ac_sd = {k[len("acoustic.") :]: v for k, v in src.items() if k.startswith("acoustic.")}
            voc_sd = {k[len("vocos.") :]: v for k, v in src.items() if k.startswith("vocos.")}
        else:
            raise ValueError(f"Unrecognized e2e checkpoint keys: {sorted(ck.keys())}")
        ac = XsrAcousticModel(AcousticConfig.from_dict(ac_cfg_d)).eval()
        ac.load_state_dict(ac_sd)
        if "prosody_whitening" in ck and hasattr(ac, "set_prosody_whitening"):
            ac.set_prosody_whitening(ck["prosody_whitening"])
        voc = XsrVocos(VocosConfig(**voc_cfg_d)).eval()
        voc.load_state_dict(voc_sd)
    else:
        if not a.acoustic_ckpt or not a.vocoder_ckpt:
            raise ValueError("pass either --e2e-ckpt or both --acoustic-ckpt and --vocoder-ckpt")
        ack = torch.load(a.acoustic_ckpt, map_location="cpu", weights_only=False)
        vck = torch.load(a.vocoder_ckpt, map_location="cpu", weights_only=False)
        ac = XsrAcousticModel(AcousticConfig.from_dict(ack["cfg"])).eval()
        ac.load_state_dict(ack.get("ema", ack.get("acoustic", ack.get("model"))))
        if "prosody_whitening" in ack and hasattr(ac, "set_prosody_whitening"):
            ac.set_prosody_whitening(ack["prosody_whitening"])
        voc = XsrVocos(VocosConfig(**vck.get("vocoder_cfg", vck["cfg"]))).eval()
        voc.load_state_dict(vck.get("vocoder_ema", vck.get("gen_ema", vck.get("ema", vck.get("gen", vck.get("model"))))))

    catalog = None
    if a.voice_catalog:
        with open(a.voice_catalog, encoding="utf-8") as fh:
            catalog = json.load(fh)
    provenance = None
    if a.provenance:
        with open(a.provenance, encoding="utf-8") as fh:
            provenance = json.load(fh)
    post = None
    if a.post_json:
        with open(a.post_json, encoding="utf-8") as fh:
            post = json.load(fh)
    manifest = export_bundle(
        ac, voc, a.out,
        lexicon_path=a.lexicon or None,
        oov_g2p_path=a.oov_g2p or None,
        voice_catalog=catalog,
        provenance=provenance,
        post=post,
    )
    print(f"[export] Wrote {manifest['schema']} bundle -> {a.out}")
    for fn, meta in manifest["files"].items():
        print(f"  {fn:30s} {meta['bytes']:10d} B  sha256={meta['sha256'][:16]}...")


if __name__ == "__main__":
    main()
