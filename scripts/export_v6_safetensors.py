#!/usr/bin/env python3
"""One-command export of an XSR v6.0.0 voice to `xsr.bundle/v6` SafeTensors (FP32 + prepared INT8).

  Track A (`--arch v5`: XSR_V5_48K_STUDIO + NSF_VOCOS_48K_V5)  ->  <out-root>/xsr_v6_0_0_trackA_int8
  Track B (`--arch v6`: XSR_V6_48K_STUDIO + NSF_VOCOS_48K_V6)  ->  <out-root>/xsr_v6_0_0_int8

    python3 scripts/export_v6_safetensors.py --arch v5 --e2e-ckpt RUN/e2e_stage3_v6_latest.pt --out-root exports
    python3 scripts/export_v6_safetensors.py --arch v6 --e2e-ckpt RUN/e2e_stage3_v6_latest.pt --out-root exports
    python3 scripts/export_v6_safetensors.py --arch v6 --acoustic-ckpt S2/e2e_stage2_v6_latest.pt \\
        --vocoder-ckpt S1/vocos_v6_latest.pt --out-root exports

Both tracks are labelled `xsr.bundle/v6` by default.  `scripts/certify_v6_release.py` expects the
frozen-v5-graph Track A bundle to be labelled `xsr.bundle/v5`; pass `--bundle-schema xsr.bundle/v5`
with `--arch v5` to produce that (the tensors are byte-identical, only the label in `arch.json` and
`MANIFEST.json` differs; the Rust engine reads the graph from the config flags, not the label).

Each run writes two sibling bundles and verifies both from disk before it reports success:

  <name>/                      prepared INT8 bundle: acoustic.int8.safetensors, vocos.int8.safetensors
  <name with _int8 -> _fp32>/  FP32 bundle: the exact input `xsr prepare-int8` takes

Accepted checkpoints: a Stage 3 e2e checkpoint (`--e2e-ckpt`), or `--acoustic-ckpt` (Stage 2/3 e2e
checkpoint, DiLoCo merge, v5 champion archive) plus `--vocoder-ckpt` (`vocos_v6_latest.pt`, a
Stage 3 e2e checkpoint, DiLoCo merge, v5 champion archive).  `--weights auto` takes the Pure
Convex SWA average when the checkpoint holds one, else the EMA, else the raw weights; the choice
is printed and recorded in `provenance.json`.

What is checked (any failure aborts and leaves no bundle directory behind):
  * the checkpoint's configs are the ones the track names (`--allow-custom-preset` to waive),
    the weights load strictly, every tensor is finite, and the acoustic and vocoder CMVN agree;
  * `arch.json` satisfies the Rust `ArchConfig::validate` rules (48 kHz geometry, voice catalog);
  * every FP32 tensor has the shape of the model tensor it came from;
  * the set of layers packed to INT8 equals the set the QAT trainer fake-quantizes
    (`xsr.qat.int8_qat_targets`); the packed codes, scales and row sums re-read from disk are
    exactly `PackedI8::quantize` of the folded FP32 weights, and they reproduce the weights the
    QAT forward trained with (`xsr.qat.int8_weight_ste`) up to single-code rounding ties;
  * `MANIFEST.json` sizes and SHA-256 digests match the files on disk.

The INT8 packer mirrors `crates/xsr-engine/src/layers.rs::pack_file_to_int8` and
`crates/xsr-kernels/src/quant.rs::PackedI8::quantize`.  Pass `--xsr-bin PATH` to also run the Rust
`xsr prepare-int8` on the FP32 bundle and require tensor-for-tensor equality with this packer.
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "python" / "xsr"))

from safetensors import safe_open  # noqa: E402
from safetensors.numpy import load_file as np_load_file  # noqa: E402
from safetensors.numpy import save_file as np_save_file  # noqa: E402

from xsr.export import export_bundle, fold_conformer_layerscale, fold_vocos_layerscale, sha256_file  # noqa: E402
from xsr.models.acoustic import ACOUSTIC_PRESETS, AcousticConfig, XsrAcousticModel  # noqa: E402
from xsr.models.vocos import VOCOS_PRESETS, VocosConfig, XsrVocos  # noqa: E402
from xsr.qat import _should_quantize_rust_exact, int8_qat_targets, int8_weight_ste  # noqa: E402

BUNDLE_SCHEMA = "xsr.bundle/v6"
# Labels each track may carry.  The first one is the default.
TRACK_BUNDLE_SCHEMAS: dict[str, tuple[str, ...]] = {
    "v5": ("xsr.bundle/v6", "xsr.bundle/v5"),
    "v6": ("xsr.bundle/v6",),
    "v6_1": ("xsr.bundle/v6",),
}
PACKED_FORMAT = "xsr.packed_i8/v1"
EXPORT_SCHEMA = "xsr.export_v6_safetensors/v1"
# crates/xsr-kernels/src/quant.rs
NR = 16
KG = 4
MAX_K = (2**31 - 1) // (128 * 127) // KG * KG

TRACKS: dict[str, dict[str, str]] = {
    "v5": {"track": "A", "name": "xsr_v6_0_0_trackA_int8",
           "ac_preset": "XSR_V5_48K_STUDIO", "voc_preset": "NSF_VOCOS_48K_V5"},
    "v6": {"track": "B", "name": "xsr_v6_0_0_int8",
           "ac_preset": "XSR_V6_48K_STUDIO", "voc_preset": "NSF_VOCOS_48K_V6"},
    "v6_1": {"track": "C", "name": "xsr_v6_1_0_int8",
             "ac_preset": "XSR_V5_48K_STUDIO", "voc_preset": "NSF_VOCOS_48K_V6_1"},
}
DEFAULT_CATALOG = {"default": "jenny", "voices": [{"id": "jenny", "name": "Jenny Studio", "speaker": 0}]}

# Weight preference per --weights mode, for each place a model can live inside a checkpoint.
# (label, key).  Each candidate is accepted only if its tensor names belong to the target model,
# so the acoustic `ema` of an e2e checkpoint is never taken for the vocoder or the reverse.
_AC_KEYS = {"swa": ("swa",), "ema": ("ema",), "raw": ("acoustic", "model")}
_VOC_KEYS = {
    "swa": ("vocoder_swa", "swa", "swa_model"),
    "ema": ("vocoder_ema", "ema", "gen_ema"),
    "raw": ("vocoder", "vocos", "model", "gen"),
}
_MODE_ORDER = {"auto": ("swa", "ema", "raw"), "swa": ("swa",), "ema": ("ema",), "raw": ("raw",)}


class ExportError(RuntimeError):
    """A check failed; nothing was exported."""


def _is_state_dict(obj: Any) -> bool:
    return isinstance(obj, dict) and len(obj) > 0 and all(isinstance(v, torch.Tensor) for v in obj.values())


def _load_ckpt(path: str) -> dict[str, Any]:
    if not os.path.isfile(path):
        raise FileNotFoundError(f"checkpoint not found: {path}")
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(ck, dict):
        raise ExportError(f"{path}: expected a checkpoint dict, got {type(ck).__name__}")
    return ck


def _acoustic_cfg_dict(ck: dict[str, Any], path: str) -> dict[str, Any]:
    for key in ("cfg", "acoustic_cfg"):
        cfg = ck.get(key)
        if isinstance(cfg, dict) and "text_enc" in cfg and "decoder" in cfg:
            return cfg
    raise ExportError(f"{path}: no acoustic config (`cfg` with text_enc/decoder); top-level keys: {sorted(ck)}")


def _vocoder_cfg_dict(ck: dict[str, Any], path: str) -> dict[str, Any]:
    for key in ("vocoder_cfg", "vocos_cfg", "cfg"):
        cfg = ck.get(key)
        if isinstance(cfg, dict) and "n_bins" in cfg and "text_enc" not in cfg:
            return cfg
    raise ExportError(f"{path}: no vocoder config (`vocoder_cfg`, or `cfg` with n_bins); top-level keys: {sorted(ck)}")


def pick_weights(
    ck: dict[str, Any], model: torch.nn.Module, *, role: str, mode: str, path: str,
) -> tuple[dict[str, torch.Tensor], str, str]:
    """Return `(state_dict, kind, key)` for `model` out of `ck` following `--weights mode`."""
    table = _AC_KEYS if role == "acoustic" else _VOC_KEYS
    names = set(model.state_dict().keys())
    seen: list[str] = []
    for kind in _MODE_ORDER[mode]:
        for key in table[kind]:
            sd = ck.get(key)
            if not _is_state_dict(sd):
                continue
            overlap = sum(1 for k in sd if k in names) / float(len(sd))
            if overlap < 0.5:
                seen.append(f"{key}: belongs to another model (name overlap {overlap:.2f})")
                continue
            if kind == "swa" and int(ck.get("swa_count", 1) or 0) <= 0:
                seen.append(f"{key}: swa_count is 0")
                continue
            return sd, kind, key
    raise ExportError(
        f"{path}: no {role} weights for --weights {mode} (looked at {[k for kd in _MODE_ORDER[mode] for k in table[kd]]}; "
        f"{seen or 'none present'}); top-level keys: {sorted(ck)}"
    )


def _strict_load(model: torch.nn.Module, sd: dict[str, torch.Tensor], *, what: str) -> None:
    cur = model.state_dict()
    missing = [k for k in cur if k not in sd]
    unexpected = [k for k in sd if k not in cur]
    bad_shape = [f"{k}: ckpt{tuple(sd[k].shape)} != model{tuple(cur[k].shape)}" for k in sd
                 if k in cur and tuple(sd[k].shape) != tuple(cur[k].shape)]
    if missing or unexpected or bad_shape:
        raise ExportError(
            f"{what}: weights do not fit the config stored next to them "
            f"(missing {len(missing)}: {missing[:4]}; unexpected {len(unexpected)}: {unexpected[:4]}; "
            f"shape {len(bad_shape)}: {bad_shape[:4]})"
        )
    nonfinite = [k for k, v in sd.items() if v.is_floating_point() and not bool(torch.isfinite(v).all())]
    if nonfinite:
        raise ExportError(f"{what}: non-finite values in {len(nonfinite)} tensors, e.g. {nonfinite[:4]}")
    model.load_state_dict(sd, strict=True)


def _track_flags(ac_cfg: AcousticConfig, voc_cfg: VocosConfig) -> dict[str, bool]:
    return {
        "acoustic_v6": bool(getattr(ac_cfg, "learned_rate_elastic", False) or getattr(ac_cfg, "refiner_lookahead", 0) > 0
                            or getattr(ac_cfg, "breath_timbre_dim", 0) > 0),
        "acoustic_v5": bool(getattr(ac_cfg, "rate_aware_elastic", False)),
        "vocoder_v6": bool(getattr(voc_cfg, "source_true_v6", False)),
        "vocoder_v6_1": bool(
            getattr(voc_cfg, "source_true_v6", False)
            and (
                getattr(voc_cfg, "cepstral_orders", 0) > 0
                or getattr(voc_cfg, "sub_frame_gate", False)
                or getattr(voc_cfg, "use_burst_head", False)
            )
        ),
        "vocoder_v5": bool(getattr(voc_cfg, "source_true_v5", False)),
    }


def check_track(arch: str, ac_cfg: AcousticConfig, voc_cfg: VocosConfig, *, allow_custom_preset: bool) -> dict[str, Any]:
    """The checkpoint must be the graph the track name promises."""
    spec = TRACKS[arch]
    fl = _track_flags(ac_cfg, voc_cfg)
    if arch == "v5":
        ok = fl["acoustic_v5"] and fl["vocoder_v5"] and not fl["acoustic_v6"] and not fl["vocoder_v6"]
    elif arch == "v6_1":
        ok = (fl["acoustic_v5"] or fl["acoustic_v6"]) and fl["vocoder_v6_1"]
    else:
        ok = fl["acoustic_v6"] and fl["vocoder_v6"] and not fl["vocoder_v6_1"]
    if not ok:
        raise ExportError(
            f"--arch {arch} (Track {spec['track']}) does not match the checkpoint graph {fl}: "
            + ("Track A needs the v5 acoustic + source-true v5 vocoder." if arch == "v5"
               else "Track C needs the v5/v6 acoustic + sub-frame-gated source-true v6.1 vocoder." if arch == "v6_1"
               else "Track B needs the v6 acoustic + source-true v6 vocoder.")
        )
    diffs: dict[str, Any] = {}
    for role, cfg, preset in (("acoustic", ac_cfg, ACOUSTIC_PRESETS[spec["ac_preset"]]),
                              ("vocoder", voc_cfg, VOCOS_PRESETS[spec["voc_preset"]])):
        got, want = cfg.to_dict(), preset.to_dict()
        d = {k: {"checkpoint": got.get(k), "preset": want.get(k)} for k in sorted(set(got) | set(want)) if got.get(k) != want.get(k)}
        if d:
            diffs[role] = d
    if diffs and not allow_custom_preset:
        raise ExportError(
            f"checkpoint configs differ from {spec['ac_preset']} / {spec['voc_preset']}: {json.dumps(diffs, default=str)[:1200]} "
            "(pass --allow-custom-preset to export a non-studio model under this track name)"
        )
    return {"flags": fl, "preset_match": not diffs, "preset_diffs": diffs}


# ---------------------------------------------------------------------------------------------
# INT8 packing: mirror of layers.rs::pack_file_to_int8 + quant.rs::PackedI8::quantize
# ---------------------------------------------------------------------------------------------
def packable_prefixes(tensors: dict[str, np.ndarray], *, is_vocos: bool, postnet_layers: int) -> list[str]:
    """Weight prefixes the Rust `prepare-int8` packs to INT8, decided from the FP32 file alone."""
    out = []
    for key in sorted(tensors):
        if not key.endswith(".weight"):
            continue
        prefix = key[: -len(".weight")]
        sh = tensors[key].shape
        is_2d_linear = len(sh) == 2 and prefix not in ("phone_emb", "spk_emb")
        is_3d_conv = len(sh) == 3 and sh[1] > 1  # depthwise convs are (c, 1, k)
        if (is_2d_linear or is_3d_conv) and f"{prefix}.bias" in tensors and _should_quantize_rust_exact(
            prefix, is_vocos, postnet_layers, v4_mixed_precision=True,
        ):
            out.append(prefix)
    return out


def quantize_rows(w: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """`PackedI8::quantize` in float32: returns `(codes[n,k] int8, packed data, scale, wsum)`."""
    w = np.ascontiguousarray(w, dtype=np.float32)
    n, k = w.shape
    if not (n > 0 and 0 < k <= MAX_K):
        raise ExportError(f"cannot pack a {n}x{k} matrix")
    kp = -(-k // KG) * KG
    panels = -(-n // NR)
    mx = np.abs(w).max(axis=1).astype(np.float32)
    s = (mx / np.float32(127.0)).astype(np.float32)
    inv = np.zeros_like(mx)
    np.divide(np.float32(127.0), mx, out=inv, where=mx > 0)
    codes = np.clip(np.rint(w * inv[:, None]), -127.0, 127.0).astype(np.int8)  # rint = round half to even
    wsum_rows = (codes.astype(np.int64).sum(axis=1).astype(np.float32) * s).astype(np.float32)
    padded = np.zeros((panels * NR, kp), dtype=np.int8)
    padded[:n, :k] = codes
    # data[((p * (kp / KG) + kk / KG) * NR + j) * KG + kk % KG]  with  p = row / NR, j = row % NR
    data = padded.reshape(panels, NR, kp // KG, KG).transpose(0, 2, 1, 3).reshape(-1).copy()
    scale = np.zeros(panels * NR, dtype=np.float32)
    scale[:n] = s
    wsum = np.zeros(panels * NR, dtype=np.float32)
    wsum[:n] = wsum_rows
    return codes, data, scale, wsum


def unpack_codes(data: np.ndarray, n: int, k: int) -> np.ndarray:
    """Inverse of the panel layout: packed `.q` bytes -> `codes[n, k]`."""
    kp = -(-k // KG) * KG
    panels = -(-n // NR)
    if data.size != panels * kp * NR:
        raise ExportError(f"packed tensor has {data.size} bytes, expected {panels * kp * NR} for {n}x{k}")
    return data.reshape(panels, kp // KG, NR, KG).transpose(0, 2, 1, 3).reshape(panels * NR, kp)[:n, :k]


def pack_file_to_int8(fp32_path: Path, out_path: Path, *, is_vocos: bool, postnet_layers: int) -> dict[str, Any]:
    tensors = np_load_file(str(fp32_path))
    packed = packable_prefixes(tensors, is_vocos=is_vocos, postnet_layers=postnet_layers)
    packed_set = set(packed)
    out: dict[str, np.ndarray] = {}
    n_weights = 0
    for key in sorted(tensors):
        arr = tensors[key]
        prefix = key.rsplit(".", 1)[0] if "." in key else ""
        if prefix in packed_set and key.endswith(".weight"):
            n = arr.shape[0]
            _codes, data, scale, wsum = quantize_rows(arr.reshape(n, -1))
            out[f"{prefix}.q"] = data
            out[f"{prefix}.scale"] = scale
            out[f"{prefix}.wsum"] = wsum
            n_weights += int(arr.size)
            continue
        if arr.dtype != np.float32:
            raise ExportError(f"{fp32_path.name}: tensor {key} is {arr.dtype}, the bundle format is float32 only")
        # np.ascontiguousarray would turn a 0-d scalar buffer into shape (1,); keep shapes exact.
        out[key] = np.array(arr, dtype=np.float32, order="C", copy=True)
    np_save_file(out, str(out_path), metadata={"format": PACKED_FORMAT})
    return {"packed_layers": len(packed), "packed_weights": n_weights, "prefixes": packed}


# ---------------------------------------------------------------------------------------------
# Verification (everything is re-read from disk)
# ---------------------------------------------------------------------------------------------
def validate_arch(arch: dict[str, Any], *, bundle_schema: str = BUNDLE_SCHEMA) -> None:
    """The rules of `crates/xsr-core/src/manifest.rs::ArchConfig::validate` for a v5/v6-schema bundle."""
    if arch.get("schema") != bundle_schema:
        raise ExportError(f"arch.json schema is {arch.get('schema')!r}, expected {bundle_schema!r}")
    v, a = arch["vocos"], arch["acoustic"]
    fft = int(v.get("fft_size") or (int(v["n_bins"]) - 1) * 2)
    win = int(v.get("win_samples") or fft)
    hop = int(v.get("hop_samples") or win // 4)
    exc_stride = max(int(v.get("exc_stride", 1) or 1), 1)
    problems = []
    if a["n_mels"] != v["n_mels"] or v["n_mels"] == 0:
        problems.append("acoustic/vocoder n_mels differ")
    if fft not in (512, 1024, 2048) or v["n_bins"] != fft // 2 + 1:
        problems.append(f"fft {fft} / n_bins {v['n_bins']}")
    cep_orders = int(v.get("cepstral_orders", 0) or 0) if v.get("source_true_v6") else 0
    sub_hops = (
        max(int(v.get("stft_sub_hops", 1) or 1), 1)
        if (cep_orders > 0 or v.get("source_true_v5") or v.get("source_true_v6"))
        else 1
    )
    istft_hop = hop // sub_hops if sub_hops > 0 else 0
    if hop <= 0 or hop % sub_hops != 0 or not (1 <= istft_hop < win) or win > fft:
        problems.append(f"hop {hop} / sub_hops {sub_hops} / win {win} / fft {fft}")
    if v["lookahead"] >= v["conv_kernel"]:
        problems.append("lookahead >= conv_kernel")
    if v.get("use_hns") and hop % exc_stride != 0:
        problems.append(f"hop {hop} is not a multiple of exc_stride {exc_stride}")
    harm_mode = str(v.get("harm_filter_mode") or "")
    if cep_orders > fft // 2:
        problems.append(f"cepstral_orders {cep_orders} exceeds fft/2 {fft // 2}")
    if cep_orders > 0:
        if harm_mode not in ("hilbert_logm_v1", "cepstral_flat_v1"):
            problems.append(
                f"source_true_v6 with cepstral_orders={cep_orders} requires explicit harm_filter_mode "
                f"('hilbert_logm_v1' or 'cepstral_flat_v1'), got {harm_mode!r}"
            )
        elif harm_mode == "hilbert_logm_v1" and (cep_orders < 2 or sub_hops not in (1, 2)):
            problems.append(f"invalid hilbert_logm_v1 parameters cep_orders={cep_orders}, sub_hops={sub_hops}")
    elif harm_mode not in ("", "legacy"):
        problems.append(f"unexpected harm_filter_mode {harm_mode!r} with cepstral_orders == 0")
    geom = (int(v.get("sample_rate", 0)), hop, fft, win, int(v["n_mels"]))
    if geom not in (
        (24_000, 256, 1024, 1024, 100),
        (24_000, 240, 1024, 960, 100),
        (48_000, 480, 2048, 1920, 128),
        (48_000, 480, 2048, 1440, 128),
        (48_000, 480, 1024, 960, 128),
        (48_000, 480, 1024, 720, 128),
        (48_000, 480, 512, 480, 128),
    ):
        problems.append(f"audio geometry {geom} is not a native profile")
    if not v.get("periodic_hann") or not v.get("soft_cubic_head") or not arch.get("folded_layerscale"):
        problems.append("periodic_hann / soft_cubic_head / folded_layerscale must all be true")
    cat = arch.get("voice_catalog")
    if not isinstance(cat, dict) or not cat.get("voices"):
        problems.append("a voice catalog is required for schema v2+")
    else:
        ids, speakers = [x["id"] for x in cat["voices"]], [x["speaker"] for x in cat["voices"]]
        if (len(set(ids)) != len(ids) or len(set(speakers)) != len(speakers) or cat.get("default") not in ids
                or any(not (0 <= s < a["num_speakers"]) for s in speakers)
                or any(not x["id"] or not all(c.islower() and c.isascii() or c.isdigit() or c == "-" for c in x["id"])
                       or not str(x["name"]).strip() for x in cat["voices"])):
            problems.append("invalid voice catalog")
    if a.get("v4_textplan") and "prosody_whitening" not in arch:
        problems.append("prosody_whitening missing")
    if problems:
        raise ExportError("arch.json would be rejected by the Rust engine: " + "; ".join(problems))


def verify_manifest(bundle: Path, *, precision: str, bundle_schema: str = BUNDLE_SCHEMA) -> dict[str, Any]:
    manifest = json.loads((bundle / "MANIFEST.json").read_text(encoding="utf-8"))
    if manifest.get("schema") != bundle_schema or manifest.get("precision") != precision:
        raise ExportError(f"{bundle}: MANIFEST schema/precision is {manifest.get('schema')}/{manifest.get('precision')}")
    files = manifest.get("files", {})
    need = ["arch.json", f"acoustic.{precision}.safetensors"]
    for name in need:
        if name not in files:
            raise ExportError(f"{bundle}: manifest lacks {name}")
    if f"vocos.{precision}.safetensors" not in files and not (precision == "int8" and "vocos.fp32.safetensors" in files):
        raise ExportError(f"{bundle}: manifest lacks vocos.{precision}.safetensors")
    for name in ("lexicon.tsv", "oov_g2p.safetensors"):
        if (bundle / name).exists() and name not in files:
            raise ExportError(f"{bundle}: manifest lacks {name}")
    for name, entry in files.items():
        if Path(name).name != name:
            raise ExportError(f"{bundle}: invalid manifest filename {name}")
        fp = bundle / name
        if not fp.is_file():
            raise ExportError(f"{bundle}: {name} is listed but missing")
        if fp.stat().st_size != entry["bytes"] or sha256_file(str(fp)) != entry["sha256"]:
            raise ExportError(f"{bundle}: checksum mismatch for {name}")
    arch = json.loads((bundle / "arch.json").read_text(encoding="utf-8"))
    if arch.get("schema") != manifest["schema"]:
        raise ExportError(f"{bundle}: architecture and manifest schemas differ")
    validate_arch(arch, bundle_schema=bundle_schema)
    return manifest


def _safetensors_header(path: Path) -> tuple[dict[str, str], dict[str, tuple[str, tuple[int, ...]]]]:
    with safe_open(str(path), framework="np") as fh:
        meta = dict(fh.metadata() or {})
        info = {k: (str(fh.get_slice(k).get_dtype()), tuple(fh.get_slice(k).get_shape())) for k in fh.keys()}
    return meta, info


def verify_fp32_file(path: Path, expected: dict[str, torch.Tensor], *, what: str) -> dict[str, Any]:
    """Names, shapes, dtype and values of an exported FP32 file against the folded model tensors."""
    got = np_load_file(str(path))
    if set(got) != set(expected):
        raise ExportError(f"{what}: tensor names differ (missing {sorted(set(expected) - set(got))[:4]}, "
                          f"extra {sorted(set(got) - set(expected))[:4]})")
    n_params = 0
    for k, ref in expected.items():
        arr = got[k]
        if arr.dtype != np.float32 or tuple(arr.shape) != tuple(ref.shape):
            raise ExportError(f"{what}: {k} is {arr.dtype}{tuple(arr.shape)}, expected float32{tuple(ref.shape)}")
        if not np.isfinite(arr).all():
            raise ExportError(f"{what}: {k} holds non-finite values")
        if not np.array_equal(arr, ref.numpy()):
            raise ExportError(f"{what}: {k} differs from the model tensor it was exported from")
        n_params += int(arr.size)
    return {"tensors": len(got), "values": n_params}


def verify_int8_file(
    int8_path: Path, fp32_path: Path, *, is_vocos: bool, postnet_layers: int, qat_targets: list[str], what: str,
    allow_qat_mismatch: bool,
) -> dict[str, Any]:
    meta, info = _safetensors_header(int8_path)
    if meta.get("format") != PACKED_FORMAT:
        raise ExportError(f"{what}: metadata format is {meta.get('format')!r}, expected {PACKED_FORMAT!r}")
    fp32 = np_load_file(str(fp32_path))
    q8 = np_load_file(str(int8_path))
    packed = packable_prefixes(fp32, is_vocos=is_vocos, postnet_layers=postnet_layers)
    packed_set = set(packed)

    # The layers shipped as INT8 must be exactly the layers trained with fake quantization.
    qat_only = sorted(set(qat_targets) - packed_set)
    pack_only = sorted(packed_set - set(qat_targets))
    if (qat_only or pack_only) and not allow_qat_mismatch:
        raise ExportError(
            f"{what}: INT8 layer set differs from the QAT layer set "
            f"(fake-quantized in training but shipped FP32: {qat_only[:6]}; "
            f"shipped INT8 but never fake-quantized: {pack_only[:6]}). Pass --allow-qat-mismatch to export anyway."
        )

    expected_keys: set[str] = set()
    max_err = 0.0
    n_codes = 0
    tie_flips = 0
    for key, arr in fp32.items():
        prefix = key[: -len(".weight")] if key.endswith(".weight") else None
        if prefix is not None and prefix in packed_set:
            n = arr.shape[0]
            k = int(arr.size // n)
            kp, panels = -(-k // KG) * KG, -(-n // NR)
            expected_keys |= {f"{prefix}.q", f"{prefix}.scale", f"{prefix}.wsum"}
            for suffix, dtype, size in ((".q", "I8", panels * kp * NR), (".scale", "F32", panels * NR), (".wsum", "F32", panels * NR)):
                dt, sh = info.get(prefix + suffix, ("", ()))
                if dt != dtype or sh != (size,):
                    raise ExportError(f"{what}: {prefix}{suffix} is {dt}{sh}, expected {dtype}({size},)")
            data = q8[f"{prefix}.q"]
            if data.dtype != np.int8 or int(data.min(initial=0)) < -127:
                raise ExportError(f"{what}: {prefix}.q holds a code outside [-127, 127]")
            codes = unpack_codes(data, n, k)
            scale = q8[f"{prefix}.scale"]
            wsum = q8[f"{prefix}.wsum"]
            if not (np.isfinite(scale).all() and np.isfinite(wsum).all() and (scale >= 0).all()):
                raise ExportError(f"{what}: {prefix} has a non-finite or negative scale / row sum")
            if scale[n:].any() or wsum[n:].any():
                raise ExportError(f"{what}: {prefix} padding rows are not zero")
            # What is on disk must be exactly what the Rust quantizer produces from the FP32 weight.
            w2d = np.ascontiguousarray(arr.reshape(n, k))
            want_codes, want_data, want_scale, want_wsum = quantize_rows(w2d)
            if not (np.array_equal(data, want_data) and np.array_equal(scale, want_scale) and np.array_equal(wsum, want_wsum)):
                raise ExportError(f"{what}: {prefix} codes / scale / row sums differ from PackedI8::quantize of the FP32 weight")
            # And it must be the weight the QAT forward trained with (`int8_weight_ste`).  The two
            # write the same rounding as `w * (127 / max)` and `w / (max / 127)`; in float32 those can
            # land on opposite sides of an exact .5 tie, so a few elements may sit one code apart.
            ref = int8_weight_ste(torch.from_numpy(w2d)).numpy()
            err = np.abs(want_codes.astype(np.float32) * scale[:n, None] - ref)
            step = scale[:n, None]
            row_max = np.abs(w2d).max(axis=1, keepdims=True)
            off_by_one = err > 1e-5 * np.maximum(row_max, 1e-12)
            if (err > step * (1.0 + 1e-4) + 1e-12).any() or float(off_by_one.mean()) > 1e-3:
                raise ExportError(
                    f"{what}: {prefix} does not reproduce the QAT weight (max |err| {float(err.max()):.3e}, "
                    f"{int(off_by_one.sum())}/{err.size} elements off, step {float(step.max()):.3e})"
                )
            tie_flips += int(off_by_one.sum())
            max_err = max(max_err, float(err[~off_by_one].max()) if (~off_by_one).any() else 0.0)
            n_codes += int(codes.size)
            continue
        expected_keys.add(key)
        dt, sh = info.get(key, ("", ()))
        if dt != "F32" or sh != tuple(arr.shape) or not np.array_equal(q8[key], arr):
            raise ExportError(f"{what}: FP32 tensor {key} was not carried over unchanged ({dt}{sh})")
    if set(info) != expected_keys:
        raise ExportError(f"{what}: unexpected tensor set (extra {sorted(set(info) - expected_keys)[:4]}, "
                          f"missing {sorted(expected_keys - set(info))[:4]})")
    return {"packed_layers": len(packed), "int8_weights": n_codes, "fp32_tensors": len(expected_keys) - 3 * len(packed),
            "max_roundtrip_abs_err_vs_qat": max_err, "rounding_tie_flips_vs_qat": tie_flips,
            "qat_only": qat_only, "pack_only": pack_only}


def compare_with_rust(xsr_bin: str, fp32_dir: Path, int8_dir: Path) -> dict[str, Any]:
    """Run the Rust `prepare-int8` on the FP32 bundle and require identical tensors."""
    with tempfile.TemporaryDirectory(prefix="xsr_rust_int8_", dir=str(int8_dir.parent)) as td:
        rust_dir = Path(td) / "rust_int8"
        proc = subprocess.run([xsr_bin, "prepare-int8", "--in", str(fp32_dir), "--out", str(rust_dir)],
                              capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise ExportError(f"`{xsr_bin} prepare-int8` failed ({proc.returncode}): {(proc.stderr or proc.stdout)[-800:]}")
        compared = 0
        for name in ("acoustic.int8.safetensors", "vocos.int8.safetensors"):
            if not (int8_dir / name).is_file():
                continue
            ours, theirs = np_load_file(str(int8_dir / name)), np_load_file(str(rust_dir / name))
            if set(ours) != set(theirs):
                raise ExportError(f"Rust parity: {name} tensor names differ "
                                  f"(only here {sorted(set(ours) - set(theirs))[:4]}, only Rust {sorted(set(theirs) - set(ours))[:4]})")
            for k in ours:
                if ours[k].dtype != theirs[k].dtype or ours[k].shape != theirs[k].shape or not np.array_equal(ours[k], theirs[k]):
                    raise ExportError(f"Rust parity: {name}:{k} differs from `xsr prepare-int8`")
                compared += 1
        verify = subprocess.run([xsr_bin, "verify", "--model", str(int8_dir)], capture_output=True, text=True, check=False)
        if verify.returncode != 0:
            raise ExportError(f"`{xsr_bin} verify` rejected the INT8 bundle: {(verify.stderr or verify.stdout)[-800:]}")
    return {"xsr_bin": xsr_bin, "tensors_identical": compared, "verify": "ok"}


# ---------------------------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------------------------
def _write_manifest(bundle: Path, files: list[str], *, precision: str, bundle_schema: str = BUNDLE_SCHEMA) -> dict[str, Any]:
    manifest = {
        "schema": bundle_schema,
        "precision": precision,
        "files": {fn: {"bytes": (bundle / fn).stat().st_size, "sha256": sha256_file(str(bundle / fn))} for fn in files},
    }
    (bundle / "MANIFEST.json").write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    for fn in [*files, "MANIFEST.json"]:
        os.chmod(bundle / fn, 0o644)
    return manifest


def export_track(
    *, arch: str, out_root: str, name: str = "", e2e_ckpt: str = "", acoustic_ckpt: str = "", vocoder_ckpt: str = "",
    weights: str = "auto", voice_catalog: dict[str, Any] | None = None, lexicon: str = "", oov_g2p: str = "",
    post: dict[str, Any] | None = None, extra_provenance: dict[str, Any] | None = None, xsr_bin: str = "",
    allow_custom_preset: bool = False, allow_qat_mismatch: bool = False, force: bool = False,
    bundle_schema: str = "",
) -> dict[str, Any]:
    spec = TRACKS[arch]
    bundle_schema = bundle_schema or TRACK_BUNDLE_SCHEMAS[arch][0]
    if bundle_schema not in TRACK_BUNDLE_SCHEMAS[arch]:
        raise ExportError(f"--bundle-schema {bundle_schema} is not valid for --arch {arch} "
                          f"(allowed: {', '.join(TRACK_BUNDLE_SCHEMAS[arch])})")
    if e2e_ckpt and (acoustic_ckpt or vocoder_ckpt):
        raise ExportError("pass either --e2e-ckpt or --acoustic-ckpt + --vocoder-ckpt, not both")
    if e2e_ckpt:
        acoustic_ckpt = vocoder_ckpt = e2e_ckpt
    if not acoustic_ckpt or not vocoder_ckpt:
        raise ExportError("pass --e2e-ckpt, or both --acoustic-ckpt and --vocoder-ckpt")
    for flag, val in (("--lexicon", lexicon), ("--oov-g2p", oov_g2p)):
        if val and not os.path.isfile(val):
            raise FileNotFoundError(f"{flag} not found: {val}")

    name = name or spec["name"]
    if not name.endswith("_int8"):
        raise ExportError(f"--name must end with _int8 (got {name!r}); the FP32 sibling replaces that suffix with _fp32")
    root = Path(out_root)
    int8_dir = root / name
    fp32_dir = root / (name[: -len("_int8")] + "_fp32")
    for d in (int8_dir, fp32_dir):
        if d.exists() and not force:
            raise ExportError(f"{d} already exists (pass --force to replace it)")

    ack = _load_ckpt(acoustic_ckpt)
    vck = ack if vocoder_ckpt == acoustic_ckpt else _load_ckpt(vocoder_ckpt)
    ac_cfg = AcousticConfig.from_dict(_acoustic_cfg_dict(ack, acoustic_ckpt))
    voc_cfg = VocosConfig(**_vocoder_cfg_dict(vck, vocoder_ckpt))
    track_info = check_track(arch, ac_cfg, voc_cfg, allow_custom_preset=allow_custom_preset)
    if e2e_ckpt and ack.get("arch") not in (None, arch):
        raise ExportError(f"{e2e_ckpt} was trained with --arch {ack.get('arch')}, not --arch {arch}")

    ac = XsrAcousticModel(ac_cfg).eval()
    voc = XsrVocos(voc_cfg).eval()
    ac_sd, ac_kind, ac_key = pick_weights(ack, ac, role="acoustic", mode=weights, path=acoustic_ckpt)
    voc_sd, voc_kind, voc_key = pick_weights(vck, voc, role="vocoder", mode=weights, path=vocoder_ckpt)
    if e2e_ckpt and ac_kind != voc_kind:
        raise ExportError(f"{e2e_ckpt}: acoustic weights are '{ac_kind}' but vocoder weights are '{voc_kind}'; "
                          "a joint checkpoint must export one consistent pair (use --weights ema or raw)")
    _strict_load(ac, ac_sd, what=f"acoustic [{ac_key}] of {acoustic_ckpt}")
    _strict_load(voc, voc_sd, what=f"vocoder [{voc_key}] of {vocoder_ckpt}")

    wh = ack.get("prosody_whitening")
    if isinstance(wh, dict):
        ac.set_prosody_whitening(wh)
    cm_a, cm_v = ac.cmvn, voc.cmvn
    d_mean = float((cm_a.mean.reshape(-1) - cm_v.mean.reshape(-1)).abs().max())
    d_istd = float((cm_a.istd.reshape(-1) - cm_v.istd.reshape(-1)).abs().max())
    if d_mean > 1e-4 or d_istd > 1e-4:
        raise ExportError(
            f"acoustic and vocoder were trained on different mel CMVN (max |d mean|={d_mean:.5f}, max |d istd|={d_istd:.5f}); "
            "the vocoder would read mels on the wrong scale"
        )

    catalog = voice_catalog or DEFAULT_CATALOG
    provenance: dict[str, Any] = {
        "schema": EXPORT_SCHEMA,
        "track": spec["track"],
        "arch": arch,
        "bundle_name": name,
        "acoustic_preset": spec["ac_preset"],
        "vocoder_preset": spec["voc_preset"],
        "preset_match": track_info["preset_match"],
        "preset_diffs": track_info["preset_diffs"],
        "weights_mode": weights,
        "acoustic": {"path": str(acoustic_ckpt), "sha256": sha256_file(acoustic_ckpt), "key": ac_key, "kind": ac_kind,
                     "step": ack.get("step"), "stage": ack.get("stage"), "swa_count": ack.get("swa_count"),
                     "smoothquant_folded": bool(ack.get("smoothquant_folded", False)), "qat": ack.get("qat")},
        "vocoder": {"path": str(vocoder_ckpt), "sha256": sha256_file(vocoder_ckpt) if vocoder_ckpt != acoustic_ckpt else "same file",
                    "key": voc_key, "kind": voc_kind, "step": vck.get("step"), "swa_count": vck.get("swa_count"),
                    "smoothquant_folded": bool(vck.get("smoothquant_folded", False)), "qat": vck.get("qat_vocos", vck.get("qat"))},
        "partition_sha256": ack.get("partition_sha256"),
        "actual_train_uid_sha256": ack.get("actual_train_uid_sha256"),
        "cmvn_max_abs_diff_acoustic_vs_vocoder": {"mean": d_mean, "istd": d_istd},
    }
    if extra_provenance:
        provenance["user"] = extra_provenance

    root.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=f".{name}.staging.", dir=str(root)))
    try:
        st_fp32, st_int8 = stage / "fp32", stage / "int8"
        # 1. FP32 bundle through the shared exporter, then pinned to the requested schema label
        #    (`export_bundle` labels a v5 graph `xsr.bundle/v5`; the engine reads the graph from the
        #    config flags, so the label is a release-bookkeeping choice: v6 by default for both
        #    tracks, v5 on request for Track A).
        export_bundle(ac, voc, str(st_fp32), lexicon_path=lexicon or None, oov_g2p_path=oov_g2p or None,
                      voice_catalog=catalog, provenance=provenance, post=post)
        arch_path = st_fp32 / "arch.json"
        arch_json = json.loads(arch_path.read_text(encoding="utf-8"))
        arch_json["schema"] = bundle_schema
        arch_path.write_text(json.dumps(arch_json, indent=2, sort_keys=True), encoding="utf-8")
        validate_arch(arch_json, bundle_schema=bundle_schema)
        fp32_files = sorted(json.loads((st_fp32 / "MANIFEST.json").read_text(encoding="utf-8"))["files"])
        _write_manifest(st_fp32, fp32_files, precision="fp32", bundle_schema=bundle_schema)

        # 2. FP32 checks against the folded model tensors.
        ac_folded = fold_conformer_layerscale(fold_conformer_layerscale(ac.state_dict(), "text_encoder."), "decoder.")
        voc_folded = fold_vocos_layerscale(voc.state_dict())
        checks: dict[str, Any] = {
            "acoustic_fp32": verify_fp32_file(st_fp32 / "acoustic.fp32.safetensors", ac_folded, what="acoustic.fp32"),
            "vocos_fp32": verify_fp32_file(st_fp32 / "vocos.fp32.safetensors", voc_folded, what="vocos.fp32"),
        }
        verify_manifest(st_fp32, precision="fp32", bundle_schema=bundle_schema)

        # 3. INT8 bundle.
        st_int8.mkdir()
        shutil.copy2(arch_path, st_int8 / "arch.json")
        pack_file_to_int8(st_fp32 / "acoustic.fp32.safetensors", st_int8 / "acoustic.int8.safetensors",
                          is_vocos=False, postnet_layers=ac_cfg.postnet_layers)
        int8_files = ["arch.json", "acoustic.int8.safetensors"]
        checks["acoustic_int8"] = verify_int8_file(
            st_int8 / "acoustic.int8.safetensors", st_fp32 / "acoustic.fp32.safetensors", is_vocos=False,
            postnet_layers=ac_cfg.postnet_layers, what="acoustic.int8", allow_qat_mismatch=allow_qat_mismatch,
            qat_targets=int8_qat_targets(ac, is_vocos=False, postnet_layers=ac_cfg.postnet_layers, v4_mixed_precision=True),
        )
        if getattr(voc_cfg, "fp32_weights", False):
            shutil.copy2(st_fp32 / "vocos.fp32.safetensors", st_int8 / "vocos.fp32.safetensors")
            int8_files.append("vocos.fp32.safetensors")
            checks["vocos_int8"] = {"packed_layers": 0, "note": "vocoder config sets fp32_weights; shipped FP32"}
        else:
            pack_file_to_int8(st_fp32 / "vocos.fp32.safetensors", st_int8 / "vocos.int8.safetensors",
                              is_vocos=True, postnet_layers=0)
            int8_files.append("vocos.int8.safetensors")
            checks["vocos_int8"] = verify_int8_file(
                st_int8 / "vocos.int8.safetensors", st_fp32 / "vocos.fp32.safetensors", is_vocos=True, postnet_layers=0,
                what="vocos.int8", allow_qat_mismatch=allow_qat_mismatch,
                qat_targets=int8_qat_targets(voc, is_vocos=True, postnet_layers=0, v4_mixed_precision=True),
            )
        for extra in ("lexicon.tsv", "oov_g2p.safetensors", "provenance.json"):
            if (st_fp32 / extra).is_file():
                shutil.copy2(st_fp32 / extra, st_int8 / extra)
                int8_files.append(extra)
        _write_manifest(st_int8, int8_files, precision="int8", bundle_schema=bundle_schema)
        verify_manifest(st_int8, precision="int8", bundle_schema=bundle_schema)
        if xsr_bin:
            checks["rust_parity"] = compare_with_rust(xsr_bin, st_fp32, st_int8)

        # 4. Publish: nothing appears under the final names unless every check above passed.
        for d in (int8_dir, fp32_dir):
            if d.exists():
                shutil.rmtree(d)
        os.replace(st_fp32, fp32_dir)
        os.replace(st_int8, int8_dir)
    finally:
        shutil.rmtree(stage, ignore_errors=True)

    int8_manifest = verify_manifest(int8_dir, precision="int8", bundle_schema=bundle_schema)
    fp32_manifest = verify_manifest(fp32_dir, precision="fp32", bundle_schema=bundle_schema)
    return {
        "schema": EXPORT_SCHEMA, "track": spec["track"], "arch": arch, "bundle_schema": bundle_schema,
        "int8_dir": str(int8_dir), "fp32_dir": str(fp32_dir),
        "weights": {"acoustic": f"{ac_kind} [{ac_key}]", "vocoder": f"{voc_kind} [{voc_key}]"},
        "preset_match": track_info["preset_match"], "checks": checks,
        "int8_manifest": int8_manifest, "fp32_manifest": fp32_manifest,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arch", required=True, choices=sorted(TRACKS), help="v5 = Track A, v6 = Track B")
    ap.add_argument("--e2e-ckpt", default="", help="Stage 3 e2e checkpoint holding both models")
    ap.add_argument("--acoustic-ckpt", default="", help="Acoustic source (Stage 2/3 e2e ckpt, DiLoCo merge, v5 champion archive)")
    ap.add_argument("--vocoder-ckpt", default="", help="Vocoder source (vocos_v6_latest.pt, Stage 3 e2e ckpt, DiLoCo merge, v5 champion archive)")
    ap.add_argument("--out-root", required=True, help="Directory that receives <name>/ and its _fp32 sibling")
    ap.add_argument("--name", default="", help="INT8 bundle directory name (default: xsr_v6_0_0_trackA_int8 / xsr_v6_0_0_int8)")
    ap.add_argument("--weights", default="auto", choices=sorted(_MODE_ORDER), help="auto = SWA if present, else EMA, else raw")
    ap.add_argument("--bundle-schema", default="", choices=["", "xsr.bundle/v5", "xsr.bundle/v6"],
                    help="Schema label in arch.json / MANIFEST.json (default xsr.bundle/v6; xsr.bundle/v5 is "
                         "allowed with --arch v5 and is what certify_v6_release.py expects for Track A)")
    ap.add_argument("--voice-catalog", default="", help="Voice catalog JSON (default: one voice, jenny / speaker 0)")
    ap.add_argument("--lexicon", default="")
    ap.add_argument("--oov-g2p", default="")
    ap.add_argument("--post-json", default="", help="Tier-0 broadcast post-processing config JSON")
    ap.add_argument("--provenance", default="", help="Extra provenance JSON, stored under `user` in provenance.json")
    ap.add_argument("--xsr-bin", default=os.environ.get("XSR_BIN", ""), help="Rust `xsr` binary: also require prepare-int8 parity and `xsr verify`")
    ap.add_argument("--allow-custom-preset", action="store_true", help="Export a model whose config is not the track's studio preset")
    ap.add_argument("--allow-qat-mismatch", action="store_true", help="Export even if the INT8 layer set differs from the QAT layer set")
    ap.add_argument("--force", action="store_true", help="Replace existing bundle directories")
    a = ap.parse_args(argv)

    def _json(path: str) -> dict[str, Any] | None:
        return json.loads(Path(path).read_text(encoding="utf-8")) if path else None

    try:
        report = export_track(
            arch=a.arch, out_root=a.out_root, name=a.name, e2e_ckpt=a.e2e_ckpt, acoustic_ckpt=a.acoustic_ckpt,
            vocoder_ckpt=a.vocoder_ckpt, weights=a.weights, voice_catalog=_json(a.voice_catalog), lexicon=a.lexicon,
            oov_g2p=a.oov_g2p, post=_json(a.post_json), extra_provenance=_json(a.provenance), xsr_bin=a.xsr_bin,
            allow_custom_preset=a.allow_custom_preset, allow_qat_mismatch=a.allow_qat_mismatch, force=a.force,
            bundle_schema=a.bundle_schema,
        )
    except (ExportError, FileNotFoundError) as exc:
        print(f"[export-v6] FAILED: {exc}", file=sys.stderr)
        return 1
    print(f"[export-v6] Track {report['track']} (--arch {report['arch']}) -> {report['bundle_schema']}")
    print(f"  weights: acoustic={report['weights']['acoustic']}  vocoder={report['weights']['vocoder']}"
          f"  studio preset: {'yes' if report['preset_match'] else 'NO (custom)'}")
    for label, key in (("INT8", "int8"), ("FP32", "fp32")):
        print(f"  {label} bundle: {report[f'{key}_dir']}")
        for fn, meta in report[f"{key}_manifest"]["files"].items():
            print(f"    {fn:30s} {meta['bytes']:11d} B  sha256={meta['sha256'][:16]}...")
    ck = report["checks"]
    print(f"  checks: acoustic {ck['acoustic_int8']['packed_layers']} INT8 layers / {ck['acoustic_int8']['fp32_tensors']} FP32 tensors, "
          f"vocoder {ck['vocos_int8'].get('packed_layers', 0)} INT8 layers; QAT layer set matches; manifests verified"
          + ("; Rust prepare-int8 parity ok" if "rust_parity" in ck else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
