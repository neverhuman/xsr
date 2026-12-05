#!/usr/bin/env python3
"""Phase 0 Forensic 2x2 Quality Matrix: isolate Acoustic vs. Vocoder vs. INT8 PTQ defects.

Evaluates on LibriSpeech validation.clean:
  1. Natural Ground-Truth reference baseline (periodicity, hop-line, RMS, lead-sil)
  2. GT-Mel Copy-Synthesis: FP32 Vocos vs. Simulated Rust-INT8 Vocos (PESQ, STOI, MCD, SNR, periodicity, 100Hz hop-line)
  3. End-to-End 2x2 Matrix: P00 (FP32/FP32), P10 (INT8-ac/FP32-voc), P01 (FP32-ac/INT8-voc), P11 (INT8/INT8)
     comparing offline (chunk=0) vs streaming (chunk=4), mel fine-structure ripple, periodicity, hop-line, and lead silence.
"""
from __future__ import annotations

import argparse
import copy
import glob
import io
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import torch

from xsr.features import SAMPLE_RATE, LogMel, pcm_to_float
from xsr.g2p import LexiconG2P
from xsr.models.acoustic import AcousticConfig, XsrAcousticModel
from xsr.models.vocos import VocosConfig, XsrVocos
from xsr.qat import fake_quant_rows, int8_weight_ste
from xsr.quality_detectors import (
    compute_hop_line_db,
    compute_lead_silence_ms,
    compute_mcd_db,
    compute_pesq_stoi,
    compute_subband_periodicity_db,
)


def quantize_module_rust_exact(model: torch.nn.Module, is_vocos: bool, postnet_layers: int = 3) -> torch.nn.Module:
    """Clone model and wrap every Rust-quantized Linear + dense Conv1d with exact per-row INT8 simulation."""
    m = copy.deepcopy(model)
    for name, mod in list(m.named_modules()):
        if isinstance(mod, torch.nn.Linear):
            if is_vocos and name == "head":
                continue
            if not is_vocos and (
                name.endswith(".spk_film")
                or name in ("dur_pred.out", "prosody_pred.out", "prosody_proj", "up_stem.mel_proj")
            ):
                continue

            orig_fwd = mod.forward

            def _make_lin_fwd(layer: torch.nn.Linear):
                def _fwd(x: torch.Tensor) -> torch.Tensor:
                    xf = fake_quant_rows(x.float())
                    wf = int8_weight_ste(layer.weight.float())
                    bf = None if layer.bias is None else layer.bias.float()
                    return torch.nn.functional.linear(xf, wf, bf).to(x.dtype)

                return _fwd

            mod.forward = _make_lin_fwd(mod)  # type: ignore[method-assign]
        elif isinstance(mod, torch.nn.Conv1d) and mod.groups == 1:
            if not is_vocos and postnet_layers > 0 and name == f"postnet.convs.{postnet_layers - 1}":
                continue

            def _make_conv_fwd(layer: torch.nn.Conv1d):
                def _fwd(x: torch.Tensor) -> torch.Tensor:
                    # Exact Rust im2col row quantization: unfold (B, C_in*K, T) -> transpose (B, T, C_in*K)
                    b, c_in, t = x.shape
                    k = layer.kernel_size[0]
                    pad = layer.padding[0]
                    stride = layer.stride[0]
                    if pad > 0:
                        xp = torch.nn.functional.pad(x.float(), (pad, pad))
                    else:
                        xp = x.float()
                    cols = xp.unfold(2, k, stride)  # (B, C_in, T_out, K)
                    t_out = cols.shape[2]
                    cols = cols.permute(0, 2, 1, 3).reshape(b * t_out, c_in * k)
                    xq = fake_quant_rows(cols)
                    wq = int8_weight_ste(layer.weight.float().reshape(layer.out_channels, c_in * k))
                    bf = None if layer.bias is None else layer.bias.float()
                    y = torch.nn.functional.linear(xq, wq, bf)
                    return y.reshape(b, t_out, layer.out_channels).transpose(1, 2).to(x.dtype)

                return _fwd

            mod.forward = _make_conv_fwd(mod)  # type: ignore[method-assign]
    return m


def mel_ripple_stats(mel: np.ndarray) -> dict[str, float]:
    """Measure local spectral ripple (RMS of 2nd frequency difference) in low (0..39) vs high (40..79) mel bins."""
    d2 = mel[:, 2:] - 2.0 * mel[:, 1:-1] + mel[:, :-2]
    low = float(np.sqrt(np.mean(d2[:, :38] ** 2)))
    high = float(np.sqrt(np.mean(d2[:, 38:] ** 2)))
    return {"low_mel_ripple": round(low, 4), "high_mel_ripple": round(high, 4)}


def snr_db(ref: np.ndarray, test: np.ndarray) -> float:
    n = min(len(ref), len(test))
    r = ref[:n].astype(np.float64)
    t = test[:n].astype(np.float64)
    return float(10.0 * np.log10((np.sum(r * r) + 1e-12) / (np.sum((r - t) ** 2) + 1e-12)))


def summarize_wavs(wavs: list[np.ndarray], refs: list[np.ndarray] | None = None) -> dict[str, Any]:
    hop_h1, hop_max, leads = [], [], []
    bands: dict[str, list[float]] = {"0.5_1k": [], "1_2k": [], "2_4k": [], "4_8k": []}
    pesqs, stois, mcds, snrs = [], [], [], []
    for i, w in enumerate(wavs):
        hl = compute_hop_line_db(w, sr=SAMPLE_RATE)
        hop_h1.append(hl["h1_db"])
        hop_max.append(hl["max_db"])
        leads.append(compute_lead_silence_ms(w, sr=SAMPLE_RATE))
        pb = compute_subband_periodicity_db(w, sr=SAMPLE_RATE)
        for k, v in pb.items():
            bands[k].append(v)
        if refs is not None:
            r = refs[i]
            p, st = compute_pesq_stoi(r, w, sr=SAMPLE_RATE)
            if p > 0:
                pesqs.append(p)
            if st > 0:
                stois.append(st)
            mcds.append(compute_mcd_db(r, w, sr=SAMPLE_RATE))
            snrs.append(snr_db(r, w))
    out: dict[str, Any] = {
        "n": len(wavs),
        "hop100_h1_db": round(float(np.mean(hop_h1)), 2),
        "hop100_max_db": round(float(np.mean(hop_max)), 2),
        "lead_sil_ms": round(float(np.median(leads)), 1),
        "periodicity_db": {k: round(float(np.mean(v)), 2) for k, v in bands.items()},
    }
    if refs is not None:
        out["pesq_wb"] = round(float(np.mean(pesqs)), 3) if pesqs else None
        out["stoi"] = round(float(np.mean(stois)), 4) if stois else None
        out["mcd_db"] = round(float(np.mean(mcds)), 3) if mcds else None
        out["snr_db"] = round(float(np.mean(snrs)), 2) if snrs else None
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--acoustic-ckpt", default="")
    ap.add_argument("--vocoder-ckpt", default="")
    ap.add_argument("--e2e-ckpt", default="")
    ap.add_argument("--lexicon", required=True)
    ap.add_argument("--parquet-root", required=True)
    ap.add_argument("--max-utts", type=int, default=20)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    t0 = time.time()
    dev = torch.device(a.device if torch.cuda.is_available() or a.device != "cuda" else "cpu")

    if a.e2e_ckpt:
        eck = torch.load(a.e2e_ckpt, map_location=dev, weights_only=False)
        if "acoustic_cfg" in eck and "vocos_cfg" in eck:
            ac_cfg = AcousticConfig.from_dict(eck["acoustic_cfg"])
            voc_cfg = VocosConfig(**eck["vocos_cfg"])
            ac_sd, voc_sd = eck["acoustic"], eck["vocos"]
        else:
            ac_cfg = AcousticConfig.from_dict(eck["cfg"]["acoustic_cfg"])
            voc_cfg = VocosConfig(**eck["cfg"]["vocos_cfg"])
            src = eck.get("ema", eck["model"])
            ac_sd = {k[len("acoustic.") :]: v for k, v in src.items() if k.startswith("acoustic.")}
            voc_sd = {k[len("vocos.") :]: v for k, v in src.items() if k.startswith("vocos.")}
        ac_fp32 = XsrAcousticModel(ac_cfg).to(dev).eval()
        ac_fp32.load_state_dict(ac_sd)
        voc_fp32 = XsrVocos(voc_cfg).to(dev).eval()
        voc_fp32.load_state_dict(voc_sd)
    else:
        ack = torch.load(a.acoustic_ckpt, map_location=dev, weights_only=False)
        vck = torch.load(a.vocoder_ckpt, map_location=dev, weights_only=False)
        ac_cfg = AcousticConfig.from_dict(ack["cfg"])
        voc_cfg = VocosConfig(**vck["cfg"])

        ac_fp32 = XsrAcousticModel(ac_cfg).to(dev).eval()
        ac_fp32.load_state_dict(ack.get("ema", ack["model"]))
        voc_fp32 = XsrVocos(voc_cfg).to(dev).eval()
        voc_fp32.load_state_dict(vck.get("gen_ema", vck.get("gen", vck.get("ema", vck.get("model")))))

    ac_int8 = quantize_module_rust_exact(ac_fp32, is_vocos=False, postnet_layers=ac_cfg.postnet_layers).eval()
    voc_int8 = quantize_module_rust_exact(voc_fp32, is_vocos=True).eval()

    g2p = LexiconG2P(a.lexicon)
    logmel = LogMel()

    shards = sorted(glob.glob(os.path.join(a.parquet_root, "validation.clean", "*.parquet")))
    refs_wav, refs_txt, refs_mel = [], [], []
    for sp in shards:
        tbl = pq.read_table(sp, columns=["id", "text", "audio"])
        for txt, aud in zip(tbl.column("text").to_pylist(), tbl.column("audio").to_pylist(), strict=True):
            raw = aud["bytes"] if isinstance(aud, dict) else aud
            pcm, sr = sf.read(io.BytesIO(raw), dtype="int16")
            if sr != SAMPLE_RATE or len(pcm) < int(1.5 * sr) or len(pcm) > int(9.0 * sr):
                continue
            w = pcm_to_float(pcm)
            refs_wav.append(w.numpy())
            refs_txt.append(txt)
            refs_mel.append(logmel(w))
            if len(refs_wav) >= a.max_utts:
                break
        if len(refs_wav) >= a.max_utts:
            break

    gt_ripples = [mel_ripple_stats(m.numpy()) for m in refs_mel]
    report: dict[str, Any] = {
        "n_utts": len(refs_wav),
        "natural_gt": {
            **summarize_wavs(refs_wav),
            "low_mel_ripple": round(float(np.mean([r["low_mel_ripple"] for r in gt_ripples])), 4),
            "high_mel_ripple": round(float(np.mean([r["high_mel_ripple"] for r in gt_ripples])), 4),
        },
    }

    # 1. GT-Mel Copy-Synthesis: FP32 vs Rust-exact INT8 Vocos
    cs_fp32, cs_int8 = [], []
    with torch.no_grad():
        for m in refs_mel:
            m_t = m.unsqueeze(0).to(dev)
            w_f = np.clip(voc_fp32(m_t)[0].float().cpu().numpy(), -1.0, 1.0)
            w_q = np.clip(voc_int8(m_t)[0].float().cpu().numpy(), -1.0, 1.0)
            cs_fp32.append(w_f)
            cs_int8.append(w_q)

    report["copy_synth_fp32"] = summarize_wavs(cs_fp32, refs=refs_wav)
    report["copy_synth_int8"] = summarize_wavs(cs_int8, refs=refs_wav)
    report["vocos_int8_vs_fp32_snr_db"] = round(
        float(np.mean([snr_db(f, q) for f, q in zip(cs_fp32, cs_int8, strict=True)])), 2
    )

    # 2. End-to-End 2x2 Matrix: P00, P10, P01, P11 (streaming chunk=4)
    matrix_cfgs = [
        ("P00_fp32_fp32", ac_fp32, voc_fp32),
        ("P10_int8_fp32", ac_int8, voc_fp32),
        ("P01_fp32_int8", ac_fp32, voc_int8),
        ("P11_int8_int8", ac_int8, voc_int8),
    ]
    pred_ripples_fp32 = []
    with torch.no_grad():
        for tag, ac_m, voc_m in matrix_cfgs:
            wavs = []
            for txt in refs_txt:
                ids = torch.tensor([g2p.encode(txt)], dtype=torch.long, device=dev)
                plens = torch.tensor([ids.shape[1]], dtype=torch.long, device=dev)
                spks = torch.tensor([0], dtype=torch.long, device=dev)
                out = ac_m(ids, plens, spks, chunk=4)
                mel_p = out["mel_raw"]
                if tag == "P00_fp32_fp32":
                    pred_ripples_fp32.append(mel_ripple_stats(mel_p[0].float().cpu().numpy()))
                w = np.clip(voc_m(mel_p)[0].float().cpu().numpy(), -1.0, 1.0)
                wavs.append(w)
            entry = summarize_wavs(wavs)
            if tag == "P00_fp32_fp32":
                entry["low_mel_ripple"] = round(float(np.mean([r["low_mel_ripple"] for r in pred_ripples_fp32])), 4)
                entry["high_mel_ripple"] = round(float(np.mean([r["high_mel_ripple"] for r in pred_ripples_fp32])), 4)
            report[tag] = entry

    report["elapsed_s"] = round(time.time() - t0, 1)
    out_p = Path(a.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
