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
import io
import json
import os
import time
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch

from xsr.data import acoustic_rows, parquet_shards
from xsr.export import sha256_file
from xsr.features import LOG_F0_MEAN, LOG_F0_STD, SAMPLE_RATE, extract_f0_energy, make_logmel, pcm_to_float
from xsr.g2p import LexiconG2P, MfaPhoneStore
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
    mid = mel.shape[1] // 2 - 2
    low = float(np.sqrt(np.mean(d2[:, :mid] ** 2)))
    high = float(np.sqrt(np.mean(d2[:, mid:] ** 2)))
    return {"low_mel_ripple": round(low, 4), "high_mel_ripple": round(high, 4)}


def snr_db(ref: np.ndarray, test: np.ndarray) -> float:
    n = min(len(ref), len(test))
    r = ref[:n].astype(np.float64)
    t = test[:n].astype(np.float64)
    return float(10.0 * np.log10((np.sum(r * r) + 1e-12) / (np.sum((r - t) ** 2) + 1e-12)))


def summarize_wavs(wavs: list[np.ndarray], refs=None, *, sr=SAMPLE_RATE, hop_hz=100.0,
                   aligned_metrics=True) -> dict[str, Any]:
    harmonics = {name: [] for name in ("h1_db", "h2_db", "h3_db", "max_db")}
    fixed = {name: [] for name in harmonics}
    leads = []
    bands: dict[str, list[float]] = {"0.5_1k": [], "1_2k": [], "2_4k": [], "4_8k": []}
    pesqs, stois, mcds, snrs = [], [], [], []
    for i, w in enumerate(wavs):
        hl = compute_hop_line_db(w, sr=sr, hop_hz=hop_hz)
        fixed_hl = compute_hop_line_db(w, sr=sr, hop_hz=100.0)
        for name in harmonics:
            harmonics[name].append(hl[name])
            fixed[name].append(fixed_hl[name])
        leads.append(compute_lead_silence_ms(w, sr=sr))
        pb = compute_subband_periodicity_db(w, sr=sr)
        for k, v in pb.items():
            bands[k].append(v)
        if refs is not None:
            r = refs[i]
            if aligned_metrics and sr == SAMPLE_RATE:
                p, st = compute_pesq_stoi(r, w, sr=sr)
                if p > 0:
                    pesqs.append(p)
                if st > 0:
                    stois.append(st)
                mcds.append(compute_mcd_db(r, w, sr=sr))
            snrs.append(snr_db(r, w))
    out: dict[str, Any] = {
        "n": len(wavs),
        "native_hop_hz": hop_hz,
        "native_hop_db": {k: round(float(np.mean(v)), 2) for k, v in harmonics.items()},
        **{f"hop100_{k}": round(float(np.mean(v)), 2) for k, v in fixed.items()},
        "lead_sil_ms": round(float(np.median(leads)), 1),
        "periodicity_db": {k: round(float(np.mean(v)), 2) for k, v in bands.items()},
    }
    if refs is not None:
        out["pesq_wb"] = round(float(np.mean(pesqs)), 3) if pesqs else None
        out["stoi"] = round(float(np.mean(stois)), 4) if stois else None
        out["mcd_db"] = round(float(np.mean(mcds)), 3) if mcds else None
        out["snr_db"] = round(float(np.mean(snrs)), 2) if snrs else None
    return out


def hop_strata(wavs, profile):
    """Use consecutive 0.5 s windows, preserving their sample clock in the FFT."""
    strata = {"unvoiced": [], "voiced_50_125": [], "voiced_125_200": [], "voiced_200_650": []}
    size = profile.sample_rate // 2
    frames = profile.num_frames(size)
    for wav in wavs:
        pcm = np.rint(np.clip(wav, -1.0, 1.0) * 32767.0).astype(np.int16)
        lf0, vuv, log_e, _ = extract_f0_energy(pcm, refine_f0=True, profile=profile)
        for sample in range(0, len(wav) - size + 1, size):
            frame = round(sample / profile.hop_samples)
            active = log_e[frame:frame + frames] > -0.5
            voiced = vuv[frame:frame + frames] == 1
            if active.mean() < 0.30:
                continue
            if voiced.mean() >= 0.65:
                f0 = np.exp(lf0[frame:frame + frames][voiced] * LOG_F0_STD + LOG_F0_MEAN)
                hz = np.median(f0)
                key = "voiced_50_125" if hz < 125 else "voiced_125_200" if hz < 200 else "voiced_200_650"
            elif voiced.mean() <= 0.10:
                key = "unvoiced"
            else:
                continue
            region = wav[sample:sample + size]
            strata[key].append({
                name: compute_hop_line_db(region, sr=profile.sample_rate, hop_hz=hz)
                for name, hz in (("native", profile.frame_rate), ("fixed", 100.0))
            })
    return {
        key: {
            "windows": len(windows),
            **{
                f"{kind}_{metric}": float(np.mean([w[kind][metric] for w in windows])) if windows else None
                for kind in ("native", "fixed") for metric in ("h1_db", "h2_db", "h3_db", "max_db")
            },
        }
        for key, windows in strata.items()
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--acoustic-ckpt", default="")
    ap.add_argument("--vocoder-ckpt", default="")
    ap.add_argument("--e2e-ckpt", default="")
    ap.add_argument("--lexicon", required=True)
    ap.add_argument("--parquet-root")
    ap.add_argument("--matched-manifest", type=Path, help="Use the exact captured natural audio, text and speaker rows")
    ap.add_argument("--split", default="validation.clean")
    ap.add_argument("--speakers", help="speakers.json for matched voice comparisons")
    ap.add_argument("--mfa", help="Matching phone alignment NPZ for reference durations")
    ap.add_argument("--uid-list", type=Path, help="One held-out utterance ID per line")
    ap.add_argument("--rust-bin")
    ap.add_argument("--rust-bundle", type=Path)
    ap.add_argument("--hop-strata", action="store_true", help="Measure voiced, unvoiced, and F0-stratified hop artifacts")
    ap.add_argument("--skip-simulated-int8", action="store_true", help="Use FP32 and the actual Rust INT8 export")
    ap.add_argument("--skip-aligned-metrics", action="store_true", help="Skip PESQ, STOI and DTW mel-cepstral distance")
    ap.add_argument("--max-utts", type=int, help="Defaults to the complete matched manifest or 20 parquet rows")
    ap.add_argument("--out-wavs", type=Path, help="Save waveform pairs by rendering and utterance ID")
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    if bool(a.rust_bin) != bool(a.rust_bundle):
        ap.error("--rust-bin and --rust-bundle must be supplied together")
    if a.mfa and not (a.speakers or a.matched_manifest):
        ap.error("--mfa requires matched identities from --speakers")
    if bool(a.matched_manifest) == bool(a.parquet_root):
        ap.error("provide either --matched-manifest or --parquet-root")
    if a.max_utts is not None and a.max_utts < 1:
        ap.error("--max-utts must be positive")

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

    matrix_cfgs = [("P00_fp32_fp32", ac_fp32, voc_fp32)]
    voc_int8 = None
    if not a.skip_simulated_int8:
        ac_int8 = quantize_module_rust_exact(ac_fp32, is_vocos=False, postnet_layers=ac_cfg.postnet_layers).eval()
        voc_int8 = quantize_module_rust_exact(voc_fp32, is_vocos=True).eval()
        matrix_cfgs.extend([
            ("P10_int8_fp32", ac_int8, voc_fp32), ("P01_fp32_int8", ac_fp32, voc_int8),
            ("P11_int8_int8", ac_int8, voc_int8),
        ])

    profile = voc_cfg.feature_profile
    g2p = LexiconG2P.from_tsv(a.lexicon)
    logmel = make_logmel(profile)
    mapping = json.loads(Path(a.speakers).read_text())["id_to_idx"] if a.speakers else None
    mfa = MfaPhoneStore(a.mfa) if a.mfa else None
    allowed = set(a.uid_list.read_text().splitlines()) if a.uid_list else None

    shards = parquet_shards(a.parquet_root, a.split) if a.parquet_root else []
    refs_wav, refs_txt, refs_mel, refs_prosody, refs_spk, refs_uid = [], [], [], [], [], []
    if a.matched_manifest:
        rows = [json.loads(line) for line in a.matched_manifest.read_text().splitlines()]
        if not rows or len({r["uid"] for r in rows}) != len(rows):
            ap.error("matched manifest must contain distinct utterance IDs")
        max_utts = a.max_utts or len(rows)
        for row in rows[:max_utts]:
            uid = row["uid"]
            if mfa is not None and uid not in mfa:
                ap.error(f"missing matched alignment for {uid}")
            # Existing matched receipts store paths relative to the study directory.
            wav_path = a.matched_manifest.parent / row["natural"]
            if not wav_path.exists():
                wav_path = a.matched_manifest.parent.parent / row["natural"]
            pcm, sr = sf.read(wav_path, dtype="int16")
            if sr != profile.sample_rate or pcm.ndim != 1:
                ap.error(f"matched input geometry differs from the checkpoint: {uid}")
            refs_wav.append(pcm_to_float(pcm).numpy())
            refs_txt.append(row.get("text_sc", row["text"]))
            refs_spk.append(int(row["idx"]))
            refs_uid.append(uid)
    else:
        max_utts = a.max_utts or 20
        for uid, txt, spk, raw in (row for shard in shards for row in acoustic_rows(shard)):
            if allowed is not None and uid not in allowed:
                continue
            model_speaker = mapping.get(str(spk)) if mapping is not None else 0
            if model_speaker is None or (mfa is not None and uid not in mfa):
                continue
            pcm, sr = sf.read(io.BytesIO(raw), dtype="int16")
            if sr != profile.sample_rate or pcm.ndim != 1 or not 1.5 * sr <= len(pcm) <= 9.0 * sr:
                continue
            refs_wav.append(pcm_to_float(pcm).numpy())
            refs_txt.append(txt)
            refs_spk.append(model_speaker)
            refs_uid.append(uid)
            if len(refs_wav) >= max_utts:
                break
    if not refs_wav:
        ap.error("no reference utterances satisfy the split, identity and alignment filters")
    for wav in refs_wav:
        refs_mel.append(logmel(torch.from_numpy(wav)))
        pcm = np.rint(wav * 32768).astype(np.int16)
        prosody = extract_f0_energy(pcm, refine_f0=True, profile=profile)[:3]
        refs_prosody.append(torch.from_numpy(np.stack(prosody, axis=-1)).unsqueeze(0).to(dev))

    def summarize(wavs, refs=None, *, tag=None):
        result = summarize_wavs(
            wavs, refs, sr=profile.sample_rate, hop_hz=profile.frame_rate,
            aligned_metrics=not a.skip_aligned_metrics,
        )
        if a.hop_strata:
            result["hop_strata"] = hop_strata(wavs, profile)
        if a.out_wavs is not None and tag is not None:
            output = a.out_wavs / tag
            output.mkdir(parents=True, exist_ok=True)
            for uid, wav in zip(refs_uid, wavs, strict=True):
                sf.write(output / f"{uid}.wav", wav, profile.sample_rate, subtype="PCM_16")
        return result

    gt_ripples = [mel_ripple_stats(m.numpy()) for m in refs_mel]
    report: dict[str, Any] = {
        "n_utts": len(refs_wav),
        "matched_speakers": mapping is not None or a.matched_manifest is not None,
        "matched_manifest_sha256": sha256_file(a.matched_manifest) if a.matched_manifest else None,
        "aligned_metrics": not a.skip_aligned_metrics,
        "utterance_ids": refs_uid,
        "python_checkpoint_sha256": sha256_file(a.e2e_ckpt) if a.e2e_ckpt else None,
        "natural_gt": {
            **summarize(refs_wav, tag="natural_gt"),
            "low_mel_ripple": round(float(np.mean([r["low_mel_ripple"] for r in gt_ripples])), 4),
            "high_mel_ripple": round(float(np.mean([r["high_mel_ripple"] for r in gt_ripples])), 4),
        },
    }

    # 1. GT-Mel Copy-Synthesis: FP32 vs Rust-exact INT8 Vocos
    cs_fp32, cs_int8 = [], []
    with torch.no_grad():
        for m, prosody in zip(refs_mel, refs_prosody, strict=True):
            m_t = m.unsqueeze(0).to(dev)
            w_f = voc_fp32(m_t, prosody=prosody)[0].float().cpu().numpy()
            cs_fp32.append(w_f)
            if voc_int8 is not None:
                cs_int8.append(voc_int8(m_t, prosody=prosody)[0].float().cpu().numpy())

    report["copy_synth_fp32"] = summarize(cs_fp32, refs=refs_wav, tag="copy_synth_fp32")
    if cs_int8:
        report["copy_synth_int8"] = summarize(cs_int8, refs=refs_wav, tag="copy_synth_int8")
        report["vocos_int8_vs_fp32_snr_db"] = round(
            float(np.mean([snr_db(f, q) for f, q in zip(cs_fp32, cs_int8, strict=True)])), 2
        )

    # End-to-end rendering on the release chunk schedule.
    pred_ripples_fp32 = []
    with torch.no_grad():
        for tag, ac_m, voc_m in matrix_cfgs:
            wavs = []
            aligned_ref, aligned_pred, aligned_pitch = [], [], []
            for idx, (txt, speaker) in enumerate(zip(refs_txt, refs_spk, strict=True)):
                phones = g2p.encode(txt, punctuation_prosody=ac_cfg.punctuation_prosody)
                ids = torch.tensor([phones], dtype=torch.long, device=dev)
                plens = torch.tensor([ids.shape[1]], dtype=torch.long, device=dev)
                spks = torch.tensor([speaker], dtype=torch.long, device=dev)
                out = ac_m(ids, plens, spks, chunk=(4, 8, 16))
                length = int(out["len_100"][0])
                mel_p = out["mel_raw"][:, :length]
                if tag == "P00_fp32_fp32":
                    pred_ripples_fp32.append(mel_ripple_stats(mel_p[0].float().cpu().numpy()))
                w = voc_m(mel_p, prosody=out["vocoder_prosody"][:, :length])[0].float().cpu().numpy()
                wavs.append(w)
                if mfa is not None:
                    frames = refs_mel[idx].shape[0]
                    phones, durs = mfa.aligned_tokens_and_durations(
                        refs_uid[idx], frames, profile=profile,
                        punctuation_text=txt if ac_cfg.punctuation_prosody else None,
                    )
                    ids = torch.as_tensor(phones[None], device=dev)
                    plens = torch.tensor([ids.shape[1]], device=dev)
                    out = ac_m(ids, plens, spks, durs_100=torch.as_tensor(durs[None], device=dev), chunk=(4, 8, 16))
                    mel_p = out["mel_raw"][:, :frames]
                    pred_prosody = out["vocoder_prosody"][:, :frames]
                    aligned_pred.append(voc_m(mel_p, prosody=pred_prosody)[0].float().cpu().numpy())
                    aligned_ref.append(voc_m(mel_p, prosody=refs_prosody[idx])[0].float().cpu().numpy())
                    if voc_cfg.prosody_conditioning:
                        pitch_only = torch.cat((refs_prosody[idx][..., :1], pred_prosody[..., 1:]), dim=-1)
                        aligned_pitch.append(voc_m(mel_p, prosody=pitch_only)[0].float().cpu().numpy())
            entry = summarize(wavs, tag=tag)
            if aligned_ref:
                for condition, rendered in (("reference_prosody", aligned_ref), ("predicted_prosody", aligned_pred),
                                            ("reference_pitch_only", aligned_pitch)):
                    if rendered:
                        label = f"reference_duration_{condition}"
                        entry[label] = summarize(rendered, refs=refs_wav, tag=f"{tag}/{label}")
            if tag == "P00_fp32_fp32":
                entry["low_mel_ripple"] = round(float(np.mean([r["low_mel_ripple"] for r in pred_ripples_fp32])), 4)
                entry["high_mel_ripple"] = round(float(np.mean([r["high_mel_ripple"] for r in pred_ripples_fp32])), 4)
            report[tag] = entry

    if a.rust_bundle:
        arch = json.loads((a.rust_bundle / "arch.json").read_text())
        catalog = arch.get("voice_catalog", {}).get("voices", [])
        by_speaker = {voice["speaker"]: voice["id"] for voice in catalog}
        waveforms = []
        with tempfile.TemporaryDirectory() as tmp:
            wav_path = Path(tmp) / "synthesis.wav"
            for text, speaker in zip(refs_txt, refs_spk, strict=True):
                selection = ["--voice", by_speaker[speaker]] if catalog else ["--speaker", str(speaker)]
                subprocess.run(
                    [a.rust_bin, "stream", "--model", str(a.rust_bundle), "--text", text,
                     *selection, "--chunk-schedule", "4,8,16", "--speed", "1",
                     "--max-lead-sil-ms", "0", "-o", str(wav_path)],
                    check=True, capture_output=True,
                )
                wav, sr = sf.read(wav_path, dtype="float32")
                if sr != profile.sample_rate:
                    raise ValueError("Rust export and reference audio rates differ")
                waveforms.append(wav)
        report["rust_bundle_manifest_sha256"] = sha256_file(a.rust_bundle / "MANIFEST.json")
        report["rust_binary_sha256"] = sha256_file(a.rust_bin)
        report["rust_export"] = summarize(waveforms, tag="rust_export")

    report["elapsed_s"] = round(time.time() - t0, 1)
    out_p = Path(a.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
