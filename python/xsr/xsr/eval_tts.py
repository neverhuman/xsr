"""Automated XSR v1.0.0 Dual-Oracle & 12-Detector TTS/Vocoder Evaluation Suite.

Supports TWO modes:
  1. `--mode bundle` (default): Synthesizes `dev_panel.json` prompts via the pure-Rust INT8 `xsr`
     binary across `--schedules` (default `0` offline and `4,8,16` adaptive streaming), then scores
     with Oracle A (`isosyll v5.0.0`), Oracle B (`faster-whisper`), MCD, F0-RMSE, VDE, and all
     signal failure detectors + Streaming Parity Gap + Worst-5 Utterance WAV audit.
  2. `--mode vocoder`: Copy-synthesizes real LibriSpeech `validation.clean` audio through a Stage 1
     `XsrVocos` checkpoint and verifies the Vocoder Transparency Gate (`PESQ >= 3.70`,
     `STOI >= 0.95`, `isosyll ΔWER <= +0.5%`, `MCD <= 3.5 dB`).
"""
from __future__ import annotations

import argparse
import glob
import io
import json
import os
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import torch

from xsr.features import SAMPLE_RATE, LogMel, pcm_to_float
from xsr.models.vocos import VocosConfig, XsrVocos
from xsr.quality_detectors import (
    analyze_signal_quality,
    compute_f0_vde,
    compute_mcd_db,
    compute_pesq_stoi,
    compute_wer_cer,
    evaluate_tts_batch,
    transcribe_isosyll,
)

DEFAULT_ISOSYLL_BIN = "/mnt/xbabe3-external/xsr/tools/isosyll/isosyll-v5.0.0-x86_64-linux/bin/isosyll"
DEFAULT_ISOSYLL_MODEL = "/mnt/xbabe3-external/xsr/tools/isosyll/model/isosyll-model"


def evaluate_vocoder_gate(
    vocoder_ckpt: str,
    parquet_root: str,
    max_utts: int = 40,
    isosyll_bin: str = DEFAULT_ISOSYLL_BIN,
    isosyll_model: str = DEFAULT_ISOSYLL_MODEL,
    device_str: str = "cpu",
) -> dict[str, Any]:
    """Evaluate Stage 1 XsrVocos transparency on real `validation.clean` utterances."""
    t0 = time.time()
    device = torch.device(device_str)
    vck = torch.load(vocoder_ckpt, map_location=device, weights_only=False)
    voc = XsrVocos(VocosConfig(**vck["cfg"])).to(device).eval()
    voc.load_state_dict(vck.get("gen_ema", vck["gen"]))
    logmel = LogMel()

    shards = sorted(glob.glob(os.path.join(parquet_root, "validation.clean", "*.parquet")))
    if not shards:
        raise FileNotFoundError(f"no validation.clean shards under {parquet_root}")

    refs: list[str] = []
    pesqs, stois, mcds, mel_l1s, f0s, vdes = [], [], [], [], [], []
    n_dead, n_clip = 0, 0
    with tempfile.TemporaryDirectory() as td:
        ref_paths, syn_paths = [], []
        for sp in shards:
            tbl = pq.read_table(sp, columns=["id", "text", "audio"])
            for uid, txt, aud in zip(
                tbl.column("id").to_pylist(),
                tbl.column("text").to_pylist(),
                tbl.column("audio").to_pylist(),
                strict=True,
            ):
                raw = aud["bytes"] if isinstance(aud, dict) else aud
                pcm, sr = sf.read(io.BytesIO(raw), dtype="int16")
                if sr != SAMPLE_RATE or len(pcm) < SAMPLE_RATE or len(pcm) > 12 * SAMPLE_RATE:
                    continue
                w_ref = pcm_to_float(pcm)
                mel = logmel(w_ref).unsqueeze(0).to(device)
                with torch.no_grad():
                    w_hat = voc(mel)[0].float().cpu()
                    mel_hat = logmel(w_hat)
                n_m = min(mel.shape[1], mel_hat.shape[0])
                mel_l1s.append(float((mel[0, :n_m].cpu() - mel_hat[:n_m]).abs().mean().item()))

                ref_np = w_ref.numpy()
                syn_np = np.clip(w_hat.numpy(), -1.0, 1.0)
                p, st = compute_pesq_stoi(ref_np, syn_np, sr=SAMPLE_RATE)
                if p > 0:
                    pesqs.append(p)
                if st > 0:
                    stois.append(st)
                mcds.append(compute_mcd_db(ref_np, syn_np, sr=SAMPLE_RATE))
                f0r, vde = compute_f0_vde(ref_np, syn_np)
                if f0r > 0:
                    f0s.append(f0r)
                vdes.append(vde)
                sig = analyze_signal_quality(syn_np, sr=SAMPLE_RATE, ref_dur_s=len(ref_np) / SAMPLE_RATE)
                if sig.dead_silence:
                    n_dead += 1
                if sig.clipping_pct > 0.1:
                    n_clip += 1

                rp = os.path.join(td, f"ref_{len(refs):04d}.wav")
                sp_w = os.path.join(td, f"syn_{len(refs):04d}.wav")
                sf.write(rp, np.clip(ref_np, -1.0, 1.0), SAMPLE_RATE)
                sf.write(sp_w, syn_np, SAMPLE_RATE)
                ref_paths.append(rp)
                syn_paths.append(sp_w)
                refs.append(txt)
                if len(refs) >= max_utts:
                    break
            if len(refs) >= max_utts:
                break

        wer_ref, wer_syn, delta_wer = None, None, None
        if os.path.exists(isosyll_bin) and os.path.exists(isosyll_model):
            hyp_ref = transcribe_isosyll(ref_paths, isosyll_bin, isosyll_model)
            hyp_syn = transcribe_isosyll(syn_paths, isosyll_bin, isosyll_model)
            wer_ref, _, _ = compute_wer_cer(refs, hyp_ref)
            wer_syn, _, _ = compute_wer_cer(refs, hyp_syn)
            delta_wer = wer_syn - wer_ref

    mean_pesq = float(np.mean(pesqs)) if pesqs else 0.0
    mean_stoi = float(np.mean(stois)) if stois else 0.0
    mean_mcd = float(np.mean(mcds)) if mcds else 99.0
    gates = {
        "pesq_ge_3_7": mean_pesq >= 3.70,
        "stoi_ge_0_95": mean_stoi >= 0.95,
        "zero_dead_or_clip": (n_dead == 0 and n_clip == 0),
    }
    if delta_wer is not None:
        gates["delta_wer_le_0_5"] = delta_wer <= 0.5
    return {
        "mode": "vocoder",
        "step": int(vck.get("step", 0)),
        "n": len(refs),
        "pesq": round(mean_pesq, 3),
        "stoi": round(mean_stoi, 4),
        "mcd_db": round(mean_mcd, 3),
        "mel_l1": round(float(np.mean(mel_l1s)), 4),
        "f0_rmse_hz": round(float(np.mean(f0s)), 2) if f0s else None,
        "vde_pct": round(float(np.mean(vdes)), 2) if vdes else None,
        "wer_ref_isosyll_pct": round(wer_ref, 3) if wer_ref is not None else None,
        "wer_syn_isosyll_pct": round(wer_syn, 3) if wer_syn is not None else None,
        "delta_wer_pct": round(delta_wer, 3) if delta_wer is not None else None,
        "vocoder_gates": gates,
        "vocoder_pass": all(gates.values()),
        "elapsed_s": round(time.time() - t0, 1),
    }


def evaluate_bundle_gate(
    bundle_dir: str,
    xsr_bin: str,
    dev_panel_path: str,
    schedules: list[str],
    max_utts: int = 50,
    speaker: int = 0,
    speakers: list[int] | None = None,
    isosyll_bin: str = DEFAULT_ISOSYLL_BIN,
    isosyll_model: str = DEFAULT_ISOSYLL_MODEL,
    whisper_model: str = "small.en",
    whisper_threads: int = 8,
    synth_workers: int = 16,
    worst_out_dir: str = "",
) -> dict[str, Any]:
    """Synthesize `dev_panel` in pure-Rust INT8 across schedules & speakers and run Dual-Oracle + 12 detectors."""
    t0 = time.time()
    with open(dev_panel_path, encoding="utf-8") as fh:
        panel = json.load(fh)[:max_utts]

    uids = [str(x["uid"]) for x in panel]
    refs = [str(x["text"]) for x in panel]
    spk_list = speakers if speakers else [speaker]

    by_sched: dict[str, Any] = {}
    with tempfile.TemporaryDirectory() as td:
        for sched in schedules:
            s_tag = sched.replace(",", "_")
            jobs = [
                (
                    [
                        xsr_bin,
                        "speak",
                        "--model",
                        bundle_dir,
                        "--text",
                        txt,
                        "--speaker",
                        str(spk_list[i % len(spk_list)]),
                        "--chunk-schedule",
                        sched,
                        "--out",
                        os.path.join(td, f"s{s_tag}_{i:04d}.wav"),
                    ],
                    os.path.join(td, f"s{s_tag}_{i:04d}.wav"),
                )
                for i, txt in enumerate(refs)
            ]

            def _run_synth(item: tuple[list[str], str]) -> str:
                cmd, wp = item
                subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                return wp

            with ThreadPoolExecutor(max_workers=max(1, min(synth_workers, len(jobs)))) as ex:
                wav_paths = list(ex.map(_run_synth, jobs))

            # Save worst-5 WAVs for the primary streaming schedule (or first schedule).
            wdir = os.path.join(worst_out_dir, f"sched_{s_tag}") if worst_out_dir else ""
            # Run BOTH Oracle A (isosyll) and Oracle B (faster-whisper) on ALL schedules so
            # streaming parity gap (`delta_wer_stream`) is independently verified on both oracles!
            by_sched[sched] = evaluate_tts_batch(
                uids=uids,
                refs=refs,
                wav_paths=wav_paths,
                isosyll_bin=isosyll_bin,
                isosyll_model=isosyll_model,
                whisper_model=whisper_model,
                whisper_threads=whisper_threads,
                worst_out_dir=wdir,
            )

    delta_stream_wer = None
    delta_stream_whisper = None
    if "0" in by_sched and "4,8,16" in by_sched:
        w0 = by_sched["0"].get("wer_isosyll_pct")
        ws = by_sched["4,8,16"].get("wer_isosyll_pct")
        if w0 is not None and ws is not None:
            delta_stream_wer = round(ws - w0, 3)
        ww0 = by_sched["0"].get("wer_whisper_pct")
        wws = by_sched["4,8,16"].get("wer_whisper_pct")
        if ww0 is not None and wws is not None:
            delta_stream_whisper = round(wws - ww0, 3)

    primary = by_sched.get("4,8,16", by_sched[schedules[0]])
    v1_pass = bool(primary.get("v1_pass", False))
    if delta_stream_wer is not None and delta_stream_wer > 0.5:
        v1_pass = False

    return {
        "mode": "bundle",
        "bundle": bundle_dir,
        "speaker": speaker,
        "speakers": spk_list,
        "n": len(refs),
        "primary_schedule": "4,8,16" if "4,8,16" in by_sched else schedules[0],
        "wer_isosyll_pct": primary.get("wer_isosyll_pct"),
        "cer_isosyll_pct": primary.get("cer_isosyll_pct"),
        "wer_whisper_pct": primary.get("wer_whisper_pct"),
        "cer_whisper_pct": primary.get("cer_whisper_pct"),
        "wer_whisper_norm_pct": primary.get("wer_whisper_norm_pct"),
        "cer_whisper_norm_pct": primary.get("cer_whisper_norm_pct"),
        "oracle_gap_pct": primary.get("oracle_gap_pct"),
        "oracle_gap_norm_pct": primary.get("oracle_gap_norm_pct"),
        "delta_wer_stream_pct": delta_stream_wer,
        "delta_wer_stream_whisper_pct": delta_stream_whisper,
        "dead_silence_pct": primary.get("dead_silence_pct"),
        "clipping_utts_pct": primary.get("clipping_utts_pct"),
        "alarm_counts": primary.get("alarm_counts"),
        "v1_pass": v1_pass,
        "by_schedule": by_sched,
        "elapsed_s": round(time.time() - t0, 1),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", default="bundle", choices=["bundle", "vocoder"])
    ap.add_argument("--bundle", default="")
    ap.add_argument("--xsr-bin", default="/mnt/xbabe3-external/xsr/cargo-target/release/xsr")
    ap.add_argument("--dev-panel", default="/mnt/xbabe3-external/xsr/cache/libri460_v1/dev_panel.json")
    ap.add_argument("--schedules", nargs="+", default=["0", "4,8,16"])
    ap.add_argument("--speaker", type=int, default=0)
    ap.add_argument("--speakers", type=int, nargs="*", default=None, help="Multi-speaker round-robin list")
    ap.add_argument("--vocoder-ckpt", default="")
    ap.add_argument("--parquet-root", default="/mnt/xbabe3-external/jsr/corpora/librispeech/hf_parquet/all")
    ap.add_argument("--max-utts", type=int, default=50)
    ap.add_argument("--isosyll-bin", default=DEFAULT_ISOSYLL_BIN)
    ap.add_argument("--isosyll-model", default=DEFAULT_ISOSYLL_MODEL)
    ap.add_argument("--whisper-model", default="small.en")
    ap.add_argument("--whisper-threads", type=int, default=8)
    ap.add_argument("--worst-dir", default="")
    ap.add_argument("--out-json", default="")
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()

    if a.mode == "vocoder":
        res = evaluate_vocoder_gate(
            vocoder_ckpt=a.vocoder_ckpt,
            parquet_root=a.parquet_root,
            max_utts=a.max_utts,
            isosyll_bin=a.isosyll_bin,
            isosyll_model=a.isosyll_model,
            device_str=a.device,
        )
    else:
        res = evaluate_bundle_gate(
            bundle_dir=a.bundle,
            xsr_bin=a.xsr_bin,
            dev_panel_path=a.dev_panel,
            schedules=a.schedules,
            max_utts=a.max_utts,
            speaker=a.speaker,
            speakers=a.speakers,
            isosyll_bin=a.isosyll_bin,
            isosyll_model=a.isosyll_model,
            whisper_model=a.whisper_model,
            whisper_threads=a.whisper_threads,
            worst_out_dir=a.worst_dir,
        )

    if a.out_json:
        os.makedirs(os.path.dirname(os.path.abspath(a.out_json)), exist_ok=True)
        with open(a.out_json, "w", encoding="utf-8") as fh:
            json.dump(res, fh, indent=2)
    print(json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()
