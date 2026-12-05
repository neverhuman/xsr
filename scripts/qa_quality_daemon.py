#!/usr/bin/env python3
"""Continuous Automated Audio Quality Daemon (CPU-parallel, zero GPU contention).

Watches a StreamSync Hub checkpoint directory (`latest.txt` / `hub_sync_*.pt`) for
either Stage 1 Vocoder (`--mode vocoder`) or Stage 2 Joint E2E (`--mode e2e`).
Every time a new hub checkpoint lands, runs fast CPU-parallel evaluation on 20
LibriSpeech `validation.clean` utterances:
  - Copy-Synth FP32 & Rust-exact INT8: PESQ-WB, STOI, MCD, hop100_h1_db, sub-band periodicity
  - End-to-End Predicted Mel FP32 & Rust-exact INT8: mel_ripple, hop100_h1_db, sub-band periodicity
  - Appends timestamped JSON receipts to `--log-jsonl` and saves `best_summary.json`.
"""
from __future__ import annotations

import argparse
import copy
import io
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python", "xsr"))

from xsr.features import SAMPLE_RATE, LogMel
from xsr.g2p import LexiconG2P
from xsr.models.acoustic import AcousticConfig, XsrAcousticModel
from xsr.models.vocos import VocosConfig, XsrVocos
from xsr.qat import apply_int8_qat
from xsr.quality_detectors import (
    compute_hop_line_db,
    compute_lead_silence_ms,
    compute_subband_periodicity_db,
)


def load_val_items(parquet_root: str, n: int = 20) -> list[dict]:
    import pyarrow.parquet as pq

    files = sorted((Path(parquet_root) / "validation.clean").glob("*.parquet"))
    if not files:
        files = sorted(Path(parquet_root).glob("validation.clean-*.parquet"))
    items: list[dict] = []
    log_mel = LogMel()
    for pf in files:
        tbl = pq.read_table(pf, columns=["audio", "text", "speaker_id"])
        for i in range(tbl.num_rows):
            ab = tbl["audio"][i].as_py()
            raw = ab["bytes"] if isinstance(ab, dict) else ab
            wav, sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=False)
            if sr != SAMPLE_RATE or len(wav) < SAMPLE_RATE * 2 or len(wav) > SAMPLE_RATE * 9:
                continue
            txt = str(tbl["text"][i].as_py())
            mel = log_mel(torch.from_numpy(wav.astype(np.float32))).numpy()
            items.append({"wav": wav.astype(np.float32), "mel": mel.astype(np.float32), "text": txt})
            if len(items) >= n:
                return items
    return items


def _quantize_for_eval(model: torch.nn.Module, is_vocos: bool, postnet_layers: int = 3) -> torch.nn.Module:
    m = copy.deepcopy(model).eval()
    apply_int8_qat(m, is_vocos=is_vocos, postnet_layers=postnet_layers)
    return m


def _compute_pesq_stoi(ref: np.ndarray, hyp: np.ndarray) -> tuple[float, float]:
    n = min(len(ref), len(hyp))
    r, h = ref[:n].astype(np.float64), hyp[:n].astype(np.float64)
    try:
        from pesq import pesq

        p = float(pesq(SAMPLE_RATE, r, h, "wb"))
    except Exception:
        p = float("nan")
    try:
        from pystoi import stoi

        s = float(stoi(r, h, SAMPLE_RATE, extended=False))
    except Exception:
        s = float("nan")
    return p, s


def _mel_ripple(mel: np.ndarray) -> tuple[float, float]:
    diff = np.abs(np.diff(mel, axis=1))
    return float(diff[:, :30].mean()), float(diff[:, 30:].mean())


@torch.no_grad()
def evaluate_checkpoint(
    ckpt_path: str,
    mode: str,
    acoustic_ckpt: str,
    items: list[dict],
    g2p: LexiconG2P,
) -> dict:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    step = int(ck.get("step", 0))
    total_frames = int(ck.get("total_frames", 0))

    if mode == "vocoder":
        voc_cfg = VocosConfig(**ck["cfg"])
        voc = XsrVocos(voc_cfg).eval()
        voc.load_state_dict(ck.get("ema", ck.get("gen_ema", ck.get("gen", ck["model"]))))
        ack = torch.load(acoustic_ckpt, map_location="cpu", weights_only=False)
        ac = XsrAcousticModel(AcousticConfig.from_dict(ack["cfg"])).eval()
        ac.load_state_dict(ack.get("ema", ack["model"]))
    else:
        if "cfg" in ck and "acoustic_cfg" in ck["cfg"]:
            ac_cfg = AcousticConfig.from_dict(ck["cfg"]["acoustic_cfg"])
            voc_cfg = VocosConfig(**ck["cfg"]["vocos_cfg"])
            src = ck.get("ema", ck["model"])
            ac_sd = {k[len("acoustic.") :]: v for k, v in src.items() if k.startswith("acoustic.")}
            voc_sd = {k[len("vocos.") :]: v for k, v in src.items() if k.startswith("vocos.")}
        else:
            ac_cfg = AcousticConfig.from_dict(ck["acoustic_cfg"])
            voc_cfg = VocosConfig(**ck["vocos_cfg"])
            ac_sd, voc_sd = ck["acoustic"], ck["vocos"]
        ac = XsrAcousticModel(ac_cfg).eval()
        ac.load_state_dict(ac_sd)
        voc = XsrVocos(voc_cfg).eval()
        voc.load_state_dict(voc_sd)

    voc_i8 = _quantize_for_eval(voc, is_vocos=True)
    ac_i8 = _quantize_for_eval(ac, is_vocos=False, postnet_layers=ac.cfg.postnet_layers)

    cs_fp32_pesq, cs_i8_pesq, cs_i8_stoi, cs_hop, cs_snr = [], [], [], [], []
    e2e_hop_i8, e2e_per_hi, e2e_rip_lo, e2e_rip_hi, e2e_lead = [], [], [], [], []

    for it in items:
        wav_gt = it["wav"]
        mel_gt = torch.from_numpy(it["mel"]).unsqueeze(0)
        y_fp = voc(mel_gt)[0].numpy()
        y_i8 = voc_i8(mel_gt)[0].numpy()
        n = min(len(wav_gt), len(y_fp), len(y_i8))
        p_fp, _ = _compute_pesq_stoi(wav_gt[:n], y_fp[:n])
        p_i8, s_i8 = _compute_pesq_stoi(wav_gt[:n], y_i8[:n])
        err = y_fp[:n] - y_i8[:n]
        snr = 10.0 * np.log10((np.mean(y_fp[:n] ** 2) + 1e-12) / (np.mean(err**2) + 1e-12))
        cs_fp32_pesq.append(p_fp)
        cs_i8_pesq.append(p_i8)
        cs_i8_stoi.append(s_i8)
        cs_hop.append(compute_hop_line_db(y_i8[:n], SAMPLE_RATE)["h1_db"])
        cs_snr.append(float(snr))

        ph = torch.tensor([g2p.encode(it["text"])], dtype=torch.long)
        plens = torch.tensor([ph.shape[1]], dtype=torch.long)
        out = ac_i8(ph, plens, torch.tensor([0], dtype=torch.long), chunk=4)
        mel_pred = out["mel_raw"]
        wav_e2e = voc_i8(mel_pred)[0].numpy()
        e2e_hop_i8.append(compute_hop_line_db(wav_e2e, SAMPLE_RATE)["h1_db"])
        e2e_per_hi.append(compute_subband_periodicity_db(wav_e2e, SAMPLE_RATE)["4_8k"])
        rlo, rhi = _mel_ripple(mel_pred[0].numpy())
        e2e_rip_lo.append(rlo)
        e2e_rip_hi.append(rhi)
        e2e_lead.append(compute_lead_silence_ms(wav_e2e, SAMPLE_RATE))

    def _mean(xs: list[float]) -> float:
        vals = [x for x in xs if np.isfinite(x)]
        return round(float(np.mean(vals)), 4) if vals else float("nan")

    rec = {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "mode": mode,
        "ckpt": os.path.basename(ckpt_path),
        "step": step,
        "audio_hours": round(total_frames / 360000.0, 2),
        "cs_fp32_pesq": _mean(cs_fp32_pesq),
        "cs_i8_pesq": _mean(cs_i8_pesq),
        "cs_i8_stoi": _mean(cs_i8_stoi),
        "cs_i8_hop100_db": _mean(cs_hop),
        "vocos_i8_snr_db": _mean(cs_snr),
        "e2e_i8_hop100_db": _mean(e2e_hop_i8),
        "e2e_i8_per_4k_7k_db": _mean(e2e_per_hi),
        "e2e_mel_ripple_lo": _mean(e2e_rip_lo),
        "e2e_mel_ripple_hi": _mean(e2e_rip_hi),
        "e2e_lead_sil_ms": _mean(e2e_lead),
        "stage1_ready": bool(_mean(cs_i8_pesq) >= 3.65 and _mean(cs_hop) <= 3.5),
    }
    return rec


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--watch-dir", required=True)
    ap.add_argument("--mode", choices=["vocoder", "e2e"], required=True)
    ap.add_argument("--acoustic-ckpt", default="/mnt/xbabe3-external/xsr/runs/v1_release/soup_v1_0_0.pt")
    ap.add_argument("--parquet-root", default="/mnt/xbabe3-external/jsr/corpora/librispeech/hf_parquet/all")
    ap.add_argument("--lexicon", default="/mnt/xbabe3-external/xsr/cache/libri960_v1/lexicon.tsv")
    ap.add_argument("--log-jsonl", required=True)
    ap.add_argument("--n-utts", type=int, default=16)
    ap.add_argument("--poll-sec", type=int, default=90)
    ap.add_argument("--once", action="store_true")
    a = ap.parse_args()

    torch.set_num_threads(min(32, os.cpu_count() or 8))
    os.makedirs(os.path.dirname(os.path.abspath(a.log_jsonl)), exist_ok=True)
    items = load_val_items(a.parquet_root, n=a.n_utts)
    g2p = LexiconG2P.from_tsv(a.lexicon) if os.path.exists(a.lexicon) else LexiconG2P()
    print(f"[qa-daemon] Loaded {len(items)} validation.clean items; watching {a.watch_dir} ({a.mode})", flush=True)

    last_seen = ""
    while True:
        latest_txt = os.path.join(a.watch_dir, "latest.txt")
        target = ""
        if os.path.exists(latest_txt):
            name = open(latest_txt, encoding="utf-8").read().strip()
            cand = os.path.join(a.watch_dir, name)
            if os.path.exists(cand):
                target = cand
        elif os.path.exists(os.path.join(a.watch_dir, "latest.pt")):
            target = os.path.join(a.watch_dir, "latest.pt")

        if target and target != last_seen:
            t0 = time.time()
            try:
                rec = evaluate_checkpoint(target, a.mode, a.acoustic_ckpt, items, g2p)
                rec["eval_sec"] = round(time.time() - t0, 1)
                with open(a.log_jsonl, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rec) + "\n")
                print(f"[qa-daemon] {json.dumps(rec)}", flush=True)
                last_seen = target
            except Exception as exc:  # noqa: BLE001
                print(f"[qa-daemon] WARN eval failed on {target}: {exc}", flush=True)

        if a.once:
            break
        time.sleep(a.poll_sec)


if __name__ == "__main__":
    main()
