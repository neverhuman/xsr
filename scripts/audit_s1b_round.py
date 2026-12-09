#!/usr/bin/env python3
"""Comprehensive Stage 1B Round-End Forensic + Perceptual + Anti-Goodhart Auditor (`audit_s1b_round.py`).

Generates 2-seed (`s0`, `s1`) dev copy-synthesis WAVs for a vocoder checkpoint and measures ALL
Pillar-1, Pillar-2, and Pillar-3 vocoder convergence metrics in one reproducible shot:
  - Pooled `audit_jenny_l0_v5.audit_set`: 8-PC 10 ms capture, clock score S, 1 ms env 100/200/300 Hz,
    band-HNR, LTAS, pause floor
  - `2 ms` Smooth 1D Wasserstein-1 consonant temporal transport (`4-8k` & `8-12k`)
  - Cross-seed stochastic frication diversity (`cos^2` between `s0` and `s1` in `4-12 kHz`)
  - Sealed 30% hold-out `JPC-frozen P(human)` anti-Goodhart judge (`jpc_frozen_v5.joblib`)
  - `UTMOS22` perceptual quality (mean & median)
  - `HSI-v4` glottal phase coherence `GCI R` & `pause_grid_coh_480_db`
"""
from __future__ import annotations

import argparse
import importlib.machinery
import importlib.util
import json
import math
import os
import sys
import types
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "python" / "xsr"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from audit_jenny_l0_v5 import audit_set
from build_v5_refbank import score_wavs_jpc_frozen
from xsr.hvo5.frication import two_draw_diversity_loss
from xsr.hvo5.transport import ConsonantTemporalTransportLoss
from xsr.models.vocos import VOCOS_PRESETS, XsrVocos


def _score_utmos22(wav_paths: list[str], device: str = "cpu") -> tuple[float, float]:
    import soxr

    if importlib.util.find_spec("torchaudio") is None:
        ta = types.ModuleType("torchaudio")
        ta.__spec__ = importlib.machinery.ModuleSpec("torchaudio", None)
        ta_f = types.ModuleType("torchaudio.functional")
        ta_f.__spec__ = importlib.machinery.ModuleSpec("torchaudio.functional", None)
        ta_f.resample = lambda w, orig_freq, new_freq: (
            w
            if orig_freq == new_freq
            else torch.from_numpy(
                soxr.resample(w.squeeze(0).cpu().numpy(), orig_freq, new_freq, quality="HQ")
            )
            .unsqueeze(0)
            .to(w.device, w.dtype)
        )
        ta.functional = ta_f
        sys.modules["torchaudio"] = ta
        sys.modules["torchaudio.functional"] = ta_f

    predictor = torch.hub.load("tarepan/SpeechMOS:v1.2.0", "utmos22_strong", trust_repo=True)
    predictor = predictor.to(device).eval()
    scores = []
    with torch.no_grad():
        for wp in wav_paths:
            y, sr = sf.read(wp, dtype="float32")
            if y.ndim > 1:
                y = y.mean(axis=1)
            t = torch.from_numpy(y).unsqueeze(0).to(device)
            scores.append(float(predictor(t, sr).item()))
    return float(np.mean(scores)), float(np.median(scores))


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--preset", default="NSF_VOCOS_48K_V5")
    ap.add_argument("--jpc-joblib", default="/mnt/xbabe3-external/xsr/v5_studio/refbank/jpc_frozen_v5.joblib")
    ap.add_argument("--max-utts", type=int, default=32)
    ap.add_argument("--skip-utmos", action="store_true")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if hasattr(torch.backends, "mps") and torch.backends.mps.is_available() else "cpu"))
    cache_dir = Path(args.cache_dir)
    out_dir = Path(args.out_dir)
    s0_dir = out_dir / "s0"
    s1_dir = out_dir / "s1"
    s0_dir.mkdir(parents=True, exist_ok=True)
    s1_dir.mkdir(parents=True, exist_ok=True)

    cmvn = json.loads((cache_dir / "cmvn_48k.json").read_text(encoding="utf-8"))
    wh = cmvn["prosody_whitening"]
    lf0_m, lf0_s = float(wh["log_f0_mean"]), max(float(wh["log_f0_std"]), 0.05)
    le_m, le_s = float(wh["log_e_mean"]), max(float(wh["log_e_std"]), 0.25)

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    sd = ck.get("ema", ck.get("model", ck.get("vocoder_ema", ck.get("vocoder", ck))))
    cfg = VOCOS_PRESETS[args.preset]
    voc = XsrVocos(cfg).to(device).eval()
    voc.load_state_dict(sd, strict=False)
    voc.set_cmvn(torch.tensor(cmvn["mean"], dtype=torch.float32), torch.tensor(cmvn["istd"], dtype=torch.float32))

    rows = [json.loads(line) for line in open(cache_dir / "manifest_dev.jsonl", encoding="utf-8")][: args.max_utts]
    transport = ConsonantTemporalTransportLoss(sr=48_000).to(device)

    s0_paths: list[str] = []
    s0_wavs: list[np.ndarray] = []
    w1_48, w1_812, cos_sq_list, l1_list, gci_r_list, grid_list, bd_list = [], [], [], [], [], [], []
    try:
        from xsr.hsi_v4 import analyze_utterance_v4
        has_hsi = True
    except Exception:
        has_hsi = False

    for r in rows:
        fp = str(cache_dir / "feat" / r["split"] / f"{r['uid']}.npz")
        wp = str(cache_dir / "wav48" / r["split"] / f"{r['uid']}.flac")
        with np.load(fp) as z:
            mel = torch.from_numpy(z["mel"].astype(np.float32)).unsqueeze(0).to(device)
            f0_hz = torch.from_numpy(z["f0_hz"].astype(np.float32)).unsqueeze(0).to(device)
            vuv = torch.from_numpy(z["vuv"].astype(np.float32)).unsqueeze(0).to(device)
            lf0_z = (z["log_f0_hz"].astype(np.float32) - lf0_m) / lf0_s
            le_z = (z["log_e_raw"].astype(np.float32) - le_m) / le_s
            pros = torch.from_numpy(np.stack([lf0_z, z["vuv"].astype(np.float32), le_z], axis=-1)).unsqueeze(0).to(device)
            ap = torch.from_numpy(z["ap_4band"].astype(np.float32)).unsqueeze(0).to(device)

        y0 = voc(mel, prosody=pros, ap_4band=ap, f0_hz=f0_hz, vuv=vuv, seed=0x5853_5235)
        if voc._last_v3_aux and "b_depth" in voc._last_v3_aux:
            bd_list.append(float(voc._last_v3_aux["b_depth"].mean().item()))
        y1 = voc(mel, prosody=pros, ap_4band=ap, f0_hz=f0_hz, vuv=vuv, seed=0x5853_5236)

        w0 = np.clip(y0[0].float().cpu().numpy(), -0.99, 0.99)
        w1 = np.clip(y1[0].float().cpu().numpy(), -0.99, 0.99)
        p0 = str(s0_dir / f"{r['uid']}.wav")
        p1 = str(s1_dir / f"{r['uid']}.wav")
        sf.write(p0, w0, 48_000, subtype="PCM_16")
        sf.write(p1, w1, 48_000, subtype="PCM_16")
        s0_paths.append(p0)
        s0_wavs.append(w0.astype(np.float64))

        gt, _ = sf.read(wp, dtype="float32")
        m_len = min(len(gt), len(w0))
        l1_list.append(float(np.mean(np.abs(gt[:m_len] - w0[:m_len]))))

        gt_t = torch.from_numpy(gt[:m_len]).unsqueeze(0).to(device)
        pr0_t = torch.from_numpy(w0[:m_len]).unsqueeze(0).to(device)
        pr1_t = torch.from_numpy(w1[:m_len]).unsqueeze(0).to(device)
        _, tr = transport(pr0_t, gt_t)
        w1_48.append(float(tr["w1_ms_4_8k"].item()))
        w1_812.append(float(tr["w1_ms_8_12k"].item()))

        uvm = (vuv < 0.25).float()
        _, dv = two_draw_diversity_loss(pr0_t, pr1_t, sr=48_000, hop=480, unvoiced_mask=uvm)
        cos_sq_list.append(float(dv["cross_seed_cos_sq"].item()))

        if has_hsi and len(gci_r_list) < 12:
            hm = analyze_utterance_v4(w0, 48_000)
            if math.isfinite(hm["glottal_phase_r"]):
                gci_r_list.append(hm["glottal_phase_r"])
            grid_list.append(hm["pause_grid_coh_480_db"])

    # Pooled forensic audit across all generated s0 clips
    forensic = audit_set(out_dir.name, s0_wavs)

    # Sealed 30% hold-out JPC-frozen P(human)
    jpc_res = None
    if args.jpc_joblib and os.path.exists(args.jpc_joblib):
        jpc_res = score_wavs_jpc_frozen(s0_paths, args.jpc_joblib, workers=8)

    utmos_mean = utmos_med = None
    if not args.skip_utmos:
        try:
            utmos_mean, utmos_med = _score_utmos22(s0_paths, device="cpu")
        except Exception as exc:
            print(f"[audit_s1b] UTMOS22 skipped ({exc})", flush=True)

    summary = {
        "ckpt": str(args.ckpt),
        "preset": args.preset,
        "n_utts": len(s0_paths),
        "wav_l1": round(float(np.mean(l1_list)), 5),
        "utmos22_mean": round(utmos_mean, 4) if utmos_mean is not None else None,
        "utmos22_median": round(utmos_med, 4) if utmos_med is not None else None,
        "jpc_frozen_p_human_mean": round(float(jpc_res["p_human_mean"]), 4) if jpc_res else None,
        "jpc_frozen_p_human_median": round(float(jpc_res["p_human_median"]), 4) if jpc_res else None,
        "tile_8pc_4_8k": forensic["tile_8pc_capture_pct"]["4_8k"],
        "tile_8pc_8_12k": forensic["tile_8pc_capture_pct"]["8_12k"],
        "tile_8pc_12_16k": forensic["tile_8pc_capture_pct"]["12_16k"],
        "clock_s_4_8k": forensic["clock_score_S_median"]["4_8k"],
        "clock_s_8_12k": forensic["clock_score_S_median"]["8_12k"],
        "env_100_200_300_4_8k": forensic["env_clock_prominence"]["4_8k"],
        "env_100_200_300_8_12k": forensic["env_clock_prominence"]["8_12k"],
        "w1_ms_4_8k_med": round(float(np.median(w1_48)), 3),
        "w1_ms_8_12k_med": round(float(np.median(w1_812)), 3),
        "cross_seed_cos_sq_med": round(float(np.median(cos_sq_list)), 5),
        "b_depth_mean": round(float(np.mean(bd_list)), 4) if bd_list else None,
        "gci_r_med": round(float(np.median(gci_r_list)), 3) if gci_r_list else None,
        "pause_grid480_db_med": round(float(np.median(grid_list)), 3) if grid_list else None,
        "forensic_full": forensic,
    }
    out_json = out_dir / "round_audit.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "forensic_full"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
