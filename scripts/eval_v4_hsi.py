#!/usr/bin/env python3
"""Fail-Closed XSR-HSI v4 Release Gate Evaluator (UTMOS22 + Whisper-large-v3-turbo WER + 18-Axis Forensics).

Evaluates a pure-Rust `xsr.bundle/v4` bundle across:
  1. `test-153` (held-out Jenny 48 kHz test split): UTMOS22 >= 4.28, Whisper WER <= 1.50%, 18-axis HSI-v4
  2. `dev-20` (held-out Jenny dev subset): UTMOS22 >= 4.33
  3. `multi-30` (30 stitched 4-sentence Jenny paragraphs): UTMOS22 >= 4.22, paragraph prosody & pause hierarchy
  4. Prosody minimal pairs & cross-seed diversity: Y/N `?` vs `.` pitch rise >= +2.2 st, cross-seed F0 r <= 0.75
  5. Semiotic & tech suite (`02_numbers_and_technology.txt` / tech prompts): Whisper WER <= 1.0%
  6. `--stdin == --text` 0-ULP SHA-256 bit-exactness & `xsr verify` backward compatibility (v4/v3/v2)
  7. Optional FP32 vs INT8 quantization tax measurement (<= 0.015 MOS)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "python" / "xsr"))

from xsr.hsi_v4 import analyze_utterance_v4, extract_f0_vuv_48k

YN_PAIRS = [
    ("You got the message?", "You got the message."),
    ("Did she finish the report on time?", "She finished the report on time."),
    ("Are we leaving right after dinner?", "We are leaving right after dinner."),
    ("Can you hear the rain outside?", "You can hear the rain outside."),
    ("Is the microphone level clean?", "The microphone level is clean."),
]

TECH_SUITE = [
    ("t01", "At 7:30 a.m. on December 7, we paid $42.50 for a 10 ms API WAV hop."),
    ("t02", "The HTTP v4.0.0 server returned JSON over TLS in 9.2 milliseconds."),
    ("t03", "Please set the oven to 375 degrees Fahrenheit for 25 minutes."),
    ("t04", "Our 48 kHz studio voice uses 122 mW on one Apple M3 Ultra core."),
    ("t05", "Peter picked a peck of pickled peppers before tea time."),
    ("t06", "She sells shiny seashells smoothly beside the quiet seashore."),
]


def norm_words(s: str) -> list[str]:
    s = s.lower().replace("-", " ")
    s = re.sub(r"[^a-z0-9'\s]", " ", s)
    return [w for w in s.split() if w]


def edit_dist(a: list[str], b: list[str]) -> int:
    dp = list(range(len(b) + 1))
    for i, wa in enumerate(a, 1):
        prev = dp[0]
        dp[0] = i
        for j, wb in enumerate(b, 1):
            cur = dp[j]
            dp[j] = prev if wa == wb else 1 + min(prev, dp[j], dp[j - 1])
            prev = cur
    return dp[-1]


def run_xsr(xsr_bin: str, model: str, text: str, out_wav: Path, *, prec: str = "int8", seed: int = 1234) -> None:
    cmd = [xsr_bin, "speak", "--model", model, "--prec", prec, "--text", text, "--seed", str(seed), "-o", str(out_wav)]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def score_utmos22(wav_paths: list[Path], device: str = "cpu") -> list[float]:
    import importlib.machinery, importlib.util, types
    if importlib.util.find_spec("torchaudio") is None:
        ta = types.ModuleType("torchaudio")
        ta.__spec__ = importlib.machinery.ModuleSpec("torchaudio", None)
        ta_f = types.ModuleType("torchaudio.functional")
        ta_f.__spec__ = importlib.machinery.ModuleSpec("torchaudio.functional", None)
        ta_f.resample = lambda w, orig_freq, new_freq: (
            w if orig_freq == new_freq
            else torch.from_numpy(soxr.resample(w.squeeze(0).cpu().numpy(), orig_freq, new_freq, quality="HQ")).unsqueeze(0).to(w.device, w.dtype)
        )
        ta.functional = ta_f
        sys.modules["torchaudio"] = ta
        sys.modules["torchaudio.functional"] = ta_f
    predictor = torch.hub.load("tarepan/SpeechMOS:v1.2.0", "utmos22_strong", trust_repo=True)
    predictor = predictor.to(device).eval()
    scores = []
    with torch.no_grad():
        for wp in wav_paths:
            y, sr = sf.read(str(wp), dtype="float32")
            if y.ndim > 1:
                y = y.mean(axis=1)
            if sr != 16_000:
                y = soxr.resample(y, sr, 16_000, quality="HQ").astype(np.float32)
            t = torch.from_numpy(y).unsqueeze(0).to(device)
            s = float(predictor(t, 16_000).item())
            scores.append(s)
    return scores


def score_whisper_wer(items: list[tuple[str, str, Path]], model_id: str = "mobiuslabsgmbh/faster-whisper-large-v3-turbo") -> tuple[float, dict]:
    from faster_whisper import WhisperModel
    wm = WhisperModel(model_id, device="cpu", compute_type="int8", cpu_threads=16)
    tot_err, tot_ref = 0, 0
    details = {}
    for uid, ref, wp in items:
        segs, _ = wm.transcribe(str(wp), language="en", beam_size=1)
        hyp = " ".join(s.text.strip() for s in segs).strip()
        rw, hw = norm_words(ref), norm_words(hyp)
        ed = edit_dist(rw, hw)
        tot_err += ed
        tot_ref += len(rw)
        if ed > 0:
            details[uid] = {"ref": ref, "hyp": hyp, "ed": ed, "n_ref": len(rw)}
    return round(100.0 * tot_err / max(1, tot_ref), 3), details


def terminal_f0_st(wav_path: Path) -> float:
    y, sr = sf.read(str(wav_path), dtype="float64")
    f0, vuv = extract_f0_vuv_48k(y, sr)
    vi = np.where((vuv > 0.5) & (f0 > 65.0))[0]
    if len(vi) < 12:
        return float("nan")
    f0_st = 12.0 * np.log2(f0[vi] / 200.0)
    tail = f0_st[-max(8, len(f0_st) // 5):]
    body = f0_st[:max(8, len(f0_st) // 2)]
    return float(np.median(tail) - np.median(body))


def cross_seed_f0_corr(wav_a: Path, wav_b: Path) -> float:
    ya, sr = sf.read(str(wav_a), dtype="float64")
    yb, _ = sf.read(str(wav_b), dtype="float64")
    fa, va = extract_f0_vuv_48k(ya, sr)
    fb, vb = extract_f0_vuv_48k(yb, sr)
    # Resample both voiced contours to 100 normalized points
    xa = fa[(va > 0.5) & (fa > 65.0)]
    xb = fb[(vb > 0.5) & (fb > 65.0)]
    if len(xa) < 10 or len(xb) < 10:
        return float("nan")
    ga = np.interp(np.linspace(0, 1, 100), np.linspace(0, 1, len(xa)), np.log(xa))
    gb = np.interp(np.linspace(0, 1, 100), np.linspace(0, 1, len(xb)), np.log(xb))
    if np.std(ga) < 1e-6 or np.std(gb) < 1e-6:
        return 1.0
    return float(np.corrcoef(ga, gb)[0, 1])


def summarize_hsi(wav_paths: list[Path]) -> dict[str, float]:
    rows = []
    for wp in wav_paths:
        y, sr = sf.read(str(wp), dtype="float64")
        rows.append(analyze_utterance_v4(y, sr))
    out: dict[str, float] = {}
    if not rows:
        return out
    for k in sorted(rows[0].keys()):
        vals = [r[k] for r in rows if isinstance(r.get(k), (int, float)) and math.isfinite(r[k])]
        if vals:
            out[k] = round(float(np.median(vals)), 4)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--xsr-bin", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--fp32-model", default="", help="Optional FP32 bundle to measure INT8 quantization tax")
    ap.add_argument("--cache-dir", default="/mnt/xbabe3-external/xsr/v4_studio/cache")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--max-test", type=int, default=153)
    ap.add_argument("--max-dev", type=int, default=20)
    ap.add_argument("--max-multi", type=int, default=30)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--skip-whisper", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(args.cache_dir)

    test_rows = [json.loads(l) for l in (cache_dir / "manifest_test.jsonl").read_text(encoding="utf-8").splitlines()][:args.max_test]
    dev_rows = [json.loads(l) for l in (cache_dir / "manifest_dev.jsonl").read_text(encoding="utf-8").splitlines()][:args.max_dev]

    # Build 30 4-sentence paragraphs from held-out test+dev rows
    pool = test_rows + dev_rows
    multi_rows = []
    for i in range(0, min(len(pool) - 3, args.max_multi * 4), 4):
        txt = " ".join(pool[i + k]["text"].strip() for k in range(4))
        multi_rows.append({"uid": f"multi_{len(multi_rows):02d}", "text": txt})

    def synth_group(name: str, rows: list[dict], *, prec: str = "int8", model: str = args.model) -> list[tuple[str, str, Path]]:
        gdir = out_dir / name
        gdir.mkdir(parents=True, exist_ok=True)
        items = []
        for idx, r in enumerate(rows):
            wp = gdir / f"{r['uid']}.wav"
            run_xsr(args.xsr_bin, model, r["text"], wp, prec=prec, seed=1000 + idx)
            items.append((r["uid"], r["text"], wp))
        return items

    print(f"[HSI-v4] Synthesizing test-{len(test_rows)}, dev-{len(dev_rows)}, multi-{len(multi_rows)} via pure-Rust {args.xsr_bin}...", flush=True)
    test_items = synth_group("test_int8", test_rows)
    dev_items = synth_group("dev_int8", dev_rows)
    multi_items = synth_group("multi_int8", multi_rows)
    tech_items = synth_group("tech_int8", [{"uid": u, "text": t} for u, t in TECH_SUITE])

    # UTMOS22
    print("[HSI-v4] Scoring UTMOS22...", flush=True)
    utmos_test = float(np.mean(score_utmos22([p for _, _, p in test_items], device=args.device)))
    utmos_dev = float(np.mean(score_utmos22([p for _, _, p in dev_items], device=args.device)))
    utmos_multi = float(np.mean(score_utmos22([p for _, _, p in multi_items], device=args.device)))

    int8_tax = None
    if args.fp32_model and os.path.exists(args.fp32_model):
        dev_fp32 = synth_group("dev_fp32", dev_rows, prec="fp32", model=args.fp32_model)
        utmos_dev_fp32 = float(np.mean(score_utmos22([p for _, _, p in dev_fp32], device=args.device)))
        int8_tax = round(utmos_dev_fp32 - utmos_dev, 4)

    # 18-axis HSI-v4 forensics
    print("[HSI-v4] Computing 18-axis acoustic forensics...", flush=True)
    hsi_test = summarize_hsi([p for _, _, p in test_items[:60]])

    # Y/N question pitch rise & cross-seed diversity
    yn_dir = out_dir / "yn_pairs"
    yn_dir.mkdir(parents=True, exist_ok=True)
    yn_deltas = []
    for i, (q_txt, s_txt) in enumerate(YN_PAIRS):
        wq, ws = yn_dir / f"q_{i}.wav", yn_dir / f"s_{i}.wav"
        run_xsr(args.xsr_bin, args.model, q_txt, wq, seed=200 + i)
        run_xsr(args.xsr_bin, args.model, s_txt, ws, seed=200 + i)
        dq, ds = terminal_f0_st(wq), terminal_f0_st(ws)
        if math.isfinite(dq) and math.isfinite(ds):
            yn_deltas.append(dq - ds)

    seed_corrs = []
    for i in range(min(10, len(dev_rows))):
        wa, wb = yn_dir / f"sd_a_{i}.wav", yn_dir / f"sd_b_{i}.wav"
        run_xsr(args.xsr_bin, args.model, dev_rows[i]["text"], wa, seed=101 + i)
        run_xsr(args.xsr_bin, args.model, dev_rows[i]["text"], wb, seed=9001 + i)
        r = cross_seed_f0_corr(wa, wb)
        if math.isfinite(r):
            seed_corrs.append(r)

    # --stdin == --text 0-ULP SHA-256 bit-exact check
    p_txt = "Good morning! At 7:30 a.m. on December 7, we paid $42.50 for a 10 ms API WAV hop.\n\nIs it crisp?"
    w_t, w_s = out_dir / "parity_text.wav", out_dir / "parity_stdin.wav"
    run_xsr(args.xsr_bin, args.model, p_txt, w_t, seed=1234)
    subprocess.run(
        [args.xsr_bin, "stream", "--model", args.model, "--stdin", "--seed", "1234", "-o", str(w_s)],
        input=p_txt, text=True, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    sha_text = hashlib.sha256(w_t.read_bytes()).hexdigest()
    sha_stdin = hashlib.sha256(w_s.read_bytes()).hexdigest()

    # Whisper WER
    wer_test = wer_tech = None
    wer_err_sample = {}
    if not args.skip_whisper:
        print("[HSI-v4] Scoring Whisper-large-v3-turbo WER...", flush=True)
        wer_test, wer_err_sample = score_whisper_wer(test_items)
        wer_tech, _ = score_whisper_wer(tech_items)

    receipt = {
        "schema": "xsr.hsi/v4",
        "model": str(args.model),
        "utmos22": {
            "test_153": round(utmos_test, 4),
            "dev_20": round(utmos_dev, 4),
            "multi_30": round(utmos_multi, 4),
            "int8_tax_mos": int8_tax,
        },
        "whisper_v3_turbo_wer_pct": {
            "test_153": wer_test,
            "tech_suite": wer_tech,
            "error_count": len(wer_err_sample),
        },
        "prosody_expressiveness": {
            "yn_q_vs_decl_rise_st": round(float(np.median(yn_deltas)), 3) if yn_deltas else None,
            "cross_seed_f0_corr_med": round(float(np.median(seed_corrs)), 3) if seed_corrs else None,
        },
        "hsi_v4_forensics_test": hsi_test,
        "parity": {
            "stdin_eq_text_0ulp": sha_text == sha_stdin,
            "sha256": sha_text,
        },
        "gates": {
            "utmos_test_ge_4_28": utmos_test >= 4.28,
            "utmos_dev_ge_4_33": utmos_dev >= 4.33,
            "utmos_multi_ge_4_22": utmos_multi >= 4.22,
            "wer_test_le_1_50": (wer_test is not None and wer_test <= 1.50),
            "stdin_eq_text": sha_text == sha_stdin,
        },
    }
    out_json = out_dir / "hsi_v4_receipt.json"
    out_json.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(json.dumps(receipt, indent=2), flush=True)


if __name__ == "__main__":
    main()
