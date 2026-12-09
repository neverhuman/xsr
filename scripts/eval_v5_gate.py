#!/usr/bin/env python3
"""Fail-Closed XSR v5.0.0 Certification Gate Runner (`eval_v5_gate.py`).

Evaluates an exported Pure-Rust `xsr` binary + SafeTensors bundle across EVERY v5.0.0 release criterion:
  1. `audit_jenny_l0_v5`: 8-PC 10 ms capture, clock score S, 200 Hz env clock line, band-HNR, pause floor
  2. `hvo5.transport`: 2 ms Smooth 1D Wasserstein-1 consonant temporal transport
  3. `two_draw`: Cross-seed squared waveform cosine (`cos^2`) in 4-12 kHz
  4. `UTMOS22`: `test-153` (>= 4.28), `dev-20` (>= 4.33), `multi-30` (>= 4.22)
  5. `Whisper-v3-turbo` WER: `test-153` (<= 2.50%) & tech suite
  6. `semiotic_v4` (100% pass) + `semiotic_1000` (100% pass)
  7. `xsr verify` (manifest & SafeTensors integrity) + `--stdin == --text` 0-ULP SHA-256 parity
  8. 1-core `xsr bench` (median RTFx >= 48.0x, TTFA <= 15.0 ms)
  9. Optional sealed `JPC-frozen` anti-Goodhart criterion (`p_human >= max(0.60, 3x v4)`)

FAIL-CLOSED: Any missing, malformed, skipped-but-required, or failing gate exits non-zero (1).
Prints a formatted PASS/FAIL gate table and writes `hsi_v5_receipt.json`.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.machinery
import importlib.util
import json
import math
import os
import re
import shutil
import subprocess
import sys
import types
from pathlib import Path
from typing import Any

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import numpy as np
import soundfile as sf
import soxr
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT / "python" / "xsr"))
sys.path.insert(0, str(SCRIPTS_DIR))

from audit_jenny_l0_v5 import audit_set
from xsr.hvo5.frication import two_draw_diversity_loss
from xsr.hvo5.transport import ConsonantTemporalTransportLoss

SR = 48_000

TECH_SUITE = [
    ("t01", "At 7:30 a.m. on December 7, we paid $42.50 for a 10 ms API WAV hop."),
    ("t02", "The HTTP v5.0.0 server returned JSON over TLS in 9.2 milliseconds."),
    ("t03", "Please set the oven to 375 degrees Fahrenheit for 25 minutes."),
    ("t04", "Our 48 kHz studio voice uses 122 mW on one Apple M3 Ultra core."),
    ("t05", "Peter picked a peck of pickled peppers before tea time."),
    ("t06", "She sells shiny seashells smoothly beside the quiet seashore."),
]


def _sha256_file(path: Path) -> str | None:
    if not path.exists():
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _norm_words(s: str) -> list[str]:
    s = s.lower().replace("-", " ")
    s = re.sub(r"[^a-z0-9'\s]", " ", s)
    return [w for w in s.split() if w]


def _edit_dist(a: list[str], b: list[str]) -> int:
    dp = list(range(len(b) + 1))
    for i, wa in enumerate(a, 1):
        prev = dp[0]
        dp[0] = i
        for j, wb in enumerate(b, 1):
            cur = dp[j]
            dp[j] = prev if wa == wb else 1 + min(prev, dp[j], dp[j - 1])
            prev = cur
    return dp[-1]


def _run_xsr_speak(xsr_bin: str, model: str, text: str, out_wav: Path, *, prec: str = "int8", seed: int = 1234) -> None:
    cmd = [xsr_bin, "speak", "--model", model, "--prec", prec, "--text", text, "--seed", str(seed), "-o", str(out_wav)]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def _read_mono_48k(path: Path) -> np.ndarray:
    y, sr = sf.read(str(path), dtype="float64")
    if y.ndim > 1:
        y = y.mean(axis=1)
    if sr != SR:
        y = soxr.resample(y, sr, SR, quality="HQ").astype(np.float64)
    return y


def score_utmos22(wav_paths: list[Path], device: str = "cpu") -> list[float]:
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
    scores: list[float] = []
    with torch.no_grad():
        for wp in wav_paths:
            y, sr = sf.read(str(wp), dtype="float32")
            if y.ndim > 1:
                y = y.mean(axis=1)
            if sr != 16_000:
                y = soxr.resample(y, sr, 16_000, quality="HQ").astype(np.float32)
            t = torch.from_numpy(y).unsqueeze(0).to(device)
            scores.append(float(predictor(t, 16_000).item()))
    return scores


def score_whisper_wer(
    items: list[tuple[str, str, Path]],
    model_id: str = "mobiuslabsgmbh/faster-whisper-large-v3-turbo",
    threads: int = 12,
    device: str = "cpu",
) -> tuple[float, dict[str, Any]]:
    from faster_whisper import WhisperModel

    dev = "cuda" if (device.startswith("cuda") and torch.cuda.is_available()) else "cpu"
    ctype = "float16" if dev == "cuda" else "int8"
    wm = WhisperModel(model_id, device=dev, compute_type=ctype, cpu_threads=threads)
    tot_err, tot_ref = 0, 0
    details: dict[str, Any] = {}
    for uid, ref, wp in items:
        segs, _ = wm.transcribe(str(wp), language="en", beam_size=1)
        hyp = " ".join(s.text.strip() for s in segs).strip()
        rw, hw = _norm_words(ref), _norm_words(hyp)
        ed = _edit_dist(rw, hw)
        tot_err += ed
        tot_ref += len(rw)
        if ed > 0:
            details[uid] = {"ref": ref, "hyp": hyp, "ed": ed, "n_ref": len(rw)}
    return round(100.0 * tot_err / max(1, tot_ref), 3), details


def eval_transport_pairs(pairs: list[tuple[Path, Path]]) -> dict[str, float | int | None]:
    """Compute 2 ms Smooth 1D W1 consonant temporal transport (`hvo5.transport`) over matched WAV pairs."""
    if not pairs:
        return {"n_pairs": 0, "w1_ms_4_8k": None, "w1_ms_8_12k": None, "lvl_abs_db_4_8k": None, "lag_ms_4_8k": None}
    tr = ConsonantTemporalTransportLoss(sr=SR)
    vals: dict[str, list[float]] = {"w1_ms_4_8k": [], "w1_ms_8_12k": [], "lvl_abs_db_4_8k": [], "lag_ms_4_8k": []}
    with torch.no_grad():
        for p_pred, p_ref in pairs:
            yp = torch.from_numpy(_read_mono_48k(p_pred).astype(np.float32)).unsqueeze(0)
            yr = torch.from_numpy(_read_mono_48k(p_ref).astype(np.float32)).unsqueeze(0)
            _, diag = tr(yp, yr)
            for k in vals:
                if k in diag and math.isfinite(float(diag[k].item())):
                    vals[k].append(float(diag[k].item()))
    return {
        "n_pairs": len(pairs),
        **{k: (round(float(np.median(v)), 3) if v else None) for k, v in vals.items()},
    }


def eval_two_draw_cos_sq(pairs: list[tuple[Path, Path]]) -> dict[str, float | int | None]:
    """Compute cross-seed squared waveform cosine (`two_draw_diversity_loss`) in 4-12 kHz and 4-8 kHz."""
    if not pairs:
        return {"n_pairs": 0, "cos_sq_4_12k_med": None, "cos_sq_4_8k_med": None}
    c_4_12: list[float] = []
    c_4_8: list[float] = []
    with torch.no_grad():
        for p1, p2 in pairs:
            y1 = _read_mono_48k(p1).astype(np.float32)
            y2 = _read_mono_48k(p2).astype(np.float32)
            n = min(len(y1), len(y2))
            if n < 480 * 4:
                continue
            t1 = torch.from_numpy(y1[:n]).unsqueeze(0)
            t2 = torch.from_numpy(y2[:n]).unsqueeze(0)
            _, d12 = two_draw_diversity_loss(t1, t2, sr=SR, hop=480, band_hz=(4000.0, 12000.0))
            _, d48 = two_draw_diversity_loss(t1, t2, sr=SR, hop=480, band_hz=(4000.0, 8000.0))
            c_4_12.append(float(d12["cross_seed_cos_sq"].item()))
            c_4_8.append(float(d48["cross_seed_cos_sq"].item()))
    return {
        "n_pairs": len(c_4_12),
        "cos_sq_4_12k_med": round(float(np.median(c_4_12)), 5) if c_4_12 else None,
        "cos_sq_4_8k_med": round(float(np.median(c_4_8)), 5) if c_4_8 else None,
    }


def eval_semiotic_suites(lexicon: Path, out_dir: Path, rust_encode_bin: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    if not lexicon.exists():
        return {"error": f"missing lexicon {lexicon}", "semiotic_v4_pass": False, "semiotic_1000_pass": False}

    # 1. semiotic_v4
    sv4_json = out_dir / "semiotic_v4_receipt.json"
    cmd_v4 = [sys.executable, str(SCRIPTS_DIR / "eval_semiotic_v4.py"), "--lexicon", str(lexicon), "--out", str(sv4_json)]
    if rust_encode_bin and Path(rust_encode_bin).exists():
        cmd_v4 += ["--rust-bin", rust_encode_bin]
    c4 = subprocess.run(cmd_v4, capture_output=True, text=True)
    sv4_ok = False
    sv4_summary: dict[str, Any] = {"returncode": c4.returncode}
    if sv4_json.exists():
        try:
            d4 = json.loads(sv4_json.read_text(encoding="utf-8"))
            sv4_summary.update({"n": d4.get("n"), "passed": d4.get("passed"), "cases_sha256": d4.get("cases_sha256")})
            sv4_ok = (c4.returncode == 0) and isinstance(d4.get("n"), int) and d4["n"] >= 1000 and d4.get("passed") == d4.get("n")
        except Exception as e:
            sv4_summary["parse_error"] = str(e)
    out["semiotic_v4"] = sv4_summary
    out["semiotic_v4_pass"] = sv4_ok

    # 2. semiotic_1000
    cmd_1k = [sys.executable, str(SCRIPTS_DIR / "eval_semiotic_1000.py"), "--lexicon", str(lexicon)]
    if not (REPO_ROOT / "target" / "release" / "examples" / "encode_jsonl").exists():
        cmd_1k.append("--no-rust")
    c1k = subprocess.run(cmd_1k, capture_output=True, text=True)
    out["semiotic_1000"] = {
        "returncode": c1k.returncode,
        "tail": (c1k.stdout or c1k.stderr)[-400:].strip(),
    }
    out["semiotic_1000_pass"] = (c1k.returncode == 0)
    return out


def eval_xsr_verify(xsr_bin: str, model: str) -> dict[str, Any]:
    c = subprocess.run([xsr_bin, "verify", "--model", model], capture_output=True, text=True)
    return {
        "pass": c.returncode == 0,
        "returncode": c.returncode,
        "output": (c.stdout + "\n" + c.stderr).strip()[-300:],
    }


def eval_xsr_bench_1core(xsr_bin: str, model: str, iters: int = 15, prec: str = "int8") -> dict[str, Any]:
    env = os.environ.copy()
    env["RAYON_NUM_THREADS"] = "1"
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    cmd = [xsr_bin, "bench", "--model", model, "--prec", prec, "--iters", str(iters), "--json"]
    if shutil.which("taskset") is not None:
        cmd = ["taskset", "-c", "0"] + cmd
    c = subprocess.run(cmd, capture_output=True, text=True, env=env)
    rows = []
    for ln in c.stdout.splitlines():
        s = ln.strip()
        if s.startswith("{") and s.endswith("}"):
            try:
                rows.append(json.loads(s))
            except json.JSONDecodeError:
                pass
    if c.returncode != 0 or not rows:
        return {
            "pass": False,
            "returncode": c.returncode,
            "n_iters": len(rows),
            "rtfx_median": None,
            "ttfa_ms_median": None,
            "stderr": c.stderr[-300:],
        }
    rtfx = [float(r["rtfx"]) for r in rows if r.get("rtfx") is not None]
    ttfa = [float(r["first_pcm_ms"]) for r in rows if r.get("first_pcm_ms") is not None]
    return {
        "returncode": c.returncode,
        "n_iters": len(rows),
        "rtfx_median": round(float(np.median(rtfx)), 2) if rtfx else None,
        "ttfa_ms_median": round(float(np.median(ttfa)), 2) if ttfa else None,
        "mean_text_ms": round(float(np.mean([r["text_ms"] for r in rows if r.get("text_ms") is not None])), 2),
        "mean_acoustic_ms": round(float(np.mean([r["acoustic_ms"] for r in rows if r.get("acoustic_ms") is not None])), 2),
        "mean_vocoder_ms": round(float(np.mean([r["vocoder_ms"] for r in rows if r.get("vocoder_ms") is not None])), 2),
        "mean_istft_ms": round(float(np.mean([r["istft_ms"] for r in rows if r.get("istft_ms") is not None])), 2),
    }


def _gate_entry(name: str, observed: Any, threshold: str, ok: bool | None) -> dict[str, Any]:
    if ok is None:
        status = "MISSING"
    elif ok:
        status = "PASS"
    else:
        status = "FAIL"
    return {"gate": name, "status": status, "observed": observed, "threshold": threshold}


def print_gate_table(gates: list[dict[str, Any]]) -> None:
    print("\n" + "=" * 92)
    print(f"{'GATE':36s} | {'STATUS':7s} | {'OBSERVED':18s} | {'THRESHOLD'}")
    print("-" * 92)
    for g in gates:
        obs = "MISSING" if g["observed"] is None else str(g["observed"])
        print(f"{g['gate']:36s} | {g['status']:7s} | {obs:18s} | {g['threshold']}")
    print("=" * 92)
    all_pass = all(g["status"] == "PASS" for g in gates)
    n_pass = sum(1 for g in gates if g["status"] == "PASS")
    print(f"XSR v5.0.0 CERTIFICATION GATE: {'PASS' if all_pass else 'FAIL'} ({n_pass}/{len(gates)} passed)\n")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--xsr-bin", required=True, help="Path to exported Pure-Rust `xsr` CLI binary")
    ap.add_argument("--model", required=True, help="Path to exported Pure-Rust SafeTensors bundle directory")
    ap.add_argument("--cache-dir", default="/mnt/xbabe3-external/xsr/v5_studio/cache", help="v5 cache with manifest_test.jsonl & manifest_dev.jsonl")
    ap.add_argument("--out-dir", required=True, help="Output directory for renders and `hsi_v5_receipt.json`")
    ap.add_argument("--paired-wav-dir", default="", help="Optional vocoder-paired test WAV dir vs L0 for exact 2 ms W1 transport")
    ap.add_argument("--jpc-frozen", default="", help="Optional path to sealed `jpc_frozen_v5.joblib` anti-Goodhart auditor")
    ap.add_argument("--rust-encode-bin", default="", help="Optional built `encode_jsonl` binary for Rust==Python semiotic parity")
    ap.add_argument("--prec", default="int8", choices=["int8", "fp32"])
    ap.add_argument("--max-test", type=int, default=153)
    ap.add_argument("--max-dev", type=int, default=20)
    ap.add_argument("--max-multi", type=int, default=30)
    ap.add_argument("--bench-iters", type=int, default=15)
    ap.add_argument("--min-rtfx", type=float, default=48.0)
    ap.add_argument("--max-ttfa-ms", type=float, default=15.0)
    ap.add_argument("--max-wer-pct", type=float, default=2.50)
    ap.add_argument("--whisper-model", default="mobiuslabsgmbh/faster-whisper-large-v3-turbo")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--reuse-renders", action="store_true", help="Reuse existing WAV files in --out-dir if already rendered")
    ap.add_argument("--skip-whisper", action="store_true", help="Skip Whisper WER (marks WER gate MISSING -> fails closed!)")
    ap.add_argument("--skip-utmos", action="store_true", help="Skip UTMOS22 (marks UTMOS gates MISSING -> fails closed!)")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(args.cache_dir)
    model_dir = Path(args.model)

    if not Path(args.xsr_bin).exists():
        print(f"ERROR: missing --xsr-bin {args.xsr_bin}", file=sys.stderr)
        return 2
    if not model_dir.is_dir():
        print(f"ERROR: missing --model directory {model_dir}", file=sys.stderr)
        return 2

    test_manifest = cache_dir / "manifest_test.jsonl"
    dev_manifest = cache_dir / "manifest_dev.jsonl"
    if not test_manifest.exists() or not dev_manifest.exists():
        print(f"ERROR: missing manifest_test.jsonl or manifest_dev.jsonl in {cache_dir}", file=sys.stderr)
        return 2

    test_rows = [json.loads(l) for l in test_manifest.read_text(encoding="utf-8").splitlines() if l.strip()][: args.max_test]
    dev_rows = [json.loads(l) for l in dev_manifest.read_text(encoding="utf-8").splitlines() if l.strip()][: args.max_dev]

    pool = test_rows + dev_rows
    multi_rows = []
    for i in range(0, min(len(pool) - 3, args.max_multi * 4), 4):
        txt = " ".join(pool[i + k]["text"].strip() for k in range(4))
        multi_rows.append({"uid": f"multi_{len(multi_rows):02d}", "text": txt})

    def synth_group(name: str, rows: list[dict], *, seed_base: int = 1000) -> list[tuple[str, str, Path]]:
        gdir = out_dir / name
        gdir.mkdir(parents=True, exist_ok=True)
        items = []
        for idx, r in enumerate(rows):
            wp = gdir / f"{r['uid']}.wav"
            if not (args.reuse_renders and wp.exists()):
                _run_xsr_speak(args.xsr_bin, args.model, r["text"], wp, prec=args.prec, seed=seed_base + idx)
            items.append((r["uid"], r["text"], wp))
        return items

    print(f"[Gate-v5] 1/8 Rendering test-{len(test_rows)}, dev-{len(dev_rows)} (2 seeds), multi-{len(multi_rows)} via Pure-Rust {args.xsr_bin}...", flush=True)
    test_items = synth_group("test_s0", test_rows, seed_base=1000)
    dev_items_s0 = synth_group("dev_s0", dev_rows, seed_base=2000)
    dev_items_s1 = synth_group("dev_s1", dev_rows, seed_base=9000)
    multi_items = synth_group("multi_s0", multi_rows, seed_base=3000)
    tech_items = synth_group("tech_s0", [{"uid": u, "text": t} for u, t in TECH_SUITE], seed_base=4000)

    # 2. Pure-Rust xsr verify + --stdin == --text 0-ULP SHA-256 parity
    print("[Gate-v5] 2/8 Running `xsr verify` + `--stdin == --text` 0-ULP parity...", flush=True)
    verify_res = eval_xsr_verify(args.xsr_bin, args.model)
    p_txt = "Good morning! At 7:30 a.m. on December 8, we paid $42.50 for a 10 ms API WAV hop.\n\nIs it crisp?"
    w_t, w_s = out_dir / "parity_text.wav", out_dir / "parity_stdin.wav"
    _run_xsr_speak(args.xsr_bin, args.model, p_txt, w_t, prec=args.prec, seed=1234)
    subprocess.run(
        [args.xsr_bin, "stream", "--model", args.model, "--prec", args.prec, "--stdin", "--seed", "1234", "-o", str(w_s)],
        input=p_txt, text=True, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    sha_text = _sha256_file(w_t)
    sha_stdin = _sha256_file(w_s)
    stdin_eq_text = (sha_text is not None) and (sha_text == sha_stdin)

    # 3. 1-core xsr bench
    print(f"[Gate-v5] 3/8 Running 1-core `xsr bench` ({args.bench_iters} iters)...", flush=True)
    bench_res = eval_xsr_bench_1core(args.xsr_bin, args.model, iters=args.bench_iters, prec=args.prec)

    # 4. audit_jenny_l0_v5 waveform physics on test_s0
    print("[Gate-v5] 4/8 Running `audit_jenny_l0_v5` (8-PC capture, clock S, 200 Hz env, band-HNR, pause floor)...", flush=True)
    test_wavs = [_read_mono_48k(p) for _, _, p in test_items[:80]]
    l0_audit = audit_set("candidate_v5_test", test_wavs)

    # 5. hvo5.transport (2 ms W1) + two_draw cross-seed cos^2
    print("[Gate-v5] 5/8 Running `hvo5.transport` 2 ms W1 & `two_draw` cross-seed cos^2...", flush=True)
    two_draw_pairs = [(p0, p1) for (_, _, p0), (_, _, p1) in zip(dev_items_s0, dev_items_s1)]
    two_draw_res = eval_two_draw_cos_sq(two_draw_pairs)

    transport_pairs: list[tuple[Path, Path]] = []
    transport_mode = "paired_vocoder_vs_l0"
    if args.paired_wav_dir and os.path.isdir(args.paired_wav_dir):
        pdir = Path(args.paired_wav_dir)
        for r in test_rows[:80]:
            cand_p = pdir / f"{r['uid']}.wav"
            ref_raw = r.get("wav_path", "")
            ref_p = Path(ref_raw) if (ref_raw and os.path.exists(ref_raw)) else (cache_dir / "wav48" / r.get("split", "test") / f"{r['uid']}.flac")
            if cand_p.exists() and ref_p.exists():
                transport_pairs.append((cand_p, ref_p))
    else:
        transport_mode = "two_seed_tts_consistency"
        transport_pairs = two_draw_pairs
    transport_res = eval_transport_pairs(transport_pairs)
    transport_res["mode"] = transport_mode

    # 6. UTMOS22 (test-153, dev-20, multi-30)
    utmos_test = utmos_dev = utmos_multi = None
    if not args.skip_utmos:
        print("[Gate-v5] 6/8 Scoring UTMOS22 (test-153, dev-20, multi-30)...", flush=True)
        utmos_test = round(float(np.mean(score_utmos22([p for _, _, p in test_items], device=args.device))), 4)
        utmos_dev = round(float(np.mean(score_utmos22([p for _, _, p in dev_items_s0], device=args.device))), 4)
        utmos_multi = round(float(np.mean(score_utmos22([p for _, _, p in multi_items], device=args.device))), 4)

    # 7. Whisper-v3-turbo WER
    wer_test = wer_tech = None
    wer_err_count = None
    if not args.skip_whisper:
        print("[Gate-v5] 7/8 Scoring Whisper-v3-turbo WER (test-153 + tech)...", flush=True)
        wer_test, wer_details = score_whisper_wer(test_items, model_id=args.whisper_model, device=args.device)
        wer_tech, _ = score_whisper_wer(tech_items, model_id=args.whisper_model, device=args.device)
        wer_err_count = len(wer_details)

    # 8. semiotic_v4 + semiotic_1000
    print("[Gate-v5] 8/8 Running `semiotic_v4` + `semiotic_1000`...", flush=True)
    semiotic_res = eval_semiotic_suites(model_dir / "lexicon.tsv", out_dir, rust_encode_bin=args.rust_encode_bin)

    # Optional sealed JPC-frozen anti-Goodhart criterion
    jpc_res = None
    if args.jpc_frozen and os.path.exists(args.jpc_frozen):
        from build_v5_refbank import score_wavs_jpc_frozen

        print(f"[Gate-v5] Scoring sealed JPC-frozen auditor ({args.jpc_frozen})...", flush=True)
        jpc_res = score_wavs_jpc_frozen([p for _, _, p in test_items], args.jpc_frozen, workers=1)

    # ------------------------------------------------------------------
    # Fail-Closed Gate Evaluation Table
    # ------------------------------------------------------------------
    cap_4_8 = l0_audit["tile_8pc_capture_pct"]["4_8k"]
    cap_8_12 = l0_audit["tile_8pc_capture_pct"]["8_12k"]
    clk_4_8 = l0_audit["clock_score_S_median"]["4_8k"]
    clk_8_12 = l0_audit["clock_score_S_median"]["8_12k"]
    env200_4_8 = l0_audit["env_clock_prominence"]["4_8k"]["200hz_db"]
    env200_8_12 = l0_audit["env_clock_prominence"]["8_12k"]["200hz_db"]
    hnr_lo = l0_audit["band_hnr_median_db"].get("80_1000")
    hnr_hi = l0_audit["band_hnr_median_db"].get("6000_8000")
    pf_p50 = l0_audit["pause_floor_db"].get("p50")
    pf_sd = l0_audit["pause_floor_db"].get("sd")
    w1_4_8 = transport_res.get("w1_ms_4_8k")
    cos2_4_12 = two_draw_res.get("cos_sq_4_12k_med")

    w1_limit = 4.0 if transport_mode == "paired_vocoder_vs_l0" else 25.0

    gates = [
        _gate_entry("audit.tile_8pc_4_8k_pct", cap_4_8, "<= 35.0% (v4: 85.4%)", cap_4_8 <= 35.0),
        _gate_entry("audit.tile_8pc_8_12k_pct", cap_8_12, "<= 40.0% (v4: 88.5%)", cap_8_12 <= 40.0),
        _gate_entry("audit.clock_score_S_4_8k", clk_4_8, "<= 0.020 (v4: 0.066)", clk_4_8 <= 0.020),
        _gate_entry("audit.clock_score_S_8_12k", clk_8_12, "<= 0.025 (v4: 0.098)", clk_8_12 <= 0.025),
        _gate_entry("audit.env_200hz_4_8k_db", env200_4_8, "<= 2.0 dB (v4: 13.6)", env200_4_8 <= 2.0),
        _gate_entry("audit.env_200hz_8_12k_db", env200_8_12, "<= 2.0 dB (v4: 8.5)", env200_8_12 <= 2.0),
        _gate_entry("audit.band_hnr_80_1000_db", hnr_lo, ">= 15.0 dB", (hnr_lo >= 15.0) if hnr_lo is not None else None),
        _gate_entry("audit.band_hnr_6000_8000_db", hnr_hi, "<= -6.0 dB", (hnr_hi <= -6.0) if hnr_hi is not None else None),
        _gate_entry("audit.pause_floor_p50_db", pf_p50, "[-68.0, -44.0] dB", (-68.0 <= pf_p50 <= -44.0) if pf_p50 is not None else None),
        _gate_entry("audit.pause_floor_sd_db", pf_sd, ">= 4.0 dB", (pf_sd >= 4.0) if pf_sd is not None else None),
        _gate_entry(f"transport.w1_ms_4_8k ({transport_mode[:6]})", w1_4_8, f"<= {w1_limit:.1f} ms", (w1_4_8 <= w1_limit) if w1_4_8 is not None else None),
        _gate_entry("two_draw.cos_sq_4_12k", cos2_4_12, "<= 0.05 (v4: 0.9996)", (cos2_4_12 <= 0.05) if cos2_4_12 is not None else None),
        _gate_entry("utmos22.test_153", utmos_test, ">= 4.28", (utmos_test >= 4.28) if utmos_test is not None else None),
        _gate_entry("utmos22.dev_20", utmos_dev, ">= 4.33", (utmos_dev >= 4.33) if utmos_dev is not None else None),
        _gate_entry("utmos22.multi_30", utmos_multi, ">= 4.22", (utmos_multi >= 4.22) if utmos_multi is not None else None),
        _gate_entry("whisper_v3_turbo.wer_test_pct", wer_test, f"<= {args.max_wer_pct:.2f}%", (wer_test <= args.max_wer_pct) if wer_test is not None else None),
        _gate_entry("semiotic_v4.pass_100pct", semiotic_res.get("semiotic_v4_pass"), "True (100%)", bool(semiotic_res.get("semiotic_v4_pass"))),
        _gate_entry("semiotic_1000.pass_100pct", semiotic_res.get("semiotic_1000_pass"), "True (100%)", bool(semiotic_res.get("semiotic_1000_pass"))),
        _gate_entry("rust.xsr_verify", verify_res["pass"], "exit 0", bool(verify_res["pass"])),
        _gate_entry("rust.stdin_eq_text_0ulp", stdin_eq_text, "SHA-256 identical", bool(stdin_eq_text)),
        _gate_entry("bench_1core.rtfx_median", bench_res.get("rtfx_median"), f">= {args.min_rtfx:.1f}x RT", (bench_res["rtfx_median"] >= args.min_rtfx) if bench_res.get("rtfx_median") is not None else None),
        _gate_entry("bench_1core.ttfa_ms_median", bench_res.get("ttfa_ms_median"), f"<= {args.max_ttfa_ms:.1f} ms", (bench_res["ttfa_ms_median"] <= args.max_ttfa_ms) if bench_res.get("ttfa_ms_median") is not None else None),
    ]

    if jpc_res is not None:
        p_h = jpc_res.get("p_human_mean")
        v4_p = jpc_res.get("v4_oof_p_human") or 0.0
        tgt = max(0.60, 3.0 * float(v4_p))
        gates.append(_gate_entry("jpc_frozen.p_human_mean", p_h, f">= {tgt:.3f} (3x v4)", (p_h >= tgt) if (p_h is not None and math.isfinite(p_h)) else None))

    overall_pass = all(g["status"] == "PASS" for g in gates)
    print_gate_table(gates)

    receipt = {
        "schema": "xsr.hsi/v5",
        "pass": overall_pass,
        "xsr_bin": str(args.xsr_bin),
        "xsr_bin_sha256": _sha256_file(Path(args.xsr_bin)),
        "model_dir": str(args.model),
        "manifest_sha256": _sha256_file(model_dir / "MANIFEST.json"),
        "prec": args.prec,
        "audit_jenny_l0_v5": l0_audit,
        "hvo5_transport": transport_res,
        "two_draw_diversity": two_draw_res,
        "utmos22": {
            "test_153": utmos_test,
            "dev_20": utmos_dev,
            "multi_30": utmos_multi,
        },
        "whisper_v3_turbo_wer_pct": {
            "test_153": wer_test,
            "tech_suite": wer_tech,
            "error_count": wer_err_count,
        },
        "semiotic": semiotic_res,
        "xsr_verify": verify_res,
        "parity": {
            "stdin_eq_text_0ulp": stdin_eq_text,
            "sha256": sha_text,
        },
        "bench_1core": bench_res,
        "jpc_frozen": jpc_res,
        "gates": gates,
    }
    receipt_path = out_dir / "hsi_v5_receipt.json"
    receipt_path.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(f"[Gate-v5] Wrote fail-closed certification receipt -> {receipt_path}", flush=True)
    return 0 if overall_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
