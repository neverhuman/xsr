#!/usr/bin/env python3
"""Fail-Closed XSR v6.0.0 Certification Gate Runner (`eval_v6_gate.py`).

Scores Pure-Rust INT8 WAVs from an exported `xsr` binary + SafeTensors bundle across EVERY v6 release criterion:
  1. Suites rendered via Pure-Rust `xsr speak --prec int8`:
       - `test-153` (Jenny held-out test)
       - `dev-20` (2 independent seeds for cross-seed `two_draw` diversity)
       - `multi-30` (multi-sentence paragraphs for UTMOS22 & breath pairwise correlation)
       - `dev_clean100_cased` (LibriTTS-R / LibriSpeech cased OOD intelligibility)
       - `v5.0.0-complex` at BOTH `1.0x` AND `1.5x` speed (complex punctuation, numbers, multi-sentence pauses)
  2. Core quality & intelligibility:
       - `UTMOS22`: `test-153` (>= 4.30), `dev-20` (>= 4.35), `multi-30` (>= 4.25)
       - `Whisper-v3-turbo` WER: `test-153` (<= 2.25%), `dev_clean100_cased` (<= 2.50%),
         `v5.0.0-complex` 1.0x (<= 2.50%) & 1.5x (<= 3.50%)
       - `semiotic_1000` (100% pass) + `semiotic_v4` (100% pass)
       - `JPC-frozen` anti-Goodhart criterion (`p_human >= 0.65`)
  3. v6 Physics & Forensic Regression Gates:
       - `12 kHz` spectral ridge excess (`<= 1.50 dB` above smooth 9.5-11 & 13-14.5 kHz shoulders)
       - Breath pairwise spectral cosine correlation across `multi-30` (`<= 0.85`, breaking v5's 0.973!)
       - `1.5x` speed sentence pause median (`>= 140 ms`, fixing v5's 82 ms collapse!) & jitter stability
       - 30% frozen sentinel anti-Goodhart transfer ratio (`T >= 0.50`)
       - `audit_jenny_l0_v5`: 8-PC 10 ms capture, clock score S, 200 Hz env clock line, band-HNR, pause floor
       - `hvo5.transport`: 2 ms Smooth 1D W1 consonant temporal transport
       - `two_draw`: Cross-seed squared waveform cosine (`cos^2 <= 0.05` in 4-12 kHz)
  4. Pure-Rust Systems Contract:
       - `xsr verify` (SHA-256 manifest & SafeTensors integrity)
       - `--stdin == --text` 0-ULP SHA-256 parity
       - 1-core `xsr bench` (`RTFx >= 55.0x` configurable, `TTFA <= 15.0 ms`)

FAIL-CLOSED: Any missing, malformed, skipped-but-required, or failing gate exits non-zero (1).
Prints a formatted PASS/FAIL gate table and writes `hsi_v6_receipt.json`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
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
from eval_v5_gate import (
    _gate_entry,
    _read_mono_48k,
    _sha256_file,
    eval_semiotic_suites,
    eval_transport_pairs,
    eval_two_draw_cos_sq,
    eval_xsr_bench_1core,
    eval_xsr_verify,
    score_utmos22,
    score_whisper_wer,
)

SR = 48_000

V5_COMPLEX_SUITE = [
    (
        "01-narrative",
        "Long before dawn broke over the harbor, the old lighthouse keeper climbed the iron stairs, paused to catch his breath, "
        "and watched the quiet tide sweep past the breakwater.",
    ),
    (
        "02-frication",
        "Sarah swiftly sifted shiny seashells beside the misty seashore, listening to soft sizzling breezes brush through dry sagebrush.",
    ),
    (
        "03-plosives",
        "Peter picked a peck of crisp pickled peppers, tapped the copper kettle twice, and packed big cardboard crates before tea time.",
    ),
    (
        "04-prosody",
        "Wait—are you absolutely certain that's what she meant? Yes! Every single emphasis, rising question, and gentle pause matters.",
    ),
    (
        "05-semiotics",
        "At 7:30 a.m. on December 9, 2026, Dr. Chen paid $1,249.50 for three 48 kHz studio microphones—an increase of 15.5% over Q3.",
    ),
    (
        "06-technical",
        "The HTTP/2 API returned a 200 OK JSON payload over TLS 1.3 in 8.4 milliseconds, running AVX2 INT8 GEMM at 74.8x real-time.",
    ),
    (
        "07-heteronyms",
        "The wind was too strong to wind the sail, so I read the live report I had read yesterday before taking a bow at the bow of the ship.",
    ),
    (
        "08-oov",
        "During the Reykjavik symposium, Dr. Szczepanski demonstrated the velopharyngeal micro-transducer and a novel Chebyshev-vocoder filterbank.",
    ),
    (
        "09-punctuation",
        "First, preheat the oven to 375 degrees Fahrenheit; second, whisk two eggs with a pinch of salt; finally, bake for 25 minutes.\n\n"
        "Let it cool for ten minutes before slicing.",
    ),
    (
        "10-continuity",
        "Why do human speakers breathe differently between paragraphs than between commas? Because phrasing, lung volume, and semantic emphasis "
        "shape every single pause across an extended passage.\n\nWhen we read aloud for ten minutes straight, our breath resets naturally at clause "
        "boundaries while pitch and energy settle gently toward each terminal cadence.",
    ),
]


def _run_xsr_speak_v6(
    xsr_bin: str,
    model: str,
    text: str,
    out_wav: Path,
    *,
    prec: str = "int8",
    seed: int = 1234,
    speed: float = 1.0,
) -> None:
    cmd = [
        xsr_bin, "speak", "--model", model, "--prec", prec,
        "--text", text, "--seed", str(seed), "-o", str(out_wav),
    ]
    if abs(float(speed) - 1.0) > 1e-4:
        cmd += ["--speed", f"{float(speed):.3f}"]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def measure_12khz_ridge_db(wavs: list[np.ndarray], sr: int = SR, n_fft: int = 2048, hop: int = 480) -> dict[str, float | None]:
    """Measure narrowband 11.5-12.5 kHz spectral ridge excess (dB) over 9.5-11.0 & 13.0-14.5 kHz shoulders."""
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
    ridge_m = (freqs >= 11_500.0) & (freqs <= 12_500.0)
    sh_lo = (freqs >= 9_500.0) & (freqs < 11_000.0)
    sh_hi = (freqs > 13_000.0) & (freqs <= 14_500.0)
    win = np.hanning(n_fft).astype(np.float64)
    vals: list[float] = []
    for y in wavs:
        if len(y) < n_fft * 2:
            continue
        n_f = 1 + (len(y) - n_fft) // hop
        acc = np.zeros(n_fft // 2 + 1, dtype=np.float64)
        for i in range(n_f):
            seg = y[i * hop : i * hop + n_fft].astype(np.float64) * win
            sp = np.fft.rfft(seg)
            acc += sp.real * sp.real + sp.imag * sp.imag
        acc /= max(1, n_f)
        p_r = float(np.mean(acc[ridge_m])) + 1e-18
        p_s = 0.5 * (float(np.mean(acc[sh_lo])) + float(np.mean(acc[sh_hi]))) + 1e-18
        vals.append(10.0 * math.log10(p_r / p_s))
    if not vals:
        return {"ridge_12khz_median_db": None, "ridge_12khz_p90_db": None}
    return {
        "ridge_12khz_median_db": round(float(np.median(vals)), 3),
        "ridge_12khz_p90_db": round(float(np.percentile(vals, 90)), 3),
    }


def measure_breath_pairwise_corr(wavs: list[np.ndarray], sr: int = SR, hop: int = 480, n_fft: int = 2048) -> dict[str, Any]:
    """Detect inter-sentence breath segments across multi-sentence WAVs and measure pairwise spectral cosine.

    A breath segment is a contiguous 120-500 ms low-energy unvoiced aspiration span (between -52 dB and
    -24 dB relative to utterance speech peak, with spectral centroid >= 1.2 kHz).
    Returns median pairwise cosine similarity across detected breaths (v5 templated baseline: 0.973!).
    """
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
    hi_m = (freqs >= 1000.0) & (freqs <= 10000.0)
    win = np.hanning(n_fft).astype(np.float64)
    breath_vecs: list[np.ndarray] = []

    for y in wavs:
        if len(y) < n_fft * 10:
            continue
        n_f = 1 + (len(y) - n_fft) // hop
        rms = np.zeros(n_f, dtype=np.float64)
        specs = np.zeros((n_f, int(hi_m.sum())), dtype=np.float64)
        cent = np.zeros(n_f, dtype=np.float64)
        for i in range(n_f):
            seg = y[i * hop : i * hop + n_fft].astype(np.float64)
            rms[i] = math.sqrt(float(np.mean(seg * seg)) + 1e-18)
            sp = np.fft.rfft(seg * win)
            pw = sp.real * sp.real + sp.imag * sp.imag + 1e-18
            specs[i] = np.log(pw[hi_m])
            cent[i] = float(np.sum(freqs * pw) / np.sum(pw))
        peak_db = 20.0 * math.log10(float(np.percentile(rms, 95)) + 1e-12)
        db = 20.0 * np.log10(rms + 1e-12) - peak_db
        # Candidate breath frames: quiet but above silence floor (-52..-22 dB rel peak) + noisy/fricative centroid
        is_br = (db >= -52.0) & (db <= -22.0) & (cent >= 1100.0)
        # Extract contiguous runs of 12..55 frames (120..550 ms)
        i = 0
        while i < n_f:
            if not is_br[i]:
                i += 1
                continue
            j = i
            while j < n_f and is_br[j]:
                j += 1
            if 12 <= (j - i) <= 55:
                v = specs[i:j].mean(axis=0)
                v = v - v.mean()
                nrm = float(np.linalg.norm(v))
                if nrm > 1e-6:
                    breath_vecs.append(v / nrm)
            i = j

    if len(breath_vecs) < 2:
        return {"n_breaths": len(breath_vecs), "pairwise_cos_median": None, "pairwise_cos_p90": None}
    M = np.stack(breath_vecs, axis=0)
    G = M @ M.T
    tri = G[np.triu_indices(len(breath_vecs), k=1)]
    return {
        "n_breaths": len(breath_vecs),
        "pairwise_cos_median": round(float(np.median(tri)), 4),
        "pairwise_cos_p90": round(float(np.percentile(tri, 90)), 4),
    }


def _extract_pauses_ms(y: np.ndarray, sr: int = SR, hop: int = 480) -> list[float]:
    """Detect internal speech pauses (contiguous quiet runs >= 60 ms between active speech regions)."""
    n_f = len(y) // hop
    if n_f < 20:
        return []
    frames = y[: n_f * hop].reshape(n_f, hop)
    rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-18)
    peak = float(np.percentile(rms, 95)) + 1e-12
    quiet = (20.0 * np.log10(rms / peak + 1e-12)) < -30.0
    # Strip leading & trailing silence
    act = np.where(~quiet)[0]
    if len(act) < 4:
        return []
    s0, s1 = int(act[0]), int(act[-1])
    pauses: list[float] = []
    i = s0
    while i <= s1:
        if not quiet[i]:
            i += 1
            continue
        j = i
        while j <= s1 and quiet[j]:
            j += 1
        dur_ms = (j - i) * (1000.0 * hop / sr)
        if dur_ms >= 60.0:
            pauses.append(dur_ms)
        i = j
    return pauses


def _envelope_jitter_ratio(y: np.ndarray, sr: int = SR, hop: int = 480) -> float:
    """Measure normalized short-term voiced envelope jitter (detects 1.5x robotic stutter / instability)."""
    n_f = len(y) // hop
    if n_f < 10:
        return float("nan")
    frames = y[: n_f * hop].reshape(n_f, hop)
    rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-18)
    thr = float(np.percentile(rms, 50))
    act = rms[rms >= thr]
    if len(act) < 5:
        return float("nan")
    log_a = np.log(act + 1e-8)
    return float(np.mean(np.abs(np.diff(log_a))))


def measure_speed15x_pause_and_jitter(
    wavs_1x: list[np.ndarray],
    wavs_15x: list[np.ndarray],
    sr: int = SR,
) -> dict[str, Any]:
    """Audit 1.5x speaking-rate accuracy, sentence pause preservation (fixes 82 ms collapse!), & jitter."""
    pauses_1x: list[float] = []
    pauses_15x: list[float] = []
    rate_ratios: list[float] = []
    jit_1x: list[float] = []
    jit_15x: list[float] = []

    for w1, w15 in zip(wavs_1x, wavs_15x):
        pauses_1x.extend(_extract_pauses_ms(w1, sr=sr))
        pauses_15x.extend(_extract_pauses_ms(w15, sr=sr))
        if len(w15) > 0:
            rate_ratios.append(float(len(w1)) / float(len(w15)))
        j1 = _envelope_jitter_ratio(w1, sr=sr)
        j15 = _envelope_jitter_ratio(w15, sr=sr)
        if math.isfinite(j1):
            jit_1x.append(j1)
        if math.isfinite(j15):
            jit_15x.append(j15)

    j_ratio = (float(np.median(jit_15x)) / max(float(np.median(jit_1x)), 1e-6)) if (jit_1x and jit_15x) else None
    return {
        "n_utts": len(wavs_15x),
        "pause_1x_median_ms": round(float(np.median(pauses_1x)), 1) if pauses_1x else None,
        "pause_15x_median_ms": round(float(np.median(pauses_15x)), 1) if pauses_15x else None,
        "n_pauses_15x": len(pauses_15x),
        "effective_speed_median": round(float(np.median(rate_ratios)), 3) if rate_ratios else None,
        "jitter_15x_to_1x_ratio": round(j_ratio, 3) if j_ratio is not None else None,
    }


def load_sentinel_transfer_ratio(sentinel_receipt_path: str) -> dict[str, Any]:
    """Read 30% frozen-sentinel anti-Goodhart transfer ratio `T = delta_sentinel / delta_active`."""
    if not sentinel_receipt_path or not os.path.exists(sentinel_receipt_path):
        return {"source": None, "transfer_ratio": None, "sentinel_fraction": 0.30}
    data = json.loads(Path(sentinel_receipt_path).read_text(encoding="utf-8"))
    ratio = data.get("transfer_ratio", data.get("sentinel_transfer_ratio"))
    return {
        "source": sentinel_receipt_path,
        "transfer_ratio": round(float(ratio), 4) if ratio is not None and math.isfinite(float(ratio)) else None,
        "sentinel_fraction": float(data.get("sentinel_fraction", 0.30)),
        "n_active": data.get("n_active"),
        "n_sentinel": data.get("n_sentinel"),
    }


def print_v6_gate_table(gates: list[dict[str, Any]]) -> None:
    print("\n" + "=" * 98)
    print(f"{'V6 GATE':40s} | {'STATUS':7s} | {'OBSERVED':18s} | {'THRESHOLD'}")
    print("-" * 98)
    for g in gates:
        obs = "MISSING" if g["observed"] is None else str(g["observed"])
        print(f"{g['gate']:40s} | {g['status']:7s} | {obs:18s} | {g['threshold']}")
    print("=" * 98)
    all_pass = all(g["status"] == "PASS" for g in gates)
    n_pass = sum(1 for g in gates if g["status"] == "PASS")
    print(f"XSR v6.0.0 CERTIFICATION GATE: {'PASS' if all_pass else 'FAIL'} ({n_pass}/{len(gates)} passed)\n")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--xsr-bin", required=True, help="Path to exported Pure-Rust `xsr` CLI binary")
    ap.add_argument("--model", required=True, help="Path to exported Pure-Rust SafeTensors bundle directory")
    ap.add_argument("--cache-dir", default="/mnt/xbabe3-external/xsr/v5_studio/cache")
    ap.add_argument("--dev-clean100-json", default=str(REPO_ROOT / "docs" / "paper" / "data" / "prompts" / "dev_clean100_cased.json"))
    ap.add_argument("--out-dir", required=True, help="Output directory for renders and `hsi_v6_receipt.json`")
    ap.add_argument("--paired-wav-dir", default="", help="Optional vocoder-paired test WAV dir vs L0 for exact 2 ms W1")
    ap.add_argument("--jpc-frozen", default="", help="Path to sealed `jpc_frozen_v5.joblib` (or v6) anti-Goodhart auditor")
    ap.add_argument("--sentinel-receipt", default="", help="JSON receipt containing 30%% frozen-sentinel transfer_ratio")
    ap.add_argument("--rust-encode-bin", default="")
    ap.add_argument("--prec", default="int8", choices=["int8", "fp32"])
    ap.add_argument("--max-test", type=int, default=153)
    ap.add_argument("--max-dev", type=int, default=20)
    ap.add_argument("--max-multi", type=int, default=30)
    ap.add_argument("--max-clean100", type=int, default=100)
    ap.add_argument("--bench-iters", type=int, default=15)
    ap.add_argument("--min-rtfx", type=float, default=55.0)
    ap.add_argument("--max-ttfa-ms", type=float, default=15.0)
    ap.add_argument("--max-wer-test-pct", type=float, default=2.25)
    ap.add_argument("--max-wer-clean100-pct", type=float, default=2.50)
    ap.add_argument("--max-wer-complex1x-pct", type=float, default=2.50)
    ap.add_argument("--max-wer-complex15x-pct", type=float, default=3.50)
    ap.add_argument("--max-ridge-12khz-db", type=float, default=1.50)
    ap.add_argument("--max-breath-corr", type=float, default=0.85)
    ap.add_argument("--min-pause-15x-ms", type=float, default=140.0)
    ap.add_argument("--min-sentinel-transfer", type=float, default=0.50)
    ap.add_argument("--whisper-model", default="mobiuslabsgmbh/faster-whisper-large-v3-turbo")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--reuse-renders", action="store_true")
    ap.add_argument("--skip-whisper", action="store_true", help="Marks WER gates MISSING -> fails closed!")
    ap.add_argument("--skip-utmos", action="store_true", help="Marks UTMOS gates MISSING -> fails closed!")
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

    clean100_rows: list[dict[str, Any]] = []
    if args.dev_clean100_json and os.path.exists(args.dev_clean100_json):
        clean100_rows = json.loads(Path(args.dev_clean100_json).read_text(encoding="utf-8"))[: args.max_clean100]

    complex_rows = [{"uid": u, "text": t} for u, t in V5_COMPLEX_SUITE]

    def synth_group(name: str, rows: list[dict], *, seed_base: int = 1000, speed: float = 1.0) -> list[tuple[str, str, Path]]:
        gdir = out_dir / name
        gdir.mkdir(parents=True, exist_ok=True)
        items = []
        for idx, r in enumerate(rows):
            wp = gdir / f"{r['uid']}.wav"
            if not (args.reuse_renders and wp.exists()):
                _run_xsr_speak_v6(args.xsr_bin, args.model, r["text"], wp, prec=args.prec, seed=seed_base + idx, speed=speed)
            items.append((r["uid"], r["text"], wp))
        return items

    print(
        f"[Gate-v6] 1/10 Rendering Pure-Rust {args.prec.upper()} WAVs: test-{len(test_rows)}, dev-{len(dev_rows)} (2 seeds), "
        f"multi-{len(multi_rows)}, clean100-{len(clean100_rows)}, complex-{len(complex_rows)} (1.0x & 1.5x)...",
        flush=True,
    )
    test_items = synth_group("test_s0", test_rows, seed_base=1000)
    dev_items_s0 = synth_group("dev_s0", dev_rows, seed_base=2000)
    dev_items_s1 = synth_group("dev_s1", dev_rows, seed_base=9000)
    multi_items = synth_group("multi_s0", multi_rows, seed_base=3000)
    clean100_items = synth_group("dev_clean100", clean100_rows, seed_base=4000) if clean100_rows else []
    complex_1x_items = synth_group("complex_1x", complex_rows, seed_base=5000, speed=1.0)
    complex_15x_items = synth_group("complex_15x", complex_rows, seed_base=5000, speed=1.5)

    # 2. Pure-Rust xsr verify + --stdin == --text 0-ULP parity
    print("[Gate-v6] 2/10 Running `xsr verify` + `--stdin == --text` 0-ULP parity...", flush=True)
    verify_res = eval_xsr_verify(args.xsr_bin, args.model)
    p_txt = V5_COMPLEX_SUITE[0][1] + "\n\n" + V5_COMPLEX_SUITE[3][1]
    w_t, w_s = out_dir / "parity_text.wav", out_dir / "parity_stdin.wav"
    _run_xsr_speak_v6(args.xsr_bin, args.model, p_txt, w_t, prec=args.prec, seed=1234)
    subprocess.run(
        [args.xsr_bin, "stream", "--model", args.model, "--prec", args.prec, "--stdin", "--seed", "1234", "-o", str(w_s)],
        input=p_txt, text=True, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    sha_text, sha_stdin = _sha256_file(w_t), _sha256_file(w_s)
    stdin_eq_text = (sha_text is not None) and (sha_text == sha_stdin)

    # 3. 1-core xsr bench
    print(f"[Gate-v6] 3/10 Running 1-core `xsr bench` ({args.bench_iters} iters)...", flush=True)
    bench_res = eval_xsr_bench_1core(args.xsr_bin, args.model, iters=args.bench_iters, prec=args.prec)

    # 4. audit_jenny_l0_v5 + 12 kHz ridge on test_s0
    print("[Gate-v6] 4/10 Running `audit_jenny_l0_v5` + 12 kHz spectral ridge check...", flush=True)
    test_wavs = [_read_mono_48k(p) for _, _, p in test_items[:80]]
    l0_audit = audit_set("candidate_v6_test", test_wavs)
    ridge_res = measure_12khz_ridge_db(test_wavs)

    # 5. Breath pairwise correlation on multi-30 + 1.5x pause/jitter audit on v5.0.0-complex
    print("[Gate-v6] 5/10 Running multi-30 breath pairwise correlation & 1.5x pause/jitter audit...", flush=True)
    multi_wavs = [_read_mono_48k(p) for _, _, p in multi_items]
    breath_res = measure_breath_pairwise_corr(multi_wavs)
    c1x_wavs = [_read_mono_48k(p) for _, _, p in complex_1x_items]
    c15x_wavs = [_read_mono_48k(p) for _, _, p in complex_15x_items]
    speed15x_res = measure_speed15x_pause_and_jitter(c1x_wavs, c15x_wavs)

    # 6. hvo5.transport (2 ms W1) + two_draw cross-seed cos^2
    print("[Gate-v6] 6/10 Running 2 ms W1 consonant transport & two-draw cross-seed cos^2...", flush=True)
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

    # 7. UTMOS22
    utmos_test = utmos_dev = utmos_multi = None
    if not args.skip_utmos:
        print("[Gate-v6] 7/10 Scoring UTMOS22 (test-153, dev-20, multi-30)...", flush=True)
        utmos_test = round(float(np.mean(score_utmos22([p for _, _, p in test_items], device=args.device))), 4)
        utmos_dev = round(float(np.mean(score_utmos22([p for _, _, p in dev_items_s0], device=args.device))), 4)
        utmos_multi = round(float(np.mean(score_utmos22([p for _, _, p in multi_items], device=args.device))), 4)

    # 8. Whisper-v3-turbo WER
    wer_test = wer_clean100 = wer_c1x = wer_c15x = None
    if not args.skip_whisper:
        print("[Gate-v6] 8/10 Scoring Whisper-v3-turbo WER (test-153, dev_clean100_cased, complex 1.0x & 1.5x)...", flush=True)
        wer_test, _ = score_whisper_wer(test_items, model_id=args.whisper_model, device=args.device)
        if clean100_items:
            wer_clean100, _ = score_whisper_wer(clean100_items, model_id=args.whisper_model, device=args.device)
        wer_c1x, _ = score_whisper_wer(complex_1x_items, model_id=args.whisper_model, device=args.device)
        wer_c15x, _ = score_whisper_wer(complex_15x_items, model_id=args.whisper_model, device=args.device)

    # 9. semiotic_v4 + semiotic_1000
    print("[Gate-v6] 9/10 Running `semiotic_v4` + `semiotic_1000`...", flush=True)
    semiotic_res = eval_semiotic_suites(model_dir / "lexicon.tsv", out_dir, rust_encode_bin=args.rust_encode_bin)

    # 10. JPC-frozen + 30% frozen sentinel transfer ratio + RFC §6.3 speed-invariance delta
    print("[Gate-v6] 10/10 Evaluating JPC-frozen, 1.0x vs 1.5x speed invariance, & 30% sentinel transfer...", flush=True)
    jpc_res = None
    jpc_speed_delta = None
    if args.jpc_frozen and os.path.exists(args.jpc_frozen):
        from build_v5_refbank import score_wavs_jpc_frozen
        jpc_res = score_wavs_jpc_frozen([p for _, _, p in test_items], args.jpc_frozen, workers=1)
        jpc_c1x = score_wavs_jpc_frozen([p for _, _, p in complex_1x_items], args.jpc_frozen, workers=1)
        jpc_c15x = score_wavs_jpc_frozen([p for _, _, p in complex_15x_items], args.jpc_frozen, workers=1)
        p1x = jpc_c1x.get("p_human_mean")
        p15x = jpc_c15x.get("p_human_mean")
        if p1x is not None and p15x is not None and math.isfinite(p1x) and math.isfinite(p15x):
            jpc_speed_delta = round(abs(float(p15x) - float(p1x)), 4)
    sentinel_res = load_sentinel_transfer_ratio(args.sentinel_receipt)

    # ------------------------------------------------------------------
    # Fail-Closed v6 Gate Table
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
    r12_db = ridge_res.get("ridge_12khz_median_db")
    br_cos = breath_res.get("pairwise_cos_median")
    p15_ms = speed15x_res.get("pause_15x_median_ms")
    j15_rat = speed15x_res.get("jitter_15x_to_1x_ratio")
    s_tr = sentinel_res.get("transfer_ratio")
    p_h = jpc_res.get("p_human_mean") if jpc_res is not None else None

    w1_limit = 4.0 if transport_mode == "paired_vocoder_vs_l0" else 25.0

    gates = [
        # Core physics & v5 continuity
        _gate_entry("audit.tile_8pc_4_8k_pct", cap_4_8, "<= 35.0%", cap_4_8 <= 35.0),
        _gate_entry("audit.tile_8pc_8_12k_pct", cap_8_12, "<= 40.0%", cap_8_12 <= 40.0),
        _gate_entry("audit.clock_score_S_4_8k", clk_4_8, "<= 0.020", clk_4_8 <= 0.020),
        _gate_entry("audit.clock_score_S_8_12k", clk_8_12, "<= 0.025", clk_8_12 <= 0.025),
        _gate_entry("audit.env_200hz_4_8k_db", env200_4_8, "<= 2.0 dB", env200_4_8 <= 2.0),
        _gate_entry("audit.env_200hz_8_12k_db", env200_8_12, "<= 2.0 dB", env200_8_12 <= 2.0),
        _gate_entry("audit.band_hnr_80_1000_db", hnr_lo, ">= 15.0 dB", (hnr_lo >= 15.0) if hnr_lo is not None else None),
        _gate_entry("audit.band_hnr_6000_8000_db", hnr_hi, "<= -6.0 dB", (hnr_hi <= -6.0) if hnr_hi is not None else None),
        _gate_entry("audit.pause_floor_p50_db", pf_p50, "[-68.0, -44.0] dB", (-68.0 <= pf_p50 <= -44.0) if pf_p50 is not None else None),
        _gate_entry("audit.pause_floor_sd_db", pf_sd, ">= 4.0 dB", (pf_sd >= 4.0) if pf_sd is not None else None),
        _gate_entry(f"transport.w1_ms_4_8k ({transport_mode[:6]})", w1_4_8, f"<= {w1_limit:.1f} ms", (w1_4_8 <= w1_limit) if w1_4_8 is not None else None),
        _gate_entry("two_draw.cos_sq_4_12k", cos2_4_12, "<= 0.05", (cos2_4_12 <= 0.05) if cos2_4_12 is not None else None),
        # v6 Forensic Regression Fixes
        _gate_entry("v6.ridge_12khz_median_db", r12_db, f"<= {args.max_ridge_12khz_db:.2f} dB", (r12_db <= args.max_ridge_12khz_db) if r12_db is not None else None),
        _gate_entry("v6.breath_pairwise_cos_multi30", br_cos, f"<= {args.max_breath_corr:.2f} (v5: 0.973)", (br_cos <= args.max_breath_corr) if br_cos is not None else None),
        _gate_entry("v6.speed15x_pause_median_ms", p15_ms, f">= {args.min_pause_15x_ms:.0f} ms (v5: 82 ms)", (p15_ms >= args.min_pause_15x_ms) if p15_ms is not None else None),
        _gate_entry("v6.speed15x_jitter_ratio", j15_rat, "<= 1.35x", (j15_rat <= 1.35) if j15_rat is not None else None),
        _gate_entry("v6.sentinel_30pct_transfer_ratio", s_tr, f">= {args.min_sentinel_transfer:.2f}", (s_tr >= args.min_sentinel_transfer) if s_tr is not None else None),
        _gate_entry("v6.jpc_frozen_p_human", p_h, ">= 0.65", (p_h >= 0.65) if (p_h is not None and math.isfinite(p_h)) else None),
        _gate_entry("v6.speed15x_p_human_delta", jpc_speed_delta, "<= 0.05", (jpc_speed_delta <= 0.05) if (jpc_speed_delta is not None and math.isfinite(jpc_speed_delta)) else None),
        # Quality & Intelligibility across all 5 suites
        _gate_entry("utmos22.test_153", utmos_test, ">= 4.30", (utmos_test >= 4.30) if utmos_test is not None else None),
        _gate_entry("utmos22.dev_20", utmos_dev, ">= 4.35", (utmos_dev >= 4.35) if utmos_dev is not None else None),
        _gate_entry("utmos22.multi_30", utmos_multi, ">= 4.25", (utmos_multi >= 4.25) if utmos_multi is not None else None),
        _gate_entry("whisper_v3_turbo.wer_test_153", wer_test, f"<= {args.max_wer_test_pct:.2f}%", (wer_test <= args.max_wer_test_pct) if wer_test is not None else None),
        _gate_entry("whisper_v3_turbo.wer_clean100", wer_clean100, f"<= {args.max_wer_clean100_pct:.2f}%", (wer_clean100 <= args.max_wer_clean100_pct) if wer_clean100 is not None else None),
        _gate_entry("whisper_v3_turbo.wer_complex_1x", wer_c1x, f"<= {args.max_wer_complex1x_pct:.2f}%", (wer_c1x <= args.max_wer_complex1x_pct) if wer_c1x is not None else None),
        _gate_entry("whisper_v3_turbo.wer_complex_15x", wer_c15x, f"<= {args.max_wer_complex15x_pct:.2f}%", (wer_c15x <= args.max_wer_complex15x_pct) if wer_c15x is not None else None),
        # Semiotics & Pure-Rust Contract
        _gate_entry("semiotic_v4.pass_100pct", semiotic_res.get("semiotic_v4_pass"), "True (100%)", bool(semiotic_res.get("semiotic_v4_pass"))),
        _gate_entry("semiotic_1000.pass_100pct", semiotic_res.get("semiotic_1000_pass"), "True (100%)", bool(semiotic_res.get("semiotic_1000_pass"))),
        _gate_entry("rust.xsr_verify", verify_res["pass"], "exit 0", bool(verify_res["pass"])),
        _gate_entry("rust.stdin_eq_text_0ulp", stdin_eq_text, "SHA-256 identical", bool(stdin_eq_text)),
        _gate_entry("bench_1core.rtfx_median", bench_res.get("rtfx_median"), f">= {args.min_rtfx:.1f}x RT", (bench_res["rtfx_median"] >= args.min_rtfx) if bench_res.get("rtfx_median") is not None else None),
        _gate_entry("bench_1core.ttfa_ms_median", bench_res.get("ttfa_ms_median"), f"<= {args.max_ttfa_ms:.1f} ms", (bench_res["ttfa_ms_median"] <= args.max_ttfa_ms) if bench_res.get("ttfa_ms_median") is not None else None),
    ]

    overall_pass = all(g["status"] == "PASS" for g in gates)
    print_v6_gate_table(gates)

    receipt = {
        "schema": "xsr.hsi/v6",
        "pass": overall_pass,
        "xsr_bin": str(args.xsr_bin),
        "xsr_bin_sha256": _sha256_file(Path(args.xsr_bin)),
        "model_dir": str(args.model),
        "manifest_sha256": _sha256_file(model_dir / "MANIFEST.json"),
        "prec": args.prec,
        "audit_jenny_l0_v5": l0_audit,
        "v6_ridge_12khz": ridge_res,
        "v6_breath_corr": breath_res,
        "v6_speed_15x": speed15x_res,
        "v6_sentinel_transfer": sentinel_res,
        "hvo5_transport": transport_res,
        "two_draw_diversity": two_draw_res,
        "utmos22": {"test_153": utmos_test, "dev_20": utmos_dev, "multi_30": utmos_multi},
        "whisper_v3_turbo_wer_pct": {
            "test_153": wer_test,
            "dev_clean100_cased": wer_clean100,
            "complex_1x": wer_c1x,
            "complex_15x": wer_c15x,
        },
        "semiotic": semiotic_res,
        "xsr_verify": verify_res,
        "parity": {"stdin_eq_text_0ulp": stdin_eq_text, "sha256": sha_text},
        "bench_1core": bench_res,
        "jpc_frozen": jpc_res,
        "gates": gates,
    }
    receipt_path = out_dir / "hsi_v6_receipt.json"
    receipt_path.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(f"[Gate-v6] Wrote fail-closed certification receipt -> {receipt_path}", flush=True)
    return 0 if overall_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
