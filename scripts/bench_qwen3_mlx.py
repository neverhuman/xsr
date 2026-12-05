#!/usr/bin/env python3
"""Track B Apple Silicon Metal GPU Anchor: Qwen3-TTS 0.6B via mlx-audio.

Runs in the separate `/tmp/xsr-bench/mlx-venv` environment on Apple Silicon GPU
(clearly tagged `hardware_class = "apple_silicon_gpu_mlx"`, never mixed into
1-core CPU plots or tables) using the exact same prompt suites and telemetry
schema as `bench_tts_competitors.py`.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import platform
import resource
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

WARMUP_PROMPTS = [
    "Hello, warming up the speech synthesis engine.",
    "The quick brown fox jumps over the lazy dog.",
]


def leading_silence_ms(audio: np.ndarray, sr: int, threshold_dbfs: float = -40.0) -> float:
    if audio.size == 0 or sr <= 0:
        return 0.0
    frame = max(1, int(round(sr * 0.010)))
    hop = max(1, frame // 2)
    thresh_lin = 10.0 ** (threshold_dbfs / 20.0)
    x = np.asarray(audio, dtype=np.float32)
    n = x.size
    for start in range(0, max(1, n - frame + 1), hop):
        seg = x[start : start + frame]
        rms = float(np.sqrt(np.mean(seg * seg))) if seg.size else 0.0
        if rms >= thresh_lin:
            return (start / sr) * 1000.0
    return (n / sr) * 1000.0


def analyze_audio(audio: np.ndarray, sr: int) -> dict[str, Any]:
    x = np.asarray(audio, dtype=np.float32).reshape(-1)
    if x.size == 0:
        return {
            "audio_dur_s": 0.0,
            "rms_dbfs": -120.0,
            "peak_amp": 0.0,
            "clipping_pct": 0.0,
            "dead_silence": True,
            "lead_silence_ms": 0.0,
        }
    dur_s = x.size / float(sr)
    rms = float(np.sqrt(np.mean(x * x)))
    rms_dbfs = 20.0 * math.log10(max(rms, 1e-9))
    peak = float(np.max(np.abs(x)))
    clip_pct = float(np.mean(np.abs(x) >= 0.999) * 100.0)
    lead_ms = leading_silence_ms(x, sr, threshold_dbfs=-40.0)
    dead = bool(dur_s < 0.05 or rms_dbfs < -45.0)
    return {
        "audio_dur_s": round(dur_s, 4),
        "rms_dbfs": round(rms_dbfs, 2),
        "peak_amp": round(peak, 4),
        "clipping_pct": round(clip_pct, 4),
        "dead_silence": dead,
        "lead_silence_ms": round(lead_ms, 2),
    }


def save_wav_16k(path: Path, audio: np.ndarray, sr: int) -> None:
    x = np.asarray(audio, dtype=np.float32).reshape(-1)
    if x.size == 0:
        x = np.zeros(1600, dtype=np.float32)
        sr = 16000
    if sr != 16000:
        g = math.gcd(sr, 16000)
        x = resample_poly(x, 16000 // g, sr // g).astype(np.float32)
    x = np.clip(x, -1.0, 1.0)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), x, 16000, subtype="PCM_16")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-id", default="mlx-community/Qwen3-TTS-12Hz-0.6B-CustomVoice-8bit")
    ap.add_argument("--voice", default="Ryan")
    ap.add_argument("--suite", required=True)
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--wav-dir", required=True)
    ap.add_argument("--out-jsonl", required=True)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    from mlx_audio.tts.utils import load_model

    prompts_raw = json.loads(Path(args.prompts).read_text())
    prompts = [
        {
            "uid": str(r.get("uid") or r.get("id") or f"utt_{i:04d}"),
            "text": str(r["text"]),
            "category": str(r.get("category", "default")),
        }
        for i, r in enumerate(prompts_raw)
    ]
    if args.limit:
        prompts = prompts[: args.limit]

    t_load0 = time.perf_counter()
    model = load_model(args.model_id)
    load_ms = (time.perf_counter() - t_load0) * 1000.0
    sr = int(getattr(model, "sample_rate", 24000))

    def _synth(txt: str) -> tuple[np.ndarray, int, float, float]:
        t0 = time.perf_counter()
        ttfb_ms: float | None = None
        chunks: list[np.ndarray] = []
        sr_out = sr
        for res in model.generate(text=txt, voice=args.voice, stream=True, streaming_interval=0.3):
            arr = np.asarray(res.audio, dtype=np.float32).reshape(-1)
            sr_out = int(getattr(res, "sample_rate", sr_out))
            if arr.size > 0:
                if ttfb_ms is None:
                    ttfb_ms = (time.perf_counter() - t0) * 1000.0
                chunks.append(arr)
        total_ms = (time.perf_counter() - t0) * 1000.0
        wav = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)
        return wav, sr_out, (ttfb_ms if ttfb_ms is not None else total_ms), total_ms

    for wp in WARMUP_PROMPTS:
        try:
            _synth(wp)
        except Exception as e:
            print(f"[mlx warmup warn] {e}", file=sys.stderr)

    gc.collect()
    wav_dir = Path(args.wav_dir)
    wav_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl = Path(args.out_jsonl)
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    cpu_model = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()

    records: list[dict[str, Any]] = []
    with out_jsonl.open("w", encoding="utf-8") as fout:
        meta = {
            "record_type": "meta",
            "engine": "qwen3_tts_06b_mlx",
            "suite": args.suite,
            "streaming": True,
            "hardware_class": "apple_silicon_gpu_mlx",
            "native_sr": sr,
            "artifact_mb": 720.0,
            "license": "Apache-2.0",
            "runtime": f"mlx-audio ({args.model_id}, Metal GPU)",
            "model_load_ms": round(load_ms, 2),
            "n_prompts": len(prompts),
            "host": {"os": "Darwin", "arch": platform.machine(), "cpu_model": cpu_model, "device": "Metal GPU"},
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        fout.write(json.dumps(meta) + "\n")

        for i, item in enumerate(prompts):
            uid = item["uid"]
            txt = item["text"]
            wav_path = wav_dir / f"{uid}.wav"
            try:
                wav, sr_out, ttfb_ms, total_ms = _synth(txt)
                sig = analyze_audio(wav, sr_out)
                save_wav_16k(wav_path, wav, sr_out)
                true_ttfa_ms = round(ttfb_ms + sig["lead_silence_ms"], 2)
                rtfx = round(sig["audio_dur_s"] / (total_ms / 1000.0), 3) if total_ms > 0 else 0.0
                rec = {
                    "record_type": "utt",
                    "engine": "qwen3_tts_06b_mlx",
                    "suite": args.suite,
                    "uid": uid,
                    "category": item["category"],
                    "text": txt,
                    "wav_path": str(wav_path),
                    "ttfb_ms": round(ttfb_ms, 2),
                    "lead_silence_ms": sig["lead_silence_ms"],
                    "true_ttfa_ms": true_ttfa_ms,
                    "total_gen_ms": round(total_ms, 2),
                    "audio_dur_s": sig["audio_dur_s"],
                    "rtfx": rtfx,
                    "rms_dbfs": sig["rms_dbfs"],
                    "peak_amp": sig["peak_amp"],
                    "clipping_pct": sig["clipping_pct"],
                    "dead_silence": sig["dead_silence"],
                    "error": None,
                }
            except Exception as e:
                rec = {
                    "record_type": "utt",
                    "engine": "qwen3_tts_06b_mlx",
                    "suite": args.suite,
                    "uid": uid,
                    "category": item["category"],
                    "text": txt,
                    "wav_path": str(wav_path),
                    "error": f"{type(e).__name__}: {e}",
                }
            records.append(rec)
            fout.write(json.dumps(rec) + "\n")
            if (i + 1) % 10 == 0 or (i + 1) == len(prompts):
                ok = [r for r in records if not r.get("error")]
                med_ttfa = float(np.median([r["true_ttfa_ms"] for r in ok])) if ok else 0.0
                med_rtfx = float(np.median([r["rtfx"] for r in ok])) if ok else 0.0
                print(
                    f"[qwen3_tts_06b_mlx | {args.suite}] {i+1}/{len(prompts)} ok={len(ok)} "
                    f"med_true_ttfa={med_ttfa:.1f}ms med_rtfx={med_rtfx:.2f}x",
                    flush=True,
                )

        ok = [r for r in records if not r.get("error")]
        ttfb = [r["ttfb_ms"] for r in ok]
        lead = [r["lead_silence_ms"] for r in ok]
        ttfa = [r["true_ttfa_ms"] for r in ok]
        rtfx = [r["rtfx"] for r in ok]
        tot_aud = sum(r["audio_dur_s"] for r in ok)
        tot_gen_s = sum(r["total_gen_ms"] for r in ok) / 1000.0
        peak_rss = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)
        summary = {
            "record_type": "summary",
            "engine": "qwen3_tts_06b_mlx",
            "suite": args.suite,
            "n_total": len(records),
            "n_ok": len(ok),
            "n_err": len(records) - len(ok),
            "ttfb_p50_ms": round(float(np.percentile(ttfb, 50)), 2) if ok else None,
            "ttfb_p95_ms": round(float(np.percentile(ttfb, 95)), 2) if ok else None,
            "lead_silence_p50_ms": round(float(np.percentile(lead, 50)), 2) if ok else None,
            "true_ttfa_p50_ms": round(float(np.percentile(ttfa, 50)), 2) if ok else None,
            "true_ttfa_p95_ms": round(float(np.percentile(ttfa, 95)), 2) if ok else None,
            "true_ttfa_p99_ms": round(float(np.percentile(ttfa, 99)), 2) if ok else None,
            "rtfx_median": round(float(np.median(rtfx)), 2) if ok else None,
            "rtfx_pooled": round(tot_aud / tot_gen_s, 2) if tot_gen_s > 0 else None,
            "total_audio_s": round(tot_aud, 2),
            "total_gen_s": round(tot_gen_s, 2),
            "dead_silence_pct": round(100.0 * sum(1 for r in ok if r["dead_silence"]) / max(1, len(ok)), 2),
            "clipping_utts_pct": round(100.0 * sum(1 for r in ok if r["clipping_pct"] > 0.1) / max(1, len(ok)), 2),
            "peak_rss_mb": peak_rss,
            "artifact_mb": 720.0,
        }
        fout.write(json.dumps(summary) + "\n")
        print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
