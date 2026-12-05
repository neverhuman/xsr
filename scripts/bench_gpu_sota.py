#!/usr/bin/env python3
"""Track B NVIDIA CUDA GPU Speech-LLM & Fast-GPU TTS Benchmark Runner.

Runs on dedicated idle GPUs (`xbabe1` RTX 4090, `xbabe2` RTX 3090) on the exact
same 3 standardized prompt suites (`dev_clean100`, `adversarial_panel`,
`latency_sweep_20`), recording:
  - Raw TTFB (ms) with `torch.cuda.synchronize()`
  - Leading Silence (ms to -40 dBFS RMS) -> True Audible TTFA (ms)
  - RTFx (median & pooled)
  - Peak GPU VRAM (MB) & Peak Host RSS (MB)
  - 16 kHz PCM16 WAVs for Neutral Triple-Oracle ASR scoring

Clearly tagged `hardware_class = "nvidia_gpu_<sku>"` so GPU measurements are
NEVER mixed into 1-core CPU Pareto tables or plots.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import platform
import resource
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly

WARMUP_PROMPTS = [
    "Hello, warming up the speech synthesis engine.",
    "The quick brown fox jumps over the lazy dog.",
    "Real time streaming audio latency matters for voice assistants.",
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


class BaseGpuEngine:
    name: str
    streaming: bool
    native_sr: int = 24000
    artifact_mb: float = 0.0
    license_tag: str = "Apache-2.0"
    runtime_desc: str = ""

    def synth_timed(self, text: str) -> tuple[np.ndarray, int, float, float]:
        raise NotImplementedError


class KokoroGpuEngine(BaseGpuEngine):
    """hexgrad/Kokoro-82M PyTorch CUDA."""

    def __init__(self, voice: str = "af_heart"):
        from kokoro import KPipeline

        self.pipe = KPipeline(lang_code="a", device="cuda")
        self.voice = voice
        self.name = "kokoro_82m_gpu"
        self.streaming = False
        self.native_sr = 24000
        self.artifact_mb = 327.0
        self.license_tag = "Apache-2.0"
        self.runtime_desc = "kokoro PyTorch CUDA (82M FP32)"

    def synth_timed(self, text: str) -> tuple[np.ndarray, int, float, float]:
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        ttfb_ms: float | None = None
        chunks: list[np.ndarray] = []
        for _gs, _ps, audio in self.pipe(text, voice=self.voice, speed=1.0):
            torch.cuda.synchronize()
            arr = audio.detach().cpu().numpy() if hasattr(audio, "detach") else np.asarray(audio, dtype=np.float32)
            arr = arr.reshape(-1).astype(np.float32)
            if arr.size > 0:
                if ttfb_ms is None:
                    ttfb_ms = (time.perf_counter() - t0) * 1000.0
                chunks.append(arr)
        torch.cuda.synchronize()
        total_ms = (time.perf_counter() - t0) * 1000.0
        wav = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)
        return wav, self.native_sr, (ttfb_ms if ttfb_ms is not None else total_ms), total_ms


class Qwen3TtsGpuEngine(BaseGpuEngine):
    """Qwen/Qwen3-TTS-12Hz-{0.6B,1.7B}-CustomVoice via qwen_tts PyTorch CUDA bf16."""

    def __init__(self, size: str = "0.6B", speaker: str = "Ryan"):
        from qwen_tts import Qwen3TTSModel

        repo = f"Qwen/Qwen3-TTS-12Hz-{size}-CustomVoice"
        self.model = Qwen3TTSModel.from_pretrained(repo, device_map="cuda:0", dtype=torch.bfloat16)
        self.speaker = speaker
        tag = "06b" if size == "0.6B" else "17b"
        self.name = f"qwen3_tts_{tag}_gpu"
        self.streaming = False  # generate_custom_voice returns full wav
        self.native_sr = 24000
        self.artifact_mb = 1200.0 if size == "0.6B" else 3400.0
        self.license_tag = "Apache-2.0"
        self.runtime_desc = f"qwen-tts CUDA bf16 ({size})"

    def synth_timed(self, text: str) -> tuple[np.ndarray, int, float, float]:
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        wavs, sr = self.model.generate_custom_voice(text=text, language="English", speaker=self.speaker)
        torch.cuda.synchronize()
        total_ms = (time.perf_counter() - t0) * 1000.0
        arr = np.asarray(wavs[0], dtype=np.float32).reshape(-1)
        return arr, int(sr), total_ms, total_ms


class ChatterboxTurboGpuEngine(BaseGpuEngine):
    """ResembleAI/chatterbox-turbo via chatterbox-tts CUDA."""

    def __init__(self):
        try:
            from chatterbox.tts_turbo import ChatterboxTurboTTS

            self.model = ChatterboxTurboTTS.from_pretrained(device="cuda")
            self.name = "chatterbox_turbo_gpu"
            self.artifact_mb = 700.0
            self.runtime_desc = "chatterbox-tts Turbo CUDA"
        except Exception:
            from chatterbox.tts import ChatterboxTTS

            self.model = ChatterboxTTS.from_pretrained(device="cuda")
            self.name = "chatterbox_gpu"
            self.artifact_mb = 1000.0
            self.runtime_desc = "chatterbox-tts CUDA"
        self.streaming = False
        self.native_sr = int(self.model.sr)
        self.license_tag = "MIT"

    def synth_timed(self, text: str) -> tuple[np.ndarray, int, float, float]:
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        wav = self.model.generate(text)
        torch.cuda.synchronize()
        total_ms = (time.perf_counter() - t0) * 1000.0
        arr = wav.detach().cpu().numpy() if hasattr(wav, "detach") else np.asarray(wav, dtype=np.float32)
        arr = arr.reshape(-1).astype(np.float32)
        return arr, self.native_sr, total_ms, total_ms


class SopranoGpuEngine(BaseGpuEngine):
    """ekwek/Soprano-1.1-80M via soprano-tts CUDA streaming."""

    def __init__(self):
        from soprano import SopranoTTS

        self.model = SopranoTTS(backend="transformers", device="cuda")
        self.name = "soprano_1_1_gpu"
        self.streaming = True
        self.native_sr = 32000
        self.artifact_mb = 320.0
        self.license_tag = "Apache-2.0"
        self.runtime_desc = "soprano-tts CUDA streaming (80M)"

    def synth_timed(self, text: str) -> tuple[np.ndarray, int, float, float]:
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        ttfb_ms: float | None = None
        chunks: list[np.ndarray] = []
        if hasattr(self.model, "infer_stream"):
            for ch in self.model.infer_stream(text, chunk_size=1):
                torch.cuda.synchronize()
                arr = ch.detach().cpu().numpy() if hasattr(ch, "detach") else np.asarray(ch, dtype=np.float32)
                arr = arr.reshape(-1).astype(np.float32)
                if arr.size > 0:
                    if ttfb_ms is None:
                        ttfb_ms = (time.perf_counter() - t0) * 1000.0
                    chunks.append(arr)
            torch.cuda.synchronize()
            total_ms = (time.perf_counter() - t0) * 1000.0
            wav = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)
            return wav, self.native_sr, (ttfb_ms if ttfb_ms is not None else total_ms), total_ms
        out = self.model.infer(text)
        torch.cuda.synchronize()
        total_ms = (time.perf_counter() - t0) * 1000.0
        arr = out.detach().cpu().numpy() if hasattr(out, "detach") else np.asarray(out, dtype=np.float32)
        return arr.reshape(-1).astype(np.float32), self.native_sr, total_ms, total_ms


def build_engine(name: str) -> BaseGpuEngine:
    if name == "kokoro_82m_gpu":
        return KokoroGpuEngine()
    if name == "qwen3_tts_06b_gpu":
        return Qwen3TtsGpuEngine("0.6B")
    if name == "qwen3_tts_17b_gpu":
        return Qwen3TtsGpuEngine("1.7B")
    if name == "chatterbox_turbo_gpu":
        return ChatterboxTurboGpuEngine()
    if name == "soprano_1_1_gpu":
        return SopranoGpuEngine()
    raise ValueError(f"Unknown GPU engine: {name}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", required=True)
    ap.add_argument("--suite", required=True)
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--wav-dir", required=True)
    ap.add_argument("--out-jsonl", required=True)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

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

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    torch.cuda.reset_peak_memory_stats()
    t_load0 = time.perf_counter()
    engine = build_engine(args.engine)
    load_ms = (time.perf_counter() - t_load0) * 1000.0

    for wp in WARMUP_PROMPTS:
        try:
            engine.synth_timed(wp)
        except Exception as e:
            print(f"[gpu warmup warn] {engine.name}: {e}", file=sys.stderr)

    gc.collect()
    torch.cuda.synchronize()
    wav_dir = Path(args.wav_dir)
    wav_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl = Path(args.out_jsonl)
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)

    records: list[dict[str, Any]] = []
    with out_jsonl.open("w", encoding="utf-8") as fout:
        meta = {
            "record_type": "meta",
            "engine": engine.name,
            "suite": args.suite,
            "streaming": engine.streaming,
            "hardware_class": f"nvidia_gpu_{gpu_name.lower().replace(' ', '_')}",
            "native_sr": engine.native_sr,
            "artifact_mb": engine.artifact_mb,
            "license": engine.license_tag,
            "runtime": engine.runtime_desc,
            "model_load_ms": round(load_ms, 2),
            "n_prompts": len(prompts),
            "host": {"os": platform.system(), "arch": platform.machine(), "gpu_name": gpu_name},
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        fout.write(json.dumps(meta) + "\n")

        for i, item in enumerate(prompts):
            uid = item["uid"]
            txt = item["text"]
            wav_path = wav_dir / f"{uid}.wav"
            try:
                wav, sr, ttfb_ms, total_ms = engine.synth_timed(txt)
                sig = analyze_audio(wav, sr)
                save_wav_16k(wav_path, wav, sr)
                true_ttfa_ms = round(ttfb_ms + sig["lead_silence_ms"], 2)
                rtfx = round(sig["audio_dur_s"] / (total_ms / 1000.0), 3) if total_ms > 0 else 0.0
                rec = {
                    "record_type": "utt",
                    "engine": engine.name,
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
                    "engine": engine.name,
                    "suite": args.suite,
                    "uid": uid,
                    "category": item["category"],
                    "text": txt,
                    "wav_path": str(wav_path),
                    "error": f"{type(e).__name__}: {e}",
                }
            records.append(rec)
            fout.write(json.dumps(rec) + "\n")
            if (i + 1) % 25 == 0 or (i + 1) == len(prompts):
                ok = [r for r in records if not r.get("error")]
                med_ttfa = float(np.median([r["true_ttfa_ms"] for r in ok])) if ok else 0.0
                med_rtfx = float(np.median([r["rtfx"] for r in ok])) if ok else 0.0
                print(
                    f"[{engine.name} | {gpu_name} | {args.suite}] {i+1}/{len(prompts)} ok={len(ok)} "
                    f"med_true_ttfa={med_ttfa:.1f}ms med_rtfx={med_rtfx:.1f}x",
                    flush=True,
                )

        ok = [r for r in records if not r.get("error")]
        ttfb = [r["ttfb_ms"] for r in ok]
        lead = [r["lead_silence_ms"] for r in ok]
        ttfa = [r["true_ttfa_ms"] for r in ok]
        rtfx = [r["rtfx"] for r in ok]
        tot_aud = sum(r["audio_dur_s"] for r in ok)
        tot_gen_s = sum(r["total_gen_ms"] for r in ok) / 1000.0
        peak_rss = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1)
        peak_vram = round(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0), 1)
        summary = {
            "record_type": "summary",
            "engine": engine.name,
            "suite": args.suite,
            "gpu_name": gpu_name,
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
            "peak_vram_mb": peak_vram,
            "artifact_mb": engine.artifact_mb,
        }
        fout.write(json.dumps(summary) + "\n")
        print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
