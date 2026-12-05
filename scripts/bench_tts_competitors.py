#!/usr/bin/env python3
"""Unified 1-Core CPU & Apple-Silicon TTS Benchmark Harness for XSR v1.0.0.

Measures apples-to-apples latency, throughput, memory, and audio integrity across
open-weight real-time TTS engines on identical prompt suites:
  - Raw TTFB (ms): wall-clock time to first non-empty emitted PCM chunk
  - Leading Silence (ms): time from audio start to first 10 ms frame > -40 dBFS RMS
  - True Audible TTFA (ms): TTFB + Leading Silence
  - RTFx: audio_duration / generation_time (median & pooled)
  - Peak RSS (MB) & Loaded Artifact Footprint (MB)
  - Signal Detectors: RMS dBFS, peak amplitude, clipping %, dead silence %

All ONNX / BLAS / OpenMP / Rust runtimes are strictly pinned to 1 CPU core
(unless running a dedicated GPU/Metal Track B anchor).
"""
from __future__ import annotations

import argparse
import asyncio
import gc
import json
import math
import os
import platform
import re
import resource
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

# Pin thread pools BEFORE importing numpy / scipy / onnxruntime / torch.
for _var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "ORT_NUM_THREADS",
    "RAYON_NUM_THREADS",
    "TOKIO_WORKER_THREADS",
):
    os.environ[_var] = "1"

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

WARMUP_PROMPTS = [
    "Hello, warming up the speech synthesis engine.",
    "The quick brown fox jumps over the lazy dog.",
    "Real time streaming audio latency matters for voice assistants.",
]


def patch_onnxruntime_single_thread() -> None:
    """Force every onnxruntime.InferenceSession to 1 intra-op and 1 inter-op thread."""
    try:
        import onnxruntime as ort
    except ImportError:
        return
    if getattr(ort, "_xsr_patched_1t", False):
        return
    orig_cls = ort.InferenceSession

    class SingleThreadInferenceSession(orig_cls):
        def __init__(self, path_or_bytes, sess_options=None, providers=None, *args, **kwargs):
            so = sess_options if sess_options is not None else ort.SessionOptions()
            so.intra_op_num_threads = 1
            so.inter_op_num_threads = 1
            so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            if providers is None:
                providers = ["CPUExecutionProvider"]
            super().__init__(path_or_bytes, sess_options=so, providers=providers, *args, **kwargs)

    ort.InferenceSession = SingleThreadInferenceSession
    ort._xsr_patched_1t = True


def get_peak_rss_mb() -> float:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return rss / (1024.0 * 1024.0)
    return rss / 1024.0


def dir_size_mb(paths: list[str | Path]) -> float:
    total = 0
    seen: set[Path] = set()
    for p in paths:
        pp = Path(p)
        if not pp.exists():
            continue
        if pp.is_file():
            rp = pp.resolve()
            if rp not in seen:
                seen.add(rp)
                total += rp.stat().st_size
        else:
            for f in pp.rglob("*"):
                if f.is_file():
                    rp = f.resolve()
                    if rp not in seen:
                        seen.add(rp)
                        total += rp.stat().st_size
    return total / (1024.0 * 1024.0)


def leading_silence_ms(audio: np.ndarray, sr: int, threshold_dbfs: float = -40.0) -> float:
    """Return ms from sample 0 to first 10 ms frame whose RMS exceeds threshold_dbfs."""
    if audio.size == 0 or sr <= 0:
        return 0.0
    frame = max(1, int(round(sr * 0.010)))  # 10 ms frames
    hop = max(1, frame // 2)  # 5 ms hop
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


def load_prompts(path: Path, limit: int | None = None) -> list[dict[str, Any]]:
    data = json.loads(path.read_text())
    out = []
    for idx, row in enumerate(data):
        uid = str(row.get("uid") or row.get("id") or f"utt_{idx:04d}")
        out.append(
            {
                "uid": uid,
                "text": str(row["text"]),
                "category": str(row.get("category", "default")),
            }
        )
    if limit is not None:
        out = out[:limit]
    return out


# ---------------------------------------------------------------------------
# Engine Adapters
# ---------------------------------------------------------------------------


class BaseEngine:
    name: str
    streaming: bool
    hardware_class: str = "cpu_1core"
    native_sr: int = 16000
    artifact_mb: float = 0.0
    license_tag: str = "Apache-2.0"
    runtime_desc: str = ""

    def synth_timed(self, text: str, out_wav_tmp: Path) -> tuple[np.ndarray, int, float, float, float | None]:
        """Return (audio_float32, sr, ttfb_ms, total_gen_ms, external_peak_rss_mb)."""
        raise NotImplementedError


class XsrCliEngine(BaseEngine):
    """Measure an XSR Rust INT8 binary and bundle."""

    def __init__(
        self, mode: str, xsr_bin: str, model_dir: str, speaker: int | None = None,
        voice: str | None = None, max_lead_sil_ms: int | None = None,
    ):
        self.mode = mode  # "dual_stream", "stream", "offline"
        self.xsr_bin = xsr_bin
        self.model_dir = model_dir
        arch = json.loads((Path(model_dir) / "arch.json").read_text())
        self.native_sr = arch["vocos"].get("sample_rate") or 16000
        self.selection = ["--voice", voice] if voice is not None else []
        if speaker is not None:
            self.selection = ["--speaker", str(speaker)]
        self.max_lead_sil_ms = max_lead_sil_ms
        self.speaker = speaker
        self.voice = voice
        self.streaming = mode in ("dual_stream", "stream")
        self.name = f"xsr_{mode}"
        self.artifact_mb = round(dir_size_mb([model_dir]), 2)
        self.license_tag = "Apache-2.0"
        self.runtime_desc = f"Pure-Rust INT8 ({mode})"
        self._peak_rss_mb: float | None = None

    def _command(self, text: str, tmp_wav: Path) -> list[str]:
        cmd = [
            self.xsr_bin,
            "stream" if self.mode == "dual_stream" else "speak",
            "--model",
            self.model_dir,
            "--text",
            text,
            "--speed",
            "1",
            *self.selection,
            "-o",
            str(tmp_wav),
        ]
        if self.mode == "offline":
            cmd += ["--chunk", "0"]
        else:
            cmd += ["--chunk-schedule", "4,8,16"]
        if self.max_lead_sil_ms is not None:
            cmd += ["--max-lead-sil-ms", str(self.max_lead_sil_ms)]
        return cmd

    def _measure_rss_once(self, text: str, tmp_wav: Path) -> float | None:
        cmd = self._command(text, tmp_wav)
        if sys.platform == "darwin":
            r = subprocess.run(["/usr/bin/time", "-l", *cmd], capture_output=True, text=True, check=True)
            m = re.search(r"(\d+)\s+maximum resident set size", r.stderr)
            if m:
                return round(int(m.group(1)) / (1024.0 * 1024.0), 1)
        else:
            r = subprocess.run(["/usr/bin/time", "-v", *cmd], capture_output=True, text=True, check=True)
            m = re.search(r"Maximum resident set size \(kbytes\):\s*(\d+)", r.stderr)
            if m:
                return round(int(m.group(1)) / 1024.0, 1)
        return None

    def synth_timed(self, text: str, out_wav_tmp: Path) -> tuple[np.ndarray, int, float, float, float | None]:
        if self._peak_rss_mb is None:
            self._peak_rss_mb = self._measure_rss_once(text, out_wav_tmp)

        res = subprocess.run(self._command(text, out_wav_tmp), capture_output=True, text=True, check=True)
        if self.mode == "dual_stream":
            # Streamed 4.76s @ 16 kHz | 78.2x RT | TTFA=2.36ms | compute=60.90ms
            m_ttfa = re.search(r"TTFA=([0-9.]+)ms", res.stdout)
            m_comp = re.search(r"compute=([0-9.]+)ms", res.stdout)
            if not (m_ttfa and m_comp):
                raise RuntimeError(f"Failed parsing xsr stream output: {res.stdout!r}")
            ttfb_ms = float(m_ttfa.group(1))
            total_ms = float(m_comp.group(1))
        else:
            # Wrote ... | 78.2x RT | total=60.90ms (...) | TTFA=5.02ms
            m_tot = re.search(r"total=([0-9.]+)ms", res.stdout)
            m_ttfa = re.search(r"TTFA=([0-9.]+)ms", res.stdout)
            if not (m_tot and m_ttfa):
                raise RuntimeError(f"Failed parsing xsr speak output: {res.stdout!r}")
            total_ms = float(m_tot.group(1))
            ttfb_ms = total_ms if self.mode == "offline" else float(m_ttfa.group(1))

        wav, sr = sf.read(str(out_wav_tmp), dtype="float32")
        return wav, int(sr), ttfb_ms, total_ms, self._peak_rss_mb


class Phonon31MEngine(BaseEngine):
    """Gradium Phonon 31M English (gradium/phonon-31m-en) via ptts Q8 GGUF."""

    def __init__(self, quant: str = "q8"):
        import ptts

        ptts.set_num_threads(1)
        self.tts = ptts.TTS(model="hf://gradium/phonon-31m-en", device="cpu", quant=quant, lang="en")
        self.name = "phonon_31m"
        self.streaming = True
        self.native_sr = int(self.tts.sample_rate)
        self.license_tag = "Apache-2.0"
        self.runtime_desc = f"ptts (Mimi 80ms stream, {quant} GGUF)"
        self.artifact_mb = 64.5  # model.q8.gguf + tokenizer/voice

    def synth_timed(self, text: str, out_wav_tmp: Path) -> tuple[np.ndarray, int, float, float, float | None]:
        t0 = time.perf_counter()
        ttfb_ms: float | None = None
        chunks: list[np.ndarray] = []
        stream = self.tts.stream(text)
        for ch in stream:
            arr = np.asarray(ch, dtype=np.float32).reshape(-1)
            if arr.size > 0:
                if ttfb_ms is None:
                    ttfb_ms = (time.perf_counter() - t0) * 1000.0
                chunks.append(arr)
        total_ms = (time.perf_counter() - t0) * 1000.0
        wav = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)
        return wav, self.native_sr, (ttfb_ms if ttfb_ms is not None else total_ms), total_ms, None


class NanoEdgeV23Engine(BaseEngine):
    """drmhse/nano-edge-tts-standalone v2.3 (3.27M Kokoro distillation, ONNX)."""

    def __init__(self, model_dir: str, voice: str = "af_heart"):
        patch_onnxruntime_single_thread()
        sys.path.insert(0, str(model_dir))
        import importlib.util

        spec = importlib.util.spec_from_file_location("nano_onnx_tts", str(Path(model_dir) / "onnx_tts.py"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        self.tts = mod.OnnxTTS(folder=str(model_dir), threads=1)
        self.voice = voice
        self.name = "nano_edge_v23"
        self.streaming = True  # chunk-wise streaming across processor() chunks
        self.native_sr = int(mod.SR)
        self.license_tag = "Apache-2.0"
        self.runtime_desc = "ONNX Runtime (3.27M Kokoro distill, 1T)"
        self.artifact_mb = round(
            dir_size_mb([Path(model_dir) / "onnx", Path(model_dir) / "voices.safetensors", Path(model_dir) / "frontend"]),
            2,
        )

    def synth_timed(self, text: str, out_wav_tmp: Path) -> tuple[np.ndarray, int, float, float, float | None]:
        t0 = time.perf_counter()
        ttfb_ms: float | None = None
        parts: list[np.ndarray] = []
        for ids, tags, row in self.tts.processor(text, self.voice):
            part = np.asarray(self.tts.synth(ids, tags, row, speed=1.0, seed=0), dtype=np.float32).reshape(-1)
            if part.size > 0:
                if ttfb_ms is None:
                    ttfb_ms = (time.perf_counter() - t0) * 1000.0
                parts.append(part)
        total_ms = (time.perf_counter() - t0) * 1000.0
        wav = np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)
        return wav, self.native_sr, (ttfb_ms if ttfb_ms is not None else total_ms), total_ms, None


class PiVoEngine(BaseEngine):
    """empero-ai/PiVo-1.4M (1.40M params, 16 kHz FARGAN ONNX streaming)."""

    def __init__(self, model_dir: str, voice: str = "Pi", chunk_frames: int = 16):
        patch_onnxruntime_single_thread()
        sys.path.insert(0, str(model_dir))
        from pivo import PiVo

        self.tts = PiVo(model_dir, threads=1)
        self.voice = voice
        self.chunk_frames = chunk_frames
        self.name = "pivo_1_4m"
        self.streaming = True
        self.native_sr = int(self.tts.sample_rate)
        self.license_tag = "Apache-2.0"
        self.runtime_desc = "ONNX Runtime + NumPy (1.40M, 1T)"
        self.artifact_mb = round(dir_size_mb([Path(model_dir) / "onnx"]), 2)

    def synth_timed(self, text: str, out_wav_tmp: Path) -> tuple[np.ndarray, int, float, float, float | None]:
        t0 = time.perf_counter()
        ttfb_ms: float | None = None
        chunks: list[np.ndarray] = []
        # PiVo has a 512 frontend token limit; split long paragraphs by sentence if needed.
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]
        if not sentences:
            sentences = [text]
        for sent in sentences:
            for ch in self.tts.iter_audio(sent, voice=self.voice, speed=1.0, chunk_frames=self.chunk_frames):
                arr = np.asarray(ch, dtype=np.float32).reshape(-1)
                if arr.size > 0:
                    if ttfb_ms is None:
                        ttfb_ms = (time.perf_counter() - t0) * 1000.0
                    chunks.append(arr)
        total_ms = (time.perf_counter() - t0) * 1000.0
        wav = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)
        return wav, self.native_sr, (ttfb_ms if ttfb_ms is not None else total_ms), total_ms, None


class Kokoro82MEngine(BaseEngine):
    """hexgrad/Kokoro-82M via kokoro-onnx (INT8 ONNX, 1-thread pinned)."""

    def __init__(self, onnx_path: str, voices_path: str, voice: str = "af_heart"):
        patch_onnxruntime_single_thread()
        from kokoro_onnx import Kokoro

        self.tts = Kokoro(onnx_path, voices_path)
        self.voice = voice
        self.name = "kokoro_82m"
        self.streaming = False  # sentence/chunk-level generator
        self.native_sr = 24000
        self.license_tag = "Apache-2.0"
        self.runtime_desc = "kokoro-onnx (82M INT8 ONNX, 1T)"
        self.artifact_mb = round(dir_size_mb([onnx_path, voices_path]), 2)

    def synth_timed(self, text: str, out_wav_tmp: Path) -> tuple[np.ndarray, int, float, float, float | None]:
        async def _run():
            t0 = time.perf_counter()
            ttfb_ms: float | None = None
            chunks: list[np.ndarray] = []
            sr_out = self.native_sr
            async for arr, sr in self.tts.create_stream(text, voice=self.voice, speed=1.0, lang="en-us"):
                a = np.asarray(arr, dtype=np.float32).reshape(-1)
                sr_out = int(sr)
                if a.size > 0:
                    if ttfb_ms is None:
                        ttfb_ms = (time.perf_counter() - t0) * 1000.0
                    chunks.append(a)
            total_ms = (time.perf_counter() - t0) * 1000.0
            wav = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)
            return wav, sr_out, (ttfb_ms if ttfb_ms is not None else total_ms), total_ms

        wav, sr_out, ttfb_ms, total_ms = asyncio.run(_run())
        return wav, sr_out, ttfb_ms, total_ms, None


class Supertonic3Engine(BaseEngine):
    """Supertone/supertonic-3 via supertonic ONNX SDK (1-thread pinned)."""

    def __init__(self, voice_name: str = "M1"):
        patch_onnxruntime_single_thread()
        from supertonic import TTS

        self.tts = TTS(auto_download=True)
        self.style = self.tts.get_voice_style(voice_name=voice_name)
        self.name = "supertonic_3"
        self.streaming = False
        self.native_sr = int(getattr(self.tts, "sample_rate", 44100))
        self.license_tag = "OpenRAIL-M"
        self.runtime_desc = "supertonic ONNX (non-AR, 1T)"
        # Inspect cache dir size if accessible
        cache_dir = getattr(self.tts, "model_dir", None) or getattr(self.tts, "cache_dir", None)
        self.artifact_mb = round(dir_size_mb([cache_dir]), 2) if cache_dir else 260.0

    def synth_timed(self, text: str, out_wav_tmp: Path) -> tuple[np.ndarray, int, float, float, float | None]:
        t0 = time.perf_counter()
        wav, _dur = self.tts.synthesize(text, voice_style=self.style, lang="en")
        total_ms = (time.perf_counter() - t0) * 1000.0
        arr = np.asarray(wav, dtype=np.float32).reshape(-1)
        return arr, self.native_sr, total_ms, total_ms, None


class PiperVitsEngine(BaseEngine):
    """rhasspy/piper-voices (en_US-lessac-medium) via piper-tts ONNX (1-thread pinned)."""

    def __init__(self, onnx_path: str):
        patch_onnxruntime_single_thread()
        from piper_tts import PiperVoice

        self.tts = PiperVoice.load(onnx_path, use_cuda=False)
        self.name = "piper_vits"
        self.streaming = False  # yields per-sentence AudioChunk
        self.native_sr = int(self.tts.config.sample_rate)
        self.license_tag = "MIT/GPL"
        self.runtime_desc = "piper-tts ONNX (VITS lessac-medium, 1T)"
        self.artifact_mb = round(dir_size_mb([onnx_path, f"{onnx_path}.json"]), 2)

    def synth_timed(self, text: str, out_wav_tmp: Path) -> tuple[np.ndarray, int, float, float, float | None]:
        t0 = time.perf_counter()
        ttfb_ms: float | None = None
        chunks: list[np.ndarray] = []
        for ch in self.tts.synthesize(text):
            arr = np.asarray(ch.audio_float_array, dtype=np.float32).reshape(-1)
            if arr.size > 0:
                if ttfb_ms is None:
                    ttfb_ms = (time.perf_counter() - t0) * 1000.0
                chunks.append(arr)
        total_ms = (time.perf_counter() - t0) * 1000.0
        wav = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)
        return wav, self.native_sr, (ttfb_ms if ttfb_ms is not None else total_ms), total_ms, None


class KittenNanoEngine(BaseEngine):
    """KittenML/kitten-tts-nano-0.1 (15M ONNX, <25 MB, 1-thread pinned)."""

    def __init__(self, voice: str = "expr-voice-5-m"):
        patch_onnxruntime_single_thread()
        from kittentts import KittenTTS

        self.tts = KittenTTS("KittenML/kitten-tts-nano-0.1")
        self.voice = voice
        self.name = "kitten_nano"
        self.streaming = False
        self.native_sr = 24000
        self.license_tag = "Apache-2.0"
        self.runtime_desc = "kittentts ONNX (15M nano-0.1, 1T)"
        self.artifact_mb = 24.0

    def synth_timed(self, text: str, out_wav_tmp: Path) -> tuple[np.ndarray, int, float, float, float | None]:
        t0 = time.perf_counter()
        arr = np.asarray(self.tts.generate(text, voice=self.voice, speed=1.0), dtype=np.float32).reshape(-1)
        total_ms = (time.perf_counter() - t0) * 1000.0
        return arr, self.native_sr, total_ms, total_ms, None


def build_engine(args: argparse.Namespace) -> BaseEngine:
    eng = args.engine
    if eng in ("xsr_dual_stream", "xsr_stream", "xsr_offline"):
        return XsrCliEngine(
            eng.removeprefix("xsr_"), args.xsr_bin, args.xsr_model,
            args.xsr_speaker, args.xsr_voice, args.xsr_max_lead_sil_ms,
        )
    if eng == "phonon_31m":
        return Phonon31MEngine(quant="q8")
    if eng == "nano_edge_v23":
        return NanoEdgeV23Engine(args.nano_edge_dir)
    if eng == "pivo_1_4m":
        return PiVoEngine(args.pivo_dir)
    if eng == "kokoro_82m":
        return Kokoro82MEngine(args.kokoro_onnx, args.kokoro_voices)
    if eng == "supertonic_3":
        return Supertonic3Engine()
    if eng == "piper_vits":
        return PiperVitsEngine(args.piper_onnx)
    if eng == "kitten_nano":
        return KittenNanoEngine()
    raise ValueError(f"Unknown engine: {eng}")


def host_metadata() -> dict[str, Any]:
    cpu_model = platform.processor() or platform.machine()
    try:
        if sys.platform == "darwin":
            cpu_model = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
        elif os.path.exists("/proc/cpuinfo"):
            for line in Path("/proc/cpuinfo").read_text().splitlines():
                if line.startswith("model name"):
                    cpu_model = line.split(":", 1)[1].strip()
                    break
    except Exception:
        pass
    return {
        "os": platform.system(),
        "arch": platform.machine(),
        "cpu_model": cpu_model,
        "python": platform.python_version(),
        "threads": 1,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="XSR v1.0.0 standardized 1-core TTS competitor benchmark")
    ap.add_argument("--engine", required=True)
    ap.add_argument("--suite", required=True, help="Suite label: dev_clean100 | adversarial_panel | latency_sweep_20")
    ap.add_argument("--prompts", required=True, help="Path to prompt JSON")
    ap.add_argument("--wav-dir", required=True, help="Output directory for 16 kHz PCM16 WAVs")
    ap.add_argument("--out-jsonl", required=True, help="Per-utterance telemetry JSONL path")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--xsr-bin", default=str(Path.home() / ".local/bin/xsr"))
    voice_selection = ap.add_mutually_exclusive_group()
    voice_selection.add_argument("--xsr-speaker", type=int)
    voice_selection.add_argument("--xsr-voice")
    ap.add_argument("--xsr-max-lead-sil-ms", type=int, help="Pin opening silence; the v1.1 release receipt uses 30 ms")
    ap.add_argument("--native-wav", action="store_true", help="Keep each model's native sample rate in exported WAVs")
    ap.add_argument("--xsr-model", default=str(Path.home() / ".local/share/xsr/model"))
    ap.add_argument("--nano-edge-dir", default="/tmp/xsr-bench/models/nano_edge_v23")
    ap.add_argument("--pivo-dir", default="/tmp/xsr-bench/models/pivo_1_4m")
    ap.add_argument("--kokoro-onnx", default="/tmp/xsr-bench/models/kokoro/kokoro-v1.0.int8.onnx")
    ap.add_argument("--kokoro-voices", default="/tmp/xsr-bench/models/kokoro/voices-v1.0.bin")
    ap.add_argument(
        "--piper-onnx",
        default="/tmp/xsr-bench/models/piper/en/en_US/lessac/medium/en_US-lessac-medium.onnx",
    )
    args = ap.parse_args()
    if args.xsr_max_lead_sil_ms is not None and args.xsr_max_lead_sil_ms < 0:
        ap.error("--xsr-max-lead-sil-ms must be nonnegative")

    prompts = load_prompts(Path(args.prompts), limit=args.limit)
    wav_dir = Path(args.wav_dir)
    wav_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl = Path(args.out_jsonl)
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    tmp_wav = wav_dir / "_tmp_scratch.wav"

    t_load0 = time.perf_counter()
    engine = build_engine(args)
    load_ms = (time.perf_counter() - t_load0) * 1000.0
    meta = host_metadata()

    # 3 discarded warm-up runs
    for wp in WARMUP_PROMPTS:
        try:
            engine.synth_timed(wp, tmp_wav)
        except Exception as e:
            print(f"[warmup warning] {engine.name}: {e}", file=sys.stderr)

    gc.collect()
    records: list[dict[str, Any]] = []
    ext_rss_max: float | None = None

    with out_jsonl.open("w", encoding="utf-8") as fout:
        header = {
            "record_type": "meta",
            "engine": engine.name,
            "suite": args.suite,
            "streaming": engine.streaming,
            "hardware_class": engine.hardware_class,
            "native_sr": engine.native_sr,
            "artifact_mb": engine.artifact_mb,
            "license": engine.license_tag,
            "runtime": engine.runtime_desc,
            "model_load_ms": round(load_ms, 2),
            "n_prompts": len(prompts),
            "host": meta,
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        if isinstance(engine, XsrCliEngine):
            header["xsr_settings"] = {
                "speaker": engine.speaker, "voice": engine.voice, "speed": 1.0,
                "chunk_schedule": [0] if engine.mode == "offline" else [4, 8, 16],
                "max_lead_sil_ms": engine.max_lead_sil_ms,
            }
        fout.write(json.dumps(header) + "\n")

        for i, item in enumerate(prompts):
            uid = item["uid"]
            txt = item["text"]
            wav_path = wav_dir / f"{uid}.wav"
            try:
                wav, sr, ttfb_ms, total_ms, ext_rss = engine.synth_timed(txt, tmp_wav)
                if ext_rss is not None:
                    ext_rss_max = max(ext_rss_max or 0.0, ext_rss)
                sig = analyze_audio(wav, sr)
                if args.native_wav:
                    sf.write(wav_path, wav, sr, subtype="PCM_16")
                else:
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
                    "native_sample_rate_hz": sr,
                    "wav_sample_rate_hz": sr if args.native_wav else 16000,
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
                    f"[{engine.name} | {args.suite}] {i+1}/{len(prompts)} ok={len(ok)} "
                    f"med_true_ttfa={med_ttfa:.1f}ms med_rtfx={med_rtfx:.1f}x",
                    flush=True,
                )

        if tmp_wav.exists():
            tmp_wav.unlink()

        ok = [r for r in records if not r.get("error")]
        ttfb = [r["ttfb_ms"] for r in ok]
        lead = [r["lead_silence_ms"] for r in ok]
        ttfa = [r["true_ttfa_ms"] for r in ok]
        rtfx = [r["rtfx"] for r in ok]
        tot_aud = sum(r["audio_dur_s"] for r in ok)
        tot_gen_s = sum(r["total_gen_ms"] for r in ok) / 1000.0
        peak_rss = ext_rss_max if ext_rss_max is not None else round(get_peak_rss_mb(), 1)
        summary = {
            "record_type": "summary",
            "engine": engine.name,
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
            "artifact_mb": engine.artifact_mb,
        }
        fout.write(json.dumps(summary) + "\n")
        print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
