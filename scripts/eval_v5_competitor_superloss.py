#!/usr/bin/env python3
"""Sample-Rate-Fair, Hop-Agnostic XSR v5.0.0 Competitor Super-Loss Evaluator (`eval_v5_competitor_superloss.py`).

Pure-CPU (`CUDA_VISIBLE_DEVICES=""`), parallelized with `ProcessPoolExecutor` (`OMP_NUM_THREADS=2`,
max 8 workers so GPU training dataloaders on xbabe3 are never starved).

Emits standardized, git-native atomic receipts conforming 100% to `benchmarks/v5/schema/tts_benchmark_entry.v5.schema.json`
(`schema_version: "xsr.tts_benchmark_entry/v5"`, formula `xsr.hpl_v5_superloss/v1`):
  - `benchmarks/v5/engines/<engine_id>.json` for EVERY evaluated system
  - `/mnt/xbabe3-external/xsr/v5_studio/competitor_v5_superloss_receipt.json` (full diagnostic receipt)
  - Optional `xsr-ledger` (`experiments.db`) upsert via `--log-ledger`
  - Optional fail-closed validation & compilation via `benchmarks/v5/validate_benchmarks.py --strict`

Exact `xsr.hpl_v5_superloss/v1` composite formula (Lower = More Human-Authentic, Real Human ~0.00-0.15):
    L_v5_super =
        0.25 * max(0, (max_tile_8pc_hop_sweep_pct - 17.5) / 25.0)
      + 0.25 * max(0, (max_env_prom_db_60_250hz - 1.5) / 4.0)
      + 0.15 * max(0, (max_clock_s_hop_sweep - 0.016) / 0.030)
      + 0.12 * fric_erb_dist
      + 0.08 * tract_slope_dist
      + 0.15 * max(0, (4.35 - utmos22_mean) / 0.80)

Supports incremental `--add-engine` updates so Stage 5 exported Pure-Rust INT8 `XSR v5.0.0` can be
dropped into `benchmarks/v5/engines/xsr_v5_0_0_int8.json` and compiled in ~30 seconds!
"""
from __future__ import annotations

import os

# STRICT ZERO-GPU CONTENTION & BOUNDED THREADS
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import argparse
import hashlib
import json
import math
import platform
import sqlite3
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import scipy.signal as sig
import soundfile as sf
import soxr

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT / "python" / "xsr"))
sys.path.insert(0, str(SCRIPTS_DIR))

SR = 48_000
HOP_10MS = 480
DEFAULT_LAGS: tuple[int, ...] = (0, 1, 3, 7, 17, 31, 61, 113)

# Standard neural vocoder & codec hop sizes (ms -> samples @ 48 kHz)
CLOCK_HOPS_MS: tuple[tuple[float, int], ...] = (
    (8.0, 384),
    (10.0, 480),
    (10.67, 512),   # 256 @ 24 kHz (HiFi-GAN / BigVGAN / Vocos 24k)
    (11.61, 557),   # 256 @ 22.05 kHz (VITS / Piper / Matcha 22k)
    (12.5, 600),    # 300 @ 24 kHz / 200 @ 16 kHz (Kokoro / StyleTTS2)
    (13.33, 640),   # 75 Hz EnCodec / Bark
    (16.0, 768),    # 256 @ 16 kHz (SpeechT5 / MMS-TTS)
    (20.0, 960),    # 50 Hz neural audio codecs
)

TILE_HOPS_MS: tuple[tuple[float, int], ...] = (
    (8.0, 384),
    (10.0, 480),
    (10.67, 512),
    (11.61, 557),
    (12.5, 600),
)

BENCH_ROOT = Path("/mnt/xbabe3-external/xsr/v5_studio/competitor_bench")
DEFAULT_RECEIPT = Path("/mnt/xbabe3-external/xsr/v5_studio/competitor_v5_superloss_receipt.json")
DEFAULT_ENGINES_DIR = REPO_ROOT / "benchmarks" / "v5" / "engines"
DEFAULT_JPC = Path("/mnt/xbabe3-external/xsr/v5_studio/refbank/jpc_frozen_v5.joblib")
DEFAULT_LEDGER = Path("/mnt/xbabe3-external/xsr/v5_studio/experiments.db")

FORMULA_VERSION = "xsr.hpl_v5_superloss/v1"


# ---------------------------------------------------------------------------
# Architecture & Provenance Catalog (exact metadata per system)
# ---------------------------------------------------------------------------

ENGINE_CATALOG: dict[str, dict[str, Any]] = {
    "real_human_jenny_l0_48k": {
        "display_name": "Real Human Jenny Studio L0 (48 kHz)",
        "category": "real_human",
        "panel_name": "jenny_test153_48k",
        "architecture": {
            "family": "Human Studio Recording",
            "vocoder_type": "Natural Vocal Tract (48 kHz PCM)",
            "params_m": None,
            "precision": "PCM16/FLAC",
            "license": "CC-BY-4.0",
            "source_id": "reach-vb/jenny_tts_dataset",
        },
        "perf_override": {
            "hardware_class": "ground_truth",
            "host_device": "Human Studio (48 kHz L0)",
            "threads": None,
            "streaming": None,
            "rtfx_med": None,
            "rtfx_pooled": None,
            "ttfb_ms_med": None,
            "lead_silence_ms_med": None,
            "true_ttfa_ms_med": None,
            "peak_rss_mb": None,
            "artifact_mb": None,
        },
    },
    "real_human_librittsr_24k": {
        "display_name": "Real Human LibriTTS-R dev-clean (24 kHz)",
        "category": "real_human",
        "panel_name": "librittsr_dev_clean100_24k",
        "architecture": {
            "family": "Human Audiobook Recording",
            "vocoder_type": "Natural Vocal Tract (24 kHz Restored)",
            "params_m": None,
            "precision": "PCM16/FLAC",
            "license": "CC-BY-4.0",
            "source_id": "openslr/libritts_r",
        },
        "perf_override": {
            "hardware_class": "ground_truth",
            "host_device": "Human Audiobook (24 kHz LibriTTS-R)",
            "threads": None,
            "streaming": None,
            "rtfx_med": None,
            "rtfx_pooled": None,
            "ttfb_ms_med": None,
            "lead_silence_ms_med": None,
            "true_ttfa_ms_med": None,
            "peak_rss_mb": None,
            "artifact_mb": None,
        },
    },
    "xsr_v5_s1b_preview": {
        "display_name": "XSR v5.0.0 (Stage 1B Vocoder Preview, Copy-Synth)",
        "category": "xsr",
        "panel_name": "jenny_dev_copysynth_48k",
        "architecture": {
            "family": "XSR Source-True NSF-Vocos v5",
            "vocoder_type": "NSF_VOCOS_48K_V5 (Stochastic Harmonic+Noise)",
            "params_m": 49.5,
            "precision": "FP32 (Stage 1B preview; Stage 5 INT8 target 57.2 MiB)",
            "license": "Apache-2.0",
            "source_id": "xsr/v5.0.0-s1b-preview",
        },
        "perf_override": {
            "hardware_class": "cpu_1core",
            "host_device": "Apple M3 Ultra (1c Pure-Rust target)",
            "threads": 1,
            "streaming": True,
            "rtfx_med": 64.6,
            "rtfx_pooled": 64.6,
            "ttfb_ms_med": 10.55,
            "lead_silence_ms_med": 0.0,
            "true_ttfa_ms_med": 10.55,
            "peak_rss_mb": 140.0,
            "artifact_mb": 57.2,
        },
    },
    "xsr_v4_0_0": {
        "display_name": "XSR v4.0.0 (Pure-Rust INT8, 48 kHz)",
        "category": "xsr",
        "panel_name": "dev_clean100_cased",
        "architecture": {
            "family": "XSR Non-AR Conformer + OT-CFM Prosody",
            "vocoder_type": "NSF-Vocos v4 (INT8 Pure-Rust, 48 kHz)",
            "params_m": 51.0,
            "precision": "INT8",
            "license": "Apache-2.0",
            "source_id": "models/xsr-v4.0.0-jenny-48k",
        },
        "perf_override": {
            "hardware_class": "cpu_1core",
            "host_device": "Apple M3 Ultra (1c Pure-Rust INT8)",
            "threads": 1,
            "streaming": True,
            "rtfx_med": 56.1,
            "rtfx_pooled": 56.1,
            "ttfb_ms_med": 11.89,
            "lead_silence_ms_med": 0.0,
            "true_ttfa_ms_med": 11.89,
            "peak_rss_mb": 148.0,
            "artifact_mb": 60.0,
        },
    },
    "xsr_v3_0_0": {
        "display_name": "XSR v3.0.0 (Pure-Rust INT8, 48 kHz)",
        "category": "xsr",
        "panel_name": "dev_clean100_cased",
        "architecture": {
            "family": "XSR Non-AR Conformer + OT-CFM Prosody",
            "vocoder_type": "NSF-Vocos v3 (FP32 vocoder / INT8 acoustic, 48 kHz)",
            "params_m": 50.0,
            "precision": "INT8/FP32",
            "license": "Apache-2.0",
            "source_id": "models/xsr-v3.0.0-jenny-48k",
        },
        "perf_override": {
            "hardware_class": "cpu_1core",
            "host_device": "Apple M3 Ultra (1c Pure-Rust INT8)",
            "threads": 1,
            "streaming": True,
            "rtfx_med": 45.1,
            "rtfx_pooled": 45.1,
            "ttfb_ms_med": 9.94,
            "lead_silence_ms_med": 0.0,
            "true_ttfa_ms_med": 9.94,
            "peak_rss_mb": 165.0,
            "artifact_mb": 65.5,
        },
    },
    "kokoro_82m": {
        "display_name": "Kokoro-82M (INT8 ONNX CPU)",
        "category": "oss_cpu",
        "architecture": {
            "family": "StyleTTS2-Derived Non-AR",
            "vocoder_type": "ISTFTNet (24 kHz)",
            "params_m": 82.0,
            "precision": "INT8 ONNX",
            "license": "Apache-2.0",
            "source_id": "hexgrad/Kokoro-82M",
        },
    },
    "kokoro_82m_gpu": {
        "display_name": "Kokoro-82M (FP32 RTX 4090 GPU)",
        "category": "oss_gpu",
        "architecture": {
            "family": "StyleTTS2-Derived Non-AR",
            "vocoder_type": "ISTFTNet (24 kHz)",
            "params_m": 82.0,
            "precision": "FP32 CUDA",
            "license": "Apache-2.0",
            "source_id": "hexgrad/Kokoro-82M",
        },
    },
    "piper_vits": {
        "display_name": "Piper VITS lessac-medium (ONNX)",
        "category": "oss_cpu",
        "architecture": {
            "family": "VITS End-to-End Flow/VAE",
            "vocoder_type": "HiFi-GAN (22.05 kHz)",
            "params_m": 15.8,
            "precision": "FP32 ONNX",
            "license": "MIT",
            "source_id": "rhasspy/piper-voices:en_US-lessac-medium",
        },
    },
    "kitten_nano": {
        "display_name": "KittenTTS Nano 0.1 (ONNX)",
        "category": "oss_cpu",
        "architecture": {
            "family": "StyleTTS2-Compact",
            "vocoder_type": "ISTFTNet (24 kHz)",
            "params_m": 15.0,
            "precision": "FP16/INT8 ONNX",
            "license": "Apache-2.0",
            "source_id": "KittenML/kitten-tts-nano-0.1",
        },
    },
    "supertonic_3": {
        "display_name": "Supertone Supertonic 3 (ONNX, 16k archive)",
        "category": "oss_cpu",
        "architecture": {
            "family": "Flow-Matching Latent TTS",
            "vocoder_type": "Vocos-Class (44.1 kHz native; 16 kHz cached archive)",
            "params_m": 66.0,
            "precision": "FP32 ONNX",
            "license": "MIT",
            "source_id": "Supertone/supertonic",
        },
    },
    "qwen3_tts_06b_mlx": {
        "display_name": "Qwen3-TTS 0.6B (MLX Metal)",
        "category": "oss_gpu",
        "architecture": {
            "family": "Autoregressive Audio Codec LLM",
            "vocoder_type": "Neural Codec Decoder (24 kHz)",
            "params_m": 600.0,
            "precision": "BF16/4-bit MLX",
            "license": "Apache-2.0",
            "source_id": "Qwen/Qwen3-TTS-12Hz-0.6B-Base",
        },
    },
    "soprano_1_1_gpu": {
        "display_name": "Soprano 1.1 80M (RTX 3090 GPU)",
        "category": "oss_gpu",
        "architecture": {
            "family": "Autoregressive Latent Codec",
            "vocoder_type": "Vocos-32k Decoder",
            "params_m": 80.0,
            "precision": "BF16 CUDA",
            "license": "Apache-2.0",
            "source_id": "ekwek/Soprano-1.1-80M",
        },
    },
    "phonon_31m": {
        "display_name": "Phonon-31M (ONNX)",
        "category": "oss_cpu",
        "architecture": {
            "family": "Non-AR Compact Acoustic",
            "vocoder_type": "Neural Vocoder (24 kHz)",
            "params_m": 31.0,
            "precision": "FP32 ONNX",
            "license": "Apache-2.0",
            "source_id": "phonon-31m",
        },
    },
    "nano_edge_v23": {
        "display_name": "Nano-Edge v23 (ONNX)",
        "category": "oss_cpu",
        "architecture": {
            "family": "Non-AR Edge TTS",
            "vocoder_type": "Neural Vocoder (24 kHz)",
            "params_m": 23.0,
            "precision": "FP32 ONNX",
            "license": "Apache-2.0",
            "source_id": "nano-edge-v23",
        },
    },
    "pivo_1_4m": {
        "display_name": "Pivo 1.4M (ONNX, 16 kHz)",
        "category": "oss_cpu",
        "architecture": {
            "family": "Ultra-Tiny Non-AR",
            "vocoder_type": "Compact Vocoder (16 kHz)",
            "params_m": 1.4,
            "precision": "FP32 ONNX",
            "license": "Apache-2.0",
            "source_id": "pivo-1.4m",
        },
    },
    "silero_v3": {
        "display_name": "Silero TTS v3_en (48 kHz)",
        "category": "oss_cpu",
        "architecture": {
            "family": "Compact Non-AR Neural TTS",
            "vocoder_type": "Silero Wave/GAN Vocoder (48 kHz)",
            "params_m": 28.0,
            "precision": "FP32 TorchScript",
            "license": "AGPL-3.0",
            "source_id": "snakers4/silero-models:v3_en",
        },
    },
    "mms_tts": {
        "display_name": "Facebook MMS-TTS eng (VITS, 16 kHz)",
        "category": "oss_cpu",
        "architecture": {
            "family": "VITS End-to-End Flow/VAE",
            "vocoder_type": "HiFi-GAN (16 kHz)",
            "params_m": 36.3,
            "precision": "FP32 PyTorch",
            "license": "CC-BY-NC-4.0",
            "source_id": "facebook/mms-tts-eng",
        },
    },
    "speecht5": {
        "display_name": "Microsoft SpeechT5 + HiFi-GAN (16 kHz)",
        "category": "oss_cpu",
        "architecture": {
            "family": "Encoder-Decoder Transformer",
            "vocoder_type": "HiFi-GAN (16 kHz)",
            "params_m": 144.0,
            "precision": "FP32 PyTorch",
            "license": "MIT",
            "source_id": "microsoft/speecht5_tts",
        },
    },
    "pocket_tts": {
        "display_name": "Kyutai Pocket-TTS (100M, 24 kHz)",
        "category": "oss_cpu",
        "architecture": {
            "family": "Continuous Flow-Matching CALM",
            "vocoder_type": "Mimi Codec Decoder (24 kHz)",
            "params_m": 100.0,
            "precision": "FP32 PyTorch",
            "license": "CC-BY-4.0",
            "source_id": "kyutai/pocket-tts",
        },
    },
    "espeak_ng": {
        "display_name": "eSpeak-NG Formant DSP (22.05 kHz)",
        "category": "oss_cpu",
        "architecture": {
            "family": "Parametric Formant Synthesizer",
            "vocoder_type": "Classical DSP Klatt/Formant",
            "params_m": 0.0,
            "precision": "C DSP",
            "license": "GPL-3.0",
            "source_id": "espeak-ng/espeak-ng",
        },
    },
    "matcha_vocos": {
        "display_name": "Matcha-TTS + Vocos (Sherpa-ONNX, 22.05 kHz)",
        "category": "oss_cpu",
        "architecture": {
            "family": "OT-CFM Acoustic (Matcha-TTS)",
            "vocoder_type": "Standard Vocos-22k (ONNX)",
            "params_m": 31.7,
            "precision": "FP32 ONNX",
            "license": "MIT",
            "source_id": "k2-fsa/sherpa-onnx:matcha-icefall-en_US-ljspeech",
        },
    },
    "melotts": {
        "display_name": "MeloTTS VITS2 (Sherpa-ONNX, 44.1 kHz)",
        "category": "oss_cpu",
        "architecture": {
            "family": "VITS2 + BERT Acoustic",
            "vocoder_type": "HiFi-GAN 44.1 kHz (ONNX)",
            "params_m": 52.0,
            "precision": "FP32 ONNX",
            "license": "MIT",
            "source_id": "myshell-ai/MeloTTS",
        },
    },
    "bark_small": {
        "display_name": "Suno Bark Small (EnCodec LLM, 24 kHz)",
        "category": "oss_cpu",
        "architecture": {
            "family": "3-Stage Autoregressive Codec LLM",
            "vocoder_type": "EnCodec 24 kHz (75 Hz RVQ)",
            "params_m": 350.0,
            "precision": "FP32 PyTorch",
            "license": "MIT",
            "source_id": "suno/bark-small",
        },
    },
    "parler_mini_v1": {
        "display_name": "Parler-TTS Mini v1 (DAC Codec, 44.1 kHz)",
        "category": "oss_cpu",
        "architecture": {
            "family": "Autoregressive Text-Conditioned Codec LM",
            "vocoder_type": "Descript Audio Codec (DAC 44.1 kHz)",
            "params_m": 880.0,
            "precision": "FP32 PyTorch",
            "license": "Apache-2.0",
            "source_id": "parler-tts/parler-tts-mini-v1",
        },
    },
    "f5_tts": {
        "display_name": "F5-TTS v1 Base (DiT Flow + Vocos, 24 kHz)",
        "category": "oss_cpu",
        "architecture": {
            "family": "Diffusion Transformer Flow-Matching",
            "vocoder_type": "Vocos-24k",
            "params_m": 336.0,
            "precision": "FP32 PyTorch",
            "license": "MIT",
            "source_id": "SWivid/F5-TTS",
        },
    },
    "kokoro_v1_sherpa": {
        "display_name": "Kokoro v0.19 FP32 (Sherpa-ONNX, 24 kHz)",
        "category": "oss_cpu",
        "architecture": {
            "family": "StyleTTS2-Derived Non-AR",
            "vocoder_type": "ISTFTNet (24 kHz)",
            "params_m": 82.0,
            "precision": "FP32 ONNX",
            "license": "Apache-2.0",
            "source_id": "k2-fsa/sherpa-onnx:kokoro-en-v0_19",
        },
    },
    "vits_vctk_sherpa": {
        "display_name": "VITS-VCTK (Sherpa-ONNX, 22.05 kHz)",
        "category": "oss_cpu",
        "architecture": {
            "family": "VITS Multi-Speaker Flow/VAE",
            "vocoder_type": "HiFi-GAN (22.05 kHz)",
            "params_m": 36.0,
            "precision": "FP32 ONNX",
            "license": "MIT",
            "source_id": "k2-fsa/sherpa-onnx:vits-vctk",
        },
    },
    "vits_ljs_sherpa": {
        "display_name": "VITS-LJSpeech (Sherpa-ONNX, 22.05 kHz)",
        "category": "oss_cpu",
        "architecture": {
            "family": "VITS Single-Speaker Flow/VAE",
            "vocoder_type": "HiFi-GAN (22.05 kHz)",
            "params_m": 36.0,
            "precision": "FP32 ONNX",
            "license": "MIT",
            "source_id": "k2-fsa/sherpa-onnx:vits-ljs",
        },
    },
    "piper_ryan_high": {
        "display_name": "Piper en_US-ryan-high (VITS, 22.05 kHz)",
        "category": "oss_cpu",
        "architecture": {
            "family": "VITS End-to-End Flow/VAE",
            "vocoder_type": "HiFi-GAN High (22.05 kHz)",
            "params_m": 28.0,
            "precision": "FP32 ONNX",
            "license": "MIT",
            "source_id": "rhasspy/piper-voices:en_US-ryan-high",
        },
    },
    "piper_amy_medium": {
        "display_name": "Piper en_US-amy-medium (VITS, 22.05 kHz)",
        "category": "oss_cpu",
        "architecture": {
            "family": "VITS End-to-End Flow/VAE",
            "vocoder_type": "HiFi-GAN Medium (22.05 kHz)",
            "params_m": 15.8,
            "precision": "FP32 ONNX",
            "license": "MIT",
            "source_id": "rhasspy/piper-voices:en_US-amy-medium",
        },
    },
    "coqui_vits_ljs": {
        "display_name": "Coqui VITS-LJSpeech (22.05 kHz)",
        "category": "oss_cpu",
        "architecture": {
            "family": "Coqui VITS Flow/VAE",
            "vocoder_type": "HiFi-GAN (22.05 kHz)",
            "params_m": 36.0,
            "precision": "FP32 ONNX",
            "license": "MPL-2.0",
            "source_id": "coqui-ai/TTS:vits-ljspeech",
        },
    },
}


def _git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=str(REPO_ROOT), text=True).strip()
    except Exception:
        return "unknown"


def _wav_manifest_sha256(paths: list[Path]) -> str:
    """Deterministic SHA-256 over sorted (filename, size_bytes, content_sha256) of all evaluated audio files."""
    h = hashlib.sha256()
    for p in sorted(paths):
        fh = hashlib.sha256()
        with open(p, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                fh.update(chunk)
        h.update(f"{p.name}:{p.stat().st_size}:{fh.hexdigest()}\n".encode("utf-8"))
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Pure-NumPy / SciPy Core Signal Physics (zero GPU, thread-safe)
# ---------------------------------------------------------------------------

def _bandpass_sos(y: np.ndarray, lo: float, hi: float, sr: int = SR, order: int = 6) -> np.ndarray:
    nyq = 0.5 * sr
    lo_n = max(1e-4, lo / nyq)
    hi_n = min(0.999, hi / nyq)
    sos = sig.butter(order // 2, [lo_n, hi_n], btype="bandpass", output="sos")
    if len(y) < 3 * (len(sos) * 6 + 1):
        return np.zeros_like(y, dtype=np.float64)
    return sig.sosfiltfilt(sos, y).astype(np.float64)


def _clock_texture_score(
    y_band: np.ndarray,
    hop: int = HOP_10MS,
    lags: tuple[int, ...] = DEFAULT_LAGS,
    m_max: int = 32,
) -> float:
    """Exact O(N) shift-invariant cyclostationary clock score via modulo-hop folding + rFFT."""
    n = len(y_band)
    if n < hop * 4:
        return 0.0
    d = float(np.sum(y_band * y_band)) + n * 1e-16
    total = 0.0
    rem = n % hop
    pad = (hop - rem) % hop
    m_eff = min(m_max, hop // 2)
    for lag in lags:
        if lag == 0:
            prod = y_band * y_band
        elif lag >= n:
            continue
        else:
            prod = np.zeros(n, dtype=np.float64)
            prod[lag:] = y_band[lag:] * y_band[:-lag]
        folded = np.pad(prod, (0, pad)).reshape(-1, hop).sum(axis=0)
        c_m = np.fft.rfft(folded)[1 : m_eff + 1] / d
        total += float(np.sum(np.abs(c_m) ** 2))
    return total / float(len(lags))


def _tile_8pc_capture_for_hop(
    band_wavs: list[np.ndarray],
    hop: int,
    top_q: float = 0.80,
) -> tuple[float, int]:
    """Fit top-8 uncentered PCs on first half of clips, evaluate held-out capture on second half."""
    tiles_fit = []
    tiles_eval = []
    half = max(1, len(band_wavs) // 2)
    for wi, yb in enumerate(band_wavs):
        nt = len(yb) // hop
        if nt < 5:
            continue
        tmat = yb[: nt * hop].reshape(nt, hop)
        e = np.sum(tmat * tmat, axis=1)
        thr = float(np.quantile(e, top_q))
        sel = tmat[e >= max(thr, 1e-10)]
        if len(sel) == 0:
            continue
        norms = np.sqrt(np.sum(sel * sel, axis=1, keepdims=True) + 1e-16)
        unit = sel / norms
        if wi < half:
            tiles_fit.append(unit)
        else:
            tiles_eval.append(unit)
    if not tiles_fit or not tiles_eval:
        return 0.0, 0
    X_fit = np.concatenate(tiles_fit, axis=0)
    X_ev = np.concatenate(tiles_eval, axis=0)
    cov = (X_fit.T @ X_fit) / max(len(X_fit), 1)
    _, vecs = np.linalg.eigh(cov)
    top8 = vecs[:, -8:]
    proj = X_ev @ top8
    cap = float(np.clip(np.mean(np.sum(proj * proj, axis=1)) * 100.0, 0.0, 100.0))
    return cap, len(X_ev)


def _envelope_prominence_analysis(band_wavs: list[np.ndarray]) -> dict[str, float]:
    """1 ms log-envelope Welch PSD prominence at 100/200/300 Hz AND hop-agnostic peak across 60-250 Hz."""
    segs = []
    for yb in band_wavs:
        n_ms = len(yb) // 48  # 1 ms = 48 samples @ 48 kHz
        if n_ms < 256:
            continue
        env = np.log(np.mean(yb[: n_ms * 48].reshape(n_ms, 48) ** 2, axis=1) + 1e-12)
        env = env - np.mean(env)
        segs.append(env)
    if not segs:
        return {
            "env_100hz_db": 0.0,
            "env_200hz_db": 0.0,
            "env_300hz_db": 0.0,
            "max_env_prom_db": 0.0,
            "peak_env_freq_hz": 0.0,
        }
    cat = np.concatenate(segs)
    nperseg = min(4096, len(cat))
    freqs, psd = sig.welch(cat, fs=1000.0, nperseg=nperseg, noverlap=nperseg // 2, detrend="linear")
    psd_db = 10.0 * np.log10(psd + 1e-16)

    def _prom_at(target_hz: float) -> float:
        c_mask = np.abs(freqs - target_hz) <= 1.5
        s_mask = (np.abs(freqs - target_hz) >= 6.0) & (np.abs(freqs - target_hz) <= 15.0)
        if np.any(c_mask) and np.any(s_mask):
            return float(np.max(psd_db[c_mask]) - np.median(psd_db[s_mask]))
        return 0.0

    sweep_idx = np.where((freqs >= 60.0) & (freqs <= 250.0))[0]
    best_prom = 0.0
    best_freq = 0.0
    for idx in sweep_idx:
        f = float(freqs[idx])
        s_mask = (np.abs(freqs - f) >= 6.0) & (np.abs(freqs - f) <= 15.0)
        if not np.any(s_mask):
            continue
        prom = float(psd_db[idx] - np.median(psd_db[s_mask]))
        if prom > best_prom:
            best_prom = prom
            best_freq = f

    return {
        "env_100hz_db": round(_prom_at(100.0), 3),
        "env_200hz_db": round(_prom_at(200.0), 3),
        "env_300hz_db": round(_prom_at(300.0), 3),
        "max_env_prom_db": round(best_prom, 3),
        "peak_env_freq_hz": round(best_freq, 2),
    }


_ERB_CACHE: tuple[np.ndarray, np.ndarray] | None = None


def _get_erb_fb() -> tuple[np.ndarray, np.ndarray]:
    """Pure-NumPy exact mirror of `xsr.living_voice_loss_v4.build_hybrid_erb96_matrix` (zero torch import!)."""
    global _ERB_CACHE
    if _ERB_CACHE is None:
        n_fft = 2048
        fmin, fmax = 50.0, 23_500.0
        freqs = np.fft.rfftfreq(n_fft, d=1.0 / SR)
        hz_to_erb = lambda f: 21.4 * np.log10(1.0 + 0.00437 * np.asarray(f, dtype=np.float64))
        erb_to_hz = lambda e: (10.0 ** (np.asarray(e, dtype=np.float64) / 21.4) - 1.0) / 0.00437
        c_lo = erb_to_hz(np.linspace(float(hz_to_erb(fmin)), float(hz_to_erb(8000.0)), 49))[:-1]
        c_mid = np.linspace(8000.0, 16000.0, 33)[:-1]
        c_hi = np.linspace(16000.0, fmax, 17)[1:]
        centers = np.concatenate([c_lo, c_mid, c_hi], axis=0)
        edges = np.concatenate([[max(20.0, fmin - 20.0)], centers, [min(SR * 0.5, fmax + 400.0)]])
        fb = np.zeros((len(freqs), len(centers)), dtype=np.float64)
        for m in range(len(centers)):
            fl, fc, fr = edges[m], edges[m + 1], edges[m + 2]
            up = np.clip((freqs - fl) / (fc - fl + 1e-6), 0.0, 1.0)
            dn = np.clip((fr - freqs) / (fr - fc + 1e-6), 0.0, 1.0)
            w = np.minimum(up, dn)
            s = float(w.sum())
            if s > 0:
                fb[:, m] = w / s
        mask = (centers >= 4000.0) & (centers <= 7600.0)
        fb_sub = fb[:, mask]
        fb_sub = fb_sub / np.maximum(fb_sub.sum(axis=0, keepdims=True), 1e-8)
        _ERB_CACHE = (fb_sub, centers[mask])
    return _ERB_CACHE


def _extract_fric_and_tract_profile(wavs: list[np.ndarray]) -> dict[str, Any]:
    """Multi-pool hybrid ERB frication (4-7.6 kHz) and vocal-tract/nasal (0.2-3.8 kHz) descriptors."""
    fb, _ = _get_erb_fb()
    n_fft = 2048
    hop = 480
    win = 1920
    hann = np.hanning(win)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / SR)

    voice_m = (freqs >= 80.0) & (freqs <= 3800.0)
    low_m = (freqs >= 200.0) & (freqs <= 1000.0)
    mid_m = (freqs >= 1000.0) & (freqs <= 3800.0)
    p0_m = (freqs >= 200.0) & (freqs <= 450.0)
    p1_m = (freqs >= 850.0) & (freqs <= 1250.0)
    form_m = (freqs >= 200.0) & (freqs <= 3800.0)
    hi_m = (freqs >= 4000.0) & (freqs <= 7600.0)
    lo_fric_m = (freqs >= 80.0) & (freqs <= 2000.0)

    q_max = 32
    q = np.arange(1, q_max + 1, dtype=np.float64)
    lifter = 0.5 * (1.0 + np.cos(math.pi * q / float(q_max + 1)))
    full_lifter = np.zeros(n_fft, dtype=np.float64)
    full_lifter[1 : q_max + 1] = lifter
    full_lifter[n_fft - q_max :] = lifter[::-1]

    fric_shape_rows: list[np.ndarray] = []
    fric_pool_stds: dict[int, list[float]] = {1: [], 2: [], 4: [], 8: []}
    fric_hf_ratios: list[float] = []

    tract_tilts: list[float] = []
    tract_sharpness: list[float] = []
    tract_cep_vecs: list[np.ndarray] = []
    nasal_stds: list[float] = []
    nasal_flux_stds: list[float] = []
    nasal_means: list[float] = []

    eps = 1e-9
    for y in wavs[:60]:
        if len(y) < win + hop * 8:
            continue
        rms = float(np.sqrt(np.mean(y * y) + 1e-16))
        if rms < 1e-5:
            continue
        yn = y / rms * 0.1
        n_frames = 1 + (len(yn) - win) // hop
        s0 = yn.strides[0]
        frames = np.lib.stride_tricks.as_strided(yn, shape=(n_frames, win), strides=(hop * s0, s0))
        spec = np.fft.rfft(frames * hann[None, :], n=n_fft, axis=1)
        P = spec.real * spec.real + spec.imag * spec.imag

        e_voice = P[:, voice_m].mean(axis=1)
        e_hi = P[:, hi_m].mean(axis=1)
        e_lo = P[:, lo_fric_m].mean(axis=1)

        hf_ratio = (e_hi + eps) / (e_lo + e_hi + eps)
        active_hi = (e_hi > np.quantile(e_hi, 0.70)) & (hf_ratio > 0.08)
        erb_p = P @ fb
        if np.sum(active_hi) >= 6:
            log_erb = 10.0 * np.log10(erb_p[active_hi] + eps)
            shape_vec = np.mean(log_erb - np.mean(log_erb, axis=1, keepdims=True), axis=0)
            fric_shape_rows.append(shape_vec)
            fric_hf_ratios.append(float(np.median(10.0 * np.log10(hf_ratio[active_hi] + eps))))

        active_any = (e_voice + e_hi) > 1e-7
        if np.sum(active_any) >= 16:
            erb_act = erb_p[active_any]
            for k in (1, 2, 4, 8):
                if len(erb_act) < k * 3:
                    continue
                if k == 1:
                    ep_k = erb_act
                else:
                    n_k = len(erb_act) // k
                    ep_k = erb_act[: n_k * k].reshape(n_k, k, -1).mean(axis=1)
                ldb = 10.0 * np.log10(ep_k + eps)
                fric_pool_stds[k].append(float(np.mean(np.std(ldb, axis=0))))

        voiced = (e_voice > np.quantile(e_voice, 0.35)) & (hf_ratio < 0.20)
        if np.sum(voiced) >= 10:
            Pv = P[voiced]
            e_low = Pv[:, low_m].mean(axis=1)
            e_mid = Pv[:, mid_m].mean(axis=1)
            tilt_db = 10.0 * np.log10((e_low + eps) / (e_mid + eps))
            tract_tilts.append(float(np.median(tilt_db)))

            log_m = 0.5 * np.log(Pv + eps)
            cep = np.fft.irfft(log_m, n=n_fft, axis=1)
            c_lift = cep[:, 1 : q_max + 1] * lifter[None, :]
            tract_cep_vecs.append(np.mean(c_lift, axis=0))
            env = np.fft.rfft(cep * full_lifter[None, :], n=n_fft, axis=1).real[:, form_m]
            tract_sharpness.append(float(np.median(np.std(env, axis=1))))

            e_p0 = P[:, p0_m].mean(axis=1)
            e_p1 = P[:, p1_m].mean(axis=1)
            r_nasal = np.log((e_p0 + eps) / (e_p1 + eps))
            rv = r_nasal[voiced]
            nasal_means.append(float(np.mean(rv)))
            nasal_stds.append(float(np.std(rv)))
            vp = voiced[1:] & voiced[:-1]
            if np.sum(vp) >= 6:
                nasal_flux_stds.append(float(np.std(np.diff(r_nasal)[vp])))

    fric_shape = np.mean(fric_shape_rows, axis=0).tolist() if fric_shape_rows else [0.0] * fb.shape[1]
    cep_mean = np.mean(tract_cep_vecs, axis=0).tolist() if tract_cep_vecs else [0.0] * q_max
    return {
        "fric_erb_shape": [round(x, 4) for x in fric_shape],
        "fric_pool_std_db": {str(k): round(float(np.median(v)), 4) if v else 0.0 for k, v in fric_pool_stds.items()},
        "fric_hf_ratio_db": round(float(np.median(fric_hf_ratios)), 3) if fric_hf_ratios else -20.0,
        "tract_tilt_db": round(float(np.median(tract_tilts)), 3) if tract_tilts else 0.0,
        "tract_sharpness": round(float(np.median(tract_sharpness)), 4) if tract_sharpness else 0.0,
        "tract_cep_mean": [round(x, 5) for x in cep_mean],
        "nasal_mean": round(float(np.median(nasal_means)), 4) if nasal_means else 0.0,
        "nasal_std": round(float(np.median(nasal_stds)), 4) if nasal_stds else 0.0,
        "nasal_flux_std": round(float(np.median(nasal_flux_stds)), 4) if nasal_flux_stds else 0.0,
    }


def _compute_human_profile_distances(
    prof: dict[str, Any],
    human_profiles: list[dict[str, Any]],
) -> tuple[float, float]:
    """Human-range-anchored distributional distances `fric_erb_dist` and `tract_slope_dist`."""
    if not human_profiles:
        return 0.0, 0.0

    def _range_excess(val: float, hvals: list[float], scale: float) -> float:
        lo, hi = min(hvals), max(hvals)
        pad = 0.15 * (hi - lo)
        if val < lo - pad:
            return (lo - pad - val) / max(scale, 1e-6)
        if val > hi + pad:
            return (val - (hi + pad)) / max(scale, 1e-6)
        return 0.0

    def _vec_range_excess(vec: list[float], hvecs: list[list[float]], scale: float) -> float:
        arr = np.asarray(vec, dtype=np.float64)
        harr = np.asarray(hvecs, dtype=np.float64)
        lo = harr.min(axis=0)
        hi = harr.max(axis=0)
        pad = 0.15 * (hi - lo)
        ex = np.maximum(0.0, lo - pad - arr) + np.maximum(0.0, arr - (hi + pad))
        return float(np.mean(ex)) / max(scale, 1e-6)

    d_shape = _vec_range_excess(prof["fric_erb_shape"], [h["fric_erb_shape"] for h in human_profiles], scale=2.5)
    d_pools = float(
        np.mean([
            _range_excess(prof["fric_pool_std_db"][k], [h["fric_pool_std_db"][k] for h in human_profiles], scale=1.5)
            for k in ("1", "2", "4", "8")
        ])
    )
    d_hf = _range_excess(prof["fric_hf_ratio_db"], [h["fric_hf_ratio_db"] for h in human_profiles], scale=3.5)
    fric_dist = round(max(0.0, 0.45 * d_shape + 0.35 * d_pools + 0.20 * d_hf), 4)

    d_tilt = _range_excess(prof["tract_tilt_db"], [h["tract_tilt_db"] for h in human_profiles], scale=4.0)
    d_sharp = _range_excess(prof["tract_sharpness"], [h["tract_sharpness"] for h in human_profiles], scale=0.20)
    d_cep = _vec_range_excess(prof["tract_cep_mean"], [h["tract_cep_mean"] for h in human_profiles], scale=0.04)
    d_nstd = _range_excess(prof["nasal_std"], [h["nasal_std"] for h in human_profiles], scale=0.30)
    d_nflux = _range_excess(prof["nasal_flux_std"], [h["nasal_flux_std"] for h in human_profiles], scale=0.15)
    tract_dist = round(max(0.0, 0.25 * d_tilt + 0.25 * d_sharp + 0.20 * d_cep + 0.15 * d_nstd + 0.15 * d_nflux), 4)
    return fric_dist, tract_dist


def _analyze_single_clip_worker(args: tuple[str, bool]) -> dict[str, Any] | None:
    path_str, run_hsi = args
    try:
        y, sr_orig = sf.read(path_str, dtype="float64")
    except Exception:
        return None
    if y.ndim > 1:
        y = y.mean(axis=1)
    if len(y) < int(0.15 * sr_orig):
        return None
    dur_s = float(len(y) / float(sr_orig))
    if sr_orig != SR:
        y48 = soxr.resample(y, sr_orig, SR, quality="HQ").astype(np.float64)
    else:
        y48 = y

    yb_48 = _bandpass_sos(y48, 4000.0, 8000.0, SR)
    clk_by_hop_48 = {str(hm): _clock_texture_score(yb_48, hop=hs) for hm, hs in CLOCK_HOPS_MS}

    clk_by_hop_812 = None
    if sr_orig >= 44_100:
        yb_812 = _bandpass_sos(y48, 8000.0, 12000.0, SR)
        clk_by_hop_812 = {str(hm): _clock_texture_score(yb_812, hop=hs) for hm, hs in CLOCK_HOPS_MS}

    gci_r = float("nan")
    pause_grid = float("nan")
    if run_hsi:
        try:
            from xsr.hsi_v4 import (
                extract_f0_vuv_48k,
                measure_glottal_phase_and_crest,
                measure_pause_grid_coherence_and_breaths,
            )

            f0_hz, vuv = extract_f0_vuv_48k(y48, SR)
            gp = measure_glottal_phase_and_crest(y48, SR, f0_hz, vuv)
            gci_r = float(gp.get("glottal_phase_r", float("nan")))
            pg = measure_pause_grid_coherence_and_breaths(y48, SR)
            pause_grid = float(pg.get("pause_grid_coh_480_db", float("nan")))
        except Exception:
            pass

    return {
        "path": path_str,
        "sr_orig": int(sr_orig),
        "dur_s": dur_s,
        "clk_48": clk_by_hop_48,
        "clk_812": clk_by_hop_812,
        "gci_r": gci_r,
        "pause_grid": pause_grid,
    }


def evaluate_engine_audio(
    name: str,
    wav_paths: list[Path],
    *,
    workers: int = 8,
    max_clips: int = 100,
    jpc_joblib: Path | None = DEFAULT_JPC,
) -> dict[str, Any]:
    """Run full Tier A (universal 4-8 kHz) and conditional Tier B (44.1/48 kHz studio + JPC-frozen)."""
    paths = sorted(wav_paths)[:max_clips]
    if not paths:
        raise ValueError(f"No audio files for engine {name}")

    t0 = time.perf_counter()
    manifest_sha = _wav_manifest_sha256(paths)

    hsi_idxs = set(np.linspace(0, len(paths) - 1, min(24, len(paths)), dtype=int).tolist())
    tasks = [(str(p), i in hsi_idxs) for i, p in enumerate(paths)]

    if workers > 1 and len(tasks) >= 6:
        with ProcessPoolExecutor(max_workers=min(workers, 8)) as ex:
            clip_res = [r for r in ex.map(_analyze_single_clip_worker, tasks, chunksize=2) if r is not None]
    else:
        clip_res = [r for r in (_analyze_single_clip_worker(t) for t in tasks) if r is not None]

    if not clip_res:
        raise RuntimeError(f"All audio clips failed to load for {name}")

    native_sr = int(np.median([r["sr_orig"] for r in clip_res]))
    total_s = round(float(sum(r["dur_s"] for r in clip_res)), 2)

    clk_48_medians = {
        str(hm): round(float(np.median([r["clk_48"][str(hm)] for r in clip_res])), 5)
        for hm, _ in CLOCK_HOPS_MS
    }
    best_clk_hop_48 = max(clk_48_medians, key=lambda k: clk_48_medians[k])
    max_clock_s_4_8k = clk_48_medians[best_clk_hop_48]
    clock_s_4_8k = clk_48_medians["10.0"]

    gci_vals = [r["gci_r"] for r in clip_res if math.isfinite(r["gci_r"])]
    pg_vals = [r["pause_grid"] for r in clip_res if math.isfinite(r["pause_grid"])]
    gci_r_med = round(float(np.clip(np.median(gci_vals), 0.0, 1.0)), 4) if gci_vals else None
    pause_grid_db = round(max(0.0, float(np.median(pg_vals))), 3) if pg_vals else 0.0

    pool_paths = [Path(r["path"]) for r in clip_res[:60]]
    wavs_48: list[np.ndarray] = []
    for p in pool_paths:
        y, sro = sf.read(str(p), dtype="float64")
        if y.ndim > 1:
            y = y.mean(axis=1)
        if sro != SR:
            y = soxr.resample(y, sro, SR, quality="HQ").astype(np.float64)
        wavs_48.append(y)

    yb_48_list = [_bandpass_sos(w, 4000.0, 8000.0, SR) for w in wavs_48]
    env_48 = _envelope_prominence_analysis(yb_48_list[:48])

    tile_48_by_hop: dict[str, float] = {}
    for hm, hs in TILE_HOPS_MS:
        cap, _ = _tile_8pc_capture_for_hop(yb_48_list, hs)
        tile_48_by_hop[str(hm)] = round(cap, 2)
    best_tile_hop_48 = max(tile_48_by_hop, key=lambda k: tile_48_by_hop[k])
    tile_8pc_4_8k = tile_48_by_hop["10.0"]
    max_tile_8pc_4_8k = tile_48_by_hop[best_tile_hop_48]

    profile = _extract_fric_and_tract_profile(wavs_48)

    # Tier B — STRICTLY null whenever native_sr < 44100
    tier_b: dict[str, Any] | None = None
    if native_sr >= 44_100:
        yb_812_list = [_bandpass_sos(w, 8000.0, 12000.0, SR) for w in wavs_48]
        yb_1216_list = [_bandpass_sos(w, 12000.0, 16000.0, SR) for w in wavs_48]
        env_812 = _envelope_prominence_analysis(yb_812_list[:48])
        t812_10, _ = _tile_8pc_capture_for_hop(yb_812_list, HOP_10MS)
        t1216_10, _ = _tile_8pc_capture_for_hop(yb_1216_list, HOP_10MS)
        clk_812_10 = round(float(np.median([r["clk_812"]["10.0"] for r in clip_res if r["clk_812"]])), 5)

        jpc_mean = jpc_med = None
        if jpc_joblib and jpc_joblib.exists():
            try:
                from build_v5_refbank import score_wavs_jpc_frozen

                jr = score_wavs_jpc_frozen([str(p) for p in paths[:60]], jpc_joblib, workers=min(workers, 6))
                if math.isfinite(float(jr["p_human_mean"])):
                    jpc_mean = round(float(np.clip(jr["p_human_mean"], 0.0, 1.0)), 4)
                    jpc_med = round(float(np.clip(jr["p_human_median"], 0.0, 1.0)), 4)
            except Exception as exc:
                print(f"[eval] JPC-frozen warning for {name}: {exc}", flush=True)

        tier_b = {
            "tile_8pc_8_12k_pct": round(t812_10, 2),
            "tile_8pc_12_16k_pct": round(t1216_10, 2),
            "clock_s_8_12k": clk_812_10,
            "env_100hz_8_12k_db": env_812["env_100hz_db"],
            "jpc_frozen_p_human_mean": jpc_mean,
            "jpc_frozen_p_human_median": jpc_med,
        }

    elapsed_s = round(time.perf_counter() - t0, 2)
    print(
        f"[eval] {name:26s} n={len(clip_res):3d} sr={native_sr:5d} "
        f"maxEnv={env_48['max_env_prom_db']:5.2f}dB@{env_48['peak_env_freq_hz']:5.1f}Hz "
        f"maxClk={max_clock_s_4_8k:.4f}@{best_clk_hop_48}ms maxTile={max_tile_8pc_4_8k:5.2f}% "
        f"gciR={str(gci_r_med):>6s} ({elapsed_s:.1f}s)",
        flush=True,
    )

    return {
        "n_utts": len(clip_res),
        "total_audio_sec": total_s,
        "native_sr_hz": native_sr,
        "wav_manifest_sha256": manifest_sha,
        "tier_a": {
            "clock_s_10ms": clock_s_4_8k,
            "max_clock_s_hop_sweep": max_clock_s_4_8k,
            "worst_clock_hop_ms": float(best_clk_hop_48),
            "env_100hz_db": env_48["env_100hz_db"],
            "env_200hz_db": env_48["env_200hz_db"],
            "env_300hz_db": env_48["env_300hz_db"],
            "max_env_prom_db_60_250hz": env_48["max_env_prom_db"],
            "peak_env_freq_hz": env_48["peak_env_freq_hz"],
            "tile_8pc_10ms_pct": tile_8pc_4_8k,
            "max_tile_8pc_hop_sweep_pct": max_tile_8pc_4_8k,
            "fric_erb_dist": 0.0,
            "tract_slope_dist": 0.0,
            "gci_r_med": gci_r_med,
            "pause_grid_db": pause_grid_db,
        },
        "tier_b": tier_b,
        "profile": profile,
        "diagnostics": {
            "clock_by_hop_4_8k": clk_48_medians,
            "tile_by_hop_4_8k": tile_48_by_hop,
            "best_tile_hop_ms": float(best_tile_hop_48),
        },
    }


def compute_hpl_v5_superloss_v1(ta: dict[str, Any], utmos22_mean: float | None) -> tuple[float, dict[str, float]]:
    """Exact `xsr.hpl_v5_superloss/v1` formula from `benchmarks/v5/README.md`."""
    t_tile = max(0.0, (float(ta["max_tile_8pc_hop_sweep_pct"]) - 17.5) / 25.0)
    t_env = max(0.0, (float(ta["max_env_prom_db_60_250hz"]) - 1.5) / 4.0)
    t_clk = max(0.0, (float(ta["max_clock_s_hop_sweep"]) - 0.016) / 0.030)
    t_fric = max(0.0, float(ta["fric_erb_dist"]))
    t_tract = max(0.0, float(ta["tract_slope_dist"]))
    t_utmos = max(0.0, (4.35 - float(utmos22_mean)) / 0.80) if (utmos22_mean is not None and math.isfinite(float(utmos22_mean))) else 0.0

    score = (
        0.25 * t_tile
        + 0.25 * t_env
        + 0.15 * t_clk
        + 0.12 * t_fric
        + 0.08 * t_tract
        + 0.15 * t_utmos
    )
    terms = {
        "term_tile": round(0.25 * t_tile, 4),
        "term_env_clock": round(0.25 * t_env, 4),
        "term_cyc_clock": round(0.15 * t_clk, 4),
        "term_fric_erb": round(0.12 * t_fric, 4),
        "term_tract": round(0.08 * t_tract, 4),
        "term_utmos": round(0.15 * t_utmos, 4),
    }
    return round(max(0.0, score), 4), terms


# ---------------------------------------------------------------------------
# Metadata / Timing / WER Joiners
# ---------------------------------------------------------------------------

def _map_hw_class(raw: str | None, host_cpu: str = "") -> str:
    r = (raw or "").lower()
    if r in ("ground_truth", "human"):
        return "ground_truth"
    if "mlx" in r or "metal" in r:
        return "gpu_metal"
    if "gpu" in r or "cuda" in r:
        return "gpu_cuda"
    return "cpu_1core"


def load_cached_scored_metadata() -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    files = [
        Path("/mnt/xbabe3-external/xsr/bench/results_m4max_cased/scored_dev_clean100_cased.json"),
        Path("/mnt/xbabe3-external/xsr/bench/results_m4max_cased/scored_qwen3_mlx_extra.json"),
        Path("/mnt/xbabe3-external/xsr/bench/results_gpu/scored_kokoro_rtx4090.json"),
        Path("/mnt/xbabe3-external/xsr/bench/results_gpu/scored_soprano_rtx3090.json"),
    ]
    for fp in files:
        if not fp.exists():
            continue
        data = json.loads(fp.read_text(encoding="utf-8"))
        for r in data.get("results", []):
            meta = r.get("meta", {})
            eng = meta.get("engine")
            if not eng or meta.get("suite") != "dev_clean100_cased":
                continue
            timing = r.get("timing", {})
            wer_d = r.get("whisper_turbo_norm") or {}
            host = meta.get("host", {})
            host_dev = host.get("cpu_model") or host.get("gpu_model") or "Apple M4 Max"
            hw = _map_hw_class(meta.get("hardware_class"), host_dev)
            if eng == "qwen3_tts_06b_mlx":
                hw = "gpu_metal"
                host_dev = "Apple M4 Max (MLX)"
            elif eng == "kokoro_82m_gpu":
                hw = "gpu_cuda"
                host_dev = "NVIDIA RTX 4090"
            elif eng == "soprano_1_1_gpu":
                hw = "gpu_cuda"
                host_dev = "NVIDIA RTX 3090"

            def _pos_or_none(v: Any) -> float | None:
                if v is None:
                    return None
                fv = float(v)
                return round(fv, 3) if fv > 0 else None

            out[eng] = {
                "source_receipt_path": str(fp),
                "performance": {
                    "hardware_class": hw,
                    "host_device": host_dev,
                    "threads": int(host.get("threads", 1)) if hw == "cpu_1core" else None,
                    "streaming": bool(meta.get("streaming", False)),
                    "rtfx_med": _pos_or_none(timing.get("rtfx_median") or timing.get("rtfx_pooled")),
                    "rtfx_pooled": _pos_or_none(timing.get("rtfx_pooled") or timing.get("rtfx_median")),
                    "ttfb_ms_med": round(float(timing["ttfb_p50_ms"]), 2) if timing.get("ttfb_p50_ms") is not None else None,
                    "lead_silence_ms_med": round(float(timing["lead_silence_p50_ms"]), 2) if timing.get("lead_silence_p50_ms") is not None else None,
                    "true_ttfa_ms_med": round(float(timing["true_ttfa_p50_ms"]), 2) if timing.get("true_ttfa_p50_ms") is not None else None,
                    "peak_rss_mb": round(float(timing["peak_rss_mb"]), 1) if timing.get("peak_rss_mb") is not None else None,
                    "artifact_mb": round(float(meta.get("artifact_mb") or timing.get("artifact_mb") or 0.0), 2),
                },
                "wer_pct": round(float(wer_d["wer_pct"]), 3) if wer_d.get("wer_pct") is not None else None,
                "wer_judge": data.get("primary_judge", "openai/whisper-large-v3-turbo"),
            }
    return out


def load_new_bench_metadata(results_dir: Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    if not results_dir.exists():
        return out
    for sp in sorted(results_dir.glob("*__summary.json")):
        try:
            d = json.loads(sp.read_text(encoding="utf-8"))
        except Exception:
            continue
        meta = d.get("meta", {})
        timing = d.get("timing", {})
        eng = meta.get("engine")
        if not eng:
            continue
        host = meta.get("host", {})
        host_dev = f"{host.get('hostname', '')} ({host.get('cpu_model', 'x86_64')})".strip()

        def _pos_or_none(v: Any) -> float | None:
            if v is None:
                return None
            fv = float(v)
            return round(fv, 3) if fv > 0 else None

        out[eng] = {
            "source_receipt_path": str(sp),
            "performance": {
                "hardware_class": "cpu_1core",
                "host_device": host_dev,
                "threads": 1,
                "streaming": bool(meta.get("streaming", False)),
                "rtfx_med": _pos_or_none(timing.get("rtfx_median") or timing.get("rtfx_pooled")),
                "rtfx_pooled": _pos_or_none(timing.get("rtfx_pooled") or timing.get("rtfx_median")),
                "ttfb_ms_med": round(float(timing["ttfb_p50_ms"]), 2) if timing.get("ttfb_p50_ms") is not None else None,
                "lead_silence_ms_med": round(float(timing["lead_silence_p50_ms"]), 2) if timing.get("lead_silence_p50_ms") is not None else None,
                "true_ttfa_ms_med": round(float(timing["true_ttfa_p50_ms"]), 2) if timing.get("true_ttfa_p50_ms") is not None else None,
                "peak_rss_mb": round(float(timing["peak_rss_mb"]), 1) if timing.get("peak_rss_mb") is not None else None,
                "artifact_mb": round(float(meta.get("artifact_mb") or timing.get("artifact_mb") or 0.0), 2),
            },
        }
    return out


def discover_default_engines() -> list[dict[str, Any]]:
    engines: list[dict[str, Any]] = []

    # 1. Real Humans (2 independent corpora)
    jenny_dir = Path("/mnt/xbabe3-external/xsr/v5_studio/cache/wav48/test")
    if jenny_dir.exists():
        engines.append({
            "engine_id": "real_human_jenny_l0_48k",
            "wav_dir": str(jenny_dir),
            "glob": "*.flac",
            "is_human": True,
        })
    libri_dir = BENCH_ROOT / "wavs" / "human_librittsr_24k"
    if libri_dir.exists():
        engines.append({
            "engine_id": "real_human_librittsr_24k",
            "wav_dir": str(libri_dir),
            "glob": "*.wav",
            "is_human": True,
        })

    # 2. XSR Lineage + Stage 1B Preview (pick newest available round r3 > r2 > r1 > r0)
    for rtag, sdir in [
        ("r3", Path("/mnt/xbabe3-external/xsr/v5_studio/runs/s1b_diloco/audit_r3/s0")),
        ("r2", Path("/mnt/xbabe3-external/xsr/v5_studio/runs/s1b_diloco/audit_r2/s0")),
        ("r1", Path("/mnt/xbabe3-external/xsr/v5_studio/runs/s1b_diloco/audit_r1/s0")),
        ("r0", Path("/mnt/xbabe3-external/xsr/v5_studio/eval_s1b_r0_audit/s0")),
    ]:
        if sdir.exists() and any(sdir.glob("*.wav")):
            engines.append({
                "engine_id": "xsr_v5_s1b_preview",
                "wav_dir": str(sdir),
                "glob": "*.wav",
                "is_human": False,
                "note_override": f"Stage 1B {rtag.upper()} NSF_VOCOS_48K_V5 copy-synth preview on Jenny dev; acoustic E2E & Stage 5 Pure-Rust INT8 export pending.",
            })
            break

    for eid in ("xsr_v4_0_0", "xsr_v3_0_0"):
        wd = BENCH_ROOT / "wavs" / eid
        if wd.exists() and any(wd.glob("*.wav")):
            engines.append({"engine_id": eid, "wav_dir": str(wd), "glob": "*.wav", "is_human": False})

    # 3. Cached Open-Source Competitors
    cached_dirs = [
        ("kokoro_82m", "/mnt/xbabe3-external/xsr/bench/wavs_m4max_cased/kokoro_82m/dev_clean100_cased"),
        ("kokoro_82m_gpu", "/mnt/xbabe3-external/xsr/bench/wavs_gpu/kokoro_82m_gpu/dev_clean100_cased"),
        ("piper_vits", "/mnt/xbabe3-external/xsr/bench/wavs_m4max_cased/piper_vits/dev_clean100_cased"),
        ("kitten_nano", "/mnt/xbabe3-external/xsr/bench/wavs_m4max_cased/kitten_nano/dev_clean100_cased"),
        ("supertonic_3", "/mnt/xbabe3-external/xsr/bench/wavs_m4max_cased/supertonic_3/dev_clean100_cased"),
        ("qwen3_tts_06b_mlx", "/mnt/xbabe3-external/xsr/bench/wavs_m4max_cased/qwen3_tts_06b_mlx/dev_clean100_cased"),
        ("soprano_1_1_gpu", "/mnt/xbabe3-external/xsr/bench/wavs_gpu/soprano_1_1_gpu/dev_clean100_cased"),
        ("phonon_31m", "/mnt/xbabe3-external/xsr/bench/wavs_m4max_cased/phonon_31m/dev_clean100_cased"),
        ("nano_edge_v23", "/mnt/xbabe3-external/xsr/bench/wavs_m4max_cased/nano_edge_v23/dev_clean100_cased"),
        ("pivo_1_4m", "/mnt/xbabe3-external/xsr/bench/wavs_m4max_cased/pivo_1_4m/dev_clean100_cased"),
    ]
    for eid, wd in cached_dirs:
        if os.path.isdir(wd) and any(Path(wd).glob("*.wav")):
            engines.append({"engine_id": eid, "wav_dir": wd, "glob": "*.wav", "is_human": False})

    # 4. Newly Synthesized CPU Open-Source Models
    seen = {e["engine_id"] for e in engines} | {"human_librittsr_24k"}
    wav_root = BENCH_ROOT / "wavs"
    if wav_root.exists():
        for d in sorted(wav_root.iterdir()):
            if not d.is_dir() or d.name in seen:
                continue
            if len(list(d.glob("*.wav"))) >= 8:
                engines.append({"engine_id": d.name, "wav_dir": str(d), "glob": "*.wav", "is_human": False})
                seen.add(d.name)
    return engines


def build_schema_entry(
    engine_id: str,
    ev: dict[str, Any],
    *,
    cached_meta: dict[str, Any],
    new_meta: dict[str, Any],
    utmos_map: dict[str, Any],
    wer_map: dict[str, Any],
    git_sha: str,
    measured_utc: str,
    note_override: str = "",
    custom_overrides: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, float]]:
    """Build a strict `xsr.tts_benchmark_entry/v5` entry + term breakdown."""
    cat_info = ENGINE_CATALOG.get(engine_id, {})
    co = custom_overrides or {}

    display_name = co.get("display_name") or cat_info.get("display_name") or engine_id
    category = co.get("category") or cat_info.get("category") or "oss_cpu"
    panel_name = co.get("panel_name") or cat_info.get("panel_name") or "dev_clean100_cased"

    arch = dict(cat_info.get("architecture") or {
        "family": "Open-Source Neural TTS",
        "vocoder_type": f"Neural Vocoder ({ev['native_sr_hz']/1000:.1f} kHz)",
        "params_m": None,
        "precision": "FP32",
        "license": "unknown",
        "source_id": engine_id,
    })

    # Performance resolution: cached -> new -> catalog perf_override -> custom_overrides
    perf = {
        "hardware_class": "cpu_1core",
        "host_device": f"{platform.node()} (CPU 1T)",
        "threads": 1,
        "streaming": False,
        "rtfx_med": None,
        "rtfx_pooled": None,
        "ttfb_ms_med": None,
        "lead_silence_ms_med": None,
        "true_ttfa_ms_med": None,
        "peak_rss_mb": None,
        "artifact_mb": None,
    }
    src_receipt = ev.get("wav_dir", "")
    if engine_id in cached_meta:
        perf.update(cached_meta[engine_id]["performance"])
        src_receipt = cached_meta[engine_id]["source_receipt_path"]
    if engine_id in new_meta:
        perf.update(new_meta[engine_id]["performance"])
        src_receipt = new_meta[engine_id]["source_receipt_path"]
    if cat_info.get("perf_override"):
        perf.update(cat_info["perf_override"])
    for k in ("rtfx_med", "rtfx_pooled", "ttfb_ms_med", "lead_silence_ms_med", "true_ttfa_ms_med", "peak_rss_mb", "artifact_mb"):
        if co.get(k) is not None:
            perf[k] = co[k]

    # Perceptual (UTMOS22 + WER)
    # Match aliases (e.g. human_jenny_l0_48k -> real_human_jenny_l0_48k, xsr_v5_s1b_r2_preview -> xsr_v5_s1b_preview)
    u_key_cands = [engine_id]
    if engine_id == "real_human_jenny_l0_48k":
        u_key_cands.append("human_jenny_l0_48k")
    elif engine_id == "real_human_librittsr_24k":
        u_key_cands.append("human_librittsr_24k")
    elif engine_id == "xsr_v5_s1b_preview":
        u_key_cands.extend(["xsr_v5_s1b_r3_preview", "xsr_v5_s1b_r2_preview", "xsr_v5_s1b_r1_preview"])

    u_rec: dict[str, Any] = {}
    for uk in u_key_cands:
        if uk in utmos_map:
            u_rec = utmos_map[uk]
            break

    w_rec: dict[str, Any] = {}
    for wk in u_key_cands:
        if wk in wer_map:
            w_rec = wer_map[wk]
            break

    def _clamp_mos(v: Any) -> float | None:
        if v is None or not math.isfinite(float(v)):
            return None
        return round(float(np.clip(float(v), 1.0, 5.0)), 4)

    utmos_mean = _clamp_mos(co["utmos22_mean"]) if co.get("utmos22_mean") is not None else _clamp_mos(u_rec.get("utmos22_mean"))
    utmos_med = _clamp_mos(co["utmos22_median"]) if co.get("utmos22_median") is not None else _clamp_mos(u_rec.get("utmos22_median"))
    utmos_p10 = _clamp_mos(u_rec.get("utmos22_p10"))
    utmos_max = _clamp_mos(u_rec.get("utmos22_max"))

    wer_pct = None
    wer_judge = None
    if co.get("wer_pct") is not None:
        wer_pct = round(float(np.clip(co["wer_pct"], 0.0, 100.0)), 3)
        wer_judge = co.get("wer_judge", "mobiuslabsgmbh/faster-whisper-large-v3-turbo")
    elif w_rec.get("wer_pct") is not None:
        wer_pct = round(float(np.clip(w_rec["wer_pct"], 0.0, 100.0)), 3)
        wer_judge = w_rec.get("wer_judge", "mobiuslabsgmbh/faster-whisper-large-v3-turbo")
    elif engine_id in cached_meta and cached_meta[engine_id].get("wer_pct") is not None:
        wer_pct = cached_meta[engine_id]["wer_pct"]
        wer_judge = cached_meta[engine_id].get("wer_judge", "openai/whisper-large-v3-turbo")

    ta = ev["tier_a"]
    comp_score, terms = compute_hpl_v5_superloss_v1(ta, utmos_mean)

    # Strictly enforce tier_b = null when native_sr_hz < 44100
    tb = ev["tier_b"] if ev["native_sr_hz"] >= 44_100 else None

    entry = {
        "schema_version": "xsr.tts_benchmark_entry/v5",
        "engine_id": engine_id,
        "display_name": display_name,
        "category": category,
        "architecture": arch,
        "audio_format": {
            "native_sr_hz": int(ev["native_sr_hz"]),
            "panel_name": panel_name,
            "n_utts": int(ev["n_utts"]),
            "total_audio_sec": float(ev["total_audio_sec"]),
        },
        "performance": perf,
        "v5_super_loss": {
            "formula_version": FORMULA_VERSION,
            "composite_score": comp_score,
            "tier_a_common_band_4_8k": ta,
            "tier_b_studio_fullband": tb,
        },
        "perceptual": {
            "utmos22_mean": utmos_mean,
            "utmos22_median": utmos_med,
            "utmos22_p10": utmos_p10,
            "utmos22_max": utmos_max,
            "wer_pct": wer_pct,
            "wer_judge": wer_judge,
        },
        "provenance": {
            "measured_utc": measured_utc,
            "git_sha": git_sha,
            "host_os_arch": f"{platform.system()}/{platform.machine()}",
            "source_receipt_path": str(src_receipt),
            "wav_manifest_sha256": ev["wav_manifest_sha256"],
            "notes": note_override or f"Evaluated on {ev['n_utts']} clips ({ev['total_audio_sec']:.1f}s) with CPU-only v5 Super-Loss evaluator.",
        },
    }
    return entry, terms


def log_entries_to_ledger(entries: list[dict[str, Any]], db_path: Path) -> int:
    if not db_path.exists():
        return 0
    con = sqlite3.connect(str(db_path))
    cur = con.cursor()
    cols = [r[1] for r in cur.execute("PRAGMA table_info(runs)").fetchall()]
    if not cols:
        con.close()
        return 0
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    n_ins = 0
    for e in entries:
        ta = e["v5_super_loss"]["tier_a_common_band_4_8k"]
        tb = e["v5_super_loss"]["tier_b_studio_fullband"] or {}
        pc = e["perceptual"]
        pf = e["performance"]
        run_id = f"comp_v5_superloss__{e['engine_id']}"
        row_data = {
            "run_id": run_id,
            "created_at": ts,
            "git_sha": e.get("provenance", {}).get("git_sha", ""),
            "stage": "competitor_v5_superloss",
            "arm": e["engine_id"],
            "step": 0,
            "tile_8pc_4_8k": ta["tile_8pc_10ms_pct"],
            "tile_8pc_8_12k": tb.get("tile_8pc_8_12k_pct"),
            "tile_8pc_12_16k": tb.get("tile_8pc_12_16k_pct"),
            "clock_s_4_8k": ta["clock_s_10ms"],
            "clock_s_8_12k": tb.get("clock_s_8_12k"),
            "env_prom_100hz_4_8k": ta["env_100hz_db"],
            "env_prom_100hz_8_12k": tb.get("env_100hz_8_12k_db"),
            "utmos_test": pc.get("utmos22_mean"),
            "wer_test_pct": pc.get("wer_pct"),
            "rtfx_1core": pf.get("rtfx_med"),
            "first_pcm_ms": pf.get("true_ttfa_ms_med"),
            "notes": f"{e['display_name']} | L_v5_super={e['v5_super_loss']['composite_score']}",
            "extra_json": json.dumps({
                "category": e["category"],
                "native_sr_hz": e["audio_format"]["native_sr_hz"],
                "n_utts": e["audio_format"]["n_utts"],
                "composite_score": e["v5_super_loss"]["composite_score"],
                "max_env_prom_db_60_250hz": ta["max_env_prom_db_60_250hz"],
                "peak_env_freq_hz": ta["peak_env_freq_hz"],
                "max_clock_s_hop_sweep": ta["max_clock_s_hop_sweep"],
                "max_tile_8pc_hop_sweep_pct": ta["max_tile_8pc_hop_sweep_pct"],
                "fric_erb_dist": ta["fric_erb_dist"],
                "tract_slope_dist": ta["tract_slope_dist"],
                "jpc_frozen_p_human_mean": tb.get("jpc_frozen_p_human_mean"),
            }),
        }
        valid_cols = [c for c in row_data if c in cols]
        placeholders = ",".join("?" for _ in valid_cols)
        cur.execute(
            f"INSERT OR REPLACE INTO runs ({','.join(valid_cols)}) VALUES ({placeholders})",
            [row_data[c] for c in valid_cols],
        )
        n_ins += 1
    con.commit()
    con.close()
    return n_ins


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-json", default=str(DEFAULT_RECEIPT))
    ap.add_argument("--engines-dir", default=str(DEFAULT_ENGINES_DIR))
    ap.add_argument("--utmos-json", default=str(BENCH_ROOT / "utmos22_scores.json"))
    ap.add_argument("--wer-json", default=str(BENCH_ROOT / "wer_scores.json"))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--max-clips", type=int, default=100)
    ap.add_argument("--jpc-joblib", default=str(DEFAULT_JPC))
    ap.add_argument("--log-ledger", action="store_true")
    ap.add_argument("--ledger-db", default=str(DEFAULT_LEDGER))
    ap.add_argument("--validate", action="store_true", help="Run benchmarks/v5/validate_benchmarks.py --strict after writing")
    # Incremental single-engine drop-in mode (e.g. for Stage 5 XSR v5.0.0 INT8)
    ap.add_argument("--add-engine", default="", help="Engine ID (^[a-z0-9_]+$) to add/update")
    ap.add_argument("--add-dir", default="", help="Directory of WAV/FLAC files for --add-engine")
    ap.add_argument("--add-label", default="")
    ap.add_argument("--add-category", default="xsr", choices=["real_human", "xsr", "oss_cpu", "oss_gpu"])
    ap.add_argument("--add-timing-json", default="")
    ap.add_argument("--add-utmos", type=float, default=None)
    ap.add_argument("--add-wer", type=float, default=None)
    ap.add_argument("--add-rtfx", type=float, default=None)
    ap.add_argument("--add-ttfa", type=float, default=None)
    ap.add_argument("--add-mb", type=float, default=None)
    args = ap.parse_args()

    out_json = Path(args.out_json)
    engines_dir = Path(args.engines_dir)
    engines_dir.mkdir(parents=True, exist_ok=True)
    jpc_path = Path(args.jpc_joblib) if args.jpc_joblib else None
    git_sha = _git_sha()
    measured_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    utmos_map = json.loads(Path(args.utmos_json).read_text(encoding="utf-8")) if (args.utmos_json and Path(args.utmos_json).exists()) else {}
    wer_map = json.loads(Path(args.wer_json).read_text(encoding="utf-8")) if (args.wer_json and Path(args.wer_json).exists()) else {}
    cached_meta = load_cached_scored_metadata()
    new_meta = load_new_bench_metadata(BENCH_ROOT / "results")

    # Incremental single-engine mode
    if args.add_engine:
        if not args.add_dir or not os.path.isdir(args.add_dir):
            raise SystemExit("--add-engine requires a valid --add-dir")
        if not out_json.exists():
            raise SystemExit(f"Existing master receipt required at {out_json} for human reference profiles")
        receipt = json.loads(out_json.read_text(encoding="utf-8"))
        human_profiles = list(receipt.get("human_reference_profiles", {}).values())
        wavs = sorted(list(Path(args.add_dir).glob("*.wav")) + list(Path(args.add_dir).glob("*.flac")))
        ev = evaluate_engine_audio(args.add_engine, wavs, workers=args.workers, max_clips=args.max_clips, jpc_joblib=jpc_path)
        ev["wav_dir"] = args.add_dir
        fric_d, tract_d = _compute_human_profile_distances(ev["profile"], human_profiles)
        ev["tier_a"]["fric_erb_dist"] = fric_d
        ev["tier_a"]["tract_slope_dist"] = tract_d

        co: dict[str, Any] = {
            "display_name": args.add_label or args.add_engine,
            "category": args.add_category,
            "utmos22_mean": args.add_utmos,
            "utmos22_median": args.add_utmos,
            "wer_pct": args.add_wer,
            "rtfx_med": args.add_rtfx,
            "rtfx_pooled": args.add_rtfx,
            "true_ttfa_ms_med": args.add_ttfa,
            "ttfb_ms_med": args.add_ttfa,
            "artifact_mb": args.add_mb,
        }
        if args.add_timing_json and Path(args.add_timing_json).exists():
            td = json.loads(Path(args.add_timing_json).read_text(encoding="utf-8"))
            tm = td.get("timing", {})
            co.setdefault("rtfx_med", tm.get("rtfx_median"))
            co.setdefault("rtfx_pooled", tm.get("rtfx_pooled"))
            co.setdefault("true_ttfa_ms_med", tm.get("true_ttfa_p50_ms"))
            co.setdefault("peak_rss_mb", tm.get("peak_rss_mb"))
            co.setdefault("artifact_mb", td.get("meta", {}).get("artifact_mb"))

        entry, terms = build_schema_entry(
            args.add_engine,
            ev,
            cached_meta=cached_meta,
            new_meta=new_meta,
            utmos_map=utmos_map,
            wer_map=wer_map,
            git_sha=git_sha,
            measured_utc=measured_utc,
            custom_overrides=co,
        )
        ep = engines_dir / f"{args.add_engine}.json"
        ep.write_text(json.dumps(entry, indent=2) + "\n", encoding="utf-8")
        print(f"[eval] Wrote schema entry -> {ep}")

        # Update master diagnostic receipt
        receipt["entries"] = [r for r in receipt.get("entries", []) if r["engine_id"] != args.add_engine]
        receipt["entries"].append({"engine_id": args.add_engine, "entry": entry, "terms": terms, "diagnostics": ev["diagnostics"]})
        receipt["updated_utc"] = measured_utc
        out_json.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")

        if args.log_ledger:
            log_entries_to_ledger([entry], Path(args.ledger_db))
        if args.validate:
            subprocess.run([sys.executable, str(REPO_ROOT / "benchmarks" / "v5" / "validate_benchmarks.py"), "--strict"], check=True)
        return

    # Full fleet evaluation
    specs = discover_default_engines()
    print(f"[eval] Discovered {len(specs)} systems for v5 Super-Loss evaluation", flush=True)
    evals: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for sp in specs:
        eid = sp["engine_id"]
        wd = Path(sp["wav_dir"])
        wavs = sorted(wd.glob(sp.get("glob", "*.wav")))
        if not wavs:
            continue
        ev = evaluate_engine_audio(eid, wavs, workers=args.workers, max_clips=args.max_clips, jpc_joblib=jpc_path)
        ev["wav_dir"] = str(wd)
        evals.append((sp, ev))

    # Build human reference profiles from BOTH independent real human corpora
    human_profiles_map = {sp["engine_id"]: ev["profile"] for sp, ev in evals if sp["is_human"]}
    human_profiles = list(human_profiles_map.values())

    entries: list[dict[str, Any]] = []
    diag_records: list[dict[str, Any]] = []
    for sp, ev in evals:
        eid = sp["engine_id"]
        fric_d, tract_d = _compute_human_profile_distances(ev["profile"], human_profiles)
        ev["tier_a"]["fric_erb_dist"] = fric_d
        ev["tier_a"]["tract_slope_dist"] = tract_d

        entry, terms = build_schema_entry(
            eid,
            ev,
            cached_meta=cached_meta,
            new_meta=new_meta,
            utmos_map=utmos_map,
            wer_map=wer_map,
            git_sha=git_sha,
            measured_utc=measured_utc,
            note_override=sp.get("note_override", ""),
        )
        entries.append(entry)
        diag_records.append({
            "engine_id": eid,
            "entry": entry,
            "terms": terms,
            "diagnostics": ev["diagnostics"],
        })
        ep = engines_dir / f"{eid}.json"
        ep.write_text(json.dumps(entry, indent=2) + "\n", encoding="utf-8")

    # Human Calibration Gate
    human_entries = [e for e in entries if e["category"] == "real_human"]
    human_gate = {
        "n_human_corpora": len(human_entries),
        "humans": {
            e["engine_id"]: {
                "max_env_prom_db_60_250hz": e["v5_super_loss"]["tier_a_common_band_4_8k"]["max_env_prom_db_60_250hz"],
                "max_tile_8pc_hop_sweep_pct": e["v5_super_loss"]["tier_a_common_band_4_8k"]["max_tile_8pc_hop_sweep_pct"],
                "composite_score": e["v5_super_loss"]["composite_score"],
            }
            for e in human_entries
        },
        "pass": all(
            e["v5_super_loss"]["tier_a_common_band_4_8k"]["max_env_prom_db_60_250hz"] < 3.5
            and e["v5_super_loss"]["tier_a_common_band_4_8k"]["max_tile_8pc_hop_sweep_pct"] < 21.0
            and e["v5_super_loss"]["composite_score"] <= 0.25
            for e in human_entries
        ),
    }

    receipt = {
        "schema": "xsr.competitor_v5_superloss_receipt/v2",
        "formula_version": FORMULA_VERSION,
        "created_utc": measured_utc,
        "git_sha": git_sha,
        "n_engines": len(entries),
        "human_calibration_gate": human_gate,
        "human_reference_profiles": human_profiles_map,
        "entries": diag_records,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(f"[eval] Wrote {len(entries)} entries to {engines_dir} and master receipt -> {out_json}", flush=True)
    print(f"[eval] Human Calibration Gate: {json.dumps(human_gate)}", flush=True)

    if args.log_ledger:
        n_l = log_entries_to_ledger(entries, Path(args.ledger_db))
        print(f"[ledger] Upserted {n_l} rows -> {args.ledger_db}", flush=True)

    if args.validate:
        subprocess.run([sys.executable, str(REPO_ROOT / "benchmarks" / "v5" / "validate_benchmarks.py"), "--strict"], check=True)


if __name__ == "__main__":
    main()
