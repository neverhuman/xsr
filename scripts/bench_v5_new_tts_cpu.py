#!/usr/bin/env python3
"""Distributed 1-Core CPU TTS Competitor Synthesizer & Timer (`bench_v5_new_tts_cpu.py`).

Strictly enforces ZERO GPU/MPS contention and 1-core CPU pinning:
  - CUDA_VISIBLE_DEVICES=""
  - OMP_NUM_THREADS=1, MKL_NUM_THREADS=1, OPENBLAS_NUM_THREADS=1, ORT_NUM_THREADS=1
  - torch.set_num_threads(1), torch.set_num_interop_threads(1)
  - sherpa_onnx num_threads=1

Synthesizes prompts from `dev_clean100_cased_prompts.json` and writes:
  - WAVs to `<out_dir>/wavs/<engine>/<uid>.wav`
  - Timing JSONL to `<out_dir>/results/<engine>__dev_clean100_cased.jsonl`
  - Timing summary JSON to `<out_dir>/results/<engine>__summary.json`

Usage:
  CUDA_VISIBLE_DEVICES="" python3 scripts/bench_v5_new_tts_cpu.py \
      --engine mms_tts \
      --prompts /path/to/dev_clean100_cased_prompts.json \
      --out-dir /path/to/out \
      --cache-dir /path/to/cache \
      --max-utts 100
"""
from __future__ import annotations

import os

# STRICT ZERO-GPU & 1-CORE PINNING BEFORE ANY ML LIBRARY IMPORT
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["ORT_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["RAYON_NUM_THREADS"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["USE_TF"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import argparse
import glob
import json
import math
import platform
import resource
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np
import soundfile as sf


def _host_info() -> dict[str, Any]:
    cpu_model = platform.processor() or "unknown"
    try:
        if os.path.exists("/proc/cpuinfo"):
            for line in open("/proc/cpuinfo", encoding="utf-8", errors="ignore"):
                if "model name" in line:
                    cpu_model = line.split(":", 1)[1].strip()
                    break
        elif platform.system() == "Darwin":
            cpu_model = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    except Exception:
        pass
    return {
        "hostname": platform.node(),
        "os": platform.system(),
        "arch": platform.machine(),
        "cpu_model": cpu_model,
        "python": platform.python_version(),
        "threads": 1,
    }


def _peak_rss_mb() -> float:
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # Linux returns KiB, macOS returns bytes
    if platform.system() == "Darwin":
        return round(ru / (1024.0 * 1024.0), 2)
    return round(ru / 1024.0, 2)


def _dir_size_mb(path: Path) -> float:
    if not path.exists():
        return 0.0
    if path.is_file():
        return round(path.stat().st_size / (1024.0 * 1024.0), 2)
    tot = 0
    for p in path.rglob("*"):
        if p.is_file():
            try:
                tot += p.stat().st_size
            except OSError:
                pass
    return round(tot / (1024.0 * 1024.0), 2)


def _audio_metrics(y: np.ndarray, sr: int) -> dict[str, Any]:
    y = np.asarray(y, dtype=np.float32)
    if y.ndim > 1:
        y = y.mean(axis=1)
    n = len(y)
    if n == 0:
        return {
            "audio_dur_s": 0.0,
            "lead_silence_ms": 0.0,
            "rms_dbfs": -120.0,
            "peak_amp": 0.0,
            "clipping_pct": 0.0,
            "dead_silence": True,
        }
    peak = float(np.max(np.abs(y)))
    rms = float(np.sqrt(np.mean(y * y) + 1e-16))
    rms_dbfs = round(20.0 * math.log10(max(rms, 1e-12)), 2)
    clip_pct = round(100.0 * float(np.mean(np.abs(y) >= 0.999)), 4)
    dead = rms < 1e-4 or n < int(0.05 * sr)
    # Leading silence via 5 ms RMS windows
    win = max(1, int(round(sr * 0.005)))
    thr = max(1e-3, 0.01 * peak)
    lead_ms = 0.0
    if peak >= 1e-4:
        n_w = n // win
        for i in range(n_w):
            w_rms = float(np.sqrt(np.mean(y[i * win : (i + 1) * win] ** 2)))
            if w_rms >= thr:
                lead_ms = round(i * 5.0, 2)
                break
        else:
            lead_ms = round(n_w * 5.0, 2)
    return {
        "audio_dur_s": round(n / float(sr), 4),
        "lead_silence_ms": lead_ms,
        "rms_dbfs": rms_dbfs,
        "peak_amp": round(peak, 4),
        "clipping_pct": clip_pct,
        "dead_silence": dead,
    }


def _configure_torch_1core() -> None:
    import torch

    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass


def _download_file(url: str, dst: Path) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.stat().st_size > 1024:
        return dst
    tmp = dst.with_suffix(dst.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "xsr-bench/5.0"})
    with urllib.request.urlopen(req, timeout=180) as resp, open(tmp, "wb") as f:
        shutil.copyfileobj(resp, f)
    tmp.replace(dst)
    return dst


def _download_and_extract_tar(url: str, cache_dir: Path, expected_subdir: str) -> Path:
    target = cache_dir / expected_subdir
    if target.exists() and any(target.iterdir()):
        return target
    arc_name = url.rstrip("/").split("/")[-1]
    arc_path = cache_dir / arc_name
    _download_file(url, arc_path)
    with tarfile.open(arc_path, "r:*") as tf:
        tf.extractall(path=cache_dir)
    try:
        arc_path.unlink()
    except OSError:
        pass
    return target


def _hf_model_dir_size_mb(repo_id: str, cache_dir: Path) -> float:
    safe = "models--" + repo_id.replace("/", "--")
    for base in [cache_dir / "hf" / "hub", cache_dir / "hub", Path(os.environ.get("HF_HOME", "")) / "hub"]:
        p = base / safe
        if p.exists():
            return _dir_size_mb(p)
    return 0.0


# ---------------------------------------------------------------------------
# Engine Builders: each returns (synth_fn, meta_dict)
# synth_fn(text: str) -> (np.ndarray float32 mono, int sr)
# ---------------------------------------------------------------------------

def _build_mms_tts(cache_dir: Path) -> tuple[Callable[[str], tuple[np.ndarray, int]], dict[str, Any]]:
    _configure_torch_1core()
    import torch
    from transformers import AutoTokenizer, VitsModel

    repo = "facebook/mms-tts-eng"
    tok = AutoTokenizer.from_pretrained(repo)
    model = VitsModel.from_pretrained(repo).to("cpu").eval()
    sr = int(model.config.sampling_rate)

    @torch.no_grad()
    def synth(text: str) -> tuple[np.ndarray, int]:
        inp = tok(text, return_tensors="pt")
        out = model(**inp).waveform[0].cpu().numpy().astype(np.float32)
        return out, sr

    return synth, {
        "native_sr": sr,
        "artifact_mb": _hf_model_dir_size_mb(repo, cache_dir) or 145.0,
        "license": "CC-BY-NC-4.0",
        "runtime": "HF transformers VitsModel (facebook/mms-tts-eng, 36M, 1T CPU)",
        "streaming": False,
    }


def _build_speecht5(cache_dir: Path) -> tuple[Callable[[str], tuple[np.ndarray, int]], dict[str, Any]]:
    _configure_torch_1core()
    import torch
    from huggingface_hub import hf_hub_download
    from transformers import SpeechT5ForTextToSpeech, SpeechT5HifiGan, SpeechT5Processor

    repo = "microsoft/speecht5_tts"
    voc_repo = "microsoft/speecht5_hifigan"
    proc = SpeechT5Processor.from_pretrained(repo)
    model = SpeechT5ForTextToSpeech.from_pretrained(repo).to("cpu").eval()
    vocoder = SpeechT5HifiGan.from_pretrained(voc_repo).to("cpu").eval()

    # Load a clean standard CMU-ARCTIC female speaker embedding directly from HF (no datasets script!)
    xvec_path = None
    for candidate in [
        ("Matthijs/cmu-arctic-xvectors", "spkrec-xvect/cmu_us_slt_arctic-wav-arctic_a0001.npy"),
        ("Matthijs/cmu-arctic-xvectors", "cmu_us_slt_arctic-wav-arctic_a0001.npy"),
    ]:
        try:
            xvec_path = hf_hub_download(candidate[0], candidate[1], repo_type="dataset")
            break
        except Exception:
            pass
    if xvec_path and os.path.exists(xvec_path):
        spk = torch.from_numpy(np.load(xvec_path).astype(np.float32)).unsqueeze(0)
    else:
        # Fallback: download a small known xvector from HF SpeechT5 demo or use unit-norm seeded embedding
        try:
            from datasets import load_dataset

            ds = load_dataset("Matthijs/cmu-arctic-xvectors", split="validation")
            spk = torch.tensor(ds[7306]["xvector"], dtype=torch.float32).unsqueeze(0)
        except Exception:
            # Deterministic normalized speaker vector (SpeechT5 expects 512-d L2-norm ~1.0 xvector)
            g = torch.Generator().manual_seed(7306)
            v = torch.randn(1, 512, generator=g)
            spk = v / v.norm(dim=-1, keepdim=True) * 0.85

    @torch.no_grad()
    def synth(text: str) -> tuple[np.ndarray, int]:
        inp = proc(text=text, return_tensors="pt")
        wav = model.generate_speech(inp["input_ids"], spk, vocoder=vocoder)
        return wav.cpu().numpy().astype(np.float32), 16_000

    mb = _hf_model_dir_size_mb(repo, cache_dir) + _hf_model_dir_size_mb(voc_repo, cache_dir)
    return synth, {
        "native_sr": 16_000,
        "artifact_mb": round(mb, 2) if mb > 0 else 585.0,
        "license": "MIT",
        "runtime": "HF transformers SpeechT5 + HiFi-GAN (16 kHz, 1T CPU)",
        "streaming": False,
    }


def _build_silero_v3(cache_dir: Path) -> tuple[Callable[[str], tuple[np.ndarray, int]], dict[str, Any]]:
    _configure_torch_1core()
    import torch

    model_file = cache_dir / "silero_v3_en.pt"
    if not model_file.exists():
        _download_file("https://models.silero.ai/models/tts/en/v3_en.pt", model_file)
    model = torch.package.PackageImporter(str(model_file)).load_pickle("tts_models", "model")
    model.to(torch.device("cpu"))
    sr = 48_000
    speaker = "en_0"

    @torch.no_grad()
    def synth(text: str) -> tuple[np.ndarray, int]:
        audio = model.apply_tts(text=text, speaker=speaker, sample_rate=sr)
        return audio.cpu().numpy().astype(np.float32), sr

    return synth, {
        "native_sr": sr,
        "artifact_mb": _dir_size_mb(model_file),
        "license": "AGPL-3.0",
        "runtime": "Silero TTS v3_en (PyTorch JIT, 48 kHz, 1T CPU)",
        "streaming": False,
    }


def _build_pocket_tts(cache_dir: Path) -> tuple[Callable[[str], tuple[np.ndarray, int]], dict[str, Any]]:
    _configure_torch_1core()
    import torch
    from pocket_tts import TTSModel

    model = TTSModel.load_model()
    sr = int(model.sample_rate)
    # Try standard built-in voice names
    voice_state = None
    for v in ("alba", "marius", "javert", "jean", "fantine", "cosette", "eponine", "azelma"):
        try:
            voice_state = model.get_state_for_audio_prompt(v)
            break
        except Exception:
            continue
    if voice_state is None:
        raise RuntimeError("Could not load any built-in voice prompt for pocket-tts")

    @torch.no_grad()
    def synth(text: str) -> tuple[np.ndarray, int]:
        audio = model.generate_audio(voice_state, text)
        return audio.detach().cpu().numpy().astype(np.float32), sr

    mb = _hf_model_dir_size_mb("kyutai/pocket-tts", cache_dir) or _hf_model_dir_size_mb("kyutai/pocket-tts-without-voice-cloning", cache_dir) or 230.0
    return synth, {
        "native_sr": sr,
        "artifact_mb": round(mb, 2),
        "license": "CC-BY-4.0",
        "runtime": "kyutai pocket-tts (100M flow-matching, 24 kHz, 1T CPU)",
        "streaming": True,
    }


def _build_espeak_ng(cache_dir: Path) -> tuple[Callable[[str], tuple[np.ndarray, int]], dict[str, Any]]:
    exe = shutil.which("espeak-ng") or shutil.which("espeak")
    if not exe:
        raise RuntimeError("espeak-ng binary not found")
    tmp_wav = cache_dir / "_espeak_tmp.wav"

    def synth(text: str) -> tuple[np.ndarray, int]:
        subprocess.run([exe, "-v", "en-us", "-w", str(tmp_wav), text], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        y, sr = sf.read(str(tmp_wav), dtype="float32")
        return y, int(sr)

    return synth, {
        "native_sr": 22_050,
        "artifact_mb": 4.5,
        "license": "GPL-3.0",
        "runtime": "eSpeak-NG classic formant DSP (22.05 kHz, 1T CPU)",
        "streaming": False,
    }


def _build_bark_small(cache_dir: Path) -> tuple[Callable[[str], tuple[np.ndarray, int]], dict[str, Any]]:
    _configure_torch_1core()
    import torch
    from transformers import AutoProcessor, BarkModel

    repo = "suno/bark-small"
    proc = AutoProcessor.from_pretrained(repo)
    model = BarkModel.from_pretrained(repo, torch_dtype=torch.float32).to("cpu").eval()
    sr = int(model.generation_config.sample_rate)

    @torch.no_grad()
    def synth(text: str) -> tuple[np.ndarray, int]:
        inputs = proc(text, voice_preset="v2/en_speaker_6")
        audio = model.generate(**inputs, pad_token_id=10000)
        return audio[0].cpu().numpy().astype(np.float32), sr

    return synth, {
        "native_sr": sr,
        "artifact_mb": _hf_model_dir_size_mb(repo, cache_dir) or 1650.0,
        "license": "MIT",
        "runtime": "HF transformers Suno Bark Small (EnCodec 24 kHz, 1T CPU)",
        "streaming": False,
    }


def _build_parler_mini_v1(cache_dir: Path) -> tuple[Callable[[str], tuple[np.ndarray, int]], dict[str, Any]]:
    _configure_torch_1core()
    import torch
    from parler_tts import ParlerTTSForConditionalGeneration
    from transformers import AutoTokenizer

    repo = "parler-tts/parler-tts-mini-v1"
    model = ParlerTTSForConditionalGeneration.from_pretrained(repo).to("cpu").eval()
    tok = AutoTokenizer.from_pretrained(repo)
    sr = int(model.config.sampling_rate)
    desc = "Laura's voice is clear, natural, and recorded in a very quiet studio with no background noise."
    desc_ids = tok(desc, return_tensors="pt").input_ids

    @torch.no_grad()
    def synth(text: str) -> tuple[np.ndarray, int]:
        p_ids = tok(text, return_tensors="pt").input_ids
        gen = model.generate(input_ids=desc_ids, prompt_input_ids=p_ids)
        return gen.cpu().numpy().squeeze().astype(np.float32), sr

    return synth, {
        "native_sr": sr,
        "artifact_mb": _hf_model_dir_size_mb(repo, cache_dir) or 3500.0,
        "license": "Apache-2.0",
        "runtime": "parler-tts-mini-v1 (880M, 44.1 kHz DAC codec, 1T CPU)",
        "streaming": False,
    }


def _build_f5_tts(cache_dir: Path) -> tuple[Callable[[str], tuple[np.ndarray, int]], dict[str, Any]]:
    _configure_torch_1core()
    import torch
    import torchaudio

    # Bypass torchcodec requirement in torchaudio>=2.10 by reading WAV via soundfile
    def _sf_load(filepath, *args, **kwargs):
        data, sr_in = sf.read(str(filepath), dtype="float32", always_2d=True)
        return torch.from_numpy(data.T.copy()), int(sr_in)

    torchaudio.load = _sf_load
    from f5_tts.api import F5TTS

    # Locate a clean reference clip (LibriTTS-R or bundled)
    ref_wav = os.environ.get("F5_REF_WAV", "")
    ref_txt = os.environ.get("F5_REF_TEXT", "Some call me nature, others call me mother nature.")
    if not ref_wav or not os.path.exists(ref_wav):
        import f5_tts as _f5

        pkg_file = getattr(_f5, "__file__", None)
        pkg_root = Path(pkg_file).resolve().parent if pkg_file else Path(list(_f5.__path__)[0]).resolve()
        cands = list(pkg_root.rglob("basic_ref_en.wav"))
        if cands:
            ref_wav = str(cands[0])
            ref_txt = "Some call me nature, others call me mother nature."
        else:
            raise RuntimeError("No reference WAV found for F5-TTS; set F5_REF_WAV")

    api = F5TTS(model="F5TTS_v1_Base", device="cpu")
    sr = int(getattr(api, "target_sample_rate", 24_000))

    def synth(text: str) -> tuple[np.ndarray, int]:
        wav, out_sr, _ = api.infer(ref_file=ref_wav, ref_text=ref_txt, gen_text=text, nfe_step=16)
        return np.asarray(wav, dtype=np.float32).squeeze(), int(out_sr)

    return synth, {
        "native_sr": sr,
        "artifact_mb": _hf_model_dir_size_mb("SWivid/F5-TTS", cache_dir) or 1350.0,
        "license": "MIT",
        "runtime": "F5-TTS v1 Base (336M DiT flow-matching + Vocos, NFE=16, 24 kHz, 1T CPU)",
        "streaming": False,
    }


def _build_sherpa_engine(
    engine: str, cache_dir: Path
) -> tuple[Callable[[str], tuple[np.ndarray, int]], dict[str, Any]]:
    import sherpa_onnx

    base_url = "https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models"
    if engine == "matcha_vocos":
        mdir = _download_and_extract_tar(
            f"{base_url}/matcha-icefall-en_US-ljspeech.tar.bz2",
            cache_dir,
            "matcha-icefall-en_US-ljspeech",
        )
        voc = _download_file(
            "https://github.com/k2-fsa/sherpa-onnx/releases/download/vocoder-models/vocos-22khz-univ.onnx",
            mdir / "vocos-22khz-univ.onnx",
        )
        cfg = sherpa_onnx.OfflineTtsConfig(
            model=sherpa_onnx.OfflineTtsModelConfig(
                matcha=sherpa_onnx.OfflineTtsMatchaModelConfig(
                    acoustic_model=str(mdir / "model-steps-3.onnx"),
                    vocoder=str(voc),
                    tokens=str(mdir / "tokens.txt"),
                    data_dir=str(mdir / "espeak-ng-data"),
                ),
                num_threads=1,
                provider="cpu",
            ),
            max_num_sentences=1,
        )
        meta = {
            "artifact_mb": _dir_size_mb(mdir),
            "license": "MIT",
            "runtime": "sherpa-onnx Matcha-TTS + Vocos (22.05 kHz, 1T CPU)",
            "streaming": False,
        }
        sid = 0
    elif engine == "kokoro_v1_sherpa":
        mdir = _download_and_extract_tar(
            f"{base_url}/kokoro-multi-lang-v1_0.tar.bz2",
            cache_dir,
            "kokoro-multi-lang-v1_0",
        )
        lex_f = mdir / "lexicon-us-en.txt"
        cfg = sherpa_onnx.OfflineTtsConfig(
            model=sherpa_onnx.OfflineTtsModelConfig(
                kokoro=sherpa_onnx.OfflineTtsKokoroModelConfig(
                    model=str(mdir / "model.onnx"),
                    voices=str(mdir / "voices.bin"),
                    tokens=str(mdir / "tokens.txt"),
                    data_dir=str(mdir / "espeak-ng-data"),
                    lexicon=str(lex_f) if lex_f.exists() else "",
                    lang="en",
                ),
                num_threads=1,
                provider="cpu",
            ),
            max_num_sentences=1,
        )
        meta = {
            "artifact_mb": _dir_size_mb(mdir),
            "license": "Apache-2.0",
            "runtime": "sherpa-onnx Kokoro v1.0 FP32 (82M, 24 kHz, 1T CPU)",
            "streaming": False,
        }
        sid = 0
    elif engine == "melotts":
        mdir = _download_and_extract_tar(
            f"{base_url}/vits-melo-tts-zh_en.tar.bz2",
            cache_dir,
            "vits-melo-tts-zh_en",
        )
        lex = str(mdir / "lexicon.txt") if (mdir / "lexicon.txt").exists() else ""
        cfg = sherpa_onnx.OfflineTtsConfig(
            model=sherpa_onnx.OfflineTtsModelConfig(
                vits=sherpa_onnx.OfflineTtsVitsModelConfig(
                    model=str(mdir / "model.onnx"),
                    lexicon=lex,
                    tokens=str(mdir / "tokens.txt"),
                    dict_dir=str(mdir / "dict") if (mdir / "dict").exists() else "",
                ),
                num_threads=1,
                provider="cpu",
            ),
            max_num_sentences=1,
        )
        meta = {
            "artifact_mb": _dir_size_mb(mdir),
            "license": "MIT",
            "runtime": "sherpa-onnx MeloTTS VITS2 (44.1 kHz, 1T CPU)",
            "streaming": False,
        }
        sid = 0
    elif engine == "vits_vctk_sherpa":
        mdir = _download_and_extract_tar(
            f"{base_url}/vits-vctk.tar.bz2",
            cache_dir,
            "vits-vctk",
        )
        cfg = sherpa_onnx.OfflineTtsConfig(
            model=sherpa_onnx.OfflineTtsModelConfig(
                vits=sherpa_onnx.OfflineTtsVitsModelConfig(
                    model=str(mdir / "vits-vctk.onnx"),
                    lexicon=str(mdir / "lexicon.txt"),
                    tokens=str(mdir / "tokens.txt"),
                ),
                num_threads=1,
                provider="cpu",
            ),
            max_num_sentences=1,
        )
        meta = {
            "artifact_mb": _dir_size_mb(mdir),
            "license": "MIT",
            "runtime": "sherpa-onnx VITS-VCTK (22.05 kHz, 1T CPU)",
            "streaming": False,
        }
        sid = 0
    elif engine == "vits_ljs_sherpa":
        mdir = _download_and_extract_tar(
            f"{base_url}/vits-ljs.tar.bz2",
            cache_dir,
            "vits-ljs",
        )
        cfg = sherpa_onnx.OfflineTtsConfig(
            model=sherpa_onnx.OfflineTtsModelConfig(
                vits=sherpa_onnx.OfflineTtsVitsModelConfig(
                    model=str(mdir / "vits-ljs.onnx"),
                    lexicon=str(mdir / "lexicon.txt"),
                    tokens=str(mdir / "tokens.txt"),
                ),
                num_threads=1,
                provider="cpu",
            ),
            max_num_sentences=1,
        )
        meta = {
            "artifact_mb": _dir_size_mb(mdir),
            "license": "MIT",
            "runtime": "sherpa-onnx VITS-LJSpeech (22.05 kHz, 1T CPU)",
            "streaming": False,
        }
        sid = 0
    elif engine == "piper_ryan_high":
        mdir = _download_and_extract_tar(
            f"{base_url}/vits-piper-en_US-ryan-high.tar.bz2",
            cache_dir,
            "vits-piper-en_US-ryan-high",
        )
        onnx_f = sorted(mdir.glob("*.onnx"))[0]
        cfg = sherpa_onnx.OfflineTtsConfig(
            model=sherpa_onnx.OfflineTtsModelConfig(
                vits=sherpa_onnx.OfflineTtsVitsModelConfig(
                    model=str(onnx_f),
                    tokens=str(mdir / "tokens.txt"),
                    data_dir=str(mdir / "espeak-ng-data"),
                ),
                num_threads=1,
                provider="cpu",
            ),
            max_num_sentences=1,
        )
        meta = {
            "artifact_mb": _dir_size_mb(mdir),
            "license": "MIT",
            "runtime": "sherpa-onnx Piper en_US-ryan-high VITS (22.05 kHz, 1T CPU)",
            "streaming": False,
        }
        sid = 0
    elif engine == "piper_amy_medium":
        mdir = _download_and_extract_tar(
            f"{base_url}/vits-piper-en_US-amy-medium.tar.bz2",
            cache_dir,
            "vits-piper-en_US-amy-medium",
        )
        onnx_f = sorted(mdir.glob("*.onnx"))[0]
        cfg = sherpa_onnx.OfflineTtsConfig(
            model=sherpa_onnx.OfflineTtsModelConfig(
                vits=sherpa_onnx.OfflineTtsVitsModelConfig(
                    model=str(onnx_f),
                    tokens=str(mdir / "tokens.txt"),
                    data_dir=str(mdir / "espeak-ng-data"),
                ),
                num_threads=1,
                provider="cpu",
            ),
            max_num_sentences=1,
        )
        meta = {
            "artifact_mb": _dir_size_mb(mdir),
            "license": "MIT",
            "runtime": "sherpa-onnx Piper en_US-amy-medium VITS (22.05 kHz, 1T CPU)",
            "streaming": False,
        }
        sid = 0
    elif engine == "coqui_vits_ljs":
        mdir = _download_and_extract_tar(
            f"{base_url}/vits-coqui-en-ljspeech.tar.bz2",
            cache_dir,
            "vits-coqui-en-ljspeech",
        )
        cfg = sherpa_onnx.OfflineTtsConfig(
            model=sherpa_onnx.OfflineTtsModelConfig(
                vits=sherpa_onnx.OfflineTtsVitsModelConfig(
                    model=str(mdir / "model.onnx"),
                    tokens=str(mdir / "tokens.txt"),
                    data_dir=str(mdir / "espeak-ng-data") if (mdir / "espeak-ng-data").exists() else "",
                ),
                num_threads=1,
                provider="cpu",
            ),
            max_num_sentences=1,
        )
        meta = {
            "artifact_mb": _dir_size_mb(mdir),
            "license": "MPL-2.0",
            "runtime": "sherpa-onnx Coqui VITS-LJSpeech (22.05 kHz, 1T CPU)",
            "streaming": False,
        }
        sid = 0
    else:
        raise ValueError(f"Unknown sherpa engine: {engine}")

    tts = sherpa_onnx.OfflineTts(cfg)
    sr = int(tts.sample_rate)
    meta["native_sr"] = sr

    def synth(text: str) -> tuple[np.ndarray, int]:
        audio = tts.generate(text, sid=sid, speed=1.0)
        return np.asarray(audio.samples, dtype=np.float32), int(audio.sample_rate)

    return synth, meta


def _build_xsr_rust(
    engine: str, xsr_bin: str, model_dir: str, cache_dir: Path
) -> tuple[Callable[[str], tuple[np.ndarray, int]], dict[str, Any]]:
    mdir = Path(model_dir)
    if not mdir.exists():
        raise RuntimeError(f"XSR model dir not found: {mdir}")
    tmp_wav = cache_dir / f"_{engine}_tmp.wav"
    env = os.environ.copy()
    env["RAYON_NUM_THREADS"] = "1"
    env["OMP_NUM_THREADS"] = "1"
    env["CUDA_VISIBLE_DEVICES"] = ""

    # Run xsr bench --json for exact streaming TTFA + RTFx
    bench_info: dict[str, Any] = {}
    try:
        c = subprocess.run(
            [xsr_bin, "bench", "--model", str(mdir), "--prec", "int8", "--iters", "10", "--json"],
            capture_output=True,
            text=True,
            env=env,
            timeout=120,
        )
        if c.returncode == 0 and c.stdout.strip():
            for line in reversed(c.stdout.strip().splitlines()):
                if line.strip().startswith("{"):
                    bench_info = json.loads(line.strip())
                    break
    except Exception:
        pass

    def synth(text: str) -> tuple[np.ndarray, int]:
        subprocess.run(
            [xsr_bin, "speak", "--model", str(mdir), "--prec", "int8", "--seed", "1234", "--text", text, "-o", str(tmp_wav)],
            check=True,
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        y, sr = sf.read(str(tmp_wav), dtype="float32")
        return y, int(sr)

    return synth, {
        "native_sr": 48_000,
        "artifact_mb": _dir_size_mb(mdir),
        "license": "Apache-2.0",
        "runtime": f"Pure-Rust xsr INT8 CLI ({engine}, 48 kHz, 1T CPU)",
        "streaming": True,
        "xsr_bench": bench_info,
    }


SHERPA_ENGINES = {
    "matcha_vocos",
    "kokoro_v1_sherpa",
    "melotts",
    "vits_vctk_sherpa",
    "vits_ljs_sherpa",
    "piper_ryan_high",
    "piper_amy_medium",
    "coqui_vits_ljs",
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--engine", required=True)
    ap.add_argument("--prompts", required=True, help="JSON list of {uid, text, category}")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--max-utts", type=int, default=100)
    ap.add_argument("--xsr-bin", default="/mnt/xbabe3-external/xsr/cargo-target/release/xsr")
    ap.add_argument("--xsr-model-dir", default="")
    args = ap.parse_args()

    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    out_dir = Path(args.out_dir)
    wav_dir = out_dir / "wavs" / args.engine
    res_dir = out_dir / "results"
    wav_dir.mkdir(parents=True, exist_ok=True)
    res_dir.mkdir(parents=True, exist_ok=True)

    # Redirect HF/torch caches strictly inside safe cache_dir
    os.environ["HF_HOME"] = str(cache_dir / "hf")
    os.environ["TORCH_HOME"] = str(cache_dir / "torch")
    os.environ["XDG_CACHE_HOME"] = str(cache_dir / "xdg")

    prompts = json.loads(Path(args.prompts).read_text(encoding="utf-8"))
    if args.max_utts < len(prompts):
        # Deterministic stratified stride across all 100 prompts
        idxs = np.linspace(0, len(prompts) - 1, args.max_utts, dtype=int)
        prompts = [prompts[int(i)] for i in idxs]

    t0 = time.perf_counter()
    eng = args.engine
    if eng in SHERPA_ENGINES:
        synth_fn, meta = _build_sherpa_engine(eng, cache_dir)
    elif eng == "mms_tts":
        synth_fn, meta = _build_mms_tts(cache_dir)
    elif eng == "speecht5":
        synth_fn, meta = _build_speecht5(cache_dir)
    elif eng == "silero_v3":
        synth_fn, meta = _build_silero_v3(cache_dir)
    elif eng == "pocket_tts":
        synth_fn, meta = _build_pocket_tts(cache_dir)
    elif eng == "espeak_ng":
        synth_fn, meta = _build_espeak_ng(cache_dir)
    elif eng == "bark_small":
        synth_fn, meta = _build_bark_small(cache_dir)
    elif eng == "parler_mini_v1":
        synth_fn, meta = _build_parler_mini_v1(cache_dir)
    elif eng == "f5_tts":
        synth_fn, meta = _build_f5_tts(cache_dir)
    elif eng.startswith("xsr_"):
        synth_fn, meta = _build_xsr_rust(eng, args.xsr_bin, args.xsr_model_dir, cache_dir)
    else:
        raise SystemExit(f"Unsupported engine: {eng}")
    load_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    # 1 warmup call (excluded from timing)
    try:
        _wy, _wsr = synth_fn("Testing one two three.")
    except Exception as e:
        print(f"[{eng}] warmup warning: {e}", flush=True)

    meta_rec = {
        "record_type": "meta",
        "engine": eng,
        "suite": "dev_clean100_cased",
        "streaming": meta.get("streaming", False),
        "hardware_class": "cpu_1core",
        "native_sr": meta["native_sr"],
        "artifact_mb": meta["artifact_mb"],
        "license": meta.get("license", "unknown"),
        "runtime": meta.get("runtime", eng),
        "model_load_ms": load_ms,
        "n_prompts": len(prompts),
        "host": _host_info(),
        "xsr_bench": meta.get("xsr_bench"),
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }

    jsonl_path = res_dir / f"{eng}__dev_clean100_cased.jsonl"
    recs: list[dict[str, Any]] = []
    n_ok = 0
    n_err = 0
    tot_audio_s = 0.0
    tot_gen_s = 0.0

    with open(jsonl_path, "w", encoding="utf-8") as jf:
        jf.write(json.dumps(meta_rec) + "\n")
        for idx, p in enumerate(prompts):
            uid = p["uid"]
            txt = p["text"]
            out_w = wav_dir / f"{uid}.wav"
            ts = time.perf_counter()
            err = None
            am = {
                "audio_dur_s": 0.0,
                "lead_silence_ms": 0.0,
                "rms_dbfs": -120.0,
                "peak_amp": 0.0,
                "clipping_pct": 0.0,
                "dead_silence": True,
            }
            try:
                y, sr = synth_fn(txt)
                gen_s = time.perf_counter() - ts
                if y is None or len(y) == 0:
                    raise RuntimeError("empty audio")
                y = np.asarray(y, dtype=np.float32)
                if y.ndim > 1:
                    y = y.mean(axis=1)
                if not np.all(np.isfinite(y)):
                    y = np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0)
                sf.write(str(out_w), np.clip(y, -1.0, 1.0), int(sr), subtype="PCM_16")
                am = _audio_metrics(y, int(sr))
                n_ok += 1
                tot_audio_s += am["audio_dur_s"]
                tot_gen_s += gen_s
            except Exception as exc:
                gen_s = time.perf_counter() - ts
                err = f"{type(exc).__name__}: {exc}"
                n_err += 1

            gen_ms = round(gen_s * 1000.0, 2)
            ttfb_ms = gen_ms
            true_ttfa_ms = round(ttfb_ms + am["lead_silence_ms"], 2)
            rtfx = round(am["audio_dur_s"] / max(gen_s, 1e-6), 3) if err is None else 0.0
            rec = {
                "record_type": "utt",
                "engine": eng,
                "suite": "dev_clean100_cased",
                "uid": uid,
                "category": p.get("category", "default"),
                "text": txt,
                "wav_path": str(out_w),
                "ttfb_ms": ttfb_ms,
                "lead_silence_ms": am["lead_silence_ms"],
                "true_ttfa_ms": true_ttfa_ms,
                "total_gen_ms": gen_ms,
                "audio_dur_s": am["audio_dur_s"],
                "rtfx": rtfx,
                "rms_dbfs": am["rms_dbfs"],
                "peak_amp": am["peak_amp"],
                "clipping_pct": am["clipping_pct"],
                "dead_silence": am["dead_silence"],
                "error": err,
            }
            recs.append(rec)
            jf.write(json.dumps(rec) + "\n")
            if (idx + 1) % 10 == 0 or (idx + 1) == len(prompts):
                print(
                    f"[{eng}] {idx+1}/{len(prompts)} ok={n_ok} err={n_err} "
                    f"last_rtfx={rtfx:.2f}x pooled_rtfx={tot_audio_s/max(tot_gen_s,1e-6):.2f}x",
                    flush=True,
                )

        ok_recs = [r for r in recs if r["error"] is None and not r["dead_silence"]]
        if ok_recs:
            rtfxs = [r["rtfx"] for r in ok_recs]
            ttfbs = [r["ttfb_ms"] for r in ok_recs]
            ttfas = [r["true_ttfa_ms"] for r in ok_recs]
            leads = [r["lead_silence_ms"] for r in ok_recs]
            summary = {
                "record_type": "summary",
                "engine": eng,
                "suite": "dev_clean100_cased",
                "n_total": len(prompts),
                "n_ok": len(ok_recs),
                "n_err": n_err,
                "ttfb_p50_ms": round(float(np.percentile(ttfbs, 50)), 2),
                "ttfb_p95_ms": round(float(np.percentile(ttfbs, 95)), 2),
                "lead_silence_p50_ms": round(float(np.percentile(leads, 50)), 2),
                "true_ttfa_p50_ms": round(float(np.percentile(ttfas, 50)), 2),
                "true_ttfa_p95_ms": round(float(np.percentile(ttfas, 95)), 2),
                "rtfx_median": round(float(np.median(rtfxs)), 3),
                "rtfx_pooled": round(tot_audio_s / max(tot_gen_s, 1e-6), 3),
                "total_audio_s": round(tot_audio_s, 2),
                "total_gen_s": round(tot_gen_s, 2),
                "dead_silence_pct": round(100.0 * sum(1 for r in recs if r["dead_silence"]) / max(1, len(recs)), 2),
                "clipping_utts_pct": round(100.0 * sum(1 for r in recs if r["clipping_pct"] > 0.1) / max(1, len(recs)), 2),
                "peak_rss_mb": _peak_rss_mb(),
                "artifact_mb": meta["artifact_mb"],
            }
        else:
            summary = {
                "record_type": "summary",
                "engine": eng,
                "suite": "dev_clean100_cased",
                "n_total": len(prompts),
                "n_ok": 0,
                "n_err": n_err,
                "peak_rss_mb": _peak_rss_mb(),
                "artifact_mb": meta["artifact_mb"],
            }
        jf.write(json.dumps(summary) + "\n")

    full_sum = {"meta": meta_rec, "timing": summary}
    (res_dir / f"{eng}__summary.json").write_text(json.dumps(full_sum, indent=2), encoding="utf-8")
    print(f"[{eng}] DONE -> {json.dumps(summary)}", flush=True)


if __name__ == "__main__":
    main()
