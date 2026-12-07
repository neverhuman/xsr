#!/usr/bin/env python3
"""End-to-end smoke test: PyTorch v3 -> export_bundle(xsr.bundle/v3) -> Pure-Rust prepare-int8 & stream!"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import soundfile as sf
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "python" / "xsr"))

from xsr.export import export_bundle
from xsr.models.acoustic import ACOUSTIC_PRESETS, XsrAcousticModel
from xsr.models.vocos import VOCOS_PRESETS, XsrVocos


def main() -> None:
    tdir = json.loads(
        subprocess.check_output(["cargo", "metadata", "--format-version", "1", "--no-deps"]).decode()
    )["target_directory"]
    xsr_bin = Path(tdir) / "release" / "xsr"
    if not xsr_bin.exists():
        subprocess.run(["cargo", "build", "--release", "-p", "xsr-cli"], check=True)

    ac = XsrAcousticModel(ACOUSTIC_PRESETS["XSR_V3_48K_STUDIO"]).eval()
    voc = XsrVocos(VOCOS_PRESETS["NSF_VOCOS_48K_V3"]).eval()
    voice_catalog = {"default": "jenny", "voices": [{"id": "jenny", "name": "Jenny (48 kHz Studio)", "speaker": 0}]}
    post = {
        "hpf_hz": 68.0, "voice_gain_db": 0.0, "limiter_ceiling_dbtp": -1.5,
        "fade_in_ms": 6.0, "fade_out_ms": 25.0, "tpdf_dither": True,
    }

    with tempfile.TemporaryDirectory() as td:
        fp32_dir = Path(td) / "v3_fp32"
        int8_dir = Path(td) / "v3_int8"
        wav_fp32 = Path(td) / "out_fp32.wav"
        wav_int8 = Path(td) / "out_int8.wav"
        export_bundle(ac, voc, str(fp32_dir), voice_catalog=voice_catalog, post=post)
        print("Exported v3 FP32 bundle successfully.")

        subprocess.run([str(xsr_bin), "prepare-int8", "--in", str(fp32_dir), "--out", str(int8_dir)], check=True)
        print("Prepared v3 INT8+FP32-vocoder bundle successfully!")

        text = "Hello! Meet at 3:45 PM for XSR version v3.0.0 in 50 ms at -3.5°C. Did it work?"
        subprocess.run([str(xsr_bin), "stream", "--model", str(fp32_dir), "--prec", "fp32", "--text", text, "-o", str(wav_fp32)], check=True)
        subprocess.run([str(xsr_bin), "stream", "--model", str(int8_dir), "--text", text, "-o", str(wav_int8)], check=True)

        y1, sr1 = sf.read(wav_fp32, dtype="float32")
        y2, sr2 = sf.read(wav_int8, dtype="float32")
        assert sr1 == 48_000 and sr2 == 48_000
        assert len(y1) > 4800 and len(y2) > 4800
        print(f"PURE-RUST v3 ROUND-TRIP PASSED! fp32={len(y1)/sr1:.2f}s, int8={len(y2)/sr2:.2f}s @ 48 kHz!")


if __name__ == "__main__":
    main()
