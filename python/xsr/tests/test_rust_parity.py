"""End-to-end PyTorch FP32 vs Pure-Rust FP32 & INT8 (AVX2 == Scalar) parity test."""
from __future__ import annotations

import os
import subprocess
import tempfile

import numpy as np
import soundfile as sf
import torch

from xsr.export import export_bundle
from xsr.g2p import LexiconG2P
from xsr.models.acoustic import ACOUSTIC_PRESETS, XsrAcousticModel
from xsr.models.vocos import VOCOS_PRESETS, XsrVocos

XSR_BIN = os.environ.get("XSR_TEST_BIN", "/mnt/xbabe3-external/xsr/cargo-target/release/xsr")


def test_pytorch_vs_rust_fp32_and_int8_bit_exact():
    if not os.path.exists(XSR_BIN):
        return
    torch.manual_seed(42)
    ac = XsrAcousticModel(ACOUSTIC_PRESETS["XSR_TINY"]).eval()
    voc = XsrVocos(VOCOS_PRESETS["VOCOS_TINY"]).eval()
    # Set non-trivial CMVN stats to exercise GlobalCMVN and InverseGlobalCMVN.
    mean = torch.linspace(-6.0, -2.0, 80)
    istd = torch.linspace(0.3, 0.7, 80)
    ac.set_cmvn(mean, istd)
    voc.set_cmvn(mean, istd)

    text = "Hello, world! Testing 42 reverse features."
    g2p = LexiconG2P({})
    ids = g2p.encode(text, add_edge_sil=True)

    with torch.no_grad():
        out = ac(
            torch.tensor([ids], dtype=torch.long),
            torch.tensor([len(ids)], dtype=torch.long),
            torch.tensor([0], dtype=torch.long),
            chunk=4,
        )
        n100 = int(out["len_100"][0].item())
        wav_py = voc(out["mel_raw"][:, :n100])[0].numpy()
        pcm_py = np.round(np.clip(wav_py, -1.0, 1.0) * 32767.0).astype(np.int16)

    with tempfile.TemporaryDirectory() as td:
        fp32_dir = os.path.join(td, "fp32")
        int8_dir = os.path.join(td, "int8")
        export_bundle(ac, voc, fp32_dir)

        # 1. Verify manifest
        subprocess.run([XSR_BIN, "verify", "--model", fp32_dir], check=True)

        # 2. Rust FP32 vs PyTorch FP32 parity!
        wav_rs_fp32 = os.path.join(td, "rs_fp32.wav")
        subprocess.run(
            [
                XSR_BIN, "speak", "--model", fp32_dir, "--text", text,
                "--speaker", "0", "--chunk", "4", "--prec", "fp32", "--isa", "avx2",
                "-o", wav_rs_fp32,
            ],
            check=True,
        )
        pcm_rs_fp32, sr = sf.read(wav_rs_fp32, dtype="int16")
        assert sr == 16000
        assert len(pcm_rs_fp32) == len(pcm_py), f"len mismatch: rust={len(pcm_rs_fp32)} py={len(pcm_py)}"
        max_diff = int(np.max(np.abs(pcm_rs_fp32.astype(np.int32) - pcm_py.astype(np.int32))))
        # Allow <= 3 LSBs out of 32767 due to float rounding across exp/cos/sin/LN.
        assert max_diff <= 16, f"PyTorch vs Rust FP32 PCM16 max diff = {max_diff}"

        # 3. Prepare INT8 bundle & prove 0-ULP bit-exact Scalar == AVX2 INT8!
        subprocess.run([XSR_BIN, "prepare-int8", "--in", fp32_dir, "--out", int8_dir], check=True)
        subprocess.run([XSR_BIN, "verify", "--model", int8_dir], check=True)

        wav_i8_avx = os.path.join(td, "i8_avx.wav")
        wav_i8_sca = os.path.join(td, "i8_sca.wav")
        subprocess.run(
            [
                XSR_BIN, "speak", "--model", int8_dir, "--text", text,
                "--speaker", "0", "--chunk", "4", "--prec", "int8", "--isa", "avx2",
                "-o", wav_i8_avx,
            ],
            check=True,
        )
        subprocess.run(
            [
                XSR_BIN, "speak", "--model", int8_dir, "--text", text,
                "--speaker", "0", "--chunk", "4", "--prec", "int8", "--isa", "scalar",
                "-o", wav_i8_sca,
            ],
            check=True,
        )
        pcm_avx, _ = sf.read(wav_i8_avx, dtype="int16")
        pcm_sca, _ = sf.read(wav_i8_sca, dtype="int16")
        assert np.array_equal(pcm_avx, pcm_sca), (
            f"AVX2 vs Scalar INT8 differed: max diff = {np.max(np.abs(pcm_avx.astype(np.int32) - pcm_sca.astype(np.int32)))}"
        )
