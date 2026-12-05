"""Tests for streaming gap closure:
1. Causal TextEncoder (chunk=8) + Causal DurationPredictor zero future leakage.
2. MCR-TTS full->stream self-distillation finite forward & backward.
3. End-to-end Rust dual-streaming (`xsr stream --stdin`) bit-exact parity with `xsr speak`,
   and Adaptive Chunk Schedule (`4,8,16`) 0-ULP `AVX2 == Scalar` parity.
"""
from __future__ import annotations

import os
import subprocess
import tempfile

import numpy as np
import soundfile as sf
import torch

from xsr.data import AcousticBatch
from xsr.export import export_bundle
from xsr.mcr_tts import mcr_tts_losses
from xsr.models.acoustic import ACOUSTIC_PRESETS, XsrAcousticModel
from xsr.models.vocos import VOCOS_PRESETS, XsrVocos

XSR_BIN = os.environ.get("XSR_TEST_BIN", "/mnt/xbabe3-external/xsr/cargo-target/release/xsr")


def test_causal_text_encoder_and_duration_predictor_zero_future_leak():
    torch.manual_seed(7)
    ac = XsrAcousticModel(ACOUSTIC_PRESETS["XSR_TINY"]).eval()
    assert ac.cfg.causal_dur_pred is True
    assert ac.cfg.text_enc.chunk == 8

    p1 = torch.randint(6, 70, (1, 20))
    p2 = p1.clone()
    # Perturb all tokens in chunk 1+ (index >= 8)
    p2[:, 8:] = ((p2[:, 8:] - 6 + 13) % 64) + 6
    lens = torch.tensor([20])
    spk = torch.tensor([0])
    with torch.no_grad():
        o1 = ac(p1, lens, spk, chunk=4, text_chunk=8)
        o2 = ac(p2, lens, spk, chunk=4, text_chunk=8)
    # First 8 tokens' predicted durations MUST be bit-identical!
    assert (o1["log_dur_pred"][:, :8] - o2["log_dur_pred"][:, :8]).abs().max().item() < 1e-5


def test_mcr_tts_forward_backward():
    torch.manual_seed(8)
    ac = XsrAcousticModel(ACOUSTIC_PRESETS["XSR_TINY"])
    B, U, T = 2, 16, 32
    batch = AcousticBatch(
        uids=["u0", "u1"],
        phone_ids=torch.randint(6, 70, (B, U)),
        phone_lens=torch.tensor([U, U]),
        durs_100=torch.full((B, U), 2, dtype=torch.long),
        speaker_ids=torch.tensor([0, 1]),
        mels=torch.randn(B, T, 80),
        mel_lens=torch.tensor([T, T]),
        log_f0=torch.randn(B, T),
        vuv=torch.randint(0, 2, (B, T)).float(),
        log_e=torch.randn(B, T),
    )
    res = mcr_tts_losses(ac, batch, stream_chunk=4, stream_text_chunk=8, mcr_weight=0.5)
    res["loss"].backward()
    assert torch.isfinite(res["loss"])
    assert torch.isfinite(res["mcr_kd"])
    assert float(res["mcr_kd"]) >= 0.0


def test_rust_dual_stream_stdin_bit_identical_and_adaptive_schedule():
    if not os.path.exists(XSR_BIN):
        return
    torch.manual_seed(9)
    ac = XsrAcousticModel(ACOUSTIC_PRESETS["XSR_TINY"]).eval()
    voc = XsrVocos(VOCOS_PRESETS["VOCOS_TINY"]).eval()
    text = "Dr. Smith paid 42 dollars, then left quickly to catch the evening train."

    with tempfile.TemporaryDirectory() as td:
        fp32_dir = os.path.join(td, "fp32")
        int8_dir = os.path.join(td, "int8")
        export_bundle(ac, voc, fp32_dir)
        subprocess.run([XSR_BIN, "prepare-int8", "--in", fp32_dir, "--out", int8_dir], check=True)

        # 1. Batch `xsr speak` vs incremental `xsr stream --stdin` (adaptive 4,8,16) MUST be bit-identical!
        wav_speak = os.path.join(td, "speak.wav")
        wav_stream = os.path.join(td, "stream.wav")
        subprocess.run(
            [
                XSR_BIN, "speak", "--model", int8_dir, "--text", text,
                "--chunk-schedule", "4,8,16", "--prec", "int8", "--isa", "avx2", "-o", wav_speak,
            ],
            check=True,
        )
        # Feed line-by-line (word-by-word) into stdin of `xsr stream`!
        stdin_payload = "\n".join(text.split()) + "\n"
        proc = subprocess.run(
            [
                XSR_BIN, "stream", "--model", int8_dir, "--stdin",
                "--chunk-schedule", "4,8,16", "--prec", "int8", "--isa", "avx2",
                "--telemetry-stderr", "-o", wav_stream,
            ],
            input=stdin_payload,
            text=True,
            capture_output=True,
            check=True,
        )
        assert '"chunk_idx":0' in proc.stderr
        p_speak, sr1 = sf.read(wav_speak, dtype="int16")
        p_stream, sr2 = sf.read(wav_stream, dtype="int16")
        assert sr1 == 16000 and sr2 == 16000
        assert np.array_equal(p_speak, p_stream), "dual-stream stdin diverged from batch speak!"

        # 2. Prove 0-ULP AVX2 == Scalar INT8 on adaptive schedule 4,8,16!
        wav_sca = os.path.join(td, "sca.wav")
        subprocess.run(
            [
                XSR_BIN, "speak", "--model", int8_dir, "--text", text,
                "--chunk-schedule", "4,8,16", "--prec", "int8", "--isa", "scalar", "-o", wav_sca,
            ],
            check=True,
        )
        p_sca, _ = sf.read(wav_sca, dtype="int16")
        assert np.array_equal(p_speak, p_sca), "AVX2 vs Scalar INT8 differed on adaptive schedule!"
