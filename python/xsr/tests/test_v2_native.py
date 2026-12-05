"""Native profile export, prosody-conditioned streaming, and CLI compatibility."""
from __future__ import annotations

from dataclasses import replace
import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest
import soundfile as sf
import torch

from xsr.audio_profile import NATIVE_V2
from xsr.export import export_bundle
from xsr.g2p import LexiconG2P, PROSODY_VOCAB_SIZE, QUESTION_ID, SP_LONG_ID
from xsr.models.acoustic import ACOUSTIC_PRESETS, XsrAcousticModel
from xsr.models.vocos import VOCOS_PRESETS, XsrVocos


def test_pitch_conditioning_and_punctuation():
    frontend = LexiconG2P({})
    assert frontend.encode("Really?") == frontend.encode("Really.")
    assert QUESTION_ID in frontend.encode("Really?", punctuation_prosody=True)
    assert SP_LONG_ID in frontend.encode("Really.", punctuation_prosody=True)
    assert NATIVE_V2.pack_rate == 23.4375

    cfg = replace(VOCOS_PRESETS["VOCOS_V2_24K"], d_model=32, n_blocks=1)
    vocos = XsrVocos(cfg).eval()
    mel = torch.zeros(1, 8, cfg.n_mels)
    prosody = torch.zeros(1, 8, 3, requires_grad=True)
    with pytest.raises(ValueError, match="conditioned Vocos"):
        vocos(mel)
    wave = vocos(mel, prosody=prosody)
    wave.square().mean().backward()
    assert prosody.grad is not None and prosody.grad.abs().sum() > 0
    assert wave.shape[-1] == NATIVE_V2.samples_for_frames(8)


def test_v2_cli_and_chunk_tail(tmp_path):
    binary = os.environ.get("XSR_TEST_BIN", "target/release/xsr")
    if not Path(binary).exists():
        pytest.skip("build xsr or set XSR_TEST_BIN to test Rust export")

    def run(*args, **kwargs):
        return subprocess.run([binary, *map(str, args)], capture_output=True, check=True, **kwargs)

    torch.manual_seed(42)
    ac_cfg = replace(
        ACOUSTIC_PRESETS["XSR_TINY"], n_mels=NATIVE_V2.n_mels,
        vocab_size=PROSODY_VOCAB_SIZE, punctuation_prosody=True,
    )
    ac = XsrAcousticModel(ac_cfg).eval()
    # Force predictable durations that hit a full chunk followed by a partial chunk.
    with torch.no_grad():
        ac.dur_pred.out.weight.zero_()
        ac.dur_pred.out.bias.fill_(1.4)
    voc = XsrVocos(replace(VOCOS_PRESETS["VOCOS_V2_24K"], d_model=32, n_blocks=1)).eval()
    catalog = {
        "default": "fern",
        "voices": [{"id": "fern", "name": "Fern", "speaker": 1}],
    }
    fp32, int8 = tmp_path / "fp32", tmp_path / "int8"
    export_bundle(ac, voc, str(fp32), voice_catalog=catalog)
    run("prepare-int8", "--in", fp32, "--out", int8)
    assert b"xsr.bundle/v2" in run("verify", "--model", int8).stdout
    args = ("--model", int8, "--chunk-schedule", "4,8,16")
    text = "Did you hear that?"
    batch = tmp_path / "batch.wav"
    run("speak", *args, "--text", text, "--voice", "fern", "--isa", "scalar", "-o", batch)
    stream = tmp_path / "stream.wav"
    deltas = b'"Did y"\n"ou hear "\n"th"\n"at?"\n'
    res = run("stream", *args, "--stdin-deltas", "--telemetry-stderr", "-o", stream, input=deltas)
    meta = json.loads(res.stderr.splitlines()[-1])
    assert meta["sample_rate_hz"] == 24000 and meta["first_commit_ms"] <= meta["first_pcm_ms"]
    assert batch.read_bytes() == stream.read_bytes()
    res = run("stream", *args, "--stdin-deltas", "--raw-pcm", "-o", stream, input=deltas)
    assert stream.read_bytes() == batch.read_bytes()
    assert res.stdout == stream.read_bytes()[44:]
    error = subprocess.run(
        [binary, "stream", *map(str, args), "--stdin-deltas", "-o", stream],
        input=b'"Did you hear that? "\ninvalid JSON\n', capture_output=True,
    )
    assert error.returncode and b"invalid JSON text delta" in error.stderr
    assert stream.read_bytes() == batch.read_bytes()
    pcm, sr = sf.read(batch, dtype="int16")
    assert sr == 24000 and np.any(pcm)
    metric = json.loads(run("bench", *args, "--dual-stream", "--iters", "1", "--json", "--text", text).stdout)
    assert metric["samples"] == len(pcm)
    assert metric["acoustic_frame_rate_hz"] == 23.4375
    assert metric["rtfx"] == pytest.approx(len(pcm) / sr / (metric["compute_ms"] / 1000), rel=1e-5)

    error = subprocess.run(
        [binary, "speak", *map(str, args), "--text", text, "--voice", "fern", "--speaker", "1"],
        capture_output=True,
    )
    assert error.returncode and b"choose one" in error.stderr
    arch = int8 / "arch.json"
    arch.write_bytes(arch.read_bytes().replace(b"Fern", b"Moss"))
    error = subprocess.run([binary, "verify", "--model", str(int8)], capture_output=True)
    assert error.returncode and b"arch.json" in error.stderr
