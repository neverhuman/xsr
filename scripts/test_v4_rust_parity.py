#!/usr/bin/env python3
"""End-to-end smoke, parity, prepare-int8, --stdin==--text, and speed test for xsr.bundle/v4."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import wave

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python", "xsr"))

from xsr.export import export_bundle
from xsr.models.acoustic import ACOUSTIC_PRESETS, XsrAcousticModel
from xsr.models.vocos import VOCOS_PRESETS, XsrVocos


def run(cmd: list[str]) -> str:
    p = subprocess.run(cmd, check=True, capture_output=True, text=True)
    return p.stdout + p.stderr


def main() -> None:
    xsr_bin = sys.argv[1] if len(sys.argv) > 1 else "/mnt/xbabe3-external/xsr/cargo-target/release/xsr"
    lex_path = "/mnt/xbabe3-external/xsr/v4_studio/lexicon_v4.tsv"
    oov_path = "/mnt/xbabe3-external/xsr/v4_studio/oov_g2p.safetensors"

    torch.manual_seed(42)
    ac = XsrAcousticModel(ACOUSTIC_PRESETS["XSR_V4_48K_STUDIO"]).eval()
    # Initialize small non-zero weights on zero-init residual projections so
    # bidir_clause_enc and clause_plan_flow are genuinely exercised in --stdin==--text!
    with torch.no_grad():
        if ac.bidir_clause_enc is not None:
            ac.bidir_clause_enc.out_proj.weight.normal_(0.0, 0.05)
        if ac.clause_plan_flow is not None:
            ac.clause_plan_flow.film.weight.normal_(0.0, 0.05)
    voc = XsrVocos(VOCOS_PRESETS["NSF_VOCOS_48K_V4"]).eval()
    # Set non-trivial CMVN & whitening so inverse CMVN is exercised
    ac.set_cmvn(torch.full((128,), -4.0), torch.full((128,), 0.4))
    voc.set_cmvn(torch.full((128,), -4.0), torch.full((128,), 0.4))

    tmp = tempfile.mkdtemp(prefix="xsr_v4_test_")
    try:
        fp32_dir = os.path.join(tmp, "v4_fp32")
        int8_dir = os.path.join(tmp, "v4_int8")
        post = {
            "hpf_hz": 68.0,
            "voice_gain_db": 0.0,
            "limiter_ceiling_dbtp": -1.5,
            "fade_in_ms": 6.0,
            "fade_out_ms": 25.0,
            "tpdf_dither": True,
        }
        catalog = {
            "default": "jenny",
            "voices": [{"id": "jenny", "name": "Jenny (Studio 48 kHz)", "speaker": 0}],
        }
        manifest = export_bundle(
            ac, voc, fp32_dir,
            lexicon_path=lex_path if os.path.exists(lex_path) else None,
            oov_g2p_path=oov_path if os.path.exists(oov_path) else None,
            voice_catalog=catalog,
            post=post,
        )
        assert manifest["schema"] == "xsr.bundle/v4", f"bad schema: {manifest['schema']}"
        print(f"[1/6] Exported {manifest['schema']} FP32 bundle ({len(manifest['files'])} files)")

        out = run([xsr_bin, "verify", "--model", fp32_dir])
        print(f"[2/6] xsr verify (FP32) OK: {out.strip().splitlines()[-1]}")

        out = run([xsr_bin, "prepare-int8", "--in", fp32_dir, "--out", int8_dir])
        print(f"[3/6] xsr prepare-int8 OK: {out.strip().splitlines()[-1]}")
        run([xsr_bin, "verify", "--model", int8_dir])

        # Verify v4 mixed precision kept sensitive layers in FP32!
        from safetensors import safe_open
        with safe_open(os.path.join(int8_dir, "acoustic.int8.safetensors"), framework="pt") as f:
            keys = set(f.keys())
        for must_fp32 in [
            "bidir_clause_enc.in_proj.weight",
            "clause_plan_flow.cond_proj.weight",
            "dur_flow.cond_proj.weight",
            "prosody_flow.cond_proj.weight",
            "flow_refiner.blocks.0.film.weight",
            "flow_refiner.out_proj.weight",
            "up_stem.mel_proj.weight",
        ]:
            assert must_fp32 in keys, f"Expected {must_fp32} to stay FP32 in v4 mixed-precision!"
        for must_i8 in [
            "text_encoder.blocks.0.ff1.w1.q",
            "decoder.blocks.0.ff1.w1.q",
            "flow_refiner.cond_proj.q",
            "flow_refiner.blocks.0.pw1.q",
        ]:
            assert must_i8 in keys, f"Expected {must_i8} to be quantized INT8!"
        assert os.path.exists(os.path.join(int8_dir, "oov_g2p.safetensors")), "oov_g2p.safetensors missing!"
        print("[4/6] Mixed-precision safetensors & oov_g2p.safetensors verified!")

        text = "Good morning! At 7:30 a.m. on December 7, we paid $42.50 for a 10 ms API WAV hop.\n\nIs it crisp?"
        wav_fp32 = os.path.join(tmp, "fp32.wav")
        wav_i8_a = os.path.join(tmp, "i8_text.wav")
        wav_i8_b = os.path.join(tmp, "i8_stdin.wav")
        wav_i8_s2 = os.path.join(tmp, "i8_seed2.wav")
        run([xsr_bin, "speak", "--model", fp32_dir, "--prec", "fp32", "--text", text, "--seed", "1234", "--breath-rate", "1.0", "-o", wav_fp32])
        run([xsr_bin, "speak", "--model", int8_dir, "--text", text, "--seed", "1234", "--breath-rate", "1.0", "-o", wav_i8_a])
        p = subprocess.run(
            [xsr_bin, "stream", "--model", int8_dir, "--stdin", "--seed", "1234", "--breath-rate", "1.0", "-o", wav_i8_b],
            input=text, text=True, check=True, capture_output=True,
        )
        run([xsr_bin, "speak", "--model", int8_dir, "--text", text, "--seed", "9999", "--breath-rate", "0.0", "-o", wav_i8_s2])

        h_a = hashlib.sha256(open(wav_i8_a, "rb").read()).hexdigest()
        h_b = hashlib.sha256(open(wav_i8_b, "rb").read()).hexdigest()
        h_s2 = hashlib.sha256(open(wav_i8_s2, "rb").read()).hexdigest()
        assert h_a == h_b, f"--stdin != --text! {h_a} vs {h_b}"
        assert h_a != h_s2, "Different seeds produced identical WAV!"

        with wave.open(wav_i8_a, "rb") as wf:
            sr = wf.getframerate()
            nf = wf.getnframes()
            pcm = np.frombuffer(wf.readframes(nf), dtype=np.int16)
        assert sr == 48000 and nf > 4800 and np.all(np.isfinite(pcm.astype(np.float32)))
        print(f"[5/6] Pure-Rust v4 FP32 & INT8 synthesis OK! sr={sr}, dur={nf/sr:.2f}s, --stdin==--text SHA256={h_a[:16]}...")

        # Check backward compatibility with shipped v3 model if present
        v3_dir = os.path.join(os.path.dirname(__file__), "..", "models", "xsr-v3.0.0-jenny-48k")
        if os.path.exists(os.path.join(v3_dir, "MANIFEST.json")):
            run([xsr_bin, "verify", "--model", v3_dir])
            print("[6/6] Backward compatibility: xsr verify models/xsr-v3.0.0-jenny-48k PASSED!")
        else:
            print("[6/6] Skipped v3 verify (not found)")

        # Quick 1-core release speed readout
        bench_out = run([xsr_bin, "bench", "--model", int8_dir, "--iters", "5", "--text",
                         "The quick brown fox jumps over the lazy dog near the quiet studio microphone."])
        print("\n=== Early Local x86_64 Release Speed Check (Untrained v4 Weights) ===")
        print(bench_out.strip())
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
