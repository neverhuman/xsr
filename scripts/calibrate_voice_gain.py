#!/usr/bin/env python3
"""Offline static voice loudness calibration (`-16.0 LUFS`) for XSR v2.0.0 bundles.

Synthesizes N utterances through the real Rust `xsr stream` binary, measures median
ITU-R BS.1770-4 integrated LUFS, computes the single constant `voice_gain_db` offset
to hit `--target-lufs` (default `-16.0 LUFS`), updates `arch.json` and `MANIFEST.json`
SHA-256 checksums, and re-verifies final LUFS, true peak (`<= -1.5 dBTP`), and `< 30 Hz` floor.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))
from audit_speech_quality import aggregate, analyze_wav

CAL_PROMPTS = [
    "Hello! Testing XSR v2 pure-Rust dual-streaming speech synthesis.",
    "Wait, really? I thought you said forty-two.",
    "How long have you been employed by the Embassy here?",
    "The quick brown fox jumps over the lazy dog near the quiet river.",
    "In the silence, she heard the faint buzzing of a fly heralding the approach of spring.",
    "Can you verify the API version two point zero endpoint before Friday morning?",
    "That was an extraordinary performance! Every single harmonic came through clearly.",
    "Please send three hundred and fifty dollars to the studio account by noon.",
    "Why did the CPU latency drop to nine milliseconds on Apple Silicon?",
    "She paused for a moment, took a calm breath, and finished reading the final chapter.",
]


def sha256_file(p: Path) -> tuple[int, str]:
    h = hashlib.sha256()
    b = p.read_bytes()
    h.update(b)
    return len(b), h.hexdigest()


def run_prompts(xsr_bin: str, model_dir: Path, voice: str, prompts: list[str]) -> dict[str, float]:
    rows = []
    with tempfile.TemporaryDirectory() as td:
        for i, txt in enumerate(prompts):
            wav_p = Path(td) / f"cal_{i:02d}.wav"
            subprocess.run(
                [xsr_bin, "stream", "--model", str(model_dir), "--voice", voice, "--text", txt, "-o", str(wav_p)],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            y, sr = sf.read(wav_p, dtype="float64")
            rows.append(analyze_wav(y, sr))
    return aggregate(rows)


def update_arch_and_manifest(model_dir: Path, gain_db: float) -> None:
    arch_p = model_dir / "arch.json"
    arch = json.loads(arch_p.read_text(encoding="utf-8"))
    post = arch.get("post") or {
        "hpf_hz": 68.0,
        "voice_gain_db": 0.0,
        "limiter_ceiling_dbtp": -1.5,
        "fade_in_ms": 6.0,
        "fade_out_ms": 25.0,
        "tpdf_dither": True,
    }
    post["voice_gain_db"] = round(float(gain_db), 2)
    arch["post"] = post
    arch_p.write_text(json.dumps(arch, indent=2, sort_keys=True), encoding="utf-8")

    man_p = model_dir / "MANIFEST.json"
    man = json.loads(man_p.read_text(encoding="utf-8"))
    nbytes, digest = sha256_file(arch_p)
    man["files"]["arch.json"] = {"bytes": nbytes, "sha256": digest}
    man_p.write_text(json.dumps(man, indent=2, sort_keys=True), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--xsr-bin", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--voice", default="cori")
    ap.add_argument("--target-lufs", type=float, default=-16.0)
    args = ap.parse_args()

    model_dir = Path(args.model)
    arch = json.loads((model_dir / "arch.json").read_text(encoding="utf-8"))
    cur_gain = float((arch.get("post") or {}).get("voice_gain_db", 0.0))

    m0 = run_prompts(args.xsr_bin, model_dir, args.voice, CAL_PROMPTS)
    print(f"Before calibration (gain={cur_gain:+.2f} dB): LUFS={m0['lufs']:.2f}, TP={m0['true_peak_dbtp']:.2f} dBTP, <30Hz={m0['sub30_dbfs']:.2f} dBFS")

    delta = args.target_lufs - float(m0["lufs"])
    new_gain = cur_gain + delta
    update_arch_and_manifest(model_dir, new_gain)

    m1 = run_prompts(args.xsr_bin, model_dir, args.voice, CAL_PROMPTS)
    print(f"After  calibration (gain={new_gain:+.2f} dB): LUFS={m1['lufs']:.2f}, TP={m1['true_peak_dbtp']:.2f} dBTP, <30Hz={m1['sub30_dbfs']:.2f} dBFS")
    subprocess.run([args.xsr_bin, "verify", "--model", str(model_dir)], check=True)


if __name__ == "__main__":
    main()
