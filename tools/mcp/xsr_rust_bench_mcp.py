#!/usr/bin/env python3
"""XSR v5.0.0 Rust Engine Test, 1-Core Benchmark & 0-ULP Parity MCP Server (`xsr-rust-bench`).

Tools:
  - cargo_test_crate: run cargo test on a workspace crate (with CARGO_TARGET_DIR preserved)
  - xsr_bench_1core: run pinned 1-core `xsr bench --json` and aggregate RTFx / TTFB / stage latencies
  - check_0ulp_parity: verify bit-exact 0-ULP `--stdin == --text` SHA-256 parity and cross-seed sensitivity
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
import wave
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from mcp_stdio import McpStdioServer

DEFAULT_CARGO_TARGET = "/mnt/xbabe3-external/xsr/cargo-target"
DEFAULT_XSR_BIN = "/mnt/xbabe3-external/xsr/cargo-target/release/xsr"
DEFAULT_MODEL_DIR = str(REPO_ROOT / "models" / "xsr-v4.0.0-jenny-48k")
WORKSPACE_CRATES = ("xsr-core", "xsr-kernels", "xsr-audio", "xsr-text", "xsr-engine", "xsr-cli")
DEFAULT_PARITY_TEXT = (
    "Good morning! At 7:30 a.m. on December 7, we paid $42.50 for a 10 ms API WAV hop.\n\n"
    "Is it crisp?"
)


def _cargo_env() -> dict[str, str]:
    env = os.environ.copy()
    env.setdefault("CARGO_TARGET_DIR", DEFAULT_CARGO_TARGET)
    cargo_bin = os.path.expanduser("~/.cargo/bin")
    if cargo_bin not in env.get("PATH", ""):
        env["PATH"] = f"{cargo_bin}:{env.get('PATH', '')}"
    return env


def _pct(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = (len(s) - 1) * p
    lo = int(idx)
    hi = min(lo + 1, len(s) - 1)
    frac = idx - lo
    return s[lo] * (1.0 - frac) + s[hi] * frac


server = McpStdioServer(
    name="xsr-rust-bench",
    version="5.0.0",
    description="XSR v5.0.0 Rust crate tests, 1-core release CPU benchmarks, and 0-ULP --stdin == --text parity verification.",
)


@server.tool(
    name="cargo_test_crate",
    description="Run `cargo test` for a specific XSR Rust workspace crate (or the full workspace) using CARGO_TARGET_DIR=/mnt/xbabe3-external/xsr/cargo-target.",
    input_schema={
        "type": "object",
        "properties": {
            "crate": {
                "type": "string",
                "enum": ["all", "xsr-core", "xsr-kernels", "xsr-audio", "xsr-text", "xsr-engine", "xsr-cli"],
                "default": "xsr-core",
            },
            "filter": {"type": "string", "description": "Optional cargo test name filter."},
            "release": {"type": "boolean", "default": False},
            "timeout_s": {"type": "integer", "default": 180, "minimum": 10, "maximum": 900},
        },
        "additionalProperties": False,
    },
)
def cargo_test_crate(args: dict[str, Any]) -> dict[str, Any]:
    crate = str(args.get("crate", "xsr-core"))
    filt = args.get("filter")
    release = bool(args.get("release", False))
    timeout_s = int(args.get("timeout_s", 180))

    cmd = ["cargo", "test"]
    if crate == "all":
        cmd.append("--workspace")
    elif crate in WORKSPACE_CRATES:
        cmd.extend(["-p", crate])
    else:
        raise ValueError(f"Invalid crate '{crate}'. Valid: {('all',) + WORKSPACE_CRATES}")
    if release:
        cmd.append("--release")
    if filt:
        cmd.append(str(filt))

    t0 = time.monotonic()
    proc = subprocess.run(cmd, cwd=str(REPO_ROOT), env=_cargo_env(), capture_output=True, text=True, timeout=timeout_s)
    elapsed_s = round(time.monotonic() - t0, 3)

    passed = failed = ignored = 0
    for m in re.finditer(r"test result:\s+\w+\.\s+(\d+)\s+passed;\s+(\d+)\s+failed;\s+(\d+)\s+ignored", proc.stdout):
        passed += int(m.group(1))
        failed += int(m.group(2))
        ignored += int(m.group(3))

    return {
        "ok": proc.returncode == 0,
        "crate": crate,
        "release": release,
        "returncode": proc.returncode,
        "elapsed_s": elapsed_s,
        "passed": passed,
        "failed": failed,
        "ignored": ignored,
        "stdout_tail": "\n".join(proc.stdout.strip().splitlines()[-25:]),
        "stderr_tail": "\n".join(proc.stderr.strip().splitlines()[-20:]) or None,
    }


@server.tool(
    name="xsr_bench_1core",
    description="Run pinned 1-core release CPU benchmark (`xsr bench --json`) and report p50/p95 RTFx, first-PCM TTFB, and stage latencies.",
    input_schema={
        "type": "object",
        "properties": {
            "model_dir": {"type": "string", "default": DEFAULT_MODEL_DIR},
            "xsr_bin": {"type": "string", "default": DEFAULT_XSR_BIN},
            "iters": {"type": "integer", "default": 5, "minimum": 1, "maximum": 50},
            "speed": {"type": "number", "default": 1.0},
            "chunk_schedule": {"type": "string", "default": "4,8,16"},
            "prec": {"type": "string", "enum": ["int8", "fp32"], "default": "int8"},
            "isa": {"type": "string", "enum": ["auto", "avx2", "neon", "scalar"], "default": "auto"},
            "core_id": {"type": "integer", "default": 0, "minimum": 0},
            "timeout_s": {"type": "integer", "default": 120},
        },
        "additionalProperties": False,
    },
)
def xsr_bench_1core(args: dict[str, Any]) -> dict[str, Any]:
    model_dir = str(args.get("model_dir", DEFAULT_MODEL_DIR))
    xsr_bin = str(args.get("xsr_bin", DEFAULT_XSR_BIN))
    iters = int(args.get("iters", 5))
    speed = float(args.get("speed", 1.0))
    chunk_schedule = str(args.get("chunk_schedule", "4,8,16"))
    prec = str(args.get("prec", "int8"))
    isa = str(args.get("isa", "auto"))
    core_id = int(args.get("core_id", 0))
    timeout_s = int(args.get("timeout_s", 120))

    if not os.path.isfile(xsr_bin):
        raise FileNotFoundError(f"xsr binary not found: {xsr_bin}")
    if not os.path.isdir(model_dir):
        raise FileNotFoundError(f"Model directory not found: {model_dir}")

    cmd: list[str] = []
    pinned_with_taskset = False
    if shutil.which("taskset"):
        cmd.extend(["taskset", "-c", str(core_id)])
        pinned_with_taskset = True

    cmd.extend([
        xsr_bin,
        "bench",
        "--model", model_dir,
        "--iters", str(iters),
        "--speed", str(speed),
        "--chunk-schedule", chunk_schedule,
        "--prec", prec,
        "--isa", isa,
        "--json",
    ])

    env = os.environ.copy()
    env["RAYON_NUM_THREADS"] = "1"
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"

    t0 = time.monotonic()
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=timeout_s)
    elapsed_s = round(time.monotonic() - t0, 3)

    records: list[dict[str, Any]] = []
    for ln in proc.stdout.splitlines():
        ln = ln.strip()
        if ln.startswith("{") and ln.endswith("}"):
            try:
                records.append(json.loads(ln))
            except json.JSONDecodeError:
                pass

    metric_keys = (
        "rtfx",
        "first_pcm_ms",
        "compute_ttfb_ms",
        "energy_onset_ms",
        "compute_ms",
        "acoustic_ms",
        "vocoder_ms",
        "istft_ms",
        "text_ms",
    )
    summary: dict[str, Any] = {}
    for k in metric_keys:
        vals = [float(r[k]) for r in records if k in r and r[k] is not None]
        if vals:
            summary[k] = {
                "p50": round(statistics.median(vals), 3),
                "p95": round(_pct(vals, 0.95), 3),
                "min": round(min(vals), 3),
                "max": round(max(vals), 3),
            }

    return {
        "ok": proc.returncode == 0 and len(records) > 0,
        "returncode": proc.returncode,
        "pinned_1core": pinned_with_taskset,
        "core_id": core_id,
        "model_dir": model_dir,
        "prec": prec,
        "isa": isa,
        "speed": speed,
        "iters_completed": len(records),
        "elapsed_s": elapsed_s,
        "sample_rate_hz": records[0].get("sample_rate_hz") if records else None,
        "samples": records[0].get("samples") if records else None,
        "summary": summary,
        "stderr": proc.stderr.strip() or None,
    }


@server.tool(
    name="check_0ulp_parity",
    description="Verify bit-exact 0-ULP parity between `xsr speak --text` and `xsr stream --stdin`, plus cross-seed non-identity check.",
    input_schema={
        "type": "object",
        "properties": {
            "model_dir": {"type": "string", "default": DEFAULT_MODEL_DIR},
            "xsr_bin": {"type": "string", "default": DEFAULT_XSR_BIN},
            "text": {"type": "string", "default": DEFAULT_PARITY_TEXT},
            "seed": {"type": "integer", "default": 1234},
            "alt_seed": {"type": "integer", "default": 9999},
            "speed": {"type": "number", "default": 1.0},
            "breath_rate": {"type": "number", "default": 1.0},
            "timeout_s": {"type": "integer", "default": 90},
        },
        "additionalProperties": False,
    },
)
def check_0ulp_parity(args: dict[str, Any]) -> dict[str, Any]:
    import array

    model_dir = str(args.get("model_dir", DEFAULT_MODEL_DIR))
    xsr_bin = str(args.get("xsr_bin", DEFAULT_XSR_BIN))
    text = str(args.get("text", DEFAULT_PARITY_TEXT))
    seed = int(args.get("seed", 1234))
    alt_seed = int(args.get("alt_seed", 9999))
    speed = float(args.get("speed", 1.0))
    breath_rate = float(args.get("breath_rate", 1.0))
    timeout_s = int(args.get("timeout_s", 90))

    if not os.path.isfile(xsr_bin):
        raise FileNotFoundError(f"xsr binary not found: {xsr_bin}")
    if not os.path.isdir(model_dir):
        raise FileNotFoundError(f"Model directory not found: {model_dir}")

    tmp = tempfile.mkdtemp(prefix="xsr_0ulp_parity_")
    try:
        wav_text = os.path.join(tmp, "speak_text.wav")
        wav_stdin = os.path.join(tmp, "stream_stdin.wav")
        wav_alt = os.path.join(tmp, "speak_alt_seed.wav")

        p1 = subprocess.run(
            [
                xsr_bin, "speak", "--model", model_dir,
                "--text", text, "--seed", str(seed),
                "--speed", str(speed), "--breath-rate", str(breath_rate),
                "-o", wav_text,
            ],
            capture_output=True, text=True, timeout=timeout_s, check=True,
        )
        p2 = subprocess.run(
            [
                xsr_bin, "stream", "--model", model_dir,
                "--stdin", "--seed", str(seed),
                "--speed", str(speed), "--breath-rate", str(breath_rate),
                "-o", wav_stdin,
            ],
            input=text, capture_output=True, text=True, timeout=timeout_s, check=True,
        )
        subprocess.run(
            [
                xsr_bin, "speak", "--model", model_dir,
                "--text", text, "--seed", str(alt_seed),
                "--speed", str(speed), "--breath-rate", str(breath_rate),
                "-o", wav_alt,
            ],
            capture_output=True, text=True, timeout=timeout_s, check=True,
        )

        b_text = Path(wav_text).read_bytes()
        b_stdin = Path(wav_stdin).read_bytes()
        b_alt = Path(wav_alt).read_bytes()

        sha_text = hashlib.sha256(b_text).hexdigest()
        sha_stdin = hashlib.sha256(b_stdin).hexdigest()
        sha_alt = hashlib.sha256(b_alt).hexdigest()

        with wave.open(wav_text, "rb") as w1, wave.open(wav_stdin, "rb") as w2:
            sr1, nf1 = w1.getframerate(), w1.getnframes()
            sr2, nf2 = w2.getframerate(), w2.getnframes()
            s1 = array.array("h", w1.readframes(nf1))
            s2 = array.array("h", w2.readframes(nf2))

        n_min = min(len(s1), len(s2))
        max_diff = max((abs(s1[i] - s2[i]) for i in range(n_min)), default=0) if n_min > 0 else -1
        exact_bytes = b_text == b_stdin
        exact_pcm = (sr1 == sr2) and (nf1 == nf2) and (max_diff == 0)

        return {
            "stdin_eq_text_0ulp": exact_bytes and exact_pcm,
            "exact_wav_bytes": exact_bytes,
            "exact_pcm_samples": exact_pcm,
            "max_pcm16_diff": max_diff,
            "sha256_speak": sha_text,
            "sha256_stream": sha_stdin,
            "sha256_alt_seed": sha_alt,
            "seed_diversity_ok": sha_text != sha_alt,
            "sample_rate_hz": sr1,
            "n_frames": nf1,
            "duration_s": round(nf1 / max(sr1, 1), 3),
            "model_dir": model_dir,
            "seed": seed,
            "alt_seed": alt_seed,
            "speak_stderr": p1.stderr.strip() or None,
            "stream_stderr": p2.stderr.strip() or None,
        }
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(server.run_cli())
