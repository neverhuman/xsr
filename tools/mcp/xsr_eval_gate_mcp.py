#!/usr/bin/env python3
"""XSR v5.0.0 Evaluation & Release Gate MCP Server (`xsr-eval-gate`).

Tools:
  - run_hvo5_fixtures: execute the 10 mandatory pre-training corruption & invariance fixtures
  - run_semiotic_checks: execute scripts/eval_semiotic_v4.py full reading suite
  - verify_bundle: execute /mnt/xbabe3-external/xsr/cargo-target/release/xsr verify
  - check_v5_gates: fail-closed evaluation of candidate metrics/receipts against XSR v5.0.0 release gates
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from mcp_stdio import McpStdioServer

DEFAULT_XSR_BIN = "/mnt/xbabe3-external/xsr/cargo-target/release/xsr"
DEFAULT_MODEL_DIR = str(REPO_ROOT / "models" / "xsr-v4.0.0-jenny-48k")
DEFAULT_LEXICON = str(REPO_ROOT / "models" / "xsr-v4.0.0-jenny-48k" / "lexicon.tsv")
DEFAULT_L0_AUDIT = "/mnt/xbabe3-external/xsr/v5_studio/audit_jenny_l0_v5.json"

# Explicit XSR v5.0.0 release gates anchored to measured Jenny L0 & shipped v4.0.0
V5_GATES: list[dict[str, Any]] = [
    {"id": "tile_8pc_4_8k_le_30", "key": "tile_8pc_4_8k", "op": "<=", "limit": 30.0, "unit": "%", "l0_ref": 15.83, "v4_ref": 85.42},
    {"id": "tile_8pc_8_12k_le_35", "key": "tile_8pc_8_12k", "op": "<=", "limit": 35.0, "unit": "%", "l0_ref": 22.88, "v4_ref": 88.45},
    {"id": "clock_s_4_8k_le_0_025", "key": "clock_s_4_8k", "op": "<=", "limit": 0.025, "unit": "S", "l0_ref": 0.00753, "v4_ref": 0.06567},
    {"id": "clock_s_8_12k_le_0_030", "key": "clock_s_8_12k", "op": "<=", "limit": 0.030, "unit": "S", "l0_ref": 0.00889, "v4_ref": 0.09833},
    {"id": "env_prom_100hz_4_8k_le_2_0", "key": "env_prom_100hz_4_8k", "op": "<=", "limit": 2.0, "unit": "dB", "l0_ref": 0.13, "v4_ref": 5.27},
    {"id": "cross_seed_cos_sq_le_0_05", "key": "cross_seed_cos_sq", "op": "<=", "limit": 0.05, "unit": "cos^2", "l0_ref": 0.01, "v4_ref": 0.9996},
    {"id": "w1_ms_4_8k_le_4_0", "key": "w1_ms_4_8k", "op": "<=", "limit": 4.0, "unit": "ms", "l0_ref": 0.0, "v4_ref": None},
    {"id": "utmos_test_ge_4_28", "key": "utmos_test", "op": ">=", "limit": 4.28, "unit": "MOS", "l0_ref": None, "v4_ref": 4.142},
    {"id": "wer_test_le_1_50", "key": "wer_test_pct", "op": "<=", "limit": 1.50, "unit": "%", "l0_ref": None, "v4_ref": 3.515},
    {"id": "stdin_eq_text_0ulp", "key": "stdin_eq_text_0ulp", "op": "==", "limit": True, "unit": "bool", "l0_ref": None, "v4_ref": True},
]


def _python_env() -> dict[str, str]:
    env = os.environ.copy()
    py_pkg = str(REPO_ROOT / "python" / "xsr")
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{py_pkg}:{existing}" if existing else py_pkg
    return env


server = McpStdioServer(
    name="xsr-eval-gate",
    version="5.0.0",
    description="XSR v5.0.0 verification & fail-closed release gates: hvo5 fixtures, semiotic reading suite, bundle verification, and v5 gate checks.",
)


@server.tool(
    name="run_hvo5_fixtures",
    description="Run the 10 mandatory XSR v5.0.0 pre-training corruption & invariance self-tests (xsr.hvo5.fixtures).",
    input_schema={
        "type": "object",
        "properties": {
            "timeout_s": {"type": "integer", "default": 120, "minimum": 10, "maximum": 600},
        },
        "additionalProperties": False,
    },
)
def run_hvo5_fixtures(args: dict[str, Any]) -> dict[str, Any]:
    timeout_s = int(args.get("timeout_s", 120))
    t0 = time.monotonic()
    cmd = [sys.executable, "-m", "xsr.hvo5.fixtures"]
    proc = subprocess.run(cmd, cwd=str(REPO_ROOT), env=_python_env(), capture_output=True, text=True, timeout=timeout_s)
    elapsed_s = round(time.monotonic() - t0, 3)

    pass_lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip().startswith("[PASS ")]
    all_passed = proc.returncode == 0 and len(pass_lines) == 10
    return {
        "passed": all_passed,
        "returncode": proc.returncode,
        "fixtures_passed": len(pass_lines),
        "fixtures_total": 10,
        "elapsed_s": elapsed_s,
        "checks": pass_lines,
        "stderr": proc.stderr.strip() or None,
    }


@server.tool(
    name="run_semiotic_checks",
    description="Run scripts/eval_semiotic_v4.py full phone-sequence semiotic reading suite against the independent oracle.",
    input_schema={
        "type": "object",
        "properties": {
            "lexicon": {"type": "string", "default": DEFAULT_LEXICON},
            "rust_bin": {"type": "string", "description": "Optional path to Rust encode_jsonl parity binary."},
            "out_json": {"type": "string", "description": "Optional path to write full JSON receipt."},
            "list_failures": {"type": "integer", "default": 10, "minimum": 0, "maximum": 100},
            "timeout_s": {"type": "integer", "default": 120},
        },
        "additionalProperties": False,
    },
)
def run_semiotic_checks(args: dict[str, Any]) -> dict[str, Any]:
    lexicon = str(args.get("lexicon", DEFAULT_LEXICON))
    rust_bin = args.get("rust_bin")
    out_json = args.get("out_json")
    list_failures = int(args.get("list_failures", 10))
    timeout_s = int(args.get("timeout_s", 120))

    if not os.path.isfile(lexicon):
        raise FileNotFoundError(f"Lexicon not found: {lexicon}")

    tmp_file = None
    if not out_json:
        fd, tmp_file = tempfile.mkstemp(prefix="xsr_semiotic_", suffix=".json")
        os.close(fd)
        receipt_path = tmp_file
    else:
        receipt_path = str(out_json)

    cmd = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "eval_semiotic_v4.py"),
        "--repo", str(REPO_ROOT),
        "--lexicon", lexicon,
        "--out", receipt_path,
        "--list-failures", str(list_failures),
    ]
    if rust_bin:
        cmd.extend(["--rust-bin", str(rust_bin)])

    t0 = time.monotonic()
    try:
        proc = subprocess.run(cmd, cwd=str(REPO_ROOT), env=_python_env(), capture_output=True, text=True, timeout=timeout_s)
        elapsed_s = round(time.monotonic() - t0, 3)
        receipt = None
        if os.path.isfile(receipt_path) and os.path.getsize(receipt_path) > 0:
            receipt = json.loads(Path(receipt_path).read_text(encoding="utf-8"))
    finally:
        if tmp_file and os.path.exists(tmp_file):
            os.unlink(tmp_file)

    n = receipt.get("n", 0) if receipt else 0
    passed_cnt = receipt.get("passed", 0) if receipt else 0
    failed_cnt = n - passed_cnt
    by_cat = receipt.get("by_category", {}) if receipt else {}
    failing_cats = {k: v for k, v in by_cat.items() if v.get("pass", 0) != v.get("n", 0)}

    return {
        "passed": proc.returncode == 0 and n > 0 and passed_cnt == n,
        "returncode": proc.returncode,
        "elapsed_s": elapsed_s,
        "n": n,
        "passed_count": passed_cnt,
        "failed_count": failed_cnt,
        "pass_rate_pct": round(100.0 * passed_cnt / max(n, 1), 3),
        "cases_sha256": receipt.get("cases_sha256") if receipt else None,
        "oracle_missing_words": receipt.get("oracle_missing_words", []) if receipt else [],
        "failing_categories": failing_cats,
        "stdout_tail": "\n".join(proc.stdout.strip().splitlines()[-25:]),
        "stderr": proc.stderr.strip() or None,
    }


@server.tool(
    name="verify_bundle",
    description="Verify an exported XSR bundle (checksums, safetensors, schema) using the compiled release Rust binary `xsr verify`.",
    input_schema={
        "type": "object",
        "properties": {
            "model_dir": {"type": "string", "default": DEFAULT_MODEL_DIR},
            "xsr_bin": {"type": "string", "default": DEFAULT_XSR_BIN},
            "timeout_s": {"type": "integer", "default": 60},
        },
        "additionalProperties": False,
    },
)
def verify_bundle(args: dict[str, Any]) -> dict[str, Any]:
    model_dir = str(args.get("model_dir", DEFAULT_MODEL_DIR))
    xsr_bin = str(args.get("xsr_bin", DEFAULT_XSR_BIN))
    timeout_s = int(args.get("timeout_s", 60))

    if not os.path.isfile(xsr_bin):
        raise FileNotFoundError(f"xsr binary not found: {xsr_bin}")
    if not os.path.isdir(model_dir):
        raise FileNotFoundError(f"Model directory not found: {model_dir}")

    t0 = time.monotonic()
    proc = subprocess.run(
        [xsr_bin, "verify", "--model", model_dir],
        capture_output=True,
        text=True,
        timeout=timeout_s,
    )
    elapsed_s = round(time.monotonic() - t0, 3)

    manifest_info: dict[str, Any] | None = None
    manifest_path = Path(model_dir) / "MANIFEST.json"
    if manifest_path.is_file():
        try:
            m = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest_info = {
                "schema": m.get("schema"),
                "precision": m.get("precision"),
                "file_count": len(m.get("files", [])),
            }
        except json.JSONDecodeError:
            manifest_info = {"error": "invalid MANIFEST.json"}

    return {
        "verified": proc.returncode == 0,
        "returncode": proc.returncode,
        "model_dir": model_dir,
        "xsr_bin": xsr_bin,
        "elapsed_s": elapsed_s,
        "manifest": manifest_info,
        "stdout": proc.stdout.strip(),
        "stderr": proc.stderr.strip() or None,
    }


def _extract_metrics(args: dict[str, Any]) -> dict[str, Any]:
    merged: dict[str, Any] = {}

    audit_json = args.get("audit_json")
    audit_key = args.get("audit_key")
    if audit_json and os.path.isfile(str(audit_json)):
        raw = json.loads(Path(str(audit_json)).read_text(encoding="utf-8"))
        # Support either audit_jenny_l0_v5.json (nested by key) or direct audit_wav_forensics output
        node = raw
        if audit_key and isinstance(raw, dict) and audit_key in raw:
            node = raw[audit_key]
        elif isinstance(raw, dict) and "metrics" in raw and isinstance(raw["metrics"], dict):
            node = raw["metrics"]
        if isinstance(node, dict):
            t8 = node.get("tile_8pc_capture_pct", {})
            cs = node.get("clock_score_S_median", {})
            ep = node.get("env_clock_prominence", {}).get("4_8k", {})
            if "4_8k" in t8:
                merged["tile_8pc_4_8k"] = t8["4_8k"]
            if "8_12k" in t8:
                merged["tile_8pc_8_12k"] = t8["8_12k"]
            if "4_8k" in cs:
                merged["clock_s_4_8k"] = cs["4_8k"]
            if "8_12k" in cs:
                merged["clock_s_8_12k"] = cs["8_12k"]
            if "100hz_db" in ep:
                merged["env_prom_100hz_4_8k"] = ep["100hz_db"]

    receipt_json = args.get("receipt_json")
    if receipt_json and os.path.isfile(str(receipt_json)):
        r = json.loads(Path(str(receipt_json)).read_text(encoding="utf-8"))
        if isinstance(r.get("utmos22"), dict) and "test_153" in r["utmos22"]:
            merged["utmos_test"] = r["utmos22"]["test_153"]
        if isinstance(r.get("whisper_v3_turbo_wer_pct"), dict) and "test_153" in r["whisper_v3_turbo_wer_pct"]:
            merged["wer_test_pct"] = r["whisper_v3_turbo_wer_pct"]["test_153"]
        if isinstance(r.get("parity"), dict) and "stdin_eq_text_0ulp" in r["parity"]:
            merged["stdin_eq_text_0ulp"] = r["parity"]["stdin_eq_text_0ulp"]

    direct = args.get("metrics")
    if isinstance(direct, dict):
        merged.update(direct)

    return merged


@server.tool(
    name="check_v5_gates",
    description="Evaluate candidate metrics/receipts/audit JSON against XSR v5.0.0 release gates (fail-closed when strict=true).",
    input_schema={
        "type": "object",
        "properties": {
            "metrics": {
                "type": "object",
                "description": "Direct metric values (tile_8pc_4_8k, tile_8pc_8_12k, clock_s_4_8k, clock_s_8_12k, env_prom_100hz_4_8k, cross_seed_cos_sq, w1_ms_4_8k, utmos_test, wer_test_pct, stdin_eq_text_0ulp).",
            },
            "audit_json": {"type": "string", "description": "Optional path to audit_jenny_l0_v5.json or candidate audit output."},
            "audit_key": {"type": "string", "description": "Key inside audit_json (e.g., 'xsr_v4_0_0' or 'jenny_L0')."},
            "receipt_json": {"type": "string", "description": "Optional path to hsi_v4_receipt.json / v5 receipt."},
            "strict": {"type": "boolean", "default": True, "description": "Fail closed if any gate metric is missing."},
        },
        "additionalProperties": False,
    },
)
def check_v5_gates(args: dict[str, Any]) -> dict[str, Any]:
    strict = bool(args.get("strict", True))
    vals = _extract_metrics(args)

    gate_rows: list[dict[str, Any]] = []
    n_pass = n_fail = n_missing = 0

    for g in V5_GATES:
        key = g["key"]
        val = vals.get(key)
        if val is None:
            status = "MISSING"
            n_missing += 1
        else:
            op = g["op"]
            lim = g["limit"]
            if op == "<=":
                ok = float(val) <= float(lim)
            elif op == ">=":
                ok = float(val) >= float(lim)
            elif op == "==":
                ok = bool(val) == bool(lim)
            else:
                ok = False
            status = "PASS" if ok else "FAIL"
            if ok:
                n_pass += 1
            else:
                n_fail += 1

        gate_rows.append(
            {
                "gate": g["id"],
                "metric": key,
                "value": val,
                "rule": f"{g['op']} {g['limit']} {g['unit']}",
                "status": status,
                "jenny_l0_ref": g["l0_ref"],
                "v4_baseline": g["v4_ref"],
            }
        )

    overall_pass = (n_fail == 0) and ((n_missing == 0) if strict else (n_pass > 0))
    return {
        "gate_pass": overall_pass,
        "strict": strict,
        "summary": {
            "pass": n_pass,
            "fail": n_fail,
            "missing": n_missing,
            "total": len(V5_GATES),
        },
        "gates": gate_rows,
    }


if __name__ == "__main__":
    raise SystemExit(server.run_cli())
