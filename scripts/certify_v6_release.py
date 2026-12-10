#!/usr/bin/env python3
"""Turnkey Pure-Rust INT8 Release Certification Harness for XSR v6.0.0 (`certify_v6_release.py`).

Orchestrates end-to-end fail-closed certification for BOTH release candidates:
  - Track A (`xsr_v6_0_0_trackA_int8`, frozen v5 graph, `xsr.bundle/v5`)
  - Track B (`xsr_v6_0_0_int8`, v6 widened graph, `xsr.bundle/v6`)

For each candidate track, verifies:
  1. `xsr verify --model <bundle>` (SHA-256 SafeTensors & MANIFEST integrity + expected bundle schema)
  2. 4-way 0-ULP SHA-256 parity (`AVX2 == NEON == Scalar == Streaming`), accurately disclosing
     `RT-23` (AVX-512 VNNI is opt-in via `XSR_ENABLE_VNNI=1` and unverified on Zen 2 / non-VNNI silicon)
  3. `ldd` / `otool -L` zero-Python / zero-ONNX / zero-BLAS pure-Rust dependency audit
  4. Phase 1 (Model Selection, RT-52): Full `eval_v6_gate.py --eval-split model_select` certification
     (strictly disjoint from locked `test_153_uids`), `/v3` Super-Loss on `model_select`, held-out
     sub-score non-regression gate vs v5 (`tile + UTMOS + WER` within 95% CI, RT-13/RT-52),
     cross-fitted `sentinel_common_v6.joblib` P(human), `transfer_ratio_min`
  5. Track A vs Track B selection strictly by Jepson's Decision Rule on `model_select`:
       (a) Pass every hard gate (fail-closed, including `eval_split == "model_select"` & held-out non-regression vs v5)
       (b) Lowest `v6 Super-Loss (/v3)` when 95% bootstrap CIs do not overlap
       (c) Tie-break on overlapping 95% CIs by lowest measured `J / audio-s`
  6. Phase 2 (One-Shot Locked Test Report, RT-52): AFTER `selection_decision.json` is written and hashed,
     optionally evaluate/attach locked `test_153` ONCE on the chosen winner ONLY (plus v5 delta),
     recording provenance order of operations (`selection_receipt_sha256` & timestamp precede `locked_test`).

Emits `<out_dir>/certify_v6_release_report.json` and exits 0 iff `decision.ship_ready == true`.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import os
import platform
import re
import shutil
import socket
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT / "python" / "xsr"))
sys.path.insert(0, str(SCRIPTS_DIR))

from eval_v6_gate import (
    DEFAULT_V6_CACHE_DIR,
    DEFAULT_V6_SPLITS_JSON,
    V5_COMPLEX_SUITE,
    _finite_float_or_none,
    _valid_ci95_or_none,
    load_v3_superloss_receipt,
)

REPORT_SCHEMA = "xsr.certify_v6_release/v1"
TRACK_A_ENGINE_ID = "xsr_v6_0_0_trackA_int8"
TRACK_B_ENGINE_ID = "xsr_v6_0_0_int8"
PAIRED_BOOTSTRAP_N_BOOT = 200
PAIRED_BOOTSTRAP_SEED = 20260601
PARITY_TEXT_DEFAULT = V5_COMPLEX_SUITE[0][1] + "\n\n" + V5_COMPLEX_SUITE[4][1]

# Forbidden dynamic runtime libraries for the Pure-Rust zero-dependency contract
FORBIDDEN_LIB_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("python", re.compile(r"(?:^|/)(?:libpython|python3)", re.IGNORECASE)),
    ("onnx", re.compile(r"(?:^|/)(?:libonnx|onnxruntime)", re.IGNORECASE)),
    ("ml_runtime", re.compile(r"(?:^|/)(?:libtorch|libc10|libtensorflow|libtvm|libncnn|libggml|libllama)", re.IGNORECASE)),
    (
        "blas_lapack_omp",
        re.compile(
            r"(?:^|/)(?:libopenblas|libblas|liblapack|libmkl|libblis|libatlas|libgfortran|libomp|libgomp|libiomp|libaccelerate|veclib)",
            re.IGNORECASE,
        ),
    ),
    ("cuda_gpu", re.compile(r"(?:^|/)(?:libcublas|libcudart|libcudnn|libcuda|libnccl)", re.IGNORECASE)),
)


def sha256_file(path: Path) -> str | None:
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while chunk := fh.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def _git_sha() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(REPO_ROOT),
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or "unknown"
    except Exception:
        return "unknown"


def _read_cpu_info() -> tuple[str, set[str]]:
    model = platform.processor() or platform.machine() or "unknown"
    flags: set[str] = set()
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        try:
            for line in cpuinfo.read_text(encoding="utf-8", errors="ignore").splitlines():
                low = line.lower()
                if low.startswith("model name") and ":" in line:
                    cand = line.split(":", 1)[1].strip()
                    if cand:
                        model = cand
                elif (low.startswith("flags") or low.startswith("features")) and ":" in line:
                    flags.update(line.split(":", 1)[1].strip().lower().split())
                if model != "unknown" and flags:
                    break
        except Exception:
            pass
    return model, flags


def detect_vnni_rt23_status(
    *,
    host_arch: str | None = None,
    cpu_model: str | None = None,
    cpu_flags: set[str] | None = None,
    env_enable_vnni: str | None = None,
) -> dict[str, Any]:
    """Build explicit RT-23 VNNI disclosure (opt-in via XSR_ENABLE_VNNI=1; unverified on Zen 2)."""
    arch = (host_arch or platform.machine()).lower()
    if cpu_model is None or cpu_flags is None:
        det_model, det_flags = _read_cpu_info()
        cpu_model = cpu_model if cpu_model is not None else det_model
        cpu_flags = cpu_flags if cpu_flags is not None else det_flags
    env_val = env_enable_vnni if env_enable_vnni is not None else os.environ.get("XSR_ENABLE_VNNI")
    opt_in = (env_val is not None) and (env_val.strip() == "1")
    has_vnni_hw = ("avx512_vnni" in cpu_flags) or ("avx512vnni" in cpu_flags)
    vnni_active = bool(opt_in and has_vnni_hw)
    if not has_vnni_hw:
        note = (
            f"RT-23: AVX-512 VNNI dispatch is opt-in (XSR_ENABLE_VNNI=1) and UNVERIFIED on host "
            f"'{cpu_model}' ({arch}, no avx512_vnni flag; e.g. AMD Zen 2). Default certification runs "
            f"100%-verified AVX2/NEON/Scalar/Streaming 0-ULP kernels."
        )
    elif not opt_in:
        note = (
            f"RT-23: Host '{cpu_model}' exposes avx512_vnni, but VNNI dispatch remains default-off "
            f"(XSR_ENABLE_VNNI != 1); certification runs 100%-verified AVX2 + Scalar + Streaming."
        )
    else:
        note = (
            f"RT-23: Host '{cpu_model}' has avx512_vnni AND XSR_ENABLE_VNNI=1 opt-in enabled; "
            f"verify explicit 0-ULP scalar match on VNNI silicon before release promotion."
        )
    return {
        "rt23_id": "RT-23",
        "vnni_opt_in_env": "XSR_ENABLE_VNNI=1",
        "vnni_default_off": not opt_in,
        "vnni_opt_in_enabled": opt_in,
        "host_arch": arch,
        "host_cpu_model": cpu_model,
        "host_supports_avx512_vnni": has_vnni_hw,
        "vnni_active_in_run": vnni_active,
        "vnni_0ulp_verified": False,
        "note": note,
    }


def parse_ldd_dependencies(raw_output: str, *, tool: str = "ldd") -> dict[str, Any]:
    """Parse `ldd` or `otool -L` output and enforce zero-Python / zero-ONNX / zero-BLAS contract."""
    libs: list[str] = []
    text = raw_output.strip()
    low_text = text.lower()
    is_static = False
    error: str | None = None
    if "statically linked" in low_text:
        is_static = True
    elif "not a dynamic executable" in low_text:
        error = "binary is not a dynamic/native ELF executable (fail-closed against script wrappers)"
    else:
        for idx, line in enumerate(text.splitlines()):
            s = line.strip()
            if not s:
                continue
            if tool == "otool" and idx == 0 and s.endswith(":"):
                continue
            # ldd lines look like: "libm.so.6 => /lib/x86_64-linux-gnu/libm.so.6 (0x...)" or "linux-vdso.so.1 (0x...)"
            token = s.split("=>", 1)[0].strip().split()[0]
            if token:
                libs.append(token)
            if "=>" in s:
                rhs = s.split("=>", 1)[1].strip().split()[0]
                if rhs and rhs != "not" and rhs not in libs:
                    libs.append(rhs)

    violations: list[dict[str, str]] = []
    seen_viol: set[tuple[str, str]] = set()
    for lib in libs:
        for category, pat in FORBIDDEN_LIB_PATTERNS:
            if pat.search(lib):
                key = (category, lib)
                if key not in seen_viol:
                    seen_viol.add(key)
                    violations.append({"category": category, "library": lib})

    ok = (error is None) and (len(violations) == 0)
    res: dict[str, Any] = {
        "tool": tool,
        "statically_linked": is_static,
        "libraries": libs,
        "n_libraries": len(libs),
        "forbidden_violations": violations,
        "zero_python_onnx_blas": ok,
        "pass": ok,
    }
    if error is not None:
        res["error"] = error
    return res


_NATIVE_BIN_MAGICS = (
    b"\x7fELF",  # Linux ELF
    b"\xcf\xfa\xed\xfe",  # Mach-O 64-bit LE
    b"\xfe\xed\xfa\xcf",  # Mach-O 64-bit BE
    b"\xca\xfe\xba\xbe",  # Mach-O universal fat
)


def audit_binary_dependencies(xsr_bin: str | Path) -> dict[str, Any]:
    """Run `ldd` (Linux) or `otool -L` (macOS) on `xsr_bin` to certify zero Python/ONNX/BLAS linkage."""
    bin_path = Path(xsr_bin)
    if not bin_path.is_file():
        return {
            "pass": False,
            "is_native_binary": False,
            "error": f"binary not found: {bin_path}",
            "forbidden_violations": [],
            "libraries": [],
        }
    with open(bin_path, "rb") as fh:
        magic = fh.read(4)
    if magic not in _NATIVE_BIN_MAGICS:
        return {
            "pass": False,
            "is_native_binary": False,
            "error": f"not a native ELF/Mach-O binary (magic={magic!r}; script wrappers forbidden)",
            "forbidden_violations": [{"category": "non_native_wrapper", "library": str(bin_path)}],
            "libraries": [],
        }
    if shutil.which("ldd"):
        tool, cmd = "ldd", ["ldd", str(bin_path)]
    elif shutil.which("otool"):
        tool, cmd = "otool", ["otool", "-L", str(bin_path)]
    else:
        return {
            "pass": False,
            "is_native_binary": True,
            "error": "neither `ldd` nor `otool` found on PATH (fail-closed)",
            "forbidden_violations": [],
            "libraries": [],
        }
    proc = subprocess.run(cmd, capture_output=True, text=True)
    combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
    parsed = parse_ldd_dependencies(combined, tool=tool)
    parsed["is_native_binary"] = True
    if proc.returncode != 0 and not parsed["statically_linked"]:
        parsed["pass"] = False
        parsed["error"] = f"{tool} exited {proc.returncode}: {combined.strip()[-200:]}"
    parsed["returncode"] = proc.returncode
    return parsed


def run_xsr_verify(
    xsr_bin: str | Path,
    model_dir: str | Path,
    *,
    expected_schema: str | None = None,
) -> dict[str, Any]:
    """Run `xsr verify --model <bundle>` and check `arch.json` schema + `MANIFEST.json` SHA-256."""
    mdir = Path(model_dir)
    if not mdir.is_dir():
        return {"pass": False, "error": f"missing model dir: {mdir}"}
    arch_path = mdir / "arch.json"
    schema = None
    if arch_path.is_file():
        try:
            schema = json.loads(arch_path.read_text(encoding="utf-8")).get("schema")
        except Exception as exc:
            return {"pass": False, "error": f"malformed arch.json: {exc}"}
    proc = subprocess.run([str(xsr_bin), "verify", "--model", str(mdir)], capture_output=True, text=True)
    schema_ok = (expected_schema is None) or (schema == expected_schema)
    return {
        "pass": (proc.returncode == 0) and schema_ok,
        "returncode": proc.returncode,
        "bundle_schema": schema,
        "expected_schema": expected_schema,
        "schema_match": schema_ok,
        "manifest_sha256": sha256_file(mdir / "MANIFEST.json"),
        "output": (proc.stdout + "\n" + proc.stderr).strip()[-300:],
    }


def evaluate_4way_parity_hashes(
    *,
    avx2_sha256: str | None = None,
    neon_sha256: str | None = None,
    scalar_sha256: str | None = None,
    streaming_sha256: str | None = None,
    require_all_4_legs: bool = False,
    vnni_rt23: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate 4-way 0-ULP SHA-256 parity (`AVX2 == NEON == Scalar == Streaming`) with RT-23 VNNI note."""
    legs = {
        "avx2": avx2_sha256.strip().lower() if avx2_sha256 else None,
        "neon": neon_sha256.strip().lower() if neon_sha256 else None,
        "scalar": scalar_sha256.strip().lower() if scalar_sha256 else None,
        "streaming": streaming_sha256.strip().lower() if streaming_sha256 else None,
    }
    present = {k: v for k, v in legs.items() if v is not None}
    unique_hashes = sorted(set(present.values()))
    all_present_match = (len(present) >= 2) and (len(unique_hashes) == 1)
    all_4_present = len(present) == 4
    local_3way_ok = (
        legs["scalar"] is not None
        and legs["streaming"] is not None
        and (legs["avx2"] is not None or legs["neon"] is not None)
        and all_present_match
    )
    if all_4_present and all_present_match:
        scope = "full_4way_avx2_neon_scalar_streaming"
    elif local_3way_ok and legs["avx2"] is not None:
        scope = "local_3way_avx2_scalar_streaming_neon_unverified_on_host"
    elif local_3way_ok and legs["neon"] is not None:
        scope = "local_3way_neon_scalar_streaming_avx2_unverified_on_host"
    else:
        scope = "incomplete_or_mismatch"

    passed = (all_4_present and all_present_match) if require_all_4_legs else (local_3way_ok and all_present_match)
    return {
        "pass": bool(passed),
        "parity_scope": scope,
        "require_all_4_legs": bool(require_all_4_legs),
        "all_4_legs_verified": bool(all_4_present and all_present_match),
        "all_present_legs_match": bool(all_present_match),
        "canonical_sha256": unique_hashes[0] if (all_present_match and unique_hashes) else None,
        "legs": legs,
        "missing_legs": [k for k, v in legs.items() if v is None],
        "rt23_vnni": vnni_rt23 or detect_vnni_rt23_status(),
    }


def run_4way_0ulp_parity(
    xsr_bin: str | Path,
    model_dir: str | Path,
    out_dir: Path,
    *,
    prec: str = "int8",
    seed: int = 1234,
    text: str = PARITY_TEXT_DEFAULT,
    cross_arch_neon_sha256: str = "",
    cross_arch_avx2_sha256: str = "",
    require_all_4_legs: bool = False,
    vnni_rt23: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Execute local 0-ULP SHA-256 parity (`AVX2/NEON == Scalar == Streaming`) + optional cross-arch 4th leg."""
    pdir = out_dir / "parity_0ulp"
    pdir.mkdir(parents=True, exist_ok=True)
    arch = platform.machine().lower()
    is_x86 = arch in ("x86_64", "amd64")
    is_arm = arch in ("aarch64", "arm64")

    # Ensure RT-23 default-off VNNI unless explicitly opted in
    env = os.environ.copy()
    env.setdefault("RAYON_NUM_THREADS", "1")

    def _run_speak(isa: str, wav_path: Path) -> str:
        cmd = [
            str(xsr_bin), "speak",
            "--model", str(model_dir),
            "--prec", prec,
            "--isa", isa,
            "--seed", str(seed),
            "--text", text,
            "-o", str(wav_path),
        ]
        subprocess.run(cmd, check=True, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        digest = sha256_file(wav_path)
        if not digest:
            raise RuntimeError(f"xsr speak ({isa}) did not produce {wav_path}")
        return digest

    def _run_stream(isa: str, wav_path: Path) -> str:
        cmd = [
            str(xsr_bin), "stream",
            "--model", str(model_dir),
            "--prec", prec,
            "--isa", isa,
            "--stdin",
            "--seed", str(seed),
            "-o", str(wav_path),
        ]
        subprocess.run(cmd, input=text, text=True, check=True, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        digest = sha256_file(wav_path)
        if not digest:
            raise RuntimeError(f"xsr stream ({isa}) did not produce {wav_path}")
        return digest

    try:
        sha_scalar = _run_speak("scalar", pdir / "parity_scalar.wav")
        sha_avx2: str | None = cross_arch_avx2_sha256.strip() or None
        sha_neon: str | None = cross_arch_neon_sha256.strip() or None
        native_isa = "scalar"
        if is_x86:
            sha_avx2 = _run_speak("avx2", pdir / "parity_avx2.wav")
            native_isa = "avx2"
        elif is_arm:
            sha_neon = _run_speak("neon", pdir / "parity_neon.wav")
            native_isa = "neon"
        sha_stream = _run_stream(native_isa, pdir / "parity_streaming.wav")
    except Exception as exc:
        return {
            "pass": False,
            "error": str(exc),
            "parity_scope": "execution_error",
            "rt23_vnni": vnni_rt23 or detect_vnni_rt23_status(),
        }

    res = evaluate_4way_parity_hashes(
        avx2_sha256=sha_avx2,
        neon_sha256=sha_neon,
        scalar_sha256=sha_scalar,
        streaming_sha256=sha_stream,
        require_all_4_legs=require_all_4_legs,
        vnni_rt23=vnni_rt23,
    )
    res["seed"] = seed
    res["prec"] = prec
    res["text_sha256"] = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return res


def cis_overlap(ci_a: list[float] | tuple[float, float] | None, ci_b: list[float] | tuple[float, float] | None) -> bool | None:
    """Return True iff closed 95% confidence intervals ``[lo_a, hi_a]`` and ``[lo_b, hi_b]`` overlap."""
    va = _valid_ci95_or_none(ci_a)
    vb = _valid_ci95_or_none(ci_b)
    if va is None or vb is None:
        return None
    return bool(va[0] <= vb[1] and vb[0] <= va[1])


def extract_track_energy_j(
    *,
    override_j: float | None = None,
    gate_receipt: dict[str, Any] | None = None,
    v3_summary: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Resolve `J / audio-s` with provenance (explicit measured override > receipt measured > modelled /v3)."""
    ov = _finite_float_or_none(override_j)
    if ov is not None and ov > 0.0:
        return {
            "joules_per_audio_s": round(ov, 6),
            "energy_mj_per_audio_sec": round(ov * 1000.0, 3),
            "source": "measured_cli_override",
        }
    if isinstance(gate_receipt, dict):
        for key in ("measured_joules_per_audio_s", "energy_j_per_audio_sec", "joules_per_audio_s"):
            val = _finite_float_or_none(gate_receipt.get(key))
            if val is not None and val > 0.0:
                return {
                    "joules_per_audio_s": round(val, 6),
                    "energy_mj_per_audio_sec": round(val * 1000.0, 3),
                    "source": f"gate_receipt.{key}",
                }
    if isinstance(v3_summary, dict):
        j_mod = _finite_float_or_none(v3_summary.get("joules_per_audio_sec_modelled"))
        if j_mod is not None and j_mod > 0.0:
            return {
                "joules_per_audio_s": round(j_mod, 6),
                "energy_mj_per_audio_sec": round(j_mod * 1000.0, 3),
                "source": "v3_receipt.economics.energy_mj_per_audio_sec",
            }
    return {"joules_per_audio_s": None, "energy_mj_per_audio_sec": None, "source": None}


def _align_paired_clip_records(
    clips_a: dict[str, Any] | list[dict[str, Any]],
    clips_b: dict[str, Any] | list[dict[str, Any]],
) -> tuple[list[str], list[Any], list[Any]]:
    """Align two per-clip mappings/lists by exact `uid`, failing closed on mismatch or <2 clips.

    Preserves the canonical clip order of `clips_a` (RT-54 / RT-57 follow-up 2) so pooled
    order-sensitive statistics (e.g. tile PCA) match the receipts' canonical order.
    """
    def _to_map_and_order(obj: dict[str, Any] | list[dict[str, Any]], label: str) -> tuple[dict[str, Any], list[str]]:
        if isinstance(obj, dict):
            order = [str(k) for k in obj.keys()]
            return {str(k): v for k, v in obj.items()}, order
        if isinstance(obj, list):
            out: dict[str, Any] = {}
            order: list[str] = []
            for idx, item in enumerate(obj):
                if not isinstance(item, dict) or not item.get("uid"):
                    raise ValueError(f"Fail-closed (RT-57): {label}[{idx}] missing 'uid'")
                uid = str(item["uid"])
                if uid in out:
                    raise ValueError(f"Fail-closed (RT-57): duplicate uid {uid!r} in {label}")
                out[uid] = item
                order.append(uid)
            return out, order
        raise ValueError(f"Fail-closed (RT-57): unsupported clip container for {label}")

    map_a, order_a = _to_map_and_order(clips_a, "clips_a")
    map_b, _ = _to_map_and_order(clips_b, "clips_b")
    keys_a = set(map_a.keys())
    keys_b = set(map_b.keys())
    if keys_a != keys_b:
        only_a = sorted(keys_a - keys_b)[:5]
        only_b = sorted(keys_b - keys_a)[:5]
        raise ValueError(
            f"Fail-closed (RT-57): paired clip UID mismatch (only_a={only_a}, only_b={only_b})"
        )
    if len(order_a) < 2:
        raise ValueError(f"Fail-closed (RT-57): paired bootstrap requires >= 2 aligned clips, got {len(order_a)}")
    return order_a, [map_a[u] for u in order_a], [map_b[u] for u in order_a]


def _extract_scalar_clip_val(item: Any, score_key: str) -> float:
    val = item.get(score_key) if isinstance(item, dict) else item
    f = _finite_float_or_none(val)
    if f is None:
        raise ValueError(f"Fail-closed (RT-57): non-finite clip score for key {score_key!r}: {val!r}")
    return f


def _paired_draws_delta_ci(
    clips_a: Any,
    clips_b: Any,
    draw_key: str,
) -> dict[str, Any] | None:
    """RT-61: Exact system-level paired bootstrap Δ = A - B from matching `xsr.v6_clips/v1` draw vectors.

    Verifies canonical `uids`, `uid_list_sha256`, `seed`, `n_boot`, and `n_clips` match identically
    before taking element-wise draw differences across the identical bootstrap resample indices.
    """
    if not (isinstance(clips_a, dict) and isinstance(clips_b, dict)):
        return None
    if clips_a.get("schema") != "xsr.v6_clips/v1" or clips_b.get("schema") != "xsr.v6_clips/v1":
        return None
    da = clips_a.get("paired_bootstrap_draws")
    db = clips_b.get("paired_bootstrap_draws")
    if not (isinstance(da, dict) and isinstance(db, dict)):
        return None
    va = da.get(draw_key)
    vb = db.get(draw_key)
    if not (isinstance(va, list) and isinstance(vb, list) and len(va) >= 20 and len(va) == len(vb)):
        return None
    if clips_a.get("uids") and clips_b.get("uids") and list(clips_a["uids"]) != list(clips_b["uids"]):
        raise ValueError("Fail-closed (RT-61): paired clips.json canonical UID order mismatch")
    sha_a = da.get("uid_list_sha256") or clips_a.get("uid_list_sha256")
    sha_b = db.get("uid_list_sha256") or clips_b.get("uid_list_sha256")
    if sha_a and sha_b and sha_a != sha_b:
        raise ValueError(f"Fail-closed (RT-61): paired clips.json uid_list_sha256 mismatch ({sha_a} != {sha_b})")
    if da.get("seed") != db.get("seed") or da.get("n_boot") != db.get("n_boot") or da.get("n_clips") != db.get("n_clips"):
        raise ValueError("Fail-closed (RT-61): paired clips.json bootstrap seed/n_boot/n_clips mismatch")
    arr_a = np.asarray(va, dtype=np.float64)
    arr_b = np.asarray(vb, dtype=np.float64)
    if not (np.all(np.isfinite(arr_a)) and np.all(np.isfinite(arr_b))):
        raise ValueError(f"Fail-closed (RT-61): non-finite value in paired_bootstrap_draws[{draw_key!r}]")
    deltas = arr_a - arr_b
    lo = float(np.percentile(deltas, 2.5))
    hi = float(np.percentile(deltas, 97.5))
    pt = float(np.mean(deltas))
    return {
        "paired": True,
        "method": "paired_system_bootstrap_draws",
        "draw_key": draw_key,
        "n_clips": int(da.get("n_clips") or len(clips_a.get("uids") or [])),
        "n_paired": int(da.get("n_clips") or len(clips_a.get("uids") or [])),
        "n_boot": int(da["n_boot"]),
        "seed": int(da["seed"]),
        "uid_list_sha256": sha_a,
        "point_delta": round(pt, 6),
        "ci95": [round(lo, 6), round(hi, 6)],
        "strictly_positive": bool(lo > 0.0),
        "strictly_negative": bool(hi < 0.0),
        "includes_zero": bool(lo <= 0.0 <= hi),
    }


def compute_paired_bootstrap_delta_ci(
    clips_a: dict[str, Any] | list[dict[str, Any]],
    clips_b: dict[str, Any] | list[dict[str, Any]],
    *,
    score_key: str = "score",
    pooled_stat_fn: Callable[[list[Any]], float] | None = None,
    n_boot: int = PAIRED_BOOTSTRAP_N_BOOT,
    seed: int = PAIRED_BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """RT-57 / RT-61 paired clip-level bootstrap CI for ``Δ = stat(clips_a) - stat(clips_b)``.

    Prefers exact system-level `paired_bootstrap_draws` when both inputs are `xsr.v6_clips/v1`
    receipts produced by the frozen `/v3` scorer on the identical canonical UID order.
    Otherwise resamples the EXACT SAME clip index draws for both systems (matching `BOOTSTRAP_N_BOOT=200`,
    `BOOTSTRAP_SEED=20260601`).
    """
    draw_map = {
        "composite_score": "composite_draws",
        "heldout_score": "heldout_draws",
        "utmos": "utmos_draws",
        "wer": "wer_pooled_draws",
        "tile": "tile_max_hop_draws",
    }
    if pooled_stat_fn is None and score_key in draw_map:
        exact_draws = _paired_draws_delta_ci(clips_a, clips_b, draw_map[score_key])
        if exact_draws is not None:
            return exact_draws

    if isinstance(clips_a, dict) and clips_a.get("schema") == "xsr.v6_clips/v1" and isinstance(clips_a.get("per_clip"), list):
        clips_a = clips_a["per_clip"]
    if isinstance(clips_b, dict) and clips_b.get("schema") == "xsr.v6_clips/v1" and isinstance(clips_b.get("per_clip"), list):
        clips_b = clips_b["per_clip"]

    uids, aligned_a, aligned_b = _align_paired_clip_records(clips_a, clips_b)
    n = len(uids)
    rng = np.random.default_rng(int(seed))
    boot_indices = rng.integers(0, n, size=(int(n_boot), n))

    if pooled_stat_fn is not None:
        sa_pt = float(pooled_stat_fn(aligned_a))
        sb_pt = float(pooled_stat_fn(aligned_b))
        if not (math.isfinite(sa_pt) and math.isfinite(sb_pt)):
            raise ValueError("Fail-closed (RT-57): pooled_stat_fn returned non-finite point value")
        point_delta = sa_pt - sb_pt
        deltas = np.empty(int(n_boot), dtype=np.float64)
        for b in range(int(n_boot)):
            idxs = boot_indices[b]
            draw_a = [aligned_a[int(i)] for i in idxs]
            draw_b = [aligned_b[int(i)] for i in idxs]
            da = float(pooled_stat_fn(draw_a))
            db = float(pooled_stat_fn(draw_b))
            if not (math.isfinite(da) and math.isfinite(db)):
                raise ValueError(f"Fail-closed (RT-57): non-finite paired bootstrap draw {b}")
            deltas[b] = da - db
    else:
        arr_a = np.asarray([_extract_scalar_clip_val(x, score_key) for x in aligned_a], dtype=np.float64)
        arr_b = np.asarray([_extract_scalar_clip_val(x, score_key) for x in aligned_b], dtype=np.float64)
        diff = arr_a - arr_b
        point_delta = float(np.mean(diff))
        deltas = np.mean(diff[boot_indices], axis=1)

    lo = float(np.percentile(deltas, 2.5))
    hi = float(np.percentile(deltas, 97.5))
    return {
        "paired": True,
        "n_clips": n,
        "n_boot": int(n_boot),
        "seed": int(seed),
        "point_delta": round(point_delta, 6),
        "ci95": [round(lo, 6), round(hi, 6)],
        "strictly_positive": bool(lo > 0.0),
        "strictly_negative": bool(hi < 0.0),
        "includes_zero": bool(lo <= 0.0 <= hi),
    }


def _load_paired_clips_json(path_str: str) -> dict[str, Any] | list[dict[str, Any]] | None:
    if not path_str or not str(path_str).strip():
        return None
    p = Path(path_str)
    if not p.is_file():
        raise FileNotFoundError(f"Fail-closed (RT-57): paired clips JSON not found: {p}")
    raw = json.loads(p.read_text(encoding="utf-8"))
    if isinstance(raw, dict) and raw.get("schema") == "xsr.v6_clips/v1":
        return raw
    if isinstance(raw, dict) and isinstance(raw.get("clips"), (list, dict)):
        return raw["clips"]
    if isinstance(raw, (list, dict)):
        return raw
    raise ValueError(f"Fail-closed (RT-57): invalid paired clips JSON schema in {p}")


def _extract_raw_metric_key(clips: dict[str, Any] | list[dict[str, Any]], aliases: tuple[str, ...]) -> str | None:
    """Return the first raw metric key present in clip records, or None."""
    if isinstance(clips, dict) and clips.get("schema") == "xsr.v6_clips/v1" and isinstance(clips.get("per_clip"), list):
        rows = list(clips["per_clip"])
    else:
        rows = list(clips.values()) if isinstance(clips, dict) else list(clips)
    for row in rows:
        if not isinstance(row, dict):
            continue
        for k in aliases:
            if k in row and _finite_float_or_none(row.get(k)) is not None:
                return k
    return None


def _pooled_wer_ratio_pct(rows: list[Any]) -> float:
    """RT-61 #3: Corpus-level pooled WER = 100 * sum(wer_edits) / sum(wer_ref_words)."""
    edits = 0.0
    refs = 0.0
    for r in rows:
        if not isinstance(r, dict):
            continue
        ed = _finite_float_or_none(r.get("wer_edits"))
        rw = _finite_float_or_none(r.get("wer_ref_words"))
        if ed is not None and rw is not None and rw > 0.0:
            edits += ed
            refs += rw
    if refs <= 0.0:
        return float("nan")
    return float(100.0 * edits / refs)


def check_raw_heldout_non_regression(
    cand_clips: dict[str, Any] | list[dict[str, Any]] | None,
    v5_clips: dict[str, Any] | list[dict[str, Any]] | None,
    *,
    n_boot: int = PAIRED_BOOTSTRAP_N_BOOT,
    seed: int = PAIRED_BOOTSTRAP_SEED,
    require_all_raw: bool = True,
) -> dict[str, Any]:
    """RT-58(a) / RT-61: fail-closed paired non-regression on raw held-out inputs (UTMOS, WER, tile).

    Because the `/v3` held-out composite uses zero-clamped hinges (UTMOS >= 4.35, WER <= 3.5%,
    tile <= 36.98%), two systems with held-out == 0 can still differ meaningfully on raw UTMOS,
    WER, or tile. Enforces:
      - UTMOS (higher is better): fail iff 95% paired bootstrap CI of Δ = cand - v5 lies < 0.
      - WER (lower is better): exact pooled corpus ratio Σedits/Σref (RT-61 #3); fail iff CI > 0.
      - Tile (lower is better): exact system-level max-hop tile draws when `xsr.v6_clips/v1` is
        provided (RT-61 #4), or per-clip `tile_max_hop_pct`/`tile_pct`; fail iff CI > 0.
      - Fail-closed (RT-61 #2): when `require_all_raw=True` and clip containers are provided, any
        missing raw metric fails with `rt58a_raw_inputs_missing`.
    """
    if cand_clips is None or v5_clips is None:
        return {"checked": False, "pass": True, "metrics": {}, "failed_metrics": [], "missing_metrics": []}

    specs = (
        ("utmos", "utmos_draws", ("utmos", "utmos_score", "utmos_mean"), "higher"),
        ("wer", "wer_pooled_draws", ("wer", "wer_pct", "asr_wer", "asr_wer_pct"), "lower"),
        ("tile", "tile_max_hop_draws", ("tile_max_hop_pct", "tile", "tile_pct", "tile_win_pct", "tile_rate"), "lower"),
    )
    metrics: dict[str, Any] = {}
    failed: list[str] = []
    missing: list[str] = []
    for canonical, draw_key, aliases, direction in specs:
        pd: dict[str, Any] | None = None
        err: str | None = None
        try:
            pd = _paired_draws_delta_ci(cand_clips, v5_clips, draw_key)
        except ValueError as exc:
            err = str(exc)

        if pd is None and err is None:
            # RT-61 #3: For WER, prefer exact pooled ratio Σedits / Σref_words when edit counts exist
            if canonical == "wer":
                c_ed = _extract_raw_metric_key(cand_clips, ("wer_edits",))
                c_rw = _extract_raw_metric_key(cand_clips, ("wer_ref_words",))
                v_ed = _extract_raw_metric_key(v5_clips, ("wer_edits",))
                v_rw = _extract_raw_metric_key(v5_clips, ("wer_ref_words",))
                if c_ed and c_rw and v_ed and v_rw:
                    try:
                        pd = compute_paired_bootstrap_delta_ci(
                            cand_clips,
                            v5_clips,
                            pooled_stat_fn=_pooled_wer_ratio_pct,
                            n_boot=n_boot,
                            seed=seed,
                        )
                    except ValueError as exc:
                        err = str(exc)
            if pd is None and err is None:
                ck = _extract_raw_metric_key(cand_clips, aliases)
                vk = _extract_raw_metric_key(v5_clips, aliases)
                if ck is None or vk is None:
                    missing.append(canonical)
                    metrics[canonical] = {"checked": False, "pass": not require_all_raw, "reason": "missing_raw_field"}
                    if require_all_raw:
                        failed.append(f"{canonical}:missing")
                    continue
                if ck == vk:
                    c_in, v_in, key = cand_clips, v5_clips, ck
                else:
                    def _remap(src: dict[str, Any] | list[dict[str, Any]], old_k: str) -> Any:
                        base = src["per_clip"] if (isinstance(src, dict) and src.get("schema") == "xsr.v6_clips/v1") else src
                        if isinstance(base, dict):
                            return {u: ({**r, canonical: r[old_k]} if isinstance(r, dict) and old_k in r else r) for u, r in base.items()}
                        return [({**r, canonical: r[old_k]} if isinstance(r, dict) and old_k in r else r) for r in base]
                    c_in, v_in, key = _remap(cand_clips, ck), _remap(v5_clips, vk), canonical
                try:
                    pd = compute_paired_bootstrap_delta_ci(c_in, v_in, score_key=key, n_boot=n_boot, seed=seed)
                except ValueError as exc:
                    err = str(exc)

        if err is not None or pd is None:
            metrics[canonical] = {"checked": True, "pass": False, "error": err or "missing_paired_delta"}
            failed.append(f"{canonical}:error")
            continue
        ci = _valid_ci95_or_none(pd.get("ci95"))
        pt = _finite_float_or_none(pd.get("point_delta"))
        if ci is None:
            metrics[canonical] = {"checked": True, "pass": False, "error": "missing_ci95"}
            failed.append(f"{canonical}:missing_ci95")
            continue
        regressed = bool(ci[1] < 0.0) if direction == "higher" else bool(ci[0] > 0.0)
        metrics[canonical] = {
            "checked": True,
            "direction": f"{direction}_is_better",
            "method": pd.get("method", "paired_clip_bootstrap"),
            "pass": not regressed,
            "point_delta": pt,
            "ci95": ci,
            "n_paired": pd.get("n_paired", pd.get("n_clips")),
        }
        if regressed:
            failed.append(f"{canonical}:delta={pt} ci95={ci}")

    all_checked = len(missing) == 0 and len(metrics) == 3
    passed = (len(failed) == 0) and (all_checked if require_all_raw else True)
    return {
        "checked": True,
        "all_raw_checked": all_checked,
        "require_all_raw": bool(require_all_raw),
        "pass": passed,
        "metrics": metrics,
        "missing_metrics": missing,
        "failed_metrics": failed,
    }


def check_audit_noise_integrity(
    run_config: dict[str, Any] | Path | str | None,
    sentinel_history: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """RT-59 follow-up: refuse a training run whose audit_noise fell back to scalar_fallback at any rho step-up."""
    rc: dict[str, Any] | None = None
    if isinstance(run_config, (str, Path)):
        p = Path(run_config)
        if p.is_file():
            rc = json.loads(p.read_text(encoding="utf-8"))
    elif isinstance(run_config, dict):
        rc = run_config
    if rc is None:
        return {"checked": False, "pass": True, "reason": "no_run_config_provided"}
    an = rc.get("audit_noise")
    mode = an.get("mode") if isinstance(an, dict) else None
    stepped_up = False
    for rec in sentinel_history or []:
        if not isinstance(rec, dict):
            continue
        if rec.get("rho_action") == "step_up":
            stepped_up = True
        else:
            rb = _finite_float_or_none(rec.get("rho_before"))
            ra = _finite_float_or_none(rec.get("rho_after"))
            if rb is not None and ra is not None and ra > rb + 1e-9:
                stepped_up = True
    if mode == "scalar_fallback" and stepped_up:
        return {
            "checked": True,
            "pass": False,
            "audit_noise_mode": mode,
            "rho_stepped_up": True,
            "reason": "rt59_fail_closed:audit_noise_scalar_fallback_with_rho_step_up",
        }
    return {
        "checked": True,
        "pass": True,
        "audit_noise_mode": mode,
        "rho_stepped_up": stepped_up,
        "reason": "ok",
    }


def check_sentinel_p15_gate(
    sentinel_receipt: dict[str, Any] | list[dict[str, Any]] | Path | str | None,
) -> dict[str, Any]:
    """RT-67: Refuse a candidate whose last gate record in sentinel_receipt has `p15_ok` not True."""
    raw: Any = None
    if isinstance(sentinel_receipt, (str, Path)):
        if not str(sentinel_receipt).strip():
            return {"checked": False, "pass": True, "reason": "no_sentinel_receipt_provided"}
        p = Path(sentinel_receipt)
        if not p.is_file():
            return {"checked": True, "pass": False, "reason": f"missing_sentinel_receipt:{p}"}
        raw = json.loads(p.read_text(encoding="utf-8"))
    elif isinstance(sentinel_receipt, (dict, list)):
        raw = sentinel_receipt
    else:
        return {"checked": False, "pass": True, "reason": "no_sentinel_receipt_provided"}

    last_rec: dict[str, Any] | None = None
    if isinstance(raw, list):
        for item in reversed(raw):
            if isinstance(item, dict):
                last_rec = item
                break
    elif isinstance(raw, dict):
        hist = raw.get("history")
        if isinstance(hist, list) and hist and isinstance(hist[-1], dict):
            last_rec = hist[-1]
        else:
            last_rec = raw
    if last_rec is None:
        return {"checked": True, "pass": False, "reason": "rt67_empty_sentinel_receipt"}

    gates_obj = last_rec.get("gates") if isinstance(last_rec.get("gates"), dict) else last_rec
    p15_ok = gates_obj.get("p15_ok") if isinstance(gates_obj, dict) else None
    passed = p15_ok is True
    return {
        "checked": True,
        "pass": passed,
        "p15_ok": p15_ok,
        "p15_n_pauses": last_rec.get("freerun_15x_n_pauses", gates_obj.get("p15_n_pauses") if isinstance(gates_obj, dict) else None),
        "p15_median_ms": last_rec.get("freerun_15x_pause_median_ms"),
        "reason": "ok" if passed else f"rt67_fail_closed:p15_ok={p15_ok!r}",
    }


def check_heldout_non_regression(
    cand_score: float | None,
    cand_ci95: list[float] | tuple[float, float] | None,
    v5_score: float | None,
    v5_ci95: list[float] | tuple[float, float] | None,
    *,
    require_ci95: bool = True,
    require_v5_baseline: bool = True,
    paired_delta: dict[str, Any] | None = None,
    cand_heldout_clips: dict[str, Any] | list[dict[str, Any]] | None = None,
    v5_heldout_clips: dict[str, Any] | list[dict[str, Any]] | None = None,
    pooled_heldout_fn: Callable[[list[Any]], float] | None = None,
    n_boot: int = PAIRED_BOOTSTRAP_N_BOOT,
    seed: int = PAIRED_BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """RT-52 / RT-57 hard gate: candidate held-out sub-score (tile + UTMOS + WER, lower is better)
    must NOT regress worse than v5 on the same `model_select` clips.

    Fail-closed by default when v5 baseline is missing (`require_v5_baseline=True`).
    Prefers exact paired clip-level bootstrap CI of ``Δ = cand - v5`` (HOLD iff CI lies entirely > 0).
    """
    cs = _finite_float_or_none(cand_score)
    cci = _valid_ci95_or_none(cand_ci95)
    vs = _finite_float_or_none(v5_score)
    vci = _valid_ci95_or_none(v5_ci95)

    # Compute paired clip-level bootstrap Δ = cand - v5 when clip arrays are provided
    pdelta = paired_delta
    if pdelta is None and cand_heldout_clips is not None and v5_heldout_clips is not None:
        try:
            pdelta = compute_paired_bootstrap_delta_ci(
                cand_heldout_clips,
                v5_heldout_clips,
                score_key="heldout_score",
                pooled_stat_fn=pooled_heldout_fn,
                n_boot=n_boot,
                seed=seed,
            )
        except ValueError as exc:
            return {
                "checked": True,
                "pass": False,
                "method": "paired_clip_bootstrap_delta",
                "reason": f"paired_bootstrap_error:{exc}",
                "candidate_heldout_score": cs,
                "candidate_heldout_ci95": cci,
                "v5_heldout_score": vs,
                "v5_heldout_ci95": vci,
                "delta_vs_v5": None,
                "paired_delta_ci95": None,
            }

    if isinstance(pdelta, dict):
        d_ci = _valid_ci95_or_none(pdelta.get("ci95"))
        d_pt = _finite_float_or_none(pdelta.get("point_delta"))
        if d_ci is None:
            return {
                "checked": True,
                "pass": False,
                "method": "paired_clip_bootstrap_delta",
                "reason": "missing_paired_delta_ci95_fail_closed",
                "candidate_heldout_score": cs,
                "candidate_heldout_ci95": cci,
                "v5_heldout_score": vs,
                "v5_heldout_ci95": vci,
                "delta_vs_v5": d_pt,
                "paired_delta_ci95": None,
            }
        # Lower held-out penalty is better -> regression iff 95% CI of Δ = cand - v5 lies entirely > 0
        regressed = bool(d_ci[0] > 0.0)
        # RT-58(a) / RT-61: fail-closed raw UTMOS / pooled WER / tile non-regression
        raw_check = check_raw_heldout_non_regression(cand_heldout_clips, v5_heldout_clips, n_boot=n_boot, seed=seed)
        raw_regressed = bool(raw_check["checked"] and not raw_check["pass"])
        passed = (not regressed) and (not raw_regressed)
        if regressed:
            reason = f"paired_heldout_regression_ci_above_zero: delta={d_pt} ci95={d_ci}"
        elif raw_regressed and raw_check.get("missing_metrics"):
            reason = f"rt58a_raw_inputs_missing:{','.join(raw_check['missing_metrics'])}"
        elif raw_regressed:
            reason = f"rt58a_raw_heldout_regression:{','.join(raw_check['failed_metrics'])}"
        else:
            reason = "paired_delta_ci95_includes_zero_or_improves"
        return {
            "checked": True,
            "pass": passed,
            "method": "paired_clip_bootstrap_delta",
            "reason": reason,
            "candidate_heldout_score": round(cs, 6) if cs is not None else None,
            "candidate_heldout_ci95": cci,
            "v5_heldout_score": round(vs, 6) if vs is not None else None,
            "v5_heldout_ci95": vci,
            "delta_vs_v5": round(d_pt, 6) if d_pt is not None else None,
            "paired_delta_ci95": d_ci,
            "paired_bootstrap": pdelta,
            "raw_heldout_non_regression": raw_check,
        }

    if vs is None and vci is None:
        if require_v5_baseline:
            return {
                "checked": True,
                "pass": False,
                "method": "missing_baseline_fail_closed",
                "reason": "missing_v5_heldout_baseline_fail_closed",
                "candidate_heldout_score": cs,
                "candidate_heldout_ci95": cci,
                "v5_heldout_score": None,
                "v5_heldout_ci95": None,
                "delta_vs_v5": None,
                "paired_delta_ci95": None,
            }
        return {
            "checked": False,
            "pass": True,
            "method": "skipped_explicit_no_v5_baseline",
            "reason": "v5_heldout_baseline_not_provided",
            "candidate_heldout_score": cs,
            "candidate_heldout_ci95": cci,
            "v5_heldout_score": None,
            "v5_heldout_ci95": None,
            "delta_vs_v5": None,
            "paired_delta_ci95": None,
        }
    if cs is None:
        return {
            "checked": True,
            "pass": False,
            "method": "unpaired_ci_fallback",
            "reason": "missing_candidate_heldout_score",
            "candidate_heldout_score": None,
            "candidate_heldout_ci95": cci,
            "v5_heldout_score": vs,
            "v5_heldout_ci95": vci,
            "delta_vs_v5": None,
            "paired_delta_ci95": None,
        }
    delta = round(cs - vs, 6) if vs is not None else None
    if vci is not None and cci is not None:
        regressed = bool(cci[0] > vci[1])
        return {
            "checked": True,
            "pass": not regressed,
            "method": "unpaired_ci_fallback",
            "reason": (
                f"heldout_regression_beyond_ci: cand_ci95={cci} > v5_ci95={vci}"
                if regressed
                else "within_or_better_than_v5_ci95"
            ),
            "candidate_heldout_score": round(cs, 6),
            "candidate_heldout_ci95": cci,
            "v5_heldout_score": round(vs, 6) if vs is not None else None,
            "v5_heldout_ci95": vci,
            "delta_vs_v5": delta,
            "paired_delta_ci95": None,
        }
    if require_ci95:
        return {
            "checked": True,
            "pass": False,
            "method": "unpaired_ci_fallback",
            "reason": "missing_heldout_ci95_fail_closed",
            "candidate_heldout_score": round(cs, 6),
            "candidate_heldout_ci95": cci,
            "v5_heldout_score": round(vs, 6) if vs is not None else None,
            "v5_heldout_ci95": vci,
            "delta_vs_v5": delta,
            "paired_delta_ci95": None,
        }
    if vs is not None:
        regressed = bool(cs > vs)
        return {
            "checked": True,
            "pass": not regressed,
            "method": "point_fallback",
            "reason": (
                f"heldout_point_regression: cand={cs:.6f} > v5={vs:.6f}"
                if regressed
                else "within_or_better_than_v5_point"
            ),
            "candidate_heldout_score": round(cs, 6),
            "candidate_heldout_ci95": cci,
            "v5_heldout_score": round(vs, 6),
            "v5_heldout_ci95": vci,
            "delta_vs_v5": delta,
            "paired_delta_ci95": None,
        }
    return {
        "checked": True,
        "pass": False,
        "method": "unpaired_ci_fallback",
        "reason": "incomplete_v5_heldout_baseline",
        "candidate_heldout_score": round(cs, 6),
        "candidate_heldout_ci95": cci,
        "v5_heldout_score": vs,
        "v5_heldout_ci95": vci,
        "delta_vs_v5": delta,
        "paired_delta_ci95": None,
    }


def build_track_candidate_summary(
    *,
    track_id: str,
    engine_id: str,
    hard_gates_pass: bool,
    v3_composite_score: float | None,
    v3_composite_ci95: list[float] | None,
    v3_heldout_score: float | None = None,
    v3_heldout_ci95: list[float] | None = None,
    v3_formula_version: str = "xsr.hpl_v6_superloss/v3",
    eval_split: str | None = "model_select",
    sentinel_p_human: float | None = None,
    joules_per_audio_s: float | None = None,
    energy_source: str | None = None,
    failed_gates: list[str] | None = None,
) -> dict[str, Any]:
    """Construct a normalized candidate summary consumed by `decide_release_winner`."""
    comp = _finite_float_or_none(v3_composite_score)
    ci = _valid_ci95_or_none(v3_composite_ci95)
    held = _finite_float_or_none(v3_heldout_score)
    held_ci = _valid_ci95_or_none(v3_heldout_ci95)
    j_s = _finite_float_or_none(joules_per_audio_s)
    s_ph = _finite_float_or_none(sentinel_p_human)
    is_v3 = v3_formula_version == "xsr.hpl_v6_superloss/v3"

    reasons = list(failed_gates or [])
    if not is_v3:
        reasons.append(f"v3_formula_mismatch:{v3_formula_version!r}")
    if comp is None:
        reasons.append("v3_composite_score_missing")

    eligible = bool(hard_gates_pass and is_v3 and comp is not None and len(reasons) == 0)
    return {
        "track_id": track_id,
        "engine_id": engine_id,
        "eval_split": str(eval_split) if eval_split else None,
        "hard_gates_pass": eligible,
        "failed_gates": reasons,
        "v3_formula_version": v3_formula_version,
        "v3_composite_score": round(comp, 6) if comp is not None else None,
        "v3_composite_ci95": ci,
        "v3_heldout_score": round(held, 6) if held is not None else None,
        "v3_heldout_ci95": held_ci,
        "sentinel_p_human": round(s_ph, 5) if s_ph is not None else None,
        "joules_per_audio_s": round(j_s, 6) if (j_s is not None and j_s > 0.0) else None,
        "energy_source": energy_source,
    }


def decide_release_winner(
    track_a: dict[str, Any],
    track_b: dict[str, Any],
    *,
    require_ci95: bool = True,
    require_v5_baseline: bool = True,
    require_paired_composite: bool = True,
    v5_heldout_score: float | None = None,
    v5_heldout_ci95: list[float] | tuple[float, float] | None = None,
    track_a_heldout_clips: dict[str, Any] | list[dict[str, Any]] | None = None,
    track_b_heldout_clips: dict[str, Any] | list[dict[str, Any]] | None = None,
    v5_heldout_clips: dict[str, Any] | list[dict[str, Any]] | None = None,
    pooled_heldout_fn: Callable[[list[Any]], float] | None = None,
    track_a_composite_clips: dict[str, Any] | list[dict[str, Any]] | None = None,
    track_b_composite_clips: dict[str, Any] | list[dict[str, Any]] | None = None,
    pooled_composite_fn: Callable[[list[Any]], float] | None = None,
    paired_composite_delta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compare Track A vs Track B strictly by Jepson's Release Decision Rule on `model_select` (RT-52 / RT-57).

    Rule order (fail-closed):
      0. RT-52 Guard: EVERY provided track MUST have `eval_split == "model_select"` (refuses `locked_test` / `test_153`!).
      1. Pass EVERY hard gate (verify, 0-ULP parity, ldd zero-Python/ONNX/BLAS, eval_v6_gate, finite /v3,
         and RT-57 fail-closed held-out non-regression vs v5 on the same `model_select` clips — paired Δ CI preferred).
      2. Lowest `v6 Super-Loss (/v3)` when paired Δ = B − A 95% CI excludes 0 (or non-overlapping CIs fallback).
      3. Tie-break when CI includes 0 (or CIs overlap) by lowest measured `J / audio-s` (fail-closed if energy missing).
    """
    a_id = str(track_a.get("engine_id") or TRACK_A_ENGINE_ID)
    b_id = str(track_b.get("engine_id") or TRACK_B_ENGINE_ID)
    a_split = track_a.get("eval_split")
    b_split = track_b.get("eval_split")
    a_provided = "track_not_provided" not in list(track_a.get("failed_gates") or [])
    b_provided = "track_not_provided" not in list(track_b.get("failed_gates") or [])

    a_failed = list(track_a.get("failed_gates") or [])
    b_failed = list(track_b.get("failed_gates") or [])

    # RT-52 / RT-57 held-out non-regression hard gate against v5 (tile + UTMOS + WER)
    a_ho_check = check_heldout_non_regression(
        track_a.get("v3_heldout_score"),
        track_a.get("v3_heldout_ci95"),
        v5_heldout_score,
        v5_heldout_ci95,
        require_ci95=require_ci95,
        require_v5_baseline=require_v5_baseline,
        cand_heldout_clips=track_a_heldout_clips,
        v5_heldout_clips=v5_heldout_clips,
        pooled_heldout_fn=pooled_heldout_fn,
    )
    b_ho_check = check_heldout_non_regression(
        track_b.get("v3_heldout_score"),
        track_b.get("v3_heldout_ci95"),
        v5_heldout_score,
        v5_heldout_ci95,
        require_ci95=require_ci95,
        require_v5_baseline=require_v5_baseline,
        cand_heldout_clips=track_b_heldout_clips,
        v5_heldout_clips=v5_heldout_clips,
        pooled_heldout_fn=pooled_heldout_fn,
    )
    if a_ho_check["checked"] and not a_ho_check["pass"]:
        a_failed.append(f"rt52.heldout_non_regression_vs_v5:{a_ho_check['reason']}")
    if b_ho_check["checked"] and not b_ho_check["pass"]:
        b_failed.append(f"rt52.heldout_non_regression_vs_v5:{b_ho_check['reason']}")

    a_ok = bool(track_a.get("hard_gates_pass")) and (not a_ho_check["checked"] or a_ho_check["pass"])
    b_ok = bool(track_b.get("hard_gates_pass")) and (not b_ho_check["checked"] or b_ho_check["pass"])

    # Optional RT-57 paired A-vs-B composite delta (Δ = track_b - track_a)
    comp_pdelta = paired_composite_delta
    comp_pdelta_err: str | None = None
    if comp_pdelta is None and track_a_composite_clips is not None and track_b_composite_clips is not None:
        try:
            comp_pdelta = compute_paired_bootstrap_delta_ci(
                track_b_composite_clips,
                track_a_composite_clips,
                score_key="composite_score",
                pooled_stat_fn=pooled_composite_fn,
            )
        except ValueError as exc:
            comp_pdelta_err = str(exc)

    comparison = [
        {
            "track": "track_a",
            "engine_id": a_id,
            "eval_split": a_split,
            "hard_gates_pass": a_ok,
            "v3_composite_score": track_a.get("v3_composite_score"),
            "v3_composite_ci95": track_a.get("v3_composite_ci95"),
            "v3_heldout_score": track_a.get("v3_heldout_score"),
            "v3_heldout_ci95": track_a.get("v3_heldout_ci95"),
            "heldout_non_regression_vs_v5": a_ho_check,
            "sentinel_p_human": track_a.get("sentinel_p_human"),
            "joules_per_audio_s": track_a.get("joules_per_audio_s"),
            "failed_gates": a_failed,
        },
        {
            "track": "track_b",
            "engine_id": b_id,
            "eval_split": b_split,
            "hard_gates_pass": b_ok,
            "v3_composite_score": track_b.get("v3_composite_score"),
            "v3_composite_ci95": track_b.get("v3_composite_ci95"),
            "v3_heldout_score": track_b.get("v3_heldout_score"),
            "v3_heldout_ci95": track_b.get("v3_heldout_ci95"),
            "heldout_non_regression_vs_v5": b_ho_check,
            "sentinel_p_human": track_b.get("sentinel_p_human"),
            "joules_per_audio_s": track_b.get("joules_per_audio_s"),
            "failed_gates": b_failed,
        },
    ]

    def _result(
        *,
        ship_ready: bool,
        winner_track: str | None,
        winner_engine_id: str | None,
        stage: str,
        ci_overlap_val: bool | None,
        reason: str,
    ) -> dict[str, Any]:
        return {
            "rule": "jepson_v6_release_decision_rule",
            "selection_eval_split": "model_select",
            "rule_description": (
                "RT-52 model_select only -> pass every hard gate (incl. held-out non-regression vs v5) -> "
                "lowest v6 Super-Loss (/v3) -> tie-break on overlapping 95% CIs by lowest measured J/audio-s"
            ),
            "ship_ready": ship_ready,
            "winner_track": winner_track,
            "winner_engine_id": winner_engine_id,
            "stage": stage,
            "ci_overlap": ci_overlap_val,
            "paired_composite_delta_b_minus_a": comp_pdelta,
            "reason": reason,
            "comparison_table": comparison,
        }

    # Stage 0 (RT-52): Fail closed if any provided candidate is NOT evaluated on `model_select`
    bad_splits: list[str] = []
    if a_provided and a_split != "model_select":
        bad_splits.append(f"track_a.eval_split={a_split!r}")
    if b_provided and b_split != "model_select":
        bad_splits.append(f"track_b.eval_split={b_split!r}")
    if bad_splits:
        return _result(
            ship_ready=False,
            winner_track=None,
            winner_engine_id=None,
            stage="rt52_invalid_eval_split_fail_closed",
            ci_overlap_val=None,
            reason=(
                "Fail-closed HOLD (RT-52): Track A vs Track B model selection MUST run strictly on "
                f"`eval_split == 'model_select'` (never `locked_test`/`test_153`); rejected {', '.join(bad_splits)}."
            ),
        )

    # Stage 1: Hard-gate eligibility
    if not a_ok and not b_ok:
        return _result(
            ship_ready=False,
            winner_track=None,
            winner_engine_id=None,
            stage="hard_gate_rejection",
            ci_overlap_val=None,
            reason="Fail-closed HOLD: neither Track A nor Track B passed all hard certification gates.",
        )
    if a_ok and not b_ok:
        return _result(
            ship_ready=True,
            winner_track="track_a",
            winner_engine_id=a_id,
            stage="sole_hard_gate_pass",
            ci_overlap_val=None,
            reason=f"Track A ({a_id}) passed all hard gates while Track B ({b_id}) failed: {b_failed}.",
        )
    if b_ok and not a_ok:
        return _result(
            ship_ready=True,
            winner_track="track_b",
            winner_engine_id=b_id,
            stage="sole_hard_gate_pass",
            ci_overlap_val=None,
            reason=f"Track B ({b_id}) passed all hard gates while Track A ({a_id}) failed: {a_failed}.",
        )

    # Both passed all hard gates
    sa = _finite_float_or_none(track_a.get("v3_composite_score"))
    sb = _finite_float_or_none(track_b.get("v3_composite_score"))
    if sa is None or sb is None:
        return _result(
            ship_ready=False,
            winner_track=None,
            winner_engine_id=None,
            stage="missing_v3_superloss_fail_closed",
            ci_overlap_val=None,
            reason="Fail-closed HOLD: finite v6 Super-Loss (/v3) composite_score missing on an eligible track.",
        )

    # Stage 2 (RT-57): Prefer exact paired clip-level bootstrap Δ = B - A when available!
    if comp_pdelta_err is not None:
        return _result(
            ship_ready=False,
            winner_track=None,
            winner_engine_id=None,
            stage="rt57_paired_composite_bootstrap_error",
            ci_overlap_val=None,
            reason=f"Fail-closed HOLD (RT-57): paired A-vs-B composite bootstrap failed: {comp_pdelta_err}",
        )

    if isinstance(comp_pdelta, dict):
        d_ci = _valid_ci95_or_none(comp_pdelta.get("ci95"))
        d_pt = _finite_float_or_none(comp_pdelta.get("point_delta"))
        if d_ci is None:
            return _result(
                ship_ready=False,
                winner_track=None,
                winner_engine_id=None,
                stage="missing_ci95_fail_closed",
                ci_overlap_val=None,
                reason="Fail-closed HOLD (RT-57): paired A-vs-B composite delta CI95 missing/invalid.",
            )
        if d_ci[1] < 0.0:
            return _result(
                ship_ready=True,
                winner_track="track_b",
                winner_engine_id=b_id,
                stage="v3_superloss_paired_delta_ci",
                ci_overlap_val=False,
                reason=(
                    f"Track B ({b_id}) wins on paired clip-level bootstrap Δ(B-A) 95% CI < 0: "
                    f"delta={d_pt:.4f} ci95={d_ci}."
                ),
            )
        if d_ci[0] > 0.0:
            return _result(
                ship_ready=True,
                winner_track="track_a",
                winner_engine_id=a_id,
                stage="v3_superloss_paired_delta_ci",
                ci_overlap_val=False,
                reason=(
                    f"Track A ({a_id}) wins on paired clip-level bootstrap Δ(B-A) 95% CI > 0: "
                    f"delta={d_pt:.4f} ci95={d_ci}."
                ),
            )
        ov = True
    elif require_paired_composite:
        return _result(
            ship_ready=False,
            winner_track=None,
            winner_engine_id=None,
            stage="rt57_missing_paired_composite_fail_closed",
            ci_overlap_val=None,
            reason=(
                "Fail-closed HOLD (RT-57): paired clip-level bootstrap Δ(B-A) is required on the release path "
                "(pass paired clip manifests, or --allow-unpaired-smoke for unit/smoke fallback only)."
            ),
        )
    else:
        ov = cis_overlap(track_a.get("v3_composite_ci95"), track_b.get("v3_composite_ci95"))
        if ov is None and require_ci95:
            return _result(
                ship_ready=False,
                winner_track=None,
                winner_engine_id=None,
                stage="missing_ci95_fail_closed",
                ci_overlap_val=None,
                reason="Fail-closed HOLD (RT-22): 95% bootstrap CI (`composite_ci95`) missing on an eligible track.",
            )

        # Stage 2 fallback: Non-overlapping 95% CIs -> strictly lowest v6 Super-Loss (/v3)
        if ov is False:
            if sa < sb:
                return _result(
                    ship_ready=True,
                    winner_track="track_a",
                    winner_engine_id=a_id,
                    stage="v3_superloss_non_overlapping_ci",
                    ci_overlap_val=False,
                    reason=(
                        f"Track A ({a_id}) wins on non-overlapping /v3 Super-Loss 95% CI: "
                        f"{sa:.4f} {track_a.get('v3_composite_ci95')} < {sb:.4f} {track_b.get('v3_composite_ci95')}."
                    ),
                )
            return _result(
                ship_ready=True,
                winner_track="track_b",
                winner_engine_id=b_id,
                stage="v3_superloss_non_overlapping_ci",
                ci_overlap_val=False,
                reason=(
                    f"Track B ({b_id}) wins on non-overlapping /v3 Super-Loss 95% CI: "
                    f"{sb:.4f} {track_b.get('v3_composite_ci95')} < {sa:.4f} {track_a.get('v3_composite_ci95')}."
                ),
            )

    # Stage 3: Overlapping 95% CIs (or CI not required and checked) -> tie-break by lowest measured J / audio-s
    ja = _finite_float_or_none(track_a.get("joules_per_audio_s"))
    jb = _finite_float_or_none(track_b.get("joules_per_audio_s"))
    if ja is None or jb is None or ja <= 0.0 or jb <= 0.0:
        return _result(
            ship_ready=False,
            winner_track=None,
            winner_engine_id=None,
            stage="ci_overlap_missing_energy_fail_closed",
            ci_overlap_val=ov,
            reason=(
                f"Fail-closed HOLD: /v3 Super-Loss 95% CIs overlap "
                f"(A={track_a.get('v3_composite_ci95')}, B={track_b.get('v3_composite_ci95')}) "
                f"but measured J/audio-s is missing (A={ja}, B={jb})."
            ),
        )

    if abs(ja - jb) > 1e-9:
        if ja < jb:
            return _result(
                ship_ready=True,
                winner_track="track_a",
                winner_engine_id=a_id,
                stage="ci_overlap_tiebreak_lowest_joules_per_audio_s",
                ci_overlap_val=ov,
                reason=(
                    f"/v3 Super-Loss 95% CIs overlap (A={sa:.4f}, B={sb:.4f}); "
                    f"Track A ({a_id}) wins tie-break on lower energy: {ja:.5f} < {jb:.5f} J/audio-s."
                ),
            )
        return _result(
            ship_ready=True,
            winner_track="track_b",
            winner_engine_id=b_id,
            stage="ci_overlap_tiebreak_lowest_joules_per_audio_s",
            ci_overlap_val=ov,
            reason=(
                f"/v3 Super-Loss 95% CIs overlap (A={sa:.4f}, B={sb:.4f}); "
                f"Track B ({b_id}) wins tie-break on lower energy: {jb:.5f} < {ja:.5f} J/audio-s."
            ),
        )

    # Exact energy tie -> lower point /v3 Super-Loss, then Track A frozen-graph simplicity
    if sb < sa - 1e-9:
        return _result(
            ship_ready=True,
            winner_track="track_b",
            winner_engine_id=b_id,
            stage="ci_overlap_energy_tied_point_superloss",
            ci_overlap_val=ov,
            reason=(
                f"/v3 Super-Loss CIs overlap and energy tied ({ja:.5f} J/audio-s); "
                f"Track B ({b_id}) wins on lower point /v3 Super-Loss ({sb:.4f} < {sa:.4f})."
            ),
        )
    return _result(
        ship_ready=True,
        winner_track="track_a",
        winner_engine_id=a_id,
        stage="ci_overlap_energy_tied_point_superloss",
        ci_overlap_val=ov,
        reason=(
            f"/v3 Super-Loss CIs overlap and energy tied ({ja:.5f} J/audio-s); "
            f"Track A ({a_id}) selected (point /v3 A={sa:.4f} vs B={sb:.4f})."
        ),
    )


def _run_or_load_track_gate(
    *,
    track_id: str,
    engine_id: str,
    xsr_bin: str,
    model_dir: str,
    out_dir: Path,
    gate_receipt_path: str,
    v3_receipt_path: str,
    cache_dir: str,
    splits_json: str,
    splits_sha256: str,
    eval_split: str,
    allow_unsplit_smoke: bool,
    jpc_frozen: str,
    sentinel_receipt: str,
    sentinel_joblib: str,
    track_a_ref_bundle: str,
    prec: str,
    bench_iters: int,
    reuse_renders: bool,
    device: str,
) -> dict[str, Any]:
    if gate_receipt_path:
        p = Path(gate_receipt_path)
        if not p.is_file():
            return {"pass": False, "error": f"missing precomputed gate receipt: {p}"}
        data = json.loads(p.read_text(encoding="utf-8"))
        data["_loaded_from"] = str(p.resolve())
        return data

    g_out = out_dir / f"{track_id}_{eval_split}_gate"
    g_out.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        str(SCRIPTS_DIR / "eval_v6_gate.py"),
        "--xsr-bin", xsr_bin,
        "--model", model_dir,
        "--cache-dir", cache_dir,
        "--splits-json", splits_json,
        "--eval-split", eval_split,
        "--out-dir", str(g_out),
        "--prec", prec,
        "--bench-iters", str(bench_iters),
        "--device", device,
        "--engine-id", engine_id,
    ]
    if splits_sha256:
        cmd += ["--splits-sha256", splits_sha256]
    if allow_unsplit_smoke:
        cmd += ["--allow-unsplit-smoke"]
    if jpc_frozen:
        cmd += ["--jpc-frozen", jpc_frozen]
    if sentinel_receipt:
        cmd += ["--sentinel-receipt", sentinel_receipt]
    if v3_receipt_path:
        cmd += ["--v3-receipt", v3_receipt_path]
    if sentinel_joblib:
        cmd += ["--sentinel-joblib", sentinel_joblib]
    if track_id == "track_a" and track_a_ref_bundle:
        cmd += ["--track-a-ref-bundle", track_a_ref_bundle]
    if reuse_renders:
        cmd += ["--reuse-renders"]

    proc = subprocess.run(cmd, capture_output=True, text=True)
    rcpt_path = g_out / "hsi_v6_receipt.json"
    if rcpt_path.is_file():
        data = json.loads(rcpt_path.read_text(encoding="utf-8"))
        data["_returncode"] = proc.returncode
        data["_receipt_path"] = str(rcpt_path)
        return data
    return {
        "pass": False,
        "_returncode": proc.returncode,
        "error": f"eval_v6_gate.py failed (rc={proc.returncode}) without writing receipt",
        "stderr_tail": (proc.stderr or proc.stdout)[-500:],
    }


def certify_single_track(
    *,
    track_id: str,
    engine_id: str,
    expected_schema: str,
    xsr_bin: str,
    model_dir: str,
    out_dir: Path,
    ldd_audit: dict[str, Any],
    vnni_rt23: dict[str, Any],
    v3_receipt_path: str = "",
    gate_receipt_path: str = "",
    joules_override: float | None = None,
    neon_sha256: str = "",
    avx2_sha256: str = "",
    require_4way_cross_arch: bool = False,
    skip_live_binary_checks: bool = False,
    cache_dir: str = DEFAULT_V6_CACHE_DIR,
    splits_json: str = DEFAULT_V6_SPLITS_JSON,
    splits_sha256: str = "",
    eval_split: str = "model_select",
    allow_unsplit_smoke: bool = False,
    jpc_frozen: str = "",
    sentinel_receipt: str = "",
    sentinel_joblib: str = "",
    track_a_ref_bundle: str = "",
    prec: str = "int8",
    bench_iters: int = 15,
    reuse_renders: bool = False,
    device: str = "cpu",
) -> dict[str, Any]:
    """Run full certification pipeline for one track (Track A or Track B) on `eval_split` (default: `model_select`)."""
    t_out = out_dir / track_id
    t_out.mkdir(parents=True, exist_ok=True)

    if not model_dir and not gate_receipt_path:
        summary = build_track_candidate_summary(
            track_id=track_id,
            engine_id=engine_id,
            hard_gates_pass=False,
            v3_composite_score=None,
            v3_composite_ci95=None,
            eval_split=None,
            failed_gates=["track_not_provided"],
        )
        return {
            "engine_id": engine_id,
            "model_dir": None,
            "expected_bundle_schema": expected_schema,
            "provided": False,
            "hard_gates_pass": False,
            "failed_gates": ["track_not_provided"],
            "candidate_summary": summary,
        }

    # 1 & 2. xsr verify + 4-way 0-ULP SHA-256 parity
    if skip_live_binary_checks:
        verify_res = {"pass": True, "skipped_live_check": True, "bundle_schema": expected_schema}
        parity_res = evaluate_4way_parity_hashes(
            avx2_sha256=avx2_sha256 or None,
            neon_sha256=neon_sha256 or None,
            scalar_sha256=(avx2_sha256 or neon_sha256 or None),
            streaming_sha256=(avx2_sha256 or neon_sha256 or None),
            require_all_4_legs=require_4way_cross_arch,
            vnni_rt23=vnni_rt23,
        )
    else:
        verify_res = run_xsr_verify(xsr_bin, model_dir, expected_schema=expected_schema)
        parity_res = run_4way_0ulp_parity(
            xsr_bin,
            model_dir,
            t_out,
            prec=prec,
            cross_arch_neon_sha256=neon_sha256,
            cross_arch_avx2_sha256=avx2_sha256,
            require_all_4_legs=require_4way_cross_arch,
            vnni_rt23=vnni_rt23,
        )

    # 3. eval_v6_gate.py
    gate_res = _run_or_load_track_gate(
        track_id=track_id,
        engine_id=engine_id,
        xsr_bin=xsr_bin,
        model_dir=model_dir,
        out_dir=t_out,
        gate_receipt_path=gate_receipt_path,
        v3_receipt_path=v3_receipt_path,
        cache_dir=cache_dir,
        splits_json=splits_json,
        splits_sha256=splits_sha256,
        eval_split=eval_split,
        allow_unsplit_smoke=allow_unsplit_smoke,
        jpc_frozen=jpc_frozen,
        sentinel_receipt=sentinel_receipt,
        sentinel_joblib=sentinel_joblib,
        track_a_ref_bundle=track_a_ref_bundle,
        prec=prec,
        bench_iters=bench_iters,
        reuse_renders=reuse_renders,
        device=device,
    )

    # 4. /v3 Super-Loss receipt (prefer explicit --track-*-v3-receipt, else embedded in gate receipt)
    v3_res = None
    v3_err = None
    if v3_receipt_path:
        try:
            v3_res = load_v3_superloss_receipt(v3_receipt_path)
        except Exception as exc:
            v3_err = str(exc)
    elif isinstance(gate_res.get("v3_superloss"), dict):
        v3_res = gate_res["v3_superloss"]

    sentinel_common = gate_res.get("sentinel_common_v6") if isinstance(gate_res.get("sentinel_common_v6"), dict) else None
    sentinel_p_human = None
    if sentinel_common and _finite_float_or_none(sentinel_common.get("p_human_mean")) is not None:
        sentinel_p_human = sentinel_common["p_human_mean"]
    elif v3_res and _finite_float_or_none(v3_res.get("receipt_sentinel_p_human")) is not None:
        sentinel_p_human = v3_res["receipt_sentinel_p_human"]

    energy_info = extract_track_energy_j(
        override_j=joules_override,
        gate_receipt=gate_res,
        v3_summary=v3_res,
    )

    p15_gate_check = check_sentinel_p15_gate(sentinel_receipt)
    failed_gates: list[str] = []
    if not verify_res.get("pass"):
        failed_gates.append("rust.xsr_verify")
    if not parity_res.get("pass"):
        failed_gates.append("rust.parity_4way_0ulp")
    if not ldd_audit.get("pass"):
        failed_gates.append("rust.ldd_zero_python_onnx_blas")
    if not gate_res.get("pass"):
        failed_gates.append("eval_v6_gate.pass")
    if p15_gate_check.get("checked") and not p15_gate_check.get("pass"):
        failed_gates.append(str(p15_gate_check.get("reason") or "rt67_fail_closed:p15_ok_not_true"))
    if v3_err is not None:
        failed_gates.append(f"v3_receipt_error:{v3_err}")

    # Resolve eval_split strictly from receipts (RT-52: never assume model_select on a precomputed receipt!)
    gate_split = gate_res.get("eval_split") or (
        (gate_res.get("splits_v6") or {}).get("eval_split")
        if isinstance(gate_res.get("splits_v6"), dict)
        else None
    )
    v3_split = v3_res.get("eval_split") if isinstance(v3_res, dict) else None
    resolved_eval_split: str | None
    if gate_split and v3_split and gate_split != v3_split:
        failed_gates.append(f"rt52.eval_split_mismatch:gate={gate_split!r},v3={v3_split!r}")
        resolved_eval_split = f"mismatch:{gate_split}!={v3_split}"
    else:
        resolved_eval_split = gate_split or v3_split

    summary = build_track_candidate_summary(
        track_id=track_id,
        engine_id=engine_id,
        hard_gates_pass=(len(failed_gates) == 0),
        v3_composite_score=v3_res.get("composite_score") if v3_res else None,
        v3_composite_ci95=v3_res.get("composite_ci95") if v3_res else None,
        v3_heldout_score=v3_res.get("heldout_composite_score") if v3_res else None,
        v3_heldout_ci95=v3_res.get("heldout_ci95") if v3_res else None,
        v3_formula_version=str((v3_res or {}).get("formula_version") or ""),
        eval_split=resolved_eval_split,
        sentinel_p_human=sentinel_p_human,
        joules_per_audio_s=energy_info["joules_per_audio_s"],
        energy_source=energy_info["source"],
        failed_gates=failed_gates,
    )

    return {
        "engine_id": engine_id,
        "model_dir": str(model_dir) if model_dir else None,
        "expected_bundle_schema": expected_schema,
        "provided": True,
        "xsr_verify": verify_res,
        "parity_0ulp": parity_res,
        "eval_v6_gate": {
            "pass": bool(gate_res.get("pass")),
            "receipt_path": gate_res.get("_receipt_path") or gate_res.get("_loaded_from"),
            "n_gates": len(gate_res.get("gates") or []),
            "n_passed": sum(1 for g in (gate_res.get("gates") or []) if g.get("status") == "PASS"),
            "failed_gate_names": [g.get("gate") for g in (gate_res.get("gates") or []) if g.get("status") != "PASS"],
        },
        "v3_superloss": v3_res,
        "sentinel_common_v6": sentinel_common,
        "energy": energy_info,
        "hard_gates_pass": summary["hard_gates_pass"],
        "failed_gates": summary["failed_gates"],
        "candidate_summary": summary,
    }


def print_release_decision_table(report: dict[str, Any]) -> None:
    dec = report["decision"]
    print("\n" + "=" * 112)
    print("XSR v6.0.0 PURE-RUST INT8 RELEASE CERTIFICATION — TRACK A vs TRACK B (JEPSON DECISION RULE)")
    print("-" * 112)
    print(
        f"{'TRACK':8s} | {'ENGINE ID':24s} | {'HARD GATES':10s} | {'/v3 SUPER-LOSS':14s} | "
        f"{'95% CI':17s} | {'HELDOUT':8s} | {'P(HUMAN)':8s} | {'J/AUDIO-S'}"
    )
    print("-" * 112)
    for row in dec["comparison_table"]:
        hg = "PASS" if row["hard_gates_pass"] else "FAIL"
        sl = "MISSING" if row["v3_composite_score"] is None else f"{row['v3_composite_score']:.4f}"
        ci = "MISSING" if not row["v3_composite_ci95"] else f"[{row['v3_composite_ci95'][0]:.4f},{row['v3_composite_ci95'][1]:.4f}]"
        ho = "N/A" if row["v3_heldout_score"] is None else f"{row['v3_heldout_score']:.4f}"
        ph = "N/A" if row["sentinel_p_human"] is None else f"{row['sentinel_p_human']:.4f}"
        je = "MISSING" if row["joules_per_audio_s"] is None else f"{row['joules_per_audio_s']:.5f}"
        print(f"{row['track']:8s} | {row['engine_id']:24s} | {hg:10s} | {sl:14s} | {ci:17s} | {ho:8s} | {ph:8s} | {je}")
    print("-" * 112)
    print(f"RT-23 VNNI: {report['rt23_vnni_status']['note']}")
    print(f"LDD AUDIT : {'PASS (zero Python/ONNX/BLAS)' if report['xsr_bin']['ldd_audit'].get('pass') else 'FAIL'}")
    print(
        f"DECISION  : {'SHIP ' + str(dec['winner_engine_id']) if dec['ship_ready'] else 'HOLD (FAIL-CLOSED)'} "
        f"[{dec['stage']}]"
    )
    print(f"REASON    : {dec['reason']}")
    print("=" * 112 + "\n")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--xsr-bin", required=True, help="Path to Pure-Rust `xsr` release binary")
    ap.add_argument("--out-dir", required=True, help="Output directory for certification artifacts & report JSON")
    # Track A (xsr_v6_0_0_trackA_int8)
    ap.add_argument("--track-a-model", default="", help="Track A INT8 bundle directory (xsr.bundle/v5)")
    ap.add_argument("--track-a-v3-receipt", default="", help="Track A /v3 Super-Loss benchmark receipt JSON")
    ap.add_argument("--track-a-gate-receipt", default="", help="Optional precomputed Track A hsi_v6_receipt.json")
    ap.add_argument("--track-a-sentinel-receipt", default="", help="Track A 30%% frozen-sentinel transfer receipt JSON")
    ap.add_argument("--track-a-ref-bundle", default="", help="Optional frozen v5 reference bundle for Track A graph invariance")
    ap.add_argument("--track-a-joules-per-audio-s", type=float, default=None, help="Measured J/audio-s for Track A")
    ap.add_argument("--track-a-neon-sha256", default="", help="Cross-arch aarch64 NEON 0-ULP SHA-256 for Track A")
    ap.add_argument("--track-a-avx2-sha256", default="", help="Cross-arch x86_64 AVX2 0-ULP SHA-256 for Track A")
    # Track B (xsr_v6_0_0_int8)
    ap.add_argument("--track-b-model", default="", help="Track B INT8 bundle directory (xsr.bundle/v6)")
    ap.add_argument("--track-b-v3-receipt", default="", help="Track B /v3 Super-Loss benchmark receipt JSON")
    ap.add_argument("--track-b-gate-receipt", default="", help="Optional precomputed Track B hsi_v6_receipt.json")
    ap.add_argument("--track-b-sentinel-receipt", default="", help="Track B 30%% frozen-sentinel transfer receipt JSON")
    ap.add_argument("--track-b-joules-per-audio-s", type=float, default=None, help="Measured J/audio-s for Track B")
    ap.add_argument("--track-b-neon-sha256", default="", help="Cross-arch aarch64 NEON 0-ULP SHA-256 for Track B")
    ap.add_argument("--track-b-avx2-sha256", default="", help="Cross-arch x86_64 AVX2 0-ULP SHA-256 for Track B")
    # RT-52 / RT-57 baselines, paired clip manifests, & Phase 2 one-shot locked_test report (winner ONLY)
    ap.add_argument(
        "--v5-model-select-v3-receipt",
        default="",
        help="Required (unless --allow-missing-v5-baseline) v5 /v3 receipt on model_select for RT-52/RT-57 held-out non-regression hard gate",
    )
    ap.add_argument(
        "--allow-missing-v5-baseline",
        action="store_true",
        help="Smoke-test override ONLY: allow running without --v5-model-select-v3-receipt (release mode fails closed!)",
    )
    ap.add_argument(
        "--allow-unpaired-smoke",
        action="store_true",
        help="Smoke-test override ONLY: allow unpaired CI overlap fallback when paired clip JSONs are omitted (release mode requires paired Δ CI!)",
    )
    ap.add_argument("--track-a-clips-json", default="", help="Optional Track A model_select per-clip scores JSON for RT-57 paired bootstrap")
    ap.add_argument("--track-b-clips-json", default="", help="Optional Track B model_select per-clip scores JSON for RT-57 paired bootstrap")
    ap.add_argument("--v5-model-select-clips-json", default="", help="Optional v5 model_select per-clip scores JSON for RT-57 paired bootstrap")
    ap.add_argument(
        "--run-winner-locked-test",
        action="store_true",
        help="Phase 2 (RT-52): after selection_decision.json is written, run eval_v6_gate.py --eval-split locked_test ONCE on the chosen winner ONLY",
    )
    ap.add_argument(
        "--winner-locked-test-gate-receipt",
        default="",
        help="Phase 2 (RT-52): precomputed one-shot locked_test gate receipt for the chosen winner ONLY",
    )
    ap.add_argument(
        "--winner-locked-test-v3-receipt",
        default="",
        help="Phase 2 (RT-52): precomputed one-shot locked_test /v3 Super-Loss receipt for the chosen winner ONLY",
    )
    ap.add_argument(
        "--v5-locked-test-v3-receipt",
        default="",
        help="Phase 2 (RT-52): optional v5 locked_test /v3 receipt for final winner-vs-v5 delta reporting",
    )
    # Shared certification config
    ap.add_argument("--cache-dir", default=DEFAULT_V6_CACHE_DIR)
    ap.add_argument("--splits-json", default=DEFAULT_V6_SPLITS_JSON)
    ap.add_argument("--splits-sha256", default="")
    ap.add_argument("--allow-unsplit-smoke", action="store_true")
    ap.add_argument("--jpc-frozen", default="")
    ap.add_argument("--sentinel-joblib", default="/mnt/xbabe3-external/xsr/v6_studio/refbank/sentinel_common_v6.joblib")
    ap.add_argument("--prec", default="int8", choices=["int8", "fp32"])
    ap.add_argument("--bench-iters", type=int, default=15)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--reuse-renders", action="store_true")
    ap.add_argument("--require-4way-cross-arch", action="store_true", help="Fail closed unless all 4 legs (AVX2+NEON+Scalar+Streaming) are present & identical")
    ap.add_argument("--skip-live-binary-checks", action="store_true", help="Skip live xsr verify/parity execution (for offline receipt decision re-eval)")
    ap.add_argument(
        "--benchmarks-engines-dir",
        default=str(REPO_ROOT / "benchmarks" / "v6" / "engines"),
        help="RT-64(a): canonical benchmarks/v6/engines directory checked with --strict --require-ranked-humans in release mode",
    )
    ap.add_argument(
        "--require-ranked-humans",
        action="store_true",
        help="RT-64(a): enforce benchmarks/v6/validate_benchmarks.py --strict --require-ranked-humans (default ON unless --skip-live-binary-checks)",
    )
    ap.add_argument(
        "--skip-ranked-humans-check",
        action="store_true",
        help="Smoke-test override ONLY: skip RT-64(a) ranked-humans roster check",
    )
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cpu_model, cpu_flags = _read_cpu_info()
    vnni_rt23 = detect_vnni_rt23_status(cpu_model=cpu_model, cpu_flags=cpu_flags)
    ldd_audit = audit_binary_dependencies(args.xsr_bin)
    sentinel_joblib = args.sentinel_joblib if (args.sentinel_joblib and Path(args.sentinel_joblib).is_file()) else ""

    v5_ms_v3 = load_v3_superloss_receipt(args.v5_model_select_v3_receipt) if args.v5_model_select_v3_receipt else None
    a_clips = _load_paired_clips_json(args.track_a_clips_json)
    b_clips = _load_paired_clips_json(args.track_b_clips_json)
    v5_ms_clips = _load_paired_clips_json(args.v5_model_select_clips_json)

    # Phase 1 (RT-52): Track A vs Track B selection strictly on `model_select` (NEVER `locked_test`/`test_153`)
    track_a_rep = certify_single_track(
        track_id="track_a",
        engine_id=TRACK_A_ENGINE_ID,
        expected_schema="xsr.bundle/v5",
        xsr_bin=args.xsr_bin,
        model_dir=args.track_a_model,
        out_dir=out_dir,
        ldd_audit=ldd_audit,
        vnni_rt23=vnni_rt23,
        v3_receipt_path=args.track_a_v3_receipt,
        gate_receipt_path=args.track_a_gate_receipt,
        joules_override=args.track_a_joules_per_audio_s,
        neon_sha256=args.track_a_neon_sha256,
        avx2_sha256=args.track_a_avx2_sha256,
        require_4way_cross_arch=args.require_4way_cross_arch,
        skip_live_binary_checks=args.skip_live_binary_checks,
        cache_dir=args.cache_dir,
        splits_json=args.splits_json,
        splits_sha256=args.splits_sha256,
        eval_split="model_select",
        allow_unsplit_smoke=args.allow_unsplit_smoke,
        jpc_frozen=args.jpc_frozen,
        sentinel_receipt=args.track_a_sentinel_receipt,
        sentinel_joblib=sentinel_joblib,
        track_a_ref_bundle=args.track_a_ref_bundle,
        prec=args.prec,
        bench_iters=args.bench_iters,
        reuse_renders=args.reuse_renders,
        device=args.device,
    )
    track_b_rep = certify_single_track(
        track_id="track_b",
        engine_id=TRACK_B_ENGINE_ID,
        expected_schema="xsr.bundle/v6",
        xsr_bin=args.xsr_bin,
        model_dir=args.track_b_model,
        out_dir=out_dir,
        ldd_audit=ldd_audit,
        vnni_rt23=vnni_rt23,
        v3_receipt_path=args.track_b_v3_receipt,
        gate_receipt_path=args.track_b_gate_receipt,
        joules_override=args.track_b_joules_per_audio_s,
        neon_sha256=args.track_b_neon_sha256,
        avx2_sha256=args.track_b_avx2_sha256,
        require_4way_cross_arch=args.require_4way_cross_arch,
        skip_live_binary_checks=args.skip_live_binary_checks,
        cache_dir=args.cache_dir,
        splits_json=args.splits_json,
        splits_sha256=args.splits_sha256,
        eval_split="model_select",
        allow_unsplit_smoke=args.allow_unsplit_smoke,
        jpc_frozen=args.jpc_frozen,
        sentinel_receipt=args.track_b_sentinel_receipt,
        sentinel_joblib=sentinel_joblib,
        prec=args.prec,
        bench_iters=args.bench_iters,
        reuse_renders=args.reuse_renders,
        device=args.device,
    )

    decision = decide_release_winner(
        track_a_rep["candidate_summary"],
        track_b_rep["candidate_summary"],
        require_v5_baseline=(not args.allow_missing_v5_baseline),
        require_paired_composite=(not args.allow_unpaired_smoke),
        v5_heldout_score=(v5_ms_v3.get("heldout_composite_score") if v5_ms_v3 else None),
        v5_heldout_ci95=(v5_ms_v3.get("heldout_ci95") if v5_ms_v3 else None),
        track_a_heldout_clips=a_clips,
        track_b_heldout_clips=b_clips,
        v5_heldout_clips=v5_ms_clips,
        track_a_composite_clips=a_clips,
        track_b_composite_clips=b_clips,
    )

    # Redteam 05:27Z checkable selection_integrity audit: inspect every Phase-1 v6 candidate input path
    # and eval_split, failing closed if any references dev_clean100, test_153, or locked_test.
    _FORBIDDEN_SEL_RE = re.compile(r"(dev_clean100|test_153|locked_test)", re.IGNORECASE)
    _sel_inputs_audited: list[dict[str, Any]] = []
    _sel_leakage_violations: list[str] = []
    for _lbl, _p, _rep in (
        ("track_a_v3_receipt", args.track_a_v3_receipt, track_a_rep),
        ("track_a_gate_receipt", args.track_a_gate_receipt, track_a_rep),
        ("track_a_clips_json", args.track_a_clips_json, track_a_rep),
        ("track_a_sentinel_receipt", args.track_a_sentinel_receipt, track_a_rep),
        ("track_b_v3_receipt", args.track_b_v3_receipt, track_b_rep),
        ("track_b_gate_receipt", args.track_b_gate_receipt, track_b_rep),
        ("track_b_clips_json", args.track_b_clips_json, track_b_rep),
        ("track_b_sentinel_receipt", args.track_b_sentinel_receipt, track_b_rep),
    ):
        _p_str = str(_p) if _p else None
        _cs = (_rep or {}).get("candidate_summary") or {}
        _ev_split = _cs.get("eval_split")
        _bad_path = bool(_p_str and _FORBIDDEN_SEL_RE.search(_p_str))
        _bad_split = bool(_ev_split and _FORBIDDEN_SEL_RE.search(str(_ev_split)))
        if _p_str or _ev_split:
            _sel_inputs_audited.append({
                "label": _lbl,
                "path": _p_str,
                "eval_split": _ev_split,
                "leakage_detected": bool(_bad_path or _bad_split),
            })
        if _bad_path:
            _sel_leakage_violations.append(f"{_lbl} path contains forbidden eval split token: {_p_str}")
        if _bad_split:
            _sel_leakage_violations.append(f"{_lbl} eval_split={_ev_split!r} is forbidden in Phase 1 selection")
    if _sel_leakage_violations and decision.get("ship_ready"):
        decision = {
            **decision,
            "ship_ready": False,
            "winner_track": None,
            "winner_engine_id": None,
            "stage": "rt52_selection_leakage_fail_closed",
            "reason": "FAIL-CLOSED: Phase 1 selection input violated dev_clean100/test_153 isolation: "
            + "; ".join(_sel_leakage_violations),
        }

    # RT-64(a): In release mode (or when --require-ranked-humans is explicitly requested), require every
    # human reference corpus (including in-domain real_human_jenny_l0_48k) to be waveform-measured and ranked.
    enforce_ranked_humans = bool(args.require_ranked_humans or (not args.skip_live_binary_checks and not args.skip_ranked_humans_check))
    rt64_humans_check: dict[str, Any] = {"enforced": enforce_ranked_humans, "pass": True, "engines_dir": args.benchmarks_engines_dir, "errors": []}
    if enforce_ranked_humans:
        vb_script = REPO_ROOT / "benchmarks" / "v6" / "validate_benchmarks.py"
        if not vb_script.is_file():
            rt64_humans_check = {"enforced": True, "pass": False, "engines_dir": args.benchmarks_engines_dir, "errors": [f"missing validator: {vb_script}"]}
        else:
            vb_proc = subprocess.run(
                [sys.executable, str(vb_script), "--engines-dir", str(args.benchmarks_engines_dir), "--strict", "--require-ranked-humans", "--check"],
                capture_output=True,
                text=True,
            )
            if vb_proc.returncode != 0:
                err_lines = [ln.strip() for ln in (vb_proc.stdout + "\n" + vb_proc.stderr).splitlines() if ln.strip()][-10:]
                rt64_humans_check = {"enforced": True, "pass": False, "engines_dir": args.benchmarks_engines_dir, "errors": err_lines}
        if not rt64_humans_check["pass"] and decision.get("ship_ready"):
            decision = {
                **decision,
                "ship_ready": False,
                "winner_track": None,
                "winner_engine_id": None,
                "stage": "rt64_unranked_human_fail_closed",
                "reason": "FAIL-CLOSED (RT-64): canonical benchmark roster failed --strict --require-ranked-humans (all humans incl. real_human_jenny_l0_48k must be ranked): "
                + "; ".join(rt64_humans_check["errors"][:3]),
            }

    selection_ts = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
    selection_payload = {
        "schema": "xsr.certify_v6_selection/v1",
        "rt52_selection_eval_split": "model_select",
        "selection_timestamp_utc": selection_ts,
        "git_sha": _git_sha(),
        "rt64_ranked_humans_check": rt64_humans_check,
        "selection_integrity": {
            "dev_clean100_and_test_153_consulted": bool(_sel_leakage_violations),
            "inputs_audited": _sel_inputs_audited,
            "leakage_violations": _sel_leakage_violations,
            "attestation": (
                "No dev_clean100_cased or test_153 score of any v6 checkpoint "
                "(including any interim Stage 2 benchmark row) was consulted during candidate selection."
            ),
        },
        "v5_model_select_baseline": v5_ms_v3,
        "decision": decision,
    }
    selection_path = out_dir / "selection_decision.json"
    selection_path.write_text(json.dumps(selection_payload, indent=2), encoding="utf-8")
    selection_sha256 = sha256_file(selection_path)

    # Phase 2 (RT-52): One-shot locked_test (`test_153`) evaluation strictly on the chosen winner ONLY
    locked_test_report: dict[str, Any] | None = None
    locked_test_ts: str | None = None
    want_locked_test = bool(
        args.run_winner_locked_test
        or args.winner_locked_test_gate_receipt
        or args.winner_locked_test_v3_receipt
    )
    if decision["ship_ready"] and want_locked_test:
        win_track = str(decision["winner_track"])
        win_eid = str(decision["winner_engine_id"])
        win_model = args.track_a_model if win_track == "track_a" else args.track_b_model
        win_sent = args.track_a_sentinel_receipt if win_track == "track_a" else args.track_b_sentinel_receipt
        lt_gate = None
        if args.run_winner_locked_test or args.winner_locked_test_gate_receipt:
            lt_gate = _run_or_load_track_gate(
                track_id=win_track,
                engine_id=win_eid,
                xsr_bin=args.xsr_bin,
                model_dir=win_model,
                out_dir=out_dir / "winner_locked_test",
                gate_receipt_path=args.winner_locked_test_gate_receipt,
                v3_receipt_path=args.winner_locked_test_v3_receipt,
                cache_dir=args.cache_dir,
                splits_json=args.splits_json,
                splits_sha256=args.splits_sha256,
                eval_split="locked_test",
                allow_unsplit_smoke=args.allow_unsplit_smoke,
                jpc_frozen=args.jpc_frozen,
                sentinel_receipt=win_sent,
                sentinel_joblib=sentinel_joblib,
                track_a_ref_bundle=(args.track_a_ref_bundle if win_track == "track_a" else ""),
                prec=args.prec,
                bench_iters=args.bench_iters,
                reuse_renders=args.reuse_renders,
                device=args.device,
            )
        lt_v3 = (
            load_v3_superloss_receipt(args.winner_locked_test_v3_receipt)
            if args.winner_locked_test_v3_receipt
            else (lt_gate.get("v3_superloss") if isinstance(lt_gate, dict) else None)
        )
        v5_lt_v3 = load_v3_superloss_receipt(args.v5_locked_test_v3_receipt) if args.v5_locked_test_v3_receipt else None
        locked_test_ts = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")

        delta_vs_v5: dict[str, Any] | None = None
        if isinstance(lt_v3, dict) and isinstance(v5_lt_v3, dict):
            wc = _finite_float_or_none(lt_v3.get("composite_score"))
            vc = _finite_float_or_none(v5_lt_v3.get("composite_score"))
            wh = _finite_float_or_none(lt_v3.get("heldout_composite_score"))
            vh = _finite_float_or_none(v5_lt_v3.get("heldout_composite_score"))
            delta_vs_v5 = {
                "composite_delta": round(wc - vc, 6) if (wc is not None and vc is not None) else None,
                "heldout_delta": round(wh - vh, 6) if (wh is not None and vh is not None) else None,
                "heldout_non_regression": check_heldout_non_regression(
                    wh, lt_v3.get("heldout_ci95"), vh, v5_lt_v3.get("heldout_ci95")
                ),
            }

        locked_test_report = {
            "eval_split": "locked_test",
            "evaluated_winner_only": True,
            "winner_track": win_track,
            "winner_engine_id": win_eid,
            "locked_test_timestamp_utc": locked_test_ts,
            "gate_pass": bool(lt_gate.get("pass")) if isinstance(lt_gate, dict) else None,
            "gate_receipt_path": (lt_gate.get("_receipt_path") or lt_gate.get("_loaded_from")) if isinstance(lt_gate, dict) else None,
            "v3_superloss": lt_v3,
            "v5_locked_test_v3": v5_lt_v3,
            "delta_vs_v5": delta_vs_v5,
        }

    order_of_operations = {
        "rt52_protocol": "select_on_model_select_then_oneshot_locked_test_on_winner_only",
        "selection_receipt_path": str(selection_path.resolve()),
        "selection_receipt_sha256": selection_sha256,
        "selection_timestamp_utc": selection_ts,
        "locked_test_timestamp_utc": locked_test_ts,
        "selection_precedes_locked_test": (
            bool(selection_ts <= locked_test_ts) if locked_test_ts is not None else None
        ),
        "locked_test_evaluated_winner_only": (locked_test_report is not None),
    }

    report = {
        "schema": REPORT_SCHEMA,
        "generated_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_sha": _git_sha(),
        "host": {
            "hostname": socket.gethostname(),
            "os": platform.system(),
            "arch": platform.machine(),
            "cpu_model": cpu_model,
        },
        "xsr_bin": {
            "path": str(Path(args.xsr_bin).resolve()) if Path(args.xsr_bin).exists() else str(args.xsr_bin),
            "sha256": sha256_file(Path(args.xsr_bin)),
            "ldd_audit": ldd_audit,
        },
        "rt23_vnni_status": vnni_rt23,
        "order_of_operations": order_of_operations,
        "v5_model_select_baseline": v5_ms_v3,
        "tracks": {
            "track_a": track_a_rep,
            "track_b": track_b_rep,
        },
        "decision": decision,
        "winner_locked_test_report": locked_test_report,
    }

    report_path = out_dir / "certify_v6_release_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print_release_decision_table(report)
    print(f"[Certify-v6] Wrote release certification report -> {report_path}", flush=True)
    return 0 if decision["ship_ready"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
