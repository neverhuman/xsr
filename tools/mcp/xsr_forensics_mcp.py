#!/usr/bin/env python3
"""XSR v5.0.0 Audio Forensics MCP Server (`xsr-forensics`).

Exposes waveform-physics forensic audits against the ground-truth Jenny L0 audit:
  - audit_wav_forensics: wraps scripts/audit_jenny_l0_v5.py metrics & compares vs L0 / v4
  - compare_2ms_transport: runs xsr.hvo5.transport.ConsonantTemporalTransportLoss
  - check_cross_seed_cosine: runs xsr.hvo5.frication.two_draw_diversity_loss
"""
from __future__ import annotations

import glob
import json
import os
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(REPO_ROOT / "python" / "xsr"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from mcp_stdio import McpStdioServer

DEFAULT_L0_AUDIT_JSON = "/mnt/xbabe3-external/xsr/v5_studio/audit_jenny_l0_v5.json"
SR = 48_000


def _read_mono_48k(path: str) -> "Any":
    import numpy as np
    import scipy.signal as sig
    import soundfile as sf

    y, sr = sf.read(path, dtype="float64")
    if y.ndim > 1:
        y = y.mean(axis=1)
    if sr != SR:
        from math import gcd

        g = gcd(SR, int(sr))
        y = sig.resample_poly(y, SR // g, int(sr) // g).astype(np.float64)
    return y


def _collect_wavs(path: str, limit: int = 40) -> tuple[list[Any], list[str]]:
    p = Path(path)
    if p.is_file():
        return [_read_mono_48k(str(p))], [str(p)]
    if p.is_dir():
        files = sorted(glob.glob(str(p / "*.wav")))[:limit]
        if not files:
            raise FileNotFoundError(f"No .wav files found in directory: {path}")
        return [_read_mono_48k(f) for f in files], files
    raise FileNotFoundError(f"WAV path not found: {path}")


def _collect_wav_pairs(path_a: str, path_b: str, limit: int = 40) -> list[tuple[str, str, str]]:
    pa, pb = Path(path_a), Path(path_b)
    if pa.is_file() and pb.is_file():
        return [(pa.name, str(pa), str(pb))]
    if pa.is_dir() and pb.is_dir():
        map_a = {Path(f).name: f for f in sorted(glob.glob(str(pa / "*.wav")))}
        map_b = {Path(f).name: f for f in sorted(glob.glob(str(pb / "*.wav")))}
        common = sorted(set(map_a) & set(map_b))[:limit]
        if not common:
            raise FileNotFoundError(f"No matching .wav basenames between {path_a} and {path_b}")
        return [(name, map_a[name], map_b[name]) for name in common]
    raise ValueError("Both inputs must be either WAV files or directories containing matching WAV files.")


server = McpStdioServer(
    name="xsr-forensics",
    version="5.0.0",
    description="XSR v5.0.0 48 kHz waveform forensics: cyclostationary clock, 8-PC tile capture, 2 ms W1 consonant transport, and cross-seed frication diversity.",
)


@server.tool(
    name="audit_wav_forensics",
    description="Run Jenny L0 forensic suite (8-PC tile capture, cyclostationary clock score S, 1 ms envelope 100/200/300 Hz prominence, band HNR, LTAS, pause floor) on a WAV file or directory and compare against audit_jenny_l0_v5.json.",
    input_schema={
        "type": "object",
        "properties": {
            "wav_path": {"type": "string", "description": "Path to a 48 kHz WAV file or directory of WAV files."},
            "name": {"type": "string", "default": "candidate", "description": "Label for the audited set."},
            "limit": {"type": "integer", "default": 40, "minimum": 1, "maximum": 200},
            "baseline_json": {"type": "string", "default": DEFAULT_L0_AUDIT_JSON},
        },
        "required": ["wav_path"],
        "additionalProperties": False,
    },
)
def audit_wav_forensics(args: dict[str, Any]) -> dict[str, Any]:
    import audit_jenny_l0_v5 as l0_mod

    wav_path = str(args["wav_path"])
    name = str(args.get("name", Path(wav_path).name or "candidate"))
    limit = int(args.get("limit", 40))
    baseline_json = str(args.get("baseline_json", DEFAULT_L0_AUDIT_JSON))

    wavs, files = _collect_wavs(wav_path, limit=limit)
    # If a single WAV is passed, split into two temporal halves so tile_8pc_capture fit/eval works cleanly.
    audit_input = wavs
    single_split = False
    if len(wavs) == 1 and len(wavs[0]) >= 480 * 12:
        mid = len(wavs[0]) // 2
        audit_input = [wavs[0][:mid], wavs[0][mid:]]
        single_split = True

    metrics = l0_mod.audit_set(name, audit_input)
    if single_split:
        metrics["n_clips"] = 1
        metrics["note"] = "Single WAV split temporally 50/50 for held-out 8-PC tile capture."

    comparison: dict[str, Any] = {}
    if os.path.isfile(baseline_json):
        base = json.loads(Path(baseline_json).read_text(encoding="utf-8"))
        for ref_key in ("jenny_L0", "xsr_v4_0_0"):
            if ref_key not in base:
                continue
            ref = base[ref_key]
            comparison[f"vs_{ref_key}"] = {
                "tile_8pc_4_8k_delta_pct": round(
                    metrics["tile_8pc_capture_pct"]["4_8k"] - ref["tile_8pc_capture_pct"]["4_8k"], 2
                ),
                "tile_8pc_8_12k_delta_pct": round(
                    metrics["tile_8pc_capture_pct"]["8_12k"] - ref["tile_8pc_capture_pct"]["8_12k"], 2
                ),
                "clock_S_4_8k_ratio": round(
                    metrics["clock_score_S_median"]["4_8k"] / max(ref["clock_score_S_median"]["4_8k"], 1e-9), 3
                ),
                "clock_S_8_12k_ratio": round(
                    metrics["clock_score_S_median"]["8_12k"] / max(ref["clock_score_S_median"]["8_12k"], 1e-9), 3
                ),
                "env_100hz_4_8k_delta_db": round(
                    metrics["env_clock_prominence"]["4_8k"]["100hz_db"] - ref["env_clock_prominence"]["4_8k"]["100hz_db"], 2
                ),
                "ref_summary": {
                    "tile_8pc_4_8k": ref["tile_8pc_capture_pct"]["4_8k"],
                    "tile_8pc_8_12k": ref["tile_8pc_capture_pct"]["8_12k"],
                    "clock_S_4_8k": ref["clock_score_S_median"]["4_8k"],
                    "clock_S_8_12k": ref["clock_score_S_median"]["8_12k"],
                    "env_100hz_4_8k_db": ref["env_clock_prominence"]["4_8k"]["100hz_db"],
                },
            }

    return {
        "name": name,
        "wav_path": wav_path,
        "files_sampled": len(files),
        "metrics": metrics,
        "baseline_json": baseline_json if os.path.isfile(baseline_json) else None,
        "comparison": comparison,
    }


@server.tool(
    name="compare_2ms_transport",
    description="Measure 2 ms smooth 1D Wasserstein-1 consonant temporal transport, signed band level error (dB), and high-minus-low centroid lag (ms) using xsr.hvo5.transport.",
    input_schema={
        "type": "object",
        "properties": {
            "pred_path": {"type": "string", "description": "Predicted WAV file or directory."},
            "ref_path": {"type": "string", "description": "Reference WAV file or directory."},
            "hop_ms": {"type": "number", "default": 2.0},
            "limit": {"type": "integer", "default": 40, "minimum": 1, "maximum": 200},
        },
        "required": ["pred_path", "ref_path"],
        "additionalProperties": False,
    },
)
def compare_2ms_transport(args: dict[str, Any]) -> dict[str, Any]:
    import numpy as np
    import torch
    from xsr.hvo5.transport import ConsonantTemporalTransportLoss

    pred_path = str(args["pred_path"])
    ref_path = str(args["ref_path"])
    hop_ms = float(args.get("hop_ms", 2.0))
    limit = int(args.get("limit", 40))

    pairs = _collect_wav_pairs(pred_path, ref_path, limit=limit)
    loss_fn = ConsonantTemporalTransportLoss(sr=SR, hop_ms=hop_ms)

    per_file: list[dict[str, Any]] = []
    agg: dict[str, list[float]] = {"loss": []}

    with torch.no_grad():
        for name, pa, pb in pairs:
            yp = torch.from_numpy(_read_mono_48k(pa)).float().unsqueeze(0)
            yr = torch.from_numpy(_read_mono_48k(pb)).float().unsqueeze(0)
            loss_val, diag = loss_fn(yp, yr)
            row: dict[str, Any] = {"file": name, "loss": round(float(loss_val.item()), 5)}
            agg["loss"].append(float(loss_val.item()))
            for k, v in diag.items():
                fv = float(v.item())
                row[k] = round(fv, 4)
                agg.setdefault(k, []).append(fv)
            per_file.append(row)

    summary = {
        k: {
            "median": round(float(np.median(vals)), 4),
            "mean": round(float(np.mean(vals)), 4),
            "p90": round(float(np.percentile(vals, 90)), 4),
        }
        for k, vals in agg.items()
        if vals
    }
    return {
        "n_pairs": len(pairs),
        "hop_ms": hop_ms,
        "summary": summary,
        "per_file": per_file[:20],
    }


@server.tool(
    name="check_cross_seed_cosine",
    description="Measure squared cross-seed waveform cosine on active 4-12 kHz frication tiles using xsr.hvo5.frication.two_draw_diversity_loss (v4 baseline was 0.9996; living stochastic noise is <= 0.05).",
    input_schema={
        "type": "object",
        "properties": {
            "wav_seed1": {"type": "string", "description": "Seed-1 WAV file or directory."},
            "wav_seed2": {"type": "string", "description": "Seed-2 WAV file or directory."},
            "band_hz": {
                "type": "array",
                "items": {"type": "number"},
                "minItems": 2,
                "maxItems": 2,
                "default": [4000.0, 12000.0],
            },
            "target_cos_sq": {"type": "number", "default": 0.02},
            "limit": {"type": "integer", "default": 40, "minimum": 1, "maximum": 200},
        },
        "required": ["wav_seed1", "wav_seed2"],
        "additionalProperties": False,
    },
)
def check_cross_seed_cosine(args: dict[str, Any]) -> dict[str, Any]:
    import numpy as np
    import torch
    from xsr.hvo5.frication import two_draw_diversity_loss

    p1 = str(args["wav_seed1"])
    p2 = str(args["wav_seed2"])
    band = args.get("band_hz") or [4000.0, 12000.0]
    band_tuple = (float(band[0]), float(band[1]))
    target_cos_sq = float(args.get("target_cos_sq", 0.02))
    limit = int(args.get("limit", 40))

    pairs = _collect_wav_pairs(p1, p2, limit=limit)
    sub_bands = {
        "primary": band_tuple,
        "4_8k": (4000.0, 8000.0),
        "8_12k": (8000.0, 12000.0),
    }
    agg: dict[str, list[float]] = {k: [] for k in sub_bands}
    losses: list[float] = []
    per_file: list[dict[str, Any]] = []

    with torch.no_grad():
        for name, fa, fb in pairs:
            y1 = torch.from_numpy(_read_mono_48k(fa)).float().unsqueeze(0)
            y2 = torch.from_numpy(_read_mono_48k(fb)).float().unsqueeze(0)
            n = min(y1.shape[-1], y2.shape[-1])
            y1, y2 = y1[:, :n], y2[:, :n]
            row: dict[str, Any] = {"file": name}
            for tag, b_hz in sub_bands.items():
                loss_val, diag = two_draw_diversity_loss(
                    y1, y2, sr=SR, hop=480, band_hz=b_hz, target_cos_sq=target_cos_sq
                )
                csq = float(diag["cross_seed_cos_sq"].item())
                agg[tag].append(csq)
                row[f"cos_sq_{tag}"] = round(csq, 6)
                if tag == "primary":
                    losses.append(float(loss_val.item()))
                    row["diversity_loss"] = round(float(loss_val.item()), 6)
            per_file.append(row)

    med_primary = float(np.median(agg["primary"])) if agg["primary"] else 0.0
    return {
        "n_pairs": len(pairs),
        "band_hz": list(band_tuple),
        "target_cos_sq": target_cos_sq,
        "cross_seed_cos_sq_median": round(med_primary, 6),
        "cross_seed_cos_sq_4_8k_median": round(float(np.median(agg["4_8k"])), 6) if agg["4_8k"] else None,
        "cross_seed_cos_sq_8_12k_median": round(float(np.median(agg["8_12k"])), 6) if agg["8_12k"] else None,
        "diversity_loss_mean": round(float(np.mean(losses)), 6) if losses else 0.0,
        "v4_baseline_cos_sq": 0.9996,
        "pass_stochastic_diversity": med_primary <= 0.05,
        "per_file": per_file[:20],
    }


if __name__ == "__main__":
    raise SystemExit(server.run_cli())
