#!/usr/bin/env python3
"""Interleave native v2 and v1.1 trials using fixed prompts and one Rust runtime."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import subprocess
from pathlib import Path

import numpy as np


METRICS = (
    "rtfx", "cpu_ms", "compute_ttfb_ms", "energy_onset_ms", "wall_energy_onset_ms",
    "first_commit_ms", "first_pcm_ms",
)


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while block := fh.read(1 << 20):
            h.update(block)
    return h.hexdigest()


def compare(rows: list[dict], seed: int) -> dict:
    rng = np.random.default_rng(seed)
    groups = {}
    for category in sorted({r["category"] for r in rows}):
        trials = [r for r in rows if r["category"] == category]
        prompts = sorted({r["uid"] for r in trials})
        per_prompt = [[r for r in trials if r["uid"] == uid] for uid in prompts]
        out = {}
        for metric in METRICS:
            # Resample whole prompt clusters to preserve repeated measures and paired covariance.
            values = [
                [(r["v1"][metric], r["v2"][metric]) for r in pair
                 if r["v1"].get(metric) is not None and r["v2"].get(metric) is not None]
                for pair in per_prompt
            ]
            values = [np.asarray(group) for group in values if group]
            if not values:
                continue
            all_values = np.concatenate(values)
            for percentile in (50, 95):
                samples = []
                for _ in range(1000 if len(values) > 1 else 0):
                    sampled = np.concatenate([values[i] for i in rng.integers(len(values), size=len(values))])
                    samples.append(float(np.diff(np.percentile(sampled, percentile, axis=0))[0]))
                baseline, candidate = np.percentile(all_values, percentile, axis=0)
                out[f"{metric}_p{percentile}"] = {
                    "v1": float(baseline), "v2": float(candidate),
                    "delta_ci95": np.percentile(samples, [2.5, 97.5]).tolist() if samples else None,
                    "prompts": len(values),
                }
        out["pooled_rtfx"] = {
            ver: 1000 * sum(r[ver]["samples"] / r[ver]["sample_rate_hz"] for r in trials)
            / sum(r[ver]["compute_ms"] for r in trials)
            for ver in ("v1", "v2")
        }
        groups[category] = out
    return groups


def release_stream(binary, bundle, text, selection, max_lead_sil_ms):
    # The published CLI exposes the silence cap on stream, and prints rounded timings.
    command = [
        str(binary.resolve()), "stream", "--model", str(bundle), "--text", text,
        "--speed", "1", "--chunk-schedule", "4,8,16", "--max-lead-sil-ms", str(max_lead_sil_ms),
        *selection,
    ]
    stdout = subprocess.check_output(command, text=True)
    match = re.search(r"([\d.]+)x RT \| TTFA=([\d.]+)ms \| compute=([\d.]+)ms", stdout)
    if match is None:
        raise ValueError(f"Unexpected v1.1.0 stream output: {stdout}")
    return {"rtfx_rounded": float(match[1]), "ttfa_ms_rounded": float(match[2]), "compute_ms_rounded": float(match[3])}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bin", required=True, type=Path)
    parser.add_argument("--incumbent-release-bin", type=Path, help="Also measure the official v1.1 stream")
    parser.add_argument("--incumbent", required=True, type=Path)
    parser.add_argument("--candidate", required=True, type=Path)
    parser.add_argument("--voice")
    parser.add_argument("--speaker", default="0")
    parser.add_argument("--prompts", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--max-lead-sil-ms", type=int, default=30)
    parser.add_argument("--token-delay-ms", type=int, default=0)
    parser.add_argument("--input", choices=("whole", "paced", "both", "unpaced"), default="both")
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--playback-rate", type=int)
    parser.add_argument("--cpu", type=int, help="Pin the benchmark to this Linux CPU")
    parser.add_argument("--seed", type=int, default=2026)
    a = parser.parse_args()
    if a.repeats < 1:
        parser.error("repeats must be positive")
    if min(a.token_delay_ms, a.max_lead_sil_ms) < 0:
        parser.error("token delay and opening-silence cap must be nonnegative")
    prompts = json.loads(a.prompts.read_text())
    if isinstance(prompts, dict):
        prompts = prompts["prompts"]
    if not prompts:
        parser.error("prompt manifest is empty")
    prompt_ids = [p.get("uid") or p.get("id") for p in prompts]
    if any(not uid for uid in prompt_ids) or len(set(prompt_ids)) != len(prompt_ids):
        parser.error("prompt IDs must be present and unique")
    if a.cpu is not None:
        os.sched_setaffinity(0, {a.cpu})
    starting_load = os.getloadavg()

    def trial(bundle, text, selection, mode):
        cmd = [
            str(a.bin.resolve()), "bench", "--model", str(bundle), "--text", text,
            "--speed", "1", "--chunk-schedule", "4,8,16",
            "--max-lead-sil-ms", str(a.max_lead_sil_ms), "--iters", "1", "--json", *selection,
        ]
        if mode != "whole":
            cmd.append("--dual-stream")
        if mode == "paced":
            cmd.extend(("--token-delay-ms", str(paced_delay)))
        if a.profile:
            cmd.append("--profile")
        if a.playback_rate is not None:
            cmd.extend(("--playback-rate", str(a.playback_rate)))
        return json.loads(subprocess.check_output(cmd, text=True))

    modes = ("whole", "paced") if a.input == "both" else (a.input,)
    paced_delay = a.token_delay_ms or 50
    rows = {mode: [] for mode in modes}
    release_rows = []
    candidate_arch = json.loads((a.candidate / "arch.json").read_text())
    candidate_selection = []
    if a.voice is not None:
        candidate_selection = ["--voice", a.voice]
    elif not candidate_arch.get("voice_catalog"):
        candidate_selection = ["--speaker", a.speaker]
    models = {"v1": (a.incumbent, ["--speaker", a.speaker]),
              "v2": (a.candidate, candidate_selection)}
    for i, prompt in enumerate(prompts):
        for j in range(a.repeats):
            key = {"uid": prompt_ids[i], "category": prompt.get("category", "all"), "repeat": j}
            order = ("v1", "v2") if (i + j) % 2 == 0 else ("v2", "v1")
            if a.incumbent_release_bin and (i + j) % 2 == 0:
                release_rows.append({**key, **release_stream(
                    a.incumbent_release_bin, a.incumbent, prompt["text"], models["v1"][1], a.max_lead_sil_ms,
                )})
            for mode in modes if (i + j) % 2 == 0 else reversed(modes):
                row = dict(key, order=order)
                for version in order:
                    bundle, selection = models[version]
                    row[version] = trial(bundle, prompt["text"], selection, mode)
                rows[mode].append(row)
            if a.incumbent_release_bin and (i + j) % 2:
                release_rows.append({**key, **release_stream(
                    a.incumbent_release_bin, a.incumbent, prompt["text"], models["v1"][1], a.max_lead_sil_ms,
                )})
    report = {
        "host": platform.uname()._asdict(), "cpu": a.cpu,
        "start_loadavg": starting_load, "end_loadavg": os.getloadavg(),
        "runtime_sha256": digest(a.bin), "prompts_sha256": digest(a.prompts),
        "incumbent_manifest_sha256": digest(a.incumbent / "MANIFEST.json"),
        "candidate_manifest_sha256": digest(a.candidate / "MANIFEST.json"),
        "voice": a.voice, "speaker": a.speaker, "speed": 1, "schedule": [4, 8, 16],
        "max_lead_sil_ms": a.max_lead_sil_ms, "paced_token_delay_ms": paced_delay,
        "profile": a.profile, "playback_rate": a.playback_rate,
        "comparisons": {mode: compare(trials, a.seed) for mode, trials in rows.items()},
        "trials": rows,
    }
    if a.incumbent_release_bin:
        report["published_v11_stream"] = {
            "binary_sha256": digest(a.incumbent_release_bin), "input": "unpaced",
            "trials": release_rows,
        }
    a.out.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
