#!/usr/bin/env python3
"""Score blinded naturalness votes after joining the presentation key.

The key CSV has pair_id, prompt_id, voice, suite (conversation or narration),
and v2_side (A or B). The votes CSV has listener_id, pair_id, and preference
(A, B, or tie). Optional ratings use paired A/B columns such as prosody_a and
prosody_b, on a 1–5 scale with 5 preferred. Supply votes from screened listeners.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def read_rows(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def score(rows: list[dict], seed: int) -> dict:
    listeners = sorted({r["listener_id"] for r in rows})
    prompts = sorted({r["prompt_id"] for r in rows})
    listener_idx = {name: i for i, name in enumerate(listeners)}
    prompt_idx = {name: i for i, name in enumerate(prompts)}
    counts = np.zeros((len(listeners), len(prompts)))
    wins = np.zeros_like(counts)
    for row in rows:
        i = listener_idx[row["listener_id"]]
        j = prompt_idx[row["prompt_id"]]
        counts[i, j] += 1
        wins[i, j] += row["vote"]
    rng = np.random.default_rng(seed)
    bootstrap = []
    # Independently resample listener and prompt clusters for the crossed design.
    for _ in range(10_000 if min(counts.shape) >= 2 else 0):
        ls = rng.integers(len(listeners), size=len(listeners))
        ps = rng.integers(len(prompts), size=len(prompts))
        idx = np.ix_(ls, ps)
        denominator = counts[idx].sum()
        if denominator:
            bootstrap.append(wins[idx].sum() / denominator)
    return {
        "votes": int(counts.sum()),
        "listeners": len(listeners),
        "prompts": len(prompts),
        "prompts_per_voice": {
            v: len({r["prompt_id"] for r in rows if r["voice"] == v})
            for v in sorted({r["voice"] for r in rows})
        },
        "v2_preference": float(wins.sum() / counts.sum()) if rows else None,
        "ci95": np.percentile(bootstrap, (2.5, 97.5)).tolist() if bootstrap else None,
        "ratings": {
            name: {
                "paired_votes": len(pairs),
                "v1_mean": float(np.mean([p[0] for p in pairs])),
                "v2_mean": float(np.mean([p[1] for p in pairs])),
            }
            for name in ("prosody", "buzz", "consonants", "identity")
            if (pairs := [r["ratings"][name] for r in rows if name in r["ratings"]])
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--key", required=True, type=Path)
    ap.add_argument("--votes", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()
    key_rows = read_rows(args.key)
    key = {r["pair_id"]: r for r in key_rows}
    if len(key) != len(key_rows):
        ap.error("duplicate pair IDs in presentation key")
    by_suite = {"conversation": [], "narration": []}
    observed = set()
    for vote in read_rows(args.votes):
        pair = key.get(vote["pair_id"])
        listener = vote["listener_id"]
        preference = vote["preference"].strip().lower()
        identity = listener, vote["pair_id"]
        if (not listener or identity in observed or pair is None or pair["suite"] not in by_suite
                or pair["v2_side"].lower() not in ("a", "b") or preference not in ("a", "b", "tie")):
            ap.error(f"invalid or duplicate vote {identity}")
        observed.add(identity)
        v2_side = pair["v2_side"].lower()
        v1_side = "b" if v2_side == "a" else "a"
        value = 0.5 if preference == "tie" else float(preference == v2_side)
        ratings = {}
        for name in ("prosody", "buzz", "consonants", "identity"):
            v1 = vote.get(f"{name}_{v1_side}", "")
            v2 = vote.get(f"{name}_{v2_side}", "")
            if v1 or v2:
                try:
                    rating = (float(v1), float(v2))
                except ValueError:
                    ap.error(f"invalid {name} ratings for vote {identity}")
                if not all(1 <= val <= 5 for val in rating):
                    ap.error(f"{name} ratings must be between 1 and 5 for vote {identity}")
                ratings[name] = rating
        by_suite[pair["suite"]].append({**pair, "listener_id": listener, "vote": value, "ratings": ratings})

    report = {suite: score(rows, args.seed) for suite, rows in by_suite.items()}
    conv, narrative = report["conversation"], report["narration"]
    report["conversation_gate"] = bool(
        conv["listeners"] >= 48 and conv["prompts"] >= 120 and len(conv["prompts_per_voice"]) == 8
        and conv["v2_preference"] >= 0.65 and conv["ci95"] and conv["ci95"][0] > 0.55
    )
    report["narration_gate"] = bool(narrative["prompts"] >= 40 and narrative["v2_preference"] >= 0.50)
    args.out.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
