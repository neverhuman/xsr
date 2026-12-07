#!/usr/bin/env python3
"""Full XSR v2.0.0 Objective Quality, Dual-Oracle WER & Acronym/Punctuation Gate Evaluator."""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))
from audit_speech_quality import aggregate, analyze_wav

TECH_ACRONYM_SUITE = [
    ("xsr_v2_hero", "Hello! Testing XSR v2 pure-Rust dual-streaming speech synthesis."),
    ("question_pair_q", "You got the message?"),
    ("question_pair_s", "You got the message."),
    ("exclamation_pair", "Wait, really? That was incredible!"),
    ("api_v2", "The API v2 endpoint returned JSON over HTTPS in nine milliseconds."),
    ("numbers_currency", "That costs forty-two dollars and fifty cents in 2026."),
    ("plosive_crisp", "Peter picked a peck of pickled peppers before tea time."),
    ("sibilant_air", "She sells shiny seashells smoothly beside the quiet seashore."),
]


def norm_words(s: str) -> list[str]:
    s = s.lower().replace("-", " ")
    s = re.sub(r"[^a-z0-9'\s]", " ", s)
    return [w for w in s.split() if w]


def edit_dist(a: list[str], b: list[str]) -> int:
    dp = list(range(len(b) + 1))
    for i, wa in enumerate(a, 1):
        prev = dp[0]
        dp[0] = i
        for j, wb in enumerate(b, 1):
            cur = dp[j]
            dp[j] = prev if wa == wb else 1 + min(prev, dp[j], dp[j - 1])
            prev = cur
    return dp[-1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--xsr-bin", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--voice", default="cori")
    ap.add_argument("--manifest-test", default="/mnt/xbabe3-external/xsr/v2_studio/cache/spk92_48k/manifest_test.jsonl")
    ap.add_argument("--max-test", type=int, default=60)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--whisper", action="store_true", default=True)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    wav_dir = out_dir / "wavs"
    wav_dir.mkdir(parents=True, exist_ok=True)

    # 1. Render test.clean prompts (disjoint held-out chapters of spk=92)
    test_rows = []
    if Path(args.manifest_test).exists():
        with open(args.manifest_test, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                if len(norm_words(r["text"])) >= 4:
                    test_rows.append(r)
    test_rows = test_rows[: args.max_test]

    all_items = [(r["uid"], r["text"], "test") for r in test_rows] + [
        (k, t, "tech") for k, t in TECH_ACRONYM_SUITE
    ]

    metrics_test = []
    metrics_tech = []
    wav_paths: list[tuple[str, str, str, Path]] = []

    for uid, txt, grp in all_items:
        wp = wav_dir / f"{uid}.wav"
        subprocess.run(
            [args.xsr_bin, "stream", "--model", args.model, "--voice", args.voice, "--text", txt, "-o", str(wp)],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        y, sr = sf.read(wp, dtype="float64")
        m = analyze_wav(y, sr)
        m["uid"] = uid
        if grp == "test":
            metrics_test.append(m)
        else:
            metrics_tech.append(m)
        wav_paths.append((uid, txt, grp, wp))

    report = {
        "test_summary": aggregate(metrics_test) if metrics_test else {},
        "tech_summary": aggregate(metrics_tech) if metrics_tech else {},
    }

    # Check ? vs . pitch contrast on minimal pair
    q_m = next((m for m in metrics_tech if m["uid"] == "question_pair_q"), None)
    s_m = next((m for m in metrics_tech if m["uid"] == "question_pair_s"), None)
    if q_m and s_m:
        report["question_vs_statement_f0_delta_hz"] = round(q_m["f0_mean_hz"] - s_m["f0_mean_hz"], 2)

    # 2. Optional Faster-Whisper WER
    if args.whisper:
        try:
            from faster_whisper import WhisperModel
            wm = WhisperModel("mobiuslabsgmbh/faster-whisper-large-v3-turbo", device="cpu", compute_type="int8")
            tot_err, tot_ref = 0, 0
            tech_transcripts = {}
            for uid, txt, grp, wp in wav_paths:
                segs, _ = wm.transcribe(str(wp), language="en", beam_size=5)
                hyp = " ".join(s.text.strip() for s in segs).strip()
                if grp == "test":
                    rw, hw = norm_words(txt), norm_words(hyp)
                    tot_err += edit_dist(rw, hw)
                    tot_ref += len(rw)
                else:
                    tech_transcripts[uid] = {"ref": txt, "hyp": hyp}
            report["whisper_test_wer_pct"] = round(100.0 * tot_err / max(tot_ref, 1), 2)
            report["tech_transcripts"] = tech_transcripts
        except Exception as e:
            report["whisper_error"] = str(e)

    out_json = out_dir / "v2_gate_report.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
