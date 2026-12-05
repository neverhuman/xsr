#!/usr/bin/env python3
"""Compare whole-text and paced delivery on a conversational development panel."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
import soundfile as sf

from xsr.audio_profile import LEGACY, NATIVE_V2
from xsr.features import LOG_F0_STD, extract_f0_energy
from xsr.g2p import ID_TO_SYM


PROMPTS = {
    "statement": "You got the message.",
    "question": "You got the message?",
    "contrast_reference": "I asked Sam to bring the blue folder.",
    "contrast_emphasis": "I asked Sam to bring the blue folder, not the red one.",
    "list": "We need apples, oranges, and a small bag of rice.",
    "short_reply": "Sure!",
    "paragraph": "I thought the meeting was tomorrow. Did they move it up? Let me check my calendar, then I'll call you back.",
}


def synthesize(cmd: list[str], deltas: list[str], delay: float):
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                          stdout=subprocess.DEVNULL) as child:
        ready = child.stderr.readline()
        if not ready or json.loads(ready).get("event") != "ready":
            raise RuntimeError(f"XSR failed to start: {ready}{child.stderr.read()}")
        for i, text in enumerate(deltas):
            if i:
                time.sleep(delay)
            child.stdin.write(json.dumps(text) + "\n")
            child.stdin.flush()
        child.stdin.close()
        events = child.stderr.read().splitlines()
        if child.wait():
            raise RuntimeError("\n".join(events))
        return json.loads(events[-1])


def delivery_stats(pcm: np.ndarray, sr: int) -> dict:
    profile = NATIVE_V2 if sr == NATIVE_V2.sample_rate else LEGACY
    f0, voicing, energy, _ = extract_f0_energy(pcm, refine_f0=True, profile=profile)
    frame_ms = 1000 / profile.frame_rate
    pitch = f0 * LOG_F0_STD * 12 / np.log(2)
    voiced = np.flatnonzero(voicing > 0.5)
    ending = voiced[voiced >= voiced[-1] - round(180 / frame_ms)] if len(voiced) else []
    slope = float(np.polyfit(ending, pitch[ending], 1)[0] * 1000 / frame_ms) if len(ending) >= 3 else None
    quiet = energy < -0.3
    transitions = np.diff(np.pad(quiet.astype(np.int8), (1, 1)))
    pauses = []
    for lo, hi in zip(np.flatnonzero(transitions == 1), np.flatnonzero(transitions == -1), strict=True):
        if lo == 0 or hi == len(energy) or (hi - lo) * frame_ms < 70:
            continue
        left = voiced[(voiced < lo) & (voiced >= lo - round(180 / frame_ms))]
        right = voiced[(voiced >= hi) & (voiced < hi + round(180 / frame_ms))]
        reset = float(np.median(pitch[right]) - np.median(pitch[left])) if len(left) and len(right) else None
        pauses.append({"start_ms": lo * frame_ms, "duration_ms": (hi - lo) * frame_ms,
                       "pitch_reset_semitones": reset})
    return {"phrase_final_pitch_semitones_per_s": slope, "internal_pauses": pauses}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bin", required=True)
    ap.add_argument("--bundle", required=True, type=Path)
    voice = ap.add_mutually_exclusive_group()
    voice.add_argument("--voice")
    voice.add_argument("--speaker")
    ap.add_argument("--delay-ms", type=float, default=35)
    ap.add_argument("--max-lead-sil-ms", type=int, default=30)
    ap.add_argument("--out-wavs", type=Path, help="Save the two renderings of each prompt")
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    if min(args.delay_ms, args.max_lead_sil_ms) < 0:
        ap.error("delay and opening-silence cap must be nonnegative")
    if args.out_wavs:
        args.out_wavs.mkdir(parents=True, exist_ok=True)
    selection = ["--voice", args.voice] if args.voice else ["--speaker", args.speaker] if args.speaker else []
    results = []
    with tempfile.TemporaryDirectory() as tmp:
        wav = str(Path(tmp) / "sample.wav")
        cmd = [args.bin, "stream", "--model", str(args.bundle), "--stdin-deltas",
               "--telemetry-stderr", "--trace-durations", "--speed", "1",
               "--chunk-schedule", "4,8,16", "--max-lead-sil-ms", str(args.max_lead_sil_ms), "-o", wav, *selection]
        for uid, text in PROMPTS.items():
            for mode, deltas, delay in (("whole", [text], 0.0),
                                       ("paced", re.findall(r"\w+|[^\w]", text), args.delay_ms / 1000)):
                receipt = synthesize(cmd, deltas, delay)
                pcm, sr = sf.read(wav, dtype="int16")
                hop = NATIVE_V2.hop_samples if sr == NATIVE_V2.sample_rate else LEGACY.hop_samples
                durations = [{"phone": ID_TO_SYM[pid], "ms": steps * hop * 1000 / sr}
                             for pid, steps in receipt["phone_durations_frames"]]
                if args.out_wavs:
                    shutil.copyfile(wav, args.out_wavs / f"{uid}-{mode}.wav")
                results.append({"prompt": uid, "text": text, "input_mode": mode,
                                "input_delay_ms": delay * 1000, "max_lead_sil_ms": args.max_lead_sil_ms,
                                "wav_sha256": hashlib.sha256(Path(wav).read_bytes()).hexdigest(),
                                "duration_ms": len(pcm) * 1000 / sr, "phone_durations": durations,
                                **delivery_stats(pcm, sr), "stream": receipt})
    args.out.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
