#!/usr/bin/env python3
"""Whisper-large-v3-turbo WER of rendered directories against the manifest text (held-out judge;
never used in training). Same recogniser, decoding and text normalisation as the v3 release
(`xsr.quality_detectors.compute_wer_cer_normalized`).

  python scripts/eval_v4_wer.py --repo /home/ubuntu/xsr --manifest <manifest_dev.jsonl> \
      --system name=<dir> [...] --out <json>
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--system", action="append", required=True)
    ap.add_argument("--model", default="mobiuslabsgmbh/faster-whisper-large-v3-turbo")
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    sys.path.insert(0, str(Path(args.repo) / "python" / "xsr"))
    from faster_whisper import WhisperModel
    from xsr.quality_detectors import compute_wer_cer_normalized

    text = {}
    for l in open(args.manifest):
        r = json.loads(l)
        text[r["uid"]] = r["text"]
    wm = WhisperModel(args.model, device="cpu", compute_type="int8", cpu_threads=args.threads)
    out = json.loads(Path(args.out).read_text()) if Path(args.out).exists() else {}
    for spec in args.system:
        name, d = spec.split("=", 1)
        hyp_path = Path(d) / "whisper_hyps.json"
        hyps = json.loads(hyp_path.read_text()) if hyp_path.exists() else {}
        for p in sorted(Path(d).glob("*.wav")):
            if p.stem in text and p.stem not in hyps:
                segs, _ = wm.transcribe(str(p), language="en", beam_size=1)
                hyps[p.stem] = " ".join(s.text.strip() for s in segs).strip()
        hyp_path.write_text(json.dumps(hyps, indent=0))
        uids = sorted(u for u in hyps if u in text)
        wer, cer, per = compute_wer_cer_normalized([text[u] for u in uids], [hyps[u] for u in uids])
        worst = sorted(zip(per, uids), reverse=True)[:8]
        out[name] = {"n": len(uids), "wer_pct": wer, "cer_pct": cer, "n_utts_with_errors": int(sum(x > 0 for x in per)),
                     "worst": [{"uid": u, "wer": w, "ref": text[u], "hyp": hyps[u]} for w, u in worst if w > 0]}
        print(f"{name:20s} n={len(uids):4d}  WER {wer:.2f}%  CER {cer:.2f}%  utterances with errors {out[name]['n_utts_with_errors']}", flush=True)
        Path(args.out).write_text(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
