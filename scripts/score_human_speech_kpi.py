#!/usr/bin/env python3
"""Evaluate any XSR model bundle or WAV directory against frozen XSR-HSI / HSL v1.

Supports:
  - Raw WAV/FLAC directory mode (`--wav-dir`) for auditing Human GT or archived baselines
  - Full Rust bundle mode (`--xsr-bin` + `--model`) synthesizing held-out test.clean + tech suite
  - Perceptual neural MOS (`--utmos`), Whisper-large-v3-turbo WER (`--whisper`),
    local Isosyll WER (`--isosyll-bin`), speaker cosine similarity (`--ref-wav-dir`),
    and real-time speed/0-ULP metadata (`--speed-json`)
  - Longitudinal tracking in `benchmarks/hsi_history.jsonl` (`--record-version`)
  - Strict non-regression release gate (`--require-beat <version_id>`)
"""
from __future__ import annotations

import argparse
import datetime as dt
import glob
import json
import os
from pathlib import Path
import re
import subprocess
import sys

import numpy as np
import soundfile as sf

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "python" / "xsr"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from audit_speech_quality import aggregate, analyze_wav
from xsr.human_speech_kpi import check_progression_gate, compute_hsi, format_hsi_table

TECH_ACRONYM_SUITE = [
    ("xsr_v2_hero", "Hello! Testing XSR v2 pure-Rust dual-streaming speech synthesis.", ["xsr", "v", "2", "synthesis"]),
    ("question_pair_q", "You got the message?", ["you", "got", "the", "message"]),
    ("question_pair_s", "You got the message.", ["you", "got", "the", "message"]),
    ("exclamation_pair", "Wait, really? That was incredible!", ["wait", "really", "incredible"]),
    ("api_v2", "The API v2 endpoint returned JSON over HTTPS in nine milliseconds.", ["api", "endpoint", "json", "https"]),
    ("numbers_currency", "That costs forty-two dollars and fifty cents in 2026.", ["costs", "42", "50", "2026"]),
    ("plosive_crisp", "Peter picked a peck of pickled peppers before tea time.", ["peter", "picked", "peck", "peppers"]),
    ("sibilant_air", "She sells shiny seashells smoothly beside the quiet seashore.", ["sells", "shiny", "seashells", "seashore"]),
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


def compute_speaker_mfcc_embedding(wav_paths: list[Path]) -> np.ndarray | None:
    """Fast deterministic 40-dim log-mel speaker spectral centroid embedding for voice fidelity."""
    import scipy.signal as sig

    vecs = []
    for p in wav_paths[:30]:
        y, sr = sf.read(p, dtype="float64")
        if y.ndim > 1:
            y = y.mean(axis=1)
        if len(y) < int(0.3 * sr):
            continue
        nfft = 2048 if sr >= 32000 else 1024
        f, _, Z = sig.stft(y, fs=sr, nperseg=min(int(0.025 * sr), len(y)), nfft=nfft)
        P = np.abs(Z) ** 2 + 1e-12
        # Active speech mask
        e = P.sum(axis=0)
        act = e >= np.percentile(e, 40)
        if not np.any(act):
            continue
        Pa = P[:, act]
        # 40 log-spaced bands in 80..7600 Hz (speaker vocal tract fingerprint)
        edges = np.geomspace(80.0, min(7600.0, 0.48 * sr), 41)
        v = np.zeros(40, dtype=np.float64)
        for i in range(40):
            m = (f >= edges[i]) & (f < edges[i + 1])
            if np.any(m):
                v[i] = float(np.mean(np.log(np.mean(Pa[m], axis=0) + 1e-12)))
        v = v - np.mean(v)
        nrm = np.linalg.norm(v)
        if nrm > 1e-8:
            vecs.append(v / nrm)
    if not vecs:
        return None
    mu = np.mean(vecs, axis=0)
    return mu / (np.linalg.norm(mu) + 1e-9)


def score_utmos(wav_paths: list[Path]) -> float | None:
    """Score perceptual neural MOS via tarepan/SpeechMOS utmos22_strong (16 kHz SSL)."""
    try:
        import torch
        import scipy.signal as sig

        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        predictor = torch.hub.load("tarepan/SpeechMOS:v1.2.0", "utmos22_strong", trust_repo=True)
        predictor = predictor.to(dev).eval()
        scores = []
        with torch.no_grad():
            for p in wav_paths[:40]:
                y, sr = sf.read(p, dtype="float32")
                if y.ndim > 1:
                    y = y.mean(axis=1)
                if sr != 16000:
                    y = sig.resample_poly(y, 16000, sr).astype(np.float32)
                t = torch.from_numpy(y).unsqueeze(0).to(dev)
                sc = float(predictor(t, 16000).item())
                if np.isfinite(sc):
                    scores.append(sc)
        return round(float(np.mean(scores)), 3) if scores else None
    except Exception as e:
        print(f"[warn] UTMOS unavailable: {e}", file=sys.stderr)
        return None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--label", required=True, help="Version or run label (e.g. v2.0.0, v2_preview, human_gt)")
    ap.add_argument("--wav-dir", default="", help="Audit existing WAV/FLAC directory")
    ap.add_argument("--xsr-bin", default="", help="Path to pure-Rust xsr binary")
    ap.add_argument("--model", default="", help="Path to xsr.bundle directory")
    ap.add_argument("--voice", default="cori")
    ap.add_argument("--speaker", type=int, default=0)
    ap.add_argument("--manifest-test", default="")
    ap.add_argument("--max-test", type=int, default=40)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--ref-wav-dir", default="", help="Human reference WAV/FLAC dir for speaker similarity")
    ap.add_argument("--utmos", action="store_true", help="Run neural UTMOS predictor")
    ap.add_argument("--whisper", action="store_true", help="Run faster-whisper-large-v3-turbo WER")
    ap.add_argument("--whisper-model", default="mobiuslabsgmbh/faster-whisper-large-v3-turbo")
    ap.add_argument("--whisper-device", default="cpu")
    ap.add_argument("--speed-json", default="", help="Optional JSON with apple_1core_xrt, compute_ttfa_ms, cross_isa_0ulp")
    ap.add_argument("--history", default=str(REPO_ROOT / "benchmarks" / "hsi_history.jsonl"))
    ap.add_argument("--record-version", action="store_true", help="Append score record to history JSONL")
    ap.add_argument("--require-beat", default="", help="Fail non-zero unless strictly better than this history label")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    test_items: list[tuple[str, str, Path]] = []
    tech_items: list[tuple[str, str, list[str], Path]] = []

    if args.xsr_bin and args.model:
        wav_dir = out_dir / "wavs"
        wav_dir.mkdir(parents=True, exist_ok=True)
        rows = []
        if args.manifest_test and Path(args.manifest_test).exists():
            with open(args.manifest_test, encoding="utf-8") as f:
                for line in f:
                    r = json.loads(line)
                    if len(norm_words(r["text"])) >= 4:
                        rows.append(r)
        voice_flags = ["--voice", args.voice] if args.voice else ["--speaker", str(args.speaker)]
        for r in rows[: args.max_test]:
            wp = wav_dir / f"{r['uid']}.wav"
            subprocess.run(
                [args.xsr_bin, "stream", "--model", args.model, *voice_flags, "--text", r["text"], "-o", str(wp)],
                check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            test_items.append((r["uid"], r["text"], wp))
        for k, txt, req_toks in TECH_ACRONYM_SUITE:
            wp = wav_dir / f"tech_{k}.wav"
            subprocess.run(
                [args.xsr_bin, "stream", "--model", args.model, *voice_flags, "--text", txt, "-o", str(wp)],
                check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            tech_items.append((k, txt, req_toks, wp))
    elif args.wav_dir:
        paths = []
        for ext in ("*.wav", "*.flac"):
            paths.extend(sorted(Path(p) for p in glob.glob(os.path.join(args.wav_dir, ext))))
        refs = {}
        if args.manifest_test and Path(args.manifest_test).exists():
            with open(args.manifest_test, encoding="utf-8") as f:
                for line in f:
                    r = json.loads(line)
                    refs[r["uid"]] = r["text"]
        for p in paths[: args.max_test]:
            test_items.append((p.stem, refs.get(p.stem, ""), p))
    else:
        raise SystemExit("Provide either --wav-dir or (--xsr-bin and --model)")

    # 1. Extended acoustic microscope (P1-P6)
    test_metrics = []
    for uid, _, wp in test_items:
        y, sr = sf.read(wp, dtype="float64")
        m = analyze_wav(y, sr)
        m["uid"] = uid
        test_metrics.append(m)
    flat: dict = aggregate(test_metrics) if test_metrics else {}

    tech_metrics = {}
    for k, _, _, wp in tech_items:
        y, sr = sf.read(wp, dtype="float64")
        tech_metrics[k] = analyze_wav(y, sr)
    if "question_pair_q" in tech_metrics and "question_pair_s" in tech_metrics:
        flat["question_vs_statement_f0_delta_hz"] = round(
            tech_metrics["question_pair_q"]["f0_mean_hz"] - tech_metrics["question_pair_s"]["f0_mean_hz"], 2
        )

    # 2. Speaker voice fidelity cosine similarity
    if args.ref_wav_dir and Path(args.ref_wav_dir).exists():
        ref_paths = sorted(Path(args.ref_wav_dir).glob("*.flac")) + sorted(Path(args.ref_wav_dir).glob("*.wav"))
        emb_ref = compute_speaker_mfcc_embedding(ref_paths)
        emb_syn = compute_speaker_mfcc_embedding([wp for _, _, wp in test_items])
        if emb_ref is not None and emb_syn is not None:
            flat["speaker_cos_sim"] = round(float(np.dot(emb_ref, emb_syn)), 4)

    # 3. Neural UTMOS
    if args.utmos:
        u = score_utmos([wp for _, _, wp in test_items])
        if u is not None:
            flat["utmos"] = u

    # 4. Whisper WER + Tech/Acronym Pass Rate
    tech_transcripts = {}
    if args.whisper:
        from faster_whisper import WhisperModel

        ct = "float16" if args.whisper_device == "cuda" else "int8"
        wm = WhisperModel(args.whisper_model, device=args.whisper_device, compute_type=ct)
        tot_err, tot_ref = 0, 0
        for uid, ref, wp in test_items:
            if not ref:
                continue
            segs, _ = wm.transcribe(str(wp), language="en", beam_size=5)
            hyp = " ".join(s.text.strip() for s in segs).strip()
            rw, hw = norm_words(ref), norm_words(hyp)
            tot_err += edit_dist(rw, hw)
            tot_ref += len(rw)
        if tot_ref > 0:
            flat["whisper_test_wer_pct"] = round(100.0 * tot_err / tot_ref, 2)
        if tech_items:
            passed = 0
            for k, ref, req_toks, wp in tech_items:
                segs, _ = wm.transcribe(str(wp), language="en", beam_size=5)
                hyp = " ".join(s.text.strip() for s in segs).strip()
                hl = hyp.lower().replace("-", " ")
                # Accept spoken "v2" and normalized currency digits
                hl_norm = (
                    hl.replace("vee two", "v 2")
                    .replace("v two", "v 2")
                    .replace("v2", "v 2")
                    .replace("forty two", "42")
                    .replace("fifty", "50")
                )
                ok = all((tok in hl_norm) for tok in req_toks)
                if ok:
                    passed += 1
                tech_transcripts[k] = {"ref": ref, "hyp": hyp, "pass": ok}
            flat["tech_acronym_pass_rate"] = round(passed / len(tech_items), 3)

    # 5. Speed / 0-ULP / external oracle metadata (P7/P8)
    if args.speed_json and Path(args.speed_json).exists():
        sp = json.loads(Path(args.speed_json).read_text(encoding="utf-8"))
        for k in ("apple_1core_xrt", "compute_ttfa_ms", "cross_isa_0ulp", "isosyll_test_wer_pct", "utmos"):
            if k in sp:
                flat[k] = sp[k]

    hsi_res = compute_hsi(flat)
    record = {
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "label": args.label,
        "metrics": flat,
        "hsi_report": hsi_res,
        "tech_transcripts": tech_transcripts,
    }
    (out_dir / f"hsi_{args.label}.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(format_hsi_table(hsi_res, title=f"XSR-HSI v1 :: {args.label}"))

    # History loading & progression gate
    hist_path = Path(args.history)
    history: dict[str, dict] = {}
    if hist_path.exists():
        for line in hist_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                history[rec["label"]] = rec

    if args.record_version:
        hist_path.parent.mkdir(parents=True, exist_ok=True)
        with open(hist_path, "a", encoding="utf-8") as hf:
            hf.write(json.dumps(record) + "\n")
        print(f"[hsi] Recorded '{args.label}' -> {hist_path}")

    if args.require_beat:
        if args.require_beat not in history:
            print(f"[GATE FAIL] Previous label '{args.require_beat}' not found in {hist_path}", file=sys.stderr)
            sys.exit(2)
        prev_rep = history[args.require_beat]["hsi_report"]
        ok, reasons = check_progression_gate(hsi_res, prev_rep)
        if not ok:
            print(f"[GATE FAIL] '{args.label}' did NOT beat '{args.require_beat}':", file=sys.stderr)
            for r in reasons:
                print(f"  - {r}", file=sys.stderr)
            sys.exit(1)
        print(
            f"[GATE PASS] '{args.label}' strictly beat '{args.require_beat}': "
            f"HSL {prev_rep['hsl']:.4f} -> {hsi_res['hsl']:.4f} | HSI {prev_rep['hsi']:.2f} -> {hsi_res['hsi']:.2f}"
        )


if __name__ == "__main__":
    main()
