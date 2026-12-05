#!/usr/bin/env python3
"""Neutral Multi-Oracle ASR Scorer for XSR Competitor Benchmarks.

Scores every synthesized WAV produced by `bench_tts_competitors.py` with:
  1. Primary Neutral SOTA Judge: `openai/whisper-large-v3-turbo` (`faster-whisper`
     greedy beam=1 + `whisper_normalizer.english.EnglishTextNormalizer` + `jiwer`)
     with 1,000-resample bootstrap 95% confidence intervals on WER.
  2. Secondary Continuity Judge (optional): `faster-whisper small.en`.
  3. Reverse-Twin Oracle (optional, Linux/xbabe3): `isosyll v5.0.0`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sqlite3
import subprocess
import time
from contextlib import closing
from importlib.metadata import version
from pathlib import Path
from typing import Any

import jiwer
import numpy as np
import soundfile as sf
from faster_whisper import WhisperModel
from whisper_normalizer.english import EnglishTextNormalizer


WHISPER_OPTIONS = {
    "language": "en",
    "beam_size": 1,
    "best_of": 1,
    "temperature": 0.0,
    "condition_on_previous_text": False,
    "vad_filter": False,
}


def normalize_plain(s: str) -> str:
    s = s.upper()
    s = re.sub(r"[^A-Z0-9' ]+", " ", s)
    return " ".join(s.split())


def compute_wer_cer_ci(
    refs: list[str],
    hyps: list[str],
    normalizer: EnglishTextNormalizer | None = None,
    n_boot: int = 1000,
    seed: int = 20261204,
) -> dict[str, Any]:
    if normalizer is not None:
        r_clean = [normalizer(r) for r in refs]
        h_clean = [normalizer(h) for h in hyps]
    else:
        r_clean = [normalize_plain(r) for r in refs]
        h_clean = [normalize_plain(h) for h in hyps]

    # Filter out empty reference edge cases safely
    pairs = [(r, h) for r, h in zip(r_clean, h_clean, strict=True) if r.strip()]
    if not pairs:
        return {"wer_pct": 100.0, "cer_pct": 100.0, "wer_ci95_lo": 100.0, "wer_ci95_hi": 100.0, "n": 0}

    rs = [p[0] for p in pairs]
    hs = [p[1] for p in pairs]
    out_w = jiwer.process_words(rs, hs)
    out_c = jiwer.process_characters(rs, hs)
    wer_pct = 100.0 * out_w.wer
    cer_pct = 100.0 * out_c.cer

    # Per-utterance edit counts & ref word lengths for fast exact bootstrap CI
    per_edits = np.array(
        [jiwer.process_words(r, h).substitutions + jiwer.process_words(r, h).deletions + jiwer.process_words(r, h).insertions for r, h in pairs],
        dtype=np.float64,
    )
    per_words = np.array([max(1, len(r.split())) for r in rs], dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(pairs), size=(n_boot, len(pairs)))
    boot_wer = 100.0 * (per_edits[idx].sum(axis=1) / per_words[idx].sum(axis=1))
    ci_lo, ci_hi = np.percentile(boot_wer, [2.5, 97.5])
    return {
        "wer_pct": round(float(wer_pct), 3),
        "cer_pct": round(float(cer_pct), 3),
        "wer_ci95_lo": round(float(ci_lo), 3),
        "wer_ci95_hi": round(float(ci_hi), 3),
        "n": len(pairs),
        "total_ref_words": int(per_words.sum()),
        "total_word_edits": int(per_edits.sum()),
    }


def transcribe_utterance(model: WhisperModel, path: str) -> str:
    audio, sr = sf.read(path, dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if audio.size < 160:
        return ""
    # faster-whisper interprets NumPy inputs as 16 kHz. Passing a path lets
    # its decoder resample native-rate bundles to the judge's input rate.
    source = audio if sr == 16_000 else path
    segments, _ = model.transcribe(source, **WHISPER_OPTIONS)
    return " ".join(segment.text.strip() for segment in segments).strip()


def transcribe_whisper(model: WhisperModel, wav_paths: list[str]) -> list[str]:
    return [transcribe_utterance(model, path) if os.path.exists(path) else "" for path in wav_paths]


def transcribe_checkpointed(
    model: WhisperModel, wav_paths: list[str], checkpoint: Path, judge_hash: str,
) -> list[str]:
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    hypotheses = []
    reused = 0
    with closing(sqlite3.connect(checkpoint, timeout=30)) as db:
        db.execute(
            "CREATE TABLE IF NOT EXISTS transcript (judge TEXT, wav TEXT, text TEXT NOT NULL, "
            "PRIMARY KEY (judge, wav))"
        )
        for path in wav_paths:
            if not os.path.exists(path):
                hypotheses.append("")
            else:
                wav_hash = hashlib.sha256(Path(path).read_bytes()).hexdigest()
                key = (judge_hash, wav_hash)
                row = db.execute("SELECT text FROM transcript WHERE judge = ? AND wav = ?", key).fetchone()
                if row is None:
                    text = transcribe_utterance(model, path)
                    if hashlib.sha256(Path(path).read_bytes()).hexdigest() != wav_hash:
                        raise ValueError(f"Synthesis changed during scoring: {path}")
                    with db:
                        inserted = db.execute("INSERT OR IGNORE INTO transcript VALUES (?, ?, ?)", (*key, text))
                        if not inserted.rowcount:
                            text = db.execute("SELECT text FROM transcript WHERE judge = ? AND wav = ?", key).fetchone()[0]
                else:
                    text = row[0]
                    reused += 1
                hypotheses.append(text)
            done = len(hypotheses)
            if done % 10 == 0 or done == len(wav_paths):
                print(f"[scorer] {done}/{len(wav_paths)} transcripts ready ({reused} reused)", flush=True)
    return hypotheses


def transcribe_isosyll(wav_paths: list[str], isosyll_bin: str, isosyll_model: str, threads: int = 4) -> list[str]:
    cmd = [
        isosyll_bin,
        "transcribe",
        *wav_paths,
        "--mode",
        "final",
        "--json",
        "--model",
        isosyll_model,
        "--threads",
        str(threads),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    # Output is one JSON object per line or JSON array
    out_map: dict[str, str] = {}
    txt = res.stdout.strip()
    if txt.startswith("["):
        rows = json.loads(txt)
    else:
        rows = [json.loads(line) for line in txt.splitlines() if line.strip()]
    for r in rows:
        k = str(r.get("path") or r.get("file") or "")
        out_map[k] = str(r.get("text") or "")
    if len(out_map) == len(wav_paths):
        return [out_map.get(p, "") for p in wav_paths]
    return [str(r.get("text") or "") for r in rows]


def main() -> None:
    ap = argparse.ArgumentParser(description="Score TTS competitor JSONL receipts with Neutral ASR Oracles")
    ap.add_argument("--in-jsonl", nargs="+", required=True, help="Input JSONL file(s) from bench_tts_competitors.py")
    ap.add_argument("--out-json", required=True, help="Output scored summary JSON")
    ap.add_argument("--primary-model", default="large-v3-turbo", help="faster-whisper primary neutral model")
    ap.add_argument("--primary-revision", help="Pin the neutral judge to this model revision")
    ap.add_argument("--primary-checkpoint", type=Path, help="Save and reuse completed primary transcripts")
    ap.add_argument("--require-complete", action="store_true", help="Fail on missing or empty synthesis")
    ap.add_argument("--secondary-model", default="small.en", help="faster-whisper secondary model (or 'none')")
    ap.add_argument("--cpu-threads", type=int, default=8)
    ap.add_argument("--device", default="cpu", help="faster-whisper device: cpu | cuda")
    ap.add_argument("--compute-type", default="int8")
    ap.add_argument("--isosyll-bin", default=None)
    ap.add_argument("--isosyll-model", default=None)
    ap.add_argument("--remap-prefix", default=None, help="Optional OLD=NEW prefix remap for wav_path")
    args = ap.parse_args()
    if args.primary_checkpoint:
        if not args.primary_revision or not re.fullmatch(r"[0-9a-f]{40}", args.primary_revision):
            ap.error("--primary-checkpoint needs a full commit SHA in --primary-revision")
        if Path(args.primary_model).exists():
            ap.error("checkpoint reuse requires a revision-pinned Hugging Face judge")
        judge = {
            "model": args.primary_model, "revision": args.primary_revision,
            "device": args.device, "compute_type": args.compute_type, "cpu_threads": args.cpu_threads,
            "packages": {name: version(name) for name in ("faster-whisper", "ctranslate2", "av", "soundfile")},
            "decode": WHISPER_OPTIONS, "audio_input": "native-rate-wav-v1",
        }
        judge_hash = hashlib.sha256(json.dumps(judge, sort_keys=True).encode()).hexdigest()

    t0 = time.time()
    norm = EnglishTextNormalizer()
    print(f"[scorer] Loading primary neutral ASR judge: faster-whisper {args.primary_model} ({args.device}/{args.compute_type}, {args.cpu_threads}T)...", flush=True)
    w_primary = WhisperModel(
        args.primary_model, device=args.device, compute_type=args.compute_type,
        cpu_threads=args.cpu_threads, revision=args.primary_revision,
    )

    w_secondary = None
    if args.secondary_model and args.secondary_model.lower() != "none":
        print(f"[scorer] Loading secondary ASR judge: faster-whisper {args.secondary_model}...", flush=True)
        w_secondary = WhisperModel(args.secondary_model, device=args.device, compute_type=args.compute_type, cpu_threads=args.cpu_threads)

    results: list[dict[str, Any]] = []
    for jp in args.in_jsonl:
        p = Path(jp)
        lines = [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
        meta = next((r for r in lines if r.get("record_type") == "meta"), {})
        summary = next((r for r in lines if r.get("record_type") == "summary"), {})
        all_utts = [r for r in lines if r.get("record_type") == "utt"]
        utts = [r for r in all_utts if not r.get("error")]

        refs = [u["text"] for u in utts]
        wavs = [u["wav_path"] for u in utts]
        if args.remap_prefix and "=" in args.remap_prefix:
            old_p, new_p = args.remap_prefix.split("=", 1)
            wavs = [w.replace(old_p, new_p, 1) if w.startswith(old_p) else w for w in wavs]
        if args.require_complete and (
            not utts or len(utts) != meta.get("n_prompts", len(all_utts))
            or len(utts) != len(all_utts) or len({r["uid"] for r in utts}) != len(utts)
            or any(not Path(w).is_file() or sf.info(w).frames == 0 for w in wavs)
        ):
            raise ValueError(f"Incomplete synthesis receipt: {p}")
        cats = [u.get("category", "default") for u in utts]

        print(f"[scorer] Transcribing {meta.get('engine')} | {meta.get('suite')} ({len(wavs)} utts)...", flush=True)
        if args.primary_checkpoint:
            hyps_p = transcribe_checkpointed(w_primary, wavs, args.primary_checkpoint, judge_hash)
        else:
            hyps_p = transcribe_whisper(w_primary, wavs)
        score_p_norm = compute_wer_cer_ci(refs, hyps_p, normalizer=norm)
        score_p_raw = compute_wer_cer_ci(refs, hyps_p, normalizer=None)

        # Category breakdowns (e.g. short_turn vs long_form in latency_sweep_20)
        by_category: dict[str, Any] = {}
        uniq_cats = sorted(set(cats))
        if len(uniq_cats) > 1:
            for c in uniq_cats:
                c_utts = [u for u in utts if u.get("category") == c]
                c_refs = [r for r, cat in zip(refs, cats, strict=True) if cat == c]
                c_hyps = [h for h, cat in zip(hyps_p, cats, strict=True) if cat == c]
                by_category[c] = {
                    "n": len(c_utts),
                    "ttfb_p50_ms": round(float(np.percentile([u["ttfb_ms"] for u in c_utts], 50)), 2),
                    "true_ttfa_p50_ms": round(float(np.percentile([u["true_ttfa_ms"] for u in c_utts], 50)), 2),
                    "true_ttfa_p95_ms": round(float(np.percentile([u["true_ttfa_ms"] for u in c_utts], 95)), 2),
                    "rtfx_median": round(float(np.median([u["rtfx"] for u in c_utts])), 2),
                    "whisper_turbo_norm": compute_wer_cer_ci(c_refs, c_hyps, normalizer=norm),
                }

        sec_scores = None
        if w_secondary is not None:
            hyps_s = transcribe_whisper(w_secondary, wavs)
            sec_scores = {
                "norm": compute_wer_cer_ci(refs, hyps_s, normalizer=norm),
                "raw": compute_wer_cer_ci(refs, hyps_s, normalizer=None),
            }

        iso_scores = None
        if args.isosyll_bin and args.isosyll_model and os.path.exists(args.isosyll_bin):
            hyps_i = transcribe_isosyll(wavs, args.isosyll_bin, args.isosyll_model, threads=args.cpu_threads)
            iso_scores = {
                "norm": compute_wer_cer_ci(refs, hyps_i, normalizer=norm),
                "raw": compute_wer_cer_ci(refs, hyps_i, normalizer=None),
            }

        # Worst 5 examples for qualitative error analysis in the paper
        per_utt_errs = []
        for u, r, h in zip(utts, refs, hyps_p, strict=True):
            rn, hn = norm(r), norm(h)
            w_err = 100.0 * jiwer.wer(rn, hn) if rn.strip() else 0.0
            per_utt_errs.append({"uid": u["uid"], "ref": r, "hyp_turbo": h, "wer_pct": round(w_err, 2)})
        per_utt_errs.sort(key=lambda x: x["wer_pct"], reverse=True)

        row = {
            "source_jsonl": str(p),
            "source_sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
            "meta": meta,
            "timing": summary,
            "by_category": by_category,
            "asr_primary_model": f"openai/whisper-{args.primary_model}",
            "whisper_turbo_norm": score_p_norm,
            "whisper_turbo_raw": score_p_raw,
            "whisper_small_en": sec_scores,
            "isosyll_v5": iso_scores,
            "worst5": per_utt_errs[:5],
        }
        results.append(row)
        print(
            f"  -> {meta.get('engine'):16s} | {meta.get('suite'):18s} | "
            f"TrueTTFA p50={summary.get('true_ttfa_p50_ms')}ms (p95={summary.get('true_ttfa_p95_ms')}ms) | "
            f"RTFx={summary.get('rtfx_median')}x | "
            f"Whisper-v3-Turbo WER={score_p_norm['wer_pct']:.2f}% [{score_p_norm['wer_ci95_lo']:.2f}–{score_p_norm['wer_ci95_hi']:.2f}]",
            flush=True,
        )

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "scored_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_s": round(time.time() - t0, 1),
        "primary_judge": f"openai/whisper-{args.primary_model}",
        "primary_revision": args.primary_revision,
        "results": results,
    }
    if args.primary_checkpoint:
        payload["primary_judge_config"] = judge
        payload["primary_judge_sha256"] = judge_hash
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"[scorer] Wrote {out_path} in {payload['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
