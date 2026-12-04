"""Active Closed-Loop Hard-Utterance Miner (`xsr` INT8 -> `isosyll v5.0.0` WER on `xbabe0` 128-Core).

Synthesizes a rolling sample of LibriSpeech training utterances through the live pure-Rust `xsr`
INT8 bundle across parallel CPU workers, transcribes them with released pure-Rust `isosyll v5.0.0`,
and writes `hard_uids.json` (ranked by WER > 0%) + Top-20 hardest misrecognized words so
`AcousticParquetStream` upsamples the exact utterances JSR struggles to understand!
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import re
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pyarrow.parquet as pq


def norm_words(text: str) -> list[str]:
    return re.findall(r"[a-z']+", text.lower())


def _edit_dist(a: list[str], b: list[str]) -> int:
    n, m = len(a), len(b)
    dp = list(range(m + 1))
    for i in range(1, n + 1):
        prev = dp[0]
        dp[0] = i
        for j in range(1, m + 1):
            cur = dp[j]
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + (0 if a[i - 1] == b[j - 1] else 1))
            prev = cur
    return dp[m]


def compute_wer_cer(refs: list[str], hyps: list[str]) -> tuple[float, float, list[float]]:
    w_ed, w_tot = 0, 0
    per_utt: list[float] = []
    for r, h in zip(refs, hyps, strict=True):
        rw, hw = norm_words(r), norm_words(h)
        ed = _edit_dist(rw, hw)
        w_ed += ed
        w_tot += len(rw)
        per_utt.append(100.0 * ed / max(1, len(rw)))
    return 100.0 * w_ed / max(1, w_tot), 0.0, per_utt


def transcribe_isosyll(
    wav_paths: list[str], isosyll_bin: str, isosyll_model: str, threads: int = 8
) -> list[str]:
    if not wav_paths:
        return []
    cmd = [
        isosyll_bin, "transcribe", *wav_paths,
        "--mode", "final", "--json", "--model", isosyll_model, "--threads", str(threads),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    by_path: dict[str, str] = {}
    ordered: list[str] = []
    for line in proc.stdout.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        obj = json.loads(line)
        txt = str(obj.get("text", ""))
        ordered.append(txt)
        if "file" in obj:
            by_path[os.path.abspath(str(obj["file"]))] = txt
    if len(by_path) == len(wav_paths):
        return [by_path[os.path.abspath(p)] for p in wav_paths]
    return ordered


def _synth_one(args: tuple[str, str, str, int, str]) -> tuple[str, bool]:
    xsr_bin, bundle, txt, spk, out_wav = args
    try:
        subprocess.run(
            [
                xsr_bin, "speak", "--model", bundle, "--text", txt,
                "--speaker", str(spk), "--chunk-schedule", "4,8,16", "--out", out_wav,
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        return out_wav, True
    except Exception:  # noqa: BLE001
        return out_wav, False


def mine_hard_utterances(
    bundle_dir: str,
    xsr_bin: str,
    isosyll_bin: str,
    isosyll_model: str,
    parquet_root: str,
    splits: list[str],
    out_json: str,
    sample_utts: int = 1500,
    workers: int = 64,
    isosyll_procs: int = 8,
    isosyll_threads: int = 12,
    seed: int = 0,
    max_keep: int = 5000,
) -> dict:
    t0 = time.time()
    rng = np.random.default_rng(seed if seed > 0 else int(time.time()))
    shards: list[str] = []
    for sp in splits:
        shards.extend(sorted(glob.glob(os.path.join(parquet_root, sp, "*.parquet"))))
    if not shards:
        raise FileNotFoundError(f"no shards under {parquet_root} for {splits}")

    # Sample utterances uniformly across random shards
    rng.shuffle(shards)
    picked: list[tuple[str, str]] = []
    per_shard = max(20, (sample_utts + min(len(shards), 24) - 1) // min(len(shards), 24))
    for sp in shards:
        tbl = pq.read_table(sp, columns=["id", "text"])
        uids = tbl.column("id").to_pylist()
        texts = tbl.column("text").to_pylist()
        order = rng.permutation(len(uids))
        got = 0
        for idx in order:
            txt = str(texts[idx])
            if 20 <= len(txt) <= 180:
                picked.append((str(uids[idx]), txt))
                got += 1
                if got >= per_shard or len(picked) >= sample_utts:
                    break
        if len(picked) >= sample_utts:
            break

    with tempfile.TemporaryDirectory() as td:
        jobs = [
            (xsr_bin, bundle_dir, txt, i % 3, os.path.join(td, f"m_{i:05d}.wav"))
            for i, (_, txt) in enumerate(picked)
        ]
        with ThreadPoolExecutor(max_workers=workers) as ex:
            results = list(ex.map(_synth_one, jobs))

        ok_uids, ok_refs, ok_wavs = [], [], []
        for (uid, txt), (wp, ok) in zip(picked, results, strict=True):
            if ok and os.path.exists(wp):
                ok_uids.append(uid)
                ok_refs.append(txt)
                ok_wavs.append(wp)

        # Parallel multi-process isosyll v5.0.0 transcription saturating all 128 CPU cores!
        n_procs = max(1, min(isosyll_procs, len(ok_wavs)))
        chunk_sz = max(1, (len(ok_wavs) + n_procs - 1) // n_procs)
        wav_chunks = [ok_wavs[i : i + chunk_sz] for i in range(0, len(ok_wavs), chunk_sz)]
        with ThreadPoolExecutor(max_workers=n_procs) as ex:
            chunk_hyps = list(
                ex.map(
                    lambda ch: transcribe_isosyll(ch, isosyll_bin, isosyll_model, threads=isosyll_threads),
                    wav_chunks,
                )
            )
        hyps: list[str] = [h for sub in chunk_hyps for h in sub]

    wer_all, cer_all, per_utt_wer = compute_wer_cer(ok_refs, hyps)

    # Merge with any prior mined hard UIDs (keep top `max_keep` hardest!)
    prior: dict[str, dict] = {}
    if os.path.exists(out_json):
        try:
            old = json.load(open(out_json, encoding="utf-8"))
            for row in old.get("hard_utts", []):
                prior[str(row["uid"])] = row
        except Exception:  # noqa: BLE001
            pass

    missed_words: collections.Counter = collections.Counter()
    newly_hard = 0
    for uid, ref, hyp, w_err in zip(ok_uids, ok_refs, hyps, per_utt_wer, strict=True):
        if w_err > 0.0:
            newly_hard += 1
            prior[uid] = {"uid": uid, "wer": round(w_err, 2), "ref": ref, "hyp": hyp}
            hyp_set = set(norm_words(hyp))
            for rw in norm_words(ref):
                if rw not in hyp_set:
                    missed_words[rw] += 1
        elif uid in prior:
            # Utterance is now pronounced cleanly -> graduate it out of hard pool!
            prior.pop(uid, None)

    ranked = sorted(prior.values(), key=lambda x: -float(x["wer"]))[:max_keep]
    report = {
        "ts": int(time.time()),
        "sampled": len(ok_uids),
        "sample_wer_isosyll_pct": round(wer_all, 3),
        "sample_cer_isosyll_pct": round(cer_all, 3),
        "newly_hard": newly_hard,
        "total_hard_pool": len(ranked),
        "top_missed_words": missed_words.most_common(25),
        "hard_uids": [r["uid"] for r in ranked],
        "hard_utts": ranked[:200],
        "elapsed_s": round(time.time() - t0, 1),
    }
    os.makedirs(os.path.dirname(os.path.abspath(out_json)), exist_ok=True)
    tmp = out_json + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    os.replace(tmp, out_json)
    print(
        f"[mine_hard] sampled={len(ok_uids)} isosyll_WER={wer_all:.2f}% hard={newly_hard} "
        f"pool={len(ranked)} elapsed={report['elapsed_s']}s top_missed={missed_words.most_common(8)}",
        flush=True,
    )
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bundle", required=True)
    ap.add_argument("--xsr-bin", required=True)
    ap.add_argument("--isosyll-bin", required=True)
    ap.add_argument("--isosyll-model", required=True)
    ap.add_argument("--parquet-root", required=True)
    ap.add_argument("--splits", nargs="+", default=["train.clean.100", "train.clean.360", "train.other.500"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--sample-utts", type=int, default=1500)
    ap.add_argument("--workers", type=int, default=64)
    ap.add_argument("--isosyll-procs", type=int, default=8, help="Concurrent isosyll processes (saturate 128 cores)")
    ap.add_argument("--isosyll-threads", type=int, default=12, help="Threads per isosyll process")
    ap.add_argument("--pull-bundle", default="", help="Optional rsync source (e.g. xbabe3:/.../latest_int8/)")
    ap.add_argument("--push-targets", nargs="*", default=[], help="Optional rsync destinations for hard_uids.json")
    ap.add_argument("--loop-sec", type=int, default=0, help=">0 runs continuously every N seconds")
    a = ap.parse_args()
    while True:
        if a.pull_bundle:
            try:
                subprocess.run(
                    ["rsync", "-a", a.pull_bundle.rstrip("/") + "/", a.bundle.rstrip("/") + "/"],
                    check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=120,
                )
            except Exception:  # noqa: BLE001
                pass
        mine_hard_utterances(
            bundle_dir=a.bundle,
            xsr_bin=a.xsr_bin,
            isosyll_bin=a.isosyll_bin,
            isosyll_model=a.isosyll_model,
            parquet_root=a.parquet_root,
            splits=a.splits,
            out_json=a.out,
            sample_utts=a.sample_utts,
            workers=a.workers,
            isosyll_procs=a.isosyll_procs,
            isosyll_threads=a.isosyll_threads,
        )
        for dst in a.push_targets:
            try:
                subprocess.run(
                    ["rsync", "-a", a.out, dst],
                    check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=30,
                )
            except Exception:  # noqa: BLE001
                pass
        if a.loop_sec <= 0:
            break
        time.sleep(a.loop_sec)


if __name__ == "__main__":
    main()
