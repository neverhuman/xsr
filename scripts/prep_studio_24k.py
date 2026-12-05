#!/usr/bin/env python3
"""128-core CPU Studio 24 kHz Corpus Curator (LibriTTS-R via HuggingFace fast CDN).

Downloads native 24 kHz Parquet shards of `mythicinfinity/libritts_r` in parallel,
cleans, rejects clipped/silent/bad utterances, trims excessive edge silence conservatively
(-45 dBFS + 40 ms clean pad), peak-limits to -1.5 dBFS, and writes FLAC-in-Parquet
shards directly synced to `xbabe3:/mnt/xbabe3-external/xsr/corpora_24k/librittsr/`.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import subprocess
import time
import urllib.request
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import soundfile as sf

HF_DATASET = "mythicinfinity/libritts_r"
from xsr.audio_profile import NATIVE_V2

TARGET_SR = NATIVE_V2.sample_rate


def _list_hf_parquets(split: str) -> list[str]:
    url = f"https://huggingface.co/api/datasets/{HF_DATASET}/tree/main/data/{split}"
    req = urllib.request.Request(url, headers={"User-Agent": "xsr-prep24k/1.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        items = json.loads(resp.read().decode("utf-8"))
    return sorted(it["path"] for it in items if it.get("type") == "file" and it["path"].endswith(".parquet"))


def _download_one(rel_path: str, dst: Path) -> Path:
    if dst.exists() and dst.stat().st_size > 1024:
        return dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".parquet.part")
    url = f"https://huggingface.co/datasets/{HF_DATASET}/resolve/main/{rel_path}"
    subprocess.run(["curl", "-sS", "-L", "-C", "-", "--retry", "5", "-o", str(tmp), url], check=True)
    os.replace(tmp, dst)
    return dst


def _clean_row(args: tuple[str, str, str, bytes]) -> dict | None:
    utt_id, spk_id, text, raw_bytes = args
    text = (text or "").strip()
    if len(text) < 2 or not raw_bytes:
        return None
    try:
        wav, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32", always_2d=False)
    except Exception:
        return None
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if sr != TARGET_SR or len(wav) < TARGET_SR or not np.all(np.isfinite(wav)):
        return None
    if int(np.sum(np.abs(wav) >= 0.999)) > 12:
        return None
    wav = wav - float(np.mean(wav))
    rms = float(np.sqrt(np.mean(wav**2) + 1e-12))
    rms_db = float(20.0 * np.log10(rms))
    if rms_db < -42.0 or rms_db > -6.0:
        return None

    # Conservative leading/trailing silence trim (-45 dBFS + 40 ms pad -> instant natural onset!)
    peak = float(np.max(np.abs(wav)) + 1e-12)
    win = 240  # 10 ms at 24 kHz
    n_fr = len(wav) // win
    if n_fr < 10:
        return None
    env = np.sqrt(np.mean(wav[: n_fr * win].reshape(n_fr, win) ** 2, axis=1) + 1e-12)
    thr = max(peak * 10.0 ** (-45.0 / 20.0), 1e-4)
    active = np.where(env >= thr)[0]
    if len(active) < 8:
        return None
    s_fr = max(0, int(active[0]) - 4)
    e_fr = min(n_fr, int(active[-1]) + 5)
    wav = wav[s_fr * win : e_fr * win]
    dur_s = len(wav) / float(TARGET_SR)
    if dur_s < 1.0 or dur_s > 16.0:
        return None

    p2 = float(np.max(np.abs(wav)) + 1e-12)
    if p2 > 0.92:
        wav = wav * (0.84 / p2)
        p2 = 0.84

    buf = io.BytesIO()
    sf.write(buf, wav, TARGET_SR, format="FLAC", subtype="PCM_16")
    return {
        "utt_id": str(utt_id),
        "speaker_id": str(spk_id),
        "text": text,
        "sr": TARGET_SR,
        "duration_s": round(dur_s, 4),
        "rms_db": round(rms_db, 2),
        "peak": round(p2, 4),
        "audio_flac": buf.getvalue(),
    }


def process_split(
    split: str,
    stage: Path,
    out: Path,
    workers: int,
    dl_threads: int,
    rsync_dest: str,
    cleanup_stage: bool,
) -> dict:
    paths = _list_hf_parquets(split)
    print(f"[prep24k] Split {split}: {len(paths)} HF Parquet shards; downloading ({dl_threads} parallel)...", flush=True)
    t0 = time.time()
    kept, rejected, total_dur, out_idx = 0, 0, 0.0, 0
    out.mkdir(parents=True, exist_ok=True)

    # Process in waves of 8 shards to keep /dev/shm usage tiny (< 4 GB!)
    wave_sz = max(4, dl_threads)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for w0 in range(0, len(paths), wave_sz):
            wave = paths[w0 : w0 + wave_sz]
            local_files: list[Path] = []
            with ThreadPoolExecutor(max_workers=dl_threads) as dl_ex:
                futs = [
                    dl_ex.submit(_download_one, rp, stage / split / os.path.basename(rp))
                    for rp in wave
                ]
                for f in futs:
                    local_files.append(f.result())

            for pf in local_files:
                tbl = pq.read_table(pf)
                cols = set(tbl.column_names)
                txt_col = "text_normalized" if "text_normalized" in cols else ("text_original" if "text_original" in cols else "text")
                id_col = "id" if "id" in cols else "utterance_id"
                spk_col = "speaker_id" if "speaker_id" in cols else "speaker"

                rows_in = []
                for i in range(tbl.num_rows):
                    ab = tbl["audio"][i].as_py()
                    raw = ab["bytes"] if isinstance(ab, dict) else ab
                    rows_in.append(
                        (
                            str(tbl[id_col][i].as_py()) if id_col in cols else f"{split}_{out_idx}_{i}",
                            str(tbl[spk_col][i].as_py()) if spk_col in cols else "0",
                            str(tbl[txt_col][i].as_py()),
                            raw,
                        )
                    )
                cleaned = []
                for res in pool.map(_clean_row, rows_in, chunksize=16):
                    if res is None:
                        rejected += 1
                    else:
                        cleaned.append(res)
                        kept += 1
                        total_dur += res["duration_s"]
                if cleaned:
                    out_p = out / f"{split}-{out_idx:05d}.parquet"
                    tmp_p = out_p.with_suffix(".parquet.tmp")
                    pq.write_table(pa.Table.from_pylist(cleaned), tmp_p, compression="zstd")
                    os.replace(tmp_p, out_p)
                    out_idx += 1
                    if rsync_dest:
                        subprocess.run(["rsync", "-a", str(out_p), rsync_dest], check=True)
                        if cleanup_stage:
                            out_p.unlink(missing_ok=True)
                if cleanup_stage:
                    pf.unlink(missing_ok=True)
            print(
                f"[prep24k]   {split} wave {min(w0+wave_sz, len(paths))}/{len(paths)}: "
                f"kept={kept} rej={rejected} hours={total_dur/3600:.2f} elapsed={time.time()-t0:.1f}s",
                flush=True,
            )

    stats = {
        "split": split,
        "kept": kept,
        "rejected": rejected,
        "shards": out_idx,
        "hours": round(total_dur / 3600.0, 3),
        "elapsed_s": round(time.time() - t0, 1),
    }
    print(f"[prep24k] DONE {split}: {json.dumps(stats)}", flush=True)
    return stats


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--splits", nargs="+", default=["dev.clean", "train.clean.100", "train.clean.360"])
    ap.add_argument("--stage-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--rsync-dest", default="")
    ap.add_argument("--workers", type=int, default=min(96, os.cpu_count() or 8))
    ap.add_argument("--dl-threads", type=int, default=8)
    ap.add_argument("--cleanup-stage", action="store_true")
    a = ap.parse_args()

    stage, out = Path(a.stage_dir), Path(a.out_dir)
    stage.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, dict] = {}
    for sp in a.splits:
        manifest[sp] = process_split(
            sp, stage, out, workers=a.workers, dl_threads=a.dl_threads, rsync_dest=a.rsync_dest, cleanup_stage=a.cleanup_stage
        )
    mf = out / "manifest.json"
    mf.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    if a.rsync_dest:
        subprocess.run(["rsync", "-a", str(mf), a.rsync_dest], check=True)
    print(f"[prep24k] ALL COMPLETE: {json.dumps(manifest)}", flush=True)


if __name__ == "__main__":
    main()
