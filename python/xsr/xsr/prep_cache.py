"""Parallel cache builder for XSR on LibriSpeech clean-460 (or full 960h).

Writes everything to `/mnt/xbabe3-external/xsr/cache/libri460_v1/`:
  - `global_cmvn.npz`      mean (80,), istd (80,) over clean-460 train audio (JSR LogMel)
  - `speakers.json`        speaker_id -> dense index, utterance count, median SNR ranking
  - `lexicon.tsv`          ~89k-word canonical English pronunciation lexicon built directly from
                           the 33.3M MFA alignments in `mfa_phones_train960_v1.npz`!
  - `f0_energy.npz`        100 Hz continuous log-F0, V/UV, log-energy (float16) for fast loading
  - `dev_panel.json`       fixed 200-utt DEV prompts from validation.clean (test.clean stays sealed)

Usage:
  PYTHONPATH=python/xsr python -m xsr.prep_cache [--splits train.clean.100 train.clean.360] [--workers 32]
"""
from __future__ import annotations

import argparse
import collections
import glob
import io
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf

from xsr.features import N_MELS, LogMel, extract_f0_energy, num_mel_frames, pcm_to_float
from xsr.g2p import MFA_PHONES, PHONE_OFFSET, MfaPhoneStore

JSR_DATA = os.environ.get("JSR_DATA", "/mnt/xbabe3-external/jsr")
XSR_DATA = os.environ.get("XSR_DATA", "/mnt/xbabe3-external/xsr")
DEFAULT_PARQUET = os.path.join(JSR_DATA, "corpora/librispeech/hf_parquet/all")
DEFAULT_MFA = os.path.join(JSR_DATA, "h48-latency/data/mfa_train960_v1/mfa_phones_train960_v1.npz")


def _process_shard(args):
    import torch

    torch.set_num_threads(1)
    shard_path, max_seconds = args
    logmel = LogMel()
    tbl = pq.read_table(shard_path, columns=["id", "text", "speaker_id", "audio"])
    uids = tbl.column("id").to_pylist()
    texts = tbl.column("text").to_pylist()
    spks = tbl.column("speaker_id").to_pylist()
    auds = tbl.column("audio").to_pylist()

    mel_sum = np.zeros(N_MELS, dtype=np.float64)
    mel_sq = np.zeros(N_MELS, dtype=np.float64)
    mel_count = 0

    rows = []
    for uid, text, spk, aud in zip(uids, texts, spks, auds, strict=True):
        raw = aud["bytes"] if isinstance(aud, dict) else aud
        pcm, sr = sf.read(io.BytesIO(raw), dtype="int16")
        if sr != 16000 or pcm.ndim != 1:
            continue
        dur_s = len(pcm) / 16000.0
        if dur_s < 0.4 or dur_s > max_seconds:
            continue
        mel = logmel(pcm_to_float(pcm)).numpy()
        mel_sum += mel.sum(axis=0, dtype=np.float64)
        mel_sq += (mel.astype(np.float64) ** 2).sum(axis=0)
        mel_count += mel.shape[0]
        lf0, vuv, le, snr_db = extract_f0_energy(pcm)
        rows.append((
            uid,
            int(spk),
            text,
            int(mel.shape[0]),
            float(snr_db),
            lf0.astype(np.float16),
            vuv.astype(np.uint8),
            le.astype(np.float16),
        ))
    return shard_path, mel_sum, mel_sq, mel_count, rows


def build_cache(
    splits: list[str],
    out_dir: str,
    parquet_root: str = DEFAULT_PARQUET,
    mfa_path: str = DEFAULT_MFA,
    workers: int = 32,
    max_seconds: float = 18.0,
    max_shards: int = 0,
    shard_mod: int = 1,
    shard_rem: int = 0,
) -> None:
    t0 = time.time()
    os.makedirs(out_dir, exist_ok=True)
    shards: list[str] = []
    for s in splits:
        found = sorted(glob.glob(os.path.join(parquet_root, s, "*.parquet")))
        if not found:
            raise FileNotFoundError(f"no parquet shards found under {parquet_root}/{s}")
        shards.extend(found)
    if max_shards > 0:
        shards = shards[:max_shards]
    is_partial = shard_mod > 1
    if is_partial:
        shards = [s for i, s in enumerate(shards) if i % shard_mod == shard_rem]

    print(
        f"[prep_cache] Processing {len(shards)} parquet shards "
        f"(mod={shard_mod} rem={shard_rem}) across {workers} workers...",
        flush=True,
    )
    mfa = MfaPhoneStore(mfa_path)

    mel_sum = np.zeros(N_MELS, dtype=np.float64)
    mel_sq = np.zeros(N_MELS, dtype=np.float64)
    mel_count = 0

    spk_snrs: dict[int, list[float]] = collections.defaultdict(list)
    word_prons: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)

    all_uids: list[bytes] = []
    offsets: list[int] = [0]
    lf0_chunks: list[np.ndarray] = []
    vuv_chunks: list[np.ndarray] = []
    le_chunks: list[np.ndarray] = []
    snrs: list[float] = []

    from concurrent.futures import as_completed

    n_done = 0
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_process_shard, (s, max_seconds)) for s in shards]
        for fut in as_completed(futs):
            shard_path, ms, msq, mc, rows = fut.result()
            mel_sum += ms
            mel_sq += msq
            mel_count += mc
            for uid, spk, text, n_fr, snr_db, lf0, vuv, le in rows:
                spk_snrs[spk].append(snr_db)
                all_uids.append(uid.encode("ascii"))
                lf0_chunks.append(lf0)
                vuv_chunks.append(vuv)
                le_chunks.append(le)
                snrs.append(snr_db)
                offsets.append(offsets[-1] + len(lf0))

                # Accumulate canonical word -> MFA phone pronunciation counts.
                if uid in mfa:
                    words = text.upper().split()
                    for w_idx, phs in mfa.word_phones(uid):
                        if 0 <= w_idx < len(words):
                            w = words[w_idx]
                            # Exclude single-phone 'spn' unknown alignments from lexicon.
                            if phs and not (len(phs) == 1 and MFA_PHONES[phs[0]] == "spn"):
                                word_prons[w][tuple(phs)] += 1
            n_done += 1
            if n_done % 2 == 0 or n_done == len(shards):
                print(
                    f"[prep_cache] {n_done}/{len(shards)} shards | {len(all_uids)} utts | "
                    f"{mel_count / 360000:.1f} h | {time.time() - t0:.1f}s",
                    flush=True,
                )

    # 4. Packed F0 + VUV + Energy cache.
    np.savez(
        os.path.join(out_dir, "f0_energy.npz"),
        uids=np.asarray(all_uids, dtype="S24"),
        offsets=np.asarray(offsets, dtype=np.int64),
        log_f0=np.concatenate(lf0_chunks) if lf0_chunks else np.zeros(0, dtype=np.float16),
        vuv=np.concatenate(vuv_chunks) if vuv_chunks else np.zeros(0, dtype=np.uint8),
        log_e=np.concatenate(le_chunks) if le_chunks else np.zeros(0, dtype=np.float16),
        snr_db=np.asarray(snrs, dtype=np.float32),
    )

    if is_partial:
        # Save exact sufficient statistics for lossless multi-host merge.
        np.savez(
            os.path.join(out_dir, "partial_stats.npz"),
            mel_sum=mel_sum,
            mel_sq=mel_sq,
            mel_count=np.int64(mel_count),
        )
        with open(os.path.join(out_dir, "partial_spk_snrs.json"), "w", encoding="utf-8") as fh:
            json.dump({str(k): v for k, v in spk_snrs.items()}, fh)
        word_prons_ser = {
            w: {" ".join(MFA_PHONES[p] for p in phs): int(cnt) for phs, cnt in ctr.items()}
            for w, ctr in word_prons.items()
        }
        with open(os.path.join(out_dir, "partial_word_prons.json"), "w", encoding="utf-8") as fh:
            json.dump(word_prons_ser, fh)
        with open(os.path.join(out_dir, "partial_meta.json"), "w", encoding="utf-8") as fh:
            json.dump({"splits": splits, "shard_mod": shard_mod, "shard_rem": shard_rem}, fh)
        print(
            f"[prep_cache] PARTIAL ({shard_rem}/{shard_mod}) DONE in {time.time() - t0:.1f}s -> {out_dir} "
            f"(utts={len(all_uids)}, hours={mel_count / 360000:.2f}h)",
            flush=True,
        )
        return

    # 1. GlobalCMVN
    mean = (mel_sum / max(1, mel_count)).astype(np.float32)
    var = np.maximum(mel_sq / max(1, mel_count) - mean.astype(np.float64) ** 2, 1e-6)
    istd = (1.0 / np.sqrt(var)).astype(np.float32)
    np.savez(os.path.join(out_dir, "global_cmvn.npz"), mean=mean, istd=istd, frames=np.int64(mel_count))

    # 2. Speakers table ranked by median SNR (descending) so speaker 0..9 are the cleanest voices!
    spk_rows = []
    for spk, vals in spk_snrs.items():
        spk_rows.append((spk, len(vals), float(np.median(vals))))
    spk_rows.sort(key=lambda x: (-x[2], -x[1], x[0]))
    spk_meta = {
        "splits": splits,
        "num_speakers": len(spk_rows),
        "id_to_idx": {str(spk): idx for idx, (spk, _, _) in enumerate(spk_rows)},
        "speakers": [
            {"idx": idx, "speaker_id": spk, "utterances": cnt, "median_snr_db": round(med, 2)}
            for idx, (spk, cnt, med) in enumerate(spk_rows)
        ],
    }
    with open(os.path.join(out_dir, "speakers.json"), "w", encoding="utf-8") as fh:
        json.dump(spk_meta, fh, indent=2)

    # 3. Canonical MFA-derived English pronunciation lexicon.
    lex_path = os.path.join(out_dir, "lexicon.tsv")
    with open(lex_path, "w", encoding="utf-8") as fh:
        for w in sorted(word_prons):
            best_phs, _ = word_prons[w].most_common(1)[0]
            pstr = " ".join(MFA_PHONES[p] for p in best_phs)
            fh.write(f"{w}\t{pstr}\n")

    # 5. Fixed 200-utterance DEV evaluation panel from validation.clean (test sets untouched).
    _write_dev_panel(parquet_root, out_dir)

    print(
        f"[prep_cache] DONE in {time.time() - t0:.1f}s -> {out_dir}\n"
        f"  utts={len(all_uids)}, hours={mel_count / 360000:.2f}h, "
        f"speakers={len(spk_rows)}, lexicon={len(word_prons)} words, "
        f"top_speaker={spk_rows[0] if spk_rows else None}",
        flush=True,
    )


def _write_dev_panel(parquet_root: str, out_dir: str) -> None:
    dev_shards = sorted(glob.glob(os.path.join(parquet_root, "validation.clean", "*.parquet")))
    dev_panel = []
    for ds in dev_shards:
        dt = pq.read_table(ds, columns=["id", "text", "speaker_id"])
        for u, t, s in zip(
            dt.column("id").to_pylist(),
            dt.column("text").to_pylist(),
            dt.column("speaker_id").to_pylist(),
            strict=True,
        ):
            if 20 <= len(t) <= 180:
                dev_panel.append({"uid": u, "text": t, "speaker_id": int(s)})
            if len(dev_panel) >= 200:
                break
        if len(dev_panel) >= 200:
            break
    with open(os.path.join(out_dir, "dev_panel.json"), "w", encoding="utf-8") as fh:
        json.dump(dev_panel, fh, indent=2)


def merge_caches(partial_dirs: list[str], out_dir: str, parquet_root: str = DEFAULT_PARQUET) -> None:
    """Losslessly merge multi-host partial caches into a single canonical XSR cache directory."""
    t0 = time.time()
    os.makedirs(out_dir, exist_ok=True)
    mel_sum = np.zeros(N_MELS, dtype=np.float64)
    mel_sq = np.zeros(N_MELS, dtype=np.float64)
    mel_count = 0
    spk_snrs: dict[int, list[float]] = collections.defaultdict(list)
    word_prons: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    splits: list[str] = []

    uids_all: list[np.ndarray] = []
    offsets_all: list[np.ndarray] = [np.zeros(1, dtype=np.int64)]
    lf0_all: list[np.ndarray] = []
    vuv_all: list[np.ndarray] = []
    le_all: list[np.ndarray] = []
    snr_all: list[np.ndarray] = []
    cur_off = 0

    for d in partial_dirs:
        st = np.load(os.path.join(d, "partial_stats.npz"))
        mel_sum += st["mel_sum"]
        mel_sq += st["mel_sq"]
        mel_count += int(st["mel_count"])

        with open(os.path.join(d, "partial_spk_snrs.json"), encoding="utf-8") as fh:
            for k, vals in json.load(fh).items():
                spk_snrs[int(k)].extend(vals)
        with open(os.path.join(d, "partial_word_prons.json"), encoding="utf-8") as fh:
            for w, pmap in json.load(fh).items():
                for pstr, cnt in pmap.items():
                    word_prons[w][pstr] += int(cnt)
        meta_p = os.path.join(d, "partial_meta.json")
        if os.path.exists(meta_p) and not splits:
            with open(meta_p, encoding="utf-8") as fh:
                splits = json.load(fh).get("splits", [])

        f0z = np.load(os.path.join(d, "f0_energy.npz"))
        u = f0z["uids"]
        if len(u) > 0:
            uids_all.append(u)
            off = f0z["offsets"][1:] + cur_off
            offsets_all.append(off)
            cur_off = int(off[-1])
            lf0_all.append(f0z["log_f0"])
            vuv_all.append(f0z["vuv"])
            le_all.append(f0z["log_e"])
            snr_all.append(f0z["snr_db"])

    mean = (mel_sum / max(1, mel_count)).astype(np.float32)
    var = np.maximum(mel_sq / max(1, mel_count) - mean.astype(np.float64) ** 2, 1e-6)
    istd = (1.0 / np.sqrt(var)).astype(np.float32)
    np.savez(os.path.join(out_dir, "global_cmvn.npz"), mean=mean, istd=istd, frames=np.int64(mel_count))

    spk_rows = [(spk, len(vals), float(np.median(vals))) for spk, vals in spk_snrs.items()]
    spk_rows.sort(key=lambda x: (-x[2], -x[1], x[0]))
    spk_meta = {
        "splits": splits,
        "num_speakers": len(spk_rows),
        "id_to_idx": {str(spk): idx for idx, (spk, _, _) in enumerate(spk_rows)},
        "speakers": [
            {"idx": idx, "speaker_id": spk, "utterances": cnt, "median_snr_db": round(med, 2)}
            for idx, (spk, cnt, med) in enumerate(spk_rows)
        ],
    }
    with open(os.path.join(out_dir, "speakers.json"), "w", encoding="utf-8") as fh:
        json.dump(spk_meta, fh, indent=2)

    with open(os.path.join(out_dir, "lexicon.tsv"), "w", encoding="utf-8") as fh:
        for w in sorted(word_prons):
            best_pstr, _ = word_prons[w].most_common(1)[0]
            fh.write(f"{w}\t{best_pstr}\n")

    np.savez(
        os.path.join(out_dir, "f0_energy.npz"),
        uids=np.concatenate(uids_all) if uids_all else np.zeros(0, dtype="S24"),
        offsets=np.concatenate(offsets_all),
        log_f0=np.concatenate(lf0_all) if lf0_all else np.zeros(0, dtype=np.float16),
        vuv=np.concatenate(vuv_all) if vuv_all else np.zeros(0, dtype=np.uint8),
        log_e=np.concatenate(le_all) if le_all else np.zeros(0, dtype=np.float16),
        snr_db=np.concatenate(snr_all) if snr_all else np.zeros(0, dtype=np.float32),
    )

    _write_dev_panel(parquet_root, out_dir)
    n_utts = sum(len(u) for u in uids_all)
    print(
        f"[prep_cache] MERGED {len(partial_dirs)} partials in {time.time() - t0:.1f}s -> {out_dir}\n"
        f"  utts={n_utts}, hours={mel_count / 360000:.2f}h, "
        f"speakers={len(spk_rows)}, lexicon={len(word_prons)} words, "
        f"top_speaker={spk_rows[0] if spk_rows else None}",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--splits", nargs="+", default=["train.clean.100", "train.clean.360"])
    ap.add_argument("--out", default=os.path.join(XSR_DATA, "cache/libri460_v1"))
    ap.add_argument("--parquet-root", default=DEFAULT_PARQUET)
    ap.add_argument("--mfa", default=DEFAULT_MFA)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--max-seconds", type=float, default=18.0)
    ap.add_argument("--max-shards", type=int, default=0, help=">0 for quick test subset")
    ap.add_argument("--shard-mod", type=int, default=1, help="Multi-host sharding modulus K")
    ap.add_argument("--shard-rem", type=int, default=0, help="Multi-host shard index 0..K-1")
    ap.add_argument("--merge", nargs="+", default=[], help="Merge partial cache dirs into --out")
    a = ap.parse_args()
    if a.merge:
        merge_caches(a.merge, out_dir=a.out, parquet_root=a.parquet_root)
        return
    build_cache(
        splits=a.splits,
        out_dir=a.out,
        parquet_root=a.parquet_root,
        mfa_path=a.mfa,
        workers=a.workers,
        max_seconds=a.max_seconds,
        max_shards=a.max_shards,
        shard_mod=a.shard_mod,
        shard_rem=a.shard_rem,
    )


if __name__ == "__main__":
    main()
