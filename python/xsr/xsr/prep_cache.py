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
import multiprocessing
import os
from pathlib import Path
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf

from xsr.audio_profile import AUDIO_PROFILES, AudioProfile, LEGACY
from xsr.data import acoustic_rows, parquet_shards
from xsr.features import extract_f0_energy, make_logmel, pcm_to_float
from xsr.g2p import MFA_PHONES, PHONE_OFFSET, MfaPhoneStore

JSR_DATA = os.environ.get("JSR_DATA", "/mnt/xbabe3-external/jsr")
XSR_DATA = os.environ.get("XSR_DATA", "/mnt/xbabe3-external/xsr")
DEFAULT_PARQUET = os.path.join(JSR_DATA, "corpora/librispeech/hf_parquet/all")
DEFAULT_MFA = os.path.join(JSR_DATA, "h48-latency/data/mfa_train960_v1/mfa_phones_train960_v1.npz")


def _process_shard(args):
    import torch

    torch.set_num_threads(1)
    shard_path, max_seconds, profile, allowed_uids = args
    logmel = make_logmel(profile)
    mel_sum = np.zeros(profile.n_mels, dtype=np.float64)
    mel_sq = np.zeros(profile.n_mels, dtype=np.float64)
    mel_count = 0

    rows = []
    for uid, text, spk, raw in acoustic_rows(shard_path):
        if allowed_uids is not None and uid not in allowed_uids:
            continue
        pcm, sr = sf.read(io.BytesIO(raw), dtype="int16")
        if sr != profile.sample_rate or pcm.ndim != 1:
            continue
        dur_s = len(pcm) / sr
        if dur_s < 0.4 or dur_s > max_seconds:
            continue
        mel = logmel(pcm_to_float(pcm)).numpy()
        mel_sum += mel.sum(axis=0, dtype=np.float64)
        mel_sq += (mel.astype(np.float64) ** 2).sum(axis=0)
        mel_count += mel.shape[0]
        lf0, vuv, le, snr_db = extract_f0_energy(pcm, profile=profile)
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
    workers: int = 16,
    max_seconds: float = 18.0,
    max_shards: int = 0,
    shard_mod: int = 1,
    shard_rem: int = 0,
    preserve_speakers: str = "",
    profile: AudioProfile = LEGACY,
    allowed_uids: set[str] | None = None,
) -> None:
    if profile != LEGACY and any(not split.startswith("train.") for split in splits):
        raise ValueError("native CMVN must use training splits")
    t0 = time.time()
    os.makedirs(out_dir, exist_ok=True)
    shards: list[str] = []
    for s in splits:
        found = parquet_shards(parquet_root, s)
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
        f"(mod={shard_mod} rem={shard_rem}) across {workers} spawn workers...",
        flush=True,
    )

    mel_sum = np.zeros(profile.n_mels, dtype=np.float64)
    mel_sq = np.zeros(profile.n_mels, dtype=np.float64)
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

    # IMPORTANT: Use `spawn` context AND load MfaPhoneStore ONLY in parent after spawning pool
    # so worker processes never copy the 506 MB MFA alignment dictionary (prevents OOM on 64+ cores!).
    mp_ctx = multiprocessing.get_context("spawn")
    n_done = 0
    n_aligned = 0
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp_ctx) as ex:
        futs = [ex.submit(_process_shard, (s, max_seconds, profile, allowed_uids)) for s in shards]
        mfa = MfaPhoneStore(mfa_path)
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
                    n_aligned += 1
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
                    f"{mel_count / (profile.frame_rate * 3600):.1f} h | {time.time() - t0:.1f}s",
                    flush=True,
                )

    if not all_uids:
        raise ValueError("no utterances match the requested audio geometry and UID selection")
    if profile != LEGACY and not n_aligned:
        raise ValueError("native audio has no matching alignments in the selected MFA cache")

    # 4. Packed F0 + VUV + Energy cache.
    np.savez(
        os.path.join(out_dir, "f0_energy.npz"),
        uids=np.asarray(all_uids, dtype="S"),
        sample_rate=profile.sample_rate,
        hop_samples=profile.hop_samples,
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
            json.dump({"splits": splits, "shard_mod": shard_mod, "shard_rem": shard_rem, "sample_rate": profile.sample_rate}, fh)
        print(
            f"[prep_cache] PARTIAL ({shard_rem}/{shard_mod}) DONE in {time.time() - t0:.1f}s -> {out_dir} "
            f"(utts={len(all_uids)}, hours={mel_count / (profile.frame_rate * 3600):.2f}h)",
            flush=True,
        )
        return

    # 1. GlobalCMVN
    mean = (mel_sum / max(1, mel_count)).astype(np.float32)
    var = np.maximum(mel_sq / max(1, mel_count) - mean.astype(np.float64) ** 2, 1e-6)
    istd = (1.0 / np.sqrt(var)).astype(np.float32)
    np.savez(os.path.join(out_dir, "global_cmvn.npz"), mean=mean, istd=istd, frames=np.int64(mel_count))

    # 2. Speakers table: preserve prior speaker indices verbatim if --preserve-speakers is given,
    #    then append new speakers ranked by median SNR descending!
    spk_rows = []
    for spk, vals in spk_snrs.items():
        spk_rows.append((spk, len(vals), float(np.median(vals))))
    if preserve_speakers and os.path.exists(preserve_speakers):
        with open(preserve_speakers, encoding="utf-8") as fh:
            prev_meta = json.load(fh)
        prev_order = [int(s["speaker_id"]) for s in prev_meta.get("speakers", [])]
        by_spk = {spk: (spk, cnt, med) for spk, cnt, med in spk_rows}
        ordered = []
        seen = set()
        for spk in prev_order:
            seen.add(spk)
            if spk in by_spk:
                ordered.append(by_spk[spk])
            else:
                ordered.append((spk, 0, 0.0))
        extra = [row for row in spk_rows if row[0] not in seen]
        extra.sort(key=lambda x: (-x[2], -x[1], x[0]))
        spk_rows = ordered + extra
    else:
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


ADVERSARIAL_PROMPTS: list[dict[str, str]] = [
    {"uid": "adv-001", "text": "Dr. Smith paid $42.50 in 2026 for 99.5% real-time CPU synthesis."},
    {"uid": "adv-002", "text": "He almost exclaimed out loud at the insistency of this materialised thing."},
    {"uid": "adv-003", "text": "Don't forget Mrs. Jones's 1st, 2nd, 3rd, and 21st quarterly reports!"},
    {"uid": "adv-004", "text": "The quick brown fox jumps over the lazy dog — state-of-the-art clarity."},
    {"uid": "adv-005", "text": "In 1984, 3.14 billion bytes flowed through our API without a single glitch."},
    {"uid": "adv-006", "text": "Can you hear XSR streaming at 100 Hz with zero underruns? Yes, crystal clear!"},
    {"uid": "adv-007", "text": "Prof. Miller compared TTS vs ASR latency on ARM64 and AVX2 hardware."},
    {"uid": "adv-008", "text": "She couldn't realise why the knight wrote a subtle lamb rhythm on his thumb."},
    {"uid": "adv-009", "text": "Wait: check the temperature, 72.8 degrees, and confirm the $1,250.00 invoice."},
    {"uid": "adv-010", "text": "Zero, one, two, three, four, five, six, seven, eight, nine, ten!"},
    {"uid": "adv-011", "text": "Hello."},
    {"uid": "adv-012", "text": "Stop right there!"},
    {"uid": "adv-013", "text": "The organisation's centre prioritised colour, honour, and favour over speed."},
    {"uid": "adv-014", "text": "Emergency: call 911 immediately if voltage exceeds 240 volts or 15.5 amps."},
    {"uid": "adv-015", "text": "Neither Mr. Brown nor St. Claire knew whether the cinema closed at 11:30."},
    {"uid": "adv-016", "text": "Quantization preserves exact bit-level parity across heterogeneous silicon."},
    {"uid": "adv-017", "text": "Why did the psychology professor criticise the cynical physician's cycle?"},
    {"uid": "adv-018", "text": "Every single millisecond counts when building low-latency conversational agents."},
    {"uid": "adv-019", "text": "We shipped v1.0.0 with 40% lower memory usage and 3.5x faster throughput."},
    {"uid": "adv-020", "text": "Although the night was rough, they thought through the thorough breakthrough."},
    {"uid": "adv-021", "text": "A gentle giraffe gingerly judged the giant gemstone in Geneva."},
    {"uid": "adv-022", "text": "Please verify the SSH, TCP, HTTP, and JSON endpoints before midnight."},
    {"uid": "adv-023", "text": "No row, no rope, no role — pronounce every final consonant distinctly."},
    {"uid": "adv-024", "text": "How much wood would a woodchuck chuck if a woodchuck could chuck wood?"},
    {"uid": "adv-025", "text": "Good morning! Today is December 4th, 2026, and all systems are nominal."},
]


def _write_dev_panel(parquet_root: str, out_dir: str) -> None:
    """Build a STRATIFIED multi-speaker 200-utt dev_panel across ALL validation.clean speakers,
    plus a 25-prompt adversarial_panel.json covering numbers, currency, OOVs, and punctuation."""
    split = "dev.clean" if not parquet_shards(parquet_root, "validation.clean") else "validation.clean"
    dev_shards = parquet_shards(parquet_root, split)
    by_spk: dict[int, list[dict]] = collections.defaultdict(list)
    for ds in dev_shards:
        pf = pq.ParquetFile(ds)
        id_col = "utt_id" if "utt_id" in pf.schema_arrow.names else "id"
        dt = pf.read(columns=[id_col, "text", "speaker_id"])
        for u, t, s in zip(
            dt.column(id_col).to_pylist(),
            dt.column("text").to_pylist(),
            dt.column("speaker_id").to_pylist(),
            strict=True,
        ):
            if 20 <= len(t) <= 180:
                by_spk[int(s)].append({"uid": u, "text": t, "speaker_id": int(s)})

    # Round-robin across all speakers (sorted deterministically) so first 50 utts span all ~40 speakers!
    dev_panel: list[dict] = []
    spks = sorted(by_spk.keys())
    pos = {s: 0 for s in spks}
    while len(dev_panel) < 200:
        added = False
        for s in spks:
            idx = pos[s]
            if idx < len(by_spk[s]):
                dev_panel.append(by_spk[s][idx])
                pos[s] = idx + 1
                added = True
                if len(dev_panel) >= 200:
                    break
        if not added:
            break

    with open(os.path.join(out_dir, "dev_panel.json"), "w", encoding="utf-8") as fh:
        json.dump(dev_panel, fh, indent=2)
    with open(os.path.join(out_dir, "adversarial_panel.json"), "w", encoding="utf-8") as fh:
        json.dump(ADVERSARIAL_PROMPTS, fh, indent=2)


def merge_caches(partial_dirs: list[str], out_dir: str, parquet_root: str = DEFAULT_PARQUET) -> None:
    """Losslessly merge multi-host partial caches into a single canonical XSR cache directory."""
    t0 = time.time()
    os.makedirs(out_dir, exist_ok=True)
    mel_sum = np.zeros(LEGACY.n_mels, dtype=np.float64)
    mel_sq = np.zeros(LEGACY.n_mels, dtype=np.float64)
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
    ap.add_argument("--audio-profile", choices=AUDIO_PROFILES, default="v1")
    ap.add_argument("--uid-list", help="One selected training utterance ID per line")
    ap.add_argument("--out", default=os.path.join(XSR_DATA, "cache/libri460_v1"))
    ap.add_argument("--parquet-root", default=DEFAULT_PARQUET)
    ap.add_argument("--mfa", default=DEFAULT_MFA)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--max-seconds", type=float, default=18.0)
    ap.add_argument("--max-shards", type=int, default=0, help=">0 for quick test subset")
    ap.add_argument("--shard-mod", type=int, default=1, help="Multi-host sharding modulus K")
    ap.add_argument("--shard-rem", type=int, default=0, help="Multi-host shard index 0..K-1")
    ap.add_argument("--merge", nargs="+", default=[], help="Merge partial cache dirs into --out")
    ap.add_argument(
        "--preserve-speakers",
        default="",
        help="Optional prior speakers.json whose speaker_id -> idx mapping is preserved verbatim",
    )
    a = ap.parse_args()
    if a.audio_profile == "v2" and (a.merge or a.shard_mod != 1):
        ap.error("native profile cache preparation uses one shared worker pool")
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
        preserve_speakers=a.preserve_speakers,
        profile=AUDIO_PROFILES[a.audio_profile],
        allowed_uids=set(Path(a.uid_list).read_text(encoding="utf-8").splitlines()) if a.uid_list else None,
    )


if __name__ == "__main__":
    main()
