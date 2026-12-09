#!/usr/bin/env python3
"""Build the frozen XSR v6 human reference bank (`refbank_v6.npz` + `.sha256`).

Strictly reads ONLY ``splits_v6.json["splits"]["train"]`` (enforcing fail-closed
``load_and_verify_splits`` + ``assert_train_eval_disjoint`` — ZERO ``locked_test``,
``controller_dev``, or ``model_select`` leakage!).

Computes:
  - Per-feature frozen human median, MAD, IQR, 65-point quantiles, Ledoit-Wolf shrinkage
    covariance & symmetric whitening ``W = Sigma^{-1/2}``, session-grouped split-half noise
    floors ``delta_f``, reliability ``r_f``, and stratified 70/30 active/sentinel partition via
    :class:`xsr.hvo6.ReferenceBankV6`.
  - Frozen 12-track ``physiological_state_tracks`` voiced location/scale
    (``state_track_loc[12]``, ``state_track_scale[12]``) for ``lagged_cross_moments``.
  - Frozen 24-D active manifold summary quantiles, median, MAD, and split-half noise floors
    (``manifold_24d_*``) for Route B ``quantile_w1_deadzone`` & ``CrossFamilyRankGaussSlicedW2Loss``.

Writes ``refbank_v6.npz`` and its ``refbank_v6.npz.sha256`` receipt.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "python" / "xsr"))

from xsr.hvo6 import (  # noqa: E402
    UTTERANCE_FEATURE_SPEC_V6,
    ReferenceBankV6,
    assert_train_eval_disjoint,
    extract_utterance_features_v6,
    load_and_verify_splits,
    load_refbank_v6,
)
from xsr.hvo6.reference_bank import BANK_VERSION, MAD_TO_SIGMA, N_QUANTILES  # noqa: E402


def _stratified_sample_rows(rows: list[dict[str, Any]], max_clips: int, seed: int = 6) -> list[dict[str, Any]]:
    """Deterministically sample up to ``max_clips`` rows stratified across utterance durations."""
    if max_clips <= 0 or len(rows) <= max_clips:
        return sorted(rows, key=lambda r: str(r["uid"]))
    # Sort deterministically by (dur_s, uid) then pick evenly spaced quantiles across duration strata
    ordered = sorted(rows, key=lambda r: (float(r.get("dur_s", r.get("n_frames", 0) * 0.01)), str(r["uid"])))
    n = len(ordered)
    # 8 duration strata; within each stratum deterministically pick proportional count
    n_strata = min(8, max_clips)
    rng = np.random.default_rng(seed)
    selected: list[dict[str, Any]] = []
    for s in range(n_strata):
        lo = (s * n) // n_strata
        hi = ((s + 1) * n) // n_strata
        want = ((s + 1) * max_clips) // n_strata - (s * max_clips) // n_strata
        bucket = ordered[lo:hi]
        if len(bucket) <= want:
            selected.extend(bucket)
        else:
            idx = sorted(rng.choice(len(bucket), size=want, replace=False).tolist())
            selected.extend(bucket[i] for i in idx)
    return sorted(selected, key=lambda r: str(r["uid"]))


def _session_id_for_uid(uid: str, block_size: int = 500) -> str:
    m = re.search(r"(\d+)$", str(uid))
    if not m:
        return f"sess_{hashlib.sha256(str(uid).encode()).hexdigest()[:2]}"
    return f"jenny_block_{int(m.group(1)) // block_size:02d}"


def _extract_one(task: tuple[str, str, int, float]) -> dict[str, Any] | None:
    uid, wav_path, sr_target, max_dur_s = task
    torch.set_num_threads(1)
    try:
        wav, sr = sf.read(wav_path, dtype="float32", always_2d=False)
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        if sr != sr_target or wav.size < int(0.4 * sr_target):
            return None
        dur_s = float(wav.size) / float(sr_target)
        # Cap individual clip analysis window to max_dur_s for bounded RAM & fast extraction
        max_samp = int(max_dur_s * sr_target)
        if wav.size > max_samp:
            off = (wav.size - max_samp) // 2
            wav = wav[off : off + max_samp]
        feats, state = extract_utterance_features_v6(wav, sr=sr_target, return_state=True)
        # Keep up to 128 voiced frames per clip for corpus-level 12-track loc/scale estimation
        st = state["state_tracks"]  # [12, N]
        vm = state["valid_mask"] > 0.5
        voiced_frames = st[:, vm]
        if voiced_frames.shape[1] > 128:
            sel = np.linspace(0, voiced_frames.shape[1] - 1, 128).round().astype(np.int64)
            voiced_frames = voiced_frames[:, sel]
        return {
            "uid": uid,
            "session_id": _session_id_for_uid(uid),
            "dur_s": dur_s,
            "feats": feats,
            "manifold_24d": state["manifold_24d"],
            "voiced_frames": voiced_frames.astype(np.float32),
        }
    except Exception:
        return None


def build_refbank_v6(
    *,
    manifest_train: str | Path,
    cache_dir: str | Path,
    splits_json: str | Path,
    out_npz: str | Path,
    splits_sha256: str | None = None,
    max_clips: int = 512,
    max_dur_s: float = 10.0,
    workers: int = 4,
    sr: int = 48_000,
    seed: int = 6,
) -> tuple[ReferenceBankV6, str]:
    """Build and save ``refbank_v6.npz`` + ``.sha256`` strictly from ``splits_v6.json['splits']['train']``."""
    t0 = time.time()
    splits_payload = load_and_verify_splits(splits_json, expected_sha256=splits_sha256 or None)
    train_allowed = set(splits_payload["splits"]["train"])

    cache_path = Path(cache_dir)
    all_rows: list[dict[str, Any]] = []
    with open(manifest_train, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if r["uid"] in train_allowed:
                all_rows.append(r)

    if not all_rows:
        raise RuntimeError(f"No train rows matched splits_v6.json in {manifest_train}")

    selected = _stratified_sample_rows(all_rows, max_clips=max_clips, seed=seed)
    # Fail-closed leakage assertion: ZERO controller_dev / model_select / locked_test / text-dup UIDs!
    assert_train_eval_disjoint([r["uid"] for r in selected], splits_payload, label="refbank_v6_selected")

    tasks: list[tuple[str, str, int, float]] = []
    for r in selected:
        wp = cache_path / "wav48" / r.get("split", "train") / f"{r['uid']}.flac"
        if not wp.is_file():
            alt = Path(str(r.get("wav_path", "")))
            if alt.is_file():
                wp = alt
            else:
                continue
        tasks.append((str(r["uid"]), str(wp), int(sr), float(max_dur_s)))

    n_workers = max(1, min(int(workers), 4))
    print(
        f"[refbank_v6] Extracting {len(tasks)} stratified train clips (workers={n_workers}, "
        f"splits_sha256={splits_payload['manifest_sha256'][:16]}...)...",
        flush=True,
    )

    results: list[dict[str, Any]] = []
    if n_workers == 1:
        for t in tasks:
            res = _extract_one(t)
            if res is not None:
                results.append(res)
    else:
        with concurrent.futures.ProcessPoolExecutor(max_workers=n_workers) as ex:
            for res in ex.map(_extract_one, tasks, chunksize=8):
                if res is not None:
                    results.append(res)

    if len(results) < 8:
        raise RuntimeError(f"Too few valid train clips extracted for refbank_v6: {len(results)}")

    # Deterministic UID order after parallel map
    results.sort(key=lambda d: d["uid"])
    used_uids = [d["uid"] for d in results]
    assert_train_eval_disjoint(used_uids, splits_payload, label="refbank_v6_extracted")

    feature_ids = [fid for fid, _ in UTTERANCE_FEATURE_SPEC_V6]
    families = [fam for _, fam in UTTERANCE_FEATURE_SPEC_V6]
    X = np.array([[d["feats"][fid] for fid in feature_ids] for d in results], dtype=np.float64)
    session_ids = [d["session_id"] for d in results]
    durations_s = [d["dur_s"] for d in results]

    if not np.all(np.isfinite(X)):
        raise ValueError("Non-finite feature value encountered while building refbank_v6")

    uids_sha = hashlib.sha256("\n".join(used_uids).encode("utf-8")).hexdigest()
    bank = ReferenceBankV6.fit(
        X,
        feature_ids,
        families,
        session_ids=session_ids,
        durations_s=durations_s,
        sentinel_fraction=0.30,
        seed=seed,
        metadata={
            "splits_manifest_sha256": splits_payload["manifest_sha256"],
            "train_uids_sha256": uids_sha,
            "n_train_clips_used": len(used_uids),
            "sr": int(sr),
        },
    )

    # Frozen 12-track physiological_state_tracks location & scale across corpus voiced frames
    vf_list = [d["voiced_frames"] for d in results if d["voiced_frames"].shape[1] > 0]
    if vf_list:
        vf_all = np.concatenate(vf_list, axis=1).astype(np.float64)  # [12, M_total]
        state_loc = np.median(vf_all, axis=1)
        state_mad = MAD_TO_SIGMA * np.median(np.abs(vf_all - state_loc[:, None]), axis=1)
        q25_s, q75_s = np.percentile(vf_all, [25, 75], axis=1)
        state_iqr = q75_s - q25_s
        state_scale = np.where(state_mad > 1e-6, state_mad, np.where(state_iqr > 1e-6, state_iqr / 1.349, 1.0))
    else:
        state_loc = np.zeros(12, dtype=np.float64)
        state_scale = np.ones(12, dtype=np.float64)

    # Frozen 24D active manifold summary statistics (quantiles, median, MAD, split-half noise floor)
    M24 = np.stack([d["manifold_24d"] for d in results], axis=0).astype(np.float64)  # [N, 24]
    m24_bank = ReferenceBankV6.fit(
        M24,
        [f"m24_{i:02d}" for i in range(24)],
        ["F5"] * 24,
        session_ids=session_ids,
        durations_s=durations_s,
        sentinel_fraction=0.0,
        seed=seed,
    )
    m24_scale = np.where(
        m24_bank.mad > 1e-6,
        m24_bank.mad,
        np.where(m24_bank.iqr > 1e-6, m24_bank.iqr / 1.349, 1.0),
    )

    out_path = Path(out_npz)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    meta_payload = {
        "schema": "xsr.refbank/v6",
        "version": BANK_VERSION,
        "feature_ids": bank.feature_ids,
        "families": bank.families,
        "partition": bank.partition,
        "shrinkage": float(bank.shrinkage),
        "n_samples": int(bank.n_samples),
        "n_sessions": int(bank.n_sessions),
        "n_quantiles": int(N_QUANTILES),
        "metadata": bank.metadata,
    }
    tmp_npz = out_path.with_suffix(".tmp.npz")
    np.savez(
        str(tmp_npz),
        median=np.ascontiguousarray(bank.median, dtype=np.float64),
        mad=np.ascontiguousarray(bank.mad, dtype=np.float64),
        iqr=np.ascontiguousarray(bank.iqr, dtype=np.float64),
        quantiles=np.ascontiguousarray(bank.quantiles, dtype=np.float64),
        covariance=np.ascontiguousarray(bank.covariance, dtype=np.float64),
        whitening=np.ascontiguousarray(bank.whitening, dtype=np.float64),
        noise_floor=np.ascontiguousarray(bank.noise_floor, dtype=np.float64),
        split_half_reliability=np.ascontiguousarray(bank.split_half_reliability, dtype=np.float64),
        vif=np.ascontiguousarray(bank.vif, dtype=np.float64),
        channel_invariance=np.ascontiguousarray(bank.channel_invariance, dtype=np.float64),
        reliability=np.ascontiguousarray(bank.reliability, dtype=np.float64),
        state_track_loc=np.ascontiguousarray(state_loc, dtype=np.float64),
        state_track_scale=np.ascontiguousarray(state_scale, dtype=np.float64),
        manifold_24d_median=np.ascontiguousarray(m24_bank.median, dtype=np.float64),
        manifold_24d_mad=np.ascontiguousarray(m24_scale, dtype=np.float64),
        manifold_24d_quantiles=np.ascontiguousarray(m24_bank.quantiles, dtype=np.float64),
        manifold_24d_noise_floor=np.ascontiguousarray(m24_bank.noise_floor, dtype=np.float64),
        meta_json=np.array(json.dumps(meta_payload, sort_keys=True)),
    )
    os.replace(tmp_npz, out_path)
    sha = hashlib.sha256(out_path.read_bytes()).hexdigest()
    sha_path = Path(str(out_path) + ".sha256")
    sha_path.write_text(f"{sha}  {out_path.name}\n", encoding="utf-8")

    # Verify roundtrip load immediately (fail-closed)
    reloaded = load_refbank_v6(out_path)
    assert len(reloaded.feature_ids) == len(feature_ids)
    assert reloaded.state_track_loc.shape == (12,) and reloaded.state_track_scale.shape == (12,)

    fam_summary = {
        f: {
            "active": len(reloaded.active_feature_ids(f)),
            "sentinel": len(reloaded.sentinel_feature_ids(f)),
            "rel": round(reloaded.family_reliability(f), 3),
            "nf": round(reloaded.family_noise_floor(f), 3),
        }
        for f in sorted(set(families))
    }
    print(
        f"[refbank_v6] Saved {out_path} ({len(used_uids)} train clips, {bank.n_sessions} sessions, "
        f"{len(feature_ids)} features, shrink={bank.shrinkage:.3f}) in {time.time() - t0:.1f}s\n"
        f"[refbank_v6] SHA-256: {sha}\n"
        f"[refbank_v6] Families: {json.dumps(fam_summary)}",
        flush=True,
    )
    return reloaded, sha


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest-train", default="/mnt/xbabe3-external/xsr/v6_studio/cache_jenny_48k/manifest_train.jsonl")
    ap.add_argument("--cache-dir", default="/mnt/xbabe3-external/xsr/v6_studio/cache_jenny_48k")
    ap.add_argument("--splits-json", default="/mnt/xbabe3-external/xsr/v6_studio/refbank/splits_v6.json")
    ap.add_argument("--splits-sha256", default="")
    ap.add_argument("--out", default="/mnt/xbabe3-external/xsr/v6_studio/refbank/refbank_v6.npz")
    ap.add_argument("--max-clips", type=int, default=512)
    ap.add_argument("--max-dur-s", type=float, default=10.0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--sr", type=int, default=48_000)
    ap.add_argument("--seed", type=int, default=6)
    args = ap.parse_args()

    build_refbank_v6(
        manifest_train=args.manifest_train,
        cache_dir=args.cache_dir,
        splits_json=args.splits_json,
        out_npz=args.out,
        splits_sha256=args.splits_sha256 or None,
        max_clips=args.max_clips,
        max_dur_s=args.max_dur_s,
        workers=args.workers,
        sr=args.sr,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
