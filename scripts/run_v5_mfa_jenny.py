#!/usr/bin/env python3
"""Prepare Jenny 48 kHz MFA corpus symlinks + .lab transcripts, run MFA 3.4.5 align, and pack v5 alignments & breath bank."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "python" / "xsr"))

from xsr.g2p import normalize_text_tokens


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--work-dir", required=True, help="Fast NVMe working directory (mfa_corpus, mfa_tg, mfa_tmp)")
    ap.add_argument("--mfa-bin", required=True, help="Path to mfa binary")
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--out-breath-bank", required=True)
    ap.add_argument("--jobs", type=int, default=16)
    args = ap.parse_args()

    cache_dir = Path(args.cache_dir)
    work_dir = Path(args.work_dir)
    corpus_dir = work_dir / "mfa_corpus" / "jenny"
    tg_root = work_dir / "mfa_tg"
    mfa_tmp = work_dir / "mfa_tmp"
    corpus_dir.mkdir(parents=True, exist_ok=True)
    tg_root.mkdir(parents=True, exist_ok=True)
    mfa_tmp.mkdir(parents=True, exist_ok=True)

    n_linked = 0
    for split in ("train", "dev", "test"):
        mp = cache_dir / f"manifest_{split}.jsonl"
        if not mp.exists():
            continue
        with open(mp, encoding="utf-8") as fh:
            for line in fh:
                r = json.loads(line)
                uid = r["uid"]
                src_wav = cache_dir / "wav48" / r["split"] / f"{uid}.flac"
                if not src_wav.exists():
                    continue
                dst_wav = corpus_dir / f"{uid}.flac"
                if not dst_wav.exists():
                    os.symlink(str(src_wav), str(dst_wav))
                raw_txt = r.get("text") or r.get("text_norm") or ""
                toks = [t for t in normalize_text_tokens(raw_txt) if any(c.isalnum() for c in t)]
                (corpus_dir / f"{uid}.lab").write_text(" ".join(toks) + "\n", encoding="utf-8")
                n_linked += 1
    print(f"[MFA-v5] Prepared {n_linked} Jenny FLAC+.lab pairs in {corpus_dir}", flush=True)

    env = dict(os.environ)
    env["PATH"] = str(Path(args.mfa_bin).resolve().parent) + os.pathsep + env.get("PATH", "")
    env["MFA_ROOT_DIR"] = str(mfa_tmp)
    # Symlink cached pretrained models from ~/Documents/MFA/pretrained_models into MFA_ROOT_DIR so zero redownload
    home_pm = Path.home() / "Documents" / "MFA" / "pretrained_models"
    dst_pm = mfa_tmp / "pretrained_models"
    if home_pm.exists() and not dst_pm.exists():
        os.symlink(str(home_pm), str(dst_pm))

    cmd_align = [
        args.mfa_bin,
        "align",
        str(work_dir / "mfa_corpus"),
        "english_us_arpa",
        "english_us_arpa",
        str(tg_root),
        "--clean",
        "--single_speaker",
        "--overwrite",
        "--no_use_postgres",
        "--num_jobs",
        str(args.jobs),
    ]
    print(f"[MFA-v5] Running: {' '.join(cmd_align)}", flush=True)
    subprocess.run(cmd_align, env=env, check=True)

    tg_dir = tg_root / "jenny" if (tg_root / "jenny").is_dir() else tg_root
    cmd_pack = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "pack_v4_mfa_paragraphs.py"),
        "--cache-dir",
        str(cache_dir),
        "--tg-dir",
        str(tg_dir),
        "--out-json",
        args.out_json,
        "--out-breath-bank",
        args.out_breath_bank,
    ]
    print(f"[MFA-v5] Packing TextGrids & Real Jenny Breath Bank: {' '.join(cmd_pack)}", flush=True)
    subprocess.run(cmd_pack, env={**env, "PYTHONPATH": str(REPO_ROOT / "python" / "xsr")}, check=True)
    print("[MFA-v5] ALL DONE!", flush=True)


if __name__ == "__main__":
    main()
