#!/usr/bin/env python3
"""Pack MFA 3.4.5 `.TextGrid` forced phone alignments into exact 10.0 ms (100.0 Hz) `align_48k.json`."""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "python" / "xsr"))

from xsr.g2p import SIL_ID, SP_LONG_ID, SP_SHORT_ID, SYM_TO_ID

_INTERVAL_RE = re.compile(
    r"xmin\s*=\s*([0-9.eE+-]+)\s+xmax\s*=\s*([0-9.eE+-]+)\s+text\s*=\s*\"([^\"]*)\""
)


def parse_phones_tier(tg_path: Path) -> list[tuple[float, float, str]]:
    text = tg_path.read_text(encoding="utf-8", errors="replace")
    idx = text.find('name = "phones"')
    if idx < 0:
        return []
    sub = text[idx:]
    nxt = sub.find("item [", 10)
    if nxt > 0:
        sub = sub[:nxt]
    out = []
    for m in _INTERVAL_RE.finditer(sub):
        t0, t1, lab = float(m.group(1)), float(m.group(2)), m.group(3).strip()
        if t1 > t0:
            out.append((t0, t1, lab))
    return out


def map_phone(lab: str, is_edge: bool, dur_s: float) -> int:
    u = lab.strip().upper()
    if u in ("", "SIL", "SP", "SPN", "SILENCE"):
        if u == "SPN":
            return SYM_TO_ID.get("spn", SIL_ID)
        if is_edge:
            return SIL_ID
        return SP_LONG_ID if dur_s >= 0.25 else SP_SHORT_ID
    if u in SYM_TO_ID:
        return SYM_TO_ID[u]
    # Strip digits or map unstressed fallback
    if u + "0" in SYM_TO_ID:
        return SYM_TO_ID[u + "0"]
    return SYM_TO_ID.get("spn", SIL_ID)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tg-dir", required=True)
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    tgs = sorted(Path(args.tg_dir).rglob("*.TextGrid"))
    print(f"Packing {len(tgs)} TextGrid files at exact 10.0 ms (100.0 Hz)...", flush=True)
    packed: dict[str, dict] = {}
    skipped = 0
    for tg in tgs:
        uid = tg.stem
        ivs = parse_phones_tier(tg)
        if not ivs:
            skipped += 1
            continue
        pids: list[int] = []
        durs: list[int] = []
        cum_frames = 0
        n_iv = len(ivs)
        for i, (t0, t1, lab) in enumerate(ivs):
            end_f = max(cum_frames + 1, int(round(t1 * 100.0)))
            d = end_f - cum_frames
            cum_frames = end_f
            pid = map_phone(lab, is_edge=(i == 0 or i == n_iv - 1), dur_s=(t1 - t0))
            if pids and pids[-1] == pid and pid in (SIL_ID, SP_SHORT_ID, SP_LONG_ID):
                durs[-1] += d
            else:
                pids.append(pid)
                durs.append(d)
        if len(pids) >= 3:
            packed[uid] = {"phone_ids": pids, "durs_100": durs}
        else:
            skipped += 1

    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(packed, f)
    print(f"Packed {len(packed)} alignments (skipped {skipped}) -> {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
