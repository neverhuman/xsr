#!/usr/bin/env python3
"""Pack MFA 3.4.5 TextGrids into XSR v4.0.0 96-Token TextPlan + Real Jenny Breath/Room-Tone Bank
+ Per-Clause 9-Dim ClausePlan Targets.

Key v4 breakthroughs over v3 packing:
  1. Unified V4_VOCAB_SIZE = 96 tokens (<quote_open>, <quote_close>, <b_colon>, <list_item>,
     <breath>, <breath_soft>, plus all v3 tokens 0..88 preserved identically!).
  2. Extracts `jenny_breath_bank.npz` directly from Jenny's REAL 48 kHz studio recordings:
     - Up to 1,500 real studio inhalation breaths (48 kHz PCM + 128-mel + prosody + ap_4band)
     - Up to 1,500 real studio quiet room-tone spans (48 kHz PCM + 128-mel + prosody + ap_4band)
     Eliminating v3's synthetic tiled 3rd-percentile pause blocks in Stage 2 AND Stage 3!
  3. Extracts per-clause 9-dim ClausePlan targets for `ClausePlanFlow` hierarchical prosody:
     [f0_mean_z, f0_range_st, f0_start_z, f0_end_z, final_slope_st_s, rate_z, energy_mean_z,
      log_pause_after, breath_after_flag]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "python" / "xsr"))

from xsr.g2p import (
    B_COLON_ID,
    B_COMMA_ID,
    B_ELLIPSIS_ID,
    B_PARAGRAPH_ID,
    B_SEMI_ID,
    BREATH_ID,
    BREATH_SOFT_ID,
    EXCLAMATION_ID,
    LIST_ITEM_ID,
    PT_CONT_ID,
    PT_DECL_ID,
    PT_EXCL_ID,
    PT_WH_Q_ID,
    PT_YN_Q_ID,
    QUESTION_ID,
    QUOTE_CLOSE_ID,
    QUOTE_OPEN_ID,
    SIL_ID,
    SP_LONG_ID,
    SYM_TO_ID,
    classify_clause_phrase_type,
    normalize_text_tokens,
)

_INTERVAL_RE = re.compile(
    r"xmin\s*=\s*([0-9.eE+-]+)\s+xmax\s*=\s*([0-9.eE+-]+)\s+text\s*=\s*\"([^\"]*)\""
)
_V4_PUNCT = {
    ",": B_COMMA_ID,
    ";": B_SEMI_ID,
    ":": B_COLON_ID,
    "...": B_ELLIPSIS_ID,
    "\n\n": B_PARAGRAPH_ID,
    ".": SP_LONG_ID,
    "?": QUESTION_ID,
    "!": EXCLAMATION_ID,
}


def parse_tier(tg_text: str, tier_name: str) -> list[tuple[float, float, str]]:
    idx = tg_text.find(f'name = "{tier_name}"')
    if idx < 0:
        return []
    sub = tg_text[idx:]
    nxt = sub.find("item [", 10)
    if nxt > 0:
        sub = sub[:nxt]
    out = []
    for m in _INTERVAL_RE.finditer(sub):
        t0, t1, lab = float(m.group(1)), float(m.group(2)), m.group(3).strip()
        if t1 > t0:
            out.append((t0, t1, lab))
    return out


def map_phone_sym(lab: str) -> int | None:
    u = lab.strip().upper()
    if u in ("", "SIL", "SP", "SILENCE"):
        return None
    if u == "SPN":
        return SYM_TO_ID.get("spn", SIL_ID)
    if u in SYM_TO_ID:
        return SYM_TO_ID[u]
    if u + "0" in SYM_TO_ID:
        return SYM_TO_ID[u + "0"]
    return SYM_TO_ID.get("spn", SIL_ID)


def extract_v4_structure(text: str):
    """Extract punctuation, quote markers, list-item markers, and clause spans."""
    toks = normalize_text_tokens(text, punctuation_prosody=True, v4_mode=True)
    punct_after: dict[int, int] = {}
    quote_before: set[int] = set()
    quote_after: set[int] = set()
    clauses: list[tuple[int, int, str | None]] = []
    words: list[str] = []
    c_start = 0

    for idx, tok in enumerate(toks):
        if tok == "<quote_open>":
            quote_before.add(len(words))
        elif tok == "<quote_close>":
            if words:
                quote_after.add(len(words) - 1)
        elif tok in _V4_PUNCT:
            if words:
                is_list = (
                    tok == ","
                    and (len(words) - c_start) <= 3
                    and idx + 2 < len(toks)
                    and (
                        (idx + 2 < len(toks) and toks[idx + 2] == ",")
                        or (idx + 3 < len(toks) and toks[idx + 3] == ",")
                        or (idx + 1 < len(toks) and toks[idx + 1] in ("AND", "OR"))
                    )
                )
                punct_after.setdefault(len(words) - 1, LIST_ITEM_ID if is_list else _V4_PUNCT[tok])
                clauses.append((c_start, len(words), tok))
                c_start = len(words)
        else:
            if tok == "A_M":
                words.extend(["A", "M"])
            elif tok == "P_M":
                words.extend(["P", "M"])
            elif tok.startswith("LET_") and len(tok) == 5:
                words.append(tok[4])
            else:
                words.append(tok)
    if c_start < len(words):
        clauses.append((c_start, len(words), None))
    return punct_after, quote_before, quote_after, clauses, words


def classify_pause_acoustics(mel_128: np.ndarray, f0: int, f1: int) -> str:
    """Classify an internal studio pause [f0, f1) as 'breath', 'breath_soft', or 'room_tone'."""
    dur_f = f1 - f0
    if dur_f < 16 or dur_f > 75 or f1 > len(mel_128):
        return "other"
    seg = mel_128[f0 + 2 : f1 - 2]
    if len(seg) < 8:
        return "other"
    hf_peak = float(np.percentile(seg[:, 35:85].mean(axis=1), 85))
    hf_floor = float(np.percentile(mel_128[:, 35:85].mean(axis=1), 10))
    elev = hf_peak - hf_floor
    if elev > 1.55 and dur_f >= 22:
        return "breath"
    if elev > 1.10 and dur_f >= 18:
        return "breath_soft"
    if elev <= 0.65 and 18 <= dur_f <= 70:
        return "room_tone"
    return "other"


def compute_clause_plans(
    pids: list[int],
    durs: list[int],
    f0_hz: np.ndarray,
    vuv: np.ndarray,
    log_e_z: np.ndarray,
    lf0_mean: float,
    lf0_std: float,
) -> list[list[float]]:
    """Compute 9-dim ClausePlan vector per token (broadcast across each clause's tokens)."""
    pt_set = {PT_DECL_ID, PT_YN_Q_ID, PT_WH_Q_ID, PT_EXCL_ID, PT_CONT_ID}
    pause_set = {SIL_ID, SP_LONG_ID, B_COMMA_ID, B_SEMI_ID, B_COLON_ID, B_ELLIPSIS_ID, B_PARAGRAPH_ID, QUESTION_ID, EXCLAMATION_ID, LIST_ITEM_ID, BREATH_ID, BREATH_SOFT_ID}
    n_tok = len(pids)
    # Build frame ranges per token
    t_starts = []
    t_ends = []
    cur = 0
    for d in durs:
        t_starts.append(cur)
        cur += d
        t_ends.append(cur)

    # Identify clause spans by <pt_*> prefixes
    clause_starts = [i for i, p in enumerate(pids) if p in pt_set]
    if not clause_starts:
        clause_starts = [0]
    clause_bounds = [(clause_starts[k], clause_starts[k + 1] if k + 1 < len(clause_starts) else n_tok) for k in range(len(clause_starts))]

    plans = [[0.0] * 9 for _ in range(n_tok)]
    for cs, ce in clause_bounds:
        # Speech frames inside clause (excluding trailing pause)
        speech_toks = [i for i in range(cs, ce) if pids[i] not in pause_set and pids[i] not in pt_set and pids[i] not in (QUOTE_OPEN_ID, QUOTE_CLOSE_ID)]
        pause_after = sum(durs[i] for i in range(cs, ce) if pids[i] in pause_set and (not speech_toks or i > speech_toks[-1]))
        has_breath = 1.0 if any(pids[i] in (BREATH_ID, BREATH_SOFT_ID) for i in range(cs, ce)) else 0.0
        if not speech_toks:
            vec = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, round(math.log1p(pause_after) / 4.0, 4), has_breath]
        else:
            f_lo = t_starts[speech_toks[0]]
            f_hi = min(len(f0_hz), t_ends[speech_toks[-1]])
            sf0 = f0_hz[f_lo:f_hi]
            sv = vuv[f_lo:f_hi]
            se = log_e_z[f_lo:f_hi]
            vm = (sv > 0.5) & (sf0 >= 65.0) & (sf0 <= 600.0)
            if np.sum(vm) >= 3:
                lf0 = np.log(sf0[vm])
                lz = (lf0 - lf0_mean) / max(lf0_std, 0.05)
                st = 12.0 * np.log2(sf0[vm] / 183.0)
                f0_mean_z = float(np.mean(lz))
                f0_range_st = float(np.percentile(st, 90) - np.percentile(st, 10))
                n_edge = max(1, len(lz) // 5)
                f0_start_z = float(np.mean(lz[:n_edge]))
                f0_end_z = float(np.mean(lz[-n_edge:]))
                # Final 300 ms slope (st/s)
                tail_st = st[-min(len(st), 30):]
                if len(tail_st) >= 3:
                    tx = np.arange(len(tail_st), dtype=np.float64) * 0.010
                    tx = tx - tx.mean()
                    final_slope = float(np.clip(np.dot(tx, tail_st - tail_st.mean()) / (np.dot(tx, tx) + 1e-6), -30.0, 30.0))
                else:
                    final_slope = 0.0
            else:
                f0_mean_z = f0_range_st = f0_start_z = f0_end_z = final_slope = 0.0
            dur_speech = max(f_hi - f_lo, 1)
            phones_per_sec = len(speech_toks) / (dur_speech * 0.010)
            rate_z = float(np.clip((phones_per_sec - 13.5) / 3.5, -3.0, 3.0))
            e_mean = float(np.mean(se)) if len(se) else 0.0
            vec = [
                round(f0_mean_z, 4),
                round(f0_range_st / 5.0, 4),
                round(f0_start_z, 4),
                round(f0_end_z, 4),
                round(final_slope / 10.0, 4),
                round(rate_z, 4),
                round(e_mean, 4),
                round(math.log1p(pause_after) / 4.0, 4),
                has_breath,
            ]
        for i in range(cs, ce):
            plans[i] = vec
    return plans


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--tg-dir", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--out-breath-bank", required=True)
    ap.add_argument("--max-bank-per-kind", type=int, default=1200)
    args = ap.parse_args()

    cache_dir = Path(args.cache_dir)
    tg_dir = Path(args.tg_dir)
    cmvn = json.loads((cache_dir / "cmvn_48k.json").read_text(encoding="utf-8"))
    wh = cmvn.get("prosody_whitening", {})
    lf0_mean = float(wh.get("log_f0_mean", 5.1924))
    lf0_std = float(wh.get("log_f0_std", 0.2252))

    all_rows: list[dict] = []
    for split in ("train", "dev", "test"):
        mp = cache_dir / f"manifest_{split}.jsonl"
        if mp.exists():
            with open(mp, encoding="utf-8") as fh:
                for line in fh:
                    all_rows.append(json.loads(line))

    aligned: dict[str, dict] = {}
    breath_clips: list[dict] = []
    room_clips: list[dict] = []
    stats = {"ok": 0, "miss": 0, "breaths_tagged": 0, "yn_q": 0, "quotes": 0, "list_items": 0}

    for row in all_rows:
        uid = row["uid"]
        tg_path = tg_dir / f"{uid}.TextGrid"
        if not tg_path.exists():
            stats["miss"] += 1
            continue
        tg_text = tg_path.read_text(encoding="utf-8", errors="replace")
        phone_ivs = parse_tier(tg_text, "phones")
        word_ivs = parse_tier(tg_text, "words")
        if not phone_ivs:
            stats["miss"] += 1
            continue

        n_frames = int(row["n_frames"])
        punct_after, quote_before, quote_after, clauses, norm_words = extract_v4_structure(
            row.get("text") or row.get("text_norm") or ""
        )
        spoken_words = [(t0, t1) for t0, t1, w in word_ivs if w.strip() != ""]
        word_start_pt: dict[int, int] = {}
        for ws, we, ep in clauses:
            word_start_pt[ws] = classify_clause_phrase_type(norm_words[ws:we], ep)

        z = np.load(row["feat_path"])
        mel = z["mel"].astype(np.float32)
        f0_hz = z["f0_hz"].astype(np.float32)
        log_f0_hz = z["log_f0_hz"].astype(np.float32)
        vuv = z["vuv"].astype(np.float32)
        log_e_raw = z["log_e_raw"].astype(np.float32)
        log_e_z = z["log_e_z"].astype(np.float32)
        ap_4band = z["ap_4band"].astype(np.float32)
        cycle_pert = z["cycle_pert"].astype(np.float32)
        wav48 = None  # Lazy load only when harvesting a real breath/room-tone clip!

        pids: list[int] = []
        durs: list[int] = []
        cursor = 0
        prev_widx = -1
        emitted_pt: set[int] = set()
        emitted_qo: set[int] = set()
        emitted_qc: set[int] = set()

        def _find_word_idx(tc: float) -> int:
            for wi, (wt0, wt1) in enumerate(spoken_words):
                if wt0 - 1e-4 <= tc <= wt1 + 1e-4:
                    return wi
            return -1

        def _maybe_harvest(kind: str, f0_i: int, f1_i: int) -> None:
            nonlocal wav48
            if row["split"] != "train":
                return
            target_list = breath_clips if kind == "breath" else room_clips
            if len(target_list) >= args.max_bank_per_kind:
                return
            df = f1_i - f0_i
            if df < 20 or df > 64 or f1_i > len(mel):
                return
            # Align to exact 4-frame pack multiple for clean stitching
            df4 = (df // 4) * 4
            if df4 < 16:
                return
            f1_a = f0_i + df4
            if wav48 is None:
                wav48, _ = sf.read(row["wav_path"], dtype="float32")
            s0 = f0_i * 480
            s1 = (f1_a - 1) * 480 + 1920
            if s1 > len(wav48):
                return
            target_list.append({
                "wav": wav48[s0:s1].astype(np.float16),
                "mel": mel[f0_i:f1_a].astype(np.float16),
                "f0_hz": f0_hz[f0_i:f1_a].astype(np.float32),
                "log_f0_hz": log_f0_hz[f0_i:f1_a].astype(np.float32),
                "vuv": vuv[f0_i:f1_a].astype(np.float16),
                "log_e_raw": log_e_raw[f0_i:f1_a].astype(np.float16),
                "log_e_z": log_e_z[f0_i:f1_a].astype(np.float16),
                "ap_4band": ap_4band[f0_i:f1_a].astype(np.float16),
                "cycle_pert": cycle_pert[f0_i:f1_a].astype(np.float16),
                "n_frames": df4,
            })

        n_iv = len(phone_ivs)
        for i, (t0, t1, lab) in enumerate(phone_ivs):
            # Align MFA seconds to exact centered 100 Hz frame grid (frame k centered at k*0.010 + 0.020s)
            end_f = min(n_frames, max(cursor + 1, int(round((t1 - 0.020) * 100.0))))
            if i == n_iv - 1:
                end_f = n_frames
            d = end_f - cursor
            if d <= 0:
                continue
            p_id = map_phone_sym(lab)
            tc = 0.5 * (t0 + t1)

            if p_id is None:
                is_edge = (i == 0 or i == n_iv - 1)
                if is_edge:
                    if i == n_iv - 1 and prev_widx in punct_after:
                        pids.append(punct_after[prev_widx])
                        durs.append(d)
                    else:
                        pids.append(SIL_ID)
                        durs.append(d)
                else:
                    ac = classify_pause_acoustics(mel, cursor, end_f)
                    if ac == "breath":
                        _maybe_harvest("breath", cursor, end_f)
                    elif ac == "room_tone":
                        _maybe_harvest("room_tone", cursor, end_f)

                    if prev_widx in punct_after:
                        tok_p = punct_after[prev_widx]
                        if ac in ("breath", "breath_soft") and d >= 24:
                            b_d = max(12, d // 2)
                            bt = BREATH_ID if ac == "breath" else BREATH_SOFT_ID
                            pids.extend([tok_p, bt])
                            durs.extend([d - b_d, b_d])
                            stats["breaths_tagged"] += 1
                        else:
                            pids.append(tok_p)
                            durs.append(d)
                    elif ac in ("breath", "breath_soft"):
                        pids.append(BREATH_ID if ac == "breath" else BREATH_SOFT_ID)
                        durs.append(d)
                        stats["breaths_tagged"] += 1
                    else:
                        pids.append(SP_LONG_ID if d >= 22 else B_COMMA_ID)
                        durs.append(d)
            else:
                widx = _find_word_idx(tc)
                if widx != prev_widx and prev_widx >= 0:
                    if prev_widx in quote_after and prev_widx not in emitted_qc:
                        pids.append(QUOTE_CLOSE_ID)
                        durs.append(0)
                        emitted_qc.add(prev_widx)
                        stats["quotes"] += 1
                    if prev_widx in punct_after:
                        last_tok = pids[-1] if pids else -1
                        tok_p = punct_after[prev_widx]
                        if last_tok not in (tok_p, BREATH_ID, BREATH_SOFT_ID):
                            pids.append(tok_p)
                            durs.append(0)
                if widx >= 0 and widx in quote_before and widx not in emitted_qo:
                    pids.append(QUOTE_OPEN_ID)
                    durs.append(0)
                    emitted_qo.add(widx)
                    stats["quotes"] += 1
                if widx >= 0 and widx in word_start_pt and widx not in emitted_pt:
                    pt = word_start_pt[widx]
                    pids.append(pt)
                    durs.append(0)
                    emitted_pt.add(widx)
                    if pt == PT_YN_Q_ID:
                        stats["yn_q"] += 1
                pids.append(p_id)
                durs.append(d)
                if widx >= 0:
                    prev_widx = widx
            cursor = end_f

        if prev_widx in quote_after and prev_widx not in emitted_qc:
            pids.append(QUOTE_CLOSE_ID)
            durs.append(0)
        if prev_widx in punct_after:
            tok_p = punct_after[prev_widx]
            if not pids or pids[-1] != tok_p:
                pids.append(tok_p)
                durs.append(0)

        diff = n_frames - sum(durs)
        zero_meta = {PT_DECL_ID, PT_YN_Q_ID, PT_WH_Q_ID, PT_EXCL_ID, PT_CONT_ID, QUOTE_OPEN_ID, QUOTE_CLOSE_ID}
        if diff != 0 and durs:
            for k in range(len(durs) - 1, -1, -1):
                if pids[k] not in zero_meta and durs[k] + diff >= 0:
                    durs[k] += diff
                    break
        if sum(durs) != n_frames or len(pids) < 4:
            stats["miss"] += 1
            continue

        if LIST_ITEM_ID in pids:
            stats["list_items"] += 1
        le_m = float(wh.get("log_e_mean", -2.9378))
        le_s = max(float(wh.get("log_e_std", 1.6344)), 0.25)
        le_z_exact = (log_e_raw - le_m) / le_s
        plans = compute_clause_plans(pids, durs, f0_hz, vuv, le_z_exact, lf0_mean, lf0_std)
        aligned[uid] = {"phone_ids": pids, "durs_100": durs, "clause_plans": plans}
        stats["ok"] += 1

    Path(args.out_json).write_text(json.dumps(aligned), encoding="utf-8")
    print(f"Packed {stats['ok']} v4 utterances (miss={stats['miss']}, breaths={stats['breaths_tagged']}, yn_q={stats['yn_q']}, quotes={stats['quotes']}, lists={stats['list_items']}) -> {args.out_json}", flush=True)

    # Save real Jenny Breath & Room-Tone Bank as compact NPZ
    bank_dict: dict[str, np.ndarray] = {
        "n_breaths": np.array([len(breath_clips)], dtype=np.int32),
        "n_rooms": np.array([len(room_clips)], dtype=np.int32),
    }
    for prefix, clips in (("b", breath_clips), ("r", room_clips)):
        for ci, c in enumerate(clips):
            for k, v in c.items():
                if k != "n_frames":
                    bank_dict[f"{prefix}_{ci}_{k}"] = v
    np.savez(args.out_breath_bank, **bank_dict)
    print(f"Saved Real Jenny Breath & Room-Tone Bank ({len(breath_clips)} breaths, {len(room_clips)} room-tones) -> {args.out_breath_bank}", flush=True)


if __name__ == "__main__":
    main()
