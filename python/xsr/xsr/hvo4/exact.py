"""Exact (NumPy) prosody and timing descriptors from 100 Hz tracks plus the token alignment.

These are the definitions; `hvo4.descriptors` (differentiable) must agree with them and the
reference bank is built with them. Every descriptor is returned as `key -> list of values`,
one value per clause, pause or utterance, with keys of the form `name` or `name@context`.
Both the bare and the context key are emitted so `dhnd.resolve_key` can fall back.

Contexts:
  clause descriptors   @decl @ynq @whq @excl @cont   (phrase-type token that opens the clause)
  pause descriptors    @comma @semi @colon @ellipsis @sentence @paragraph @short
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np

FRAME_HZ = 100.0

# token ids (xsr.g2p); fixed by the bundle format
SIL, SP_SHORT, SP_LONG = 1, 2, 3
PAUSE_CONTEXT = {2: "short", 3: "sentence", 76: "sentence", 77: "sentence", 78: "comma", 79: "semi",
                 80: "ellipsis", 81: "paragraph", 91: "colon"}
PHRASE_CONTEXT = {83: "decl", 84: "ynq", 85: "whq", 86: "excl", 87: "cont", 88: "unk"}
BREATH_IDS = (82, 95)
PHONE_LO, PHONE_HI = 6, 75          # ARPAbet phones with stress variants

MIN_VOICED = 20                     # frames of voiced speech a clause needs for F0 descriptors
EDGE = 15                           # frames used for clause-initial and clause-final levels
TERMINAL = 25                       # frames used for the terminal slope


def _slope(y: np.ndarray, t: np.ndarray) -> float:
    t = t - t.mean()
    den = float(np.sum(t * t))
    return float(np.sum(t * (y - y.mean())) / den) if den > 0 else 0.0


def split_clauses(phone_ids: list[int], durs: list[int]) -> tuple[list[dict], list[dict]]:
    """Returns (clauses, pauses). A clause is a run of phones between pause tokens of non-zero
    length (or any punctuation boundary); frames are [start, end)."""
    clauses: list[dict] = []
    pauses: list[dict] = []
    t = 0
    cur: dict | None = None
    phrase = "unk"
    n = len(phone_ids)
    for i, (pid, d) in enumerate(zip(phone_ids, durs)):
        if pid in PHRASE_CONTEXT:
            phrase = PHRASE_CONTEXT[pid]
        elif PHONE_LO <= pid <= PHONE_HI:
            if cur is None:
                cur = {"start": t, "end": t, "phrase": phrase, "n_phones": 0, "phone_durs": [], "phone_idx": []}
            cur["end"] = t + d
            cur["n_phones"] += 1
            cur["phone_durs"].append(d)
            cur["phone_idx"].append(i)
        elif pid in PAUSE_CONTEXT or pid in BREATH_IDS or pid == SIL:
            is_boundary = pid in PAUSE_CONTEXT and (pid != SP_SHORT or d >= 5)
            if cur is not None and (is_boundary or pid in BREATH_IDS):
                cur["closed_by"] = PAUSE_CONTEXT.get(pid, "breath")
                clauses.append(cur)
                cur = None
            edge = i == 0 or i == n - 1 or all(not (PHONE_LO <= p <= PHONE_HI) for p in phone_ids[i + 1:])
            if pid in PAUSE_CONTEXT and d > 0 and not edge:
                pauses.append({"start": t, "end": t + d, "context": PAUSE_CONTEXT[pid], "tok": i})
        t += d
    if cur is not None:
        cur["closed_by"] = "end"
        clauses.append(cur)
    return clauses, pauses


def track_descriptors(
    phone_ids: list[int],
    durs: list[int],
    f0_hz: np.ndarray,
    vuv: np.ndarray,
    log_e: np.ndarray | None = None,
) -> dict[str, list[float]]:
    out: dict[str, list[float]] = defaultdict(list)

    def put(name: str, ctx: str | None, value: float) -> None:
        if np.isfinite(value):
            out[name].append(float(value))
            if ctx:
                out[f"{name}@{ctx}"].append(float(value))

    n = min(len(f0_hz), len(vuv), int(sum(durs)))
    f0 = np.asarray(f0_hz[:n], dtype=np.float64)
    voiced = (np.asarray(vuv[:n], dtype=np.float64) > 0.5) & (f0 > 40.0)
    st = np.full(n, np.nan)
    st[voiced] = 12.0 * np.log2(f0[voiced] / 100.0)
    clauses, pauses = split_clauses(list(phone_ids), list(durs))

    for p in pauses:
        put("pause_ms", p["context"], 1000.0 * (p["end"] - p["start"]) / FRAME_HZ)

    utt_voiced = st[voiced]
    utt_med = float(np.median(utt_voiced)) if utt_voiced.size >= MIN_VOICED else float("nan")
    prev_final: float | None = None
    for c in clauses:
        a, b = c["start"], min(c["end"], n)
        ctx = c["phrase"]
        dur_s = (b - a) / FRAME_HZ
        if dur_s <= 0:
            continue
        if c["n_phones"] >= 4:
            put("rate_phones_s", ctx, c["n_phones"] / dur_s)
            pd = np.asarray(c["phone_durs"], dtype=np.float64)
            put("final_lengthening", c["closed_by"] if c["closed_by"] != "end" else "sentence",
                float(np.mean(pd[-2:]) / max(np.median(pd), 1.0)))
        idx = np.nonzero(voiced[a:b])[0] + a
        if log_e is not None and b - a >= 20:
            put("loge_sd", ctx, float(np.std(np.asarray(log_e[a:b], dtype=np.float64))))
        if idx.size < MIN_VOICED:
            prev_final = None
            continue
        s = st[idx]
        t = idx / FRAME_HZ
        med = float(np.median(s))
        put("f0_range_st", ctx, float(np.percentile(s, 95) - np.percentile(s, 5)))
        put("f0_floor_st", ctx, float(np.percentile(s, 1) - utt_med))
        final = float(np.median(s[-EDGE:]))
        first = float(np.median(s[:EDGE]))
        put("f0_final_st", ctx, final - med)
        put("f0_terminal_slope_st_s", ctx, _slope(s[-TERMINAL:], t[-TERMINAL:]))
        put("f0_declination_st_s", ctx, _slope(s, t))
        consecutive = np.diff(idx) == 1
        if consecutive.sum() >= 10:
            put("f0_velocity_st_s", ctx, float(np.median(np.abs(np.diff(s))[consecutive]) * FRAME_HZ))
        put("f0_rise_final", ctx, 1.0 if _slope(s[-TERMINAL:], t[-TERMINAL:]) > 0 else 0.0)
        if prev_final is not None:
            put("f0_reset_st", None, first - prev_final)
        prev_final = final
    if utt_voiced.size >= MIN_VOICED:
        put("utt_f0_range_st", None, float(np.percentile(utt_voiced, 95) - np.percentile(utt_voiced, 5)))
        put("utt_f0_median_st", None, utt_med)
    return dict(out)
