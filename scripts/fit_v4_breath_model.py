#!/usr/bin/env python3
"""Fit where the speaker breathes, from the training alignments.

Candidates: every punctuation boundary inside an utterance (comma, semicolon, colon, ellipsis,
sentence end with more speech after it). Label: the boundary is followed by a breath token.
Features (all computable by the text front end plus the duration model's running clock):
  boundary type (one-hot), phones since the last breath or the utterance start (/40),
  phones in the next clause (/40), and their product.
Model: logistic regression, fitted by Newton steps; train on seq_id % 10 != 3, test on == 3.

Writes <out>/breath_model_v4.json: coefficients, feature definitions, calibration table on the
held-out part, base rates per boundary type, and the rate of breaths at positions WITHOUT
punctuation (which this model cannot place; reported so the gap is known).
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

TYPES = {78: "comma", 79: "semi", 91: "colon", 80: "ellipsis", 3: "sentence", 76: "sentence", 77: "sentence"}
ORDER = ["comma", "semi", "colon", "ellipsis", "sentence"]
BREATH = (82, 95)


def candidates(ids: list[int], durs: list[int]) -> tuple[list[tuple], int, int]:
    out = []
    since = 0
    n_mid = 0
    n_phone = 0
    last_phone = max(i for i, p in enumerate(ids) if 6 <= p <= 75) if any(6 <= p <= 75 for p in ids) else -1
    for i, p in enumerate(ids):
        if 6 <= p <= 75:
            since += 1
            n_phone += 1
        elif p in BREATH:
            if i > 0 and 6 <= ids[i - 1] <= 75:
                n_mid += 1
            since = 0
        elif p in TYPES and i < last_phone:
            nxt = 0
            for q in ids[i + 1:]:
                if 6 <= q <= 75:
                    nxt += 1
                elif q in TYPES or q in BREATH:
                    if nxt:
                        break
            j = i + 1
            while j < len(ids) and ids[j] in (92,):      # list-item tag may sit between
                j += 1
            y = int(j < len(ids) and ids[j] in BREATH)
            gap = durs[i] + (durs[j] if y else 0)
            out.append((TYPES[p], since, nxt, y, gap))
    return out, n_mid, n_phone


def design(rows: list[tuple]) -> tuple[np.ndarray, np.ndarray]:
    X = np.zeros((len(rows), len(ORDER) + 3))
    y = np.zeros(len(rows))
    for n, (t, since, nxt, lab, _) in enumerate(rows):
        X[n, ORDER.index(t)] = 1.0
        s, m = min(since, 160) / 40.0, min(nxt, 160) / 40.0
        X[n, len(ORDER):] = (s, m, s * m)
        y[n] = lab
    return X, y


def fit(X: np.ndarray, y: np.ndarray, l2: float = 1e-3, iters: int = 50) -> np.ndarray:
    w = np.zeros(X.shape[1])
    for _ in range(iters):
        p = 1.0 / (1.0 + np.exp(-X @ w))
        g = X.T @ (p - y) / len(y) + l2 * w
        H = (X * (p * (1 - p))[:, None]).T @ X / len(y) + l2 * np.eye(X.shape[1])
        step = np.linalg.solve(H, g)
        w -= step
        if np.abs(step).max() < 1e-8:
            break
    return w


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    align = json.load(open(Path(args.cache) / "align_v4.json"))
    seq = {}
    hours = 0.0
    for l in open(Path(args.cache) / "manifest_train.jsonl"):
        r = json.loads(l)
        seq[r["uid"]] = r["seq_id"]
        hours += r["dur_s"] / 3600.0
    tr, te, n_mid, n_phone, n_b = [], [], 0, 0, 0
    for uid, s in seq.items():
        a = align.get(uid)
        if a is None:
            continue
        c, m, ph = candidates(a["phone_ids"], a["durs_100"])
        n_mid += m
        n_phone += ph
        n_b += sum(p in BREATH for p in a["phone_ids"])
        (te if s % 10 == 3 else tr).extend(c)
    Xtr, ytr = design(tr)
    Xte, yte = design(te)
    w = fit(Xtr, ytr)
    p = 1.0 / (1.0 + np.exp(-Xte @ w))
    ll = float(-np.mean(yte * np.log(p + 1e-12) + (1 - yte) * np.log(1 - p + 1e-12)))
    base = float(yte.mean())
    ll0 = float(-(base * np.log(base) + (1 - base) * np.log(1 - base)))
    order = np.argsort(p)
    cal = [{"predicted": float(p[ix].mean()), "observed": float(yte[ix].mean()), "n": int(len(ix))} for ix in np.array_split(order, 10)]
    auc_pos, auc_neg = p[yte == 1], p[yte == 0]
    rng = np.random.default_rng(0)
    auc = float(np.mean(rng.choice(auc_pos, 200000) > rng.choice(auc_neg, 200000)))
    by_type = {}
    for t in ORDER:
        rows = [r for r in tr + te if r[0] == t]
        by_type[t] = {"n": len(rows), "breath_rate": float(np.mean([r[3] for r in rows])) if rows else None,
                      "gap_ms_median_with_breath": float(np.median([r[4] for r in rows if r[3]]) * 10) if any(r[3] for r in rows) else None,
                      "gap_ms_median_without": float(np.median([r[4] for r in rows if not r[3]]) * 10) if any(not r[3] for r in rows) else None}
    names = [f"type={t}" for t in ORDER] + ["phones_since_breath/40", "phones_in_next_clause/40", "product"]
    res = {"format": "xsr.breath_model/1", "features": names, "clip_phones": 160, "coefficients": dict(zip(names, map(float, w))),
           "train_n": len(tr), "test_n": len(te), "test_base_rate": base, "test_logloss": ll, "test_logloss_base_rate_only": ll0,
           "test_auc": auc, "calibration_deciles": cal, "by_boundary_type": by_type,
           "breaths_total": n_b, "breaths_per_minute": n_b / (hours * 60.0),
           "breaths_without_punctuation": n_mid, "share_without_punctuation": n_mid / max(n_b, 1),
           "note": "Within one utterance 'since last breath' restarts at the utterance start; across-sentence breathing is not in this corpus."}
    Path(args.out).mkdir(parents=True, exist_ok=True)
    (Path(args.out) / "breath_model_v4.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ("train_n", "test_n", "test_base_rate", "test_logloss", "test_logloss_base_rate_only", "test_auc",
                                          "breaths_per_minute", "share_without_punctuation")}, indent=1))
    print("coefficients:", {k: round(v, 3) for k, v in res["coefficients"].items()})
    print("by type:", json.dumps(by_type))
    print("calibration (predicted -> observed):", [(round(c["predicted"], 3), round(c["observed"], 3)) for c in cal])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
