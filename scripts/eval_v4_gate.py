#!/usr/bin/env python3
"""XSR v4 release gate. Fails closed: a missing, stale or malformed receipt is a failure.

Components (each needs its receipt):
  reading   `eval_semiotic_v4.py --out`          every case passes; receipt covers the current suite
  tracks    `eval_v4_freerun_tracks.py --out`    every free-running prosody/timing descriptor is
                                                within the human band of the reference bank
  (audio descriptors, held-out judges, parity, speed and listening are added as their harnesses land;
   until then `--require` lists them and the gate reports them as MISSING and fails.)

Human band: a descriptor passes when its distance d is at most the 95th percentile that d reaches
when human recordings are scored against human recordings (`refbank_hvo4_null.json`). The human
control inside the tracks receipt must itself pass, otherwise the gate is declared INVALID
(a gate the recordings fail cannot judge a model).

Exit code 0 only if every required component passes.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ALL = ("reading", "tracks", "audio", "judges", "parity", "speed", "listening")


def _load(path: str | None) -> dict | None:
    if not path or not Path(path).exists():
        return None
    try:
        return json.loads(Path(path).read_text())
    except json.JSONDecodeError:
        return None


def check_reading(receipt: dict | None, suite: Path) -> tuple[str, list[str]]:
    if receipt is None:
        return "MISSING", ["no reading-suite receipt"]
    import importlib.util

    spec = importlib.util.spec_from_file_location("eval_semiotic_v4", suite)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if receipt.get("cases_sha256") != mod.cases_sha256(mod.build_cases()):
        return "FAIL", ["receipt does not cover the current suite (case hash differs); rerun it"]
    n, ok = receipt.get("n"), receipt.get("passed")
    if not isinstance(n, int) or not isinstance(ok, int) or n < 1000:
        return "FAIL", [f"malformed or too small (n={n})"]
    if receipt.get("oracle_missing_words"):
        return "FAIL", ["lexicon lacks words the suite needs: " + ", ".join(receipt["oracle_missing_words"])]
    if ok != n:
        by = {k: v["n"] - v["pass"] for k, v in receipt.get("by_category", {}).items() if v["n"] != v["pass"]}
        return "FAIL", [f"{n - ok} of {n} reading errors: " + ", ".join(f"{k} {v}" for k, v in sorted(by.items(), key=lambda x: -x[1]))]
    return "PASS", [f"{ok}/{n}"]


def check_tracks(receipt: dict | None, null: dict | None, bank_meta: dict | None, min_items: int) -> tuple[str, list[str]]:
    if receipt is None or null is None or bank_meta is None:
        return "MISSING", ["need the tracks receipt, the bank manifest and the bank's null file"]
    if receipt.get("bank_sha256") != bank_meta.get("sha256"):
        return "FAIL", ["receipt was scored against a different bank"]
    if receipt.get("n_items", 0) < min_items or receipt.get("seeds", 0) < 3:
        return "FAIL", [f"panel too small: {receipt.get('n_items')} items x {receipt.get('seeds')} seeds"]
    lim = {k: v["d_p95"] for k, v in null["keys"].items()}
    rows = [r for r in receipt["table"] if r["key"] in lim]
    if len(rows) < 0.8 * len(lim):
        return "FAIL", [f"only {len(rows)} of {len(lim)} bank descriptors scored"]
    human_bad = [r for r in rows if r["d_human"] > 1.5 * lim[r["key"]]]
    if len(human_bad) > max(1, len(rows) // 20):
        return "INVALID", ["the recordings fail this gate on: " + ", ".join(f"{r['key']} (d={r['d_human']:.1f}, limit {lim[r['key']]:.1f})" for r in human_bad[:8])]
    bad = sorted((r for r in rows if r["d_model"] > lim[r["key"]]), key=lambda r: -r["d_model"] / lim[r["key"]])
    if bad:
        return "FAIL", [f"{len(bad)} of {len(rows)} descriptors outside the human band"] + [
            f"{r['key']}: d={r['d_model']:.1f} (limit {lim[r['key']]:.1f}); median model {r['model_median']:.3g} vs human {r['human_median']:.3g}"
            for r in bad[:12]]
    return "PASS", [f"{len(rows)} descriptors inside the human band"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reading")
    ap.add_argument("--tracks")
    ap.add_argument("--bank-dir", help="directory with refbank_hvo4.json and refbank_hvo4_null.json")
    ap.add_argument("--require", default=",".join(ALL))
    ap.add_argument("--min-items", type=int, default=150)
    ap.add_argument("--out")
    args = ap.parse_args()

    here = Path(__file__).resolve().parent
    bank_meta = _load(str(Path(args.bank_dir) / "refbank_hvo4.json")) if args.bank_dir else None
    null = _load(str(Path(args.bank_dir) / "refbank_hvo4_null.json")) if args.bank_dir else None
    results = {
        "reading": check_reading(_load(args.reading), here / "eval_semiotic_v4.py"),
        "tracks": check_tracks(_load(args.tracks), null, bank_meta, args.min_items),
    }
    required = [c for c in args.require.split(",") if c]
    unknown = set(required) - set(ALL)
    if unknown:
        print(f"unknown components: {sorted(unknown)}")
        return 2
    ok = True
    for c in required:
        status, notes = results.get(c, ("MISSING", ["harness not built yet"]))
        ok &= status == "PASS"
        print(f"[{status:7s}] {c}")
        for n in notes:
            print(f"            {n}")
    print("GATE: " + ("PASS" if ok else "FAIL"))
    if args.out:
        Path(args.out).write_text(json.dumps({"pass": ok, "components": {c: {"status": results.get(c, ("MISSING", []))[0], "notes": results.get(c, ("MISSING", ["harness not built yet"]))[1]} for c in required}}, indent=1))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
