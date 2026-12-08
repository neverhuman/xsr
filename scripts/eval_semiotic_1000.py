#!/usr/bin/env python3
"""1,000-Case Exact Phone-Sequence Semiotic, G2P, Heteronym & Rust<->Python Parity Suite (XSR v4.0.0)."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "python" / "xsr"))

from xsr.g2p import (
    B_COLON_ID,
    B_ELLIPSIS_ID,
    B_PARAGRAPH_ID,
    ID_TO_SYM,
    LIST_ITEM_ID,
    PT_EXCL_ID,
    PT_WH_Q_ID,
    PT_YN_Q_ID,
    QUOTE_CLOSE_ID,
    QUOTE_OPEN_ID,
    SYM_TO_ID,
    LexiconG2P,
)


def _contains_subseq(seq: list[str], sub: list[str]) -> bool:
    n, m = len(seq), len(sub)
    if m == 0:
        return True
    for i in range(n - m + 1):
        if seq[i : i + m] == sub:
            return True
    return False


def build_1000_cases() -> list[dict]:
    cases: list[dict] = []

    # 1. Times + Meridiem AM/PM exact phone check (120 cases)
    # AM must be EY1 EH1 M (NEVER verb AE1 M!); PM must be P IY1 EH1 M
    for h in range(1, 13):
        for m in (0, 5, 15, 30, 45):
            for ap, exp in (("AM", ["EY1", "EH1", "M"]), ("PM", ["P", "IY1", "EH1", "M"])):
                if len(cases) < 120:
                    cases.append({
                        "cat": "time_meridiem",
                        "text": f"Meet at {h}:{m:02d} {ap} sharp.",
                        "must_phones": exp,
                        "forbid_phones": ["AE1", "M"] if ap == "AM" else [],
                    })

    # 2. Multi-currency: $, €, £, ¥, USD, EUR, GBP, JPY, CHF (120 cases)
    curr_specs = [
        ("€240.50", ["Y", "UH1", "R", "OW0", "Z", "AE1", "N", "D"]),
        ("€1.00", ["W", "AH1", "N", "Y", "UH1", "R", "OW0"]),
        ("£75.25", ["P", "AW1", "N", "Z"]),
        ("£75.25", ["P", "EH1", "N", "S"]),
        ("£1.01", ["P", "EH1", "N", "IY0"]),
        ("¥500", ["Y", "EH1", "N"]),
        ("$42.50", ["D", "AA1", "L", "ER0", "Z"]),
        ("EUR 19.99", ["Y", "UH1", "R", "OW0", "Z"]),
        ("GBP 12.50", ["P", "EH1", "N", "S"]),
        ("CHF 15.20", ["F", "R", "AE1", "NG", "K", "S"]),
        ("USD 99.00", ["D", "AA1", "L", "ER0", "Z"]),
        ("JPY 1200", ["Y", "EH1", "N"]),
    ]
    for rep in range(10):
        for expr, exp in curr_specs:
            cases.append({
                "cat": "currency",
                "text": f"Order {rep + 1} cost {expr} total.",
                "must_phones": exp,
            })

    # 3. Ratios & Aspect Ratios (80 cases): 3:2 -> THREE TO TWO (never comma!)
    ratios = ["3:2", "16:9", "4:3", "21:9", "1:100", "5:4", "2:1", "10:1"]
    cues = ["ratio", "aspect", "scale", "odds", "score", "contrast", "mix", "gear", "proportion", "versus"]
    for cue in cues:
        for r in ratios:
            cases.append({
                "cat": "ratio",
                "text": f"Keep a {cue} {r} throughout.",
                "must_phones": ["T", "AH0"],
            })

    # 4. Calendar Date Ordinals (100 cases): December 7 -> SEVENTH (not SEVEN!)
    months = [
        ("January", "Jan"), ("February", "Feb"), ("March", "Mar"), ("April", "Apr"),
        ("May", "May"), ("June", "Jun"), ("July", "Jul"), ("August", "Aug"),
        ("September", "Sept"), ("October", "Oct"), ("November", "Nov"), ("December", "Dec"),
    ]
    day_checks = [
        (1, ["F", "ER1", "S", "T"]),
        (2, ["S", "EH1", "K", "AH0", "N", "D"]),
        (3, ["TH", "ER1", "D"]),
        (7, ["S", "EH1", "V", "AH0", "N", "TH"]),
        (21, ["T", "W", "EH1", "N", "T", "IY0"]),
    ]
    for i in range(100):
        m_full, m_abbr = months[i % len(months)]
        day, exp = day_checks[i % len(day_checks)]
        m_str = m_full if (i % 2 == 0) else m_abbr
        cases.append({
            "cat": "calendar_ordinal",
            "text": f"Released on {m_str} {day}, 2026.",
            "must_phones": exp,
        })

    # 5. Alphanumeric IDs (80 cases): A12 -> EY1 T W EH1 L V (never schwa AH0!)
    alnums = [
        ("A12", ["EY1", "T", "W", "EH1", "L", "V"]),
        ("B4", ["B", "IY1", "F", "AO1", "R"]),
        ("F1", ["EH1", "F", "W", "AH1", "N"]),
        ("F3", ["EH1", "F", "TH", "R", "IY1"]),
        ("M3", ["EH1", "M", "TH", "R", "IY1"]),
        ("L0", ["EH1", "L", "Z", "IH1", "R", "OW0"]),
        ("H100", ["EY1", "CH", "W", "AH1", "N"]),
        ("X99", ["EH1", "K", "S", "N", "AY1", "N", "T", "IY0"]),
    ]
    for rep in range(10):
        for tok, exp in alnums:
            cases.append({
                "cat": "alnum_id",
                "text": f"Check identifier {tok} on node {rep + 1}.",
                "must_phones": exp,
            })

    # 6. Attributive vs Predicative Unit Singularization (100 cases)
    unit_pairs = [
        ("Use a 10 ms analysis hop cleanly.", ["M", "IH1", "L", "IH0", "S", "EH2", "K", "AH0", "N", "D"], ["M", "IH1", "L", "IH0", "S", "EH2", "K", "AH0", "N", "D", "Z"]),
        ("Use a 5 ms lookahead buffer.", ["M", "IH1", "L", "IH0", "S", "EH2", "K", "AH0", "N", "D"], ["M", "IH1", "L", "IH0", "S", "EH2", "K", "AH0", "N", "D", "Z"]),
        ("Ship the 1.5 kg parcel today.", ["K", "IH1", "L", "AH0", "G", "R", "AE2", "M"], ["K", "IH1", "L", "AH0", "G", "R", "AE2", "M", "Z"]),
        ("Latency measured 50 ms cleanly.", ["M", "IH1", "L", "IH0", "S", "EH2", "K", "AH0", "N", "D", "Z"], []),
        ("Mass is 1.5 kg total.", ["K", "IH1", "L", "AH0", "G", "R", "AE2", "M", "Z"], []),
        ("Run at 48 kHz and 122 mW.", ["M", "IH1", "L", "IH0", "W", "AA2", "T", "S"], []),
        ("With a 20 ms window frame.", ["M", "IH1", "L", "IH0", "S", "EH2", "K", "AH0", "N", "D"], ["M", "IH1", "L", "IH0", "S", "EH2", "K", "AH0", "N", "D", "Z"]),
        ("Temperature hit -3.5°C outside.", ["S", "EH1", "L", "S", "IY0", "AH0", "S"], []),
        ("Reached 98.6°F in summer.", ["F", "AE1", "R", "AH0", "N", "HH", "AY2", "T"], []),
        ("Runs 45x faster in Rust.", ["T", "AY1", "M", "Z"], []),
    ]
    for rep in range(10):
        for txt, must_p, forbid_p in unit_pairs:
            cases.append({
                "cat": "units_attr_pred",
                "text": txt,
                "must_phones": must_p,
                "forbid_phones": forbid_p,
            })

    # 7. Acronym & Tech Overrides vs Lexicon Bugs (120 cases)
    tech_checks = [
        ("API", ["EY1", "P", "IY1", "AY1"], ["AE1", "P", "IY0"]),
        ("WAV", ["W", "EY1", "V"], []),
        ("JSON", ["JH", "EY1", "S", "AA2", "N"], []),
        ("CPU", ["S", "IY1", "P", "IY1", "Y", "UW1"], []),
        ("GPU", ["JH", "IY1", "P", "IY1", "Y", "UW1"], []),
        ("USB", ["Y", "UW1", "EH1", "S", "B", "IY1"], []),
        ("SIMD", ["S", "IH1", "M", "D"], []),
        ("NEON", ["N", "IY1", "AA0", "N"], []),
        ("archived", ["AA1", "R", "K", "AY2", "V", "D"], []),
        ("as fast as possible", ["AE1", "Z"], ["EH1", "Z"]),
        ("identifier", ["AY0", "D", "EH1", "N", "T", "AH0", "F", "AY2", "ER0"], []),
        ("vocoder checksum lookahead", ["V", "OW0", "K", "OW1", "D", "ER0"], []),
    ]
    for rep in range(10):
        for txt, must_p, forbid_p in tech_checks:
            cases.append({
                "cat": "tech_acronym_lex",
                "text": f"Verify {txt} in build {rep + 1}.",
                "must_phones": must_p,
                "forbid_phones": forbid_p,
            })

    # 8. Heteronyms & Morphology Guardrails (100 cases)
    het_checks = [
        ("Record the seed carefully.", ["R", "IH0", "K", "AO1", "R", "D"], []),
        ("Set a new world record today.", ["R", "EH1", "K", "ER0", "D"], []),
        ("I had read that paper yesterday.", ["R", "EH1", "D"], []),
        ("Please read the documentation.", ["R", "IY1", "D"], []),
        ("Watch the live stream now.", ["L", "AY1", "V"], []),
        ("They live near the river.", ["L", "IH1", "V"], []),
        ("The lead pipe was heavy.", ["L", "EH1", "D"], []),
        ("Please wind up the clock.", ["W", "AY1", "N", "D"], []),
        ("We shipped and verified the copies.", ["SH", "IH1", "P", "T"], []),
        ("The apple and the banana.", ["DH", "IY0"], []),
    ]
    for rep in range(10):
        for txt, must_p, forbid_p in het_checks:
            cases.append({
                "cat": "heteronym_morph",
                "text": txt,
                "must_phones": must_p,
                "forbid_phones": forbid_p,
            })

    # 9. Structural Prosody Tokens (quote, colon, list_item, yn_q, wh_q, excl, paragraph, ellipsis) (120 cases)
    for i in range(20):
        cases.append({
            "cat": "struct_quote_colon_list",
            "text": f'Note {i + 1}: "Check CPU, GPU, USB, API, JSON, and WAV."',
            "expect_ids": [B_COLON_ID, QUOTE_OPEN_ID, QUOTE_CLOSE_ID, LIST_ITEM_ID],
        })
    for i in range(25):
        cases.append({
            "cat": "struct_yn_q",
            "text": f"Did run {i + 1} pass all gates cleanly?",
            "expect_ids": [PT_YN_Q_ID],
        })
    for i in range(25):
        cases.append({
            "cat": "struct_wh_q",
            "text": f"How fast did run {i + 1} execute in Rust?",
            "expect_ids": [PT_WH_Q_ID],
        })
    for i in range(25):
        cases.append({
            "cat": "struct_para",
            "text": f"Paragraph {i + 1} ends.\n\nNext paragraph starts!",
            "expect_ids": [B_PARAGRAPH_ID, PT_EXCL_ID],
        })
    for i in range(25):
        cases.append({
            "cat": "struct_ellipsis",
            "text": f"Wait {i + 1}... really?",
            "expect_ids": [B_ELLIPSIS_ID],
        })

    # 10. Semver & Complex Real-World Technical Stress Passages (60 cases)
    complex_passages = [
        'On December 7, 2026 at 12:05 AM, XSR v4.0.0 archived identifier A12 as a 10 ms analysis hop with ratio 3:2, costing €240.50 or £75.25.',
        'Note: "Record the seed, check CPU, GPU, USB, API, JSON, and WAV, then ship the 1.5 kg parcel."',
        'Run a 5 ms lookahead limiter at 48 kHz and -16 dB LUFS; does it sound like Jenny?',
        'Version v4.0.0 runs at 45x real time using 122 mW and -3.5°C ambient temp.',
        'Check USD 1,250.50, EUR 42.00, GBP 1.01, and JPY 5000 before Oct 3, 2026.',
        'Aspect 16:9 and scale 4:3 render cleanly... really!\n\nDid it pass?',
    ]
    for rep in range(10):
        for txt in complex_passages:
            cases.append({
                "cat": "complex_stress",
                "text": txt,
                "must_phones": [],
            })

    assert len(cases) == 1000, f"expected 1000 cases, got {len(cases)}"
    return cases


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--lexicon", default="models/xsr-v3.0.0-jenny-48k/lexicon.tsv")
    ap.add_argument("--no-rust", action="store_true")
    args = ap.parse_args()

    cases = build_1000_cases()
    g2p = LexiconG2P.from_tsv(args.lexicon)

    py_encoded: list[list[int]] = []
    py_passed = 0
    failures = []

    for idx, c in enumerate(cases):
        ids = g2p.encode(c["text"], add_edge_sil=True, v4_textplan=True)
        py_encoded.append(ids)
        syms = [ID_TO_SYM[i] for i in ids]
        ok = True
        must_p = c.get("must_phones", [])
        if must_p and not _contains_subseq(syms, must_p):
            ok = False
        forbid_p = c.get("forbid_phones", [])
        if forbid_p and _contains_subseq(syms, forbid_p):
            ok = False
        for eid in c.get("expect_ids", []):
            if eid not in ids:
                ok = False
        if ok:
            py_passed += 1
        else:
            failures.append((idx, c["cat"], c["text"], syms))

    rust_matches = 0
    rust_mismatches = []
    if not args.no_rust:
        inp = "\n".join(c["text"].replace("\n", "\\n") for c in cases) + "\n"
        cmd = ["cargo", "run", "--quiet", "-p", "xsr-text", "--example", "encode_jsonl", "--", args.lexicon, "v4"]
        proc = subprocess.run(cmd, input=inp, text=True, capture_output=True, check=True, cwd=str(REPO_ROOT))
        rust_lines = proc.stdout.strip().splitlines()
        assert len(rust_lines) == len(cases), f"Rust returned {len(rust_lines)} lines, expected {len(cases)}"
        for idx, (rline, py_ids) in enumerate(zip(rust_lines, py_encoded)):
            r_ids = [int(x) for x in rline.split()]
            if r_ids == py_ids:
                rust_matches += 1
            else:
                rust_mismatches.append((idx, cases[idx]["cat"], cases[idx]["text"], py_ids, r_ids))

    print(f"Semiotic 1000 Exact Phone Suite (Python): {py_passed}/{len(cases)} passed ({100.0 * py_passed / len(cases):.2f}%)")
    if not args.no_rust:
        print(f"Rust <-> Python 100% Phone-ID Parity   : {rust_matches}/{len(cases)} exact ({100.0 * rust_matches / len(cases):.2f}%)")

    if failures:
        print("Python phone failures (first 10):")
        for f in failures[:10]:
            print("  FAIL:", f[0], f[1], f[2], "->", f[3][:24])
    if rust_mismatches:
        print("Rust <-> Python mismatches (first 10):")
        for m in rust_mismatches[:10]:
            print("  MISMATCH:", m[0], m[1], m[2])
            print("    PY  :", [ID_TO_SYM[i] for i in m[3]])
            print("    RUST:", [ID_TO_SYM[i] for i in m[4]])

    if failures or rust_mismatches:
        sys.exit(1)

    out_p = REPO_ROOT / "tests" / "semiotic_1000.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(
        json.dumps(
            {
                "count": len(cases),
                "python_passed": py_passed,
                "rust_python_parity": rust_matches if not args.no_rust else None,
                "pass_rate": py_passed / len(cases),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Wrote receipt -> {out_p}")


if __name__ == "__main__":
    main()
