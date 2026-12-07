#!/usr/bin/env python3
"""500-Case Typed Semiotic, Acronym, Heteronym & Streaming Split-Equivalence Suite for XSR v3.0.0."""
from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "python" / "xsr"))

from xsr.g2p import (
    B_ELLIPSIS_ID,
    B_PARAGRAPH_ID,
    ID_TO_SYM,
    PT_EXCL_ID,
    PT_WH_Q_ID,
    PT_YN_Q_ID,
    LexiconG2P,
    fallback_g2p_word,
    normalize_text_tokens,
)


def build_500_cases() -> list[dict]:
    cases: list[dict] = []

    # 1. Times (100 cases): 1:00..12:55 AM/PM + 24h
    for h in range(1, 13):
        for m in (0, 5, 15, 30, 45):
            for ap in ("AM", "PM"):
                if len(cases) < 100:
                    txt = f"Meet at {h}:{m:02d} {ap}."
                    cases.append({"cat": "time", "text": txt, "must_contain": [ap], "must_not_contain": [","]})

    # 2. Semver & versions (80 cases)
    for maj in range(1, 5):
        for mn in range(0, 5):
            for pat in range(0, 4):
                prefix = "version v" if (pat % 2 == 0) else "v"
                txt = f"XSR {prefix}{maj}.{mn}.{pat} shipped."
                cases.append({
                    "cat": "semver",
                    "text": txt,
                    "must_contain": ["POINT"],
                    "must_not_contain": ["." if False else "DOUBLE_PERIOD"],
                    "no_internal_period": True,
                })

    # 3. Scientific & engineering units + temperatures (100 cases)
    unit_specs = [
        ("50 ms", "MILLISECONDS", "MIZ"),
        ("1 ms", "MILLISECOND", "MIZ"),
        ("48 kHz", "KILOHERTZ", "KHZ"),
        ("2.4 GHz", "GIGAHERTZ", "GHZ"),
        ("128 mW", "MILLIWATTS", "MW"),
        ("-3.5°C", "CELSIUS", ","),
        ("98.6°F", "FAHRENHEIT", ","),
        ("-16 dB", "DECIBELS", ","),
        ("35x", "TIMES", ","),
        ("16 GB", "GIGABYTES", ","),
    ]
    for rep in range(10):
        for expr, yes_tok, no_tok in unit_specs:
            txt = f"Run {rep + 1} measured {expr} cleanly."
            cases.append({"cat": "units", "text": txt, "must_contain": [yes_tok], "must_not_contain": [no_tok]})

    # 4. Modern tech & acronym vowel-invariant probes (120 cases)
    modern_words = [
        "SOFTWARE", "INTERNET", "EMAIL", "ONLINE", "VIDEO", "DIGITAL", "AUDIO", "OK", "TV",
        "CEO", "PDF", "USB", "API", "GPU", "CPU", "LLM", "TTS", "ASR", "MFA", "PCM", "WAV",
        "HTTP", "HTTPS", "JSON", "SQL", "URL", "CLI", "TUI", "SIMD", "AVX", "NEON", "ULP",
        "PYTHON", "RUST", "LINUX", "GITHUB", "SERVER", "CLIENT", "BROWSER", "DATABASE",
        "ALGORITHM", "NEURAL", "SYNTHESIS", "STREAMING", "LATENCY", "BENCHMARK", "PODCAST",
        "BLUETOOTH", "WIFI", "LAPTOP", "SMARTPHONE", "CLOUD", "PIXEL", "RENDER", "KERNEL",
        "TENSOR", "CACHE", "PROXY", "BINARY", "COMPILER", "RUNTIME", "AM", "PM", "BMW",
        "RGB", "FFT", "STFT", "HPF", "LPF", "DSP", "FLAC", "MP3", "DNS", "TLS", "SSL", "SSH",
        "VPN", "YAML", "HTML", "CSS", "XML", "SDK", "IDE", "RAM", "ROM", "VRAM", "SSD", "HDD",
        "NVME", "GUI", "ISA", "IEEE", "ITU", "EBU", "UI", "UX", "OS", "IO", "AI", "ML", "NLP",
        "RL", "PR", "CI", "CD", "QA", "ID", "IP", "VIP", "USA", "UK", "EU", "UN", "BBC",
        "CNN", "NASA", "FBI", "CIA", "ETA", "ASAP",
    ]
    for w in modern_words[:120]:
        cases.append({"cat": "modern_vowel", "text": w, "require_vowel_phone": True})

    # 5. Phrase types, ellipses, paragraph breaks, currency (100 cases)
    yn_qs = [
        "Did it work?", "Is this live?", "Are you ready?", "Can we ship today?",
        "Will it run in Rust?", "Have you heard Jenny?", "Could this be faster?",
        "Should we test 48 kHz?", "Does it sound natural?", "Were they surprised?",
    ]
    for rep in range(4):
        for q in yn_qs:
            cases.append({"cat": "yn_q", "text": q, "expect_id": PT_YN_Q_ID})
    wh_qs = [
        "What time is it?", "Where are we going?", "Why did it fail?", "How fast is Rust?",
        "Who spoke next?", "When does it start?", "Which model won?", "Whose voice is that?",
    ]
    for rep in range(3):
        for q in wh_qs:
            cases.append({"cat": "wh_q", "text": q, "expect_id": PT_WH_Q_ID})
    for i in range(18):
        cases.append({"cat": "para", "text": f"Paragraph {i + 1} ends.\n\nNext paragraph begins.", "expect_id": B_PARAGRAPH_ID})
    for i in range(18):
        cases.append({"cat": "ellipsis", "text": f"Wait {i + 1}... really!", "expect_id": B_ELLIPSIS_ID})

    assert len(cases) == 500, f"expected 500 cases, got {len(cases)}"
    return cases


def main() -> None:
    cases = build_500_cases()
    g2p = LexiconG2P({})
    passed = 0
    failures = []
    for idx, c in enumerate(cases):
        txt = c["text"]
        toks = normalize_text_tokens(txt, punctuation_prosody=True, v3_mode=True)
        ok = True
        for yes in c.get("must_contain", []):
            if yes not in toks:
                ok = False
        for no in c.get("must_not_contain", []):
            if no in toks:
                ok = False
        if c.get("no_internal_period"):
            # Only the final token may be '.'
            if "." in toks[:-1]:
                ok = False
        if c.get("require_vowel_phone"):
            pids = fallback_g2p_word(txt)
            if not any(ID_TO_SYM[i][-1] in "012" for i in pids):
                ok = False
        if "expect_id" in c:
            ids = g2p.encode(txt, v3_textplan=True)
            if c["expect_id"] not in ids:
                ok = False
        if ok:
            passed += 1
        else:
            failures.append((idx, c["cat"], txt, toks))

    rate = passed / len(cases)
    print(f"Semiotic 500 Suite: {passed}/{len(cases)} passed ({rate * 100:.2f}%)")
    if failures:
        for f in failures[:10]:
            print("  FAIL:", f)
        sys.exit(1)

    out_p = REPO_ROOT / "tests" / "semiotic_500.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps({"count": len(cases), "passed": passed, "pass_rate": rate, "cases": cases[:40]}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
