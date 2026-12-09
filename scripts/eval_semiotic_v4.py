#!/usr/bin/env python3
"""XSR v4 reading suite: full phone-sequence match against an independent oracle.

Why this exists (see tips/quality/v4, H §6.1.11, H1 §8, E §2, T M1): the earlier
`eval_semiotic_1000.py` checks that expected phones appear *somewhere* in the output, repeats
~234 texts, and leaves 60 passages unchecked. This suite instead states, for every case, the
words a careful reader would say (`spoken`) and requires the front end's whole phone sequence
to equal it.

Oracle, deliberately independent of the normaliser under test:
  * `spoken` is hand-written (or produced by the small number/date readers in THIS file, which
    share no code with `xsr.g2p`).
  * Plain words are converted to phones by a raw lexicon lookup — no normaliser, no context rule.
  * Words whose reading is the point of the case are pinned: `=EY1.EH1.M` (alternatives with `|`,
    a leading `~` ignores stress digits).
  * A case may list several acceptable `spoken` strings.

`struct` (optional) is the exact sequence of non-phone tokens expected, phrase-type tokens and
edge silences excluded.

Usage:
  eval_semiotic_v4.py --repo /path/to/checkout --lexicon LEX.tsv [--out receipt.json]
      [--rust-bin PATH_TO encode_jsonl] [--list-failures N]
Exit status is non-zero unless every case passes (and, if --rust-bin is given, Rust == Python).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

# ----------------------------------------------------------------------------------------------
# Independent readers (no imports from xsr.g2p)
# ----------------------------------------------------------------------------------------------
_ONES = ("ZERO ONE TWO THREE FOUR FIVE SIX SEVEN EIGHT NINE TEN ELEVEN TWELVE THIRTEEN FOURTEEN "
         "FIFTEEN SIXTEEN SEVENTEEN EIGHTEEN NINETEEN").split()
_TENS = "_ _ TWENTY THIRTY FORTY FIFTY SIXTY SEVENTY EIGHTY NINETY".split()
_ORD = {"ONE": "FIRST", "TWO": "SECOND", "THREE": "THIRD", "FIVE": "FIFTH", "EIGHT": "EIGHTH",
        "NINE": "NINTH", "TWELVE": "TWELFTH"}
MONTHS = ("JANUARY FEBRUARY MARCH APRIL MAY JUNE JULY AUGUST SEPTEMBER OCTOBER NOVEMBER "
          "DECEMBER").split()
MONTH_ABBR = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()
LETTER = {
    "A": "EY1", "B": "B.IY1", "C": "S.IY1", "D": "D.IY1", "E": "IY1", "F": "EH1.F", "G": "JH.IY1",
    "H": "EY1.CH", "I": "AY1", "J": "JH.EY1", "K": "K.EY1", "L": "EH1.L", "M": "EH1.M",
    "N": "EH1.N", "O": "OW1", "P": "P.IY1", "Q": "K.Y.UW1", "R": "AA1.R", "S": "EH1.S",
    "T": "T.IY1", "U": "Y.UW1", "V": "V.IY1", "W": "D.AH1.B.AH0.L.Y.UW0", "X": "EH1.K.S",
    "Y": "W.AY1", "Z": "Z.IY1",
}


def card(n: int) -> str:
    """Cardinal in American style without 'and'."""
    assert 0 <= n < 10**12
    if n < 20:
        return _ONES[n]
    if n < 100:
        t, o = divmod(n, 10)
        return _TENS[t] + ("" if o == 0 else " " + _ONES[o])
    if n < 1000:
        h, r = divmod(n, 100)
        return _ONES[h] + " HUNDRED" + ("" if r == 0 else " " + card(r))
    for size, name in ((10**9, "BILLION"), (10**6, "MILLION"), (10**3, "THOUSAND")):
        if n >= size:
            q, r = divmod(n, size)
            return card(q) + " " + name + ("" if r == 0 else " " + card(r))
    raise AssertionError


def ordinal(n: int) -> str:
    words = card(n).split()
    last = words[-1]
    if last in _ORD:
        words[-1] = _ORD[last]
    elif last.endswith("Y"):
        words[-1] = last[:-1] + "IETH"
    else:
        words[-1] = last + "TH"
    return " ".join(words)


def year(y: int) -> str:
    if y % 1000 == 0:
        return card(y)
    if 2000 < y < 2010:
        return "TWO THOUSAND " + card(y - 2000)
    hi, lo = divmod(y, 100)
    if lo == 0:
        return card(hi) + " HUNDRED"
    if lo < 10:
        return card(hi) + " OH " + card(lo)
    return card(hi) + " " + card(lo)


def digits(s: str) -> str:
    return " ".join("OH" if ch == "0" else _ONES[int(ch)] for ch in s)


def decimal(s: str) -> str:
    """'3.14' -> THREE POINT ONE FOUR (fraction digit by digit, zero as ZERO)."""
    whole, frac = s.split(".")
    return card(int(whole)) + " POINT " + " ".join(_ONES[int(c)] for c in frac)


def spell(acr: str) -> str:
    return " ".join("=" + LETTER[c] for c in acr)


# ----------------------------------------------------------------------------------------------
# Cases
# ----------------------------------------------------------------------------------------------
def build_cases() -> list[dict]:
    C: list[dict] = []

    def add(cat: str, text: str, spoken, struct: list[str] | None = None, src: str = "") -> None:
        alts = [spoken] if isinstance(spoken, str) else list(spoken)
        c = {"cat": cat, "text": text, "spoken": alts}
        if struct is not None:
            c["struct"] = struct
        if src:
            c["src"] = src
        C.append(c)

    AM = "=EY1.EH1.M"
    PM = "=P.IY1.EH1.M"

    # -- 1. clock times with meridiem (spec: `12:05 AM` must not read the verb "am") -----------
    carriers = [("Meet at {} sharp.", "MEET AT {} SHARP"), ("The call is at {} today.", "THE CALL IS AT {} TODAY"),
                ("It ends at {}.", "IT ENDS AT {}")]
    k = 0
    for h in range(1, 13):
        for m in (0, 5, 15, 30, 45):
            for ap, pin in (("AM", AM), ("PM", PM)):
                t, s = carriers[k % 3]
                k += 1
                mm = "" if m == 0 else (" OH " + card(m) if m < 10 else " " + card(m))
                add("time_meridiem", t.format(f"{h}:{m:02d} {ap}"), s.format(f"{card(h)}{mm} {pin}"),
                    src="H§3.1 H1§3.1 E§2.1.1 T§5.2.1")
    for txt, sp in (("At 5 p.m. we go.", f"AT FIVE {PM} WE GO"), ("At 9 a.m. we go.", f"AT NINE {AM} WE GO"),
                    ("Meet at 9:30 p.m. today.", f"MEET AT NINE THIRTY {PM} TODAY"),
                    ("It opens at 7 am daily.", f"IT OPENS AT SEVEN {AM} DAILY"),
                    ("It closes at 11 pm daily.", f"IT CLOSES AT ELEVEN {PM} DAILY")):
        add("time_meridiem", txt, sp)
    # the verb must survive, including in all-caps text
    for txt, sp in (("I am here.", "I =AE1.M|AH0.M HERE"), ("I AM HERE.", "I =AE1.M|AH0.M HERE"),
                    ("Here I am.", "HERE I =AE1.M|AH0.M"), ("WHO AM I?", "WHO =AE1.M|AH0.M I")):
        add("verb_am", txt, sp, src="audit: acronym precedence ignores case")

    # -- 2. currency -----------------------------------------------------------------------------
    def money(whole: int, cents: int | None, unit1: str, unitn: str, sub1: str, subn: str) -> list[str]:
        main = card(whole) + " " + (unit1 if whole == 1 else unitn)
        if not cents:
            return [main]
        sub = card(cents) + " " + (sub1 if cents == 1 else subn)
        out = [main + " AND " + sub, main + " " + sub]
        if whole == 0:
            out = [sub] + out
        return out

    cur = [("$", "DOLLAR", "DOLLARS", "CENT", "CENTS"), ("€", "EURO", "EUROS", "CENT", "CENTS"),
           ("£", "POUND", "POUNDS", "PENNY", "PENCE")]
    amounts = [(240, 50), (75, 25), (1, 0), (1, 1), (3, None), (12500, 0), (0, 99), (19, 99), (100, None),
               (2, 5), (1250, 50), (42, 0), (7, 1), (999, 99), (15, None), (60, 10), (1000000, None), (8, 80)]
    verbs = [("It costs {} today.", "IT COSTS {} TODAY"), ("Pay {} now.", "PAY {} NOW"),
             ("The fee is {}.", "THE FEE IS {}")]
    k = 0
    for sym, u1, un, s1, sn in cur:
        for whole, cents in amounts:
            t, s = verbs[k % 3]
            k += 1
            num = f"{whole:,}" if whole >= 1000 else str(whole)
            amt = f"{sym}{num}" + ("" if cents is None else f".{cents:02d}")
            alts = money(whole, cents, u1, un, s1, sn)
            if sym == "£" and cents == 1:
                alts += [a.replace("ONE PENNY", "ONE PENCE") for a in alts]
            add("currency", t.format(amt), [s.format(a) for a in alts], src="H§6.1.2 E§2.1.2 T§5.2.2")
    for code, u1, un, s1, sn in (("USD", "DOLLAR", "DOLLARS", "CENT", "CENTS"), ("EUR", "EURO", "EUROS", "CENT", "CENTS"),
                                 ("GBP", "POUND", "POUNDS", "PENNY", "PENCE")):
        for whole, cents in ((1250, 50), (42, 0), (5, None), (1, 1), (300, 75)):
            num = f"{whole:,}" if whole >= 1000 else str(whole)
            amt = f"{code} {num}" + ("" if cents is None else f".{cents:02d}")
            alts = money(whole, cents, u1, un, s1, sn)
            if code == "GBP" and cents == 1:
                alts += [a.replace("ONE PENNY", "ONE PENCE") for a in alts]
            add("currency_iso", f"Send {amt} today.", [f"SEND {a} TODAY" for a in alts])
    for n in (5000, 120, 1, 75000):
        add("currency", f"Pay ¥{n} now.", f"PAY {card(n)} YEN NOW")
        add("currency_iso", f"Send JPY {n} today.", f"SEND {card(n)} YEN TODAY")
    for txt, sp in (("Pay $1.5B now.", "PAY ONE POINT FIVE BILLION DOLLARS NOW"),
                    ("Pay $2M now.", "PAY TWO MILLION DOLLARS NOW"),
                    ("Pay $3.2 million now.", "PAY THREE POINT TWO MILLION DOLLARS NOW"),
                    ("Pay €4.5 billion now.", "PAY FOUR POINT FIVE BILLION EUROS NOW"),
                    ("Pay $10K now.", "PAY TEN THOUSAND DOLLARS NOW")):
        add("currency_scaled", txt, sp, src="audit: $1.5B read as one dollar fifty cents B")

    # -- 3. ratios -------------------------------------------------------------------------------
    for a, b in ((3, 2), (16, 9), (4, 3), (2, 1), (1, 1), (5, 4), (21, 9), (10, 1), (7, 3), (8, 5)):
        for t, s in (("Use a ratio of {} here.", "USE A RATIO OF {} HERE"),
                     ("The aspect {} is fine.", "THE ASPECT {} IS FINE"),
                     ("Mix them {} by weight.", "MIX THEM {} BY WEIGHT"),
                     ("The odds are {} today.", "THE ODDS ARE {} TODAY")):
            add("ratio", t.format(f"{a}:{b}"), s.format(f"{card(a)} =T.UW1|T.AH0|T.UW0 {card(b)}"),
                src="H§6.1.3 E§2.1.3 T§5.2.3")

    # -- 4. dates --------------------------------------------------------------------------------
    days = (1, 2, 3, 7, 11, 12, 20, 21, 22, 23, 30, 31)
    k = 0
    for mi, mon in enumerate(MONTHS):
        for d in days[k % 3::3]:
            ab = MONTH_ABBR[mi]
            add("date_month_day", f"We met on {mon.title()} {d} again.", f"WE MET ON {mon} {ordinal(d)} AGAIN",
                src="H§6.1.5 E§2.1.4 T§5.2.6")
            add("date_month_day", f"It ships {mon.title()} {d}, 2026.", f"IT SHIPS {mon} {ordinal(d)} {year(2026)}")
            if ab.upper() != mon:
                add("date_abbrev", f"We met on {ab} {d} again.", f"WE MET ON {mon} {ordinal(d)} AGAIN")
                add("date_abbrev", f"We met on {ab}. {d} again.", f"WE MET ON {mon} {ordinal(d)} AGAIN")
                add("date_of", f"On the {d} of {ab} we met.", f"ON THE {ordinal(d)} OF {mon} WE MET",
                    src="audit: 'the 7 of Dec' leaves DEC unexpanded")
            add("date_of", f"On the {d} of {mon.title()} we met.", f"ON THE {ordinal(d)} OF {mon} WE MET")
            add("date_iso", f"It ran on 2026-{mi + 1:02d}-{d:02d} again.",
                f"IT RAN ON {mon} {ordinal(d)} {year(2026)} AGAIN", src="H1§8")
            add("date_slash", f"It ran on {mi + 1}/{d}/2026 again.",
                f"IT RAN ON {mon} {ordinal(d)} {year(2026)} AGAIN", src="H1§8")
        k += 1
    for y in (1066, 1776, 1900, 1905, 1984, 1999, 2000, 2001, 2009, 2010, 2019, 2026, 2100):
        add("year", f"It happened in {y} again.", f"IT HAPPENED IN {year(y)} AGAIN")
    for dec, w in ((1990, "NINETEEN NINETIES"), (1980, "NINETEEN EIGHTIES"), (2020, "TWENTY TWENTIES"),
                   (1960, "NINETEEN SIXTIES")):
        add("decade", f"Back in the {dec}s it was new.", f"BACK IN THE {w} IT WAS NEW",
            src="audit: 1990s read as 'nineteen ninety seconds'")

    # -- 5. letter+digit identifiers ----------------------------------------------------------------
    for L, n in (("A", 12), ("B", 7), ("C", 3), ("K", 9), ("Q", 4), ("X", 1), ("M", 25), ("T", 800), ("R", 2), ("D", 40)):
        add("identifier", f"Open identifier {L}{n} now.", f"OPEN IDENTIFIER ={LETTER[L]} {card(n)} NOW",
            src="H§3.1 E T")
        add("identifier", f"Seat {L}{n} is free.", f"SEAT ={LETTER[L]} {card(n)} IS FREE")

    # -- 6. units: singular before a noun, plural otherwise -----------------------------------------
    units = [("ms", "MILLISECOND", "MILLISECONDS"), ("kHz", "KILOHERTZ", "KILOHERTZ"), ("Hz", "HERTZ", "HERTZ"),
             ("kg", "KILOGRAM", "KILOGRAMS"), ("km", "KILOMETER", "KILOMETERS"), ("dB", "DECIBEL", "DECIBELS"),
             ("MB", "MEGABYTE", "MEGABYTES"), ("GB", "GIGABYTE", "GIGABYTES"), ("mW", "MILLIWATT", "MILLIWATTS"),
             ("cm", "CENTIMETER", "CENTIMETERS"), ("mm", "MILLIMETER", "MILLIMETERS")]
    nouns = ["window", "limit", "buffer", "margin", "budget", "target"]
    k = 0
    for ab, sg, pl in units:
        for n in (2, 5, 10, 48, 100):
            noun = nouns[k % len(nouns)]
            k += 1
            add("unit_attributive", f"Use a {n} {ab} {noun} here.", f"USE A {card(n)} {sg} {noun.upper()} HERE",
                src="H§6.1.4 H1§8 E§2.1.6 T§5.2.7")
            add("unit_attributive_nodet", f"Run with {n} {ab} {noun}s here.",
                f"RUN WITH {card(n)} {sg} {noun.upper()}S HERE", src="H§6.1.4 T§5.2.7 (no determiner)")
            add("unit_predicative", f"It measures {n} {ab}.", f"IT MEASURES {card(n)} {pl}")
        add("unit_one", f"Add 1 {ab} more.", f"ADD ONE {sg} MORE")
        add("unit_decimal", f"It measures 1.5 {ab}.", f"IT MEASURES ONE POINT FIVE {pl}")
    for txt, sp in (
        ("Use a 10 ms analysis hop.", "USE A TEN MILLISECOND ANALYSIS HOP"),
        ("It has a 5 ms lookahead.", "IT HAS A FIVE MILLISECOND LOOKAHEAD"),
        ("Run a 5 ms lookahead filter.", "RUN A FIVE MILLISECOND LOOKAHEAD FILTER"),
        ("Ship a 1.5 kg parcel.", "SHIP A ONE POINT FIVE KILOGRAM PARCEL"),
        ("It was -3.5°C outside.", "IT WAS MINUS THREE POINT FIVE DEGREES CELSIUS OUTSIDE"),
        ("It was 72°F outside.", "IT WAS SEVENTY TWO DEGREES FAHRENHEIT OUTSIDE"),
        ("Speed is 60 mph today.", "SPEED IS SIXTY MILES PER HOUR TODAY"),
        ("It weighs 5 lbs today.", "IT WEIGHS FIVE POUNDS TODAY"),
        ("It takes 3 min today.", "IT TAKES THREE MINUTES TODAY"),
        ("It lasts 2 h today.", "IT LASTS TWO HOURS TODAY"),
        ("It lasts 5 s today.", "IT LASTS FIVE SECONDS TODAY"),
        ("Add 2 tsp of salt.", "ADD TWO TEASPOONS OF SALT"),
        ("It runs 45x real time.", "IT RUNS FORTY FIVE TIMES REAL TIME"),
        ("It is 50% done.", "IT IS FIFTY PERCENT DONE"),
        ("It is 12.5% done.", "IT IS TWELVE POINT FIVE PERCENT DONE"),
        ("A 24-bit file plays.", "A TWENTY FOUR BIT FILE PLAYS"),
        ("A 3-year-old child sang.", "A THREE YEAR OLD CHILD SANG"),
    ):
        add("unit_misc", txt, sp)

    # -- 7. acronyms and letter names ------------------------------------------------------------
    spelled = ("API CPU GPU USB SSH TCP UDP DNS TLS VPN PDF LED GPS DNA FAQ KPI FFT DSP PCM TTS ASR XSR JSR "
               "SDK IDE SSD SQL URL CLI GUI LLM MFA FBI CIA BBC CNN USA UK EU CEO CTO HR QA IP AI ML UI").split()
    fr = [("Check the {} first.", "CHECK THE {} FIRST"), ("Our {} works well.", "OUR {} WORKS WELL"),
          ("Then {} failed again.", "THEN {} FAILED AGAIN")]
    for i, a in enumerate(spelled):
        t, s = fr[i % 3]
        add("acronym_spelled", t.format(a), s.format(" ".join("~=" + LETTER[c] for c in a)),
            src="H§6.1.1 E§2.1.1 T§5.2.5")
    for a, pin in (("WAV", "=W.EY1.V"), ("JSON", "=JH.EY1.S.AA2.N|JH.EY1.S.AH0.N"), ("NASA", "=N.AE1.S.AH0"),
                   ("NATO", "=N.EY1.T.OW0|N.EY1.T.OW2"), ("RAM", "=R.AE1.M"), ("LASER", "=L.EY1.Z.ER0")):
        add("acronym_word", f"Check the {a} first.", f"CHECK THE {pin} FIRST")
    add("acronym_list", "Check CPU, GPU, USB, API, JSON, and WAV.",
        "CHECK " + " ".join(" ".join("~=" + LETTER[c] for c in a) for a in ("CPU", "GPU", "USB", "API"))
        + " =JH.EY1.S.AA2.N|JH.EY1.S.AH0.N AND =W.EY1.V")
    # lower-case look-alikes must stay words
    for txt, sp in (("The un-known case.", "THE UNKNOWN CASE"),
                    ("We met us there.", "WE MET US THERE"), ("Add it to the list.", "ADD IT TO THE LIST"),
                    ("The pin fell.", "THE PIN FELL"), ("An ai model is not Ai the sloth.", None)):
        if sp:
            add("lowercase_not_acronym", txt, [sp, sp.replace("UNKNOWN", "UN KNOWN")],
                src="audit: 'un-known' -> 'U N known'")
    for txt, sp in (("The U.S. and the U.K. agreed.", f"THE ~={LETTER['U']} ~={LETTER['S']} AND THE ~={LETTER['U']} ~={LETTER['K']} AGREED"),
                    ("Use e.g. this one.", ["USE FOR EXAMPLE THIS ONE", "USE =IY1 =JH.IY1 THIS ONE"]),
                    ("It is, i.e., that one.", ["IT IS THAT IS THAT ONE", "IT IS =AY1 =IY1 THAT ONE"]),
                    ("No. 5 is here.", "NUMBER FIVE IS HERE"), ("Dr. Smith met Mr. Jones.", "DOCTOR SMITH MET MISTER JONES"),
                    ("Mrs. Lee lives on James St. now.", "MISSUS LEE LIVES ON JAMES STREET NOW"),
                    ("St. James is near.", "SAINT JAMES IS NEAR"), ("Apples, pears, etc. are here.", "APPLES PEARS ET CETERA ARE HERE"),
                    ("Prof. Lee vs. Gen. Poe.", "PROFESSOR LEE VERSUS GENERAL POE")):
        n_comma = txt.count(",")
        add("abbreviation", txt, sp, struct=["<b_comma>"] * n_comma + ["<sp_long>"],
            src="audit: periods in abbreviations split sentences")

    # -- 8. heteronyms -----------------------------------------------------------------------------
    het = [
        ("Then, record the seed.", "THEN =R.IH0.K.AO1.R.D|R.AH0.K.AO1.R.D THE SEED", "H§3.1 H1§3.1"),
        ("Record the seed.", "=R.IH0.K.AO1.R.D|R.AH0.K.AO1.R.D THE SEED", ""),
        ("Please record it now.", "PLEASE =R.IH0.K.AO1.R.D|R.AH0.K.AO1.R.D IT NOW", ""),
        ("I keep a record here.", "I KEEP A =R.EH1.K.ER0.D HERE", ""),
        ("She broke the record again.", "SHE BROKE THE =R.EH1.K.ER0.D AGAIN", ""),
        ("They read it yesterday.", "THEY =R.EH1.D IT YESTERDAY", ""),
        ("I have read it twice.", "I HAVE =R.EH1.D IT TWICE", ""),
        ("I will read it soon.", "I WILL =R.IY1.D IT SOON", ""),
        ("Please read the note.", "PLEASE =R.IY1.D THE NOTE", ""),
        ("The lead pipe broke.", "THE =L.EH1.D PIPE BROKE", ""),
        ("They lead us home.", "THEY =L.IY1.D US HOME", ""),
        ("She will lead the team.", "SHE WILL =L.IY1.D THE TEAM", ""),
        ("Close the door now.", "=K.L.OW1.Z THE DOOR NOW", ""),
        ("Please close the file.", "PLEASE =K.L.OW1.Z THE FILE", ""),
        ("Stay close to me.", "STAY =K.L.OW1.S TO ME", ""),
        ("That was very close.", "THAT WAS VERY =K.L.OW1.S", ""),
        ("It is a live show.", "IT IS A =L.AY1.V SHOW", ""),
        ("We live here now.", "WE =L.IH1.V HERE NOW", ""),
        ("They live in town.", "THEY =L.IH1.V IN TOWN", ""),
        ("The wind blows hard.", "THE =W.IH1.N.D BLOWS HARD", ""),
        ("Wind the clock now.", "=W.AY1.N.D THE CLOCK NOW", ""),
        ("Tear the page out.", "=T.EH1.R THE PAGE OUT", ""),
        ("A tear fell down.", "A =T.IH1.R FELL DOWN", ""),
        ("I use it daily.", "I =Y.UW1.Z IT DAILY", ""),
        ("It is no use now.", "IT IS NO =Y.UW1.S NOW", ""),
        ("The object is here.", "THE =AA1.B.JH.EH0.K.T|AA1.B.JH.IH0.K.T IS HERE", ""),
        ("I object to that.", "I =AH0.B.JH.EH1.K.T TO THAT", ""),
        ("We present the gift.", "WE =P.R.IY0.Z.EH1.N.T|P.R.IH0.Z.EH1.N.T|P.ER0.Z.EH1.N.T THE GIFT", ""),
        ("It was a present.", "IT WAS A =P.R.EH1.Z.AH0.N.T", ""),
        ("The project is done.", "THE =P.R.AA1.JH.EH0.K.T|P.R.AA1.JH.EH2.K.T IS DONE", ""),
        ("We will project it.", "WE WILL =P.R.AH0.JH.EH1.K.T IT", ""),
        ("The content is good.", "THE =K.AA1.N.T.EH0.N.T|K.AA1.N.T.EH2.N.T IS GOOD", ""),
        ("She was content there.", "SHE WAS =K.AH0.N.T.EH1.N.T THERE", ""),
        ("They produce fruit.", "THEY =P.R.AH0.D.UW1.S FRUIT", ""),
        ("The produce is fresh.", "THE =P.R.OW1.D.UW0.S|P.R.AA1.D.UW0.S|P.R.OW1.D.UW2.S IS FRESH", ""),
        ("A minute passed.", "A =M.IH1.N.AH0.T PASSED", ""),
        ("It was a minute detail.", "IT WAS A =M.AY0.N.UW1.T|M.AY0.N.Y.UW1.T DETAIL", ""),
        ("The bass guitar hums.", "THE =B.EY1.S GUITAR HUMS", ""),
        ("He took a bow.", "HE TOOK A =B.AW1", ""),
        ("Tie a bow now.", "TIE A =B.OW1 NOW", ""),
        ("Do not desert us.", "DO NOT =D.IH0.Z.ER1.T|D.IH2.Z.ER1.T US", ""),
        ("The desert is dry.", "THE =D.EH1.Z.ER0.T IS DRY", ""),
        ("I refuse to go.", "I =R.IH0.F.Y.UW1.Z|R.AH0.F.Y.UW1.Z TO GO", ""),
        ("Take out the refuse.", "TAKE OUT THE =R.EH1.F.Y.UW2.S|R.EH1.F.Y.UW0.S|R.EH1.F.Y.UW2.Z", ""),
        ("As well as that one.", "=AE1.Z|AH0.Z|EH1.Z WELL =AE1.Z|AH0.Z|EH1.Z THAT ONE", "H§6.1.7 H1§3.1"),
    ]
    for txt, sp, src in het:
        add("heteronym", txt, sp, src=src or "H1§8")

    # -- 9. words the v3 lexicon lacked or misread ---------------------------------------------------
    for w, pin in (("identifier", "=AY0.D.EH1.N.T.AH0.F.AY2.ER0|AY2.D.EH1.N.T.AH0.F.AY2.ER0|AY0.D.EH1.N.AH0.F.AY2.ER0|AY0.D.EH1.N.T.IH0.F.AY2.ER0"),
                   ("archived", "=AA1.R.K.AY2.V.D|AA1.R.K.AY0.V.D"), ("checksum", "=CH.EH1.K.S.AH2.M|CH.EH1.K.S.AH0.M"),
                   ("lookahead", "=L.UH1.K.AH0.HH.EH2.D|L.UH1.K.AH0.HH.EH0.D"),
                   ("subframe", "=S.AH1.B.F.R.EY2.M|S.AH1.B.F.R.EY0.M"),
                   ("vocoder", "=V.OW1.K.OW2.D.ER0|V.OW1.K.OW0.D.ER0|V.OW0.K.OW1.D.ER0"),
                   ("conformer", "=K.AH0.N.F.AO1.R.M.ER0"), ("euros", "=Y.UH1.R.OW0.Z|Y.UH1.R.OW2.Z"),
                   ("pence", "=P.EH1.N.S")):
        add("lexicon_word", f"The {w} matters here.", f"THE {pin} MATTERS HERE", src="H§6.1.7 E§2.1.7 T§5.2.8")
        add("lexicon_word", f"Check {w} first.", f"CHECK {pin} FIRST")

    # -- 10. plain numbers ---------------------------------------------------------------------------
    for n in (0, 7, 13, 20, 21, 99, 100, 101, 110, 256, 999, 1000, 1001, 1024, 2048, 9999, 10000, 12345,
              100000, 250000, 1000000, 1234567, 2000000000):
        add("cardinal", f"We counted {n} items.", f"WE COUNTED {card(n)} ITEMS")
        if n >= 1000:
            add("cardinal_commas", f"We counted {n:,} items.", f"WE COUNTED {card(n)} ITEMS")
    for n in (1, 2, 3, 4, 5, 8, 9, 11, 12, 13, 20, 21, 22, 23, 30, 31, 40, 50, 99, 100, 101):
        suf = "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
        add("ordinal", f"It was the {n}{suf} time.", f"IT WAS THE {ordinal(n)} TIME")
    for s in ("3.14", "0.5", "2.75", "10.01", "99.9", "1.0", "0.001", "48.0", "3.14159"):
        add("decimal", f"The value is {s} now.", f"THE VALUE IS {decimal(s)} NOW")
    for n in (5, 12, 40):
        add("negative", f"It fell to -{n} overnight.", [f"IT FELL TO MINUS {card(n)} OVERNIGHT", f"IT FELL TO NEGATIVE {card(n)} OVERNIGHT"])
    for txt, sp in (("Add 1/2 cup now.", ["ADD ONE HALF CUP NOW", "ADD A HALF CUP NOW", "ADD HALF A CUP NOW"]),
                    ("Add 3/4 cup now.", "ADD THREE QUARTERS CUP NOW"),
                    ("Call 555-1234 now.", "CALL FIVE FIVE FIVE ONE TWO THREE FOUR NOW"),
                    ("From 10-20 items remain.", "FROM TEN TO TWENTY ITEMS REMAIN"),
                    ("See pages 3–5 again.", ["SEE PAGES THREE TO FIVE AGAIN", "SEE PAGES THREE THROUGH FIVE AGAIN"]),
                    ("Room 101 is free.", ["ROOM ONE OH ONE IS FREE", "ROOM ONE HUNDRED ONE IS FREE"]),
                    ("Version v4.0.0 is out.", ["VERSION FOUR POINT ZERO POINT ZERO IS OUT", "VERSION FOUR POINT OH POINT OH IS OUT"]),
                    ("XSR v3.1.2 is out.", [f"~={LETTER['X']} ~={LETTER['S']} ~={LETTER['R']} VERSION THREE POINT ONE POINT TWO IS OUT",
                                           f"~={LETTER['X']} ~={LETTER['S']} ~={LETTER['R']} THREE POINT ONE POINT TWO IS OUT"]),
                    ("He is 6'2\" tall.", ["HE IS SIX FOOT TWO TALL", "HE IS SIX FEET TWO INCHES TALL", "HE IS SIX TWO TALL"]),
                    ("Take 2 x 4 boards.", ["TAKE TWO BY FOUR BOARDS", "TAKE TWO =EH1.K.S FOUR BOARDS"]),
                    ("Use C++ code here.", f"USE ={LETTER['C']} PLUS PLUS CODE HERE"),
                    ("Email a@b.com today.", "EMAIL A AT =B.IY1 DOT COM TODAY"),
                    ("Visit example.com today.", "VISIT EXAMPLE DOT COM TODAY")):
        add("number_misc", txt, sp, src="audit probe")

    # -- 11. structure tokens ------------------------------------------------------------------------
    for a, b, c in (("Apples", "pears", "plums"), ("Red", "green", "blue"), ("Cats", "dogs", "birds"),
                    ("One", "two", "three"), ("Bread", "milk", "eggs")):
        add("struct_list", f"We need {a.lower()}, {b}, and {c}.", f"WE NEED {a.upper()} {b.upper()} AND {c.upper()}",
            struct=["<list_item>", "<list_item>", "<sp_long>"], src="E§4.1 H§6.1.8")
    for q in ("Go now", "Wait here", "Stop that"):
        add("struct_quote", f'She said, "{q}," and left.', f"SHE SAID {q.upper()} AND LEFT",
            struct=["<b_comma>", "<quote_open>", "<b_comma>", "<quote_close>", "<sp_long>"], src="E§4.1 T§5.2.9")
    for a in ("Note", "Warning", "Result"):
        add("struct_colon", f"{a}: it is done.", f"{a.upper()} IT IS DONE", struct=["<b_colon>", "<sp_long>"], src="E§4.1")
    for a in ("Wait", "Well", "So"):
        add("struct_ellipsis", f"{a}... really?", f"{a.upper()} REALLY", struct=["<b_ellipsis>", "<question>"])
    for a, b in (("One", "Two"), ("Stop", "Go"), ("First", "Next")):
        add("struct_paragraph", f"{a}.\n\n{b}.", f"{a.upper()} {b.upper()}",
            struct=["<sp_long>", "<b_paragraph>", "<sp_long>"], src="H§6.1.10")
    add("struct_semi", "It is done; go home.", "IT IS DONE GO HOME", struct=["<b_semi>", "<sp_long>"])
    add("struct_excl", "Stop that now!", "STOP THAT NOW", struct=["<exclamation>"])
    add("struct_hyphen", "Use real-time audio.", "USE REAL TIME AUDIO", struct=["<sp_long>"],
        src="hyphen in a compound is not a pause")
    add("struct_hyphen", "A well-known voice spoke.", "A WELL KNOWN VOICE SPOKE", struct=["<sp_long>"])
    add("struct_hyphen", "A 5-year-old dog barked.", "A FIVE YEAR OLD DOG BARKED", struct=["<sp_long>"],
        src="audit: digit-hyphen inserts a comma pause")

    # -- 12. passages in the style of the forensic sample (the original text is not on this host) ----
    add("passage",
        "On December 7, 2026 at 12:05 AM, the team archived identifier A12 with a 10 ms analysis hop and a ratio of 3:2, costing €240.50 or £75.25.",
        [f"ON DECEMBER SEVENTH {year(2026)} AT TWELVE OH FIVE {AM} THE TEAM =AA1.R.K.AY2.V.D|AA1.R.K.AY0.V.D IDENTIFIER ={LETTER['A']} TWELVE WITH A TEN MILLISECOND ANALYSIS HOP AND A RATIO OF THREE =T.UW1|T.AH0|T.UW0 TWO COSTING TWO HUNDRED FORTY EUROS AND FIFTY CENTS OR SEVENTY FIVE POUNDS AND TWENTY FIVE PENCE"])
    add("passage", "Then, record the seed, check the API as well as the WAV, and run a 5 ms lookahead filter at 48 kHz.",
        "THEN =R.IH0.K.AO1.R.D|R.AH0.K.AO1.R.D THE SEED CHECK THE " + " ".join("~=" + LETTER[c] for c in "API")
        + " =AE1.Z|AH0.Z WELL =AE1.Z|AH0.Z THE =W.EY1.V AND RUN A FIVE MILLISECOND LOOKAHEAD FILTER AT FORTY EIGHT KILOHERTZ")

    # uniqueness is part of the contract
    seen: dict[str, int] = {}
    for i, c in enumerate(C):
        if c["text"] in seen:
            raise AssertionError(f"duplicate text in cases {seen[c['text']]} and {i}: {c['text']!r}")
        seen[c["text"]] = i
    return C


# ----------------------------------------------------------------------------------------------
# Oracle and matcher
# ----------------------------------------------------------------------------------------------
STRESS = "012"


def _strip(p: str) -> str:
    return p[:-1] if p[-1] in STRESS else p


class Oracle:
    def __init__(self, lexicon: dict[str, list[str]], extra: dict[str, list[list[str]]]):
        self.lex = lexicon
        self.extra = extra
        self.missing: Counter[str] = Counter()

    def item(self, tok: str) -> tuple[list[list[str]], bool]:
        """-> (alternative phone lists, stress_insensitive)."""
        loose = tok.startswith("~")
        if loose:
            tok = tok[1:]
        if tok.startswith("="):
            return [alt.split(".") for alt in tok[1:].split("|")], loose
        alts: list[list[str]] = []
        if tok in self.lex:
            alts.append(self.lex[tok])
        alts.extend(self.extra.get(tok, []))
        if not alts:
            self.missing[tok] += 1
        return alts, loose


FUNCTION_WORD_ALTS = {
    "THE": [["DH", "AH0"], ["DH", "IY0"], ["DH", "IY1"], ["DH", "AH1"]],
    "A": [["AH0"], ["EY1"]],
    "AN": [["AE1", "N"], ["AH0", "N"]],
    "TO": [["T", "UW1"], ["T", "AH0"], ["T", "UW0"], ["T", "IH0"]],
    "AND": [["AE1", "N", "D"], ["AH0", "N", "D"]],
    "OF": [["AH1", "V"], ["AH0", "V"]],
    "AT": [["AE1", "T"], ["AH0", "T"]],
    "FOR": [["F", "AO1", "R"], ["F", "ER0"]],
    "IT": [["IH1", "T"], ["IH0", "T"]],
    "IS": [["IH1", "Z"], ["IH0", "Z"]],
    "WAS": [["W", "AA1", "Z"], ["W", "AH1", "Z"], ["W", "AH0", "Z"]],
    "OR": [["AO1", "R"], ["ER0"]],
    "IN": [["IH1", "N"], ["IH0", "N"]],
    "ON": [["AA1", "N"], ["AO1", "N"]],
    "WITH": [["W", "IH1", "DH"], ["W", "IH1", "TH"], ["W", "IH0", "DH"], ["W", "IH0", "TH"]],
    "I": [["AY1"]],
    "D": [["D", "IY1"]],
    "B": [["B", "IY1"]],
}


def match(seq: list[str], items: list[tuple[list[list[str]], bool]]) -> tuple[bool, int]:
    """Backtracking exact match; returns (ok, furthest item index reached)."""
    far = 0

    def rec(i: int, k: int) -> bool:
        nonlocal far
        far = max(far, k)
        if k == len(items):
            return i == len(seq)
        alts, loose = items[k]
        for alt in alts:
            n = len(alt)
            got = seq[i:i + n]
            if len(got) != n:
                continue
            if got == alt or (loose and [_strip(p) for p in got] == [_strip(p) for p in alt]):
                if rec(i + n, k + 1):
                    return True
        return False

    return rec(0, 0), far


def cases_sha256(cases: list[dict]) -> str:
    blob = json.dumps([{k: c[k] for k in ("cat", "text", "spoken") if k in c} for c in cases], sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode()).hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", default=str(Path(__file__).resolve().parent.parent),
                    help="checkout whose python/xsr is under test")
    ap.add_argument("--lexicon", required=True)
    ap.add_argument("--out", default="")
    ap.add_argument("--rust-bin", default="", help="built `encode_jsonl` example; enables the Rust==Python check")
    ap.add_argument("--list-failures", type=int, default=12, help="failures printed per category")
    ap.add_argument("--dump-cases", default="", help="write the cases as JSONL and exit")
    args = ap.parse_args()

    cases = build_cases()
    if args.dump_cases:
        with open(args.dump_cases, "w", encoding="utf-8") as fh:
            for c in cases:
                fh.write(json.dumps(c, ensure_ascii=False) + "\n")
        print(f"{len(cases)} cases -> {args.dump_cases}")
        return 0

    sys.dont_write_bytecode = True
    sys.path.insert(0, str(Path(args.repo) / "python" / "xsr"))
    from xsr import g2p as G  # noqa: E402

    engine = G.LexiconG2P.from_tsv(args.lexicon)
    id2sym = G.ID_TO_SYM
    first_phone, vocab = G.PHONE_OFFSET, G.VOCAB_SIZE
    pt_ids = {i for i, s in enumerate(id2sym) if s.startswith("<pt_")}

    raw_lex: dict[str, list[str]] = {}
    with open(args.lexicon, encoding="utf-8") as fh:
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) == 2 and parts[0] and not parts[0].startswith("#"):
                raw_lex[parts[0]] = parts[1].split()
    oracle = Oracle(raw_lex, FUNCTION_WORD_ALTS)

    results = []
    py_ids: list[list[int]] = []
    by_cat: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for idx, c in enumerate(cases):
        ids = engine.encode(c["text"], add_edge_sil=False, v4_textplan=True)
        py_ids.append(engine.encode(c["text"], add_edge_sil=True, v4_textplan=True))
        phones = [id2sym[i] for i in ids if first_phone <= i < vocab]
        struct = [id2sym[i] for i in ids if not (first_phone <= i < vocab) and i not in pt_ids]
        ok_ph, best = False, (-1, "")
        for alt in c["spoken"]:
            toks = alt.split()
            items = [oracle.item(t) for t in toks]
            if any(not a for a, _ in items):
                continue
            ok, far = match(phones, items)
            if ok:
                ok_ph = True
                break
            if far > best[0]:
                best = (far, toks[far] if far < len(toks) else "<end>")
        ok_st = ("struct" not in c) or struct == c["struct"]
        ok = ok_ph and ok_st
        by_cat[c["cat"]][0] += int(ok)
        by_cat[c["cat"]][1] += 1
        results.append({"idx": idx, **c, "ok": ok, "ok_phones": ok_ph, "ok_struct": ok_st,
                        "got_phones": " ".join(phones), "got_struct": struct,
                        "stuck_at": None if ok_ph else best[1]})

    if oracle.missing:
        print("ORACLE ERROR: words not in the lexicon and not pinned:", dict(oracle.missing), file=sys.stderr)

    rust = None
    if args.rust_bin:
        inp = "\n".join(c["text"].replace("\n", "\\n") for c in cases) + "\n"
        proc = subprocess.run([args.rust_bin, args.lexicon, "v4"], input=inp, text=True, capture_output=True, check=True)
        lines = proc.stdout.strip().splitlines()
        if len(lines) != len(cases):
            raise SystemExit(f"Rust returned {len(lines)} lines for {len(cases)} cases")
        mism = [i for i, (ln, p) in enumerate(zip(lines, py_ids)) if [int(x) for x in ln.split()] != p]
        rust = {"equal": len(cases) - len(mism), "mismatch_idx": mism}
        for i in mism:
            results[i]["rust_ids"] = lines[i]

    n_ok = sum(r["ok"] for r in results)
    print(f"reading suite v4: {n_ok}/{len(cases)} pass ({100.0 * n_ok / len(cases):.1f}%), {len(set(c['text'] for c in cases))} unique texts")
    for cat in sorted(by_cat):
        p, t = by_cat[cat]
        print(f"  {'ok  ' if p == t else 'FAIL'} {cat:26s} {p:4d}/{t}")
    if args.list_failures:
        shown: Counter[str] = Counter()
        for r in results:
            if r["ok"] or shown[r["cat"]] >= args.list_failures:
                continue
            shown[r["cat"]] += 1
            why = f"stuck at {r['stuck_at']}" if not r["ok_phones"] else f"struct {r['got_struct']} != {r['struct']}"
            print(f"  - [{r['cat']}] {r['text']!r}: {why}\n      got: {r['got_phones']}")
    if rust is not None:
        print(f"Rust == Python (batch encode): {rust['equal']}/{len(cases)}")

    if args.out:
        receipt = {
            "suite": "eval_semiotic_v4", "n": len(cases), "passed": n_ok,
            "cases_sha256": cases_sha256(cases),
            "lexicon": args.lexicon, "repo": args.repo, "by_category": {k: {"pass": v[0], "n": v[1]} for k, v in by_cat.items()},
            "oracle_missing_words": dict(oracle.missing), "rust": rust, "results": results,
        }
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(receipt, indent=1, ensure_ascii=False))
        print(f"receipt -> {args.out}")
    bad_rust = bool(rust and rust["mismatch_idx"])
    return 0 if (n_ok == len(cases) and not oracle.missing and not bad_rust) else 1


if __name__ == "__main__":
    raise SystemExit(main())
