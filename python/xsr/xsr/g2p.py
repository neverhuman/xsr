"""Phoneme vocabulary, MFA phone+pause alignment parser, deterministic English text normalizer,
and MFA-derived lexicon + rule fallback G2P (100% parity spec with `crates/xsr-text`).

Token IDs (VOCAB_SIZE = 76):
  0: <pad>
  1: <sil>       leading / trailing silence
  2: <sp_short>  inter-word pause (30..180 ms; ',', ';', ':')
  3: <sp_long>   sentence/clause pause (> 180 ms; '.', '!', '?')
  4: <bos>
  5: <eos>
  6..75: exact 70 ARPAbet phones from `mfa_phones_train960_v1.npz` (offset = 6)
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass

import numpy as np

from xsr.audio_profile import AudioProfile, LEGACY

PAD_ID = 0
SIL_ID = 1
SP_SHORT_ID = 2
SP_LONG_ID = 3
BOS_ID = 4
EOS_ID = 5
PHONE_OFFSET = 6

SPECIAL_SYMBOLS = ("<pad>", "<sil>", "<sp_short>", "<sp_long>", "<bos>", "<eos>")

MFA_PHONES = (
    "AA0", "AA1", "AA2", "AE0", "AE1", "AE2", "AH0", "AH1", "AH2",
    "AO0", "AO1", "AO2", "AW0", "AW1", "AW2", "AY0", "AY1", "AY2",
    "B", "CH", "D", "DH", "EH0", "EH1", "EH2", "ER0", "ER1", "ER2",
    "EY0", "EY1", "EY2", "F", "G", "HH", "IH0", "IH1", "IH2",
    "IY0", "IY1", "IY2", "JH", "K", "L", "M", "N", "NG",
    "OW0", "OW1", "OW2", "OY0", "OY1", "OY2", "P", "R", "S", "SH",
    "T", "TH", "UH0", "UH1", "UH2", "UW0", "UW1", "UW2", "V", "W",
    "Y", "Z", "ZH", "spn",
)

SYMBOLS = SPECIAL_SYMBOLS + MFA_PHONES
VOCAB_SIZE = len(SYMBOLS)  # 76
SYM_TO_ID = {s: i for i, s in enumerate(SYMBOLS)}
QUESTION_ID = VOCAB_SIZE
EXCLAMATION_ID = VOCAB_SIZE + 1
PROSODY_VOCAB_SIZE = VOCAB_SIZE + 2
# XSR v3.0.0 unified boundary + breath + phrase-type tokens (78..88 -> V3_VOCAB_SIZE = 89)
B_COMMA_ID = 78
B_SEMI_ID = 79
B_ELLIPSIS_ID = 80
B_PARAGRAPH_ID = 81
BREATH_ID = 82
PT_DECL_ID = 83
PT_YN_Q_ID = 84
PT_WH_Q_ID = 85
PT_EXCL_ID = 86
PT_CONT_ID = 87
PT_UNK_ID = 88
V3_VOCAB_SIZE = 89

PAUSE_TOKENS = {",": SP_SHORT_ID, ".": SP_LONG_ID, "?": QUESTION_ID, "!": EXCLAMATION_ID}
V3_PAUSE_TOKENS = {
    ",": B_COMMA_ID,
    ";": B_SEMI_ID,
    "...": B_ELLIPSIS_ID,
    "\n\n": B_PARAGRAPH_ID,
    ".": SP_LONG_ID,
    "?": QUESTION_ID,
    "!": EXCLAMATION_ID,
}
ID_TO_SYM = [
    *SYMBOLS,
    "<question>",
    "<exclamation>",
    "<b_comma>",
    "<b_semi>",
    "<b_ellipsis>",
    "<b_paragraph>",
    "<breath>",
    "<pt_decl>",
    "<pt_yn_q>",
    "<pt_wh_q>",
    "<pt_excl>",
    "<pt_cont>",
    "<pt_unk>",
]

# Inter-phone gap thresholds (100 Hz frames = 10 ms units).
SHORT_PAUSE_MIN_FRAMES = 3   # 30 ms
LONG_PAUSE_MIN_FRAMES = 18   # 180 ms


class MfaPhoneStore:
    """Fast memory-mapped reader for `/mnt/xbabe3-external/jsr/h48-latency/data/mfa_train960_v1/mfa_phones_train960_v1.npz`."""

    def __init__(self, npz_path: str):
        z = np.load(npz_path, allow_pickle=False)
        inv = tuple(str(x) for x in z["phone_inventory"])
        if inv != MFA_PHONES:
            raise ValueError(f"MFA phone inventory mismatch: got {len(inv)} symbols")
        uids = z["uids"]
        self.index = {u.decode("ascii"): i for i, u in enumerate(uids)}
        self.offsets = z["phone_offsets"]
        self.phone_id = z["phone_id"]
        self.start_ms = z["phone_start_ms"]
        self.end_ms = z["phone_end_ms"]
        self.phone_word = z["phone_word"]

    def __contains__(self, uid: str) -> bool:
        return uid in self.index

    def __len__(self) -> int:
        return len(self.index)

    def aligned_tokens_and_durations(
        self, uid: str, n_mel_frames: int, *, profile: AudioProfile = LEGACY,
        punctuation_text: str | None = None,
    ) -> tuple[np.ndarray, np.ndarray] | None:
        """Convert MFA phone timestamps for `uid` into exact (token_ids, dur_100) whose
        durations sum strictly to `n_mel_frames` (100 Hz, 10 ms units).

        Explicitly inserts `<sil>` at edges and `<sp_short>`/`<sp_long>` at inter-phone gaps
        >= 30 ms so the TTS model learns natural pauses even from punctuation-free LibriSpeech.
        """
        idx = self.index.get(uid)
        if idx is None or n_mel_frames <= 0:
            return None
        lo = int(self.offsets[idx])
        hi = int(self.offsets[idx + 1])
        if hi <= lo:
            return None

        pids = self.phone_id[lo:hi]
        s_ms = self.start_ms[lo:hi].astype(np.int64)
        e_ms = self.end_ms[lo:hi].astype(np.int64)

        tokens: list[int] = []
        durs: list[int] = []
        cursor = 0
        short_gap = profile.frame_at_ms(30)
        long_gap = profile.frame_at_ms(180)
        word_ids = self.phone_word[lo:hi].tolist()
        cues = {}
        if punctuation_text:
            word = -1
            for token in normalize_text_tokens(punctuation_text, punctuation_prosody=True):
                if token in PAUSE_TOKENS:
                    if word >= 0:
                        cues.setdefault(word, PAUSE_TOKENS[token])
                else:
                    word += 1
            # MFA word indices refer to its input transcript. Skip ambiguous cue mapping.
            if set(w for w in word_ids if w >= 0) != set(range(word + 1)):
                cues.clear()

        previous_word = -1
        for p, sm, em, word in zip(pids.tolist(), s_ms.tolist(), e_ms.tolist(), word_ids, strict=True):
            sf = max(cursor, min(n_mel_frames, profile.frame_at_ms(sm)))
            ef = max(sf, min(n_mel_frames, profile.frame_at_ms(em)))
            cue = cues.get(previous_word) if previous_word != word else None
            previous_word = word
            if cue is not None:
                tokens.append(cue)
                durs.append(sf - cursor)
                cursor = sf
            gap = sf - cursor
            if gap > 0:
                if not tokens:
                    tokens.append(SIL_ID)
                    durs.append(gap)
                elif gap >= long_gap:
                    tokens.append(SP_LONG_ID)
                    durs.append(gap)
                elif gap >= short_gap:
                    tokens.append(SP_SHORT_ID)
                    durs.append(gap)
                else:
                    # Absorb sub-30 ms gap into previous phone to avoid spurious tiny pause tokens.
                    durs[-1] += gap
                cursor = sf

            dur = ef - cursor
            if dur <= 0:
                # Guarantee every spoken phone gets at least 1 frame (10 ms) if budget remains.
                if cursor < n_mel_frames:
                    dur = 1
                else:
                    continue
            tokens.append(PHONE_OFFSET + p)
            durs.append(dur)
            cursor += dur

        rem = n_mel_frames - cursor
        cue = cues.get(previous_word)
        if cue is not None:
            tokens.append(cue)
            cue_frames = min(short_gap, rem)
            durs.append(cue_frames)
            rem -= cue_frames
        if rem > 0:
            tokens.append(SIL_ID)
            durs.append(rem)

        if not tokens:
            return None
        # Final safety adjustment (sum(durs) == n_mel_frames guaranteed).
        total = sum(durs)
        if total != n_mel_frames:
            durs[-1] += n_mel_frames - total
            if durs[-1] <= 0:
                return None

        return np.asarray(tokens, dtype=np.int64), np.asarray(durs, dtype=np.int64)

    def word_phones(self, uid: str) -> list[tuple[int, list[int]]]:
        """Return [(word_idx, [mfa_phone_ids...]), ...] for lexicon extraction."""
        idx = self.index.get(uid)
        if idx is None:
            return []
        lo, hi = int(self.offsets[idx]), int(self.offsets[idx + 1])
        pids = self.phone_id[lo:hi].tolist()
        wids = self.phone_word[lo:hi].tolist()
        out: list[tuple[int, list[int]]] = []
        for p, w in zip(pids, wids, strict=True):
            if w < 0:
                continue
            if out and out[-1][0] == w:
                out[-1][1].append(p)
            else:
                out.append((w, [p]))
        return out


# ---------------------------------------------------------------------------
# Deterministic English Text Normalizer & Lexicon + Rule Fallback G2P
# (100% mirrored in `crates/xsr-text/src/lib.rs`)
# ---------------------------------------------------------------------------

_ONES = (
    "ZERO", "ONE", "TWO", "THREE", "FOUR", "FIVE", "SIX", "SEVEN", "EIGHT", "NINE",
    "TEN", "ELEVEN", "TWELVE", "THIRTEEN", "FOURTEEN", "FIFTEEN", "SIXTEEN",
    "SEVENTEEN", "EIGHTEEN", "NINETEEN",
)
_ORD_ONES = (
    "ZEROTH", "FIRST", "SECOND", "THIRD", "FOURTH", "FIFTH", "SIXTH", "SEVENTH", "EIGHTH", "NINTH",
    "TENTH", "ELEVENTH", "TWELFTH", "THIRTEENTH", "FOURTEENTH", "FIFTEENTH", "SIXTEENTH",
    "SEVENTEENTH", "EIGHTEENTH", "NINETEENTH",
)
_TENS = ("", "", "TWENTY", "THIRTY", "FORTY", "FIFTY", "SIXTY", "SEVENTY", "EIGHTY", "NINETY")
_ORD_TENS = ("", "", "TWENTIETH", "THIRTIETH", "FORTIETH", "FIFTIETH", "SIXTIETH", "SEVENTIETH", "EIGHTIETH", "NINETIETH")
_ABBREV = {
    "MR": "MISTER", "MRS": "MISSUS", "MS": "MIZ", "DR": "DOCTOR",
    "ST": "SAINT", "JR": "JUNIOR", "SR": "SENIOR", "PROF": "PROFESSOR",
    "VS": "VERSUS", "ETC": "ET CETERA",
}
_LETTER_PHONES: dict[str, tuple[str, ...]] = {
    "A": ("EY1",), "B": ("B", "IY1"), "C": ("S", "IY1"), "D": ("D", "IY1"),
    "E": ("IY1",), "F": ("EH1", "F"), "G": ("JH", "IY1"), "H": ("EY1", "CH"),
    "I": ("AY1",), "J": ("JH", "EY1"), "K": ("K", "EY1"), "L": ("EH1", "L"),
    "M": ("EH1", "M"), "N": ("EH1", "N"), "O": ("OW1",), "P": ("P", "IY1"),
    "Q": ("K", "Y", "UW1"), "R": ("AA1", "R"), "S": ("EH1", "S"), "T": ("T", "IY1"),
    "U": ("Y", "UW1"), "V": ("V", "IY1"), "W": ("D", "AH1", "B", "AH0", "L", "Y", "UW0"),
    "X": ("EH1", "K", "S"), "Y": ("W", "AY1"), "Z": ("Z", "IY1"),
}
_KNOWN_ACRONYMS = {
    "AM", "PM", "OK", "TV", "CEO", "CTO", "CFO", "PDF", "USB", "LED", "LCD",
    "GPS", "DNA", "RNA", "FAQ", "SLA", "KPI", "MOS", "WER", "RTF", "HND",
    "HSI", "FFT", "STFT", "HPF", "LPF", "DSP", "PCM", "FLAC", "WAV", "MP3",
    "CPU", "GPU", "TPU", "NPU", "API", "TTS", "ASR", "XSR", "JSR", "SSH",
    "TCP", "UDP", "DNS", "TLS", "SSL", "VPN", "HTTP", "HTTPS", "JSON", "YAML",
    "HTML", "CSS", "XML", "SDK", "IDE", "RAM", "ROM", "VRAM", "SSD", "HDD",
    "NVME", "SQL", "URL", "CLI", "TUI", "GUI", "LLM", "MFA", "ISA", "SIMD",
    "AVX", "NEON", "ULP", "IEEE", "ITU", "EBU", "UI", "UX", "OS", "IO",
    "AI", "ML", "NLP", "RL", "PR", "CI", "CD", "QA", "ID", "IP", "VIP",
    "USA", "UK", "US", "EU", "UN", "BBC", "CNN", "NASA", "FBI", "CIA",
    "DIY", "ETA", "ASAP", "FYI", "TBD", "TBA", "PTO", "HR",
}

_BUILTIN_MODERN: dict[str, tuple[str, ...]] = {
    "SOFTWARE": ("S", "AO1", "F", "T", "W", "EH2", "R"),
    "HARDWARE": ("HH", "AA1", "R", "D", "W", "EH2", "R"),
    "INTERNET": ("IH1", "N", "T", "ER0", "N", "EH2", "T"),
    "EMAIL": ("IY1", "M", "EY2", "L"),
    "ONLINE": ("AO1", "N", "L", "AY2", "N"),
    "OFFLINE": ("AO1", "F", "L", "AY2", "N"),
    "VIDEO": ("V", "IH1", "D", "IY0", "OW0"),
    "AUDIO": ("AO1", "D", "IY0", "OW0"),
    "DIGITAL": ("D", "IH1", "JH", "IH0", "T", "AH0", "L"),
    "OKAY": ("OW2", "K", "EY1"),
    "HELLO": ("HH", "AH0", "L", "OW1"),
    "PYTHON": ("P", "AY1", "TH", "AA0", "N"),
    "RUST": ("R", "AH1", "S", "T"),
    "LINUX": ("L", "IH1", "N", "AH0", "K", "S"),
    "GITHUB": ("G", "IH1", "T", "HH", "AH2", "B"),
    "SERVER": ("S", "ER1", "V", "ER0"),
    "CLIENT": ("K", "L", "AY1", "AH0", "N", "T"),
    "BROWSER": ("B", "R", "AW1", "Z", "ER0"),
    "DATABASE": ("D", "EY1", "T", "AH0", "B", "EY2", "S"),
    "ALGORITHM": ("AE1", "L", "G", "ER0", "IH2", "DH", "AH0", "M"),
    "NEURAL": ("N", "UH1", "R", "AH0", "L"),
    "SYNTHESIS": ("S", "IH1", "N", "TH", "AH0", "S", "IH0", "S"),
    "STREAMING": ("S", "T", "R", "IY1", "M", "IH0", "NG"),
    "LATENCY": ("L", "EY1", "T", "AH0", "N", "S", "IY0"),
    "BENCHMARK": ("B", "EH1", "N", "CH", "M", "AA2", "R", "K"),
    "KILOHERTZ": ("K", "IH1", "L", "AH0", "HH", "ER2", "T", "S"),
    "MEGAHERTZ": ("M", "EH1", "G", "AH0", "HH", "ER2", "T", "S"),
    "GIGAHERTZ": ("G", "IH1", "G", "AH0", "HH", "ER2", "T", "S"),
    "HERTZ": ("HH", "ER1", "T", "S"),
    "MILLISECOND": ("M", "IH1", "L", "IH0", "S", "EH2", "K", "AH0", "N", "D"),
    "MILLISECONDS": ("M", "IH1", "L", "IH0", "S", "EH2", "K", "AH0", "N", "D", "Z"),
    "MICROSECOND": ("M", "AY1", "K", "R", "OW0", "S", "EH2", "K", "AH0", "N", "D"),
    "MICROSECONDS": ("M", "AY1", "K", "R", "OW0", "S", "EH2", "K", "AH0", "N", "D", "Z"),
    "NANOSECOND": ("N", "AE1", "N", "OW0", "S", "EH2", "K", "AH0", "N", "D"),
    "NANOSECONDS": ("N", "AE1", "N", "OW0", "S", "EH2", "K", "AH0", "N", "D", "Z"),
    "DECIBEL": ("D", "EH1", "S", "AH0", "B", "EH2", "L"),
    "DECIBELS": ("D", "EH1", "S", "AH0", "B", "EH2", "L", "Z"),
    "MILLIWATT": ("M", "IH1", "L", "IH0", "W", "AA2", "T"),
    "MILLIWATTS": ("M", "IH1", "L", "IH0", "W", "AA2", "T", "S"),
    "KILOWATT": ("K", "IH1", "L", "AH0", "W", "AA2", "T"),
    "KILOWATTS": ("K", "IH1", "L", "AH0", "W", "AA2", "T", "S"),
    "KILOBYTE": ("K", "IH1", "L", "AH0", "B", "AY2", "T"),
    "KILOBYTES": ("K", "IH1", "L", "AH0", "B", "AY2", "T", "S"),
    "MEGABYTE": ("M", "EH1", "G", "AH0", "B", "AY2", "T"),
    "MEGABYTES": ("M", "EH1", "G", "AH0", "B", "AY2", "T", "S"),
    "GIGABYTE": ("G", "IH1", "G", "AH0", "B", "AY2", "T"),
    "GIGABYTES": ("G", "IH1", "G", "AH0", "B", "AY2", "T", "S"),
    "TERABYTE": ("T", "EH1", "R", "AH0", "B", "AY2", "T"),
    "TERABYTES": ("T", "EH1", "R", "AH0", "B", "AY2", "T", "S"),
    "CELSIUS": ("S", "EH1", "L", "S", "IY0", "AH0", "S"),
    "FAHRENHEIT": ("F", "AE1", "R", "AH0", "N", "HH", "AY2", "T"),
    "PODCAST": ("P", "AA1", "D", "K", "AE2", "S", "T"),
    "BLUETOOTH": ("B", "L", "UW1", "T", "UW2", "TH"),
    "WIFI": ("W", "AY1", "F", "AY2"),
    "LAPTOP": ("L", "AE1", "P", "T", "AA2", "P"),
    "SMARTPHONE": ("S", "M", "AA1", "R", "T", "F", "OW2", "N"),
    "CLOUD": ("K", "L", "AW1", "D"),
    "PIXEL": ("P", "IH1", "K", "S", "AH0", "L"),
    "RENDER": ("R", "EH1", "N", "D", "ER0"),
    "KERNEL": ("K", "ER1", "N", "AH0", "L"),
    "TENSOR": ("T", "EH1", "N", "S", "ER0"),
    "CACHE": ("K", "AE1", "SH"),
    "PROXY": ("P", "R", "AA1", "K", "S", "IY0"),
    "BINARY": ("B", "AY1", "N", "EH2", "R", "IY0"),
    "COMPILER": ("K", "AH0", "M", "P", "AY1", "L", "ER0"),
    "RUNTIME": ("R", "AH1", "N", "T", "AY2", "M"),
    "VEE": ("V", "IY1"),
    "LUFS": ("L", "AH1", "F", "S"),
    "JSON": ("JH", "EY1", "S", "AA2", "N"),
    "WIFI'S": ("W", "AY1", "F", "AY2", "Z"),
    "O'CLOCK": ("AH0", "K", "L", "AA1", "K"),
}

_POST_NUM_UNITS: dict[str, tuple[str, str]] = {
    "ms": ("MILLISECOND", "MILLISECONDS"), "MS": ("MILLISECOND", "MILLISECONDS"),
    "us": ("MICROSECOND", "MICROSECONDS"), "µs": ("MICROSECOND", "MICROSECONDS"), "μs": ("MICROSECOND", "MICROSECONDS"),
    "ns": ("NANOSECOND", "NANOSECONDS"),
    "s": ("SECOND", "SECONDS"), "sec": ("SECOND", "SECONDS"), "secs": ("SECOND", "SECONDS"),
    "Hz": ("HERTZ", "HERTZ"), "hz": ("HERTZ", "HERTZ"), "HZ": ("HERTZ", "HERTZ"),
    "kHz": ("KILOHERTZ", "KILOHERTZ"), "khz": ("KILOHERTZ", "KILOHERTZ"), "KHZ": ("KILOHERTZ", "KILOHERTZ"),
    "MHz": ("MEGAHERTZ", "MEGAHERTZ"), "mhz": ("MEGAHERTZ", "MEGAHERTZ"), "MHZ": ("MEGAHERTZ", "MEGAHERTZ"),
    "GHz": ("GIGAHERTZ", "GIGAHERTZ"), "ghz": ("GIGAHERTZ", "GIGAHERTZ"), "GHZ": ("GIGAHERTZ", "GIGAHERTZ"),
    "dB": ("DECIBEL", "DECIBELS"), "db": ("DECIBEL", "DECIBELS"), "DB": ("DECIBEL", "DECIBELS"),
    "dBFS": ("DECIBELS FULL SCALE", "DECIBELS FULL SCALE"), "dbfs": ("DECIBELS FULL SCALE", "DECIBELS FULL SCALE"),
    "dBTP": ("DECIBELS TRUE PEAK", "DECIBELS TRUE PEAK"), "dbtp": ("DECIBELS TRUE PEAK", "DECIBELS TRUE PEAK"),
    "mW": ("MILLIWATT", "MILLIWATTS"), "mw": ("MILLIWATT", "MILLIWATTS"),
    "W": ("WATT", "WATTS"), "kW": ("KILOWATT", "KILOWATTS"), "kw": ("KILOWATT", "KILOWATTS"),
    "KB": ("KILOBYTE", "KILOBYTES"), "kB": ("KILOBYTE", "KILOBYTES"),
    "MB": ("MEGABYTE", "MEGABYTES"), "GB": ("GIGABYTE", "GIGABYTES"), "TB": ("TERABYTE", "TERABYTES"),
    "mm": ("MILLIMETER", "MILLIMETERS"), "cm": ("CENTIMETER", "CENTIMETERS"), "km": ("KILOMETER", "KILOMETERS"),
    "mg": ("MILLIGRAM", "MILLIGRAMS"), "kg": ("KILOGRAM", "KILOGRAMS"),
    "mph": ("MILES PER HOUR", "MILES PER HOUR"), "MPH": ("MILES PER HOUR", "MILES PER HOUR"),
    "fps": ("FRAMES PER SECOND", "FRAMES PER SECOND"), "FPS": ("FRAMES PER SECOND", "FRAMES PER SECOND"),
    "xRT": ("TIMES REAL TIME", "TIMES REAL TIME"), "XRT": ("TIMES REAL TIME", "TIMES REAL TIME"),
}

_WH_WORDS = {"WHO", "WHAT", "WHERE", "WHEN", "WHY", "HOW", "WHICH", "WHOSE", "WHOM"}
_YN_AUX = {
    "IS", "ARE", "AM", "WAS", "WERE", "DO", "DOES", "DID", "CAN", "COULD",
    "WILL", "WOULD", "SHALL", "SHOULD", "HAVE", "HAS", "HAD", "MAY", "MIGHT",
    "ISN'T", "AREN'T", "WASN'T", "WEREN'T", "DON'T", "DOESN'T", "DIDN'T",
    "CAN'T", "COULDN'T", "WON'T", "WOULDN'T", "HAVEN'T", "HASN'T",
}


def classify_clause_phrase_type(clause_words: list[str], end_punct: str | None) -> int:
    first = clause_words[0] if clause_words else ""
    if end_punct == "?":
        if first in _WH_WORDS:
            return PT_WH_Q_ID
        if first in _YN_AUX or not any(w in _WH_WORDS for w in clause_words):
            return PT_YN_Q_ID
        return PT_WH_Q_ID
    if end_punct == "!":
        return PT_EXCL_ID
    if end_punct in (",", ";", "..."):
        return PT_CONT_ID
    if end_punct in (".", "\n\n", None):
        return PT_DECL_ID
    return PT_UNK_ID


def int_to_words(n: int) -> str:
    if n < 0:
        return "MINUS " + int_to_words(-n)
    if n < 20:
        return _ONES[n]
    if n < 100:
        t, r = divmod(n, 10)
        return _TENS[t] if r == 0 else f"{_TENS[t]} {_ONES[r]}"
    if n < 1000:
        h, r = divmod(n, 100)
        return f"{_ONES[h]} HUNDRED" if r == 0 else f"{_ONES[h]} HUNDRED {int_to_words(r)}"
    if n < 1_000_000:
        th, r = divmod(n, 1000)
        return f"{int_to_words(th)} THOUSAND" if r == 0 else f"{int_to_words(th)} THOUSAND {int_to_words(r)}"
    if n < 1_000_000_000:
        m, r = divmod(n, 1_000_000)
        return f"{int_to_words(m)} MILLION" if r == 0 else f"{int_to_words(m)} MILLION {int_to_words(r)}"
    return " ".join(_ONES[int(ch)] for ch in str(n))


def ordinal_to_words(n: int) -> str:
    if n < 20:
        return _ORD_ONES[n]
    if n < 100:
        t, r = divmod(n, 10)
        return _ORD_TENS[t] if r == 0 else f"{_TENS[t]} {_ORD_ONES[r]}"
    if n < 1000:
        h, r = divmod(n, 100)
        return f"{_ONES[h]} HUNDREDTH" if r == 0 else f"{_ONES[h]} HUNDRED {ordinal_to_words(r)}"
    return int_to_words(n)


def year_to_words(y: int) -> str:
    hi, lo = divmod(y, 100)
    if lo == 0:
        return int_to_words(y)
    if y >= 2000 and lo < 10:
        return f"TWO THOUSAND {_ONES[lo]}"
    if lo < 10:
        return f"{int_to_words(hi)} OH {_ONES[lo]}"
    return f"{int_to_words(hi)} {int_to_words(lo)}"


def _parse_int_with_commas(chars: str, i: int) -> tuple[int, int, bool]:
    n = len(chars)
    digits = []
    has_comma = False
    while i < n:
        if chars[i].isdigit():
            digits.append(chars[i])
            i += 1
        elif chars[i] == "," and i + 3 < n and chars[i + 1 : i + 4].isdigit():
            has_comma = True
            i += 1
        else:
            break
    return int("".join(digits)), i, has_comma


def _try_consume_unit(s: str, i: int, plural: bool, out: list[str]) -> int:
    n = len(s)
    j = i
    if j < n and s[j] == " ":
        j += 1
    if j < n and s[j] == "\u00b0":
        j += 1
        if j < n and s[j] == " ":
            j += 1
        if j < n and s[j].upper() in ("C", "F") and (j + 1 == n or not (s[j + 1].isascii() and s[j + 1].isalpha())):
            out.append("DEGREES" if plural else "DEGREE")
            out.append("CELSIUS" if s[j].upper() == "C" else "FAHRENHEIT")
            return j + 1
        return i
    if i < n and s[i] in ("x", "X", "\u00d7") and (i + 1 == n or not (s[i + 1].isascii() and s[i + 1].isalpha())):
        out.append("TIMES")
        return i + 1
    ustart = j
    while j < n and ((s[j].isascii() and s[j].isalpha()) or s[j] in ("\u00b5", "\u03bc")):
        j += 1
    if j > ustart:
        raw = s[ustart:j]
        if raw == "Ms" and j < n and s[j] == ".":
            return i
        if raw in _POST_NUM_UNITS:
            sg, pl = _POST_NUM_UNITS[raw]
            out.extend((pl if plural else sg).split())
            return j
    return i


def normalize_text_tokens(text: str, punctuation_prosody: bool = False, *, v3_mode: bool = False) -> list[str]:
    """Normalize English text into uppercase words and canonical pause markers.
    100% mirrored in `crates/xsr-text/src/lib.rs`.
    """
    if v3_mode:
        punctuation_prosody = True
    s = text.replace("\u2019", "'").replace("\u2018", "'")
    n = len(s)
    out: list[str] = []
    i = 0
    while i < n:
        c = s[i]
        # Paragraph break: blank line
        if c == "\n":
            j = i + 1
            while j < n and s[j] in (" ", "\t", "\r"):
                j += 1
            if j < n and s[j] == "\n":
                while j < n and s[j] in (" ", "\t", "\r", "\n"):
                    j += 1
                if v3_mode and out:
                    out.append("\n\n")
                i = j
                continue
            i += 1
            continue

        # Ellipsis: "..." or '…'
        if c == "\u2026" or (c == "." and i + 2 < n and s[i + 1] == "." and s[i + 2] == "."):
            if c == "\u2026":
                i += 1
            else:
                while i < n and s[i] == ".":
                    i += 1
            out.append("..." if v3_mode else ",")
            continue

        if c == "\u00b1":
            out.extend(["PLUS", "OR", "MINUS"])
            i += 1
            continue

        # Currency: $42 or $1,250.50
        if c == "$" and i + 1 < n and s[i + 1].isdigit():
            i += 1
            dollars, i, _ = _parse_int_with_commas(s, i)
            out.extend(int_to_words(dollars).split())
            out.append("DOLLAR" if dollars == 1 else "DOLLARS")
            if i + 1 < n and s[i] == "." and s[i + 1].isdigit():
                i += 1
                fstart = i
                while i < n and s[i].isdigit():
                    i += 1
                fstr = s[fstart:i]
                if len(fstr) <= 2:
                    cents = int(fstr.ljust(2, "0"))
                    if cents > 0:
                        out.append("AND")
                        out.extend(int_to_words(cents).split())
                        out.append("CENT" if cents == 1 else "CENTS")
                else:
                    out.append("POINT")
                    for dch in fstr:
                        out.append(_ONES[int(dch)])
            continue

        # Signed negative number: -3.5°C, -16 dB
        if c in ("-", "\u2212") and i + 1 < n and s[i + 1].isdigit() and (i == 0 or not s[i - 1].isalnum()):
            out.append("MINUS")
            i += 1
            continue

        # Alphabetic word (with optional internal apostrophe)
        if c.isascii() and c.isalpha():
            start = i
            i += 1
            while i < n and s[i].isascii() and s[i].isalpha():
                i += 1
            if i + 1 < n and s[i] == "'" and s[i + 1].isascii() and s[i + 1].isalpha():
                i += 1
                while i < n and s[i].isascii() and s[i].isalpha():
                    i += 1
            raw_word = s[start:i]
            u = raw_word.upper()
            if punctuation_prosody and u == "V" and i < n and s[i].isdigit():
                if not out or out[-1] != "VERSION":
                    if out and out[-1] in _KNOWN_ACRONYMS:
                        out.append(",")
                    out.append("VEE")
            elif raw_word == "ms":
                out.append("MILLISECONDS")
            elif u in _ABBREV:
                out.extend(_ABBREV[u].split())
                if i < n and s[i] == "." and u != "ETC":
                    i += 1
            else:
                out.append(u)
            continue

        # Numbers, times, semver, decimals, ordinals, years, percentages, units
        if c.isdigit():
            val, i, has_comma = _parse_int_with_commas(s, i)
            if (
                not has_comma
                and val <= 24
                and i + 2 < n
                and s[i] == ":"
                and s[i + 1].isdigit()
                and s[i + 2].isdigit()
                and (i + 3 == n or not s[i + 3].isdigit())
            ):
                mins = int(s[i + 1 : i + 3])
                i += 3
                out.extend(int_to_words(val).split())
                if mins == 0:
                    k = i + (1 if i < n and s[i] == " " else 0)
                    has_ampm = (
                        k + 1 < n
                        and s[k].upper() in ("A", "P")
                        and (s[k + 1].upper() == "M" or (k + 2 < n and s[k + 1] == "." and s[k + 2].upper() == "M"))
                    )
                    if not has_ampm:
                        out.append("O'CLOCK")
                elif mins < 10:
                    out.extend(["OH", _ONES[mins]])
                else:
                    out.extend(int_to_words(mins).split())
                k = i + (1 if i < n and s[i] == " " else 0)
                if k + 1 < n and s[k].upper() in ("A", "P"):
                    ap = s[k].upper()
                    if s[k + 1].upper() == "M" and (k + 2 == n or not (s[k + 2].isascii() and s[k + 2].isalpha())):
                        out.append("AM" if ap == "A" else "PM")
                        i = k + 2
                    elif k + 2 < n and s[k + 1] == "." and s[k + 2].upper() == "M":
                        out.append("AM" if ap == "A" else "PM")
                        i = k + 3
                        if i < n and s[i] == ".":
                            i += 1
                continue

            is_plural = val != 1
            if i + 1 < n and s[i] == "." and s[i + 1].isdigit():
                out.extend(int_to_words(val).split())
                while i + 1 < n and s[i] == "." and s[i + 1].isdigit():
                    i += 1
                    fstart = i
                    while i < n and s[i].isdigit():
                        i += 1
                    out.append("POINT")
                    for dch in s[fstart:i]:
                        out.append(_ONES[int(dch)])
                is_plural = True
            elif (
                i + 2 <= n
                and s[i : i + 2].upper() in ("ST", "ND", "RD", "TH")
                and (i + 2 == n or not (s[i + 2].isascii() and s[i + 2].isalpha()))
            ):
                i += 2
                out.extend(ordinal_to_words(val).split())
                is_plural = False
            elif not has_comma and 1900 <= val <= 2099:
                out.extend(year_to_words(val).split())
            else:
                out.extend(int_to_words(val).split())
            if i < n and s[i] == "%":
                i += 1
                out.append("PERCENT")
            else:
                i = _try_consume_unit(s, i, is_plural, out)
            continue

        if c == "-":
            if i + 1 < n and s[i + 1] == "-":
                out.append(";" if v3_mode else ",")
                i += 2
                continue
            prev_alpha = i > 0 and s[i - 1].isascii() and s[i - 1].isalpha()
            next_alpha = i + 1 < n and s[i + 1].isascii() and s[i + 1].isalpha()
            if not (prev_alpha and next_alpha):
                out.append(",")
            i += 1
            continue

        if c in (".", "!", "?"):
            out.append(c if punctuation_prosody else ".")
            i += 1
        elif c in (";", ":", "\u2014", "\u2013"):
            out.append(";" if v3_mode else ",")
            i += 1
        elif c == ",":
            out.append(",")
            i += 1
        else:
            i += 1
    return out


# Deterministic grapheme-to-phoneme fallback rules for OOV words (exact mirror in Rust).
_DIGRAPH_RULES: list[tuple[str, tuple[str, ...]]] = [
    ("TION", ("SH", "AH0", "N")),
    ("SION", ("ZH", "AH0", "N")),
    ("IGHT", ("AY1", "T")),
    ("OUGH", ("OW1",)),
    ("OUS", ("AH0", "S")),
    ("TCH", ("CH",)),
    ("DGE", ("JH",)),
    ("SH", ("SH",)),
    ("CH", ("CH",)),
    ("TH", ("TH",)),
    ("PH", ("F",)),
    ("WH", ("W",)),
    ("NG", ("NG",)),
    ("CK", ("K",)),
    ("QU", ("K", "W")),
    ("EE", ("IY1",)),
    ("EA", ("IY1",)),
    ("OO", ("UW1",)),
    ("AI", ("EY1",)),
    ("AY", ("EY1",)),
    ("OI", ("OY1",)),
    ("OY", ("OY1",)),
    ("OU", ("AW1",)),
    ("OW", ("OW1",)),
    ("AU", ("AO1",)),
    ("AW", ("AO1",)),
    ("AR", ("AA1", "R")),
    ("ER", ("ER0",)),
    ("IR", ("ER1",)),
    ("OR", ("AO1", "R")),
    ("UR", ("ER1",)),
]

_CHAR_RULES: dict[str, tuple[str, ...]] = {
    "A": ("AE1",), "B": ("B",), "C": ("K",), "D": ("D",), "E": ("EH1",),
    "F": ("F",), "G": ("G",), "H": ("HH",), "I": ("IH1",), "J": ("JH",),
    "K": ("K",), "L": ("L",), "M": ("M",), "N": ("N",), "O": ("AA1",),
    "P": ("P",), "Q": ("K",), "R": ("R",), "S": ("S",), "T": ("T",),
    "U": ("AH1",), "V": ("V",), "W": ("W",), "X": ("K", "S"), "Y": ("Y",),
    "Z": ("Z",),
}


def fallback_g2p_word(word: str) -> list[int]:
    """Context-sensitive deterministic rule-based OOV G2P (exact mirror in Rust)."""
    w = re.sub(r"[^A-Z]", "", word.upper())
    if not w:
        return []
    if w in _BUILTIN_MODERN:
        return [SYM_TO_ID[p] for p in _BUILTIN_MODERN[w] if p in SYM_TO_ID]
    # Spell out known tech/uppercase acronyms (CPU, API, TTS, XSR, ...)
    if w in _KNOWN_ACRONYMS:
        ps_acr: list[str] = []
        for ch in w:
            ps_acr.extend(_LETTER_PHONES.get(ch, ()))
        return [SYM_TO_ID[p] for p in ps_acr if p in SYM_TO_ID]

    phones: list[str] = []
    i = 0
    n = len(w)
    # Initial silent-consonant digraphs
    if w.startswith("KN") and n > 2:
        phones.append("N")
        i = 2
    elif w.startswith("WR") and n > 2:
        phones.append("R")
        i = 2
    elif w.startswith("GN") and n > 2:
        phones.append("N")
        i = 2
    elif w.startswith("PS") and n > 2:
        phones.append("S")
        i = 2

    while i < n:
        # Silent trailing E for words longer than 2 letters.
        if i == n - 1 and w[i] == "E" and n > 2 and phones:
            i += 1
            continue
        # Trailing silent B after M (e.g. LAMB, THUMB)
        if i == n - 1 and w[i] == "B" and i > 0 and w[i - 1] == "M":
            i += 1
            continue
        # Silent GH after vowel (e.g. THROUGH, HIGH)
        if w.startswith("GH", i) and i > 0 and w[i - 1] in "AEIOU":
            i += 2
            continue
        matched = False
        for pat, ps in _DIGRAPH_RULES:
            if w.startswith(pat, i):
                phones.extend(ps)
                i += len(pat)
                matched = True
                break
        if not matched:
            # Collapse double consonants.
            if i + 1 < n and w[i] == w[i + 1] and w[i] not in "AEIOU":
                i += 1
                continue
            ch = w[i]
            nxt = w[i + 1] if i + 1 < n else ""
            if ch == "C" and nxt in ("E", "I", "Y"):
                phones.append("S")
            elif ch == "G" and nxt in ("E", "I", "Y"):
                phones.append("JH")
            elif ch == "Y" and i == n - 1 and n > 2:
                phones.append("IY0")
            else:
                phones.extend(_CHAR_RULES.get(ch, ()))
            i += 1
    # Hard "No Vowel, No Word" invariant
    if not any(p and p[-1] in "012" for p in phones):
        phones = []
        for ch in w:
            phones.extend(_LETTER_PHONES.get(ch, ()))
    return [SYM_TO_ID[p] for p in phones if p in SYM_TO_ID]


_BRIT_TO_US: tuple[tuple[str, str], ...] = (
    ("ISATION", "IZATION"),
    ("ISED", "IZED"),
    ("ISING", "IZING"),
    ("ISE", "IZE"),
    ("OURS", "ORS"),
    ("OUR", "OR"),
    ("TRE", "TER"),
)

_VOICELESS_END = {SYM_TO_ID[p] for p in ("P", "T", "K", "F", "TH", "S", "SH", "CH")}
_SIBILANT_END = {SYM_TO_ID[p] for p in ("S", "Z", "SH", "ZH", "CH", "JH")}
_TD_END = {SYM_TO_ID["T"], SYM_TO_ID["D"]}

_MORPH_SUFFIXES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("IZATION", ("AH0", "Z", "EY1", "SH", "AH0", "N")),
    ("ISATION", ("AH0", "Z", "EY1", "SH", "AH0", "N")),
    ("ENCY", ("AH0", "N", "S", "IY0")),
    ("ANCY", ("AH0", "N", "S", "IY0")),
    ("NESS", ("N", "AH0", "S")),
    ("MENT", ("M", "AH0", "N", "T")),
    ("ABLE", ("AH0", "B", "AH0", "L")),
    ("LESS", ("L", "AH0", "S")),
    ("FUL", ("F", "AH0", "L")),
    ("ITY", ("IH0", "T", "IY0")),
    ("IVE", ("IH0", "V")),
    ("ING", ("IH0", "NG")),
    ("EST", ("IH0", "S", "T")),
    ("LY", ("L", "IY0")),
    ("ER", ("ER0",)),
)


def _lookup_with_morphology(lex: dict[str, list[int]], tok: str) -> list[int] | None:
    """Resolve OOV words via builtin modern dict, British->US spelling, suffix composition, & compound split."""
    if tok in _BUILTIN_MODERN:
        return [SYM_TO_ID[p] for p in _BUILTIN_MODERN[tok] if p in SYM_TO_ID]
    if tok in lex:
        return lex[tok]
    # 1. British -> American spelling variant
    for brit, us in _BRIT_TO_US:
        if len(tok) > len(brit) + 2 and tok.endswith(brit):
            cand = tok[: -len(brit)] + us
            if cand in lex:
                return lex[cand]
    # 2. Possessive / plural / past-tense inflections
    if tok.endswith("'S") and len(tok) > 3 and tok[:-2] in lex:
        stem = lex[tok[:-2]]
        last = stem[-1]
        if last in _SIBILANT_END:
            return stem + [SYM_TO_ID["IH0"], SYM_TO_ID["Z"]]
        if last in _VOICELESS_END:
            return stem + [SYM_TO_ID["S"]]
        return stem + [SYM_TO_ID["Z"]]
    if tok.endswith("ED") and len(tok) > 4:
        for st in (tok[:-2], tok[:-1]):
            if st in lex:
                stem = lex[st]
                last = stem[-1]
                if last in _TD_END:
                    return stem + [SYM_TO_ID["IH0"], SYM_TO_ID["D"]]
                if last in _VOICELESS_END:
                    return stem + [SYM_TO_ID["T"]]
                return stem + [SYM_TO_ID["D"]]
    if tok.endswith("S") and len(tok) > 3 and tok[:-1] in lex:
        stem = lex[tok[:-1]]
        last = stem[-1]
        if last in _SIBILANT_END:
            return stem + [SYM_TO_ID["IH0"], SYM_TO_ID["Z"]]
        if last in _VOICELESS_END:
            return stem + [SYM_TO_ID["S"]]
        return stem + [SYM_TO_ID["Z"]]
    # 3. Productive derivational suffixes (e.g. INSISTENCY -> INSIST + ENCY, IDEALISATION -> IDEAL + IZATION!)
    for suf, phs in _MORPH_SUFFIXES:
        if len(tok) > len(suf) + 2 and tok.endswith(suf):
            base = tok[: -len(suf)]
            for cand in (base, base + "E"):
                if cand in lex:
                    return lex[cand] + [SYM_TO_ID[p] for p in phs]
    # 4. Compound-word lexicon split (e.g. HOMECOMING -> HOME + COMING, BREAKTHROUGH -> BREAK + THROUGH!)
    if len(tok) >= 7 and tok.isalpha():
        for k in range(len(tok) - 3, 2, -1):
            left, right = tok[:k], tok[k:]
            if left in lex and right in lex:
                return lex[left] + lex[right]
    return None


@dataclass
class LexiconG2P:
    """Fast deterministic lexicon + rule fallback G2P (same TSV format read by `xsr-text`)."""

    lexicon: dict[str, list[int]]

    @classmethod
    def from_tsv(cls, path: str) -> LexiconG2P:
        lex: dict[str, list[int]] = {}
        if os.path.exists(path):
            with open(path, encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line or line.startswith("#"):
                        continue
                    parts = line.split("\t")
                    if len(parts) != 2:
                        continue
                    word, pstr = parts
                    ids = [SYM_TO_ID[p] for p in pstr.split() if p in SYM_TO_ID]
                    if ids:
                        lex[word] = ids
        return cls(lex)

    def save_tsv(self, path: str) -> None:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            for word in sorted(self.lexicon):
                pstr = " ".join(ID_TO_SYM[i] for i in self.lexicon[word])
                fh.write(f"{word}\t{pstr}\n")
        os.replace(tmp, path)

    def _is_pause_tok(self, tok: str) -> bool:
        return tok in V3_PAUSE_TOKENS

    def _first_phone_is_vowel(self, tok: str) -> bool:
        if self._is_pause_tok(tok):
            return False
        ids = _lookup_with_morphology(self.lexicon, tok) or fallback_g2p_word(tok)
        return bool(ids) and ID_TO_SYM[ids[0]][-1] in "012"

    def encode(
        self,
        text: str,
        add_edge_sil: bool = True,
        *,
        punctuation_prosody: bool = False,
        v3_textplan: bool = False,
    ) -> list[int]:
        toks = normalize_text_tokens(text, punctuation_prosody=(punctuation_prosody or v3_textplan), v3_mode=v3_textplan)
        pmap = V3_PAUSE_TOKENS if v3_textplan else PAUSE_TOKENS
        all_pauses = {SIL_ID, *V3_PAUSE_TOKENS.values()}
        out: list[int] = [SIL_ID] if add_edge_sil else []

        def _emit_word(tok: str, next_tok: str | None) -> None:
            if tok == "THE" and next_tok is not None:
                out.extend([SYM_TO_ID["DH"], SYM_TO_ID["IY0" if self._first_phone_is_vowel(next_tok) else "AH0"]])
                return
            ids = _lookup_with_morphology(self.lexicon, tok)
            if ids is None:
                ids = fallback_g2p_word(tok)
            out.extend(ids)

        if v3_textplan:
            idx = 0
            while idx < len(toks):
                start = idx
                while idx < len(toks) and not self._is_pause_tok(toks[idx]):
                    idx += 1
                words = toks[start:idx]
                end_p = toks[idx] if idx < len(toks) else None
                if words:
                    out.append(classify_clause_phrase_type(words, end_p))
                    for wi, w in enumerate(words):
                        _emit_word(w, words[wi + 1] if wi + 1 < len(words) else None)
                if end_p is not None:
                    pid = pmap[end_p]
                    if pid == B_PARAGRAPH_ID and out and out[-1] in (SP_LONG_ID, QUESTION_ID, EXCLAMATION_ID):
                        out.append(pid)
                    elif out and out[-1] not in all_pauses:
                        out.append(pid)
                    idx += 1
        else:
            for ti, tok in enumerate(toks):
                if tok in pmap:
                    if out and out[-1] not in (SIL_ID, *pmap.values()):
                        out.append(pmap[tok])
                elif tok in V3_PAUSE_TOKENS:
                    pid = SP_LONG_ID if tok == "\n\n" else SP_SHORT_ID
                    if out and out[-1] not in (SIL_ID, *pmap.values()):
                        out.append(pid)
                else:
                    nxt = toks[ti + 1] if ti + 1 < len(toks) and not self._is_pause_tok(toks[ti + 1]) else None
                    _emit_word(tok, nxt)
        if add_edge_sil and (not out or out[-1] != SIL_ID):
            out.append(SIL_ID)
        return out
