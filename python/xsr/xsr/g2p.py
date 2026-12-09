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
# XSR v4.0.0 structural prosody + breath tokens (89..95 -> V4_VOCAB_SIZE = 96; preserves 0..88!)
QUOTE_OPEN_ID = 89
QUOTE_CLOSE_ID = 90
B_COLON_ID = 91
LIST_ITEM_ID = 92
EMPH_ID = 93
CONTRAST_ID = 94
BREATH_SOFT_ID = 95
V4_VOCAB_SIZE = 96

PAUSE_TOKENS = {",": SP_SHORT_ID, ".": SP_LONG_ID, "?": QUESTION_ID, "!": EXCLAMATION_ID}
V3_PAUSE_TOKENS = {
    ",": B_COMMA_ID,
    ";": B_SEMI_ID,
    ":": B_SEMI_ID,
    "...": B_ELLIPSIS_ID,
    "\n\n": B_PARAGRAPH_ID,
    ".": SP_LONG_ID,
    "?": QUESTION_ID,
    "!": EXCLAMATION_ID,
}
V4_PAUSE_TOKENS = {
    ",": B_COMMA_ID,
    ";": B_SEMI_ID,
    ":": B_COLON_ID,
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
    "<quote_open>",
    "<quote_close>",
    "<b_colon>",
    "<list_item>",
    "<emph>",
    "<contrast>",
    "<breath_soft>",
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
    "JR": "JUNIOR", "SR": "SENIOR", "PROF": "PROFESSOR",
    "VS": "VERSUS", "ETC": "ET CETERA",
}
_MONTH_NAMES = (
    "JANUARY", "FEBRUARY", "MARCH", "APRIL", "MAY", "JUNE",
    "JULY", "AUGUST", "SEPTEMBER", "OCTOBER", "NOVEMBER", "DECEMBER",
)
_DECADE_PL = {
    0: "HUNDREDS", 10: "TENS", 20: "TWENTIES", 30: "THIRTIES", 40: "FORTIES",
    50: "FIFTIES", 60: "SIXTIES", 70: "SEVENTIES", 80: "EIGHTIES", 90: "NINETIES",
}
_TLDS = {
    "COM", "ORG", "NET", "EDU", "GOV", "IO", "AI", "CO", "DEV", "APP",
    "UK", "US", "DE", "FR", "JP", "GG", "ME", "TV", "INFO", "BIZ", "XYZ", "RS", "PY",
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
    "A_M", "P_M", "U_S", "I_D", "TV", "CEO", "CTO", "CFO", "PDF", "USB", "LED",
    "LCD", "GPS", "DNA", "RNA", "FAQ", "SLA", "KPI", "MOS", "WER", "RTF",
    "HND", "HSI", "FFT", "STFT", "HPF", "LPF", "DSP", "PCM", "FLAC", "MP3",
    "CPU", "GPU", "TPU", "NPU", "API", "TTS", "ASR", "XSR", "JSR", "SSH",
    "TCP", "UDP", "DNS", "TLS", "SSL", "VPN", "HTTP", "HTTPS", "HTML",
    "CSS", "XML", "SDK", "IDE", "VRAM", "SSD", "HDD", "NVME", "SQL", "URL",
    "CLI", "TUI", "GUI", "LLM", "MFA", "ISA", "AVX", "ULP", "IEEE", "ITU",
    "EBU", "UI", "UX", "OS", "IO", "AI", "ML", "NLP", "RL", "PR", "CI",
    "CD", "QA", "IP", "VIP", "USA", "UK", "EU", "U_N", "BBC", "CNN", "FBI",
    "CIA", "DIY", "ETA", "ASAP", "FYI", "TBD", "TBA", "PTO", "HR", "BMW",
    "RGB",
}

_BUILTIN_MODERN: dict[str, tuple[str, ...]] = {
    **{f"LET_{ch}": ps for ch, ps in _LETTER_PHONES.items()},
    "A_M": ("EY1", "EH1", "M"),
    "P_M": ("P", "IY1", "EH1", "M"),
    "U_S": ("Y", "UW1", "EH1", "S"),
    "U_N": ("Y", "UW1", "EH1", "N"),
    "I_D": ("AY1", "D", "IY1"),
    "AS": ("AE1", "Z"),
    "API": ("EY1", "P", "IY1", "AY1"),
    "WAV": ("W", "EY1", "V"),
    "JSON": ("JH", "EY1", "S", "AA2", "N"),
    "SIMD": ("S", "IH1", "M", "D"),
    "CUDA": ("K", "UW1", "D", "AH0"),
    "NEON": ("N", "IY1", "AA0", "N"),
    "YAML": ("Y", "AE1", "M", "AH0", "L"),
    "NASA": ("N", "AE1", "S", "AH0"),
    "NATO": ("N", "EY1", "T", "OW0"),
    "OK": ("OW1", "K", "EY1"),
    "EURO": ("Y", "UH1", "R", "OW0"),
    "EUROS": ("Y", "UH1", "R", "OW0", "Z"),
    "PENCE": ("P", "EH1", "N", "S"),
    "FRANC": ("F", "R", "AE1", "NG", "K"),
    "FRANCS": ("F", "R", "AE1", "NG", "K", "S"),
    "YEN": ("Y", "EH1", "N"),
    "RAPPEN": ("R", "AE1", "P", "AH0", "N"),
    "ARCHIVE": ("AA1", "R", "K", "AY2", "V"),
    "ARCHIVED": ("AA1", "R", "K", "AY2", "V", "D"),
    "IDENTIFIER": ("AY0", "D", "EH1", "N", "T", "AH0", "F", "AY2", "ER0"),
    "IDENTIFIERS": ("AY0", "D", "EH1", "N", "T", "AH0", "F", "AY2", "ER0", "Z"),
    "CHECKSUM": ("CH", "EH1", "K", "S", "AH2", "M"),
    "CHECKSUMS": ("CH", "EH1", "K", "S", "AH2", "M", "Z"),
    "LOOKAHEAD": ("L", "UH1", "K", "AH0", "HH", "EH2", "D"),
    "SUBFRAME": ("S", "AH1", "B", "F", "R", "EY2", "M"),
    "SUBFRAMES": ("S", "AH1", "B", "F", "R", "EY2", "M", "Z"),
    "VOCODER": ("V", "OW0", "K", "OW1", "D", "ER0"),
    "VOCODERS": ("V", "OW0", "K", "OW1", "D", "ER0", "Z"),
    "CONFORMER": ("K", "AH0", "N", "F", "AO1", "R", "M", "ER0"),
    "KILOGRAM": ("K", "IH1", "L", "AH0", "G", "R", "AE2", "M"),
    "KILOGRAMS": ("K", "IH1", "L", "AH0", "G", "R", "AE2", "M", "Z"),
    "MILLIGRAM": ("M", "IH1", "L", "IH0", "G", "R", "AE2", "M"),
    "MILLIGRAMS": ("M", "IH1", "L", "IH0", "G", "R", "AE2", "M", "Z"),
    "GRAM": ("G", "R", "AE1", "M"),
    "GRAMS": ("G", "R", "AE1", "M", "Z"),
    "MILLIMETER": ("M", "IH1", "L", "IH0", "M", "IY2", "T", "ER0"),
    "MILLIMETERS": ("M", "IH1", "L", "IH0", "M", "IY2", "T", "ER0", "Z"),
    "CENTIMETER": ("S", "EH1", "N", "T", "AH0", "M", "IY2", "T", "ER0"),
    "CENTIMETERS": ("S", "EH1", "N", "T", "AH0", "M", "IY2", "T", "ER0", "Z"),
    "KILOMETER": ("K", "IH0", "L", "AA1", "M", "AH0", "T", "ER0"),
    "KILOMETERS": ("K", "IH0", "L", "AA1", "M", "AH0", "T", "ER0", "Z"),
    "MILLILITER": ("M", "IH1", "L", "IH0", "L", "IY2", "T", "ER0"),
    "MILLILITERS": ("M", "IH1", "L", "IH0", "L", "IY2", "T", "ER0", "Z"),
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
    "WIFI'S": ("W", "AY1", "F", "AY2", "Z"),
    "O'CLOCK": ("AH0", "K", "L", "AA1", "K"),
}

_POST_NUM_UNITS: dict[str, tuple[str, str]] = {
    "ms": ("MILLISECOND", "MILLISECONDS"), "MS": ("MILLISECOND", "MILLISECONDS"),
    "us": ("MICROSECOND", "MICROSECONDS"), "µs": ("MICROSECOND", "MICROSECONDS"), "μs": ("MICROSECOND", "MICROSECONDS"),
    "ns": ("NANOSECOND", "NANOSECONDS"),
    "s": ("SECOND", "SECONDS"), "sec": ("SECOND", "SECONDS"), "secs": ("SECOND", "SECONDS"),
    "min": ("MINUTE", "MINUTES"), "mins": ("MINUTE", "MINUTES"),
    "h": ("HOUR", "HOURS"), "hr": ("HOUR", "HOURS"), "hrs": ("HOUR", "HOURS"),
    "tsp": ("TEASPOON", "TEASPOONS"), "tbsp": ("TABLESPOON", "TABLESPOONS"),
    "Hz": ("HERTZ", "HERTZ"), "hz": ("HERTZ", "HERTZ"), "HZ": ("HERTZ", "HERTZ"),
    "kHz": ("KILOHERTZ", "KILOHERTZ"), "khz": ("KILOHERTZ", "KILOHERTZ"), "KHZ": ("KILOHERTZ", "KILOHERTZ"),
    "MHz": ("MEGAHERTZ", "MEGAHERTZ"), "mhz": ("MEGAHERTZ", "MEGAHERTZ"), "MHZ": ("MEGAHERTZ", "MEGAHERTZ"),
    "GHz": ("GIGAHERTZ", "GIGAHERTZ"), "ghz": ("GIGAHERTZ", "GIGAHERTZ"), "GHZ": ("GIGAHERTZ", "GIGAHERTZ"),
    "dB": ("DECIBEL", "DECIBELS"), "db": ("DECIBEL", "DECIBELS"), "DB": ("DECIBEL", "DECIBELS"),
    "dBFS": ("DECIBELS FULL SCALE", "DECIBELS FULL SCALE"), "dbfs": ("DECIBELS FULL SCALE", "DECIBELS FULL SCALE"),
    "dBTP": ("DECIBELS TRUE PEAK", "DECIBELS TRUE PEAK"), "dbtp": ("DECIBELS TRUE PEAK", "DECIBELS TRUE PEAK"),
    "mW": ("MILLIWATT", "MILLIWATTS"), "mw": ("MILLIWATT", "MILLIWATTS"),
    "W": ("WATT", "WATTS"), "kW": ("KILOWATT", "KILOWATTS"), "kw": ("KILOWATT", "KILOWATTS"),
    "V": ("VOLT", "VOLTS"),
    "KB": ("KILOBYTE", "KILOBYTES"), "kB": ("KILOBYTE", "KILOBYTES"),
    "MB": ("MEGABYTE", "MEGABYTES"), "GB": ("GIGABYTE", "GIGABYTES"), "TB": ("TERABYTE", "TERABYTES"),
    "mm": ("MILLIMETER", "MILLIMETERS"), "cm": ("CENTIMETER", "CENTIMETERS"), "km": ("KILOMETER", "KILOMETERS"),
    "mg": ("MILLIGRAM", "MILLIGRAMS"), "kg": ("KILOGRAM", "KILOGRAMS"), "g": ("GRAM", "GRAMS"),
    "mL": ("MILLILITER", "MILLILITERS"), "ml": ("MILLILITER", "MILLILITERS"),
    "ft": ("FOOT", "FEET"), "lb": ("POUND", "POUNDS"), "lbs": ("POUND", "POUNDS"), "oz": ("OUNCE", "OUNCES"),
    "mph": ("MILES PER HOUR", "MILES PER HOUR"), "MPH": ("MILES PER HOUR", "MILES PER HOUR"),
    "fps": ("FRAMES PER SECOND", "FRAMES PER SECOND"), "FPS": ("FRAMES PER SECOND", "FRAMES PER SECOND"),
    "xRT": ("TIMES REAL TIME", "TIMES REAL TIME"), "XRT": ("TIMES REAL TIME", "TIMES REAL TIME"),
}

_DET_BEFORE_NUM = {
    "A", "AN", "THE", "THIS", "THAT", "EACH", "EVERY", "OUR", "ITS",
    "MY", "YOUR", "HIS", "HER", "ANOTHER", "ONE",
}
_PREDICATIVE_STOPWORDS = {
    "AND", "OR", "OF", "IN", "ON", "AT", "TO", "FOR", "WITH", "BY", "FROM",
    "IS", "ARE", "WAS", "WERE", "BE", "BEEN", "THAT", "WHICH", "WHO",
    "AS", "THAN", "PER", "CLEANLY", "TOTAL", "ONLY", "TOO", "SO",
    "BUT", "YET", "NOR", "WHEN", "WHILE", "IF", "THEN", "HERE", "THERE",
    "NOW", "ABOVE", "BELOW", "OVER", "UNDER", "AROUND", "ABOUT", "INTO",
    "ONTO", "OFF", "OUT", "UP", "DOWN", "NOT", "ACROSS", "DURING",
    "TODAY", "TONIGHT", "YESTERDAY", "TOMORROW", "DAILY", "WEEKLY", "MONTHLY", "YEARLY",
    "AGO", "LATER", "EARLIER", "AWAY", "LONG", "WIDE", "TALL", "HIGH", "DEEP",
    "THICK", "HEAVY", "FAST", "SLOW", "MORE", "LESS", "APART", "OUTSIDE", "INSIDE",
    "LEFT", "REMAINING", "EACH", "EVERY", "ALL", "BOTH", "FASTER", "SLOWER",
    "HIGHER", "LOWER", "LONGER", "SHORTER", "OVERALL", "AVERAGE", "MAX", "MIN",
    "PLUS", "MINUS", "TIMES", "STILL", "EVEN", "AGAIN", "ALREADY", "JUST",
    "VERY", "QUITE", "ALWAYS", "NEVER", "OFTEN", "AMBIENT", "LUFS", "RMS", "PEAK",
    "BEFORE", "AFTER", "SINCE", "UNTIL", "BECAUSE", "ALTHOUGH", "THOUGH",
    "HOWEVER", "THEREFORE", "INSTEAD", "SEEMS", "TAKES", "LASTS", "REMAINS",
    "WORKS", "MAKES", "GIVES", "COSTS", "NEEDS", "MEANS", "LOOKS", "FEELS",
    "SOUNDS", "RUNS", "GOES", "DOES", "HAS", "GETS", "BECOMES", "EQUALS",
    "EXCEEDS", "REQUIRES", "DEPENDS", "ALLOWS", "PROVIDES", "CONTAINS", "INCLUDES",
}
_YEAR_PRE_CUES = {
    "IN", "SINCE", "UNTIL", "YEAR", "YEARS", "CIRCA", "BEFORE", "AFTER",
    "DURING", "BY", "AROUND", "THROUGH",
    "JANUARY", "FEBRUARY", "MARCH", "APRIL", "MAY", "JUNE",
    "JULY", "AUGUST", "SEPTEMBER", "OCTOBER", "NOVEMBER", "DECEMBER",
}
_CURRENCIES: dict[str, tuple[str, str, str | None, str | None]] = {
    "$": ("DOLLAR", "DOLLARS", "CENT", "CENTS"),
    "\u20ac": ("EURO", "EUROS", "CENT", "CENTS"),
    "\u00a3": ("POUND", "POUNDS", "PENNY", "PENCE"),
    "\u00a5": ("YEN", "YEN", None, None),
}
_ISO_CURRENCIES: dict[str, tuple[str, str, str | None, str | None]] = {
    "USD": _CURRENCIES["$"],
    "EUR": _CURRENCIES["\u20ac"],
    "GBP": _CURRENCIES["\u00a3"],
    "JPY": _CURRENCIES["\u00a5"],
    "CHF": ("SWISS FRANC", "SWISS FRANCS", "RAPPEN", "RAPPEN"),
}
_FULL_MONTHS = {
    "JANUARY", "FEBRUARY", "MARCH", "APRIL", "MAY", "JUNE",
    "JULY", "AUGUST", "SEPTEMBER", "OCTOBER", "NOVEMBER", "DECEMBER",
}
_MONTH_ABBREV = {
    "JAN": "JANUARY", "FEB": "FEBRUARY", "MAR": "MARCH", "APR": "APRIL",
    "JUN": "JUNE", "JUL": "JULY", "AUG": "AUGUST", "SEP": "SEPTEMBER",
    "SEPT": "SEPTEMBER", "OCT": "OCTOBER", "NOV": "NOVEMBER", "DEC": "DECEMBER",
}
_RATIO_CUES = {
    "RATIO", "ASPECT", "SCALE", "ODDS", "SCORE", "VERSUS",
    "PROPORTION", "CONTRAST", "MIX", "GEAR",
}
_FORBIDDEN_COMPOUND_PARTS = {
    "OF", "IN", "AT", "OR", "TO", "BY", "AN", "AS", "IS", "IT",
    "ON", "UP", "BE", "DO", "GO", "NO", "SO", "WE", "HE", "ME",
    "MY", "US", "AM", "IF", "ED", "ER", "ING", "THE", "AND", "FOR",
    "NOT", "ARE", "BUT", "HAS", "HAD", "WAS",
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
    if n < 1_000_000_000_000:
        b, r = divmod(n, 1_000_000_000)
        return f"{int_to_words(b)} BILLION" if r == 0 else f"{int_to_words(b)} BILLION {int_to_words(r)}"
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
    if y % 1000 == 0:
        return int_to_words(y)
    hi, lo = divmod(y, 100)
    if lo == 0:
        return f"{int_to_words(hi)} HUNDRED"
    if 2000 < y < 2010:
        return f"TWO THOUSAND {_ONES[lo]}"
    if lo < 10:
        return f"{int_to_words(hi)} OH {_ONES[lo]}"
    return f"{int_to_words(hi)} {int_to_words(lo)}"


def decade_to_words(y: int) -> str:
    if y == 2000:
        return "TWO THOUSANDS"
    hi, lo = divmod(y, 100)
    return f"{int_to_words(hi)} {_DECADE_PL[lo]}"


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


def _peek_next_alpha_word(s: str, k: int) -> str | None:
    n = len(s)
    while k < n and s[k] in (" ", "\t", "-"):
        k += 1
    start = k
    while k < n and s[k].isascii() and s[k].isalpha():
        k += 1
    return s[start:k].upper() if k > start else None


def _peek_is_unit_or_pct(s: str, i: int) -> bool:
    n = len(s)
    if i < n and s[i] == "%":
        return True
    j = i + (1 if i < n and s[i] == " " else 0)
    if j < n and s[j] == "\u00b0":
        return True
    ustart = j
    while j < n and ((s[j].isascii() and s[j].isalpha()) or s[j] in ("\u00b5", "\u03bc")):
        j += 1
    if j > ustart:
        raw = s[ustart:j]
        if raw == "Ms" and j < n and s[j] == ".":
            return False
        return raw in _POST_NUM_UNITS
    return False


def _try_consume_ampm(s: str, i: int, out: list[str]) -> int:
    n = len(s)
    k = i + (1 if i < n and s[i] == " " else 0)
    if k + 1 < n and s[k].upper() in ("A", "P"):
        ap = s[k].upper()
        if s[k + 1].upper() == "M" and (k + 2 == n or not (s[k + 2].isascii() and s[k + 2].isalpha())):
            out.append("A_M" if ap == "A" else "P_M")
            return k + 2
        if k + 2 < n and s[k + 1] == "." and s[k + 2].upper() == "M" and (k + 3 == n or not (s[k + 3].isascii() and s[k + 3].isalpha())):
            out.append("A_M" if ap == "A" else "P_M")
            end = k + 3
            if end < n and s[end] == ".":
                end += 1
            return end
    return i


def _is_domain_dot(s: str, i: int) -> bool:
    n = len(s)
    if i == 0 or not (s[i - 1].isascii() and s[i - 1].isalnum()):
        return False
    if i + 1 >= n or not (s[i + 1].isascii() and s[i + 1].isalpha()):
        return False
    k = i + 1
    last_start = k
    while k < n and (s[k].isascii() and (s[k].isalnum() or s[k] in (".", "-"))):
        if s[k] == ".":
            if k + 1 >= n or not (s[k + 1].isascii() and s[k + 1].isalpha()):
                break
            last_start = k + 1
        k += 1
    # Trim trailing dot if it's sentence-ending punctuation
    end = k
    while end > last_start and s[end - 1] == ".":
        end -= 1
    tld = s[last_start:end].upper()
    return tld in _TLDS


def _try_consume_unit(s: str, i: int, plural: bool, preceded_by_det: bool, out: list[str]) -> int:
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
        nxt_w = _peek_next_alpha_word(s, j)
        attributive = (
            nxt_w is not None
            and nxt_w not in _PREDICATIVE_STOPWORDS
            and not (len(nxt_w) > 4 and nxt_w.endswith("LY"))
            and (
                preceded_by_det
                or (
                    len(nxt_w) >= 4
                    and nxt_w.endswith("S")
                    and not nxt_w.endswith(("SS", "IS", "US"))
                )
            )
        )
        eff_plural = plural and not attributive
        if raw in _POST_NUM_UNITS:
            sg, pl = _POST_NUM_UNITS[raw]
            out.extend((pl if eff_plural else sg).split())
            return j
    return i


def _expand_currency_amount(
    s: str, i: int, spec: tuple[str, str, str | None, str | None], out: list[str]
) -> int:
    n = len(s)
    maj_sg, maj_pl, min_sg, min_pl = spec
    major, i, _ = _parse_int_with_commas(s, i)
    fstr: str | None = None
    if i + 1 < n and s[i] == "." and s[i + 1].isdigit():
        i += 1
        fstart = i
        while i < n and s[i].isdigit():
            i += 1
        fstr = s[fstart:i]

    # Check scaled currency: $1.5B, $2M, $10K, $3.2 million, €4.5 billion
    scale_word: str | None = None
    if i < n and s[i] in ("K", "k", "M", "m", "B", "b", "T", "t") and (
        i + 1 == n or not (s[i + 1].isascii() and s[i + 1].isalpha())
    ):
        scale_word = {"K": "THOUSAND", "M": "MILLION", "B": "BILLION", "T": "TRILLION"}[s[i].upper()]
        i += 1
    elif i < n and s[i] == " ":
        k = i + 1
        wstart = k
        while k < n and s[k].isascii() and s[k].isalpha():
            k += 1
        cand = s[wstart:k].upper()
        if cand in ("THOUSAND", "MILLION", "BILLION", "TRILLION"):
            scale_word = cand
            i = k

    if scale_word is not None:
        out.extend(int_to_words(major).split())
        if fstr is not None:
            out.append("POINT")
            for dch in fstr:
                out.append(_ONES[int(dch)])
        out.append(scale_word)
        out.extend(maj_pl.split())
        return i

    out.extend(int_to_words(major).split())
    out.extend((maj_sg if major == 1 else maj_pl).split())
    if fstr is not None:
        if min_sg is not None and min_pl is not None and len(fstr) <= 2:
            minor = int(fstr.ljust(2, "0"))
            if minor > 0:
                out.append("AND")
                out.extend(int_to_words(minor).split())
                out.append(min_sg if minor == 1 else min_pl)
            return i
        out.append("POINT")
        for dch in fstr:
            out.append(_ONES[int(dch)])
    return i


def _peek_day_1_to_31(s: str, k: int) -> bool:
    n = len(s)
    if k < n and s[k] == ".":
        k += 1
    while k < n and s[k] == " ":
        k += 1
    start = k
    while k < n and s[k].isdigit():
        k += 1
    if k == start or (k - start) > 2:
        return False
    if k < n and (s[k] in (":", "%") or (s[k] == "." and k + 1 < n and s[k + 1].isdigit())):
        return False
    v = int(s[start:k])
    return 1 <= v <= 31


def _peek_of_month(s: str, k: int) -> bool:
    n = len(s)
    while k < n and s[k] == " ":
        k += 1
    s0 = k
    while k < n and s[k].isascii() and s[k].isalpha():
        k += 1
    if s[s0:k].upper() != "OF":
        return False
    while k < n and s[k] == " ":
        k += 1
    s1 = k
    while k < n and s[k].isascii() and s[k].isalpha():
        k += 1
    w1 = s[s1:k].upper()
    return w1 in _FULL_MONTHS or w1 in _MONTH_ABBREV


def normalize_text_tokens(
    text: str, punctuation_prosody: bool = False, *, v3_mode: bool = False, v4_mode: bool = False
) -> list[str]:
    """Normalize English text into uppercase words and canonical pause markers.
    100% mirrored in `crates/xsr-text/src/lib.rs`.
    """
    if v4_mode:
        v3_mode = True
    if v3_mode:
        punctuation_prosody = True
    s = text.replace("\u2019", "'").replace("\u2018", "'")
    n = len(s)
    out: list[str] = []
    i = 0
    in_ascii_quote = False
    while i < n:
        c = s[i]
        # Quotes (v4 structural framing)
        if c == "\u201c":
            if v4_mode:
                out.append("<quote_open>")
            i += 1
            continue
        if c == "\u201d":
            if v4_mode:
                out.append("<quote_close>")
            i += 1
            continue
        if c == '"':
            if v4_mode:
                out.append("<quote_close>" if in_ascii_quote else "<quote_open>")
                in_ascii_quote = not in_ascii_quote
            i += 1
            continue

        # Paragraph break: blank line
        if c == "\n":
            j = i + 1
            while j < n and s[j] in (" ", "\t", "\r"):
                j += 1
            if j < n and s[j] == "\n":
                while j < n and s[j] in (" ", "\t", "\r", "\n"):
                    j += 1
                if (v3_mode or v4_mode) and out:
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
            out.append("..." if (v3_mode or v4_mode) else ",")
            continue

        if c == "\u00b1":
            out.extend(["PLUS", "OR", "MINUS"])
            i += 1
            continue

        # Multi-currency symbols: $, €, £, ¥ followed by digit
        if c in _CURRENCIES and i + 1 < n and s[i + 1].isdigit():
            i = _expand_currency_amount(s, i + 1, _CURRENCIES[c], out)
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
            is_all_upper = len(raw_word) >= 2 and raw_word.isascii() and raw_word.isupper()

            # ISO currency prefix before digit
            if is_all_upper and u in _ISO_CURRENCIES:
                k = i + (1 if i < n and s[i] == " " else 0)
                if k < n and s[k].isdigit():
                    i = _expand_currency_amount(s, k, _ISO_CURRENCIES[u], out)
                    continue

            if punctuation_prosody and u == "V" and i < n and s[i].isdigit():
                if not out or out[-1] != "VERSION":
                    if v4_mode:
                        out.append("VERSION")
                    else:
                        if out and out[-1] in _KNOWN_ACRONYMS:
                            out.append(",")
                        out.append("VEE")
            elif (
                len(raw_word) == 1
                and i + 1 < n
                and s[i] == "."
                and s[i + 1].isascii()
                and s[i + 1].isalpha()
                and (i + 2 == n or s[i + 2] == "." or not (s[i + 2].isascii() and s[i + 2].isalpha()))
            ):
                nxt_ch = s[i + 1].upper()
                if u == "E" and nxt_ch == "G":
                    out.extend(["FOR", "EXAMPLE"])
                    i += 2
                    if i < n and s[i] == "." and i + 1 < n:
                        i += 1
                elif u == "I" and nxt_ch == "E":
                    out.extend(["THAT", "IS"])
                    i += 2
                    if i < n and s[i] == "." and i + 1 < n:
                        i += 1
                elif u in ("A", "P") and nxt_ch == "M":
                    out.append("A_M" if u == "A" else "P_M")
                    i += 2
                    if i < n and s[i] == "." and i + 1 < n:
                        i += 1
                elif raw_word.isupper() and s[i + 1].isupper():
                    letters = [u]
                    while (
                        i + 1 < n
                        and s[i] == "."
                        and s[i + 1].isascii()
                        and s[i + 1].isupper()
                        and (i + 2 == n or s[i + 2] == "." or not (s[i + 2].isascii() and s[i + 2].isalpha()))
                    ):
                        letters.append(s[i + 1])
                        i += 2
                    if i < n and s[i] == "." and i + 1 < n:
                        i += 1
                    for ch in letters:
                        out.append(f"LET_{ch}")
                else:
                    out.append(u)
            elif len(raw_word) <= 3 and raw_word.isascii() and raw_word.isalpha() and i < n and s[i].isdigit():
                for ch in u:
                    out.append(f"LET_{ch}")
            elif raw_word == "ms":
                out.append("MILLISECONDS")
            elif raw_word == "UN":
                out.append("U_N")
            elif raw_word == "AM" and (
                (out and out[-1] == "O'CLOCK")
                or (i + 2 < n and s[i : i + 3].upper() in ("/FM", " FM"))
            ):
                out.append("A_M")
            elif raw_word == "PM":
                out.append("P_M")
            elif raw_word == "ID":
                out.append("I_D")
            elif u in _MONTH_ABBREV and (
                _peek_day_1_to_31(s, i)
                or (len(out) >= 2 and out[-1] == "OF" and (out[-2] in _ORD_ONES or out[-2] in _ORD_TENS))
            ):
                out.append(_MONTH_ABBREV[u])
                if i < n and s[i] == "." and (_peek_day_1_to_31(s, i) or i + 1 < n):
                    i += 1
            elif u == "NO" and i < n and s[i] == ".":
                k = i + 1
                while k < n and s[k] == " ":
                    k += 1
                if k < n and s[k].isdigit():
                    out.append("NUMBER")
                    i += 1
                else:
                    out.append(u)
            elif u == "GEN" and i < n and s[i] == ".":
                out.append("GENERAL")
                if i + 1 < n:
                    i += 1
            elif u == "ST" and i < n and s[i] == ".":
                k = i + 1
                while k < n and s[k] == " ":
                    k += 1
                if k < n and s[k].isascii() and s[k].isupper():
                    out.append("SAINT")
                    i += 1
                else:
                    out.append("STREET")
                    if k < n and ((s[k].isascii() and s[k].islower()) or s[k] in (",", ";", ":")):
                        i += 1
            elif u in _ABBREV:
                out.extend(_ABBREV[u].split())
                if i < n and s[i] == ".":
                    if u == "ETC":
                        k = i + 1
                        while k < n and s[k] == " ":
                            k += 1
                        if k < n and ((s[k].isascii() and s[k].islower()) or s[k] in (",", ";", ":")):
                            i += 1
                    elif i + 1 < n:
                        i += 1
            else:
                out.append(u)
            continue

        # Numbers, dates, fractions, ratios, times, phone numbers, ranges, semver, decimals, ordinals, decades, years, units
        if c.isdigit():
            prev_tok = out[-1] if out else None
            preceded_by_det = prev_tok in _DET_BEFORE_NUM if prev_tok else False
            dstart = i
            val, i, has_comma = _parse_int_with_commas(s, i)
            dlen = i - dstart

            # 1. ISO date: YYYY-MM-DD (e.g. 2026-01-01 -> JANUARY FIRST TWENTY TWENTY SIX)
            if (
                not has_comma
                and dlen == 4
                and 1000 <= val <= 2999
                and i + 6 <= n
                and s[i] == "-"
                and s[i + 1 : i + 3].isdigit()
                and s[i + 3] == "-"
                and s[i + 4 : i + 6].isdigit()
                and (i + 6 == n or (not s[i + 6].isdigit() and s[i + 6] != "-"))
            ):
                mm = int(s[i + 1 : i + 3])
                dd = int(s[i + 4 : i + 6])
                if 1 <= mm <= 12 and 1 <= dd <= 31:
                    out.append(_MONTH_NAMES[mm - 1])
                    out.extend(ordinal_to_words(dd).split())
                    out.extend(year_to_words(val).split())
                    i += 6
                    continue

            # 2. Slash date (M/D/YYYY) and fractions (1/2, 3/4)
            if not has_comma and i + 1 < n and s[i] == "/" and s[i + 1].isdigit():
                m2start = i + 1
                m2end = m2start
                while m2end < n and s[m2end].isdigit():
                    m2end += 1
                m2len = m2end - m2start
                m2val = int(s[m2start:m2end])
                if (
                    1 <= dlen <= 2
                    and 1 <= val <= 12
                    and 1 <= m2len <= 2
                    and 1 <= m2val <= 31
                    and m2end + 5 <= n
                    and s[m2end] == "/"
                    and s[m2end + 1 : m2end + 5].isdigit()
                    and (m2end + 5 == n or (not s[m2end + 5].isdigit() and s[m2end + 5] != "/"))
                ):
                    yyyy = int(s[m2end + 1 : m2end + 5])
                    if 1000 <= yyyy <= 2999:
                        out.append(_MONTH_NAMES[val - 1])
                        out.extend(ordinal_to_words(m2val).split())
                        out.extend(year_to_words(yyyy).split())
                        i = m2end + 5
                        continue
                if m2end == n or s[m2end] != "/":
                    out.extend(int_to_words(val).split())
                    if m2val == 2:
                        out.append("HALF" if val == 1 else "HALVES")
                    elif m2val == 4:
                        out.append("QUARTER" if val == 1 else "QUARTERS")
                    elif m2val in (3, 5, 6, 7, 8, 9, 10, 12, 16, 100):
                        ow = ordinal_to_words(m2val)
                        out.append(ow if val == 1 else ow + "S")
                    else:
                        out.append("OVER")
                        out.extend(int_to_words(m2val).split())
                    i = m2end
                    continue

            # 3. Colon: ratio (3:2, 16:9) vs time (12:05 AM)
            if not has_comma and i + 1 < n and s[i] == ":" and s[i + 1].isdigit():
                rstart = i + 1
                rend = rstart
                while rend < n and s[rend].isdigit():
                    rend += 1
                rstr = s[rstart:rend]
                rval = int(rstr)
                is_ratio = (
                    (prev_tok in _RATIO_CUES)
                    or len(rstr) != 2
                    or val > 24
                    or rval >= 60
                )
                i = rend
                if is_ratio:
                    out.extend(int_to_words(val).split())
                    out.append("TO")
                    out.extend(int_to_words(rval).split())
                    continue
                out.extend(int_to_words(val).split())
                if rval == 0:
                    k = i + (1 if i < n and s[i] == " " else 0)
                    has_ampm = (
                        k + 1 < n
                        and s[k].upper() in ("A", "P")
                        and (s[k + 1].upper() == "M" or (k + 2 < n and s[k + 1] == "." and s[k + 2].upper() == "M"))
                    )
                    if not has_ampm:
                        out.append("O'CLOCK")
                elif rval < 10:
                    out.extend(["OH", _ONES[rval]])
                else:
                    out.extend(int_to_words(rval).split())
                i = _try_consume_ampm(s, i, out)
                continue

            # 4. Phone numbers (555-1234, 800-555-1234) and numeric ranges (10-20, 3–5)
            if not has_comma and i + 1 < n and s[i] in ("-", "\u2013") and s[i + 1].isdigit():
                dash_ch = s[i]
                rstart = i + 1
                rend = rstart
                while rend < n and s[rend].isdigit():
                    rend += 1
                rlen = rend - rstart
                rval = int(s[rstart:rend])
                if (
                    dash_ch == "-"
                    and dlen == 3
                    and rlen == 3
                    and rend + 5 <= n
                    and s[rend] == "-"
                    and s[rend + 1 : rend + 5].isdigit()
                    and (rend + 5 == n or not s[rend + 5].isdigit())
                ):
                    for dch in s[dstart:i] + s[rstart:rend] + s[rend + 1 : rend + 5]:
                        out.append(_ONES[int(dch)])
                    i = rend + 5
                    continue
                if (
                    dash_ch == "-"
                    and dlen == 3
                    and rlen == 4
                    and (rend == n or not s[rend].isdigit())
                    and (prev_tok in ("CALL", "DIAL", "PHONE", "TEXT", "FAX", "TEL", "NUMBER") or (val >= 200 and rval % 100 != 0))
                ):
                    for dch in s[dstart:i] + s[rstart:rend]:
                        out.append(_ONES[int(dch)])
                    i = rend
                    continue
                if rend == n or s[rend] not in ("-", "\u2013"):
                    both_years = (1900 <= val <= 2099) and (1900 <= rval <= 2099)
                    out.extend((year_to_words(val) if both_years else int_to_words(val)).split())
                    out.append("TO")
                    out.extend((year_to_words(rval) if both_years else int_to_words(rval)).split())
                    i = rend
                    if i < n and s[i] == "%":
                        i += 1
                        out.append("PERCENT")
                    else:
                        i = _try_consume_unit(s, i, True, preceded_by_det, out)
                    continue

            is_plural = val != 1
            is_decimal = False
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
                is_decimal = True
            elif (
                i + 2 <= n
                and s[i : i + 2].upper() in ("ST", "ND", "RD", "TH")
                and (i + 2 == n or not (s[i + 2].isascii() and s[i + 2].isalpha()))
            ):
                i += 2
                out.extend(ordinal_to_words(val).split())
                is_plural = False
            elif (
                not has_comma
                and 1000 <= val <= 2099
                and val % 10 == 0
                and i < n
                and s[i] == "s"
                and (i + 1 == n or not (s[i + 1].isascii() and s[i + 1].isalpha()))
            ):
                i += 1
                out.extend(decade_to_words(val).split())
                continue
            elif (
                not has_comma
                and 1 <= val <= 31
                and ((prev_tok in _FULL_MONTHS) or (prev_tok == "THE" and _peek_of_month(s, i)))
            ):
                out.extend(ordinal_to_words(val).split())
                is_plural = False
            else:
                is_date_comma_year = (
                    len(out) >= 2
                    and out[-1] == ","
                    and (out[-2] in _ORD_ONES or out[-2] in _ORD_TENS or out[-2] in _FULL_MONTHS)
                )
                has_year_pre = (prev_tok in _YEAR_PRE_CUES) or is_date_comma_year
                follows_unit = _peek_is_unit_or_pct(s, i)
                nxt_w = _peek_next_alpha_word(s, i)
                is_year = (not has_comma and not follows_unit) and (
                    (has_year_pre and 1000 <= val <= 2199)
                    or (1900 <= val <= 2099 and (nxt_w is None or nxt_w in _PREDICATIVE_STOPWORDS))
                )
                if is_year:
                    out.extend(year_to_words(val).split())
                else:
                    out.extend(int_to_words(val).split())
            if i < n and s[i] == "%":
                i += 1
                out.append("PERCENT")
            elif not has_comma and not is_decimal and 1 <= val <= 12:
                next_i = _try_consume_ampm(s, i, out)
                if next_i != i:
                    i = next_i
                else:
                    i = _try_consume_unit(s, i, is_plural, preceded_by_det, out)
            else:
                i = _try_consume_unit(s, i, is_plural, preceded_by_det, out)
            continue

        if c == "+":
            out.append("PLUS")
            i += 1
            continue

        if c == "@":
            out.append("AT")
            i += 1
            continue

        if c == "." and _is_domain_dot(s, i):
            out.append("DOT")
            i += 1
            continue

        if c == "-":
            if i + 1 < n and s[i + 1] == "-":
                out.append(";" if (v3_mode or v4_mode) else ",")
                i += 2
                continue
            prev_alnum = i > 0 and s[i - 1].isascii() and s[i - 1].isalnum()
            next_alnum = i + 1 < n and s[i + 1].isascii() and s[i + 1].isalnum()
            if not (prev_alnum and next_alnum):
                out.append(",")
            i += 1
            continue

        if c in (".", "!", "?"):
            out.append(c if punctuation_prosody else ".")
            i += 1
        elif c == ":":
            out.append(":" if v4_mode else (";" if v3_mode else ","))
            i += 1
        elif c in (";", "\u2014", "\u2013"):
            out.append(";" if (v3_mode or v4_mode) else ",")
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
    up = word.upper()
    if up in _BUILTIN_MODERN:
        return [SYM_TO_ID[p] for p in _BUILTIN_MODERN[up] if p in SYM_TO_ID]
    w = re.sub(r"[^A-Z]", "", up)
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


def disambiguate_context_word(
    prev: str | None,
    tok: str,
    nxt: str | None,
    next_first_is_vowel: bool,
    clause_before: list[str] | tuple[str, ...] = (),
    clause_after: list[str] | tuple[str, ...] = (),
) -> tuple[str, ...] | None:
    """Exact mirror of Rust `disambiguate_context_word`."""
    p = prev or ""
    nx = nxt or ""
    if tok == "THE":
        return ("DH", "IY0") if next_first_is_vowel else ("DH", "AH0")
    if tok == "READ":
        if p in {"HAD", "HAVE", "HAS", "WAS", "WERE", "BEEN", "ALREADY", "JUST", "YESTERDAY", "PREVIOUSLY", "RECENTLY", "ONCE", "WELL", "WIDELY"} or nx in {"YESTERDAY", "LAST", "BEFORE", "AGO", "EARLIER"}:
            return ("R", "EH1", "D")
        has_future_or_modal = (
            p in {"TO", "WILL", "CAN", "COULD", "SHOULD", "WOULD", "MUST", "MAY", "MIGHT", "DO", "DOES", "DID", "DON'T", "DIDN'T", "PLEASE", "LET'S"}
            or any(w in {"WILL", "SHALL", "WOULD", "CAN", "COULD", "SHOULD", "MUST", "MAY", "MIGHT", "TO", "PLEASE"} for w in clause_before[-3:])
        )
        if not has_future_or_modal and any(w in {"YESTERDAY", "LAST", "BEFORE", "AGO", "EARLIER", "PREVIOUSLY", "ALREADY"} for w in clause_after):
            return ("R", "EH1", "D")
        return ("R", "IY1", "D")
    if tok == "LIVE":
        if p in {"A", "THE", "IS", "ARE", "WAS", "WERE", "GOING", "WENT", "STREAM", "STREAMING"} or nx in {"STREAM", "AUDIO", "VIDEO", "BROADCAST", "SHOW", "DEMO", "EVENT", "WIRE"}:
            return ("L", "AY1", "V")
        return ("L", "IH1", "V")
    if tok == "RECORD":
        if p in {"A", "THE", "NEW", "WORLD", "TRACK", "THIS", "THAT", "MY", "HIS", "HER"}:
            return ("R", "EH1", "K", "ER0", "D")
        if p in {"TO", "WILL", "CAN", "COULD", "SHOULD", "PLEASE", "WE", "I", "THEY", "AND", "THEN"} or (
            p == "" and nx in {"THE", "A", "AN", "THIS", "THAT", "EVERY", "ALL", "EACH", "YOUR", "OUR", "ITS", "MY"}
        ):
            return ("R", "IH0", "K", "AO1", "R", "D")
        return None
    if tok == "CLOSE":
        if (
            p in {"TO", "WILL", "CAN", "COULD", "SHOULD", "WOULD", "MUST", "MAY", "PLEASE", "DON'T", "DIDN'T", "DO", "DID", "NOT", "LET'S", "WE", "I", "THEY", "YOU"}
            and nx not in {"TO", "BY", "ENOUGH"}
        ) or (
            p == "" and nx in {"THE", "A", "AN", "THIS", "THAT", "IT", "THEM", "YOUR", "OUR", "MY", "HER", "HIS", "ALL", "UP", "DOWN", "OUT"}
        ):
            return ("K", "L", "OW1", "Z")
        if p in {"VERY", "SO", "TOO", "QUITE", "STAY", "STAND", "KEEP", "GET", "COME", "IS", "ARE", "WAS", "WERE", "BE", "BEEN", "A", "THE"} or nx in {"TO", "BY", "ENOUGH", "FRIEND", "FRIENDS", "CALL", "CALLS", "LOOK", "MATCH", "RANGE"}:
            return ("K", "L", "OW1", "S")
        return None
    if tok == "TEAR":
        if (
            p in {"TO", "WILL", "CAN", "COULD", "SHOULD", "PLEASE", "DON'T", "DIDN'T", "DO", "NOT", "I", "WE", "YOU", "THEY"}
            or (p == "" and nx in {"THE", "A", "AN", "IT", "THIS", "THAT", "UP", "DOWN", "OUT", "OFF", "APART"})
            or nx in {"DOWN", "UP", "OUT", "OFF", "APART", "AWAY", "OPEN", "THROUGH"}
        ):
            return ("T", "EH1", "R")
        if (
            p in {"A", "THE", "ONE", "SINGLE", "EACH", "EVERY", "HER", "HIS", "MY", "YOUR", "THEIR", "SHED", "SHEDS", "WIPE", "WIPED", "FIRST", "LAST", "TINY", "SMALL", "BIG", "HOT", "WARM", "SALT", "SALTY", "SILENT"}
            or nx in {"FELL", "ROLLED", "DROPPED", "RAN", "STREAMED", "GLISTENED", "GAS", "DUCT", "DUCTS", "STAINED", "DROP", "DROPS"}
        ):
            return ("T", "IH1", "R")
        return None
    if tok == "USE":
        if p in {"THE", "A", "IN", "OF", "NO", "GOOD", "REAL", "FOR"}:
            return ("Y", "UW1", "S")
        if p in {"TO", "CAN", "WILL", "WE", "YOU", "I", "THEY", "DON'T"}:
            return ("Y", "UW1", "Z")
        return None
    if tok == "PRESENT":
        if p in {"TO", "WILL", "CAN", "COULD", "SHOULD", "WOULD", "MUST", "MAY", "MIGHT", "PLEASE", "WE", "I", "THEY", "YOU", "LET'S", "HELP"} or (
            p == "" and nx in {"THE", "A", "AN", "THIS", "THAT", "YOUR", "OUR", "MY", "IT", "THEM"}
        ):
            return ("P", "R", "IY0", "Z", "EH1", "N", "T")
        if p in {"THE", "A", "AT", "IN", "FOR", "IS", "WAS", "ARE", "WERE", "BE", "BEEN", "BEING", "STAY", "REMAIN", "BIRTHDAY", "CHRISTMAS", "WEDDING", "NICE", "LOVELY", "SPECIAL", "PERFECT", "WONDERFUL", "SMALL", "BIG", "GREAT", "MY", "YOUR", "HIS", "HER", "THIS", "THAT"} or nx in {"DAY", "TIME", "MOMENT", "TENSE", "COMPANY", "VALUE", "STATE", "FORM", "SYSTEM", "HERE", "THERE", "TODAY"}:
            return ("P", "R", "EH1", "Z", "AH0", "N", "T")
        return None
    if tok == "PROJECT":
        if p in {"TO", "WILL", "CAN"}:
            return ("P", "R", "AH0", "JH", "EH1", "K", "T")
        if p in {"THE", "A", "THIS", "THAT", "OUR", "MY", "NEW"}:
            return ("P", "R", "AA1", "JH", "EH0", "K", "T")
        return None
    if tok == "CONTENT":
        if p in {"IS", "ARE", "WAS", "WERE", "BE", "BEEN", "BEING", "FEEL", "FEELS", "FELT", "SEEM", "SEEMS", "SEEMED", "LOOK", "LOOKS", "LOOKED", "STAY", "REMAIN", "VERY", "QUITE", "SO", "PERFECTLY", "COMPLETELY", "ENTIRELY", "HAPPILY", "NOT"} or nx in {"WITH", "TO", "THERE", "HERE"}:
            return ("K", "AH0", "N", "T", "EH1", "N", "T")
        if p in {"THE", "A", "THIS", "THAT", "OUR", "MY", "YOUR", "HIS", "HER", "THEIR", "ITS", "NEW", "GOOD", "GREAT", "RICH", "HIGH", "LOW", "MAIN", "CORE", "FULL", "TOTAL", "AUDIO", "VIDEO", "WEB", "TEXT", "MEDIA", "DIGITAL", "ORIGINAL", "FRESH", "LOCAL", "OF", "WITH", "WITHOUT", "NO", "SOME", "ALL", "MORE", "LESS", "MUCH"} or nx in {"IS", "WAS", "ARE", "WERE", "CREATOR", "CREATORS", "FILTER", "DELIVERY", "MANAGEMENT", "WARNING", "POLICY", "TYPE", "LENGTH", "AREA", "BLOCK", "OF"}:
            return ("K", "AA1", "N", "T", "EH0", "N", "T")
        return None
    if tok == "LEAD":
        if nx in {"PIPE", "PIPES", "PAINT", "POISONING", "WEIGHT", "WEIGHTS", "BATTERY", "BATTERIES", "ACID", "SOLDER", "BULLET", "BULLETS", "SHOT", "PENCIL", "PENCILS", "BALLOON", "LINED", "FREE", "SHIELD", "SHIELDING", "APRON", "INGOT", "ORE", "SLAB", "SHEET", "SHEETS", "BOX", "GLASS", "CRYSTAL", "MELTS", "IS", "WAS"} or p in {"HEAVY", "SOLID", "PURE", "MOLTEN", "LIQUID", "TOXIC", "OF", "WITH", "LIKE"}:
            return ("L", "EH1", "D")
        return ("L", "IY1", "D")
    if tok == "WIND":
        if p in {"TO", "WILL", "CAN", "MUST", "PLEASE"} or nx in {"UP", "DOWN", "AROUND", "THE"}:
            return ("W", "AY1", "N", "D")
        return ("W", "IH1", "N", "D")
    if tok == "OBJECT":
        if p in {"TO", "WILL", "CAN", "WE", "I", "THEY", "DON'T"}:
            return ("AH0", "B", "JH", "EH1", "K", "T")
        if p in {"THE", "A", "AN", "THIS", "THAT", "EACH", "EVERY"}:
            return ("AA1", "B", "JH", "EH0", "K", "T")
        return None
    if tok == "PRODUCE":
        if p in {"THE", "THIS", "THAT", "OUR", "FRESH", "LOCAL", "ORGANIC", "FARM", "SEASONAL", "GREEN", "GROCERY", "BUY", "SELL", "SELLS"} or nx in {"IS", "WAS", "SECTION", "AISLE", "MARKET", "STAND", "DEPARTMENT"}:
            return ("P", "R", "OW1", "D", "UW0", "S")
        if p in {"TO", "WILL", "CAN", "COULD", "SHOULD", "WOULD", "MAY", "MIGHT", "MUST", "WE", "THEY", "I", "YOU", "DO", "DOES", "DID", "NOT", "DON'T", "HELP", "HELPS"}:
            return ("P", "R", "AH0", "D", "UW1", "S")
        return None
    if tok == "CONTRACT":
        if p in {"THE", "A", "THIS", "THAT", "OUR", "NEW", "SIGNED"}:
            return ("K", "AA1", "N", "T", "R", "AE0", "K", "T")
        if p in {"TO", "WILL", "CAN", "MAY"}:
            return ("K", "AH0", "N", "T", "R", "AE1", "K", "T")
        return None
    if tok == "MINUTE":
        if p in {"VERY", "SO", "TOO", "EXTREMELY", "QUITE", "SUCH", "MOST", "INCREDIBLY", "REALLY", "FAIRLY", "RATHER"} or nx in {"DETAIL", "DETAILS", "AMOUNT", "AMOUNTS", "PARTICLE", "PARTICLES", "TRACE", "TRACES", "QUANTITY", "QUANTITIES", "DIFFERENCE", "DIFFERENCES", "FRACTION", "CHANGES", "CHANGE", "CRACK", "CRACKS", "ORGANISM", "ORGANISMS", "SCALE", "INSPECTION", "EXAMINATION", "DEGREE", "MARGIN", "ERROR", "ERRORS", "VARIATION", "VARIATIONS"}:
            return ("M", "AY0", "N", "UW1", "T")
        return ("M", "IH1", "N", "AH0", "T")
    if tok == "BOW":
        prev_window = clause_before[-3:] if clause_before else ((p,) if p else ())
        if (
            p in {"TO", "WILL", "CAN", "COULD", "SHOULD", "MUST", "PLEASE", "DON'T", "I", "WE", "YOU", "THEY", "HE", "SHE", "DEEP", "LOW", "FINAL", "QUICK", "SLIGHT", "POLITE", "GRACEFUL", "FORMAL", "SOLEMN"}
            or (p == "" and nx in {"DOWN", "YOUR", "HIS", "HER", "THEIR", "TO", "BEFORE", "LOW"})
            or nx in {"DOWN", "LOW", "BEFORE", "HEAD", "HEADS", "OF", "TO"}
            or any(w in {"TAKE", "TAKES", "TOOK", "TAKEN", "TAKING", "MAKE", "MAKES", "MADE", "GIVE", "GIVES", "GAVE", "GIVEN"} for w in prev_window)
        ):
            return ("B", "AW1")
        if (
            nx in {"TIE", "TIES", "STRING", "AND", "ARROW", "ARROWS", "HUNTER", "LEGGED"}
            or any(w in {"TIE", "TIED", "TIES", "TYING", "UNTIE", "RIBBON", "RED", "BLUE", "PINK", "SILK", "SATIN", "NEAT", "PRETTY", "NICE", "LITTLE", "BIG", "ARCHER", "ARCHERY", "BENT", "BEND", "DRAW", "DREW", "DRAWN", "PULL", "PULLED", "VIOLIN", "CELLO", "FIDDLE", "WOODEN", "LONG", "CROSS", "SHOOT", "SHOT", "HOLD", "HELD", "CARRY", "CARRIED", "STRUNG", "STRING"} for w in prev_window)
            or p in {"A", "THE", "THIS", "THAT", "HIS", "HER", "MY", "YOUR"}
        ):
            return ("B", "OW1")
        return None
    if tok == "DESERT":
        if p in {"TO", "WILL", "CAN", "COULD", "SHOULD", "WOULD", "MUST", "MAY", "MIGHT", "NOT", "DON'T", "DIDN'T", "WON'T", "NEVER", "PLEASE", "I", "WE", "YOU", "THEY"} or nx in {"US", "ME", "HIM", "HER", "THEM", "YOU", "POST", "THEIR", "HIS", "OUR", "ITS"}:
            return ("D", "IH0", "Z", "ER1", "T")
        if p in {"THE", "A", "THIS", "THAT", "DRY", "HOT", "VAST", "GREAT", "SANDY", "SAHARA", "MOJAVE", "GOBI", "ARID", "OPEN", "EMPTY", "BARREN", "DEEP", "ACROSS", "THROUGH", "IN", "INTO", "OF"} or nx in {"IS", "WAS", "SAND", "SANDS", "SUN", "HEAT", "WIND", "WINDS", "STORM", "ISLAND", "FLOOR", "AIR", "NIGHT", "SKY", "LAND", "REGION", "AREA", "CLIMATE", "OASIS", "FOX", "ROSE"}:
            return ("D", "EH1", "Z", "ER0", "T")
        return None
    if tok == "REFUSE":
        if p in {"THE", "THIS", "THAT", "ALL", "SOME", "HOUSEHOLD", "SOLID", "MUNICIPAL", "INDUSTRIAL", "DOMESTIC", "TOXIC", "WET", "DRY", "OF", "WITH"} or nx in {"COLLECTION", "COLLECTOR", "TRUCK", "BIN", "BINS", "HEAP", "PILE", "DUMP", "DISPOSAL", "CHUTE", "SACK", "BAG", "BAGS", "IS", "WAS"}:
            return ("R", "EH1", "F", "Y", "UW2", "S")
        if p in {"TO", "WILL", "CAN", "COULD", "SHOULD", "WOULD", "MUST", "MAY", "I", "WE", "YOU", "THEY", "DO", "DID", "NOT", "DON'T", "DIDN'T", "NEVER", "ALWAYS", "SIMPLY", "FLATLY"} or nx in {"TO", "IT", "THEM", "HIM", "HER", "US", "ME", "ANY", "ALL"}:
            return ("R", "IH0", "F", "Y", "UW1", "Z")
        return None
    return None


def _lookup_with_morphology(lex: dict[str, list[int]], tok: str) -> list[int] | None:
    """Resolve words with acronym/modern precedence BEFORE lex, fixed morphology, & guarded compounds."""
    if tok in _BUILTIN_MODERN:
        return [SYM_TO_ID[p] for p in _BUILTIN_MODERN[tok] if p in SYM_TO_ID]
    if tok in _KNOWN_ACRONYMS:
        ps_acr: list[str] = []
        for ch in tok:
            ps_acr.extend(_LETTER_PHONES.get(ch, ()))
        return [SYM_TO_ID[p] for p in ps_acr if p in SYM_TO_ID]
    if tok in lex:
        return lex[tok]
    # 1. British -> American spelling variant
    for brit, us in _BRIT_TO_US:
        if len(tok) > len(brit) + 2 and tok.endswith(brit):
            cand = tok[: -len(brit)] + us
            if cand in lex:
                return lex[cand]
    # 2. Possessive / past-tense / plural inflections
    if tok.endswith("'S") and len(tok) > 3 and tok[:-2] in lex:
        stem = lex[tok[:-2]]
        last = stem[-1]
        if last in _SIBILANT_END:
            return stem + [SYM_TO_ID["IH0"], SYM_TO_ID["Z"]]
        if last in _VOICELESS_END:
            return stem + [SYM_TO_ID["S"]]
        return stem + [SYM_TO_ID["Z"]]
    if tok.endswith("ED") and len(tok) > 4:
        cands = [tok[:-1], tok[:-2]]
        if tok.endswith("IED") and len(tok) > 4:
            cands.append(tok[:-3] + "Y")
        if len(tok) > 5 and tok[-3] == tok[-4]:
            cands.append(tok[:-3])
        for st in cands:
            if st in lex:
                stem = lex[st]
                last = stem[-1]
                if last in _TD_END:
                    return stem + [SYM_TO_ID["IH0"], SYM_TO_ID["D"]]
                if last in _VOICELESS_END:
                    return stem + [SYM_TO_ID["T"]]
                return stem + [SYM_TO_ID["D"]]
    if tok.endswith("IES") and len(tok) > 4:
        yst = tok[:-3] + "Y"
        if yst in lex:
            return lex[yst] + [SYM_TO_ID["Z"]]
    if tok.endswith("IER") and len(tok) > 4:
        yst = tok[:-3] + "Y"
        if yst in lex:
            return lex[yst] + [SYM_TO_ID["ER0"]]
    if tok.endswith("S") and len(tok) > 3:
        cands_s = [tok[:-1]] + ([tok[:-2]] if tok.endswith("ES") and len(tok) > 4 else [])
        for st in cands_s:
            if st in lex:
                stem = lex[st]
                last = stem[-1]
                if last in _SIBILANT_END:
                    return stem + [SYM_TO_ID["IH0"], SYM_TO_ID["Z"]]
                if last in _VOICELESS_END:
                    return stem + [SYM_TO_ID["S"]]
                return stem + [SYM_TO_ID["Z"]]
    # 3. Productive derivational suffixes
    for suf, phs in _MORPH_SUFFIXES:
        if len(tok) > len(suf) + 2 and tok.endswith(suf):
            base = tok[: -len(suf)]
            cands_m = [base, base + "E"]
            if len(base) >= 3 and base[-1] == base[-2]:
                cands_m.append(base[:-1])
            for cand in cands_m:
                if cand in lex:
                    return lex[cand] + [SYM_TO_ID[p] for p in phs]
    # 4. Compound-word lexicon split with strict guardrails (both halves >= 4 chars, no function words!)
    if len(tok) >= 8 and tok.isalpha():
        for k in range(len(tok) - 4, 3, -1):
            left, right = tok[:k], tok[k:]
            if left in _FORBIDDEN_COMPOUND_PARTS or right in _FORBIDDEN_COMPOUND_PARTS:
                continue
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
        return tok in V4_PAUSE_TOKENS

    def _is_meta_tok(self, tok: str) -> bool:
        return tok in ("<quote_open>", "<quote_close>")

    def _first_phone_is_vowel(self, tok: str) -> bool:
        if self._is_pause_tok(tok) or self._is_meta_tok(tok):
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
        v4_textplan: bool = False,
        breath_rate: float = 1.0,
    ) -> list[int]:
        if v4_textplan:
            v3_textplan = True
        toks = normalize_text_tokens(
            text,
            punctuation_prosody=(punctuation_prosody or v3_textplan or v4_textplan),
            v3_mode=v3_textplan,
            v4_mode=v4_textplan,
        )
        pmap = V4_PAUSE_TOKENS if v4_textplan else (V3_PAUSE_TOKENS if v3_textplan else PAUSE_TOKENS)
        all_pauses = {SIL_ID, *V4_PAUSE_TOKENS.values(), LIST_ITEM_ID}
        out: list[int] = [SIL_ID] if add_edge_sil else []

        def _emit_word(
            tok: str,
            prev_tok: str | None,
            next_tok: str | None,
            clause_before: list[str] | tuple[str, ...] = (),
            clause_after: list[str] | tuple[str, ...] = (),
        ) -> None:
            next_v = self._first_phone_is_vowel(next_tok) if next_tok is not None else False
            ctx = disambiguate_context_word(prev_tok, tok, next_tok, next_v, clause_before, clause_after)
            if ctx is not None:
                out.extend(SYM_TO_ID[p] for p in ctx if p in SYM_TO_ID)
                return
            ids = _lookup_with_morphology(self.lexicon, tok)
            if ids is None:
                ids = fallback_g2p_word(tok)
            out.extend(ids)

        def _is_list_comma(comma_idx: int, clause_words: list[str]) -> bool:
            if not v4_textplan or len(clause_words) == 0 or len(clause_words) > 3:
                return False
            k = comma_idx + 1
            if k >= len(toks):
                return False
            if toks[k] in ("AND", "OR"):
                return True
            while k < len(toks):
                item_len = 0
                while k < len(toks) and not self._is_pause_tok(toks[k]) and not self._is_meta_tok(toks[k]):
                    item_len += 1
                    k += 1
                if item_len == 0 or item_len > 3:
                    return False
                if k < len(toks) and toks[k] == ",":
                    k += 1
                    if k < len(toks) and toks[k] in ("AND", "OR"):
                        return True
                    continue
                return False
            return False

        if v3_textplan or v4_textplan:
            idx = 0
            words_since_breath = 0
            breath_thresh = int(max(8, min(48, round(18.0 / breath_rate)))) if breath_rate > 0.05 else 10**9
            while idx < len(toks):
                if toks[idx] == "<quote_open>":
                    if v4_textplan:
                        out.append(QUOTE_OPEN_ID)
                    idx += 1
                    continue
                if toks[idx] == "<quote_close>":
                    if v4_textplan:
                        out.append(QUOTE_CLOSE_ID)
                    idx += 1
                    continue
                start = idx
                while idx < len(toks) and not self._is_pause_tok(toks[idx]) and not self._is_meta_tok(toks[idx]):
                    idx += 1
                words = toks[start:idx]
                end_p = toks[idx] if (idx < len(toks) and self._is_pause_tok(toks[idx])) else None
                if words:
                    out.append(classify_clause_phrase_type(words, end_p))
                    for wi, w in enumerate(words):
                        prev_w = words[wi - 1] if wi > 0 else None
                        next_w = words[wi + 1] if wi + 1 < len(words) else None
                        _emit_word(w, prev_w, next_w, words[:wi], words[wi + 1 :])
                    words_since_breath += len(words)
                if end_p is not None:
                    is_list_comma = end_p == "," and _is_list_comma(idx, words)
                    if is_list_comma:
                        out.append(LIST_ITEM_ID)
                    else:
                        pid = pmap[end_p]
                        if pid == B_PARAGRAPH_ID and out and out[-1] in (SP_LONG_ID, QUESTION_ID, EXCLAMATION_ID):
                            out.append(pid)
                        elif out and out[-1] not in all_pauses:
                            out.append(pid)
                    has_more = any(not self._is_pause_tok(t) and not self._is_meta_tok(t) for t in toks[idx + 1 :])
                    if v4_textplan and has_more and words_since_breath >= breath_thresh and end_p in (".", "?", "!", "\n\n", ";", ":"):
                        out.append(BREATH_ID if end_p in ("\n\n", ".", "?", "!") else BREATH_SOFT_ID)
                        words_since_breath = 0
                    idx += 1
        else:
            for ti, tok in enumerate(toks):
                if self._is_meta_tok(tok):
                    continue
                if tok in pmap:
                    if out and out[-1] not in (SIL_ID, *pmap.values()):
                        out.append(pmap[tok])
                elif tok in V4_PAUSE_TOKENS:
                    pid = SP_LONG_ID if tok == "\n\n" else SP_SHORT_ID
                    if out and out[-1] not in (SIL_ID, *pmap.values()):
                        out.append(pid)
                else:
                    prv = toks[ti - 1] if ti > 0 and not self._is_pause_tok(toks[ti - 1]) else None
                    nxt = toks[ti + 1] if ti + 1 < len(toks) and not self._is_pause_tok(toks[ti + 1]) else None
                    _emit_word(tok, prv, nxt)
        if add_edge_sil and (not out or out[-1] != SIL_ID):
            out.append(SIL_ID)
        return out
