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

from xsr.features import num_mel_frames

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
ID_TO_SYM = list(SYMBOLS)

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
        self, uid: str, n_mel_frames: int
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

        for p, sm, em in zip(pids.tolist(), s_ms.tolist(), e_ms.tolist(), strict=True):
            sf = max(cursor, min(n_mel_frames, (sm + 5) // 10))
            ef = max(sf, min(n_mel_frames, (em + 5) // 10))
            gap = sf - cursor
            if gap > 0:
                if not tokens:
                    tokens.append(SIL_ID)
                    durs.append(gap)
                elif gap >= LONG_PAUSE_MIN_FRAMES:
                    tokens.append(SP_LONG_ID)
                    durs.append(gap)
                elif gap >= SHORT_PAUSE_MIN_FRAMES:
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
_TENS = ("", "", "TWENTY", "THIRTY", "FORTY", "FIFTY", "SIXTY", "SEVENTY", "EIGHTY", "NINETY")
_ABBREV = {
    "MR": "MISTER", "MRS": "MISSUS", "MS": "MIZ", "DR": "DOCTOR",
    "ST": "SAINT", "JR": "JUNIOR", "SR": "SENIOR", "PROF": "PROFESSOR",
    "VS": "VERSUS", "ETC": "ET CETERA",
}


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


_TOKEN_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?|\d+|[.,!?;:\-—]")


def normalize_text_tokens(text: str) -> list[str]:
    """Normalize English text into uppercase words and canonical pause markers (',' / '.')."""
    out: list[str] = []
    for tok in _TOKEN_RE.findall(text):
        if tok in (".", "!", "?"):
            out.append(".")
        elif tok in (",", ";", ":", "—", "-"):
            out.append(",")
        elif tok.isdigit():
            out.extend(int_to_words(int(tok)).split())
        else:
            u = tok.upper()
            if u in _ABBREV:
                out.extend(_ABBREV[u].split())
            else:
                out.append(u)
    return out


# Deterministic grapheme-to-phoneme fallback rules for OOV words (exact mirror in Rust).
_DIGRAPH_RULES: list[tuple[str, tuple[str, ...]]] = [
    ("TION", ("SH", "AH0", "N")),
    ("SION", ("ZH", "AH0", "N")),
    ("IGHT", ("AY1", "T")),
    ("OUGH", ("OW1",)),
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
    """Deterministic rule-based OOV grapheme-to-phoneme fallback (returns XSR token IDs)."""
    w = re.sub(r"[^A-Z]", "", word.upper())
    if not w:
        return []
    phones: list[str] = []
    i = 0
    n = len(w)
    while i < n:
        # Silent trailing E for words longer than 2 letters.
        if i == n - 1 and w[i] == "E" and n > 2 and phones:
            i += 1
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
            ps = _CHAR_RULES.get(w[i], ())
            phones.extend(ps)
            i += 1
    return [SYM_TO_ID[p] for p in phones if p in SYM_TO_ID]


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

    def encode(self, text: str, add_edge_sil: bool = True) -> list[int]:
        toks = normalize_text_tokens(text)
        out: list[int] = [SIL_ID] if add_edge_sil else []
        for tok in toks:
            if tok == ",":
                if out and out[-1] not in (SIL_ID, SP_SHORT_ID, SP_LONG_ID):
                    out.append(SP_SHORT_ID)
            elif tok == ".":
                if out and out[-1] not in (SIL_ID, SP_SHORT_ID, SP_LONG_ID):
                    out.append(SP_LONG_ID)
            else:
                ids = self.lexicon.get(tok)
                if ids is None:
                    ids = fallback_g2p_word(tok)
                out.extend(ids)
        if add_edge_sil and (not out or out[-1] != SIL_ID):
            out.append(SIL_ID)
        return out
