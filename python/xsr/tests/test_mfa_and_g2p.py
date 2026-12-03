from __future__ import annotations

import glob
import io
import os

import pyarrow.parquet as pq
import soundfile as sf

from xsr.features import num_mel_frames
from xsr.g2p import (
    SIL_ID,
    SP_LONG_ID,
    SP_SHORT_ID,
    VOCAB_SIZE,
    LexiconG2P,
    MfaPhoneStore,
    fallback_g2p_word,
    normalize_text_tokens,
)


def test_text_norm_and_g2p():
    toks = normalize_text_tokens("Dr. Smith paid 42 dollars, then left!")
    assert toks == ["DOCTOR", ".", "SMITH", "PAID", "FORTY", "TWO", "DOLLARS", ",", "THEN", "LEFT", "."]

    g2p = LexiconG2P({"HELLO": [33 + 6, 22 + 6, 42 + 6, 46 + 6]})
    ids = g2p.encode("Hello, world!")
    assert ids[0] == SIL_ID and ids[-1] == SIL_ID
    assert SP_SHORT_ID in ids
    assert SP_LONG_ID in ids
    assert all(0 <= i < VOCAB_SIZE for i in ids)

    oov = fallback_g2p_word("PHONATION")
    assert len(oov) >= 4
    assert all(6 <= i < VOCAB_SIZE for i in oov)


def test_mfa_durations_sum_exact_on_real_librispeech():
    mfa_path = "/mnt/xbabe3-external/jsr/h48-latency/data/mfa_train960_v1/mfa_phones_train960_v1.npz"
    pq_dir = "/mnt/xbabe3-external/jsr/corpora/librispeech/hf_parquet/all/train.clean.100"
    if not (os.path.exists(mfa_path) and os.path.isdir(pq_dir)):
        return
    mfa = MfaPhoneStore(mfa_path)
    shard = sorted(glob.glob(os.path.join(pq_dir, "*.parquet")))[0]
    tbl = pq.read_table(shard, columns=["id", "audio"]).slice(0, 50)
    checked = 0
    for uid, aud in zip(tbl.column("id").to_pylist(), tbl.column("audio").to_pylist(), strict=True):
        pcm, sr = sf.read(io.BytesIO(aud["bytes"]), dtype="int16")
        assert sr == 16000
        nf = num_mel_frames(len(pcm))
        res = mfa.aligned_tokens_and_durations(uid, nf)
        assert res is not None, f"missing alignment for {uid}"
        toks, durs = res
        assert int(durs.sum()) == nf
        assert (durs > 0).all()
        assert (toks >= 0).all() and (toks < VOCAB_SIZE).all()
        checked += 1
    assert checked == 50
