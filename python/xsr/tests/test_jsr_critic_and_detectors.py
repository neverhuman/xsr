"""Tests for frozen differentiable JsrAsrCritic (`~/jsr/` D2_S_960h) and 12-Detector Quality Suite."""
from __future__ import annotations

import glob
import io
import os
import tempfile

import numpy as np
import pyarrow.parquet as pq
import pytest
import soundfile as sf
import torch

from xsr.features import SAMPLE_RATE, LogMel, pcm_to_float
from xsr.jsr_critic import JsrAsrCritic
from xsr.quality_detectors import (
    analyze_signal_quality,
    compute_mcd_db,
    compute_pesq_stoi,
    compute_wer_cer,
    evaluate_tts_batch,
)

JSR_CKPT = "/mnt/xbabe3-external/jsr/runs/train/D2_S_960h/model-00100000.pt"
JSR_TOK = "/mnt/xbabe3-external/jsr/tokenizers/librispeech_train_bpe1024.model"
DEV_PARQUET = "/mnt/xbabe3-external/jsr/corpora/librispeech/hf_parquet/all/validation.clean"
ISOSYLL_BIN = "/mnt/xbabe3-external/xsr/tools/isosyll/isosyll-v5.0.0-x86_64-linux/bin/isosyll"
ISOSYLL_MODEL = "/mnt/xbabe3-external/xsr/tools/isosyll/model/isosyll-model"


def _load_real_dev_utts(n: int = 3):
    shards = sorted(glob.glob(os.path.join(DEV_PARQUET, "*.parquet")))
    assert shards, "validation.clean shards missing"
    tbl = pq.read_table(shards[0], columns=["id", "text", "audio"])
    rows = []
    for uid, txt, aud in zip(
        tbl.column("id").to_pylist(),
        tbl.column("text").to_pylist(),
        tbl.column("audio").to_pylist(),
        strict=True,
    ):
        raw = aud["bytes"] if isinstance(aud, dict) else aud
        pcm, sr = sf.read(io.BytesIO(raw), dtype="int16")
        if sr == SAMPLE_RATE and 2.0 <= len(pcm) / sr <= 8.0:
            rows.append((uid, txt, pcm))
        if len(rows) >= n:
            break
    return rows


@pytest.mark.skipif(not os.path.exists(JSR_CKPT), reason="JSR D2_S_960h checkpoint not available")
def test_jsr_critic_real_transcription_and_differentiable_grad():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    critic = JsrAsrCritic(JSR_CKPT, JSR_TOK).to(device)
    rows = _load_real_dev_utts(2)
    logmel = LogMel()

    mels = [logmel(pcm_to_float(r[2])) for r in rows]
    max_t = max(m.shape[0] for m in mels)
    mel_batch = torch.zeros((len(mels), max_t, 80), dtype=torch.float32)
    mel_lens = torch.tensor([m.shape[0] for m in mels], dtype=torch.long)
    for i, m in enumerate(mels):
        mel_batch[i, : m.shape[0]] = m

    mel_batch = mel_batch.to(device)
    mel_lens = mel_lens.to(device)
    texts = [r[1] for r in rows]

    # 1. Verify exact bit-aligned JSR CTC decode on real LibriSpeech audio recovers real words (<15% WER)!
    hyps = critic.greedy_ctc_decode(mel_batch, mel_lens)
    wer, _, _ = compute_wer_cer(texts, hyps)
    assert wer < 15.0, f"JsrAsrCritic greedy CTC WER too high on real audio ({wer:.1f}%): {list(zip(texts, hyps))}"

    # 2. Verify differentiable gradients flow cleanly into mel_pred while 100% of critic stays frozen!
    mel_pred = (mel_batch + 0.05 * torch.randn_like(mel_batch)).detach().requires_grad_(True)
    res = critic.losses(mel_pred, mel_batch, mel_lens, texts=texts)
    assert torch.isfinite(res["l_jsr_ctc"]) and res["l_jsr_ctc"].item() > 0.0
    assert torch.isfinite(res["l_jsr_feat"]) and res["l_jsr_feat"].item() > 0.0
    (res["l_jsr_ctc"] + res["l_jsr_feat"]).backward()
    assert mel_pred.grad is not None and torch.isfinite(mel_pred.grad).all()
    assert float(mel_pred.grad.abs().mean().item()) > 1e-6
    for name, p in critic.named_parameters():
        assert p.grad is None, f"Frozen JsrAsrCritic parameter {name} unexpectedly received grad!"


def test_quality_detectors_catch_synthetic_failures_and_pass_clean_speech():
    # 1. Synthetic failure detection (dead silence, clipping, white-noise buzz)
    sr = SAMPLE_RATE
    silent = np.zeros(sr * 2, dtype=np.float32)
    r_sil = analyze_signal_quality(silent, sr=sr, ref_text="hello world")
    assert r_sil.dead_silence and "dead_silence" in r_sil.alarms

    clipped = np.ones(sr * 2, dtype=np.float32)
    r_clip = analyze_signal_quality(clipped, sr=sr, ref_text="hello world")
    assert r_clip.clipping_pct > 90.0 and "clipping" in r_clip.alarms

    buzz = np.random.default_rng(0).uniform(-0.3, 0.3, size=sr * 2).astype(np.float32)
    r_buzz = analyze_signal_quality(buzz, sr=sr, ref_text="hello world")
    assert "noisy_or_buzzing" in r_buzz.alarms

    if not os.path.exists(DEV_PARQUET) or not os.path.exists(ISOSYLL_BIN):
        return

    # 2. Clean real LibriSpeech speech must pass Dual-Oracle (isosyll v5 + faster-whisper) + PESQ/STOI/MCD!
    rows = _load_real_dev_utts(2)
    with tempfile.TemporaryDirectory() as td:
        uids, refs, wps = [], [], []
        for uid, txt, pcm in rows:
            wf = pcm_to_float(pcm).numpy()
            p, st = compute_pesq_stoi(wf, wf, sr=sr)
            assert p > 4.0 and st > 0.99
            assert compute_mcd_db(wf, wf, sr=sr) < 1e-3
            wp = os.path.join(td, f"{uid}.wav")
            sf.write(wp, wf, sr)
            uids.append(uid)
            refs.append(txt)
            wps.append(wp)

        rep = evaluate_tts_batch(
            uids=uids,
            refs=refs,
            wav_paths=wps,
            ref_wav_paths=wps,
            isosyll_bin=ISOSYLL_BIN,
            isosyll_model=ISOSYLL_MODEL,
            whisper_model="tiny.en",
            whisper_threads=4,
            worst_out_dir=os.path.join(td, "worst"),
        )
        assert rep["wer_isosyll_pct"] is not None and rep["wer_isosyll_pct"] < 10.0, rep
        assert rep["wer_whisper_pct"] is not None and rep["wer_whisper_pct"] < 10.0, rep
        assert rep["dead_silence_pct"] == 0.0 and rep["clipping_utts_pct"] == 0.0
        assert os.path.exists(os.path.join(td, "worst", "worst5.json"))
