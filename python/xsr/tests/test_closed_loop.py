"""Verification suite for Profound Closed-Loop `XSR <-> JSR` TTS-MWER, Soft-LR, QAT, Soup & G2P."""
from __future__ import annotations

import os

import pytest
import torch

from xsr.g2p import ID_TO_SYM, SYM_TO_ID, LexiconG2P
from xsr.models.acoustic import (
    ACOUSTIC_PRESETS,
    SubFrameLengthRegulator,
    XsrAcousticModel,
    soft_upsample_100hz,
)
from xsr.models.vocos import VOCOS_PRESETS, XsrVocos
from xsr.qat import Int8Linear, apply_int8_qat, fake_quant_rows, int8_weight_ste
from xsr.quality_detectors import compute_wer_cer_normalized
from xsr.soup import average_checkpoints

JSR_CKPT = "/mnt/xbabe3-external/jsr/runs/train/D2_S_960h/model-00100000.pt"
JSR_BPE1024 = "/mnt/xbabe3-external/jsr/tokenizers/librispeech_train_bpe1024.model"
JSR_BPE4096 = "/mnt/xbabe3-external/jsr/tokenizers/librispeech_train_bpe4096.model"


def test_soft_lr_duration_gradients() -> None:
    """STE Soft-LR must produce exact discrete forward frames AND non-zero gradients to predicted durations."""
    torch.manual_seed(7)
    lr = SubFrameLengthRegulator(d_txt=32, d_dec=48)
    h = torch.randn(2, 6, 32, requires_grad=True)
    pred_durs = torch.tensor(
        [
            [4.2, 6.8, 3.1, 5.4, 4.9, 1.0],
            [3.7, 5.2, 6.1, 4.4, 3.8, 5.1],
        ],
        requires_grad=True,
    )
    phone_lens = torch.tensor([5, 6])

    x25_ste, len25_ste, len100_ste = lr.forward_soft(h, pred_durs, phone_lens, use_ste=True)
    # Discrete forward must match hard regulator frame-for-frame!
    mask = torch.arange(6)[None] < phone_lens[:, None]
    d_hard = pred_durs.detach().round().long().clamp(min=1).masked_fill(~mask, 0)
    x25_hard, len25_hard, len100_hard = lr(h.detach(), d_hard, max_t100=x25_ste.shape[1] * 4)
    assert torch.equal(len25_ste, len25_hard)
    assert torch.equal(len100_ste, len100_hard.clamp(max=x25_ste.shape[1] * 4))
    assert torch.allclose(x25_ste, x25_hard, atol=1e-5)

    # Backward through a downstream target must produce finite non-zero gradients wrt pred_durs!
    target = torch.randn_like(x25_ste)
    loss = (x25_ste - target).pow(2).mean()
    loss.backward()
    assert pred_durs.grad is not None
    assert torch.isfinite(pred_durs.grad).all()
    assert pred_durs.grad[mask].abs().sum().item() > 1e-4

    # Pure soft upsampling without STE is smooth and finite
    exp_pure, _, _ = soft_upsample_100hz(h.detach(), pred_durs.detach(), phone_lens)
    assert exp_pure.shape[-1] == 34
    assert torch.isfinite(exp_pure).all()


def test_int8_qat_matches_rust_quant() -> None:
    """Int8Linear fake quantization must match Rust per-row centered INT8 activations & symmetric INT8 weights."""
    torch.manual_seed(42)
    # 1. Per-output-channel symmetric weight quantization (`PackedI8`)
    w = torch.randn(16, 32)
    wq = int8_weight_ste(w)
    scale = w.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 127.0
    wq_ref = torch.round(w / scale).clamp(-127.0, 127.0) * scale
    assert torch.allclose(wq, wq_ref, atol=1e-6)

    # 2. Per-row centered symmetric activation quantization (`quantize_row`)
    x_act = torch.randn(8, 32) + 2.5
    xq = fake_quant_rows(x_act)
    hi = x_act.amax(dim=-1, keepdim=True)
    lo = x_act.amin(dim=-1, keepdim=True)
    c = 0.5 * (hi + lo)
    half = 0.5 * (hi - lo)
    xq_ref = torch.clamp(torch.round((x_act - c) * (127.0 / half)), -127.0, 127.0) * (half / 127.0) + c
    assert torch.allclose(xq, xq_ref, atol=1e-5)

    cfg = ACOUSTIC_PRESETS["XSR_TINY"]
    model = XsrAcousticModel(cfg)
    keys_before = set(model.state_dict().keys())
    rep_names = apply_int8_qat(model)
    assert len(rep_names) > 10
    assert any(isinstance(m, Int8Linear) for m in model.modules())
    # Exact identical state_dict keys so exporter & StreamSync stay 100% compatible!
    assert set(model.state_dict().keys()) == keys_before

    # Gradients flow through STE Int8Linear cleanly
    x = torch.randint(1, 20, (2, 8))
    x_lens = torch.tensor([8, 6])
    spk = torch.tensor([0, 1])
    out = model.forward_closed_loop(x, x_lens, spk, chunk=4, text_chunk=8, max_t100=80)
    out["mel_raw"].pow(2).mean().backward()
    grads = [p.grad.abs().sum().item() for p in model.parameters() if p.grad is not None]
    assert sum(grads) > 0.0


def test_compound_and_derivational_g2p_parity() -> None:
    """New derivational & compound-word rules fix HOMECOMING and IDEALISATION cleanly."""
    lex = {
        "HOME": [SYM_TO_ID[p] for p in ("HH", "OW1", "M")],
        "COMING": [SYM_TO_ID[p] for p in ("K", "AH1", "M", "IH0", "NG")],
        "IDEAL": [SYM_TO_ID[p] for p in ("AY0", "D", "IY1", "L")],
        "CARE": [SYM_TO_ID[p] for p in ("K", "EH1", "R")],
        "FREE": [SYM_TO_ID[p] for p in ("F", "R", "IY1")],
    }
    g2p = LexiconG2P(lex)
    assert [ID_TO_SYM[i] for i in g2p.encode("HOMECOMING", add_edge_sil=False)] == [
        "HH", "OW1", "M", "K", "AH1", "M", "IH0", "NG",
    ]
    assert [ID_TO_SYM[i] for i in g2p.encode("CAREFREE", add_edge_sil=False)] == [
        "K", "EH1", "R", "F", "R", "IY1",
    ]
    ideal = [ID_TO_SYM[i] for i in g2p.encode("IDEALISATION", add_edge_sil=False)]
    assert ideal[:4] == ["AY0", "D", "IY1", "L"]
    assert ideal[-2:] == ["AH0", "N"]

    # Normalized Whisper WER removes pure digit/currency formatting diffs (1906 vs NINETEEN O SIX, $25 vs TWENTY FIVE DOLLARS)
    w_norm, _, _ = compute_wer_cer_normalized(
        ["IN NINETEEN O SIX IT COST TWENTY FIVE DOLLARS"],
        ["in 1906 it cost $25"],
    )
    assert w_norm == 0.0


def test_soup_averaging(tmp_path) -> None:
    """Top-K SWA soup averages weights cleanly and produces finite state dict."""
    cfg = ACOUSTIC_PRESETS["XSR_TINY"]
    m1 = XsrAcousticModel(cfg)
    m2 = XsrAcousticModel(cfg)
    with torch.no_grad():
        for p1, p2 in zip(m1.parameters(), m2.parameters(), strict=True):
            p1.fill_(1.0)
            p2.fill_(3.0)
    p1 = str(tmp_path / "c1.pt")
    p2 = str(tmp_path / "c2.pt")
    out = str(tmp_path / "soup.pt")
    torch.save({"model": m1.state_dict(), "ema": m1.state_dict(), "step": 100}, p1)
    torch.save({"model": m2.state_dict(), "ema": m2.state_dict(), "step": 200}, p2)

    average_checkpoints([p1, p2], out)
    ck = torch.load(out, map_location="cpu", weights_only=False)
    assert ck["step"] == 200
    param_names = {n for n, _ in m1.named_parameters()}
    for k, v in ck["ema"].items():
        if k in param_names and v.is_floating_point():
            assert torch.allclose(v, torch.full_like(v, 2.0), atol=1e-6)


@pytest.mark.skipif(
    not (os.path.exists(JSR_CKPT) and os.path.exists(JSR_BPE1024) and os.path.exists(JSR_BPE4096)),
    reason="JSR D2_S_960h checkpoint/tokenizers not mounted",
)
def test_closed_loop_vocos_to_jsr_e2e_backward() -> None:
    """End-to-end differentiable round-trip: XSR Soft-LR -> Vocos -> istft -> Noise -> LogMel -> JSR RNN-T MWER + CTC + LPIPS."""
    from xsr.features import LogMel
    from xsr.jsr_critic import JsrAsrCritic, perturb_waveform_anti_gaming

    torch.manual_seed(123)
    ac = XsrAcousticModel(ACOUSTIC_PRESETS["XSR_TINY"])
    # Bias duration head so untrained random tiny model emits ~60-96 frames (> 4x BPE tokens for CTC+RNN-T!)
    with torch.no_grad():
        ac.dur_pred.out.bias.fill_(1.8)
    voc = XsrVocos(VOCOS_PRESETS["VOCOS_S"]).eval()
    for p in voc.parameters():
        p.requires_grad_(False)
    critic = JsrAsrCritic(JSR_CKPT, JSR_BPE1024, rnnt_tokenizer_path=JSR_BPE4096).eval()
    logmel = LogMel(differentiable=True)

    assert critic.has_rnnt is True
    assert critic.predictor is not None and critic.joiner is not None

    x = torch.randint(1, 30, (2, 16))
    x_lens = torch.tensor([16, 14])
    spk = torch.tensor([0, 1])
    texts = ["HELLO WORLD", "TEST SPEECH"]

    cl_out = ac.forward_closed_loop(x, x_lens, spk, chunk=4, text_chunk=8, max_t100=120)
    mel_syn = cl_out["mel_raw"]
    mel_lens = cl_out["len_100"]
    wav_syn = voc(mel_syn)
    wav_pert = perturb_waveform_anti_gaming(wav_syn)

    # Batched differentiable LogMel round-trip matching JSR frontend
    mel_rt = logmel(wav_pert)
    rt_lens = mel_lens.clamp(max=mel_rt.shape[1])

    mel_ref = torch.randn_like(mel_rt)
    jres = critic.closed_loop_losses(
        mel_pred_raw=mel_rt,
        mel_lens=rt_lens,
        texts=texts,
        mel_real_raw=mel_ref,
        chunk=4,
        use_mwer=True,
        mwer_beam=2,
    )
    loss = (
        0.25 * jres["l_jsr_mwer"]
        + 0.10 * jres["l_jsr_rnnt"]
        + 0.05 * jres["l_jsr_ctc"]
        + 0.15 * jres["l_jsr_feat"]
    )
    assert torch.isfinite(loss)
    assert jres["l_jsr_rnnt"].item() > 0.0
    assert jres["l_jsr_ctc"].item() > 0.0
    assert jres["l_jsr_feat"].item() > 0.0

    loss.backward()
    # Both duration predictor AND acoustic decoder must receive non-zero gradients from JSR RNN-T!
    dur_grad = sum(
        p.grad.abs().sum().item()
        for p in ac.dur_pred.parameters()
        if p.grad is not None
    )
    dec_grad = sum(
        p.grad.abs().sum().item()
        for p in ac.decoder.parameters()
        if p.grad is not None
    )
    assert dur_grad > 0.0, "Duration predictor did not receive gradient from closed-loop JSR critic!"
    assert dec_grad > 0.0, "Acoustic decoder did not receive gradient from closed-loop JSR critic!"


def test_batched_rnnt_beam_search_matches_single() -> None:
    """Vectorized batched `_modified_beam_search` must match per-utterance single-item decoding exactly."""
    from xsr.jsr_critic import _JsrJoiner, _JsrPredictor, _modified_beam_search

    torch.manual_seed(99)
    pred = _JsrPredictor(32, 16, 24, 2).eval()
    join = _JsrJoiner(20, 24, 32, "tanh").eval()
    enc_p = torch.randn(3, 12, 24)
    lens = torch.tensor([12, 8, 10])

    batched = _modified_beam_search(pred, join, enc_p, lens, beam=4)
    assert len(batched) == 3
    for b in range(3):
        single = _modified_beam_search(pred, join, enc_p[b : b + 1], lens[b : b + 1], beam=4)[0]
        assert batched[b][0][0] == single[0][0]
        assert abs(batched[b][0][1] - single[0][1]) < 1e-4


@pytest.mark.skipif(
    not (
        os.path.exists("/mnt/xbabe3-external/jsr/corpora/librispeech/hf_parquet/all/train.clean.100")
        and os.path.exists("/mnt/xbabe3-external/xsr/cache/libri460_v1/speakers.json")
    ),
    reason="LibriSpeech parquet or cache not mounted",
)
def test_prefetch_batch_stream_multiworker() -> None:
    """Multi-worker `AcousticParquetStream(prefetch_workers=3)` yields valid batches cleanly without hanging."""
    from xsr.data import AcousticParquetStream

    stream = AcousticParquetStream(
        parquet_root="/mnt/xbabe3-external/jsr/corpora/librispeech/hf_parquet/all",
        splits=["train.clean.100"],
        mfa_path="/mnt/xbabe3-external/jsr/h48-latency/data/mfa_train960_v1/mfa_phones_train960_v1.npz",
        speakers_json="/mnt/xbabe3-external/xsr/cache/libri460_v1/speakers.json",
        f0_cache_path="/mnt/xbabe3-external/xsr/cache/libri460_v1/f0_energy.npz",
        batch_seconds=40.0,
        max_batch_size=8,
        prefetch_workers=3,
        pin_memory=False,
    )
    it = iter(stream)
    batches = [next(it) for _ in range(3)]
    it.close()
    assert len(batches) == 3
    for b in batches:
        assert b.phone_ids.ndim == 2 and b.mels.ndim == 3 and b.mels.shape[-1] == 80
        assert int(b.mel_lens.sum().item()) > 0

