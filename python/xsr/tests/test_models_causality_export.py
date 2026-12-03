from __future__ import annotations

import os
import tempfile

import torch
from safetensors.torch import load_file

from xsr.data import AcousticBatch
from xsr.export import export_bundle, fold_conformer_layerscale, fold_vocos_layerscale
from xsr.features import samples_for_frames
from xsr.models.acoustic import ACOUSTIC_PRESETS, XsrAcousticModel
from xsr.models.conformer import ConformerConfig, ConformerTrunk
from xsr.models.vocos import (
    VOCOS_PRESETS,
    MultiPeriodDiscriminator,
    MultiResolutionDiscriminator,
    MultiScaleMelLoss,
    XsrVocos,
    discriminator_hinge_loss,
    feature_matching_loss,
    generator_hinge_loss,
)


def test_conformer_trunk_chunk_causality():
    torch.manual_seed(0)
    for fam in ("dense", "multirate"):
        cfg = ConformerConfig(
            d_model=64, n_heads=4, kv_heads=2, ffn_mult=2, conv_kernel=5,
            chunk=4, left_context=16, dropout=0.0, family=fam,
            n_blocks=3, lower_blocks=1, middle_blocks=2, final_blocks=1, d_spk=16,
        )
        trunk = ConformerTrunk(cfg).eval()
        x1 = torch.randn(2, 16, 64)
        x2 = x1.clone()
        # Perturb everything starting at chunk 2 (frame 8 onward)
        x2[:, 8:, :] += 5.0
        lens = torch.tensor([16, 16])
        spk = torch.randn(2, 16)
        with torch.no_grad():
            y1 = trunk(x1, lens, spk=spk, chunk=4)
            y2 = trunk(x2, lens, spk=spk, chunk=4)
        assert (y1[:, :8] - y2[:, :8]).abs().max().item() < 1e-5, f"{fam} leaked future chunk"


def test_vocos_causality_and_gan_backward():
    torch.manual_seed(1)
    voc = XsrVocos(VOCOS_PRESETS["VOCOS_TINY"]).eval()
    m1 = torch.randn(1, 32, 80)
    m2 = m1.clone()
    m2[:, 16:, :] += 3.0
    with torch.no_grad():
        re1, im1 = voc.forward_spec(m1)
        re2, im2 = voc.forward_spec(m2)
    assert (re1[:, :16] - re2[:, :16]).abs().max().item() < 1e-5
    assert (im1[:, :16] - im2[:, :16]).abs().max().item() < 1e-5

    # Forward/backward with MPD + MRD + MultiScaleMelLoss
    voc.train()
    mel = torch.randn(2, 32, 80)
    wav = torch.randn(2, samples_for_frames(32))
    wav_hat, bal = voc(mel, return_balancer=True)
    assert wav_hat.shape == wav.shape
    mpd = MultiPeriodDiscriminator()
    mrd = MultiResolutionDiscriminator()
    mel_fn = MultiScaleMelLoss()
    yr, yg, fmr, fmg = mpd(wav, wav_hat)
    yr2, yg2, fmr2, fmg2 = mrd(wav, wav_hat)
    ld = discriminator_hinge_loss(yr, yg) + discriminator_hinge_loss(yr2, yg2)
    lg = (
        45.0 * mel_fn(wav, wav_hat)
        + generator_hinge_loss(yg)
        + generator_hinge_loss(yg2)
        + 2.0 * (feature_matching_loss(fmr, fmg) + feature_matching_loss(fmr2, fmg2))
        + 0.05 * bal
    )
    (ld + lg).backward()
    assert torch.isfinite(lg) and torch.isfinite(ld)


def test_acoustic_forward_backward_and_export_folding_parity():
    torch.manual_seed(2)
    ac = XsrAcousticModel(ACOUSTIC_PRESETS["XSR_TINY"])
    voc = XsrVocos(VOCOS_PRESETS["VOCOS_TINY"])

    B, U, T = 2, 8, 32
    durs = torch.full((B, U), 4, dtype=torch.long)  # sums to 32
    batch = AcousticBatch(
        uids=["u0", "u1"],
        phone_ids=torch.randint(6, 70, (B, U)),
        phone_lens=torch.tensor([U, U]),
        durs_100=durs,
        speaker_ids=torch.tensor([0, 1]),
        mels=torch.randn(B, T, 80),
        mel_lens=torch.tensor([T, T]),
        log_f0=torch.randn(B, T),
        vuv=torch.randint(0, 2, (B, T)).float(),
        log_e=torch.randn(B, T),
    )
    res = ac.losses(batch, chunk=4)
    res["loss"].backward()
    assert torch.isfinite(res["loss"])

    # Verify LayerScale folding preserves outputs identically!
    ac.eval()
    voc.eval()
    with torch.no_grad():
        out_orig = ac(batch.phone_ids, batch.phone_lens, batch.speaker_ids, chunk=4)
        wav_orig = voc(out_orig["mel_raw"])

    with tempfile.TemporaryDirectory() as td:
        manifest = export_bundle(ac, voc, td)
        assert os.path.exists(os.path.join(td, "MANIFEST.json"))
        assert len(manifest["files"]) == 3
        ac_folded_sd = load_file(os.path.join(td, "acoustic.fp32.safetensors"))
        voc_folded_sd = load_file(os.path.join(td, "vocos.fp32.safetensors"))
        assert not any(k.endswith(".ls_ff1") for k in ac_folded_sd)
        assert not any(k.endswith(".gamma") for k in voc_folded_sd)

    # Rebuild unfolded models with layer_scale_init=0.0 (i.e. ls=1.0) and load folded weights:
    import dataclasses

    cfg_no_ls = dataclasses.replace(
        ac.cfg,
        text_enc=dataclasses.replace(ac.cfg.text_enc, layer_scale_init=0.0),
        decoder=dataclasses.replace(ac.cfg.decoder, layer_scale_init=0.0),
    )
    ac2 = XsrAcousticModel(cfg_no_ls).eval()
    ac2.load_state_dict(fold_conformer_layerscale(fold_conformer_layerscale(ac.state_dict(), "text_encoder."), "decoder."), strict=True)
    voc2 = XsrVocos(voc.cfg).eval()
    # Set gamma = 1.0 and load folded pw2 weights
    v_sd = fold_vocos_layerscale(voc.state_dict())
    for k in voc2.state_dict():
        if k.endswith(".gamma"):
            v_sd[k] = torch.ones_like(voc2.state_dict()[k])
    voc2.load_state_dict(v_sd, strict=True)

    with torch.no_grad():
        out_fold = ac2(batch.phone_ids, batch.phone_lens, batch.speaker_ids, chunk=4)
        wav_fold = voc2(out_fold["mel_raw"])
    assert (out_orig["mel_raw"] - out_fold["mel_raw"]).abs().max().item() < 1e-5
    assert (wav_orig - wav_fold).abs().max().item() < 1e-5
