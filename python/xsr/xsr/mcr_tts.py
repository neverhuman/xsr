"""MCR-TTS: Multi-Chunk Consistency Self-Distillation (exact reverse mirror of JSR `mcr_rnnt.py`).

Closes the streaming-vs-offline prosody and coarticulation gap at ZERO inference cost by running
two views per batch on the exact same weights:
  - Teacher view: full-utterance bidirectional (`text_chunk=0, dec_chunk=0`)
  - Student view: streaming causal (`text_chunk=8, dec_chunk in {4, 8, 16}`)

Supervises ground-truth acoustic losses on both arms plus stop-gradient consistency distillation
from Teacher -> Student on:
  1. 100 Hz normalized log-mel predictions (L1)
  2. 25 Hz Conformer decoder hidden representations (L1)
  3. 100 Hz predicted prosody (log_f0, vuv prob, log_energy) & per-phone log-durations (MSE)
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from xsr.models.acoustic import XsrAcousticModel


def mcr_tts_losses(
    model: XsrAcousticModel,
    batch,
    stream_chunk: int = 4,
    stream_text_chunk: int = 8,
    mcr_weight: float = 0.5,
    balancer_weight: float = 0.05,
    use_pred_prosody: bool = False,
    voiced_f0_only: bool = False,
) -> dict[str, torch.Tensor]:
    res_full = model.losses(
        batch, chunk=0, text_chunk=0, balancer_weight=balancer_weight, use_pred_prosody=False
    )
    res_stream = model.losses(
        batch,
        chunk=stream_chunk,
        text_chunk=stream_text_chunk,
        balancer_weight=balancer_weight,
        use_pred_prosody=use_pred_prosody,
        voiced_f0_only=voiced_f0_only,
    )
    of = res_full["out"]
    os_ = res_stream["out"]

    with torch.autocast(device_type=batch.mels.device.type, enabled=False):
        T = batch.mels.shape[1]
        mel_mask = (torch.arange(T, device=batch.mels.device)[None] < batch.mel_lens[:, None]).float()
        denom_mel = mel_mask.sum().clamp(min=1.0) * batch.mels.shape[-1]

        l_mel_kd = (
            (os_["mel_post_norm"][:, :T].float() - of["mel_post_norm"][:, :T].float().detach()).abs()
            * mel_mask[..., None]
        ).sum() / denom_mel

        T25 = of["dec_out"].shape[1]
        mask25 = (torch.arange(T25, device=batch.mels.device)[None] < os_["len_25"][:, None]).float()
        denom_25 = mask25.sum().clamp(min=1.0) * of["dec_out"].shape[-1]
        l_hid_kd = (
            (os_["dec_out"].float() - of["dec_out"].float().detach()).abs() * mask25[..., None]
        ).sum() / denom_25

        denom_f = mel_mask.sum().clamp(min=1.0)
        l_f0_kd = (
            ((os_["f0_pred"][:, :T].float() - of["f0_pred"][:, :T].float().detach()) ** 2) * mel_mask
        ).sum() / denom_f
        l_e_kd = (
            ((os_["e_pred"][:, :T].float() - of["e_pred"][:, :T].float().detach()) ** 2) * mel_mask
        ).sum() / denom_f
        p_s = torch.sigmoid(os_["vuv_logit"][:, :T].float())
        p_f = torch.sigmoid(of["vuv_logit"][:, :T].float().detach())
        l_vuv_kd = (((p_s - p_f) ** 2) * mel_mask).sum() / denom_f

        U = batch.phone_ids.shape[1]
        txt_mask = (torch.arange(U, device=batch.mels.device)[None] < batch.phone_lens[:, None]).float()
        l_dur_kd = (
            ((os_["log_dur_pred"].float() - of["log_dur_pred"].float().detach()) ** 2) * txt_mask
        ).sum() / txt_mask.sum().clamp(min=1.0)

        mcr_kd = l_mel_kd + 0.5 * l_hid_kd + 0.5 * (l_f0_kd + l_e_kd + l_vuv_kd + l_dur_kd)
        total = 0.5 * (res_full["loss"] + res_stream["loss"]) + mcr_weight * mcr_kd

    return {
        "loss": total,
        "l1_pre": res_stream["l1_pre"],
        "l1_post": res_stream["l1_post"],
        "l1_post_full": res_full["l1_post"],
        "l_delta": res_stream["l_delta"],
        "l_dur": res_stream["l_dur"],
        "l_f0": res_stream["l_f0"],
        "l_vuv": res_stream["l_vuv"],
        "l_e": res_stream["l_e"],
        "balancer": res_stream["balancer"],
        "mcr_kd": mcr_kd.detach(),
        "mel_raw": res_stream["mel_raw"],
    }
