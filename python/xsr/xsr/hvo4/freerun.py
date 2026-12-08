"""Free-running prosody pass without the decoder, and the loss built on it.

`prosody_free(ac, ...)` runs exactly the first half of `XsrAcousticModel.forward_closed_loop`
(text encoder -> clause encoder -> clause plan -> sampled durations -> soft length regulation ->
sampled prosody) and stops before the mel decoder and refiner. It costs a small fraction of a
full free-running render, so the timing and prosody of what the model would actually say can be
judged on every training step. Gradients reach the plan flow, the duration flow, the prosody
flow and the text encoder.

`FreeRunProsodyLoss` turns that output into descriptors (`hvo4.descriptors`) and scores them
against the human bank (`hvo4.dhnd.HumanNormDistance`).
"""
from __future__ import annotations

import torch
from torch import nn

from xsr.hvo4.descriptors import batch_descriptors
from xsr.hvo4.dhnd import HumanNormDistance

# token ids with zero duration in the v4 text plan (phrase types, quotes, emphasis, contrast)
_PT_LO, _PT_HI = 83, 88
_ZERO_EXTRA = (89, 90, 93, 94)
_SIL = 1


def prosody_free(
    ac: nn.Module,
    phone_ids: torch.Tensor,
    phone_lens: torch.Tensor,
    speaker_ids: torch.Tensor,
    *,
    temp: float = 1.0,
    text_chunk: int | None = None,
    max_t100: int | None = None,
    use_ste: bool = True,
    detach_durs_for_prosody: bool = True,
) -> dict[str, torch.Tensor]:
    """Returns pred_durs [B,U] (frames at 100 Hz), log_f0 [B,T] (ln Hz), vuv [B,T] (probability),
    log_e [B,T] (ln energy), len_100 [B], plus the whitened 25 Hz prosody `pros_raw`."""
    B, U = phone_ids.shape
    device = phone_ids.device
    spk = ac.spk_emb(speaker_ids)
    tc = ac.cfg.text_enc.chunk if text_chunk is None else text_chunk
    h_txt = ac.text_encoder(ac.phone_emb(phone_ids), phone_lens, spk=spk, chunk=tc)
    txt_pad = torch.arange(U, device=device)[None] >= phone_lens[:, None]
    if ac.bidir_clause_enc is not None:
        h_txt = ac.bidir_clause_enc(h_txt, txt_pad, phone_ids=phone_ids)
    if ac.clause_plan_flow is not None:
        z_plan = ac.clause_plan_flow.sample(h_txt, txt_pad, temp=temp, seed=None)
        h_txt = ac.clause_plan_flow.apply_film(h_txt, z_plan, txt_pad)
    if ac.dur_flow is not None:
        log_dur = ac.dur_flow.sample(h_txt, txt_pad, temp=temp, seed=None)
    else:
        log_dur = ac.dur_pred(h_txt, txt_pad)
    zero = torch.zeros_like(txt_pad)
    if ac.cfg.v3_textplan or ac.cfg.v4_textplan:
        zero = zero | ((phone_ids >= _PT_LO) & (phone_ids <= _PT_HI))
    if ac.cfg.v4_textplan:
        for t in _ZERO_EXTRA:
            zero = zero | (phone_ids == t)
    durs = torch.expm1(log_dur.float().clamp(min=-2.0, max=4.4)).clamp(min=0.5, max=80.0).masked_fill(zero, 0.0)
    # Durations are judged by the timing descriptors, which read `pred_durs` directly. The F0 and
    # energy descriptors must not push durations through the length regulator's straight-through
    # surrogate: that gradient is not a descent direction (measured) and drags the speaking rate.
    lr_durs = durs.detach() if detach_durs_for_prosody else durs
    x_25, len_25, len_100 = ac.lr.forward_soft(h_txt, lr_durs, phone_lens, max_t100=max_t100, use_ste=use_ste, zero_dur_mask=zero)
    t25 = x_25.shape[1]
    pad_25 = torch.arange(t25, device=device)[None] >= len_25[:, None]
    if ac.prosody_flow is not None:
        pros_raw = ac.prosody_flow.sample(x_25, pad_25, temp=temp, seed=None)
    else:
        pros_raw = ac.prosody_pred(x_25, pad_25)
    f0_z, vuv_l, e_z, _ = ac._unwhiten_v4_prosody(pros_raw)
    up = lambda v: v.reshape(B, t25 * 4).float()                      # 4 sub-frames per 25 Hz frame
    return {
        "pred_durs": durs,
        "log_f0": up(f0_z) * ac.wh_lf0_std + ac.wh_lf0_mean,
        "vuv": torch.sigmoid(up(vuv_l)),
        "log_e": up(e_z) * ac.wh_le_std + ac.wh_le_mean,
        "len_100": len_100,
        "pros_raw": pros_raw,
        "len_25": len_25,
    }


class FreeRunProsodyLoss(nn.Module):
    """Human-norm distance of free-running prosody and timing descriptors.

        loss, log = fr(ac, phone_ids, phone_lens, speaker_ids)

    `weights` may give per-descriptor weights (by full key or bare name)."""

    def __init__(self, distance: HumanNormDistance, temp: float = 1.0, weights: dict[str, float] | None = None):
        super().__init__()
        self.distance = distance
        self.temp = float(temp)
        self.weights = weights

    def forward(self, ac: nn.Module, phone_ids: torch.Tensor, phone_lens: torch.Tensor, speaker_ids: torch.Tensor,
                ) -> tuple[torch.Tensor, dict[str, float], dict[str, torch.Tensor]]:
        o = prosody_free(ac, phone_ids, phone_lens, speaker_ids, temp=self.temp)
        desc = batch_descriptors(phone_ids, phone_lens, o["pred_durs"], o["log_f0"], o["vuv"], o["len_100"], o["log_e"])
        loss, log = self.distance(desc, weights=self.weights)
        return loss, log, o
