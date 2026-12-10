"""Exact-Reverse JSR Acoustic TTS Model (`Text -> 25 Hz Sub-Frame Latent -> 100 Hz JSR Log-Mel`).

Pipeline:
  1. TextEncoder:      Phoneme embeddings (76) + Speaker Emb -> 3-4 RoPE Conformer blocks (chunk=0)
  2. DurationPredictor: Predicts log(dur_100 + 1) per phone (10 ms resolution)
  3. SubFrameLR:       Expands (h_txt, rel_pos, log_dur) to 100 Hz, packs 4:1 -> 25 Hz latent!
  4. ProsodyPredictor: Causal 25 Hz predictor emitting 4-slot 100 Hz (log_f0, vuv, log_energy)
  5. AcousticDecoder:  JSR Multirate (25 <-> 12.5 Hz) or Dense Chunked RoPE Conformer
  6. UpsamplingStem:   Exact reverse of CausalStem: 25 Hz -> 50 Hz -> 100 Hz Sub-Pixel + Causal DW-Conv
  7. CausalPostNet:    3-layer causal Conv1d residual refinement on normalized 100 Hz log-mel
  8. InverseGlobalCMVN: Maps normalized mel -> exact raw JSR 80-bin HTK log-mel
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math

import torch
import torch.nn.functional as F
from torch import nn

from xsr.features import N_MELS, GlobalCMVN, InverseGlobalCMVN
from xsr.g2p import PROSODY_VOCAB_SIZE, V3_VOCAB_SIZE, V4_VOCAB_SIZE, VOCAB_SIZE
from xsr.models.conformer import ConformerConfig, ConformerTrunk


def _seeded_randn(
    shape: tuple[int, ...],
    device: torch.device,
    dtype: torch.dtype,
    seed: int | None,
) -> torch.Tensor:
    """Deterministic CPU-generated Gaussian noise (0-ULP portable seed) or fast GPU randn in train."""
    if seed is None:
        return torch.randn(shape, device=device, dtype=dtype)
    gen = torch.Generator(device="cpu").manual_seed(int(seed) & 0x7FFFFFFF)
    return torch.randn(shape, generator=gen, dtype=torch.float32).to(device=device, dtype=dtype)


@dataclass(frozen=True)
class AcousticConfig:
    vocab_size: int = VOCAB_SIZE
    num_speakers: int = 1200
    d_spk: int = 192
    n_mels: int = N_MELS
    d_up: int = 256
    d_post: int = 128
    postnet_layers: int = 3
    causal_dur_pred: bool = True
    punctuation_prosody: bool = False
    use_flow_refiner: bool = False
    flow_steps: int = 2
    flow_dim: int = 160
    flow_layers: int = 3
    # XSR v3.0.0 upgrades (default False for 100% v2 backward compatibility)
    v3_textplan: bool = False
    anti_checkerboard: bool = False
    use_prosody_flow: bool = False
    prosody_flow_steps: int = 4
    prosody_flow_dim: int = 192
    predict_ap_4band: bool = False
    stochastic_flow_sigma: float = 0.0
    # XSR v4.0.0 LivingVoice upgrades (default False for 100% v1/v2/v3 backward compatibility)
    v4_textplan: bool = False
    use_bidir_clause_enc: bool = False
    bidir_clause_dim: int = 192
    bidir_clause_layers: int = 2
    use_clause_plan_flow: bool = False
    clause_plan_dim: int = 9
    use_shortcut_flow: bool = False
    use_acoustic_film: bool = False
    retire_dur_pred: bool = False
    # XSR v5.0.0 Rate-Aware Elastic Speech upgrades (default False for 100% v1/v2/v3/v4 backward compat)
    rate_aware_elastic: bool = False
    # XSR v6.0.0 Track B Studio upgrades (default False/0 for 100% v1..v5 backward compat)
    refiner_lookahead: int = 0
    learned_rate_elastic: bool = False
    breath_timbre_dim: int = 0
    text_enc: ConformerConfig = field(
        default_factory=lambda: ConformerConfig(
            d_model=256, n_heads=4, kv_heads=2, ffn_mult=4, ffn_act="silu",
            conv_kernel=7, chunk=8, left_context=128, dropout=0.1,
            family="dense", n_blocks=4, d_spk=192,
        )
    )
    decoder: ConformerConfig = field(
        default_factory=lambda: ConformerConfig(
            d_model=384, n_heads=6, kv_heads=2, ffn_mult=4, ffn_act="silu",
            conv_kernel=15, chunk=4, left_context=128, dropout=0.1,
            family="multirate", lower_blocks=2, middle_blocks=6, final_blocks=2, d_spk=192,
        )
    )

    def to_dict(self) -> dict:
        values = asdict(self)
        if not self.punctuation_prosody:
            del values["punctuation_prosody"]
        if not self.use_flow_refiner:
            del values["use_flow_refiner"]
            del values["flow_steps"]
            del values["flow_dim"]
            del values["flow_layers"]
        for k in (
            "v3_textplan", "anti_checkerboard", "use_prosody_flow",
            "prosody_flow_steps", "prosody_flow_dim", "predict_ap_4band", "stochastic_flow_sigma",
            "v4_textplan", "use_bidir_clause_enc", "bidir_clause_dim", "bidir_clause_layers",
            "use_clause_plan_flow", "clause_plan_dim", "use_shortcut_flow",
            "use_acoustic_film", "retire_dur_pred", "rate_aware_elastic",
            "refiner_lookahead", "learned_rate_elastic", "breath_timbre_dim",
        ):
            if not getattr(self, k):
                del values[k]
        if not self.use_bidir_clause_enc:
            values.pop("bidir_clause_dim", None)
            values.pop("bidir_clause_layers", None)
        if not self.use_clause_plan_flow:
            values.pop("clause_plan_dim", None)
        return values

    @staticmethod
    def from_dict(d: dict) -> AcousticConfig:
        d = dict(d)
        d["text_enc"] = ConformerConfig(**d["text_enc"])
        d["decoder"] = ConformerConfig(**d["decoder"])
        return AcousticConfig(**d)


ACOUSTIC_PRESETS: dict[str, AcousticConfig] = {
    "XSR_TINY": AcousticConfig(
        num_speakers=16,
        d_spk=32,
        d_up=64,
        d_post=32,
        postnet_layers=2,
        causal_dur_pred=True,
        text_enc=ConformerConfig(
            d_model=64, n_heads=4, kv_heads=2, ffn_mult=2, ffn_act="silu",
            conv_kernel=5, chunk=8, left_context=32, dropout=0.0,
            family="dense", n_blocks=2, d_spk=32,
        ),
        decoder=ConformerConfig(
            d_model=64, n_heads=4, kv_heads=2, ffn_mult=2, ffn_act="silu",
            conv_kernel=5, chunk=4, left_context=16, dropout=0.0,
            family="multirate", lower_blocks=1, middle_blocks=2, final_blocks=1, d_spk=32,
        ),
    ),
    "XSR_XS": AcousticConfig(
        num_speakers=1200,
        d_spk=128,
        d_up=192,
        d_post=96,
        postnet_layers=3,
        causal_dur_pred=True,
        text_enc=ConformerConfig(
            d_model=256, n_heads=4, kv_heads=2, ffn_mult=4, ffn_act="silu",
            conv_kernel=7, chunk=8, left_context=128, dropout=0.1,
            family="dense", n_blocks=3, d_spk=128,
        ),
        decoder=ConformerConfig(
            d_model=256, n_heads=4, kv_heads=2, ffn_mult=4, ffn_act="silu",
            conv_kernel=15, chunk=4, left_context=128, dropout=0.1,
            family="multirate", lower_blocks=2, middle_blocks=4, final_blocks=2, d_spk=128,
        ),
    ),
    "XSR_S_MR": AcousticConfig(),  # Default: d_txt=256 (4 blk, chunk=8), d_dec=384 MR (2+6+2)
    "XSR_S_HQ": AcousticConfig(
        num_speakers=1200,
        d_spk=192,
        d_up=256,
        d_post=128,
        postnet_layers=3,
        causal_dur_pred=True,
        text_enc=ConformerConfig(
            d_model=384, n_heads=6, kv_heads=2, ffn_mult=4, ffn_act="silu",
            conv_kernel=7, chunk=8, left_context=128, dropout=0.1,
            family="dense", n_blocks=4, d_spk=192,
        ),
        decoder=ConformerConfig(
            d_model=384, n_heads=6, kv_heads=2, ffn_mult=4, ffn_act="silu",
            conv_kernel=15, chunk=4, left_context=128, dropout=0.1,
            family="dense", n_blocks=10, d_spk=192,
        ),
    ),
    "XSR_S_MR_48K_STUDIO": AcousticConfig(
        vocab_size=PROSODY_VOCAB_SIZE,
        num_speakers=1,
        d_spk=64,
        n_mels=128,
        d_up=256,
        d_post=0,
        postnet_layers=0,
        causal_dur_pred=True,
        punctuation_prosody=True,
        use_flow_refiner=True,
        flow_steps=2,
        flow_dim=160,
        flow_layers=3,
        text_enc=ConformerConfig(
            d_model=256, n_heads=4, kv_heads=2, ffn_mult=4, ffn_act="silu",
            conv_kernel=7, chunk=8, left_context=128, dropout=0.1,
            family="dense", n_blocks=4, d_spk=64,
        ),
        decoder=ConformerConfig(
            d_model=384, n_heads=6, kv_heads=2, ffn_mult=4, ffn_act="silu",
            conv_kernel=15, chunk=4, left_context=128, dropout=0.1,
            family="multirate", lower_blocks=2, middle_blocks=6, final_blocks=2, d_spk=64,
        ),
    ),
    "XSR_S_MR_48K_STUDIO_POST": AcousticConfig(
        vocab_size=PROSODY_VOCAB_SIZE,
        num_speakers=1,
        d_spk=64,
        n_mels=128,
        d_up=256,
        d_post=160,
        postnet_layers=5,
        causal_dur_pred=True,
        punctuation_prosody=True,
        use_flow_refiner=False,
        text_enc=ConformerConfig(
            d_model=256, n_heads=4, kv_heads=2, ffn_mult=4, ffn_act="silu",
            conv_kernel=7, chunk=8, left_context=128, dropout=0.1,
            family="dense", n_blocks=4, d_spk=64,
        ),
        decoder=ConformerConfig(
            d_model=384, n_heads=6, kv_heads=2, ffn_mult=4, ffn_act="silu",
            conv_kernel=15, chunk=4, left_context=128, dropout=0.1,
            family="multirate", lower_blocks=2, middle_blocks=6, final_blocks=2, d_spk=64,
        ),
    ),
    "XSR_V3_48K_STUDIO": AcousticConfig(
        vocab_size=V3_VOCAB_SIZE,
        num_speakers=1,
        d_spk=64,
        n_mels=128,
        d_up=256,
        d_post=0,
        postnet_layers=0,
        causal_dur_pred=True,
        punctuation_prosody=True,
        v3_textplan=True,
        anti_checkerboard=True,
        use_prosody_flow=True,
        prosody_flow_steps=4,
        prosody_flow_dim=192,
        predict_ap_4band=True,
        use_flow_refiner=True,
        flow_steps=2,
        flow_dim=160,
        flow_layers=3,
        stochastic_flow_sigma=0.35,
        text_enc=ConformerConfig(
            d_model=256, n_heads=4, kv_heads=2, ffn_mult=4, ffn_act="silu",
            conv_kernel=7, chunk=16, left_context=256, dropout=0.1,
            family="dense", n_blocks=4, d_spk=64,
        ),
        decoder=ConformerConfig(
            d_model=384, n_heads=6, kv_heads=2, ffn_mult=4, ffn_act="silu",
            conv_kernel=15, chunk=4, left_context=256, dropout=0.1,
            family="multirate", lower_blocks=2, middle_blocks=6, final_blocks=2, d_spk=64,
        ),
    ),
    "XSR_V4_48K_STUDIO": AcousticConfig(
        vocab_size=V4_VOCAB_SIZE,
        num_speakers=1,
        d_spk=64,
        n_mels=128,
        d_up=256,
        d_post=0,
        postnet_layers=0,
        causal_dur_pred=True,
        punctuation_prosody=True,
        v3_textplan=True,
        v4_textplan=True,
        anti_checkerboard=True,
        use_bidir_clause_enc=True,
        bidir_clause_dim=192,
        bidir_clause_layers=2,
        use_clause_plan_flow=True,
        clause_plan_dim=9,
        use_prosody_flow=True,
        prosody_flow_steps=4,
        prosody_flow_dim=192,
        predict_ap_4band=True,
        use_flow_refiner=True,
        flow_steps=2,
        flow_dim=192,
        flow_layers=4,
        stochastic_flow_sigma=0.08,
        use_shortcut_flow=True,
        use_acoustic_film=True,
        retire_dur_pred=True,
        text_enc=ConformerConfig(
            d_model=256, n_heads=4, kv_heads=2, ffn_mult=4, ffn_act="silu",
            conv_kernel=7, chunk=16, left_context=256, dropout=0.1,
            family="dense", n_blocks=4, d_spk=64,
        ),
        decoder=ConformerConfig(
            d_model=384, n_heads=6, kv_heads=2, ffn_mult=4, ffn_act="silu",
            conv_kernel=15, chunk=4, left_context=256, dropout=0.1,
            family="multirate", lower_blocks=2, middle_blocks=6, final_blocks=2, d_spk=64,
        ),
    ),
    "XSR_V5_48K_STUDIO": AcousticConfig(
        vocab_size=V4_VOCAB_SIZE,
        num_speakers=1,
        d_spk=64,
        n_mels=128,
        d_up=256,
        d_post=0,
        postnet_layers=0,
        causal_dur_pred=True,
        punctuation_prosody=True,
        v3_textplan=True,
        v4_textplan=True,
        anti_checkerboard=True,
        use_bidir_clause_enc=True,
        bidir_clause_dim=192,
        bidir_clause_layers=2,
        use_clause_plan_flow=True,
        clause_plan_dim=9,
        use_prosody_flow=True,
        prosody_flow_steps=4,
        prosody_flow_dim=192,
        predict_ap_4band=True,
        use_flow_refiner=True,
        flow_steps=2,
        flow_dim=192,
        flow_layers=4,
        stochastic_flow_sigma=0.08,
        use_shortcut_flow=True,
        use_acoustic_film=True,
        retire_dur_pred=True,
        rate_aware_elastic=True,
        text_enc=ConformerConfig(
            d_model=256, n_heads=4, kv_heads=2, ffn_mult=4, ffn_act="silu",
            conv_kernel=7, chunk=16, left_context=256, dropout=0.1,
            family="dense", n_blocks=4, d_spk=64,
        ),
        decoder=ConformerConfig(
            d_model=384, n_heads=6, kv_heads=2, ffn_mult=4, ffn_act="silu",
            conv_kernel=15, chunk=4, left_context=256, dropout=0.1,
            family="multirate", lower_blocks=2, middle_blocks=6, final_blocks=2, d_spk=64,
        ),
    ),
    "XSR_V6_48K_STUDIO": AcousticConfig(
        vocab_size=V4_VOCAB_SIZE,
        num_speakers=1,
        d_spk=64,
        n_mels=128,
        d_up=256,
        d_post=0,
        postnet_layers=0,
        causal_dur_pred=True,
        punctuation_prosody=True,
        v3_textplan=True,
        v4_textplan=True,
        anti_checkerboard=True,
        use_bidir_clause_enc=True,
        bidir_clause_dim=192,
        bidir_clause_layers=2,
        use_clause_plan_flow=True,
        clause_plan_dim=9,
        use_prosody_flow=True,
        prosody_flow_steps=4,
        prosody_flow_dim=192,
        predict_ap_4band=True,
        use_flow_refiner=True,
        flow_steps=2,
        flow_dim=256,
        flow_layers=4,
        refiner_lookahead=1,
        stochastic_flow_sigma=0.08,
        use_shortcut_flow=True,
        use_acoustic_film=True,
        retire_dur_pred=True,
        rate_aware_elastic=True,
        learned_rate_elastic=True,
        breath_timbre_dim=4,
        text_enc=ConformerConfig(
            d_model=256, n_heads=4, kv_heads=2, ffn_mult=4, ffn_act="silu",
            conv_kernel=7, chunk=16, left_context=256, dropout=0.1,
            family="dense", n_blocks=4, d_spk=64,
        ),
        decoder=ConformerConfig(
            d_model=384, n_heads=6, kv_heads=2, ffn_mult=3, ffn_act="silu",
            conv_kernel=15, chunk=4, left_context=256, dropout=0.1,
            family="multirate", lower_blocks=2, middle_blocks=6, final_blocks=2, d_spk=64,
        ),
    ),
}


class DurationPredictor(nn.Module):
    """Predicts log(dur_100 + 1) per phoneme token (strictly causal when `causal=True`)."""

    def __init__(self, d: int, p: float = 0.1, causal: bool = True):
        super().__init__()
        self.causal = causal
        pad = 0 if causal else 1
        self.c1 = nn.Conv1d(d, d, 3, padding=pad)
        self.n1 = nn.LayerNorm(d)
        self.c2 = nn.Conv1d(d, d, 3, padding=pad)
        self.n2 = nn.LayerNorm(d)
        self.drop = nn.Dropout(p)
        self.out = nn.Linear(d, 1)

    def _conv(self, conv: nn.Conv1d, y: torch.Tensor) -> torch.Tensor:
        yt = y.transpose(1, 2)
        if self.causal:
            yt = F.pad(yt, (2, 0))
        return conv(yt).transpose(1, 2)

    def forward(self, x: torch.Tensor, pad: torch.Tensor) -> torch.Tensor:
        y = x.masked_fill(pad[..., None], 0.0)
        y = self.drop(F.silu(self.n1(self._conv(self.c1, y))))
        y = y.masked_fill(pad[..., None], 0.0)
        y = self.drop(F.silu(self.n2(self._conv(self.c2, y))))
        return self.out(y).squeeze(-1)


class CausalProsodyPredictor(nn.Module):
    """Strictly causal 25 Hz predictor emitting 4x100 Hz (log_f0, vuv_logit, log_e) = 12 dims."""

    def __init__(self, d: int, kernel: int = 5, p: float = 0.1):
        super().__init__()
        self.k = kernel
        self.c1 = nn.Conv1d(d, d, kernel, groups=d)
        self.pw1 = nn.Linear(d, d)
        self.n1 = nn.LayerNorm(d)
        self.c2 = nn.Conv1d(d, d, kernel, groups=d)
        self.pw2 = nn.Linear(d, d)
        self.n2 = nn.LayerNorm(d)
        self.drop = nn.Dropout(p)
        self.out = nn.Linear(d, 12)  # [f0(4), vuv_logit(4), energy(4)]

    def forward(self, x: torch.Tensor, pad: torch.Tensor) -> torch.Tensor:
        y = x.masked_fill(pad[..., None], 0.0)
        y = self.c1(F.pad(y.transpose(1, 2), (self.k - 1, 0))).transpose(1, 2)
        y = self.drop(F.silu(self.n1(self.pw1(y))))
        y = y.masked_fill(pad[..., None], 0.0)
        y = self.c2(F.pad(y.transpose(1, 2), (self.k - 1, 0))).transpose(1, 2)
        y = self.drop(F.silu(self.n2(self.pw2(y))))
        return self.out(y)


def soft_upsample_100hz(
    h_txt: torch.Tensor,          # (B, U, D)
    pred_durs: torch.Tensor,      # (B, U) continuous >= 0.0
    phone_lens: torch.Tensor,     # (B,)
    max_t100: int | None = None,
    sigma_scale: float = 0.35,
    zero_dur_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Differentiable Gaussian monotonic alignment from predicted durations -> 100 Hz (B, T, D+2).

    Unblocks end-to-end JSR RNN-T / CTC / Speech-LPIPS gradients all the way back into
    `DurationPredictor` and `TextEncoder` (used strictly during closed-loop training; 0 inference cost).
    Supports exact zero-duration v3/v4 structural tokens (`zero_dur_mask`)!
    """
    B, U, _D = h_txt.shape
    device = h_txt.device
    mask = torch.arange(U, device=device)[None] < phone_lens[:, None]
    if zero_dur_mask is not None:
        active = mask & (~zero_dur_mask)
    else:
        active = mask
    d = torch.where(active, pred_durs.float().clamp(min=0.5, max=80.0), torch.zeros_like(pred_durs, dtype=torch.float32))
    ends = torch.cumsum(d, dim=1)                                   # (B, U)
    total_f = ends.gather(1, (phone_lens - 1).clamp(min=0)[:, None]).squeeze(1)  # (B,)
    t100 = int(max_t100) if max_t100 is not None else int(torch.ceil(total_f.max()).item())
    t100 = max(4, ((t100 + 3) // 4) * 4)

    centers = ends - 0.5 * d                                        # (B, U)
    starts = ends - d                                               # (B, U)
    sigmas = (sigma_scale * d).clamp(min=0.5)                       # (B, U)
    t = torch.arange(t100, device=device, dtype=torch.float32)[None, :, None] + 0.5  # (1, T, 1)
    logits = -0.5 * ((t - centers[:, None, :]) / sigmas[:, None, :]) ** 2
    logits = logits.masked_fill(~active[:, None, :], -1e9)
    w = torch.softmax(logits, dim=-1)                               # (B, T, U)

    h_exp = torch.bmm(w, h_txt.float())                             # (B, T, D)
    rel = ((t - starts[:, None, :]) / d.clamp(min=1.0)[:, None, :]).clamp(0.0, 1.0)
    rel_exp = (w * rel).sum(dim=-1, keepdim=True)                   # (B, T, 1)
    ld_exp = (w * torch.log1p(d)[:, None, :]).sum(dim=-1, keepdim=True)  # (B, T, 1)
    expanded = torch.cat([h_exp, rel_exp, ld_exp], dim=-1).to(h_txt.dtype)

    len_100 = total_f.round().long().clamp(min=4, max=t100)
    len_25 = torch.div(len_100 + 3, 4, rounding_mode="floor").clamp(min=1)
    return expanded, len_25, len_100


class SubFrameLengthRegulator(nn.Module):
    """Expands phoneme states onto 100 Hz with intra-phone phase features, then packs 4:1 -> 25 Hz."""

    def __init__(self, d_txt: int, d_dec: int):
        super().__init__()
        self.pack = nn.Linear(4 * (d_txt + 2), d_dec)

    def forward_soft(
        self,
        h_txt: torch.Tensor,      # (B, U, d_txt)
        pred_durs: torch.Tensor,  # (B, U) continuous >= 0.0
        phone_lens: torch.Tensor, # (B,)
        max_t100: int | None = None,
        use_ste: bool = True,
        zero_dur_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Differentiable Soft-LR (optionally Straight-Through with hard inference durations)."""
        soft_exp, len_25, len_100 = soft_upsample_100hz(
            h_txt, pred_durs, phone_lens, max_t100=max_t100, zero_dur_mask=zero_dur_mask
        )
        B, t100, _ = soft_exp.shape
        x25_soft = self.pack(soft_exp.reshape(B, t100 // 4, -1))
        if not use_ste:
            return x25_soft, len_25, len_100
        # Straight-Through Estimator: exact discrete inference forward, smooth soft duration grads!
        with torch.no_grad():
            mask = torch.arange(h_txt.shape[1], device=h_txt.device)[None] < phone_lens[:, None]
            if zero_dur_mask is not None:
                active = mask & (~zero_dur_mask)
            else:
                active = mask
            d_hard = pred_durs.detach().round().long().clamp(min=1).masked_fill(~active, 0)
            x25_hard, len_25_h, len_100_h = self.forward(h_txt.detach(), d_hard, max_t100=t100)
        x25 = x25_hard + (x25_soft - x25_soft.detach())
        return x25, len_25_h, len_100_h.clamp(max=t100)

    def forward(
        self,
        h_txt: torch.Tensor,     # (B, U, d_txt)
        durs_100: torch.Tensor,  # (B, U) int64
        max_t100: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns (x_25 (B, T_25, d_dec), len_25 (B,), len_100 (B,))."""
        B, U, D = h_txt.shape
        device, dtype = h_txt.device, h_txt.dtype
        durs_clamped = durs_100.clamp(min=0)
        len_100 = durs_clamped.sum(dim=1)  # (B,)
        t100 = int(max_t100) if max_t100 is not None else int(len_100.max().item())
        t100 = max(4, ((t100 + 3) // 4) * 4)
        t25 = t100 // 4
        len_25 = torch.div(len_100 + 3, 4, rounding_mode="floor").clamp(min=1)

        expanded = h_txt.new_zeros(B, t100, D + 2)
        for b in range(B):
            d_b = durs_clamped[b]
            total = int(len_100[b].item())
            if total <= 0:
                continue
            # Vectorized per-utterance repeat_interleave.
            idx = torch.repeat_interleave(torch.arange(U, device=device), d_b)
            n = min(total, t100)
            idx = idx[:n]
            expanded[b, :n, :D] = h_txt[b, idx]
            # Exact intra-phone relative progress in [0, 1] and log-duration context.
            starts = torch.cumsum(d_b, dim=0) - d_b
            pos_in_phone = torch.arange(n, device=device, dtype=torch.float32) - starts[idx].float()
            denom = (d_b[idx].float() - 1.0).clamp(min=1.0)
            expanded[b, :n, D] = (pos_in_phone / denom).to(dtype)
            expanded[b, :n, D + 1] = torch.log1p(d_b[idx].float()).to(dtype)

        x_25 = self.pack(expanded.reshape(B, t25, 4 * (D + 2)))
        return x_25, len_25, len_100


class CausalUpsamplingStem(nn.Module):
    """Exact reverse of JSR CausalStem: 25 Hz -> 50 Hz -> 100 Hz.

    When `anti_checkerboard=True` (v3.0.0), replaces period-2 sub-pixel `reshape(2)`
    with repeat-interleave + causal DW-Conv + linear projection, eliminating the
    structural 50 Hz (20 ms) checkerboard oscillation at the root!
    """

    def __init__(
        self,
        d_dec: int,
        d_up: int,
        n_mels: int = N_MELS,
        kernel: int = 5,
        anti_checkerboard: bool = False,
    ):
        super().__init__()
        self.k = kernel
        self.anti_checkerboard = bool(anti_checkerboard)
        if self.anti_checkerboard:
            self.up1 = nn.Linear(d_dec, d_up)
            self.dw1 = nn.Conv1d(d_up, d_up, kernel, groups=d_up)
            self.n1 = nn.LayerNorm(d_up)
            self.up2 = nn.Linear(d_up, d_up)
            self.dw2 = nn.Conv1d(d_up, d_up, kernel, groups=d_up)
            self.n2 = nn.LayerNorm(d_up)
        else:
            self.up1 = nn.Linear(d_dec, 2 * d_up)
            self.dw1 = nn.Conv1d(d_up, d_up, kernel, groups=d_up)
            self.n1 = nn.LayerNorm(d_up)
            self.up2 = nn.Linear(d_up, 2 * d_up)
            self.dw2 = nn.Conv1d(d_up, d_up, kernel, groups=d_up)
            self.n2 = nn.LayerNorm(d_up)
        self.mel_proj = nn.Linear(d_up, n_mels)

    def forward(self, x_25: torch.Tensor, return_hidden: bool = False):
        B, T25, _ = x_25.shape
        if self.anti_checkerboard:
            # 25 Hz -> 50 Hz via zero-checkerboard repeat + causal filter
            h = self.up1(x_25).repeat_interleave(2, dim=1)
            h = F.silu(self.n1(self.dw1(F.pad(h.transpose(1, 2), (self.k - 1, 0))).transpose(1, 2)))
            # 50 Hz -> 100 Hz via zero-checkerboard repeat + causal filter
            h = self.up2(h).repeat_interleave(2, dim=1)
            h = F.silu(self.n2(self.dw2(F.pad(h.transpose(1, 2), (self.k - 1, 0))).transpose(1, 2)))
        else:
            # Legacy v2 sub-pixel path (preserved for v2 checkpoint compatibility)
            h = self.up1(x_25).reshape(B, T25 * 2, -1)
            h = F.silu(self.n1(self.dw1(F.pad(h.transpose(1, 2), (self.k - 1, 0))).transpose(1, 2)))
            h = self.up2(h).reshape(B, T25 * 4, -1)
            h = F.silu(self.n2(self.dw2(F.pad(h.transpose(1, 2), (self.k - 1, 0))).transpose(1, 2)))
        mel = self.mel_proj(h)
        if return_hidden:
            return mel, h
        return mel


class TokenDurationFlow(nn.Module):
    """Tiny FP32 Seeded OT-CFM Phone Duration & Zero-Inflated Boundary Pause Flow (4 Euler steps, <0.25 ms).

    Replaces deterministic regression with a genuine conditional distribution over phone durations
    and expressive clause/sentence/paragraph pauses (kills metronomic 467 +/- 29 ms pauses!).
    """

    def __init__(self, d_txt: int, d_flow: int = 192, steps: int = 4, kernel: int = 3):
        super().__init__()
        self.steps = max(1, int(steps))
        self.cond_proj = nn.Linear(d_txt, d_flow)
        self.in_proj = nn.Linear(3, d_flow)  # [x_t(1), t, 1-t]
        self.blk1 = _CausalFlowBlock(d_flow, kernel=kernel)
        self.blk2 = _CausalFlowBlock(d_flow, kernel=kernel)
        self.norm = nn.LayerNorm(d_flow)
        self.out_proj = nn.Linear(d_flow, 1)
        # Fast auxiliary mean head for cold-start initialization / fallback
        self.mean_head = nn.Linear(d_flow, 1)

    def predict_velocity(self, x_t: torch.Tensor, t_val: torch.Tensor, cond_h: torch.Tensor, pad: torch.Tensor) -> torch.Tensor:
        B, U, _ = x_t.shape
        tf = t_val.to(x_t.dtype).expand(B, U, 1)
        h = (self.in_proj(torch.cat([x_t, tf, 1.0 - tf], dim=-1)) + cond_h).masked_fill(pad[..., None], 0.0)
        h = self.blk1(h).masked_fill(pad[..., None], 0.0)
        h = self.blk2(h).masked_fill(pad[..., None], 0.0)
        return self.out_proj(self.norm(h))

    def cfm_loss(self, h_txt: torch.Tensor, target_log_dur: torch.Tensor, pad: torch.Tensor, token_weights: torch.Tensor | None = None) -> torch.Tensor:
        B, U = target_log_dur.shape
        cond_h = self.cond_proj(h_txt)
        x1 = target_log_dur.float().unsqueeze(-1)
        x0 = torch.randn_like(x1)
        t = torch.rand((B, 1, 1), device=h_txt.device, dtype=torch.float32)
        xt = (1.0 - t) * x0 + t * x1
        v_pred = self.predict_velocity(xt.to(h_txt.dtype), t, cond_h, pad).float()
        v_tgt = x1 - x0
        valid = (~pad).float().unsqueeze(-1)
        if token_weights is not None:
            valid = valid * token_weights.float().unsqueeze(-1)
        l_cfm = ((v_pred - v_tgt).square() * valid).sum() / valid.sum().clamp(min=1.0)
        mean_pred = self.mean_head(cond_h).float()
        l_mean = (F.smooth_l1_loss(mean_pred, x1, reduction="none") * valid).sum() / valid.sum().clamp(min=1.0)
        return l_cfm + 0.35 * l_mean

    def sample(self, h_txt: torch.Tensor, pad: torch.Tensor, *, temp: float = 0.75, seed: int | None = 0x5853_5233) -> torch.Tensor:
        B, U, _ = h_txt.shape
        cond_h = self.cond_proj(h_txt)
        x = _seeded_randn((B, U, 1), h_txt.device, h_txt.dtype, seed=seed) * float(temp)
        dt = 1.0 / float(self.steps)
        for s in range(self.steps):
            t_s = h_txt.new_full((B, 1, 1), s * dt)
            x = x + dt * self.predict_velocity(x, t_s, cond_h, pad)
        return x.squeeze(-1).masked_fill(pad, 0.0)


class BidirClausePrefixEncoder(nn.Module):
    """Lightweight 2-block Bidirectional Clause-Context Encoder (d=192, 0 extra audio latency!).

    Runs at token rate (~13 Hz) over the syntactic clause before length regulation (< 0.3 ms
    per clause in Rust), giving ClausePlanFlow, TokenDurationFlow, and PackProsodyFlow full
    right-context to clause finals (?, !, :, list items, focus accents) before syllable 0!
    """

    def __init__(self, d_in: int = 256, d_mid: int = 192, n_layers: int = 2, n_heads: int = 4):
        super().__init__()
        self.in_proj = nn.Linear(d_in, d_mid)
        self.blocks = nn.ModuleList([
            nn.ModuleDict({
                "ln1": nn.LayerNorm(d_mid),
                "attn": nn.MultiheadAttention(d_mid, n_heads, dropout=0.0, batch_first=True),
                "ln2": nn.LayerNorm(d_mid),
                "ff1": nn.Linear(d_mid, d_mid * 2),
                "ff2": nn.Linear(d_mid * 2, d_mid),
            })
            for _ in range(n_layers)
        ])
        self.out_norm = nn.LayerNorm(d_mid)
        self.out_proj = nn.Linear(d_mid, d_in)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(self, h_txt: torch.Tensor, pad: torch.Tensor, phone_ids: torch.Tensor | None = None) -> torch.Tensor:
        x = self.in_proj(h_txt)
        B, U, _ = x.shape
        # Strictly clause-block-diagonal attention mask (splitting at <pt_decl>..<pt_unk>):
        # guarantees 0% train-vs-streaming shift and 0-ULP --text == --stdin parity!
        attn_mask: torch.Tensor | None = None
        if phone_ids is not None:
            from xsr.g2p import PT_DECL_ID, PT_UNK_ID
            is_pt = (phone_ids >= PT_DECL_ID) & (phone_ids <= PT_UNK_ID)
            cid = torch.cumsum(is_pt.long(), dim=1)  # [B, U]
            same_clause = cid[:, :, None] == cid[:, None, :]  # [B, U, U]
            # Never mask self-attention diagonal (prevents NaN on padded rows!)
            eye = torch.eye(U, device=x.device, dtype=torch.bool).unsqueeze(0)
            bad = (~same_clause) & (~eye)  # True = masked out
            n_heads = self.blocks[0]["attn"].num_heads if len(self.blocks) > 0 else 4
            attn_mask = bad.repeat_interleave(n_heads, dim=0)  # [B*H, U, U]
        for blk in self.blocks:
            xn = blk["ln1"](x)
            ao, _ = blk["attn"](xn, xn, xn, key_padding_mask=pad, attn_mask=attn_mask, need_weights=False)
            x = x + ao
            x = x + blk["ff2"](F.silu(blk["ff1"](blk["ln2"](x))))
        return (h_txt + self.out_proj(self.out_norm(x))).masked_fill(pad[..., None], 0.0)


class ClausePlanFlow(nn.Module):
    """2-step Seeded OT-CFM Clause-Level Prosody Plan Generator (9-dim per token + FiLM).

    Generates clause-scale `[f0_mean_z, f0_range_st, f0_start_z, f0_end_z, final_slope,
    rate_z, energy_mean_z, log_pause_after, breath_after_flag]` and injects it via FiLM
    into `h_txt` before duration & pack prosody prediction -> genuine cross-seed variety!
    """

    def __init__(self, d_txt: int = 256, plan_dim: int = 9, d_flow: int = 128, steps: int = 2):
        super().__init__()
        self.plan_dim = int(plan_dim)
        self.steps = max(1, int(steps))
        self.cond_proj = nn.Linear(d_txt, d_flow)
        self.in_proj = nn.Linear(plan_dim + 2, d_flow)
        self.blk1 = _CausalFlowBlock(d_flow, kernel=5)
        self.blk2 = _CausalFlowBlock(d_flow, kernel=5)
        self.norm = nn.LayerNorm(d_flow)
        self.out_proj = nn.Linear(d_flow, plan_dim)
        # FiLM projection: plan_dim -> (scale, shift) on d_txt
        self.film = nn.Linear(plan_dim, d_txt * 2)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)

    def predict_velocity(self, x_t: torch.Tensor, t_val: torch.Tensor, cond_h: torch.Tensor, pad: torch.Tensor) -> torch.Tensor:
        B, U, _ = x_t.shape
        tf = t_val.to(x_t.dtype).expand(B, U, 1)
        h = (self.in_proj(torch.cat([x_t, tf, 1.0 - tf], dim=-1)) + cond_h).masked_fill(pad[..., None], 0.0)
        h = self.blk1(h).masked_fill(pad[..., None], 0.0)
        h = self.blk2(h).masked_fill(pad[..., None], 0.0)
        return self.out_proj(self.norm(h))

    def cfm_loss(self, h_txt: torch.Tensor, target_plan: torch.Tensor, pad: torch.Tensor) -> torch.Tensor:
        B = h_txt.shape[0]
        cond_h = self.cond_proj(h_txt)
        x1 = target_plan.float()
        x0 = torch.randn_like(x1)
        t = torch.rand((B, 1, 1), device=h_txt.device, dtype=torch.float32)
        xt = (1.0 - t) * x0 + t * x1
        v_pred = self.predict_velocity(xt.to(h_txt.dtype), t, cond_h, pad).float()
        v_tgt = x1 - x0
        valid = (~pad).float().unsqueeze(-1)
        return ((v_pred - v_tgt).square() * valid).sum() / (valid.sum().clamp(min=1.0) * self.plan_dim)

    def sample(self, h_txt: torch.Tensor, pad: torch.Tensor, *, temp: float = 0.80, seed: int | None = 0x5853_5236) -> torch.Tensor:
        B, U, _ = h_txt.shape
        cond_h = self.cond_proj(h_txt)
        x = _seeded_randn((B, U, self.plan_dim), h_txt.device, h_txt.dtype, seed=seed) * float(temp)
        dt = 1.0 / float(self.steps)
        for s in range(self.steps):
            t_s = h_txt.new_full((B, 1, 1), s * dt)
            x = x + dt * self.predict_velocity(x, t_s, cond_h, pad)
        return x.masked_fill(pad[..., None], 0.0)

    def apply_film(self, h_txt: torch.Tensor, z_plan: torch.Tensor, pad: torch.Tensor) -> torch.Tensor:
        gamma, beta = self.film(z_plan.to(h_txt.dtype)).chunk(2, dim=-1)
        return (h_txt * (1.0 + 0.5 * torch.tanh(gamma)) + beta).masked_fill(pad[..., None], 0.0)


class PackProsodyFlow(nn.Module):
    """Tiny FP32/FP16 Seeded OT-CFM 25 Hz Prosody Trajectory Generator (4 Euler steps, <0.55 ms per 5 s).

    v4 Fix: supports explicit per-group variance weights (`[3.0, 1.2, 1.5, 0.35]`) + velocity
    temporal-derivative curvature loss, raising F0 gradient share from 0.18% -> ~67%!
    """

    def __init__(self, d_dec: int, out_dim: int = 28, d_flow: int = 192, steps: int = 4, kernel: int = 5):
        super().__init__()
        self.out_dim = int(out_dim)
        self.steps = max(1, int(steps))
        self.cond_proj = nn.Linear(d_dec, d_flow)
        self.in_proj = nn.Linear(self.out_dim + 2, d_flow)
        self.blocks = nn.ModuleList(_CausalFlowBlock(d_flow, kernel=kernel) for _ in range(3))
        self.norm = nn.LayerNorm(d_flow)
        self.out_proj = nn.Linear(d_flow, self.out_dim)

    def predict_velocity(self, x_t: torch.Tensor, t_val: torch.Tensor, cond_h: torch.Tensor, pad: torch.Tensor) -> torch.Tensor:
        B, T25, _ = x_t.shape
        tf = t_val.to(x_t.dtype).expand(B, T25, 1)
        h = (self.in_proj(torch.cat([x_t, tf, 1.0 - tf], dim=-1)) + cond_h).masked_fill(pad[..., None], 0.0)
        for blk in self.blocks:
            h = blk(h).masked_fill(pad[..., None], 0.0)
        return self.out_proj(self.norm(h))

    def cfm_loss(
        self,
        x_25: torch.Tensor,
        target_pros: torch.Tensor,
        pad_25: torch.Tensor,
        pack_weights: torch.Tensor | None = None,
        channel_weights: torch.Tensor | None = None,
        delta_curv_weight: float = 0.0,
    ) -> torch.Tensor:
        B, T25, _ = target_pros.shape
        cond_h = self.cond_proj(x_25)
        x1 = target_pros.float()
        x0 = torch.randn_like(x1)
        t = torch.rand((B, 1, 1), device=x_25.device, dtype=torch.float32)
        xt = (1.0 - t) * x0 + t * x1
        v_pred = self.predict_velocity(xt.to(x_25.dtype), t, cond_h, pad_25).float()
        v_tgt = x1 - x0
        valid = (~pad_25).float().unsqueeze(-1)
        if pack_weights is not None:
            valid = valid * pack_weights.float().unsqueeze(-1)
        sq = (v_pred - v_tgt).square()
        if channel_weights is not None:
            cw = channel_weights.to(sq.device, sq.dtype).view(1, 1, -1)
            sq = sq * cw
            denom = valid.sum().clamp(min=1.0) * cw.sum().clamp(min=1.0)
        else:
            denom = valid.sum().clamp(min=1.0) * self.out_dim
        loss = (sq * valid).sum() / denom
        if delta_curv_weight > 0.0 and T25 >= 2:
            dv_p = v_pred[:, 1:, :4] - v_pred[:, :-1, :4]
            dv_t = v_tgt[:, 1:, :4] - v_tgt[:, :-1, :4]
            vp = ((~pad_25[:, 1:]) & (~pad_25[:, :-1])).float().unsqueeze(-1)
            l_curv = (F.smooth_l1_loss(dv_p, dv_t, reduction="none", beta=0.5) * vp).sum() / (vp.sum().clamp(min=1.0) * 4.0)
            loss = loss + float(delta_curv_weight) * l_curv
        return loss

    def sample(self, x_25: torch.Tensor, pad_25: torch.Tensor, *, temp: float = 0.80, seed: int | None = 0x5853_5234) -> torch.Tensor:
        B, T25, _ = x_25.shape
        cond_h = self.cond_proj(x_25)
        x = _seeded_randn((B, T25, self.out_dim), x_25.device, x_25.dtype, seed=seed) * float(temp)
        dt = 1.0 / float(self.steps)
        for s in range(self.steps):
            t_s = x_25.new_full((B, 1, 1), s * dt)
            x = x + dt * self.predict_velocity(x, t_s, cond_h, pad_25)
        return x.masked_fill(pad_25[..., None], 0.0)


class _CausalFlowBlock(nn.Module):
    def __init__(self, dim: int, kernel: int = 5, dilation: int = 1, film_dim: int = 0, lookahead: int = 0):
        super().__init__()
        self.k = kernel
        self.dilation = int(dilation)
        total_pad = (kernel - 1) * self.dilation
        self.lookahead = max(0, min(int(lookahead), total_pad))
        self.pad_l = total_pad - self.lookahead
        self.pad_r = self.lookahead
        self.dw = nn.Conv1d(dim, dim, kernel, groups=dim, dilation=self.dilation)
        self.norm = nn.LayerNorm(dim)
        self.pw1 = nn.Linear(dim, 2 * dim)
        self.pw2 = nn.Linear(2 * dim, dim)
        self.film: nn.Linear | None = nn.Linear(film_dim, dim * 2) if film_dim > 0 else None
        if self.film is not None:
            nn.init.zeros_(self.film.weight)
            nn.init.zeros_(self.film.bias)

    def forward(self, x: torch.Tensor, film_cond: torch.Tensor | None = None) -> torch.Tensor:
        y = self.dw(F.pad(x.transpose(1, 2), (self.pad_l, self.pad_r))).transpose(1, 2)
        y = self.norm(y)
        if self.film is not None and film_cond is not None:
            g, b = self.film(film_cond.to(y.dtype)).chunk(2, dim=-1)
            y = y * (1.0 + 0.5 * torch.tanh(g)) + b
        y = self.pw2(F.silu(self.pw1(y)))
        return x + y


class FlowMelRefiner(nn.Module):
    """2-Step Causal OT-CFM / Shortcut-Consistency Mel Refiner + Optional Acoustic FiLM.

    v4 Upgrades (0 extra Rust steps!):
      - `use_shortcut=True`: conditions on `(t, 1-t, dt)` and trains with Shortcut Consistency
        distillation so 2 Rust Euler steps match 8-step sharpness (`dMel RMS >= 1.40`)!
      - `use_acoustic_film=True`: injects 100 Hz `(log_f0_z, d_log_f0_z, vuv, ap_4band)` (7-dim)
        via FiLM into every dilated causal block `[1, 2, 4, 1]`!
    v6 Upgrades:
      - `d_flow=256` with `refiner_lookahead=1` (1-frame chunk-local lookahead on block 0 within
        the 16-frame 100 Hz streaming chunk = 0 ms extra TTFA!).
    """

    def __init__(
        self,
        n_mels: int,
        d_cond: int,
        d_flow: int = 160,
        n_layers: int = 3,
        kernel: int = 5,
        flow_steps: int = 2,
        stochastic_sigma: float = 0.0,
        use_shortcut: bool = False,
        use_acoustic_film: bool = False,
        refiner_lookahead: int = 0,
    ):
        super().__init__()
        self.n_mels = n_mels
        self.flow_steps = max(1, int(flow_steps))
        self.stochastic_sigma = float(stochastic_sigma)
        self.use_shortcut = bool(use_shortcut)
        self.use_acoustic_film = bool(use_acoustic_film)
        self.refiner_lookahead = max(0, min(int(refiner_lookahead), kernel - 1))
        self.cond_proj = nn.Linear(d_cond, d_flow)
        in_extra = 3 if self.use_shortcut else 2
        self.in_proj = nn.Linear(n_mels + in_extra, d_flow)
        dilations = ([1, 2, 4, 1] if n_layers == 4 else [1] * n_layers) if self.use_shortcut else [1] * n_layers
        film_dim = 7 if self.use_acoustic_film else 0
        self.blocks = nn.ModuleList(
            _CausalFlowBlock(
                d_flow,
                kernel=kernel,
                dilation=dilations[i],
                film_dim=film_dim,
                lookahead=(self.refiner_lookahead if i == 0 else 0),
            )
            for i in range(n_layers)
        )
        self.final_norm = nn.LayerNorm(d_flow)
        self.out_proj = nn.Linear(d_flow, n_mels)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def predict_velocity(
        self,
        m_t: torch.Tensor,
        t_val: torch.Tensor,
        cond_h: torch.Tensor,
        dt_val: torch.Tensor | None = None,
        film_cond: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B, T, _ = m_t.shape
        t_feat = t_val.to(m_t.dtype).expand(B, T, 1)
        if self.use_shortcut:
            dt_f = (
                dt_val.to(m_t.dtype).expand(B, T, 1)
                if dt_val is not None
                else m_t.new_full((B, T, 1), 1.0 / float(self.flow_steps))
            )
            inp = torch.cat([m_t, t_feat, 1.0 - t_feat, dt_f], dim=-1)
        else:
            inp = torch.cat([m_t, t_feat, 1.0 - t_feat], dim=-1)
        x = self.in_proj(inp) + cond_h
        for blk in self.blocks:
            x = blk(x, film_cond=film_cond)
        return self.out_proj(self.final_norm(x))

    def cfm_loss(
        self,
        mel_coarse: torch.Tensor,
        mel_gt: torch.Tensor,
        h_up: torch.Tensor,
        mask: torch.Tensor,
        film_cond: torch.Tensor | None = None,
        shortcut_weight: float = 0.25,
        rollout_distill_weight: float = 0.0,
        teacher_steps: int = 8,
    ) -> torch.Tensor:
        """OT-CFM velocity MSE + Shortcut Self-Consistency + Optional 8-Step->2-Step Rollout Distillation."""
        B = mel_coarse.shape[0]
        cond_h = self.cond_proj(h_up)
        eps = torch.randn_like(mel_coarse) if self.stochastic_sigma > 0.0 else torch.zeros_like(mel_coarse)
        x0 = mel_coarse.detach() + self.stochastic_sigma * eps
        x1 = mel_gt.detach()
        t = torch.rand((B, 1, 1), device=mel_coarse.device, dtype=mel_coarse.dtype)
        xt = (1.0 - t) * x0 + t * x1
        mm = mask.float().unsqueeze(-1)
        denom = mm.sum().clamp(min=1.0) * self.n_mels

        dt0 = mel_coarse.new_zeros((B, 1, 1)) if self.use_shortcut else None
        v_pred = self.predict_velocity(xt, t, cond_h, dt_val=dt0, film_cond=film_cond).float()
        v_tgt = (x1 - x0).float()
        l_cfm = ((v_pred - v_tgt).square() * mm).sum() / denom

        total = l_cfm
        if self.use_shortcut and shortcut_weight > 0.0:
            # Dyadic Shortcut Self-Consistency anchored directly to dt=0.0 (Frans et al.):
            # Half batch bootstraps dt=0.25 from dt=0.0 (2 steps of 0.125); half bootstraps dt=0.50 from dt=0.25!
            is_hi = torch.randint(0, 2, (B,), device=mel_coarse.device)
            d_step = torch.where(is_hi == 0, 0.125, 0.25).to(mel_coarse.dtype).view(B, 1, 1)
            dt_in = torch.where(is_hi == 0, 0.0, 0.25).to(mel_coarse.dtype).view(B, 1, 1)
            dt_tgt = 2.0 * d_step  # {0.25, 0.50}
            t_sc = torch.rand((B, 1, 1), device=mel_coarse.device, dtype=mel_coarse.dtype) * (1.0 - dt_tgt)
            x_sc = (1.0 - t_sc) * x0 + t_sc * x1
            with torch.no_grad():
                v1 = self.predict_velocity(x_sc, t_sc, cond_h, dt_val=dt_in, film_cond=film_cond)
                x_mid = x_sc + d_step * v1
                v2 = self.predict_velocity(x_mid, t_sc + d_step, cond_h, dt_val=dt_in, film_cond=film_cond)
                v_sc_tgt = (0.5 * (v1 + v2)).float()
            v_2d = self.predict_velocity(x_sc, t_sc, cond_h, dt_val=dt_tgt, film_cond=film_cond).float()
            l_sc = ((v_2d - v_sc_tgt).square() * mm).sum() / denom
            total = total + float(shortcut_weight) * l_sc

        if self.use_shortcut and rollout_distill_weight > 0.0:
            # v6.1: Direct 2-step inference rollout + temporal mel velocity/acceleration matching against
            # ground-truth mel_gt (strictly FP32, zero moving-target drift, 0% extra Rust runtime cost!).
            with torch.autocast(device_type=mel_coarse.device.type, enabled=False):
                x0_f = x0.float()
                x1_f = x1.float()
                ch_f = cond_h.float()
                fc_f = film_cond.float() if film_cond is not None else None
                n_s = max(1, int(self.flow_steps))
                dt_s = 1.0 / float(n_s)
                dt_sf = x0_f.new_full((B, 1, 1), dt_s)
                m_stu = x0_f
                for s_i in range(n_s):
                    tv = m_stu.new_full((B, 1, 1), float(s_i) * dt_s)
                    m_stu = m_stu + dt_s * self.predict_velocity(
                        m_stu, tv, ch_f, dt_val=dt_sf, film_cond=fc_f
                    ).float()
                l_ep = ((m_stu - x1_f).abs() * mm).sum() / denom
                if m_stu.shape[1] >= 3:
                    mm1 = mm[:, 1:] * mm[:, :-1]
                    denom1 = mm1.sum().clamp(min=1.0) * self.n_mels
                    d1_s = m_stu[:, 1:] - m_stu[:, :-1]
                    d1_g = x1_f[:, 1:] - x1_f[:, :-1]
                    l_vel = ((d1_s - d1_g).abs() * mm1).sum() / denom1
                    mm2 = mm1[:, 1:] * mm1[:, :-1]
                    denom2 = mm2.sum().clamp(min=1.0) * self.n_mels
                    d2_s = d1_s[:, 1:] - d1_s[:, :-1]
                    d2_g = d1_g[:, 1:] - d1_g[:, :-1]
                    l_acc = ((d2_s - d2_g).abs() * mm2).sum() / denom2
                else:
                    l_vel = l_ep.new_zeros(())
                    l_acc = l_ep.new_zeros(())
                total = total + float(rollout_distill_weight) * (l_ep + 1.5 * l_vel + 0.5 * l_acc)

        return total

    def forward(
        self,
        mel_coarse: torch.Tensor,
        h_up: torch.Tensor,
        *,
        temp: float = 0.80,
        seed: int | None = 0x5853_5235,
        film_cond: torch.Tensor | None = None,
    ) -> torch.Tensor:
        cond_h = self.cond_proj(h_up)
        if self.stochastic_sigma > 0.0 and float(temp) > 0.0:
            eps = _seeded_randn(
                mel_coarse.shape, mel_coarse.device, mel_coarse.dtype,
                seed=(None if self.training else seed),
            )
            m = mel_coarse + (self.stochastic_sigma * float(temp)) * eps
        else:
            m = mel_coarse
        dt = 1.0 / float(self.flow_steps)
        B = mel_coarse.shape[0]
        dt_t = mel_coarse.new_full((B, 1, 1), dt) if self.use_shortcut else None
        for s in range(self.flow_steps):
            t_s = mel_coarse.new_full((B, 1, 1), s * dt)
            m = m + dt * self.predict_velocity(m, t_s, cond_h, dt_val=dt_t, film_cond=film_cond)
        return m


class CausalPostNet(nn.Module):
    """Lightweight causal 100 Hz Conv1d residual mel refiner."""

    def __init__(self, n_mels: int = N_MELS, d_post: int = 128, n_layers: int = 3, kernel: int = 5):
        super().__init__()
        self.k = kernel
        layers = []
        norms = []
        dims = [n_mels] + [d_post] * (n_layers - 1) + [n_mels]
        for i in range(n_layers):
            layers.append(nn.Conv1d(dims[i], dims[i + 1], kernel))
            norms.append(nn.LayerNorm(dims[i + 1]) if i + 1 < n_layers else nn.Identity())
        self.convs = nn.ModuleList(layers)
        self.norms = nn.ModuleList(norms)

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        y = mel
        for i, (conv, norm) in enumerate(zip(self.convs, self.norms, strict=True)):
            y = conv(F.pad(y.transpose(1, 2), (self.k - 1, 0))).transpose(1, 2)
            if i + 1 < len(self.convs):
                y = F.silu(norm(y))
        return mel + y


class XsrAcousticModel(nn.Module):
    def __init__(self, cfg: AcousticConfig):
        super().__init__()
        self.cfg = cfg
        self.cmvn = GlobalCMVN(cfg.n_mels)
        self.inv_cmvn = InverseGlobalCMVN(cfg.n_mels)

        self.phone_emb = nn.Embedding(cfg.vocab_size, cfg.text_enc.d_model, padding_idx=0)
        self.spk_emb = nn.Embedding(cfg.num_speakers, cfg.d_spk)
        self.text_encoder = ConformerTrunk(cfg.text_enc)
        self.bidir_clause_enc: BidirClausePrefixEncoder | None = (
            BidirClausePrefixEncoder(
                cfg.text_enc.d_model, cfg.bidir_clause_dim, cfg.bidir_clause_layers, n_heads=4
            )
            if cfg.use_bidir_clause_enc
            else None
        )
        self.clause_plan_flow: ClausePlanFlow | None = (
            ClausePlanFlow(cfg.text_enc.d_model, plan_dim=cfg.clause_plan_dim, d_flow=128, steps=2)
            if cfg.use_clause_plan_flow
            else None
        )
        self.dur_pred: DurationPredictor | None = (
            None
            if (cfg.retire_dur_pred and cfg.use_prosody_flow)
            else DurationPredictor(cfg.text_enc.d_model, cfg.text_enc.dropout, causal=cfg.causal_dur_pred)
        )
        self.dur_flow: TokenDurationFlow | None = (
            TokenDurationFlow(cfg.text_enc.d_model, d_flow=cfg.prosody_flow_dim, steps=cfg.prosody_flow_steps)
            if cfg.use_prosody_flow
            else None
        )
        self.lr = SubFrameLengthRegulator(cfg.text_enc.d_model, cfg.decoder.d_model)
        self.prosody_pred: CausalProsodyPredictor | None = (
            None
            if (cfg.retire_dur_pred and cfg.use_prosody_flow)
            else CausalProsodyPredictor(cfg.decoder.d_model, kernel=5, p=cfg.decoder.dropout)
        )
        self.pros_pack_dim = 28 if cfg.predict_ap_4band else 12
        self.prosody_flow: PackProsodyFlow | None = (
            PackProsodyFlow(
                cfg.decoder.d_model,
                out_dim=self.pros_pack_dim,
                d_flow=cfg.prosody_flow_dim,
                steps=cfg.prosody_flow_steps,
            )
            if cfg.use_prosody_flow
            else None
        )
        self.prosody_proj = nn.Linear(self.pros_pack_dim, cfg.decoder.d_model)
        # XSR v5.0.0 Rate-Aware Elastic conditioning: bias=False + zero-init -> exact 0-ULP identity at speed=1.0!
        if cfg.rate_aware_elastic:
            self.rate_txt_proj: nn.Linear | None = nn.Linear(1, cfg.text_enc.d_model, bias=False)
            self.rate_dec_proj: nn.Linear | None = nn.Linear(1, cfg.decoder.d_model, bias=False)
            nn.init.zeros_(self.rate_txt_proj.weight)
            nn.init.zeros_(self.rate_dec_proj.weight)
        else:
            self.rate_txt_proj = None
            self.rate_dec_proj = None
        # XSR v6.0.0 Learned boundary-class rate-adaptive duration & pause scaling (replaces hardcoded 0.72/1.15/1.35!)
        # 6 classes: [consonant, vowel, comma_short, sentence_long, paragraph, breath_sil]
        if cfg.learned_rate_elastic:
            self.rate_pause_exponents: nn.Parameter | None = nn.Parameter(
                torch.tensor([0.72, 1.15, 0.85, 0.65, 0.55, 0.75], dtype=torch.float32)
            )
            self.rate_dur_head: nn.Linear | None = nn.Linear(cfg.text_enc.d_model, 1)
            nn.init.zeros_(self.rate_dur_head.weight)
            nn.init.zeros_(self.rate_dur_head.bias)
        else:
            self.rate_pause_exponents = None
            self.rate_dur_head = None
        # XSR v6.0.0 4-dim stochastic breath-timbre conditioning (breaks templated 0.973-correlated breaths!)
        if cfg.breath_timbre_dim > 0:
            self.breath_timbre_proj: nn.Linear | None = nn.Linear(
                int(cfg.breath_timbre_dim), cfg.text_enc.d_model, bias=False
            )
            nn.init.normal_(self.breath_timbre_proj.weight, mean=0.0, std=0.02)
        else:
            self.breath_timbre_proj = None
        self.decoder = ConformerTrunk(cfg.decoder)
        self.up_stem = CausalUpsamplingStem(
            cfg.decoder.d_model, cfg.d_up, cfg.n_mels, kernel=5, anti_checkerboard=cfg.anti_checkerboard
        )
        self.flow_refiner: FlowMelRefiner | None = (
            FlowMelRefiner(
                n_mels=cfg.n_mels,
                d_cond=cfg.d_up,
                d_flow=cfg.flow_dim,
                n_layers=cfg.flow_layers,
                kernel=5,
                flow_steps=cfg.flow_steps,
                stochastic_sigma=cfg.stochastic_flow_sigma,
                use_shortcut=cfg.use_shortcut_flow,
                use_acoustic_film=cfg.use_acoustic_film,
                refiner_lookahead=cfg.refiner_lookahead,
            )
            if cfg.use_flow_refiner
            else None
        )
        self.postnet = (
            CausalPostNet(cfg.n_mels, cfg.d_post, cfg.postnet_layers, kernel=5)
            if (cfg.postnet_layers > 0 and not cfg.use_flow_refiner)
            else None
        )
        # v4 per-voice Jenny whitening buffers (replaces hardcoded 5.0/0.5 -> fixes 0.18% F0 gradient starvation!)
        self.register_buffer("wh_lf0_mean", torch.tensor(5.1924, dtype=torch.float32))
        self.register_buffer("wh_lf0_std", torch.tensor(0.2252, dtype=torch.float32))
        self.register_buffer("wh_le_mean", torch.tensor(-2.9378, dtype=torch.float32))
        self.register_buffer("wh_le_std", torch.tensor(1.6344, dtype=torch.float32))
        self.register_buffer("wh_vuv_mean", torch.tensor(0.4963, dtype=torch.float32))
        self.register_buffer("wh_vuv_std", torch.tensor(2.0952, dtype=torch.float32))
        self.register_buffer("wh_ap_mean", torch.tensor([-0.0675, 1.3221, 2.1684, 2.7790], dtype=torch.float32))
        self.register_buffer("wh_ap_std", torch.tensor([2.3336, 2.2361, 1.7521, 1.3620], dtype=torch.float32))

    def set_cmvn(self, mean: torch.Tensor, istd: torch.Tensor) -> None:
        self.cmvn.mean.copy_(mean.float())
        self.cmvn.istd.copy_(istd.float())
        self.inv_cmvn.load_from_cmvn(mean, istd)

    def set_prosody_whitening(self, wh: dict) -> None:
        self.wh_lf0_mean.fill_(float(wh["log_f0_mean"]))
        self.wh_lf0_std.fill_(max(float(wh["log_f0_std"]), 0.05))
        self.wh_le_mean.fill_(float(wh["log_e_mean"]))
        self.wh_le_std.fill_(max(float(wh["log_e_std"]), 0.25))
        self.wh_vuv_mean.fill_(float(wh["vuv_logit_mean"]))
        self.wh_vuv_std.fill_(max(float(wh["vuv_logit_std"]), 0.5))
        self.wh_ap_mean.copy_(torch.tensor(wh["ap_logit_mean"], dtype=torch.float32))
        self.wh_ap_std.copy_(torch.tensor(wh["ap_logit_std"], dtype=torch.float32).clamp(min=0.5))

    def _build_acoustic_film(self, voc_pros: torch.Tensor, voc_ap: torch.Tensor | None) -> torch.Tensor | None:
        if not self.cfg.use_acoustic_film:
            return None
        # voc_pros: [B, T, 3] = (log_f0_z, vuv, log_e_z); voc_ap: [B, T, 4]
        lf0 = voc_pros[..., 0:1]
        dlf0 = F.pad(lf0[:, 1:] - lf0[:, :-1], (0, 0, 1, 0))
        vuv = voc_pros[..., 1:2]
        ap = voc_ap if voc_ap is not None else voc_pros.new_zeros((*voc_pros.shape[:-1], 4))
        return torch.cat([lf0, dlf0, vuv, ap], dim=-1)  # [B, T, 7]

    def _unwhiten_v4_prosody(self, pros_raw: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Map whitened v4 PackProsodyFlow output [B, T25, 28] -> (f0_z_4, vuv_logit_4, e_z_4, ap_logit_16)."""
        B, t25, _ = pros_raw.shape
        f0_z = pros_raw[..., 0:4]
        if self.cfg.v4_textplan:
            vuv_l = pros_raw[..., 4:8] * self.wh_vuv_std + self.wh_vuv_mean
            e_z = pros_raw[..., 8:12]
            ap_l = None
            if self.cfg.predict_ap_4band:
                ap_l = pros_raw[..., 12:28].view(B, t25, 4, 4) * self.wh_ap_std.view(1, 1, 1, 4) + self.wh_ap_mean.view(1, 1, 1, 4)
                ap_l = ap_l.reshape(B, t25, 16)
            return f0_z, vuv_l, e_z, ap_l
        return f0_z, pros_raw[..., 4:8], pros_raw[..., 8:12], (pros_raw[..., 12:28] if self.cfg.predict_ap_4band else None)

    def _apply_elastic_dur_scale(
        self,
        d_raw: torch.Tensor,
        phone_ids: torch.Tensor,
        h_txt: torch.Tensor,
        valid_mask: torch.Tensor,
        dur_scale: float,
        log_speed_val: float,
    ) -> torch.Tensor:
        """Apply v5 hardcoded or v6 learned boundary-class elastic duration & pause scaling.

        v6 replaces v5's single pause exponent `1.35` (which collapsed 1.5x pauses to 82 ms!)
        with 6 learned boundary-class exponents `[consonant, vowel, comma_short, sentence_long,
        paragraph, breath_sil]` plus a rate-conditioned post-elastic duration head.
        Exact identity when `abs(dur_scale - 1.0) <= 1e-6`.
        """
        from xsr.g2p import (
            B_COLON_ID, B_COMMA_ID, B_ELLIPSIS_ID, B_PARAGRAPH_ID, B_SEMI_ID,
            BREATH_ID, BREATH_SOFT_ID, EXCLAMATION_ID, LIST_ITEM_ID, QUESTION_ID,
            SIL_ID, SP_LONG_ID, SP_SHORT_ID, SYMBOLS, VOCAB_SIZE,
        )
        vowel_ids = [i for i, p in enumerate(SYMBOLS) if p and p[-1] in ("0", "1", "2")]
        is_vowel = torch.zeros_like(phone_ids, dtype=torch.bool)
        for vid in vowel_ids:
            is_vowel = is_vowel | (phone_ids == vid)

        if self.rate_pause_exponents is not None:
            exps = self.rate_pause_exponents.float().clamp(0.25, 1.50)
            is_comma_short = (
                (phone_ids == SP_SHORT_ID) | (phone_ids == B_COMMA_ID)
                | (phone_ids == B_SEMI_ID) | (phone_ids == B_COLON_ID) | (phone_ids == LIST_ITEM_ID)
            )
            is_sent_long = (
                (phone_ids == SP_LONG_ID) | (phone_ids == QUESTION_ID)
                | (phone_ids == EXCLAMATION_ID) | (phone_ids == B_ELLIPSIS_ID)
            )
            is_para = phone_ids == B_PARAGRAPH_ID
            is_breath_sil = (
                (phone_ids == BREATH_ID) | (phone_ids == BREATH_SOFT_ID)
                | (phone_ids == SIL_ID) | (phone_ids >= VOCAB_SIZE)
            ) & (~is_comma_short) & (~is_sent_long) & (~is_para)

            cls_id = torch.zeros_like(phone_ids, dtype=torch.long)
            cls_id = torch.where(is_vowel, torch.full_like(cls_id, 1), cls_id)
            cls_id = torch.where(is_comma_short, torch.full_like(cls_id, 2), cls_id)
            cls_id = torch.where(is_sent_long, torch.full_like(cls_id, 3), cls_id)
            cls_id = torch.where(is_para, torch.full_like(cls_id, 4), cls_id)
            cls_id = torch.where(is_breath_sil, torch.full_like(cls_id, 5), cls_id)
            alpha = exps[cls_id]
            d_el = d_raw * (float(dur_scale) ** alpha)
            if self.rate_dur_head is not None and log_speed_val != 0.0:
                ctx_delta = (log_speed_val * 0.25 * torch.tanh(self.rate_dur_head(h_txt.float()).squeeze(-1))).clamp(-0.5, 0.5)
                d_el = d_el * torch.exp(ctx_delta)
        else:
            alpha = torch.full_like(d_raw, 0.72)
            is_pause = (phone_ids == SIL_ID) | (phone_ids == SP_SHORT_ID) | (phone_ids == SP_LONG_ID) | (phone_ids >= VOCAB_SIZE)
            alpha = torch.where(is_vowel, torch.full_like(alpha, 1.15), alpha)
            alpha = torch.where(is_pause, torch.full_like(alpha, 1.35), alpha)
            d_el = d_raw * (float(dur_scale) ** alpha)

        valid_m = valid_mask.float()
        tgt_tot = (d_raw * valid_m).sum(dim=1, keepdim=True) * float(dur_scale)
        cur_tot = (d_el * valid_m).sum(dim=1, keepdim=True).clamp(min=1e-4)
        return d_el * (tgt_tot / cur_tot)

    def _inject_breath_timbre(
        self,
        h_txt: torch.Tensor,
        phone_ids: torch.Tensor,
        txt_pad: torch.Tensor,
        *,
        temp: float = 1.0,
        seed: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Inject independent 4-dim stochastic breath-timbre latents ONLY at breath tokens."""
        if self.breath_timbre_proj is None:
            return h_txt, None
        from xsr.g2p import BREATH_ID, BREATH_SOFT_ID
        B, U, _ = h_txt.shape
        is_breath = ((phone_ids == BREATH_ID) | (phone_ids == BREATH_SOFT_ID)) & (~txt_pad)
        scale = 1.0 if self.training else float(temp)
        z_breath = _seeded_randn(
            (B, U, self.cfg.breath_timbre_dim), h_txt.device, h_txt.dtype,
            seed=(None if self.training else seed),
        ) * scale
        h_out = h_txt + self.breath_timbre_proj(z_breath) * is_breath.unsqueeze(-1).to(h_txt.dtype)
        return h_out, z_breath

    def forward(
        self,
        phone_ids: torch.Tensor,
        phone_lens: torch.Tensor,
        speaker_ids: torch.Tensor,
        durs_100: torch.Tensor | None = None,
        log_f0: torch.Tensor | None = None,
        vuv: torch.Tensor | None = None,
        log_e: torch.Tensor | None = None,
        ap_4band: torch.Tensor | None = None,
        clause_plan: torch.Tensor | None = None,
        chunk: int | tuple[int, ...] | None = None,
        text_chunk: int | None = None,
        dur_scale: float = 1.0,
        return_balancer: bool = False,
        use_pred_prosody: bool = False,
        prosody_temp: float = 0.78,
        seed: int | None = 0x5853_5233,
    ) -> dict[str, torch.Tensor]:
        B, U = phone_ids.shape
        device = phone_ids.device
        spk = self.spk_emb(speaker_ids)  # (B, d_spk)
        tc = self.cfg.text_enc.chunk if text_chunk is None else text_chunk
        h_txt = self.text_encoder(self.phone_emb(phone_ids), phone_lens, spk=spk, chunk=tc)
        txt_pad = torch.arange(U, device=device)[None] >= phone_lens[:, None]
        if self.bidir_clause_enc is not None:
            h_txt = self.bidir_clause_enc(h_txt, txt_pad, phone_ids=phone_ids)
        # Rate-aware conditioning (log_speed = -log(dur_scale)): exact 0.0 at speed=1.0!
        log_speed_val = -math.log(max(float(dur_scale), 0.25)) if abs(float(dur_scale) - 1.0) > 1e-6 else 0.0
        if self.rate_txt_proj is not None and log_speed_val != 0.0:
            ls_t = h_txt.new_full((B, 1, 1), log_speed_val)
            h_txt = h_txt + self.rate_txt_proj(ls_t) * (~txt_pad).unsqueeze(-1).to(h_txt.dtype)
        h_txt_pre_plan = h_txt
        z_plan_pred: torch.Tensor | None = None
        if self.clause_plan_flow is not None:
            if clause_plan is not None and not use_pred_prosody:
                z_use = clause_plan.to(h_txt.dtype)
            else:
                z_plan_pred = self.clause_plan_flow.sample(
                    h_txt, txt_pad, temp=prosody_temp, seed=(None if self.training else (None if seed is None else seed + 3))
                )
                z_use = z_plan_pred
            h_txt = self.clause_plan_flow.apply_film(h_txt, z_use, txt_pad)

        h_txt, z_breath = self._inject_breath_timbre(
            h_txt, phone_ids, txt_pad,
            temp=prosody_temp,
            seed=(None if seed is None else seed + 5),
        )

        if self.dur_flow is not None and (durs_100 is None or self.dur_pred is None):
            dur_t = (0.40 * prosody_temp) if self.cfg.v4_textplan else prosody_temp
            log_dur_pred = self.dur_flow.sample(
                h_txt, txt_pad, temp=dur_t, seed=(None if self.training else seed)
            )
        else:
            assert self.dur_pred is not None
            log_dur_pred = self.dur_pred(h_txt, txt_pad)

        if durs_100 is None:
            from xsr.g2p import (
                CONTRAST_ID, EMPH_ID, EOS_ID, PT_DECL_ID, PT_UNK_ID,
                QUOTE_CLOSE_ID, QUOTE_OPEN_ID, VOCAB_SIZE,
            )
            # Inference: exact Rust engine parity (0 dur on meta tags; min 0 on non-spoken punct; >=1 on spoken phones)
            d_raw = torch.expm1(log_dur_pred.float().clamp(-2.0, 4.8)).clamp(min=0.0)
            if (self.cfg.rate_aware_elastic or self.cfg.learned_rate_elastic) and abs(float(dur_scale) - 1.0) > 1e-6:
                d_scaled = self._apply_elastic_dur_scale(
                    d_raw, phone_ids, h_txt, ~txt_pad, dur_scale, log_speed_val
                )
                d_pred = torch.round(d_scaled).long()
            else:
                d_pred = torch.round(d_raw * dur_scale).long()
            is_zero = txt_pad.clone()
            if self.cfg.v3_textplan or self.cfg.v4_textplan:
                is_zero = is_zero | ((phone_ids >= PT_DECL_ID) & (phone_ids <= PT_UNK_ID))
            if self.cfg.v4_textplan:
                is_zero = is_zero | (phone_ids == QUOTE_OPEN_ID) | (phone_ids == QUOTE_CLOSE_ID) | (phone_ids == EMPH_ID) | (phone_ids == CONTRAST_ID)
            spoken = (phone_ids > EOS_ID) & ((~torch.tensor(self.cfg.punctuation_prosody, device=device)) | (phone_ids < VOCAB_SIZE))
            min_d = torch.where(spoken | (~torch.tensor(self.cfg.v3_textplan or self.cfg.v4_textplan, device=device)), 1, 0)
            d_pred = torch.maximum(d_pred, min_d).masked_fill(is_zero, 0)
            durs_use = d_pred
            max_t100 = None
        else:
            durs_use = durs_100
            max_t100 = log_f0.shape[1] if log_f0 is not None else None

        x_25, len_25, len_100 = self.lr(h_txt, durs_use, max_t100=max_t100)
        t25 = x_25.shape[1]
        pad_25 = torch.arange(t25, device=device)[None] >= len_25[:, None]

        # Causal 25 Hz -> 4x100 Hz prosody prediction (OT-CFM PackProsodyFlow in v3/v4 or MLP in v2)
        if self.prosody_flow is not None:
            pros_t = (0.40 * prosody_temp) if self.cfg.v4_textplan else prosody_temp
            pros_raw = self.prosody_flow.sample(
                x_25, pad_25, temp=pros_t,
                seed=(None if self.training else (None if seed is None else seed + 1)),
            )
        else:
            assert self.prosody_pred is not None
            pros_raw = self.prosody_pred(x_25, pad_25)
        f0_p4, vuv_l4, e_p4, ap_l16 = self._unwhiten_v4_prosody(pros_raw)
        f0_pred = f0_p4.reshape(B, t25 * 4)
        vuv_logit = vuv_l4.reshape(B, t25 * 4)
        e_pred = e_p4.reshape(B, t25 * 4)
        ap_pred = (
            torch.sigmoid(ap_l16).reshape(B, t25 * 4, 4)
            if ap_l16 is not None
            else None
        )

        if (log_f0 is not None and vuv is not None and log_e is not None) and not use_pred_prosody:
            parts = [
                log_f0[:, : t25 * 4].reshape(B, t25, 4),
                vuv[:, : t25 * 4].reshape(B, t25, 4),
                log_e[:, : t25 * 4].reshape(B, t25, 4),
            ]
            if self.cfg.predict_ap_4band:
                if ap_4band is not None:
                    parts.append(ap_4band[:, : t25 * 4, :].reshape(B, t25, 16))
                else:
                    parts.append(x_25.new_zeros((B, t25, 16)))
            pros_in = torch.cat(parts, dim=-1).to(x_25.dtype)
        else:
            parts = [f0_p4, torch.sigmoid(vuv_l4), e_p4]
            if ap_l16 is not None:
                parts.append(torch.sigmoid(ap_l16))
            pros_in = torch.cat(parts, dim=-1).to(x_25.dtype)

        dec_in = x_25 + self.prosody_proj(pros_in)
        if self.rate_dec_proj is not None and log_speed_val != 0.0:
            ls_d = dec_in.new_full((B, 1, 1), log_speed_val)
            dec_in = dec_in + self.rate_dec_proj(ls_d) * (~pad_25).unsqueeze(-1).to(dec_in.dtype)
        if return_balancer:
            dec_out, bal = self.decoder(dec_in, len_25, spk=spk, chunk=chunk, return_balancer=True)
        else:
            dec_out = self.decoder(dec_in, len_25, spk=spk, chunk=chunk)
            bal = dec_out.new_zeros(())

        voc_pros = pros_in[..., :12].view(B, t25, 3, 4).transpose(-1, -2).reshape(B, t25 * 4, 3)
        voc_ap = pros_in[..., 12:28].reshape(B, t25 * 4, 4) if self.cfg.predict_ap_4band else None
        film_cond = self._build_acoustic_film(voc_pros, voc_ap)

        mel_pre_norm, h_up = self.up_stem(dec_out, return_hidden=True)
        if self.flow_refiner is not None:
            mel_post_norm = self.flow_refiner(
                mel_pre_norm, h_up, temp=prosody_temp,
                seed=(None if self.training else (None if seed is None else seed + 2)),
                film_cond=film_cond,
            )
        elif self.postnet is not None:
            mel_post_norm = self.postnet(mel_pre_norm)
        else:
            mel_post_norm = mel_pre_norm
        mel_raw = self.inv_cmvn(mel_post_norm.float())

        res = {
            "mel_pre_norm": mel_pre_norm,
            "mel_post_norm": mel_post_norm,
            "mel_raw": mel_raw,
            "h_txt": h_txt,
            "h_txt_pre_plan": h_txt_pre_plan,
            "x_25": x_25,
            "pad_25": pad_25,
            "txt_pad": txt_pad,
            "h_up": h_up,
            "dec_out": dec_out,
            "log_dur_pred": log_dur_pred,
            "f0_pred": f0_pred,
            "vuv_logit": vuv_logit,
            "vocoder_prosody": voc_pros,
            "e_pred": e_pred,
            "len_100": len_100,
            "len_25": len_25,
            "balancer": bal,
        }
        if z_plan_pred is not None:
            res["z_plan_pred"] = z_plan_pred
        if z_breath is not None:
            res["breath_timbre_z"] = z_breath
        if film_cond is not None:
            res["film_cond"] = film_cond
        if ap_pred is not None:
            res["ap_pred"] = ap_pred
            res["vocoder_ap"] = voc_ap
        return res

    def forward_closed_loop(
        self,
        phone_ids: torch.Tensor,
        phone_lens: torch.Tensor,
        speaker_ids: torch.Tensor,
        chunk: int | tuple[int, ...] | None = None,
        text_chunk: int | None = None,
        max_t100: int | None = None,
        use_ste: bool = True,
        max_lead_sil_frames: int = 0,
        dur_scale: float = 1.0,
    ) -> dict[str, torch.Tensor]:
        """Free-running differentiable synthesis path (`Soft-LR` + predicted prosody) for Stage 3
        closed-loop JSR RNN-T TTS-MWER & waveform training.

        Gradients flow smoothly from JSR ASR -> XsrVocos -> PostNet -> Decoder -> ProsodyPred ->
        DurationPredictor -> TextEncoder with ZERO teacher-forcing crutch!
        """
        B, U = phone_ids.shape
        device = phone_ids.device
        spk = self.spk_emb(speaker_ids)
        tc = self.cfg.text_enc.chunk if text_chunk is None else text_chunk
        h_txt = self.text_encoder(self.phone_emb(phone_ids), phone_lens, spk=spk, chunk=tc)
        txt_pad = torch.arange(U, device=device)[None] >= phone_lens[:, None]
        if self.bidir_clause_enc is not None:
            h_txt = self.bidir_clause_enc(h_txt, txt_pad, phone_ids=phone_ids)
        log_speed_val = -math.log(max(float(dur_scale), 0.25)) if abs(float(dur_scale) - 1.0) > 1e-6 else 0.0
        if self.rate_txt_proj is not None and log_speed_val != 0.0:
            ls_t = h_txt.new_full((B, 1, 1), log_speed_val)
            h_txt = h_txt + self.rate_txt_proj(ls_t) * (~txt_pad).unsqueeze(-1).to(h_txt.dtype)
        if self.clause_plan_flow is not None:
            z_plan = self.clause_plan_flow.sample(h_txt, txt_pad, temp=0.80, seed=None)
            h_txt = self.clause_plan_flow.apply_film(h_txt, z_plan, txt_pad)
        h_txt, z_breath = self._inject_breath_timbre(h_txt, phone_ids, txt_pad, temp=1.0, seed=None)
        if self.dur_flow is not None:
            log_dur_pred = self.dur_flow.sample(h_txt, txt_pad, temp=(0.32 if self.cfg.v4_textplan else 0.80), seed=None)
        else:
            assert self.dur_pred is not None
            log_dur_pred = self.dur_pred(h_txt, txt_pad)
        from xsr.g2p import (
            CONTRAST_ID, EMPH_ID, PT_DECL_ID, PT_UNK_ID, QUOTE_CLOSE_ID, QUOTE_OPEN_ID,
            SIL_ID,
        )
        zero_dur_mask = torch.zeros_like(txt_pad)
        if self.cfg.v3_textplan or self.cfg.v4_textplan:
            zero_dur_mask = zero_dur_mask | ((phone_ids >= PT_DECL_ID) & (phone_ids <= PT_UNK_ID))
        if self.cfg.v4_textplan:
            zero_dur_mask = zero_dur_mask | (phone_ids == QUOTE_OPEN_ID) | (phone_ids == QUOTE_CLOSE_ID) | (phone_ids == EMPH_ID) | (phone_ids == CONTRAST_ID)
        pred_durs = torch.expm1(log_dur_pred.float().clamp(min=-2.0, max=4.4)).clamp(min=0.5, max=80.0)
        if abs(float(dur_scale) - 1.0) > 1e-6:
            if self.cfg.rate_aware_elastic or self.cfg.learned_rate_elastic:
                pred_durs = self._apply_elastic_dur_scale(
                    pred_durs, phone_ids, h_txt, (~txt_pad & ~zero_dur_mask), dur_scale, log_speed_val
                ).clamp(min=0.25, max=80.0)
            else:
                pred_durs = (pred_durs * float(dur_scale)).clamp(min=0.25, max=80.0)
        pred_durs = pred_durs.masked_fill(zero_dur_mask, 0.0)

        if max_lead_sil_frames:
            opening = (phone_ids == SIL_ID) & (torch.arange(U, device=device)[None] == 0)
            pred_durs = torch.where(opening, pred_durs.clamp(max=max_lead_sil_frames), pred_durs)

        x_25, len_25, len_100 = self.lr.forward_soft(
            h_txt, pred_durs, phone_lens, max_t100=max_t100, use_ste=use_ste, zero_dur_mask=zero_dur_mask
        )
        t25 = x_25.shape[1]
        pad_25 = torch.arange(t25, device=device)[None] >= len_25[:, None]

        # Differentiable predicted prosody (gradients flow into prosody_flow / prosody_pred too!)
        if self.prosody_flow is not None:
            pros_raw = self.prosody_flow.sample(x_25, pad_25, temp=(0.32 if self.cfg.v4_textplan else 0.82), seed=None)
        else:
            assert self.prosody_pred is not None
            pros_raw = self.prosody_pred(x_25, pad_25)
        f0_p4, vuv_l4, e_p4, ap_l16 = self._unwhiten_v4_prosody(pros_raw)
        parts = [f0_p4, torch.sigmoid(vuv_l4), e_p4]
        if ap_l16 is not None:
            parts.append(torch.sigmoid(ap_l16))
        pros_in = torch.cat(parts, dim=-1).to(x_25.dtype)
        dec_in = x_25 + self.prosody_proj(pros_in)
        if self.rate_dec_proj is not None and log_speed_val != 0.0:
            ls_d = dec_in.new_full((B, 1, 1), log_speed_val)
            dec_in = dec_in + self.rate_dec_proj(ls_d) * (~pad_25).unsqueeze(-1).to(dec_in.dtype)
        dec_out, bal = self.decoder(dec_in, len_25, spk=spk, chunk=chunk, return_balancer=True)
        voc_pros = pros_in[..., :12].view(B, t25, 3, 4).transpose(-1, -2).reshape(B, t25 * 4, 3)
        voc_ap = pros_in[..., 12:28].reshape(B, t25 * 4, 4) if self.cfg.predict_ap_4band else None
        film_cond = self._build_acoustic_film(voc_pros, voc_ap)
        mel_pre_norm, h_up = self.up_stem(dec_out, return_hidden=True)
        if self.flow_refiner is not None:
            mel_post_norm = self.flow_refiner(mel_pre_norm, h_up, temp=0.80, seed=None, film_cond=film_cond)
        elif self.postnet is not None:
            mel_post_norm = self.postnet(mel_pre_norm)
        else:
            mel_post_norm = mel_pre_norm
        mel_raw = self.inv_cmvn(mel_post_norm.float())
        res = {
            "mel_pre_norm": mel_pre_norm,
            "mel_post_norm": mel_post_norm,
            "mel_raw": mel_raw,
            "h_txt": h_txt,
            "h_up": h_up,
            "log_dur_pred": log_dur_pred,
            "pred_durs": pred_durs,
            "vocoder_prosody": voc_pros,
            "len_100": len_100,
            "len_25": len_25,
            "balancer": bal,
        }
        if voc_ap is not None:
            res["vocoder_ap"] = voc_ap
        if z_breath is not None:
            res["breath_timbre_z"] = z_breath
        return res

    def losses(
        self,
        batch,
        chunk: int | tuple[int, ...] | None = None,
        text_chunk: int | None = None,
        balancer_weight: float = 0.05,
        use_pred_prosody: bool = False,
        voiced_f0_only: bool = False,
        naturalness_weight: float = 0.0,
    ) -> dict[str, torch.Tensor]:
        out = self.forward(
            phone_ids=batch.phone_ids,
            phone_lens=batch.phone_lens,
            speaker_ids=batch.speaker_ids,
            durs_100=batch.durs_100,
            log_f0=batch.log_f0,
            vuv=batch.vuv,
            log_e=batch.log_e,
            chunk=chunk,
            text_chunk=text_chunk,
            return_balancer=balancer_weight > 0.0,
            use_pred_prosody=use_pred_prosody,
        )
        with torch.autocast(device_type=batch.mels.device.type, enabled=False):
            target_norm = self.cmvn(batch.mels.float())
            B, T, _ = target_norm.shape
            mel_mask = (torch.arange(T, device=target_norm.device)[None] < batch.mel_lens[:, None]).float()
            denom_mel = mel_mask.sum().clamp(min=1.0) * target_norm.shape[-1]

            m_pre = out["mel_pre_norm"][:, :T].float()
            m_post = out["mel_post_norm"][:, :T].float()
            l1_pre = ((m_pre - target_norm).abs() * mel_mask[..., None]).sum() / denom_mel
            l1_post = ((m_post - target_norm).abs() * mel_mask[..., None]).sum() / denom_mel
            l2_post = (((m_post - target_norm) ** 2) * mel_mask[..., None]).sum() / denom_mel
            # First-order temporal Delta-Mel L1 loss: sharpens transient plosives & consonant bursts!
            if T > 1:
                dm_mask = mel_mask[:, 1:] * mel_mask[:, :-1]
                dm_denom = dm_mask.sum().clamp(min=1.0) * target_norm.shape[-1]
                dm_pred = m_post[:, 1:] - m_post[:, :-1]
                dm_tgt = target_norm[:, 1:] - target_norm[:, :-1]
                l_delta = ((dm_pred - dm_tgt).abs() * dm_mask[..., None]).sum() / dm_denom
            else:
                l_delta = m_post.sum() * 0.0

            U = batch.phone_ids.shape[1]
            txt_mask = (torch.arange(U, device=target_norm.device)[None] < batch.phone_lens[:, None]).float()
            txt_denom = txt_mask.sum().clamp(min=1.0)
            durs_f = batch.durs_100.float()
            log_dur_tgt = torch.log1p(durs_f)
            log_dur_p = out["log_dur_pred"].float()
            l_dur_log = (((log_dur_p - log_dur_tgt) ** 2) * txt_mask).sum() / txt_denom
            # Linear-domain duration L1 calibration eliminates Jensen's inequality speaking-rate bias!
            pred_durs_lin = torch.expm1(log_dur_p.clamp(min=-2.0, max=6.0)).clamp(min=0.0)
            mean_dur = ((durs_f * txt_mask).sum() / txt_denom).clamp(min=1.0)
            l_dur_lin = ((pred_durs_lin - durs_f).abs() * txt_mask).sum() / (txt_denom * mean_dur)
            l_dur = l_dur_log + 0.25 * l_dur_lin

            denom_f = mel_mask.sum().clamp(min=1.0)
            f0_mask = mel_mask * batch.vuv.float() if voiced_f0_only else mel_mask
            l_f0 = (((out["f0_pred"][:, :T].float() - batch.log_f0.float()) ** 2) * f0_mask).sum() / f0_mask.sum().clamp(min=1.0)
            l_vuv = (
                F.binary_cross_entropy_with_logits(
                    out["vuv_logit"][:, :T].float(), batch.vuv.float(), reduction="none"
                ) * mel_mask
            ).sum() / denom_f
            l_e = (((out["e_pred"][:, :T].float() - batch.log_e.float()) ** 2) * mel_mask).sum() / denom_f

            bal = out["balancer"].float()
            total = (
                l1_pre
                + l1_post
                + 0.5 * l2_post
                + 0.5 * l_delta
                + l_dur
                + 0.5 * (l_f0 + 0.5 * l_vuv)
                + 0.5 * l_e
                + balancer_weight * bal
            )
            if naturalness_weight:
                from xsr.naturalness_losses import prosody_naturalness_loss

                total = total + naturalness_weight * prosody_naturalness_loss(
                    out["f0_pred"][:, :T].float(), out["e_pred"][:, :T].float(),
                    out["vuv_logit"][:, :T].float(), batch, mel_mask.bool(),
                )
        return {
            "loss": total,
            "l1_pre": l1_pre.detach(),
            "l1_post": l1_post.detach(),
            "l2_post": l2_post.detach(),
            "l_delta": l_delta.detach(),
            "l_dur": l_dur.detach(),
            "l_f0": l_f0.detach(),
            "l_vuv": l_vuv.detach(),
            "l_e": l_e.detach(),
            "balancer": bal.detach(),
            "mel_raw": out["mel_raw"],
            "out": out,
        }

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


@torch.no_grad()
def warmstart_acoustic_v6_from_v5(
    ac_v6: XsrAcousticModel,
    v5_state_dict: dict[str, torch.Tensor],
) -> dict[str, int]:
    """Warm-start `XSR_V6_48K_STUDIO` cleanly from `XSR_V5_48K_STUDIO` champion weights.

    - Exact copy for all shape-aligned modules (`text_encoder`, `bidir_clause_enc`, `clause_plan_flow`,
      `dur_flow`, `lr`, `prosody_flow`, `prosody_proj`, `rate_txt_proj`, `rate_dec_proj`, `up_stem`,
      decoder attention/conv/norms/pair/restore, `cmvn`/`inv_cmvn`, `wh_*`).
    - Structured magnitude-importance pruning for narrowed decoder FFNs (`ffn_mult: 4 -> 3`, 1536 -> 1152):
      ranks paired `(w1[j, :], w2[:, j])` neurons by `||w1[j]||_2 * ||w2[:, j]||_2` and copies top-1152!
    - Zero-shock widening for `FlowMelRefiner` (`d_flow: 192 -> 256`), properly splitting chunked FiLM
      `(gamma, beta)` channels and zeroing `out_proj[:, 192:]` + `pw2[:, 384:]`.
    - Keeps safe v6 initialization on new parameters (`rate_pause_exponents`, `rate_dur_head`, `breath_timbre_proj`).
    """
    dst_sd = ac_v6.state_dict()
    exact = 0
    pruned_ffn = 0
    widened_flow = 0
    fresh = 0
    handled: set[str] = set()

    # 1. Paired structured neuron pruning for decoder FFNs (ffn_mult 4 -> 3)
    for k in list(dst_sd.keys()):
        if not (k.startswith("decoder.") and k.endswith(".w1.weight")):
            continue
        if k not in v5_state_dict:
            continue
        src_w1 = v5_state_dict[k]
        dst_w1 = dst_sd[k]
        if src_w1.shape == dst_w1.shape:
            continue
        base = k[: -len(".w1.weight")]
        k_b1 = f"{base}.w1.bias"
        k_w2 = f"{base}.w2.weight"
        k_b2 = f"{base}.w2.bias"
        if k_w2 in v5_state_dict and k_w2 in dst_sd and src_w1.shape[0] > dst_w1.shape[0]:
            src_w2 = v5_state_dict[k_w2]
            dst_w2 = dst_sd[k_w2]
            keep_n = dst_w1.shape[0]
            imp = src_w1.float().norm(dim=1) * src_w2.float().norm(dim=0)
            top_idx = torch.topk(imp, k=keep_n, largest=True, sorted=False).indices
            top_idx, _ = torch.sort(top_idx)
            dst_w1.copy_(src_w1.index_select(0, top_idx).to(device=dst_w1.device, dtype=dst_w1.dtype))
            handled.add(k)
            if k_b1 in v5_state_dict and k_b1 in dst_sd:
                dst_sd[k_b1].copy_(v5_state_dict[k_b1].index_select(0, top_idx).to(device=dst_sd[k_b1].device, dtype=dst_sd[k_b1].dtype))
                handled.add(k_b1)
            dst_w2.copy_(src_w2.index_select(1, top_idx).to(device=dst_w2.device, dtype=dst_w2.dtype))
            handled.add(k_w2)
            if k_b2 in v5_state_dict and k_b2 in dst_sd:
                dst_sd[k_b2].copy_(v5_state_dict[k_b2].to(device=dst_sd[k_b2].device, dtype=dst_sd[k_b2].dtype))
                handled.add(k_b2)
            pruned_ffn += 1

    # 2. Remaining tensors: exact copy or FlowMelRefiner widening
    for k, dst in dst_sd.items():
        if k in handled:
            continue
        if k not in v5_state_dict:
            fresh += 1
            continue
        src = v5_state_dict[k].detach().to(device=dst.device, dtype=dst.dtype)
        if src.shape == dst.shape:
            dst.copy_(src)
            exact += 1
            continue

        if k.startswith("flow_refiner."):
            # Special chunked FiLM layout: [2*d_flow, 7] -> (gamma[d_flow], beta[d_flow])
            if k.endswith(".film.weight") and src.ndim == 2 and dst.ndim == 2:
                d_s, d_d = src.shape[0] // 2, dst.shape[0] // 2
                d_cp = min(d_s, d_d)
                c_cp = min(src.shape[1], dst.shape[1])
                dst.zero_()
                dst[:d_cp, :c_cp].copy_(src[:d_cp, :c_cp])
                dst[d_d : d_d + d_cp, :c_cp].copy_(src[d_s : d_s + d_cp, :c_cp])
                widened_flow += 1
                continue
            if k.endswith(".film.bias") and src.ndim == 1 and dst.ndim == 1:
                d_s, d_d = src.shape[0] // 2, dst.shape[0] // 2
                d_cp = min(d_s, d_d)
                dst.zero_()
                dst[:d_cp].copy_(src[:d_cp])
                dst[d_d : d_d + d_cp].copy_(src[d_s : d_s + d_cp])
                widened_flow += 1
                continue
            if dst.ndim == 1 and src.ndim == 1:
                n_cp = min(src.shape[0], dst.shape[0])
                if k.endswith(".norm.weight") or k == "flow_refiner.final_norm.weight":
                    dst.fill_(1.0)
                else:
                    dst.zero_()
                dst[:n_cp].copy_(src[:n_cp])
                widened_flow += 1
                continue
            if dst.ndim == 2 and src.ndim == 2:
                r_cp = min(src.shape[0], dst.shape[0])
                c_cp = min(src.shape[1], dst.shape[1])
                if k.endswith(".pw1.weight") or k in ("flow_refiner.cond_proj.weight", "flow_refiner.in_proj.weight"):
                    nn.init.normal_(dst, mean=0.0, std=0.02)
                    if c_cp < dst.shape[1]:
                        dst[:, c_cp:].zero_()
                    dst[:r_cp, :c_cp].copy_(src[:r_cp, :c_cp])
                else:
                    dst.zero_()
                    dst[:r_cp, :c_cp].copy_(src[:r_cp, :c_cp])
                widened_flow += 1
                continue
            if dst.ndim == 3 and src.ndim == 3:
                c0 = min(src.shape[0], dst.shape[0])
                c1 = min(src.shape[1], dst.shape[1])
                ck = min(src.shape[2], dst.shape[2])
                dst.zero_()
                dst[:c0, :c1, :ck].copy_(src[:c0, :c1, :ck])
                widened_flow += 1
                continue

        fresh += 1

    return {"exact": exact, "pruned_ffn": pruned_ffn, "widened_flow": widened_flow, "fresh": fresh}


def estimate_acoustic_macs_per_sec(
    cfg: AcousticConfig,
    *,
    tokens_per_sec: float = 13.0,
) -> dict[str, float]:
    """Analytical MACs/second breakdown for `XsrAcousticModel` (at 100 Hz mel / 25 Hz decoder / 12.5 Hz mid)."""
    def _conformer_block_macs(c: ConformerConfig) -> float:
        d = c.d_model
        ffn = d * c.ffn_mult
        dh = d // c.n_heads
        kvh = c.kv_heads if c.kv_heads > 0 else c.n_heads
        qkv_out = (c.n_heads + 2 * kvh) * dh
        # 2x FFN (w1+w2) + QKV + att_out + conv(pw1 2d, dw d*k, pw2 d)
        return float(4 * d * ffn + d * qkv_out + d * d + 2 * d * d + d * c.conv_kernel + d * d)

    # Text encoder (~13 tokens/sec)
    txt_macs = tokens_per_sec * cfg.text_enc.n_blocks * _conformer_block_macs(cfg.text_enc)
    if cfg.use_bidir_clause_enc:
        dm = cfg.bidir_clause_dim
        txt_macs += tokens_per_sec * (
            2 * cfg.text_enc.d_model * dm + cfg.bidir_clause_layers * (4 * dm * dm + 4 * dm * dm)
        )

    # Multirate / Dense decoder (25 Hz lower+final, 12.5 Hz middle)
    dec_blk = _conformer_block_macs(cfg.decoder)
    if cfg.decoder.family == "multirate":
        d = cfg.decoder.d_model
        dec_macs = (
            25.0 * (cfg.decoder.lower_blocks + cfg.decoder.final_blocks) * dec_blk
            + 12.5 * cfg.decoder.middle_blocks * dec_blk
            + 12.5 * (2 * d * d + 2 * d * d)  # pair + restore
        )
    else:
        dec_macs = 25.0 * cfg.decoder.n_blocks * dec_blk

    # Upsampling stem (25 -> 50 -> 100 Hz)
    d_dec, d_up = cfg.decoder.d_model, cfg.d_up
    up_mul = 1 if cfg.anti_checkerboard else 2
    up_macs = (
        25.0 * d_dec * (up_mul * d_up)
        + 50.0 * (d_up * 5 + d_up * (up_mul * d_up))
        + 100.0 * (d_up * 5 + d_up * cfg.n_mels)
    )

    # FlowMelRefiner (100 Hz * flow_steps)
    flow_macs = 0.0
    if cfg.use_flow_refiner and cfg.flow_dim > 0 and cfg.flow_layers > 0:
        df = cfg.flow_dim
        in_extra = 3 if cfg.use_shortcut_flow else 2
        cond_m = 100.0 * d_up * df
        per_step = 100.0 * (
            (cfg.n_mels + in_extra) * df
            + cfg.flow_layers * (df * 5 + 4 * df * df + (7 * 2 * df if cfg.use_acoustic_film else 0))
            + df * cfg.n_mels
        )
        flow_macs = cond_m + cfg.flow_steps * per_step

    # Prosody / Duration flows (~13 Hz + 25 Hz)
    pros_macs = 0.0
    if cfg.use_prosody_flow:
        df = cfg.prosody_flow_dim
        p_out = 28 if cfg.predict_ap_4band else 12
        pros_macs += 25.0 * (d_dec * df + cfg.prosody_flow_steps * (3 * 4 * df * df + (p_out + 2) * df + df * p_out))
        pros_macs += tokens_per_sec * (cfg.text_enc.d_model * df + cfg.prosody_flow_steps * (2 * 4 * df * df))

    tot = txt_macs + dec_macs + up_macs + flow_macs + pros_macs
    return {
        "text_enc_macs_m": round(txt_macs / 1e6, 2),
        "decoder_macs_m": round(dec_macs / 1e6, 2),
        "up_stem_macs_m": round(up_macs / 1e6, 2),
        "flow_refiner_macs_m": round(flow_macs / 1e6, 2),
        "prosody_flows_macs_m": round(pros_macs / 1e6, 2),
        "total_macs_m": round(tot / 1e6, 2),
    }
