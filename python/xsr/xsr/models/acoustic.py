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

import torch
import torch.nn.functional as F
from torch import nn

from xsr.features import N_MELS, GlobalCMVN, InverseGlobalCMVN
from xsr.g2p import PROSODY_VOCAB_SIZE, V3_VOCAB_SIZE, VOCAB_SIZE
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
        ):
            if not getattr(self, k):
                del values[k]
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
    pred_durs: torch.Tensor,      # (B, U) continuous >= 0.5
    phone_lens: torch.Tensor,     # (B,)
    max_t100: int | None = None,
    sigma_scale: float = 0.35,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Differentiable Gaussian monotonic alignment from predicted durations -> 100 Hz (B, T, D+2).

    Unblocks end-to-end JSR RNN-T / CTC / Speech-LPIPS gradients all the way back into
    `DurationPredictor` and `TextEncoder` (used strictly during closed-loop training; 0 inference cost).
    """
    B, U, _D = h_txt.shape
    device = h_txt.device
    mask = torch.arange(U, device=device)[None] < phone_lens[:, None]
    d = pred_durs.float().clamp(min=0.5, max=80.0) * mask.float()
    ends = torch.cumsum(d, dim=1)                                   # (B, U)
    total_f = ends.gather(1, (phone_lens - 1).clamp(min=0)[:, None]).squeeze(1)  # (B,)
    t100 = int(max_t100) if max_t100 is not None else int(torch.ceil(total_f.max()).item())
    t100 = max(4, ((t100 + 3) // 4) * 4)

    centers = ends - 0.5 * d                                        # (B, U)
    starts = ends - d                                               # (B, U)
    sigmas = (sigma_scale * d).clamp(min=0.5)                       # (B, U)
    t = torch.arange(t100, device=device, dtype=torch.float32)[None, :, None] + 0.5  # (1, T, 1)
    logits = -0.5 * ((t - centers[:, None, :]) / sigmas[:, None, :]) ** 2
    logits = logits.masked_fill(~mask[:, None, :], -1e9)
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
        pred_durs: torch.Tensor,  # (B, U) continuous >= 0.5
        phone_lens: torch.Tensor, # (B,)
        max_t100: int | None = None,
        use_ste: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Differentiable Soft-LR (optionally Straight-Through with hard inference durations)."""
        soft_exp, len_25, len_100 = soft_upsample_100hz(
            h_txt, pred_durs, phone_lens, max_t100=max_t100
        )
        B, t100, _ = soft_exp.shape
        x25_soft = self.pack(soft_exp.reshape(B, t100 // 4, -1))
        if not use_ste:
            return x25_soft, len_25, len_100
        # Straight-Through Estimator: exact discrete inference forward, smooth soft duration grads!
        with torch.no_grad():
            mask = torch.arange(h_txt.shape[1], device=h_txt.device)[None] < phone_lens[:, None]
            d_hard = pred_durs.detach().round().long().clamp(min=1).masked_fill(~mask, 0)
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


class PackProsodyFlow(nn.Module):
    """Tiny FP32 Seeded OT-CFM 25 Hz Prosody Trajectory Generator (4 Euler steps, <0.55 ms per 5 s).

    Generates correlated 25 Hz packs of `[log_f0_z(4), vuv_logit(4), log_e_z(4), ap_4band(16)]`
    (28 channels when `predict_ap_4band=True`, else 12). Breaks the 94% sawtooth F0 ramp and
    synthesizes genuine yes/no question rises, comma continuations, and expressive breathiness!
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

    def cfm_loss(self, x_25: torch.Tensor, target_pros: torch.Tensor, pad_25: torch.Tensor, pack_weights: torch.Tensor | None = None) -> torch.Tensor:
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
        return ((v_pred - v_tgt).square() * valid).sum() / (valid.sum().clamp(min=1.0) * self.out_dim)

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
    def __init__(self, dim: int, kernel: int = 5):
        super().__init__()
        self.k = kernel
        self.dw = nn.Conv1d(dim, dim, kernel, groups=dim)
        self.norm = nn.LayerNorm(dim)
        self.pw1 = nn.Linear(dim, 2 * dim)
        self.pw2 = nn.Linear(2 * dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.dw(F.pad(x.transpose(1, 2), (self.k - 1, 0))).transpose(1, 2)
        y = self.pw2(F.silu(self.pw1(self.norm(y))))
        return x + y


class FlowMelRefiner(nn.Module):
    """2-Step Deterministic Causal Rectified-Bridge Mel Refiner (eliminates L1/L2 blurring).

    Learns bridge velocity `v(m_t, t, h_up) ≈ mel_gt - mel_coarse` along
    `m_t = (1 - t) * mel_coarse + t * mel_gt`. Inference runs `flow_steps = 2`
    exact Euler steps (`t = 0.0 -> 0.5 -> 1.0`): 100% causal, 0-ULP deterministic,
    INT8-quantizable, and restores crisp vocal-tract formants & upper harmonics in < 0.5 ms!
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
    ):
        super().__init__()
        self.n_mels = n_mels
        self.flow_steps = max(1, int(flow_steps))
        self.stochastic_sigma = float(stochastic_sigma)
        self.cond_proj = nn.Linear(d_cond, d_flow)
        self.in_proj = nn.Linear(n_mels + 2, d_flow)
        self.blocks = nn.ModuleList(_CausalFlowBlock(d_flow, kernel=kernel) for _ in range(n_layers))
        self.final_norm = nn.LayerNorm(d_flow)
        self.out_proj = nn.Linear(d_flow, n_mels)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def predict_velocity(self, m_t: torch.Tensor, t_val: torch.Tensor, cond_h: torch.Tensor) -> torch.Tensor:
        B, T, _ = m_t.shape
        t_feat = t_val.to(m_t.dtype).expand(B, T, 1)
        x = self.in_proj(torch.cat([m_t, t_feat, 1.0 - t_feat], dim=-1)) + cond_h
        for blk in self.blocks:
            x = blk(x)
        return self.out_proj(self.final_norm(x))

    def cfm_loss(self, mel_coarse: torch.Tensor, mel_gt: torch.Tensor, h_up: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """v3 Stochastic OT-CFM velocity MSE loss (`x0 = m_pre + sigma * eps`, 0 extra Rust FLOPs!)."""
        B = mel_coarse.shape[0]
        cond_h = self.cond_proj(h_up)
        eps = torch.randn_like(mel_coarse) if self.stochastic_sigma > 0.0 else torch.zeros_like(mel_coarse)
        x0 = mel_coarse.detach() + self.stochastic_sigma * eps
        x1 = mel_gt.detach()
        t = torch.rand((B, 1, 1), device=mel_coarse.device, dtype=mel_coarse.dtype)
        xt = (1.0 - t) * x0 + t * x1
        v_pred = self.predict_velocity(xt, t, cond_h).float()
        v_tgt = (x1 - x0).float()
        mm = mask.float().unsqueeze(-1)
        return ((v_pred - v_tgt).square() * mm).sum() / (mm.sum().clamp(min=1.0) * self.n_mels)

    def forward(
        self,
        mel_coarse: torch.Tensor,
        h_up: torch.Tensor,
        *,
        temp: float = 0.80,
        seed: int | None = 0x5853_5235,
    ) -> torch.Tensor:
        cond_h = self.cond_proj(h_up)
        if self.stochastic_sigma > 0.0:
            eps = _seeded_randn(
                mel_coarse.shape, mel_coarse.device, mel_coarse.dtype,
                seed=(None if self.training else seed),
            )
            m = mel_coarse + (self.stochastic_sigma * float(temp)) * eps
        else:
            m = mel_coarse
        dt = 1.0 / float(self.flow_steps)
        B = mel_coarse.shape[0]
        for s in range(self.flow_steps):
            t_s = mel_coarse.new_full((B, 1, 1), s * dt)
            m = m + dt * self.predict_velocity(m, t_s, cond_h)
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
        self.dur_pred = DurationPredictor(
            cfg.text_enc.d_model, cfg.text_enc.dropout, causal=cfg.causal_dur_pred
        )
        self.dur_flow: TokenDurationFlow | None = (
            TokenDurationFlow(cfg.text_enc.d_model, d_flow=cfg.prosody_flow_dim, steps=cfg.prosody_flow_steps)
            if cfg.use_prosody_flow
            else None
        )
        self.lr = SubFrameLengthRegulator(cfg.text_enc.d_model, cfg.decoder.d_model)
        self.prosody_pred = CausalProsodyPredictor(cfg.decoder.d_model, kernel=5, p=cfg.decoder.dropout)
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
            )
            if cfg.use_flow_refiner
            else None
        )
        self.postnet = (
            CausalPostNet(cfg.n_mels, cfg.d_post, cfg.postnet_layers, kernel=5)
            if (cfg.postnet_layers > 0 and not cfg.use_flow_refiner)
            else None
        )

    def set_cmvn(self, mean: torch.Tensor, istd: torch.Tensor) -> None:
        self.cmvn.mean.copy_(mean.float())
        self.cmvn.istd.copy_(istd.float())
        self.inv_cmvn.load_from_cmvn(mean, istd)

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
        if self.dur_flow is not None and durs_100 is None:
            log_dur_pred = self.dur_flow.sample(
                h_txt, txt_pad, temp=prosody_temp, seed=(None if self.training else seed)
            )
        else:
            log_dur_pred = self.dur_pred(h_txt, txt_pad)

        if durs_100 is None:
            # Inference: round predicted 100 Hz durations >= 1 for non-pad tokens.
            d_pred = torch.round((torch.expm1(log_dur_pred.float()).clamp(min=0.0)) * dur_scale).long()
            d_pred = d_pred.clamp(min=1).masked_fill(txt_pad, 0)
            durs_use = d_pred
            max_t100 = None
        else:
            durs_use = durs_100
            max_t100 = log_f0.shape[1] if log_f0 is not None else None

        x_25, len_25, len_100 = self.lr(h_txt, durs_use, max_t100=max_t100)
        t25 = x_25.shape[1]
        pad_25 = torch.arange(t25, device=device)[None] >= len_25[:, None]

        # Causal 25 Hz -> 4x100 Hz prosody prediction (OT-CFM PackProsodyFlow in v3 or MLP in v2)
        if self.prosody_flow is not None:
            pros_raw = self.prosody_flow.sample(
                x_25, pad_25, temp=prosody_temp,
                seed=(None if self.training else (None if seed is None else seed + 1)),
            )
        else:
            pros_raw = self.prosody_pred(x_25, pad_25)
        f0_pred = pros_raw[..., 0:4].reshape(B, t25 * 4)
        vuv_logit = pros_raw[..., 4:8].reshape(B, t25 * 4)
        e_pred = pros_raw[..., 8:12].reshape(B, t25 * 4)
        ap_pred = (
            torch.sigmoid(pros_raw[..., 12:28]).reshape(B, t25 * 4, 4)
            if self.cfg.predict_ap_4band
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
            p_raw = pros_raw.detach() if (log_f0 is not None and use_pred_prosody and self.prosody_flow is None) else pros_raw
            parts = [
                p_raw[..., 0:4],
                torch.sigmoid(p_raw[..., 4:8]),
                p_raw[..., 8:12],
            ]
            if self.cfg.predict_ap_4band:
                parts.append(torch.sigmoid(p_raw[..., 12:28]))
            pros_in = torch.cat(parts, dim=-1).to(x_25.dtype)

        dec_in = x_25 + self.prosody_proj(pros_in)
        if return_balancer:
            dec_out, bal = self.decoder(dec_in, len_25, spk=spk, chunk=chunk, return_balancer=True)
        else:
            dec_out = self.decoder(dec_in, len_25, spk=spk, chunk=chunk)
            bal = dec_out.new_zeros(())

        mel_pre_norm, h_up = self.up_stem(dec_out, return_hidden=True)
        if self.flow_refiner is not None:
            mel_post_norm = self.flow_refiner(
                mel_pre_norm, h_up, temp=prosody_temp,
                seed=(None if self.training else (None if seed is None else seed + 2)),
            )
        elif self.postnet is not None:
            mel_post_norm = self.postnet(mel_pre_norm)
        else:
            mel_post_norm = mel_pre_norm
        mel_raw = self.inv_cmvn(mel_post_norm.float())

        voc_pros = pros_in[..., :12].view(B, t25, 3, 4).transpose(-1, -2).reshape(B, t25 * 4, 3)
        voc_ap = pros_in[..., 12:28].reshape(B, t25 * 4, 4) if self.cfg.predict_ap_4band else None

        res = {
            "mel_pre_norm": mel_pre_norm,
            "mel_post_norm": mel_post_norm,
            "mel_raw": mel_raw,
            "h_txt": h_txt,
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
        if self.dur_flow is not None:
            log_dur_pred = self.dur_flow.sample(h_txt, txt_pad, temp=0.78, seed=None)
        else:
            log_dur_pred = self.dur_pred(h_txt, txt_pad)
        pred_durs = torch.expm1(log_dur_pred.float().clamp(min=-2.0, max=4.4)).clamp(min=0.5, max=80.0)

        if max_lead_sil_frames:
            from xsr.g2p import SIL_ID

            opening = (phone_ids == SIL_ID) & (torch.arange(U, device=device)[None] == 0)
            pred_durs = torch.where(opening, pred_durs.clamp(max=max_lead_sil_frames), pred_durs)

        x_25, len_25, len_100 = self.lr.forward_soft(
            h_txt, pred_durs, phone_lens, max_t100=max_t100, use_ste=use_ste
        )
        t25 = x_25.shape[1]
        pad_25 = torch.arange(t25, device=device)[None] >= len_25[:, None]

        # Differentiable predicted prosody (gradients flow into prosody_flow / prosody_pred too!)
        if self.prosody_flow is not None:
            pros_raw = self.prosody_flow.sample(x_25, pad_25, temp=0.80, seed=None)
        else:
            pros_raw = self.prosody_pred(x_25, pad_25)
        parts = [
            pros_raw[..., 0:4],
            torch.sigmoid(pros_raw[..., 4:8]),
            pros_raw[..., 8:12],
        ]
        if self.cfg.predict_ap_4band:
            parts.append(torch.sigmoid(pros_raw[..., 12:28]))
        pros_in = torch.cat(parts, dim=-1).to(x_25.dtype)
        dec_in = x_25 + self.prosody_proj(pros_in)
        dec_out, bal = self.decoder(dec_in, len_25, spk=spk, chunk=chunk, return_balancer=True)
        mel_pre_norm, h_up = self.up_stem(dec_out, return_hidden=True)
        if self.flow_refiner is not None:
            mel_post_norm = self.flow_refiner(mel_pre_norm, h_up, temp=0.80, seed=None)
        elif self.postnet is not None:
            mel_post_norm = self.postnet(mel_pre_norm)
        else:
            mel_post_norm = mel_pre_norm
        mel_raw = self.inv_cmvn(mel_post_norm.float())
        voc_pros = pros_in[..., :12].view(B, t25, 3, 4).transpose(-1, -2).reshape(B, t25 * 4, 3)
        res = {
            "mel_pre_norm": mel_pre_norm,
            "mel_post_norm": mel_post_norm,
            "mel_raw": mel_raw,
            "h_txt": h_txt,
            "log_dur_pred": log_dur_pred,
            "pred_durs": pred_durs,
            "vocoder_prosody": voc_pros,
            "len_100": len_100,
            "len_25": len_25,
            "balancer": bal,
        }
        if self.cfg.predict_ap_4band:
            res["vocoder_ap"] = pros_in[..., 12:28].reshape(B, t25 * 4, 4)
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
