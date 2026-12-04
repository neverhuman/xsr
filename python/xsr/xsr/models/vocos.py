"""Causal 100 Hz Neural Vocoder (`XsrVocos`) — Exact Inverse of JSR `TrainerLogMel`.

Operates strictly at 100 Hz (ZERO 16 kHz neural convolutions!):
  100 Hz 80-bin JSR Log-Mel -> GlobalCMVN -> Causal Conv1d(k=7)
  -> N Causal ConvNeXt blocks (DW-Conv1d k=7 + LN + INT8-friendly PW1/SiLU/PW2 + LayerScale)
  -> FP32 Linear(d_voc -> 514) -> (log_mag[257], phase[257])
  -> 512-pt IRFFT + 400-win / 160-hop Hann OLA -> 16 kHz PCM16.

Training-only discriminators (MPD + MRD) and Multi-Scale Mel reconstruction loss follow
Vocos (Siuzdak, ICLR 2024) + HiFi-GAN, giving studio-grade 16 kHz reconstruction in 1 pass.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.utils.parametrizations import weight_norm

from xsr.features import N_BINS, N_MELS, GlobalCMVN, LogMel, istft_jsr, mel_filterbank
from xsr.models.conformer import activation_balancer_loss


@dataclass(frozen=True)
class VocosConfig:
    n_mels: int = N_MELS
    d_model: int = 256
    ffn_mult: int = 3
    n_blocks: int = 8
    conv_kernel: int = 7
    layer_scale_init: float = 0.1
    n_bins: int = N_BINS  # 257 (512-pt RFFT)
    lookahead: int = 0  # Future 100 Hz mel frames seen by in_conv (0 = strict causal; 2 = 20 ms)

    def to_dict(self) -> dict:
        return asdict(self)


VOCOS_PRESETS: dict[str, VocosConfig] = {
    "VOCOS_TINY": VocosConfig(d_model=64, ffn_mult=2, n_blocks=2, conv_kernel=5, lookahead=0),
    "VOCOS_S": VocosConfig(d_model=256, ffn_mult=3, n_blocks=8, conv_kernel=7, lookahead=0),
    "VOCOS_M": VocosConfig(d_model=384, ffn_mult=3, n_blocks=8, conv_kernel=7, lookahead=0),
    "VOCOS_M_LA2": VocosConfig(d_model=384, ffn_mult=3, n_blocks=8, conv_kernel=7, lookahead=2),
}


class CausalConvNeXtBlock(nn.Module):
    def __init__(self, dim: int, mult: int = 3, kernel: int = 7, ls_init: float = 0.1):
        super().__init__()
        self.k = kernel
        self.dw = nn.Conv1d(dim, dim, kernel, groups=dim)
        self.norm = nn.LayerNorm(dim)
        self.pw1 = nn.Linear(dim, dim * mult)
        self.pw2 = nn.Linear(dim * mult, dim)
        self.gamma = nn.Parameter(torch.full((dim,), ls_init))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        res = x
        y = self.dw(F.pad(x.transpose(1, 2), (self.k - 1, 0))).transpose(1, 2)
        y = self.pw2(F.silu(self.pw1(self.norm(y))))
        return res + self.gamma.to(x.dtype) * y


class XsrVocos(nn.Module):
    def __init__(self, cfg: VocosConfig):
        super().__init__()
        self.cfg = cfg
        self.cmvn = GlobalCMVN(cfg.n_mels)
        self.k_in = cfg.conv_kernel
        self.lookahead = max(0, min(int(cfg.lookahead), cfg.conv_kernel - 1))
        self.in_conv = nn.Conv1d(cfg.n_mels, cfg.d_model, cfg.conv_kernel)
        self.in_norm = nn.LayerNorm(cfg.d_model)
        self.blocks = nn.ModuleList(
            CausalConvNeXtBlock(cfg.d_model, cfg.ffn_mult, cfg.conv_kernel, cfg.layer_scale_init)
            for _ in range(cfg.n_blocks)
        )
        self.final_norm = nn.LayerNorm(cfg.d_model)
        self.head = nn.Linear(cfg.d_model, 2 * cfg.n_bins)

    def set_cmvn(self, mean: torch.Tensor, istd: torch.Tensor) -> None:
        self.cmvn.mean.copy_(mean.float())
        self.cmvn.istd.copy_(istd.float())

    def forward_spec(
        self, mel: torch.Tensor, already_normalized: bool = False, return_balancer: bool = False
    ):
        """mel: (B, T, 80) -> (re, im) each (B, T, 257), plus optional balancer loss."""
        x = mel if already_normalized else self.cmvn(mel)
        pad_l = self.k_in - 1 - self.lookahead
        pad_r = self.lookahead
        x = self.in_conv(F.pad(x.transpose(1, 2), (pad_l, pad_r))).transpose(1, 2)
        x = self.in_norm(x)
        bal = x.new_zeros(())
        for blk in self.blocks:
            x = blk(x)
            if return_balancer:
                bal = bal + activation_balancer_loss(x)
        if return_balancer and len(self.blocks) > 0:
            bal = bal / float(len(self.blocks))
        x = self.final_norm(x)
        out = self.head(x.float())
        log_mag, phase = out.chunk(2, dim=-1)
        mag = torch.exp(log_mag.clamp(min=-12.0, max=6.0))
        re = mag * torch.cos(phase)
        im = mag * torch.sin(phase)
        if return_balancer:
            return re, im, bal
        return re, im

    def forward(
        self, mel: torch.Tensor, already_normalized: bool = False, return_balancer: bool = False
    ):
        """mel: (B, T, 80) -> wav (B, 400 + (T - 1) * 160)."""
        if return_balancer:
            re, im, bal = self.forward_spec(mel, already_normalized, return_balancer=True)
            wav = istft_jsr(re, im)
            return wav, bal
        re, im = self.forward_spec(mel, already_normalized, return_balancer=False)
        return istft_jsr(re, im)

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


# ---------------------------------------------------------------------------
# Training-only Discriminators & Losses (MPD + MRD + Multi-Scale Mel)
# ---------------------------------------------------------------------------


class _PeriodDisc(nn.Module):
    def __init__(self, period: int):
        super().__init__()
        self.period = period
        chs = [1, 32, 128, 512, 1024, 1024]
        self.convs = nn.ModuleList(
            [
                weight_norm(nn.Conv2d(chs[i], chs[i + 1], (5, 1), (3, 1), padding=(2, 0)))
                for i in range(4)
            ]
            + [weight_norm(nn.Conv2d(1024, 1024, (5, 1), 1, padding=(2, 0)))]
        )
        self.post = weight_norm(nn.Conv2d(1024, 1, (3, 1), 1, padding=(1, 0)))

    def forward(self, x: torch.Tensor):
        # x: (B, 1, T)
        b, c, t = x.shape
        if t % self.period != 0:
            pad = self.period - (t % self.period)
            x = F.pad(x, (0, pad), mode="reflect")
            t += pad
        x = x.view(b, c, t // self.period, self.period)
        fmap = []
        for conv in self.convs:
            x = F.leaky_relu(conv(x), 0.1)
            fmap.append(x)
        x = self.post(x)
        fmap.append(x)
        return x.flatten(1, -1), fmap


class MultiPeriodDiscriminator(nn.Module):
    def __init__(self, periods: tuple[int, ...] = (2, 3, 5, 7, 11)):
        super().__init__()
        self.discs = nn.ModuleList(_PeriodDisc(p) for p in periods)

    def forward(self, y: torch.Tensor, y_hat: torch.Tensor):
        ys, yhs, fms_r, fms_g = [], [], [], []
        y1, yh1 = y.unsqueeze(1), y_hat.unsqueeze(1)
        for d in self.discs:
            o_r, fm_r = d(y1)
            o_g, fm_g = d(yh1)
            ys.append(o_r)
            yhs.append(o_g)
            fms_r.append(fm_r)
            fms_g.append(fm_g)
        return ys, yhs, fms_r, fms_g


class _SpecDisc(nn.Module):
    def __init__(self, n_fft: int, hop: int, win: int):
        super().__init__()
        self.n_fft, self.hop, self.win = n_fft, hop, win
        self.register_buffer("window", torch.hann_window(win), persistent=False)
        self.convs = nn.ModuleList([
            weight_norm(nn.Conv2d(1, 32, (3, 9), padding=(1, 4))),
            weight_norm(nn.Conv2d(32, 32, (3, 9), stride=(1, 2), padding=(1, 4))),
            weight_norm(nn.Conv2d(32, 32, (3, 9), stride=(1, 2), padding=(1, 4))),
            weight_norm(nn.Conv2d(32, 32, (3, 9), stride=(1, 2), padding=(1, 4))),
            weight_norm(nn.Conv2d(32, 32, (3, 3), padding=(1, 1))),
        ])
        self.post = weight_norm(nn.Conv2d(32, 1, (3, 3), padding=(1, 1)))

    def forward(self, x: torch.Tensor):
        # x: (B, T)
        spec = torch.stft(
            x.float(),
            n_fft=self.n_fft,
            hop_length=self.hop,
            win_length=self.win,
            window=self.window,
            return_complex=True,
        ).abs().unsqueeze(1)  # (B, 1, F, frames)
        fmap = []
        h = spec
        for conv in self.convs:
            h = F.leaky_relu(conv(h), 0.1)
            fmap.append(h)
        h = self.post(h)
        fmap.append(h)
        return h.flatten(1, -1), fmap


class MultiResolutionDiscriminator(nn.Module):
    def __init__(self, specs: tuple[tuple[int, int, int], ...] = ((512, 128, 512), (1024, 256, 1024), (2048, 512, 2048))):
        super().__init__()
        self.discs = nn.ModuleList(_SpecDisc(n, h, w) for n, h, w in specs)

    def forward(self, y: torch.Tensor, y_hat: torch.Tensor):
        ys, yhs, fms_r, fms_g = [], [], [], []
        for d in self.discs:
            o_r, fm_r = d(y)
            o_g, fm_g = d(y_hat)
            ys.append(o_r)
            yhs.append(o_g)
            fms_r.append(fm_r)
            fms_g.append(fm_g)
        return ys, yhs, fms_r, fms_g


class MultiScaleMelLoss(nn.Module):
    """Multi-resolution mel L1 loss anchored to JSR's exact 80-bin LogMel + broader STFT scales."""

    def __init__(self):
        super().__init__()
        self.jsr_mel = LogMel(differentiable=True)
        self.scales = ((512, 128, 512, 80), (1024, 256, 1024, 80), (2048, 512, 2048, 128))
        for i, (n_fft, _, win, n_mels) in enumerate(self.scales):
            self.register_buffer(f"win_{i}", torch.hann_window(win), persistent=False)
            self.register_buffer(
                f"fb_{i}", mel_filterbank(n_mels=n_mels, n_fft=n_fft), persistent=False
            )

    def forward(self, y: torch.Tensor, y_hat: torch.Tensor) -> torch.Tensor:
        y, y_hat = y.float(), y_hat.float()
        loss = F.l1_loss(self.jsr_mel(y_hat), self.jsr_mel(y))
        for i, (n_fft, hop, win, _) in enumerate(self.scales):
            w = getattr(self, f"win_{i}")
            fb = getattr(self, f"fb_{i}")
            sr = torch.stft(y, n_fft, hop, win, window=w, return_complex=True).abs().pow(2)
            sg = torch.stft(y_hat, n_fft, hop, win, window=w, return_complex=True).abs().pow(2)
            mr = torch.log(sr.transpose(1, 2) @ fb + 1e-6)
            mg = torch.log(sg.transpose(1, 2) @ fb + 1e-6)
            loss = loss + F.l1_loss(mg, mr)
        return loss / (1 + len(self.scales))


class MultiResolutionSTFTLoss(nn.Module):
    """Multi-resolution linear STFT spectral convergence + log-magnitude L1 loss.

    Sharpens high-frequency harmonics and plosive phase coherence beyond mel-only losses.
    """

    def __init__(
        self,
        scales: tuple[tuple[int, int, int], ...] = (
            (512, 128, 512),
            (1024, 256, 1024),
            (2048, 512, 2048),
        ),
    ):
        super().__init__()
        self.scales = scales
        for i, (_, _, win) in enumerate(scales):
            self.register_buffer(f"win_{i}", torch.hann_window(win), persistent=False)

    def forward(self, y: torch.Tensor, y_hat: torch.Tensor) -> torch.Tensor:
        y, y_hat = y.float(), y_hat.float()
        loss = y.new_zeros(())
        for i, (n_fft, hop, win) in enumerate(self.scales):
            w = getattr(self, f"win_{i}")
            mr = torch.stft(y, n_fft, hop, win, window=w, return_complex=True).abs()
            mg = torch.stft(y_hat, n_fft, hop, win, window=w, return_complex=True).abs()
            sc = torch.linalg.vector_norm(mr - mg, dim=(-2, -1)) / torch.linalg.vector_norm(
                mr, dim=(-2, -1)
            ).clamp(min=1e-5)
            l_mag = F.l1_loss(torch.log(mg + 1e-5), torch.log(mr + 1e-5))
            loss = loss + sc.mean() + l_mag
        return loss / float(len(self.scales))


def discriminator_hinge_loss(real_outs: list[torch.Tensor], fake_outs: list[torch.Tensor]) -> torch.Tensor:
    loss = real_outs[0].new_zeros(())
    for dr, dg in zip(real_outs, fake_outs, strict=True):
        loss = loss + torch.mean(F.relu(1.0 - dr)) + torch.mean(F.relu(1.0 + dg))
    return loss / float(max(1, len(real_outs)))


def generator_hinge_loss(fake_outs: list[torch.Tensor]) -> torch.Tensor:
    loss = fake_outs[0].new_zeros(())
    for dg in fake_outs:
        loss = loss + torch.mean(F.relu(1.0 - dg))
    return loss / float(max(1, len(fake_outs)))


def feature_matching_loss(fms_r: list[list[torch.Tensor]], fms_g: list[list[torch.Tensor]]) -> torch.Tensor:
    loss = fms_r[0][0].new_zeros(())
    n_terms = 0
    for fr_list, fg_list in zip(fms_r, fms_g, strict=True):
        for fr, fg in zip(fr_list, fg_list, strict=True):
            loss = loss + F.l1_loss(fg, fr.detach())
            n_terms += 1
    return loss / float(max(1, n_terms))
